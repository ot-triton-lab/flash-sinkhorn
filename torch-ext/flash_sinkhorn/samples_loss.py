"""High-level SamplesLoss API for Sinkhorn OT (GeomLoss-compatible).

This module provides the ``SamplesLoss`` class which wraps FlashSinkhorn
solvers and gradient kernels behind a simple ``nn.Module`` interface.

The autograd machinery (``_SinkhornCostFn``, ``_SinkhornGradFn``) lives in
``_autograd.py`` — this module contains only the public API and input parsing.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple, Union

import torch

import warnings

from ._autograd import _SinkhornConfig, _SinkhornCostFn
from .kernels._common import epsilon_schedule, max_diameter, validate_iterations, validate_positive, validate_weights
from .kernels.sinkhorn_flashstyle_sqeuclid import (
    sinkhorn_flashstyle_alternating,
    sinkhorn_flashstyle_symmetric,
)
from .sinkhorn_solvers import _check_stop_mode

#: Default target marginal residual of backend="multiscale".
MULTISCALE_DEFAULT_TOL = 5e-3

# ---------------------------------------------------------------------------
# Input parsing helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _ParsedInputs:
    x: torch.Tensor
    y: torch.Tensor
    a: torch.Tensor
    b: torch.Tensor
    batched: bool
    a_view_shape: Tuple[int, ...]
    b_view_shape: Tuple[int, ...]


def _center_coords(x: torch.Tensor, y: torch.Tensor, a: torch.Tensor, b: torch.Tensor, *, batched: bool):
    """Translate both clouds by their joint mass-weighted centroid before the fp32 solve.

    Squared-Euclidean OT is translation invariant, so the cost, the potentials and the gradients are unchanged in
    exact arithmetic. The symmetric and alternating solvers subtract alpha = cost_scale * |x|^2 from the potentials
    explicitly; far from the origin the fp32 rounding of alpha approaches eps and destroys the potentials without
    any error. The result is fp32 whatever the input dtype: subtracting in fp16 or bf16 can erase gaps the input
    holds exactly and overflow finite fp16 inputs, and the solvers compute in fp32 anyway. The centroid is detached,
    so it is a constant shift for autograd.
    """
    dtype = torch.float64 if torch.float64 in (x.dtype, y.dtype) else torch.float32
    x, y = x.to(dtype), y.to(dtype)
    with torch.no_grad():
        a, b = a.to(dtype), b.to(dtype)
        total = a.sum(dim=-1) + b.sum(dim=-1)
        mu = ((a.unsqueeze(-1) * x).sum(dim=-2)
              + (b.unsqueeze(-1) * y).sum(dim=-2)) / total.unsqueeze(-1)
    return (x - mu.unsqueeze(-2)).float(), (y - mu.unsqueeze(-2)).float()


def _round_to_tf32(t: torch.Tensor) -> torch.Tensor:
    """Round to nearest-even TF32 values with an identity autograd derivative.

    Centring creates new FP32 coordinates even for FP16 and BF16 inputs.
    Round those centred values so FP32 norms and TF32 dot products use the
    same coordinates. FP32 arithmetic error remains. The detached displacement
    preserves first derivatives and double backward.
    """
    from .multiscale._preprocess import round_to_tf32

    if t.dtype not in (torch.float32, torch.float64):
        return t
    return t + (round_to_tf32(t) - t).detach()


def _as_float_tensor(x: torch.Tensor) -> torch.Tensor:
    if not torch.is_tensor(x):
        raise TypeError("Expected a torch.Tensor.")
    if not x.is_floating_point():
        raise TypeError("Expected a floating-point tensor.")
    return x


def _prepare_weights(w, name, normalize):
    total = validate_weights(w, name, probability=not normalize)
    return w.float() / total if normalize else w


def _process_args(*args, normalize: bool) -> _ParsedInputs:
    if len(args) == 2:
        x, y = args
        a = None
        b = None
    elif len(args) == 4:
        a, x, b, y = args
    else:
        raise TypeError(
            "SamplesLoss expects either (x, y) or (a, x, b, y). "
            f"Got {len(args)} arguments."
        )

    x = _as_float_tensor(x)
    y = _as_float_tensor(y)
    if x.ndim != y.ndim or x.ndim not in (2, 3) or min(*x.shape, *y.shape) <= 0:
        raise ValueError("Expected nonempty point clouds (N,D) or (B,N,D).")
    if x.device != y.device or any(torch.is_tensor(w) and w.device != x.device for w in (a, b)):
        raise ValueError("Coordinates and weights must share a device.")

    if x.ndim == 2:
        batched = False
        n, dx = x.shape
        m, dy = y.shape
        if dx != dy:
            raise ValueError("x and y must have the same feature dimension.")

        if a is None:
            a = torch.full((n,), 1.0 / n, device=x.device, dtype=torch.float32)
            a_view_shape = (n,)
        else:
            a = _as_float_tensor(a)
            if a.ndim == 2 and a.shape == (n, 1):
                a = a[:, 0]
                a_view_shape = (n, 1)
            elif a.ndim == 1 and a.shape == (n,):
                a_view_shape = (n,)
            else:
                raise ValueError("a must have shape (n,) or (n,1) matching x.")

        if b is None:
            b = torch.full((m,), 1.0 / m, device=y.device, dtype=torch.float32)
            b_view_shape = (m,)
        else:
            b = _as_float_tensor(b)
            if b.ndim == 2 and b.shape == (m, 1):
                b = b[:, 0]
                b_view_shape = (m, 1)
            elif b.ndim == 1 and b.shape == (m,):
                b_view_shape = (m,)
            else:
                raise ValueError("b must have shape (m,) or (m,1) matching y.")

        a = _prepare_weights(a, "a", normalize)
        b = _prepare_weights(b, "b", normalize)

        return _ParsedInputs(
            x=x,
            y=y,
            a=a,
            b=b,
            batched=batched,
            a_view_shape=a_view_shape,
            b_view_shape=b_view_shape,
        )

    if x.ndim == 3:
        batched = True
        if y.ndim != 3:
            raise ValueError("If x is batched (B,N,D), y must be batched too.")
        bsz, n, dx = x.shape
        bsz2, m, dy = y.shape
        if bsz != bsz2:
            raise ValueError("x and y must have the same batch size.")
        if dx != dy:
            raise ValueError("x and y must have the same feature dimension.")

        if a is None:
            a = torch.full((bsz, n), 1.0 / n, device=x.device, dtype=torch.float32)
            a_view_shape = (bsz, n)
        else:
            a = _as_float_tensor(a)
            if a.ndim == 3 and a.shape == (bsz, n, 1):
                a = a[:, :, 0]
                a_view_shape = (bsz, n, 1)
            elif a.ndim == 2 and a.shape == (bsz, n):
                a_view_shape = (bsz, n)
            else:
                raise ValueError(
                    "a must have shape (B,n) or (B,n,1) matching x."
                )

        if b is None:
            b = torch.full((bsz, m), 1.0 / m, device=y.device, dtype=torch.float32)
            b_view_shape = (bsz, m)
        else:
            b = _as_float_tensor(b)
            if b.ndim == 3 and b.shape == (bsz, m, 1):
                b = b[:, :, 0]
                b_view_shape = (bsz, m, 1)
            elif b.ndim == 2 and b.shape == (bsz, m):
                b_view_shape = (bsz, m)
            else:
                raise ValueError(
                    "b must have shape (B,m) or (B,m,1) matching y."
                )

        a = _prepare_weights(a, "a", normalize)
        b = _prepare_weights(b, "b", normalize)

        return _ParsedInputs(
            x=x,
            y=y,
            a=a,
            b=b,
            batched=batched,
            a_view_shape=a_view_shape,
            b_view_shape=b_view_shape,
        )

    raise ValueError("x and y must be shaped (N,D) or (B,N,D).")


# ---------------------------------------------------------------------------
# Adaptive padding helpers
# ---------------------------------------------------------------------------


def _pad_inputs(
    x: torch.Tensor,
    y: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    multiple: int,
    label_x: Optional[torch.Tensor] = None,
    label_y: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
           Optional[torch.Tensor], Optional[torch.Tensor], int, int]:
    """Pad point clouds and weights to next multiple of ``multiple``.

    Zero-weight padding is mathematically exact for Sinkhorn: phantom points
    carry no mass, so they do not affect the transport plan or OT cost.
    """
    n, d = x.shape
    m = y.shape[0]
    pad_n = (multiple - n % multiple) % multiple
    pad_m = (multiple - m % multiple) % multiple
    if pad_n == 0 and pad_m == 0:
        return x, y, a, b, label_x, label_y, n, m
    if pad_n > 0:
        x = torch.cat([x, x.new_zeros(pad_n, d)])
        a = torch.cat([a, a.new_zeros(pad_n)])
        if label_x is not None:
            label_x = torch.cat([label_x, label_x.new_zeros(pad_n, dtype=label_x.dtype)])
    if pad_m > 0:
        y = torch.cat([y, y.new_zeros(pad_m, d)])
        b = torch.cat([b, b.new_zeros(pad_m)])
        if label_y is not None:
            label_y = torch.cat([label_y, label_y.new_zeros(pad_m, dtype=label_y.dtype)])
    return x, y, a, b, label_x, label_y, n, m


def _trim_potentials(
    f: torch.Tensor,
    g: torch.Tensor,
    n_orig: int,
    m_orig: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Trim padded potentials back to original size."""
    return f[:n_orig], g[:m_orig]


# ---------------------------------------------------------------------------
# SamplesLoss: public API
# ---------------------------------------------------------------------------


class SamplesLoss(torch.nn.Module):
    """GeomLoss-like API for (online) Sinkhorn OT using Triton.

    This is a minimal, CUDA-only subset of GeomLoss's `SamplesLoss`:
    - `loss` must be "sinkhorn".
    - Only squared Euclidean ground cost is supported (with optional label cost).
    - Supports balanced, unbalanced, and semi-unbalanced OT.

    Three solvers are available (all use FlashSinkhorn kernels):
    - `backend="symmetric"` (default): Symmetric Sinkhorn (Jacobi-style updates).
      Supports all features: debiasing, unbalanced OT, epsilon scaling, label cost.
    - `backend="alternating"`: Alternating Sinkhorn (Gauss-Seidel-style updates).
      Requires fixed eps and n_iters.
      Supports: debiasing, unbalanced/semi-unbalanced OT.
      Does NOT support: epsilon scaling or label cost.
    - `backend="multiscale"`: for large three-dimensional point clouds. Solves on
      Morton-cell centroids, lifts to the points and finishes with block-sparse
      updates, returning once a sampled check finds the marginal residual
      max(||P1 - a||_1, ||P^T 1 - b||_1) below `tol` (default 5e-3). It solves the
      centered, TF32-rounded clouds at eps = blur**2 with its own annealing schedule.
      FlashSinkhorn 2 (FS2) supports forward costs and detached potentials only.
      It accepts balanced, unbatched inputs without labels, with optional
      debiasing and half-cost scaling.
      It does not support gradients or Hessian-vector products (HVPs). For
      x-only HVPs of the raw, unlabelled OT cost, use the symmetric or
      alternating backend with fixed y and weights.

    The implementation returns either:
    - a scalar OT cost (default), or
    - a pair of potentials (f, g) when `potentials=True`.

    Unbalanced and Semi-Unbalanced OT
    ---------------------------------
    Control marginal relaxation via `reach`, `reach_x`, and `reach_y` parameters.
    The marginal penalty strength is rho = reach^2 (for squared Euclidean cost, p=2).

    - reach=None (or reach_x=reach_y=None): Balanced OT (strict marginal constraints)
    - reach>0: Unbalanced OT with equal relaxation on both marginals
    - reach_x>0, reach_y=None: Semi-unbalanced OT (relax source, strict target)
    - reach_x=None, reach_y>0: Semi-unbalanced OT (strict source, relax target)
    - reach_x>0, reach_y>0: Fully asymmetric unbalanced OT

    Semi-unbalanced OT is useful when one distribution is trusted (e.g., a fixed
    reference) while the other may have mass differences or outliers.

    OTDD Label-Augmented Cost
    -------------------------
    For OTDD-style dataset distance computation, supports augmented cost:

        C[i,j] = lambda_x * ||x_i - y_j||² + lambda_y * W[label_i, label_j]

    Where W is a precomputed (V × V) label-to-label distance matrix, the whole multiplied by cost_scale. The label
    term is active only when label_cost_matrix, both label vectors and lambda_y != 0 are given; otherwise the cost is
    the plain feature cost and lambda_x is ignored.

    Example:
        loss = SamplesLoss(
            loss='sinkhorn', blur=0.316, half_cost=True,
            label_cost_matrix=W,  # (V, V) label distances
            lambda_x=1.0,         # Feature weight
            lambda_y=1.0,         # Label weight
        )
        dist = loss(x, y, label_x=labels_x, label_y=labels_y)

    Note: Gradients w.r.t. x and y are supported (for gradient flows).
    Double backward (HVP) is not yet supported with label cost.

    Notes
    -----
    - Dense costs and weight gradients assume probability weights on each side.
      With ``normalize=False``, supply weights that already sum to one; arbitrary
      input mass totals are not supported for these outputs.
    - ``allow_tf32=True`` enables TF32 cost dot products. ``truncate_tf32=None``
      follows ``allow_tf32``. The dense backends round all centred FP32
      coordinates to nearest-even TF32 values before padding, so the norms and
      dot products describe the same rounded cloud. FP32 arithmetic error remains.
      This includes centered fp16 and bf16 inputs. Rounding uses an identity
      derivative for gradients and supported HVPs. Set ``truncate_tf32=False`` to
      retain unrounded centred coordinates, or ``True`` to round even with FP32
      dot products. Multiscale always rounds and rejects ``truncate_tf32=False``.
    - Gradients are computed analytically (no backprop through Sinkhorn iterations),
      matching GeomLoss's `last_extrapolation` convention.
    - `potentials=True` returns (f, g) without autograd support.
    - With `threshold` set, `stop_mode` ("potential_linf" default, "marginal_l1",
      "marginal_linf") picks the stopping test; see API.md, Early Stopping.
    """

    def __init__(
        self,
        loss: str = "sinkhorn",
        *,
        p: int = 2,
        blur: float = 0.05,
        reach: Optional[float] = None,
        reach_x: Optional[float] = None,
        reach_y: Optional[float] = None,
        scaling: float = 0.5,
        debias: bool = False,
        potentials: bool = False,
        backend: str = "symmetric",
        normalize: bool = True,
        use_epsilon_scaling: bool = True,
        last_extrapolation: bool = True,
        allow_tf32: bool = True,
        truncate_tf32: Optional[bool] = None,
        use_exp2: bool = True,
        autotune: bool = True,
        half_cost: bool = False,
        eps: Optional[float] = None,
        n_iters: Optional[int] = None,
        diameter: Optional[float] = None,
        eps_list: Optional[Sequence[float]] = None,
        block_m: Optional[int] = None,
        block_n: Optional[int] = None,
        block_k: Optional[int] = None,
        num_warps: Optional[int] = None,
        num_stages: int = 2,
        hvp_tau2: float = 1e-5,
        hvp_max_cg_iter: int = 300,
        hvp_cg_rtol: float = 1e-6,
        hvp_cg_atol: float = 1e-6,
        hvp_cg_stabilise_every: int = 0,
        hvp_preconditioner: str = "auto",
        hvp_precond_terms: int = 3,
        hvp_use_preconditioner: bool = True,
        # OTDD label-augmented cost parameters
        label_cost_matrix: Optional[torch.Tensor] = None,
        lambda_x: float = 1.0,
        lambda_y: float = 0.0,
        # Early stopping parameters (like OTT-JAX)
        threshold: Optional[float] = None,
        inner_iterations: int = 10,
        stop_mode: str = "potential_linf",
        # Deprecated: FlashSinkhorn is now the only backend
        use_flashstyle: Optional[bool] = None,
        # Adaptive padding for variable-size OT
        pad_to_multiple: Optional[int] = None,
        # Target marginal residual of backend="multiscale"
        tol: Optional[float] = None,
        hvp_shift_mode: str = "raw",
        hvp_topk: int = 40,
        # Updates of backend="multiscale": "alternating" (its default) or "symmetric"
        fine_method: Optional[str] = None,
    ):
        super().__init__()

        if use_flashstyle is not None and not use_flashstyle:
            warnings.warn(
                "use_flashstyle=False is deprecated. FlashSinkhorn is now the only backend.",
                DeprecationWarning,
                stacklevel=2,
            )

        if loss != "sinkhorn":
            raise ValueError('Only loss="sinkhorn" is supported.')
        if p != 2:
            raise ValueError("Only p=2 (squared Euclidean cost) is supported.")
        if backend not in ("symmetric", "alternating", "multiscale", "triton", "auto"):
            raise ValueError(
                'Only backend in {"symmetric","alternating","multiscale","triton","auto"} is supported.'
            )
        # Normalize legacy aliases to canonical names
        if backend in ("triton", "auto"):
            warnings.warn(
                f'backend="{backend}" is a legacy alias for "symmetric". '
                'Use backend="symmetric" or backend="alternating" explicitly.',
                DeprecationWarning,
                stacklevel=2,
            )
            backend = "symmetric"
        validate_iterations(inner_iterations, "inner_iterations")
        if n_iters is not None:
            validate_iterations(n_iters, "n_iters")
        for name, value in (("eps", eps), ("blur", blur), ("reach", reach), ("reach_x", reach_x),
                            ("reach_y", reach_y), ("threshold", threshold), ("diameter", diameter)):
            if value is not None:
                validate_positive(value, name)
        if eps_list is not None:
            eps_list = tuple(eps_list)
            if not eps_list:
                raise ValueError("eps_list must be nonempty.")
            for value in eps_list:
                validate_positive(value, "eps_list entries")
        if backend == "alternating":
            if eps_list is not None:
                raise ValueError('backend="alternating" takes a fixed eps and cannot accept eps_list.')
            if use_epsilon_scaling:
                raise ValueError(
                    'backend="alternating" requires use_epsilon_scaling=False. '
                    'Provide fixed eps and n_iters instead.'
                )
            if eps is None or n_iters is None:
                raise ValueError(
                    'backend="alternating" requires eps and n_iters to be specified.'
                )
            if label_cost_matrix is not None:
                raise ValueError(
                    'backend="alternating" does not support OTDD label cost. '
                    'Use backend="symmetric" for label-augmented cost.'
                )
        truncate_tf32 = bool(allow_tf32) if truncate_tf32 is None else bool(truncate_tf32)
        if backend == "multiscale":
            unsupported = dict(reach=reach, reach_x=reach_x, reach_y=reach_y,
                               label_cost_matrix=label_cost_matrix, threshold=threshold, eps=eps,
                               eps_list=eps_list, n_iters=n_iters, diameter=diameter,
                               pad_to_multiple=pad_to_multiple)
            given = [name for name, value in unsupported.items() if value is not None]
            if stop_mode != "potential_linf":
                given.append("stop_mode")
            given += [name for name, value in (("allow_tf32=False", allow_tf32),
                                               ("truncate_tf32=False", truncate_tf32),
                                               ("use_epsilon_scaling=False", use_epsilon_scaling))
                      if not value]
            if given:
                raise ValueError(f'backend="multiscale" does not support {", ".join(given)}. '
                                 'It always rounds centered coordinates to TF32.')
            tol = MULTISCALE_DEFAULT_TOL if tol is None else float(tol)
            if not 0.0 < tol <= 1.0:
                raise ValueError("tol must be in (0, 1].")
        elif tol is not None:
            raise ValueError('tol applies only to backend="multiscale".')
        if fine_method is None:
            fine_method = "alternating" if backend == "multiscale" else "symmetric"
        if fine_method not in ("symmetric", "alternating"):
            raise ValueError('fine_method must be "symmetric" or "alternating".')
        if fine_method != "symmetric" and backend != "multiscale":
            raise ValueError('fine_method applies only to backend="multiscale".')
        self.fine_method = fine_method

        # Handle reach -> reach_x/reach_y conversion (legacy API compatibility)
        if reach is not None:
            if reach_x is None:
                reach_x = reach
            if reach_y is None:
                reach_y = reach

        self.loss = loss
        self.p = p
        self.blur = float(blur)
        self.reach_x = None if reach_x is None else float(reach_x)
        self.reach_y = None if reach_y is None else float(reach_y)
        self.rho_x = None if reach_x is None else float(reach_x) ** 2
        self.rho_y = None if reach_y is None else float(reach_y) ** 2
        if reach_x == reach_y:
            self.reach = self.reach_x
            self.rho = self.rho_x
        else:
            self.reach = None
            self.rho = None
        self.scaling = float(scaling)
        self.debias = bool(debias)
        self.potentials = bool(potentials)
        self.backend = backend
        self.tol = tol
        self.last_multiscale_info = None
        self.last_multiscale_result = None
        self.normalize = bool(normalize)

        self.use_epsilon_scaling = bool(use_epsilon_scaling)
        self.last_extrapolation = bool(last_extrapolation)
        self.allow_tf32 = bool(allow_tf32)
        self.truncate_tf32 = truncate_tf32
        self.use_exp2 = bool(use_exp2)
        self.autotune = bool(autotune)
        self.half_cost = bool(half_cost)
        self.cost_scale = 0.5 if half_cost else 1.0

        self.eps = None if eps is None else float(eps)
        self.n_iters = None if n_iters is None else int(n_iters)
        self.diameter = None if diameter is None else float(diameter)
        self.eps_list = None if eps_list is None else list(map(float, eps_list))

        self.block_m = block_m
        self.block_n = block_n
        self.block_k = block_k
        self.num_warps = num_warps
        self.num_stages = int(num_stages)

        self.hvp_tau2 = float(hvp_tau2)
        self.hvp_max_cg_iter = int(hvp_max_cg_iter)
        self.hvp_cg_rtol = float(hvp_cg_rtol)
        self.hvp_cg_atol = float(hvp_cg_atol)
        self.hvp_cg_stabilise_every = int(hvp_cg_stabilise_every)
        self.hvp_preconditioner = str(hvp_preconditioner)
        self.hvp_precond_terms = int(hvp_precond_terms)
        self.hvp_use_preconditioner = bool(hvp_use_preconditioner)
        if hvp_shift_mode not in ("raw", "mass"):
            raise ValueError("hvp_shift_mode must be raw or mass.")
        if self.hvp_use_preconditioner and self.hvp_preconditioner.lower() == "topk":
            validate_iterations(hvp_topk, "hvp_topk")
        elif hvp_shift_mode == "mass":
            raise ValueError('hvp_shift_mode="mass" requires hvp_preconditioner="topk".')
        self.hvp_shift_mode, self.hvp_topk = str(hvp_shift_mode), int(hvp_topk)

        self.register_buffer("label_cost_matrix", label_cost_matrix, persistent=False)
        self.lambda_x = float(lambda_x)
        self.lambda_y = float(lambda_y)

        self.threshold = None if threshold is None else float(threshold)
        self.inner_iterations = int(inner_iterations)
        _check_stop_mode(stop_mode, self.rho_x, self.rho_y, self.threshold)
        self.stop_mode = stop_mode

        # Adaptive padding
        self.pad_to_multiple = None if pad_to_multiple is None else int(pad_to_multiple)
        if self.pad_to_multiple is not None:
            if self.pad_to_multiple < 32 or self.pad_to_multiple % 32 != 0:
                raise ValueError(
                    "pad_to_multiple must be a positive multiple of 32 "
                    f"(e.g. 32, 64, 128), got {pad_to_multiple}"
                )

    def _make_config(self) -> _SinkhornConfig:
        """Create a frozen config snapshot for autograd."""
        return _SinkhornConfig(
            backend=self.backend,
            blur=self.blur,
            scaling=self.scaling,
            use_epsilon_scaling=self.use_epsilon_scaling,
            eps=self.eps,
            n_iters=self.n_iters,
            cost_scale=self.cost_scale,
            rho_x=self.rho_x,
            rho_y=self.rho_y,
            last_extrapolation=self.last_extrapolation,
            allow_tf32=self.allow_tf32,
            use_exp2=self.use_exp2,
            autotune=self.autotune,
            block_m=self.block_m,
            block_n=self.block_n,
            block_k=self.block_k,
            num_warps=self.num_warps,
            num_stages=self.num_stages,
            hvp_tau2=self.hvp_tau2,
            hvp_max_cg_iter=self.hvp_max_cg_iter,
            hvp_cg_rtol=self.hvp_cg_rtol,
            hvp_cg_atol=self.hvp_cg_atol,
            hvp_cg_stabilise_every=self.hvp_cg_stabilise_every,
            hvp_preconditioner=self.hvp_preconditioner,
            hvp_precond_terms=self.hvp_precond_terms,
            hvp_use_preconditioner=self.hvp_use_preconditioner,
            lambda_x=self.lambda_x,
            lambda_y=self.lambda_y,
            threshold=self.threshold,
            inner_iterations=self.inner_iterations,
            stop_mode=self.stop_mode,
            hvp_shift_mode=self.hvp_shift_mode,
            hvp_topk=self.hvp_topk,
        )

    def _eps_list_for_inputs(self, x: torch.Tensor, y: torch.Tensor, a=None, b=None) -> Sequence[float]:
        if self.eps_list is not None:
            eps_list = list(self.eps_list)
        elif self.use_epsilon_scaling:
            diameter = self.diameter
            if diameter is None:
                # Inactive sites cannot change the cooling schedule. The origin
                # lies inside the bounding box of the centered active points.
                diameter = max_diameter(x if a is None else x.masked_fill((a == 0)[:, None], 0.),
                                        y if b is None else y.masked_fill((b == 0)[:, None], 0.))
            eps_list = list(epsilon_schedule(diameter, self.blur, self.scaling, p=2.0))
        else:
            if self.eps is None or self.n_iters is None:
                raise ValueError(
                    "When use_epsilon_scaling=False, provide eps and n_iters."
                )
            eps_list = [float(self.eps)] * int(self.n_iters)

        if self.n_iters is not None:
            eps_list = eps_list[: int(self.n_iters)]
        if len(eps_list) == 0:
            raise ValueError("eps_list is empty after applying n_iters.")
        return eps_list

    def _forward_multiscale(self, parsed, label_x=None, label_y=None):
        """Cost or potentials from the multiscale solver (forward only).

        The solver runs on the centered, TF32-rounded coordinates, for the target
        ``eps = blur**2``, until its sampled check finds the marginal residual below
        ``tol`` or it stops unconfirmed and warns; it uses its own annealing schedule,
        so ``scaling`` is not used. With ``debias=True`` each of the three problems is
        checked against ``tol`` separately. ``last_multiscale_info`` always describes
        the cross solve. ``last_multiscale_result.all_accepted`` covers every solve.
        """
        from .multiscale import MultiscaleResult, solve_multiscale
        from .multiscale._preprocess import preprocess_coordinates

        if parsed.batched:
            raise ValueError('backend="multiscale" does not support batched inputs.')
        if label_x is not None or label_y is not None:
            raise ValueError('backend="multiscale" does not support label costs.')
        if parsed.x.shape[-1] != 3 or parsed.y.shape[-1] != 3:
            raise ValueError('backend="multiscale" supports three-dimensional point clouds.')
        if not self.potentials and any(t.requires_grad for t in (parsed.x, parsed.y, parsed.a, parsed.b)):
            raise NotImplementedError(
                'FlashSinkhorn 2 (FS2, backend="multiscale") is forward-only. '
                'It does not support gradients or Hessian-vector products (HVPs). '
                'For x-only HVPs of the raw OT cost, use backend="symmetric" or '
                'backend="alternating" with debias=False, fixed y and weights, and no label cost.'
            )
        # The solver uses the full cost ||x - y||^2; a scaled cost s * ||x - y||^2 at eps is the
        # full-cost problem at eps / s, with potentials scaled by s.
        s = self.cost_scale
        eps = self.blur ** 2 / s
        self.last_multiscale_info = self.last_multiscale_result = None
        not_accepted = []

        def solve(x, y, a, b, name):
            f, g, info = solve_multiscale(x, y, a, b, eps, self.tol, restore_zero_weights=self.potentials,
                                          fine_method=self.fine_method)
            if not info.accepted:
                not_accepted.append((name, info))
            if not self.potentials:
                f, g = f.masked_fill(a == 0, 0.), g.masked_fill(b == 0, 0.)
            return s * f, s * g, info

        a, b = parsed.a.detach().float().contiguous(), parsed.b.detach().float().contiguous()
        x, y = preprocess_coordinates(parsed.x, parsed.y, a, b)
        # One update rule for all three problems: their errors then cancel for equal clouds.
        f, g, xy = solve(x, y, a, b, "OT(a, b)")
        xx = yy = None
        if self.potentials:
            result = (f.view(parsed.a_view_shape), g.view(parsed.b_view_shape))
        else:
            result = (a * f).sum() + (b * g).sum()
            if self.debias:
                fx, gx, xx = solve(x, x, a, a, "OT(a, a)")
                fy, gy, yy = solve(y, y, b, b, "OT(b, b)")
                result = result - 0.5 * ((a * fx).sum() + (a * gx).sum()) - 0.5 * ((b * fy).sum() + (b * gy).sum())
        self.last_multiscale_result = MultiscaleResult(xy, xx, yy)
        # Preserve the original cross-solve interface even for debiased costs.
        self.last_multiscale_info = xy
        if not_accepted:
            stops = "; ".join(f"{name} stopped as {info.stop} and returned {info.returned}@{info.returned_step} "
                              f"({info.detail})" for name, info in not_accepted)
            warnings.warn(f'backend="multiscale": the sampled check did not confirm tol={self.tol:g} in '
                          f"{len(not_accepted)} solve(s): {stops}. The best candidate was returned unconfirmed; "
                          "the API documentation's Limits say how to read these numbers.",
                          RuntimeWarning, stacklevel=3)
        return result

    def forward(
        self,
        *args: Union[torch.Tensor, float],
        label_x: Optional[torch.Tensor] = None,
        label_y: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        parsed = _process_args(*args, normalize=self.normalize)

        if not parsed.x.is_cuda or not parsed.y.is_cuda:
            raise ValueError("flash_sinkhorn.SamplesLoss requires CUDA tensors.")

        if self.backend == "multiscale":
            return self._forward_multiscale(parsed, label_x, label_y)

        cx, cy = _center_coords(parsed.x, parsed.y, parsed.a, parsed.b, batched=parsed.batched)
        if self.truncate_tf32:
            # Centering produces new fp32 values even from fp16/bf16 inputs.
            cx, cy = _round_to_tf32(cx), _round_to_tf32(cy)

        # Decide once for xy, xx and yy. An incomplete pair selects the
        # feature-only cost for all three problems.
        if label_x is None or label_y is None or self.label_cost_matrix is None or self.lambda_y == 0:
            label_x = label_y = None
        else:
            for labels, points in ((label_x, cx), (label_y, cy)):
                if labels.shape not in ((points.shape[-2],), points.shape[:-1]):
                    raise ValueError("Labels must have shape (N,) or match the batch shape (B,N).")
                if labels.dtype not in (torch.int32, torch.int64):
                    raise TypeError("Labels must be int32 or int64.")

        def label_at(labels, index):
            return labels if labels is None or labels.ndim == 1 else labels[index]

        def one_pair(x, y, a, b, lx, ly):
            schedule = tuple(self._eps_list_for_inputs(x, y, a, b))
            n_orig = m_orig = None
            if self.pad_to_multiple is not None:
                x, y, a, b, lx, ly, n_orig, m_orig = _pad_inputs(
                    x, y, a, b, self.pad_to_multiple, lx, ly,
                )
            if self.potentials:
                common = dict(
                    cost_scale=self.cost_scale, rho_x=self.rho_x, rho_y=self.rho_y,
                    allow_tf32=self.allow_tf32, use_exp2=self.use_exp2, autotune=self.autotune,
                    threshold=self.threshold, check_every=self.inner_iterations, stop_mode=self.stop_mode,
                    n_orig=n_orig, m_orig=m_orig,
                )
                with torch.no_grad():
                    if self.backend == "alternating":
                        f, g = sinkhorn_flashstyle_alternating(
                            x, y, a, b, eps=schedule[-1], n_iters=len(schedule), **common,
                        )
                    else:
                        f, g = sinkhorn_flashstyle_symmetric(
                            x, y, a, b, eps_list=list(schedule), last_extrapolation=self.last_extrapolation,
                            label_x=lx, label_y=ly, label_cost_matrix=self.label_cost_matrix,
                            lambda_x=self.lambda_x, lambda_y=self.lambda_y, **common,
                        )
                    return f[:n_orig].detach(), g[:m_orig].detach()

            config = self._make_config()

            def cost(left, right):
                xb, ab, labels_x, n = left
                yb, bb, labels_y, m = right
                cfg = dataclasses.replace(config, n_orig=n, m_orig=m)
                return _SinkhornCostFn.apply(
                    xb, yb, ab, bb, schedule, cfg, labels_x, labels_y,
                    self.label_cost_matrix if labels_x is not None else None,
                )

            left, right = (x, a, lx, n_orig), (y, b, ly, m_orig)
            value = cost(left, right)
            if self.debias:
                value = value - 0.5 * cost(left, left) - 0.5 * cost(right, right)
            return value

        if parsed.batched:
            results = [one_pair(x, y, a, b, label_at(label_x, i), label_at(label_y, i))
                       for i, (x, y, a, b) in enumerate(zip(cx, cy, parsed.a, parsed.b))]
            if not self.potentials:
                return torch.stack(results)
            f, g = (torch.stack(side) for side in zip(*results))
        else:
            result = one_pair(cx, cy, parsed.a, parsed.b, label_x, label_y)
            if not self.potentials:
                return result
            f, g = result
        return f.view(parsed.a_view_shape), g.view(parsed.b_view_shape)
