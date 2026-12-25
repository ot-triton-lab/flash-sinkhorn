"""Hessian-vector product (HVP) utilities for optimal transport."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Optional, Sequence, Tuple

import torch

__all__ = [
    "HvpInfo",
    "geomloss_to_ott_potentials",
    "hvp_x_sqeuclid",
    "hvp_x_sqeuclid_from_potentials",
    "inverse_hvp_x_sqeuclid_from_potentials",
]

from .cg import CGInfo, conjugate_gradient
from .kernels._schur import TiledFP64Plan, TransportPlan, device_cg
from .kernels._topk import FP64Plan, fits_in_memory, topk_preconditioner
from .kernels._common import log_weights, validate_iterations
# Import FlashSinkhorn for the solver (no longer using deprecated geomloss module)
from .kernels.sinkhorn_flashstyle_sqeuclid import (
    sinkhorn_flashstyle_symmetric,
)


# Reserve at least half of the CG budget for a possible FP64 retry.
_AUTO_FP32_STEPS = 64
_AUTO_MIN_BUDGET = 32  # with fewer iterations auto stays with plain FP32 CG


@dataclass(frozen=True)
class HvpInfo:
    """CG diagnostics in the coordinates of the final solve.

    With a mass shift or without a shift, Top-k divides the equation residual
    by the square roots of the realized target masses. For balanced problems,
    cg_initial_residual is the projected starting norm. cg_residual and
    cg_relative_residual describe the full equation. With multiple active
    targets, Top-k and the stored solve of auto check the full residual against cg_tolerance. Other
    balanced solves check the projected residual. Relaxed solves do
    not project. cg_iters includes both phases when auto retries.
    cg_fp64_iters counts the FP64 iterations of auto, not those of Top-k.
    For Top-k, degree zero means projected Jacobi except for "invalid
    diagonal", which uses the projector alone.
    """
    cg_converged: bool
    cg_iters: int
    cg_residual: float
    cg_initial_residual: float
    converged_lambda: float = 0.0  # LM lambda that achieved convergence (0 if not using LM)
    hit_neg_curv: bool = False  # True if CG stopped due to negative curvature (truncated Newton)
    diagnostic_msg: str = ""
    cg_relative_residual: float = 0.
    cg_tolerance: float = 0.
    cg_projected_residual: float = 0.
    cg_discarded_residual: float = 0.
    cg_fp64_iters: int = 0
    topk_degree: int = 0
    topk_fallback: str = ""
    # Larger L1 marginal error of the differentiated plan, relative to the total mass. Set by SamplesLoss.
    marginal_l1: Optional[float] = None


def geomloss_to_ott_potentials(
    f: torch.Tensor,
    g: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    eps: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convert GeomLoss-style potentials to OTT-style potentials.

    GeomLoss convention corresponds to a plan:
      P = diag(a) * exp((f+g-C)/eps) * diag(b)
    OTT convention uses:
      P = exp((f_hat+g_hat-C)/eps)
    with:
      f_hat = f + eps*log(a), g_hat = g + eps*log(b).
    """

    loga = log_weights(a)
    logb = log_weights(b)
    eps_f = float(eps)
    return f.float() + eps_f * loga, g.float() + eps_f * logb


def ott_to_geomloss_potentials(
    f_hat: torch.Tensor,
    g_hat: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    eps: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convert OTT-style potentials to GeomLoss-style potentials.

    OTT convention uses:
      P = exp((f_hat+g_hat-C)/eps)
    GeomLoss convention corresponds to a plan:
      P = diag(a) * exp((f+g-C)/eps) * diag(b)
    with:
      f = f_hat - eps*log(a), g = g_hat - eps*log(b).
    """
    loga = log_weights(a)
    logb = log_weights(b)
    eps_f = float(eps)
    return f_hat.float() - eps_f * loga, g_hat.float() - eps_f * logb


def sinkhorn_prelast_potentials_sqeuclid(
    x: torch.Tensor,
    y: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    eps_list: Sequence[float],
    allow_tf32: bool = False,
    use_exp2: bool = True,
    autotune: bool = True,
    block_m: Optional[int] = None,  # Ignored, kept for backward compat
    block_n: Optional[int] = None,  # Ignored, kept for backward compat
    block_k: Optional[int] = None,  # Ignored, kept for backward compat
    num_warps: Optional[int] = None,  # Ignored, kept for backward compat
    num_stages: int = 2,  # Ignored, kept for backward compat
    use_flashstyle: Optional[bool] = None,  # Deprecated, FlashSinkhorn is the only backend
    cost_scale: float = 1.0,  # Cost scaling (1.0 for full, 0.5 for half)
    rho_x: Optional[float] = None,  # Unbalanced OT source penalty
    rho_y: Optional[float] = None,  # Unbalanced OT target penalty
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return prelast potentials (f_grad, g_grad) at final epsilon.

    Args:
        x, y: Point clouds [n, d] and [m, d]
        a, b: Marginal weights [n] and [m]
        eps_list: Epsilon schedule
        allow_tf32: Enable TF32 for matmul
        use_exp2: Use exp2/log2 optimization
        autotune: Enable kernel autotuning
        cost_scale: Cost scaling (1.0 for full ||x-y||², 0.5 for half)
        rho_x, rho_y: Unbalanced OT marginal penalties (None = balanced)

    Returns:
        f_grad, g_grad: Pre-extrapolation potentials at final epsilon
    """
    if use_flashstyle is not None and not use_flashstyle:
        import warnings
        warnings.warn(
            "use_flashstyle=False is deprecated. FlashSinkhorn is now the only backend.",
            DeprecationWarning,
            stacklevel=2,
        )
    f_cost, g_cost, f_grad, g_grad = sinkhorn_flashstyle_symmetric(
        x,
        y,
        a,
        b,
        use_epsilon_scaling=False,
        last_extrapolation=True,
        allow_tf32=allow_tf32,
        use_exp2=use_exp2,
        eps_list=eps_list,
        autotune=autotune,
        return_prelast=True,
        cost_scale=cost_scale,
        rho_x=rho_x,
        rho_y=rho_y,
    )
    del f_cost, g_cost
    return f_grad, g_grad


def hvp_x_sqeuclid_from_potentials(
    x: torch.Tensor,
    y: torch.Tensor,
    f_hat: torch.Tensor,
    g_hat: torch.Tensor,
    A: torch.Tensor,
    *,
    eps: float,
    rho_x: Optional[float] = None,
    rho_y: Optional[float] = None,
    # Cost convention: 1.0 = full ||x-y||² (FlashSinkhorn default), 0.5 = half (GeomLoss default)
    cost_scale: float = 1.0,
    # Selective damping: 1.0=full Hessian, 0.0=PSD-only, 0.5=half indefinite contribution
    # Use <1.0 to improve conditioning when Hessian is indefinite
    lambda_indef: float = 1.0,
    # If True, return (PSD_part, indefinite_part, info) for efficient damping sweep
    return_components: bool = False,
    # Inner Hessian regularization (Schur complement). 1e-5 is empirically stable.
    # Too large (>1e-3) slows convergence, too small (<1e-8) causes numerical issues.
    tau2: float = 1e-5,
    max_cg_iter: int = 300,
    # Tolerances apply to a normalized Schur right-hand side.
    cg_rtol: float = 1e-6,
    cg_atol: float = 1e-6,
    cg_stabilise_every: int = 0,
    preconditioner: str = "auto",
    precond_terms: int = 3,
    use_preconditioner: bool = True,
    allow_tf32: bool = False,
    use_exp2: bool = True,
    block_m: Optional[int] = None,
    block_n: Optional[int] = None,
    block_k: Optional[int] = None,
    num_warps: int = 4,
    num_stages: int = 2,
    use_fused_matvec: bool = False,
    use_batched_cg: bool = False,
    use_compiled_cg: bool = False,
    use_dense_cg: bool = False,
    autotune: bool = True,
    cg_x0: Optional[torch.Tensor] = None,
    cg_backend: Optional[str] = None,
    shift_mode: str = "raw",
    topk: int = 40,
    _plan: Optional[FP64Plan | bool] = None,
    _weights: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, HvpInfo] | Tuple[torch.Tensor, torch.Tensor, HvpInfo]:
    """OTT-Hessian-style HVP w.r.t x using streaming transport primitives.

    Parameters
    ----------
    x : torch.Tensor
        Source points (n, d)
    y : torch.Tensor
        Target points (m, d)
    f_hat : torch.Tensor
        Source OTT-style potential (n,)
    g_hat : torch.Tensor
        Target OTT-style potential (m,)
    A : torch.Tensor
        Input matrix for HVP (n, d)
    eps : float
        Entropy regularization
    rho_x : Optional[float]
        Source marginal KL penalty (None = strict constraint)
    rho_y : Optional[float]
        Target marginal KL penalty (None = strict constraint)
    tau2 : float
        Tikhonov regularization (only used for balanced OT)
    max_cg_iter : int
        Maximum CG iterations
    cg_rtol : float
        Relative CG tolerance
    cg_atol : float
        Absolute tolerance for the unit-norm Schur right-hand side.
    preconditioner : str
        "auto" solves balanced, damped streaming systems in FP64 with a
        stored plan and Jacobi scaling, if the plan (8 n m bytes) takes at
        most half of the free CUDA memory and the iteration budget exceeds
        32. The result is still FP32 and detached. Otherwise it can use the Schur
        diagonal in FP32 and retry in tiled FP64, when each sweep needs at
        most 64 tiles of 256 by 4096 pairs. "none", "jacobi" and "neumann"
        stay in FP32 and do not store the plan.
        "topk" solves balanced systems in FP64 with a Chebyshev polynomial of
        the overlaps between targets, estimated from the ``topk`` largest entries
        of each plan row. It returns FP64 when A is FP64. It stores the plan when
        using cg_backend="dense" or if it fits within half the estimated
        free CUDA memory. Automatic caching can fall back to recomputation.
    shift_mode : str
        "raw" adds eps * tau2 * I to the target Schur complement, "mass" adds
        eps * tau2 * diag(P.T 1). A raw shift perturbs small targets more.
        "mass" requires preconditioner="topk" (topk=1 gives Jacobi scaling).
        Top-k requires balanced transport and finite active masses of at
        least max(1e-12, eps * 1e-10). With a mass shift or without a shift
        its CG uses inverse-square-root mass scaling.
        cg_x0 is always supplied in physical target potential units.
    topk : int
        Entries kept per plan row for preconditioner="topk".
    cg_backend : str, optional
        "streaming", "batched", "compiled" or "dense". Dense materializes
        the plan in O(nm) memory. Legacy flags are mutually exclusive.
        The legacy fused flag uses two ordered streaming kernels.
    """
    legacy = [name for flag, name in (
        (use_dense_cg, "dense"), (use_batched_cg, "batched"), (use_compiled_cg, "compiled"),
        (use_fused_matvec, "streaming"),
    ) if flag]
    if len(legacy) + (cg_backend is not None) > 1:
        raise ValueError("Choose only one CG backend.")
    backend = legacy[0] if legacy else ("streaming" if cg_backend is None else cg_backend)
    if backend not in ("streaming", "batched", "compiled", "dense"):
        raise ValueError("Unknown CG backend.")
    mode = str(preconditioner).lower() if use_preconditioner else "none"
    preconditioner_is_auto = mode == "auto"
    if mode not in ("auto", "none", "jacobi", "neumann", "topk") or precond_terms < 0:
        raise ValueError("Use auto, none, jacobi, neumann or topk with nonnegative precond_terms.")
    if shift_mode not in ("raw", "mass"):
        raise ValueError("shift_mode must be raw or mass.")
    if shift_mode == "mass" and mode != "topk":
        raise ValueError('shift_mode="mass" requires preconditioner="topk". Use topk=1 for Jacobi scaling.')
    if mode == "topk" and not (rho_x is None and rho_y is None):
        raise ValueError("Top-k preconditioning requires balanced transport.")
    if mode == "topk":
        validate_iterations(topk, "topk")
    if mode == "auto" and (backend != "streaming" or rho_x is not None or rho_y is not None or tau2 == 0):
        mode = "none"
    if backend in ("batched", "compiled") and (mode != "none" or cg_stabilise_every):
        raise ValueError("Preconditioning and residual restarts require streaming or dense CG.")
    if any(v is not None and (not math.isfinite(v) or v <= 0) for v in (rho_x, rho_y)):
        raise ValueError("Marginal penalties must be positive and finite.")
    if any(not math.isfinite(v) or v < 0 for v in (tau2, max_cg_iter, cg_atol, cg_rtol, cg_stabilise_every)):
        raise ValueError("Damping, iteration limits and CG tolerances must be nonnegative.")
    solve = dict(
        backend=backend, rho_x=rho_x, rho_y=rho_y, tau2=tau2, lambda_indef=lambda_indef,
        return_components=return_components, max_cg_iter=max_cg_iter, cg_rtol=cg_rtol, cg_atol=cg_atol,
        cg_stabilise_every=cg_stabilise_every, mode=mode, precond_terms=precond_terms, cg_x0=cg_x0,
        mass_shift=shift_mode == "mass", topk=int(topk), weights=_weights,
    )
    if mode == "auto" and max_cg_iter > _AUTO_MIN_BUDGET and _plan is not False:
        with torch.no_grad():
            stored = _plan or _stored_plan(x, y, f_hat, g_hat, eps=eps, cost_scale=cost_scale)
            products = None
            if stored is not None:
                try:
                    *products, info = _hvp_from_plan(stored, A, **dict(solve, mode="topk", topk=1))
                    products = [part.float() for part in products]
                except torch.cuda.OutOfMemoryError:
                    if _plan is not None:
                        raise  # the caller must not change its operator midway
                    products = None
        # Leave the exception handler before falling back to release its traceback.
        del stored
        if products is not None:
            return (*products, replace(info, cg_fp64_iters=info.cg_iters))
    if mode == "topk":
        with torch.no_grad():
            plan = _plan or FP64Plan(x, y, f_hat, g_hat, eps=eps, cost_scale=cost_scale,
                                     cache=True if backend == "dense" else None)
            try:
                *products, info = _hvp_from_plan(plan, A, **solve)
            except torch.cuda.OutOfMemoryError:
                if not plan.auto_cache or plan.P is None:
                    raise
                plan.P = None
                products = None
            # Leave the exception handler before retrying to release its traceback.
            if products is None:
                *products, info = _hvp_from_plan(plan, A, **solve)
        dtype = torch.float64 if A.dtype == torch.float64 else torch.float32
        return (*(part.to(dtype) for part in products), info)
    plan = TransportPlan(x, y, f_hat, g_hat, eps=eps, cost_scale=cost_scale, dense=backend == "dense",
                         allow_tf32=allow_tf32, use_exp2=use_exp2, autotune=autotune,
                         block_m=block_m, block_n=block_n, block_k=block_k, num_warps=num_warps,
                         num_stages=num_stages)
    if preconditioner_is_auto:
        # Like the stored path. Triton products have no backward, so a graph through A would be incomplete.
        with torch.no_grad():
            return _hvp_from_plan(plan, A, **solve)
    return _hvp_from_plan(plan, A, **solve)


def _stored_plan(x, y, f_hat, g_hat, *, eps, cost_scale):
    """The FP64 plan for preconditioner="auto", or None if it does not fit or an active point has too little mass."""
    if not x.is_cuda:
        return None
    try:
        if not fits_in_memory(x.device, len(x) * len(y)):
            return None
        plan = FP64Plan(x.detach(), y.detach(), f_hat.detach(), g_hat.detach(), eps=eps, cost_scale=cost_scale,
                        cache=True)
        # The solve reuses these marginals, so it cannot reject masses that pass here.
        plan.marginals = plan.apply(torch.ones_like(plan.g), 1), plan.apply(torch.ones_like(plan.f), 0)
        return plan if _enough_mass(plan, *plan.marginals) else None
    except torch.cuda.OutOfMemoryError:
        return None


def _enough_mass(plan, a_hat, b_hat):
    """Whether both supports are nonempty and each active point has the mass that Top-k needs."""
    floor = _mass_floor(plan.eps)
    bad_x = plan.active_x & (~torch.isfinite(a_hat) | (a_hat < floor))
    bad_y = plan.active_y & (~torch.isfinite(b_hat) | (b_hat < floor))
    return not bool(bad_x.any() | bad_y.any() | ~plan.active_x.any() | ~plan.active_y.any())


def _mass_floor(eps):
    return max(1e-12, float(eps) * 1e-10)


def _hvp_from_plan(plan, A, *, backend, rho_x, rho_y, tau2, max_cg_iter, cg_rtol, cg_atol,
                   lambda_indef=1., return_components=False, cg_stabilise_every=0,
                   mode="none", precond_terms=3, cg_x0=None, previous_step=None,
                   mass_shift=False, topk=40, weights=None):
    x, y = plan.x, plan.y
    eps_f, cost_scale = plan.eps, plan.cost_scale
    if A.shape != x.shape or A.device != x.device:
        raise ValueError("A must have the shape and device of x.")
    if cg_x0 is not None and (cg_x0.shape != (len(y),) or cg_x0.device != x.device):
        raise ValueError("cg_x0 must have one entry per target on the input device.")
    A = A.to(x.dtype).masked_fill(~plan.active_x[:, None], 0.)
    a_hat, b_hat = getattr(plan, "marginals", None) or (
        plan.apply(torch.ones_like(plan.g), 1), plan.apply(torch.ones_like(plan.f), 0))
    is_balanced = rho_x is None and rho_y is None
    floor = _mass_floor(eps_f)
    marginal_l1 = None
    if weights is not None:
        errors = torch.stack([(w_hat - w).abs().sum() / w.sum() for w_hat, w in zip((a_hat, b_hat), weights)])
        marginal_l1 = float(errors.amax())
    diag_x = a_hat.clamp_min(floor) * (1. if rho_x is None else 1. + eps_f / rho_x)
    denom = b_hat.clamp_min(floor) * (1. if rho_y is None else 1. + eps_f / rho_y)
    if mode == "topk":
        if not _enough_mass(plan, a_hat, b_hat):
            raise ValueError(
                "Top-k requires nonempty support and finite positive mass "
                f"of at least {floor:g} at every active point."
            )
    # Top-k can solve for u = root * z, where the mass-weighted shift is a
    # multiple of I and the constant mode becomes root. Without a shift both
    # systems agree. None keeps the original variables.
    root = None
    if mode == "topk" and (mass_shift or tau2 == 0):
        root = torch.where(plan.active_y, denom.sqrt(), 1.)
    if is_balanced:
        denom = denom + eps_f * tau2 * (denom if mass_shift else 1.)
    # On inactive sites both coupling and RHS vanish. Give these decoupled
    # equations a unit diagonal so preconditioning cannot amplify roundoff.
    diag_x = torch.where(plan.active_x, diag_x, 1.)
    denom = torch.where(plan.active_y, denom, 1.)

    vec1 = (x * A).sum(1)
    Py = plan.apply(y, 1)
    x1 = (2 * cost_scale) * (a_hat * vec1 - (A * Py).sum(1))
    y1 = x1 / diag_x
    if mode == "topk":
        # The source part of dC is constant on each row and cancels.
        # Center A_i @ y_j at the dominant edge before subtracting the mean.
        rhs = torch.zeros_like(b_hat)
        # Remove common feature offsets before the dot product too.
        inactive = ~plan.active_y[:, None]
        origin = y.masked_fill(inactive, torch.inf).amin(0).clamp_min_(0.)
        origin += y.masked_fill(inactive, -torch.inf).amax(0).clamp_max_(0.)
        centered_y = y - origin
        for i, _, tile in plan.tiles():
            flux = A[i] @ centered_y.T
            pivot = tile.argmax(1, keepdim=True)
            flux.sub_(flux.gather(1, pivot)).mul_(tile)
            flux.addcmul_(tile, (-flux.sum(1) / diag_x[i])[:, None])
            rhs.add_(flux.sum(0), alpha=-2 * cost_scale)
            del flux, tile
    else:
        PT_A = plan.apply(A, 0)
        x2 = (2 * cost_scale) * (plan.apply(vec1, 0) - (y * PT_A).sum(1))
        rhs = x2 - plan.apply(y1, 0)

    def schur(v, exact=mode == "topk", *, physical_start=None):
        if root is not None:
            v = v / root
        if exact:
            # Sum centered edge fluxes and keep the shift separate, which avoids
            # subtracting nearly equal terms. CG uses the faster product below.
            out = (eps_f * tau2) * v
            if mass_shift:
                out.mul_(b_hat)
            # Row differences are gauge invariant. At a warm start, use the
            # supplied differences before mass scaling can split equal entries.
            if physical_start is not None:
                v = physical_start.masked_fill(~plan.active_y, 0.)
            for _, flux in plan.row_flux(v, diag_x):
                out.add_(flux.sum(0))
                del flux
        else:
            out = denom * v - plan.coupling(v, diag_x)
        return out if root is None else out / root

    if root is not None:
        gauge = root * plan.active_y
        gauge = gauge / gauge.norm()
        rhs = rhs / root

    # In normalized coordinates the balanced constant mode is sqrt(w).
    # Project out roundoff in this mode, including the nullspace at tau2=0.
    active_count = plan.active_y.sum().clamp_min(1) if is_balanced else None

    def project(v):
        if not is_balanced:
            return v
        if root is not None:
            active_v = torch.where(plan.active_y, v, 0.)
            return active_v - gauge * (gauge @ active_v)
        # Only active target sites belong to the balanced constant mode.
        active_v = torch.where(plan.active_y, v, 0.)
        return active_v - plan.active_y * (active_v.sum() / active_count)

    # The projected system is singular along the constant mode. Below the rounding floor, FP32 CG drifted along it
    # until the solution was lost. Give that mode the mean active target mass plus the shift as its curvature.
    # It does not change the solution, because the right-hand side has no component there.
    pin = b_hat.sum() / active_count + eps_f * tau2 if is_balanced and x.dtype == torch.float32 else None

    def constant_part(v):
        # Not v - project(v): that difference is mostly rounding.
        return plan.active_y * (torch.where(plan.active_y, v, 0.).sum() / active_count)

    def linear_op(v, exact=False):
        out = project(schur(project(v), exact))
        return out if pin is None else out + pin * constant_part(v)

    if mode == "auto" and (max_cg_iter <= _AUTO_MIN_BUDGET or not TiledFP64Plan.within_auto_budget(len(x), len(y))):
        mode = "none"

    if mode in ("auto", "schur"):
        # Invert the true Schur diagonal on the mean-zero subspace.
        # The damping is a lower bound on the balanced diagonal.
        diagonal = plan.schur_diagonal(diag_x, denom).clamp_min(eps_f * tau2)
        inv = diagonal.reciprocal().masked_fill(~plan.active_y, 0.)
        projection_weights = inv / inv.sum().clamp_min(torch.finfo(inv.dtype).tiny)
    if mode == "topk":
        # One setup serves every direction at a fixed plan, shift and width.
        key = (float(tau2), bool(mass_shift), topk)
        if getattr(plan, "topk_setup", (None,))[0] != key:
            plan.topk_setup = key, topk_preconditioner(
                plan, diag_x, b_hat, torch.ones_like(b_hat) if root is None else root.square(),
                eps_f * tau2, k=topk)
        sparse = plan.topk_setup[1]

    def projected_precondition(v):
        if mode == "topk":
            return sparse(v)
        if mode in ("auto", "schur"):
            t = v * inv
            return t - projection_weights * t.sum()
        # PCG on S with M^-1 = sum_k (D^-1 K)^k D^-1, K=P.T diag_x^-1 P.
        # Each term is symmetric. Jacobi is just the zeroth term.
        term = project(v) / denom
        result = term
        if mode == "neumann":
            for _ in range(precond_terms):
                term = plan.coupling(term, diag_x) / denom
                result = result + term
        return project(result)

    def precondition(v):
        z = projected_precondition(v)
        # Invert the added curvature too. Otherwise the search directions lose the mode that the operator now sees.
        return z if pin is None else z + constant_part(v) / pin

    # Apply the same projection to the solve, warm start and convergence
    # test. With one active target the subspace is exactly zero-dimensional.
    def residual_norm(v):
        if mode != "topk":
            return v.norm()
        # Keep ordinary norms unchanged and protect small and large squares.
        peak = v.abs().amax()
        limits = torch.finfo(v.dtype)
        extreme = (peak < limits.tiny ** .25) | (peak > limits.max ** .25)
        unit = torch.where(extreme & (peak > 0) & torch.isfinite(peak), peak, 1.)
        return (v / unit).norm() * unit

    projected_rhs = project(rhs)
    rhs_norm = residual_norm(projected_rhs)
    norm = float(rhs_norm)
    scale = torch.where(rhs_norm > 0, rhs_norm, 1.)
    initial = initial_error = None
    if cg_x0 is not None:
        guess = cg_x0.to(x.dtype)
        if root is not None:
            # Remove a common offset before mass scaling only if subtraction
            # is exact on the active range. Preserve signed, centered starts.
            pivot = guess.gather(0, plan.active_y.int().argmax().view(1))
            delta = guess - pivot
            radius = delta.abs().masked_fill(~plan.active_y, 0.).amax()
            guess = torch.where(radius <= .5 * pivot.abs(), delta, guess)
        initial = project(guess if root is None else guess * root)
        initial_error = project(rhs - schur(initial, physical_start=guess))
    init_norm = norm if initial is None else float(residual_norm(initial_error))
    tolerance = max(cg_atol * norm, cg_rtol * init_norm)
    budget = min(_AUTO_FP32_STEPS, max_cg_iter // 2) if mode == "auto" else max_cg_iter
    x0 = None if initial is None else initial / scale
    options = dict(x0=x0, max_iter=budget, rtol=cg_rtol, atol=cg_atol)
    if previous_step is not None and norm > 0:
        # Re-evaluating sharply peaked plans in FP64 can change the system.
        # Keep the FP32 iterate only when it improves the starting residual
        # and the change in residual is smaller than the FP32 residual itself.
        candidate, prior_error = previous_step
        candidate = project(candidate.to(x.dtype))
        checked = project(rhs - schur(candidate))
        if bool((checked.norm() < init_norm) & ((checked - prior_error).norm() < prior_error.norm())):
            # Keep the tolerance relative to the original user-provided start.
            options.update(x0=candidate / scale, rtol=0., atol=tolerance / norm)
    # For a Top-k warm start solve for a correction. This uses the centered
    # initial residual in CG and avoids subtracting the large start again.
    correction = mode == "topk" and initial is not None and norm > 0
    if correction:
        projected_rhs = initial_error
        scale = init_norm or 1.
        options.update(x0=None, rtol=0., atol=tolerance / scale)
    normalized_rhs = projected_rhs / scale
    # FP32 leaves rounding along the constant mode that no iteration removes,
    # so only the FP64 path is held to the full residual.
    active = int(active_count) if mode == "topk" else 0
    require_full = mode == "topk" and active > 1
    # Use the shift as a lower bound to estimate when the subtraction in the
    # faster product cannot resolve the tolerance, as in the potential adjoint.
    weight = b_hat if root is None else b_hat / root.square()
    exact_cg = mode == "topk" and not (active > 2 and max_cg_iter > 1 and cg_rtol * eps_f * tau2
                                       > torch.finfo(rhs.dtype).eps * float(weight.amax()))

    def solve(exact, **options):
        if norm == 0.:
            return torch.zeros_like(rhs), CGInfo(True, 0, 0., init_norm)
        if backend in ("batched", "compiled", "dense") and mode == "none" and not cg_stabilise_every:
            return device_cg(linear_op, normalized_rhs, compile_steps=backend == "compiled", **options)
        return conjugate_gradient(
            lambda v: linear_op(v, exact), normalized_rhs, preconditioner=None if mode == "none" else precondition,
            stabilise_every=cg_stabilise_every, check_preconditioner=mode == "topk", **options,
        )

    def check(u):
        # Recompute in original units, after rescaling the returned solution.
        # Keep the discarded component visible without asking CG to reduce it.
        z2 = project(u) * scale
        if correction:
            z2 = z2 + initial
        error = rhs - schur(z2)
        if not is_balanced:
            residual = float(residual_norm(error))
            return z2, error, residual, residual, 0., norm, residual
        projected_error = project(error)
        residual, solved, discarded, full_norm = torch.stack((
            residual_norm(error), residual_norm(projected_error),
            residual_norm(error - projected_error), residual_norm(rhs),
        )).tolist()
        return z2, projected_error, residual, solved, discarded, full_norm, residual if require_full else solved

    u, cg_info = solve(exact_cg, **options)
    z2, projected_error, residual, solved_residual, discarded, full_norm, checked_residual = check(u)
    resumable = cg_info.cg_converged or (mode == "topk" and not exact_cg and math.isfinite(checked_residual))
    if (norm > 0 and mode != "auto" and resumable and checked_residual > tolerance > 0
            and cg_info.cg_iters < max_cg_iter):
        # CG met the tolerance on the normalized system, but rounding put the
        # residual in original units above it. Continue from the solution
        # toward half the tolerance, within the same iteration budget.
        resumed, more = solve(mode == "topk", x0=u, max_iter=max_cg_iter - cg_info.cg_iters, rtol=0.,
                              atol=0.5 * tolerance / (scale if correction else norm))
        checked = check(resumed)
        cg_info = replace(more, cg_iters=cg_info.cg_iters + more.cg_iters)
        if checked[-1] < checked_residual:
            z2, projected_error, residual, solved_residual, discarded, full_norm, checked_residual = checked
    relative = residual / full_norm if full_norm else (0. if residual == 0 else math.inf)

    confirmed = (not cg_info.breakdown and math.isfinite(residual) and math.isfinite(tolerance)
                 and checked_residual <= tolerance)
    if mode == "auto" and not confirmed:
        # Rebuild both the RHS and the final contraction at the same higher
        # precision. Refining only z leaves cancellation in the returned HVP.
        # Avoid keeping every pairwise tile alive in an autograd graph.
        # This explicit second derivative does not support another backward.
        with torch.no_grad():
            *products, refined = _hvp_from_plan(
                TiledFP64Plan(plan), A, backend=backend, rho_x=rho_x, rho_y=rho_y, tau2=tau2,
                max_cg_iter=max_cg_iter - cg_info.cg_iters, cg_atol=cg_atol, cg_rtol=cg_rtol,
                lambda_indef=lambda_indef, return_components=return_components,
                cg_stabilise_every=cg_stabilise_every, mode="schur", cg_x0=cg_x0,
                previous_step=None if cg_info.breakdown else (z2, projected_error), weights=weights,
            )
        info = replace(refined, cg_iters=cg_info.cg_iters + refined.cg_iters,
                       cg_fp64_iters=refined.cg_iters)
        return (*(part.float() for part in products), info)

    if root is not None:
        z2 = z2 / root
    vec2_z = plan.apply(z2, 1)
    z1 = y1 - vec2_z / diag_x
    Py_z2 = plan.apply(y, 1, scale=z2)
    RTz = (2 * cost_scale) * (
        x * (a_hat * z1)[:, None] - Py * z1[:, None] + x * vec2_z[:, None] - Py_z2
    )
    Mat1 = (2 * cost_scale) * a_hat[:, None] * A
    Mat2 = (-4 * cost_scale**2 / eps_f) * x * (vec1 * a_hat)[:, None]
    Mat3 = (4 * cost_scale**2 / eps_f) * Py * vec1[:, None]
    Mat4 = (4 * cost_scale**2 / eps_f) * x * (Py * A).sum(1)[:, None]
    Mat5 = plan.mat5(A)

    # Selective damping: PSD_part + lambda_indef * indefinite_part
    # - RTz/eps + Mat1 is always PSD (implicit term + positive diagonal)
    # - Mat2+Mat3+Mat4+Mat5 contains negative covariance terms (indefinite)
    # - lambda_indef=1.0: full Hessian (may have negative eigenvalues)
    # - lambda_indef<1.0: reduce indefinite contribution to improve conditioning
    # - lambda_indef=0.0: PSD-only (Gauss-Newton-like, but poor approximation)
    indefinite_part = Mat2 + Mat3 + Mat4 + Mat5

    info = HvpInfo(
        cg_converged=confirmed,
        cg_projected_residual=solved_residual,
        cg_discarded_residual=discarded,
        cg_iters=cg_info.cg_iters,
        cg_residual=residual,
        cg_initial_residual=init_norm,
        cg_relative_residual=relative,
        cg_tolerance=tolerance,
        diagnostic_msg=cg_info.breakdown,
        topk_degree=sparse.degree if mode == "topk" else 0,
        topk_fallback=sparse.fallback if mode == "topk" else "",
        marginal_l1=marginal_l1,
    )

    if mode == "topk" and not return_components:
        # Cancel the cost moments before adding the diagonal term.
        return (RTz / eps_f + lambda_indef * indefinite_part) + Mat1, info

    PSD_part = RTz / eps_f + Mat1
    if return_components:
        # Return components separately for efficient damping sweep
        # Caller can combine as: hvp = PSD_part + lambda_indef * indefinite_part
        return PSD_part, indefinite_part, info

    # Standard return: combined HVP
    if lambda_indef == 1.0:
        hvp = PSD_part + indefinite_part
    else:
        hvp = PSD_part + lambda_indef * indefinite_part

    return hvp, info


def hvp_x_sqeuclid(
    x: torch.Tensor,
    y: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A: torch.Tensor,
    *,
    eps_list: Sequence[float],
    cost_scale: float = 1.,
    tau2: float = 1e-5,
    max_cg_iter: int = 300,
    cg_rtol: float = 1e-6,
    cg_atol: float = 1e-6,
    cg_stabilise_every: int = 0,
    preconditioner: str = "auto",
    precond_terms: int = 3,
    use_preconditioner: bool = True,
    allow_tf32: bool = False,
    use_exp2: bool = True,
    autotune: bool = True,
    block_m: Optional[int] = None,
    block_n: Optional[int] = None,
    block_k: Optional[int] = None,
    num_warps: Optional[int] = None,
    num_stages: int = 2,
    shift_mode: str = "raw",
    topk: int = 40,
) -> Tuple[torch.Tensor, HvpInfo]:
    """End-to-end HVP: solve prelast potentials then compute H@A (w.r.t x). Balanced OT only."""

    eps = float(eps_list[-1])
    f_grad, g_grad = sinkhorn_prelast_potentials_sqeuclid(
        x,
        y,
        a,
        b,
        eps_list=eps_list,
        cost_scale=cost_scale,
        allow_tf32=allow_tf32,
        use_exp2=use_exp2,
        autotune=autotune,
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    f_hat, g_hat = geomloss_to_ott_potentials(f_grad, g_grad, a, b, eps=eps)

    return hvp_x_sqeuclid_from_potentials(
        x,
        y,
        f_hat,
        g_hat,
        A,
        eps=eps,
        cost_scale=cost_scale,
        tau2=tau2,
        max_cg_iter=max_cg_iter,
        cg_rtol=cg_rtol,
        cg_atol=cg_atol,
        cg_stabilise_every=cg_stabilise_every,
        preconditioner=preconditioner,
        precond_terms=precond_terms,
        use_preconditioner=use_preconditioner,
        allow_tf32=allow_tf32,
        use_exp2=use_exp2,
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        autotune=autotune,
        num_warps=int(num_warps or 4),
        num_stages=num_stages,
        shift_mode=shift_mode,
        topk=topk,
    )


@torch.no_grad()
def inverse_hvp_x_sqeuclid_from_potentials(
    x: torch.Tensor,
    y: torch.Tensor,
    f_hat: torch.Tensor,
    g_hat: torch.Tensor,
    gr: torch.Tensor,
    *,
    eps: float,
    rho_x: Optional[float] = None,
    rho_y: Optional[float] = None,
    tau2: float = 1e-5,
    cost_scale: float = 1.,
    autotune: bool = True,
    max_outer_iter: int = 100,
    outer_rtol: float = 1e-6,
    outer_atol: float = 1e-6,
    max_inner_iter: int = 100,
    inner_rtol: Optional[float] = None,
    inner_atol: Optional[float] = None,
    cg_stabilise_every: int = 0,
    preconditioner: str = "auto",
    precond_terms: int = 3,
    use_preconditioner: bool = True,
    allow_tf32: bool = False,
    use_exp2: bool = True,
    block_m: Optional[int] = None,
    block_n: Optional[int] = None,
    block_k: Optional[int] = None,
    num_warps: int = 4,
    num_stages: int = 2,
    shift_mode: str = "raw",
    topk: int = 40,
) -> Tuple[torch.Tensor, HvpInfo]:
    """Solve H @ z = gr for z, i.e., compute z = H⁻¹ @ gr (inverse HVP).

    Requires a positive definite coordinate Hessian. CG stops on nonpositive
    curvature. Use implicit_grad_x for derivatives of a loss on the potentials.
    The result is detached.

    Parameters
    ----------
    x : torch.Tensor
        Source points (n, d)
    y : torch.Tensor
        Target points (m, d)
    f_hat : torch.Tensor
        Source OTT-style potential (n,)
    g_hat : torch.Tensor
        Target OTT-style potential (m,)
    gr : torch.Tensor
        Input gradient/vector to solve for (n, d) - the RHS of H @ z = gr
    eps : float
        Entropy regularization
    rho_x : Optional[float]
        Source marginal KL penalty (None = strict constraint)
    rho_y : Optional[float]
        Target marginal KL penalty (None = strict constraint)
    tau2 : float
        Tikhonov regularization
    max_outer_iter : int
        Maximum CG iterations for the outer solve (H @ z = gr)
    outer_rtol : float
        Relative tolerance for outer CG
    outer_atol : float
        Absolute tolerance for outer CG
    max_inner_iter : int
        Maximum CG iterations for HVP's internal Schur complement solve
    inner_rtol : float, optional
        Relative tolerance for inner CG. Default 1e-6, or 1e-8 for "topk", which
        solves in FP64. FP32 residual checks often fail at 1e-8. With "auto", eligible
        balanced problems then retry in FP64. If an inner solve still fails, the
        result is unconfirmed and may be inaccurate.
    inner_atol : float, optional
        Absolute tolerance for inner CG, applied to a normalized right-hand side.
        Same defaults as inner_rtol.
    preconditioner : str
        Preconditioner of the inner solves, as in hvp_x_sqeuclid_from_potentials

    Returns
    -------
    z : torch.Tensor
        Solution z = H⁻¹ @ gr, shape (n, d)
    info : HvpInfo
        Convergence information for the outer CG solve

    Notes
    -----
    A failed inner solve also marks the outer result as unconfirmed.
    """
    if x.ndim != 2 or y.ndim != 2 or gr.ndim != 2:
        raise ValueError("x, y, gr must be 2D tensors.")
    if not x.is_cuda or not y.is_cuda or not f_hat.is_cuda or not g_hat.is_cuda:
        raise ValueError("inverse_hvp_x_sqeuclid_from_potentials requires CUDA tensors.")
    n, d = x.shape
    m, d2 = y.shape
    if d != d2 or gr.shape != (n, d):
        raise ValueError("Shapes must satisfy x:(n,d), y:(m,d), gr:(n,d).")

    # Flatten gr for CG (CG works with 1D vectors)
    gr_flat = gr.float().reshape(-1)

    failed_inner = 0
    # Top-k and auto store the plan and their setup on this object, so build it once.
    shared = None
    mode = str(preconditioner).lower() if use_preconditioner else "none"
    is_topk = mode == "topk"
    if is_topk:
        shared = FP64Plan(x.detach(), y.detach(), f_hat.detach(), g_hat.detach(), eps=eps, cost_scale=cost_scale)
    elif shift_mode == "mass":
        raise ValueError('shift_mode="mass" requires preconditioner="topk" and use_preconditioner=True.')
    elif mode == "auto" and rho_x is None and rho_y is None and tau2 > 0 and max_inner_iter > _AUTO_MIN_BUDGET:
        # Decide once. False keeps every inner solve on the path without a stored plan.
        shared = _stored_plan(x, y, f_hat, g_hat, eps=eps, cost_scale=cost_scale) or False
    inner_tol = 1e-8 if is_topk else 1e-6  # Top-k always solves in FP64
    inner_rtol = inner_tol if inner_rtol is None else inner_rtol
    inner_atol = inner_tol if inner_atol is None else inner_atol

    def hvp_matvec(v_flat: torch.Tensor) -> torch.Tensor:
        """Compute H @ v using our HVP function."""
        v = v_flat.reshape(n, d)
        nonlocal failed_inner
        hvp_result, inner = hvp_x_sqeuclid_from_potentials(
            x, y, f_hat, g_hat, v,
            eps=eps,
            rho_x=rho_x,
            rho_y=rho_y,
            tau2=tau2,
            cost_scale=cost_scale,
            autotune=autotune,
            max_cg_iter=max_inner_iter,
            cg_rtol=inner_rtol,
            cg_atol=inner_atol,
            cg_stabilise_every=cg_stabilise_every,
            preconditioner=preconditioner,
            precond_terms=precond_terms,
            use_preconditioner=use_preconditioner,
            allow_tf32=allow_tf32,
            use_exp2=use_exp2,
            block_m=block_m,
            block_n=block_n,
            block_k=block_k,
            num_warps=num_warps,
            num_stages=num_stages,
            shift_mode=shift_mode,
            topk=topk,
            _plan=shared,
        )
        failed_inner += int(not inner.cg_converged)
        return hvp_result.reshape(-1)

    def solve_outer():
        # Solve H @ z = gr using CG
        return conjugate_gradient(
            hvp_matvec,
            gr_flat,
            max_iter=max_outer_iter,
            rtol=outer_rtol,
            atol=outer_atol,
            preconditioner=None,
            stabilise_every=cg_stabilise_every,
        )

    solved = None
    try:
        solved = solve_outer()
    except torch.cuda.OutOfMemoryError:
        if mode != "auto" or not shared:
            raise
    if solved is None:
        # Start over without the stored plan, so that all products use one operator.
        shared, failed_inner = False, 0
        solved = solve_outer()
    z_flat, cg_info = solved

    z = z_flat.reshape(n, d)
    return z, HvpInfo(
        cg_converged=cg_info.cg_converged and not failed_inner,
        cg_projected_residual=cg_info.cg_residual,
        cg_tolerance=max(outer_atol, outer_rtol * cg_info.cg_initial_residual),
        cg_relative_residual=(cg_info.cg_residual / cg_info.cg_initial_residual
                              if cg_info.cg_initial_residual else 0.),
        hit_neg_curv=cg_info.breakdown == "nonpositive curvature",
        diagnostic_msg=" ".join(filter(None, [cg_info.breakdown,
                                f"{failed_inner} unconfirmed inner solves" if failed_inner else ""])),
        cg_iters=int(cg_info.cg_iters),
        cg_residual=float(cg_info.cg_residual),
        cg_initial_residual=float(cg_info.cg_initial_residual),
    )
