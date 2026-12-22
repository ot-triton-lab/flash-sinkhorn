"""Implicit gradient computation for differentiating through Sinkhorn.

The default uses FlashSinkhorn's streaming kernels. Top-k uses FP64 row
tiles, sparse overlaps and an optional dense plan cache.

The implicit gradient uses the Implicit Function Theorem (IFT):
1. At convergence: F(f*, g*, x) = 0 (optimality conditions)
2. By IFT: ∂L/∂x = -(∂F/∂x)^T @ (∂F/∂z)^{-T} @ [∂L/∂f; ∂L/∂g]

This requires solving a linear system with the Jacobian of the optimality
conditions, which has the same Schur complement structure as the HVP.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral
from typing import Optional, Tuple

import torch

from .cg import conjugate_gradient
from .kernels._topk import FP64Plan, solve_target
from .kernels.sinkhorn_triton_apply_sqeuclid import (
    apply_plan_vec_flashstyle,
    apply_plan_mat_flashstyle,
)


@dataclass(frozen=True)
class ImplicitGradInfo:
    cg_converged: bool
    cg_iters: int
    cg_residual: float
    topk_degree: int = 0
    topk_fallback: str = ""


def _check_gauge(grad_f, grad_g):
    """Allow FP32 roundoff when signed upstream values nearly cancel."""
    f, g = grad_f.double(), grad_g.double()
    mismatch = (f.sum() - g.sum()).abs()
    scale = f.abs().sum() + g.abs().sum()
    if not (torch.isfinite(scale) & (mismatch <= 8 * torch.finfo(torch.float32).eps * scale)):
        raise ValueError("Balanced implicit differentiation requires sum(grad_f) == sum(grad_g).")


def implicit_grad_x_from_potentials(
    x: torch.Tensor,
    y: torch.Tensor,
    f_hat: torch.Tensor,
    g_hat: torch.Tensor,
    grad_f: torch.Tensor,
    grad_g: torch.Tensor,
    *,
    eps: float,
    log_a: Optional[torch.Tensor] = None,
    log_b: Optional[torch.Tensor] = None,
    cost_scale: float = 1.0,
    tau2: float = 1e-5,
    max_cg_iter: int = 100,
    cg_rtol: float = 1e-6,
    cg_atol: float = 1e-6,
    allow_tf32: bool = False,
    use_exp2: bool = True,
    autotune: bool = True,
    preconditioner: str = "none",
    topk: int = 40,
    shift_mode: str = "raw",
) -> Tuple[torch.Tensor, ImplicitGradInfo]:
    """Compute implicit gradient ∂L/∂x via IFT. Balanced OT only.

    This is equivalent to what OTT-JAX's ImplicitDiff computes.

    Parameters
    ----------
    x : torch.Tensor
        Source points (n, d)
    y : torch.Tensor
        Target points (m, d)
    f_hat : torch.Tensor
        Shifted source potential (n,). For FlashStyle: f_hat = f - cost_scale * ||x||^2
    g_hat : torch.Tensor
        Shifted target potential (m,). For FlashStyle: g_hat = g - cost_scale * ||y||^2
    grad_f : torch.Tensor
        Gradient of loss w.r.t. f potential (n,)
    grad_g : torch.Tensor
        Gradient of loss w.r.t. g potential (m,)
    eps : float
        Entropy regularization
    log_a : Optional[torch.Tensor]
        Log source weights log(a), shape (n,). Defaults to uniform.
    log_b : Optional[torch.Tensor]
        Log target weights log(b), shape (m,). Defaults to uniform.
    cost_scale : float
        Scaling for squared Euclidean cost. 1.0 = ||x-y||^2, 0.5 = ||x-y||^2/2 (GeomLoss).
    tau2 : float
        Tikhonov regularization for numerical stability
    preconditioner : str
        "none", or "topk" to solve in FP64 with the sparse Chebyshev preconditioner
        of ``hvp_x_sqeuclid_from_potentials``. "topk" also runs on the CPU, and
        returns FP64 when grad_f and grad_g are FP64.
    topk : int
        Entries kept per plan row by "topk".
    shift_mode : str
        "raw" adds eps * tau2 * I to the target system multiplied by eps.
        With "topk", "mass" weights this shift by the realized target masses.
        Top-k divides the residual by the square roots of the target masses
        for a mass shift or for tau2=0. Tolerances and cg_residual use the
        original Jacobian units after correcting roundoff in the RHS total.

    Returns
    -------
    grad_x : torch.Tensor
        Implicit gradient ∂L/∂x, shape (n, d)
    info : ImplicitGradInfo
        Convergence information

    Notes
    -----
    The implicit gradient is computed via the Implicit Function Theorem.
    At convergence, the optimality conditions F(f, g, x) = 0 hold:
        F_f = r - a = 0  (row sum constraint, r = P @ 1)
        F_g = c - b = 0  (col sum constraint, c = P^T @ 1)

    The Jacobian of F w.r.t. z = (f, g) is:
        ∂F/∂z = [[∂r/∂f, ∂r/∂g], [∂c/∂f, ∂c/∂g]]
              = [[diag(r)/eps, P/eps], [P^T/eps, diag(c)/eps]]

    Note: All off-diagonal blocks are POSITIVE since ∂P/∂f > 0 and ∂P/∂g > 0.
    The matrix is symmetric, so (∂F/∂z)^T = ∂F/∂z.

    We solve ∂F/∂z @ λ = [grad_f; grad_g] for λ = [λ_f; λ_g].
    Then: ∂L/∂x = -(∂F/∂x)^T @ λ
    """
    if x.ndim != 2 or y.ndim != 2:
        raise ValueError("x, y must be 2D tensors.")
    if (preconditioner not in ("none", "topk") or shift_mode not in ("raw", "mass")
            or isinstance(topk, bool) or not isinstance(topk, Integral) or topk < 1):
        raise ValueError("Use preconditioner none or topk, shift_mode raw or mass, and a positive topk.")
    if preconditioner != "topk" and shift_mode == "mass":
        raise ValueError('shift_mode="mass" requires preconditioner="topk".')
    if not x.is_cuda and preconditioner != "topk":
        raise ValueError("CUDA required.")

    n, d = x.shape
    m = y.shape[0]
    eps_f = float(eps)

    if preconditioner == "topk":
        if n == 0 or m == 0:
            raise ValueError("Implicit gradients require nonempty clouds.")
        if any(not math.isfinite(v) or v < 0 for v in (tau2, cg_atol, cg_rtol)):
            raise ValueError("Top-k damping and CG tolerances must be finite and nonnegative.")
        if isinstance(max_cg_iter, bool) or not isinstance(max_cg_iter, Integral) or max_cg_iter < 0:
            raise ValueError("max_cg_iter must be a nonnegative integer.")

    # Default to uniform marginals in the precision of the plan.
    log_dtype = torch.float64 if preconditioner == "topk" else torch.float32
    if log_a is None:
        log_a = torch.full((n,), -math.log(n), device=x.device, dtype=log_dtype)
    if log_b is None:
        log_b = torch.full((m,), -math.log(m), device=x.device, dtype=log_dtype)

    # Only gauge-invariant losses have an unambiguous derivative without
    # a specified gauge for the balanced dual potentials.
    if grad_f.shape != (n,) or grad_g.shape != (m,):
        raise ValueError("Provide one upstream derivative per potential.")
    _check_gauge(grad_f, grad_g)
    if preconditioner == "topk":
        return _implicit_grad_topk(x, y, f_hat, g_hat, grad_f, grad_g, log_a, log_b, eps_f, cost_scale, tau2,
                                   int(topk), shift_mode == "mass", max_cg_iter, cg_rtol, cg_atol)
    grad_f, grad_g = grad_f.float(), grad_g.float()

    def apply_P(vec_m: torch.Tensor) -> torch.Tensor:
        """Compute P @ vec using FlashStyle (row reduction)."""
        return apply_plan_vec_flashstyle(
            x, y, f_hat, g_hat, log_a, log_b, vec_m,
            eps=eps_f, axis=1, cost_scale=cost_scale,
            allow_tf32=allow_tf32, use_exp2=use_exp2,
        )

    def apply_PT(vec_n: torch.Tensor) -> torch.Tensor:
        """Compute P^T @ vec using FlashStyle (column reduction)."""
        return apply_plan_vec_flashstyle(
            x, y, f_hat, g_hat, log_a, log_b, vec_n,
            eps=eps_f, axis=0, cost_scale=cost_scale,
            allow_tf32=allow_tf32, use_exp2=use_exp2,
        )

    def apply_P_mat(mat: torch.Tensor, scale: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Compute P @ mat using FlashStyle."""
        return apply_plan_mat_flashstyle(
            x, y, f_hat, g_hat, log_a, log_b, mat,
            eps=eps_f, axis=1, cost_scale=cost_scale,
            scale=scale, autotune=autotune,
            allow_tf32=allow_tf32, use_exp2=use_exp2,
        )

    # Compute marginals (row and column sums of P)
    ones_m = torch.ones(m, device=x.device, dtype=torch.float32)
    ones_n = torch.ones(n, device=x.device, dtype=torch.float32)
    r = apply_P(ones_m)  # Row sums: r_i = sum_j P_ij
    c = apply_PT(ones_n)  # Col sums: c_j = sum_i P_ij

    # =========================================================================
    # Solve ∂F/∂z @ λ = [grad_f; grad_g] using Schur complement
    # =========================================================================
    # The Jacobian ∂F/∂z is symmetric with structure:
    #   [[diag(r)/eps, P/eps], [P^T/eps, diag(c)/eps]]
    #
    # Block system:
    #   [diag(r)/eps] @ λ_f + [P/eps] @ λ_g = grad_f   (1)
    #   [P^T/eps] @ λ_f + [diag(c)/eps] @ λ_g = grad_g   (2)
    #
    # From (1): λ_f = eps * grad_f / r - P @ λ_g / r
    #
    # Substitute into (2):
    #   P^T @ (eps * grad_f / r - P @ λ_g / r) / eps + diag(c) @ λ_g / eps = grad_g
    #   P^T @ (grad_f / r) - P^T @ P @ λ_g / (eps * r) + diag(c) @ λ_g / eps = grad_g
    #
    # Schur complement system for λ_g:
    #   [diag(c)/eps - P^T @ diag(1/r) @ P / eps] @ λ_g = grad_g - P^T @ (grad_f / r)
    #
    # With regularization:
    #   [diag(c + eps*tau2)/eps - P^T @ diag(1/r) @ P / eps] @ λ_g = rhs

    if not ((torch.isfinite(r) & (r > 0)).all() & (torch.isfinite(c) & (c > 0)).all()):
        raise ValueError("Implicit gradients require finite positive marginals. Remove zero-weight points.")

    # Compute RHS for Schur complement
    rhs = grad_g - apply_PT(grad_f / r)  # grad_g - P^T @ (grad_f / r)

    # Gauge invariance makes the exact Schur RHS sum to zero. Remove
    # rounding error along this constant mode before the damped solve.
    rhs = rhs - rhs.mean()

    # Diagonal for Schur complement
    diag_schur = (c + eps_f * tau2) / eps_f

    def schur_matvec(z: torch.Tensor) -> torch.Tensor:
        """Apply Schur complement: [diag(c+tau2)/eps - P^T @ diag(1/r) @ P / eps] @ z"""
        Pz = apply_P(z)  # P @ z, shape (n,)
        PT_invr_Pz = apply_PT(Pz / r)  # P^T @ diag(1/r) @ P @ z, shape (m,)
        return diag_schur * z - PT_invr_Pz / eps_f

    # Solve for λ_g
    lambda_g, cg_info = conjugate_gradient(
        schur_matvec,
        rhs,
        max_iter=max_cg_iter,
        rtol=cg_rtol,
        atol=cg_atol,
    )

    # Back-solve for λ_f
    # λ_f = eps * grad_f / r - P @ λ_g / r
    lambda_f = eps_f * grad_f / r - apply_P(lambda_g) / r

    # =========================================================================
    # Compute ∂L/∂x = -(∂F/∂x)^T @ λ
    # =========================================================================
    # The adjoint contracts (lambda_f[i] + lambda_g[j]) * P[i,j]
    # with 2 * cost_scale * (x[i] - y[j]) / eps.

    # Compute P @ y and P @ (λ_g * y)
    Py = apply_P_mat(y.float())

    # P @ (λ_g[:, None] * y) - we need to weight y by λ_g before applying P
    Py_lambda = apply_P_mat(y.float(), scale=lambda_g)

    # P @ λ_g
    P_lambda_g = apply_P(lambda_g)

    # Implicit gradient
    # ∂L/∂x = (2*cost_scale/eps) * [λ_f * (x * r - P @ y) + (P @ λ_g) * x - P @ (λ_g * y)]
    #
    # Term 1: λ_f * (x * r - P @ y)
    term1 = lambda_f[:, None] * (x * r[:, None] - Py)

    # Term 2: (P @ λ_g) * x - P @ (λ_g * y)
    term2 = P_lambda_g[:, None] * x - Py_lambda

    grad_x = (2.0 * cost_scale / eps_f) * (term1 + term2)

    return grad_x, ImplicitGradInfo(
        cg_converged=bool(cg_info.cg_converged),
        cg_iters=int(cg_info.cg_iters),
        cg_residual=float(cg_info.cg_residual),
    )


@torch.no_grad()
def _implicit_grad_topk(x, y, f_hat, g_hat, grad_f, grad_g, log_a, log_b, eps, cost_scale, tau2, topk, mass,
                        max_cg_iter, cg_rtol, cg_atol):
    """The same target-side elimination in FP64, multiplied by eps."""
    dtype = torch.float64 if grad_f.dtype == grad_g.dtype == torch.float64 else torch.float32
    x, y, f_hat, g_hat, grad_f, grad_g, log_a, log_b = (
        t.double() for t in (x, y, f_hat, g_hat, grad_f, grad_g, log_a, log_b))
    plan = FP64Plan(x, y, f_hat, g_hat, eps=eps, cost_scale=cost_scale, flash_logs=(log_a, log_b))
    args = (plan, grad_f, grad_g, dtype, tau2, topk, mass, max_cg_iter, cg_rtol, cg_atol)
    try:
        return _implicit_from_plan(*args)
    except torch.cuda.OutOfMemoryError:
        if not plan.auto_cache or plan.P is None:
            raise
        plan.P = None
    # Retry once after releasing the failed solve and its traceback.
    return _implicit_from_plan(*args)


def _implicit_from_plan(plan, grad_f, grad_g, dtype, tau2, topk, mass, max_cg_iter, cg_rtol, cg_atol):
    x, y, eps, cost_scale = plan.x, plan.y, plan.eps, plan.cost_scale
    r, c = plan.apply(torch.ones_like(grad_g), 1), plan.apply(torch.ones_like(grad_f), 0)
    if not ((torch.isfinite(r) & (r > 0)).all() & (torch.isfinite(c) & (c > 0)).all()):
        raise ValueError("Implicit gradients require finite positive marginals. Remove zero-weight points.")
    w = c if mass or tau2 == 0 else torch.ones_like(c)
    # Write each conditional row as a unit vector plus a zero-sum correction.
    # Cancel the unit vectors against grad_g before adding small off-pivot terms.
    # Accumulate repeated pivots before combining them with grad_g. A pair
    # of large, opposite contributions must not erase a small target input.
    pivots = torch.zeros_like(grad_g)
    correction = torch.zeros_like(grad_g)
    for i, _, tile in plan.tiles():
        pivot = tile.argmax(1, keepdim=True)
        pivots.index_add_(0, pivot[:, 0], grad_f[i])
        flow = (tile / r[i, None]).mul_(grad_f[i, None])
        flow.scatter_(1, pivot, 0.)
        flow.scatter_(1, pivot, -flow.sum(1, keepdim=True))
        correction.add_(flow.sum(0))
        del flow, tile
    h = (grad_g - pivots).sub_(correction).mul_(eps)
    # FP32 upstream values can miss the common total. Remove it along the constant mode.
    h = h - w * (h.sum() / w.sum())
    lambda_g, info, pre = solve_target(plan, r, c, w, eps * tau2, h, k=topk, max_iter=max_cg_iter,
                                       rtol=cg_rtol, atol=cg_atol * eps)
    # The edge weights P_ij (lambda_f_i + lambda_g_j) sum to eps * grad_f_i.
    # Remove the common target offset using the prescribed row sums.
    origin = .5 * y.amin(0) + .5 * y.amax(0)
    centered_y = y - origin
    grad_x = (x - origin) * grad_f[:, None]
    for i, flux in plan.row_flux(lambda_g, r, eps * grad_f):
        grad_x[i].sub_((flux @ centered_y) / eps)
    grad_x.mul_(2 * cost_scale)
    return grad_x.to(dtype), ImplicitGradInfo(info.cg_converged, info.cg_iters, info.cg_residual / eps,
                                              pre.degree, pre.fallback)


def implicit_grad_x(
    x: torch.Tensor,
    y: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    grad_f: torch.Tensor,
    grad_g: torch.Tensor,
    *,
    eps: float,
    cost_scale: float = 1.0,
    n_iters: int = 100,
    tau2: float = 1e-5,
    max_cg_iter: int = 100,
    cg_rtol: float = 1e-6,
    cg_atol: float = 1e-6,
    allow_tf32: bool = False,
    use_exp2: bool = True,
    autotune: bool = True,
    use_flashstyle: Optional[bool] = None,  # Deprecated, FlashSinkhorn is the only backend
    preconditioner: str = "none",
    topk: int = 40,
    shift_mode: str = "raw",
) -> Tuple[torch.Tensor, ImplicitGradInfo]:
    """End-to-end implicit gradient: solve Sinkhorn then compute ∂L/∂x. Balanced OT only.

    The forward solve requires CUDA and uses FP32 even for preconditioner="topk".
    See implicit_grad_x_from_potentials for topk, shift_mode and CG diagnostics.
    """
    import warnings
    if use_flashstyle is not None and not use_flashstyle:
        warnings.warn(
            "use_flashstyle=False is deprecated. FlashSinkhorn is now the only backend.",
            DeprecationWarning,
            stacklevel=2,
        )

    from .kernels.sinkhorn_flashstyle_sqeuclid import (
        sinkhorn_flashstyle_symmetric,
        standard_to_shifted_potentials,
    )

    if not ((a > 0).all() & (b > 0).all()):
        raise ValueError("Implicit gradients require positive weights. Remove zero-weight points.")
    # Solve Sinkhorn to get potentials
    f, g = sinkhorn_flashstyle_symmetric(
        x, y, a, b,
        use_epsilon_scaling=False,
        eps=eps,
        cost_scale=cost_scale,
        n_iters=n_iters,
        last_extrapolation=True,
        autotune=autotune,
        allow_tf32=allow_tf32,
        use_exp2=use_exp2,
    )

    # Convert to shifted potentials for FlashSinkhorn kernels
    alpha = cost_scale * (x.float() ** 2).sum(dim=1)
    beta = cost_scale * (y.float() ** 2).sum(dim=1)
    f_hat, g_hat = standard_to_shifted_potentials(f, g, alpha, beta)
    log_a = a.float().log()
    log_b = b.float().log()

    return implicit_grad_x_from_potentials(
        x, y, f_hat, g_hat, grad_f, grad_g,
        eps=eps,
        log_a=log_a,
        log_b=log_b,
        cost_scale=cost_scale,
        tau2=tau2,
        max_cg_iter=max_cg_iter,
        cg_rtol=cg_rtol,
        cg_atol=cg_atol,
        autotune=autotune,
        allow_tf32=allow_tf32,
        use_exp2=use_exp2,
        preconditioner=preconditioner,
        topk=topk,
        shift_mode=shift_mode,
    )
