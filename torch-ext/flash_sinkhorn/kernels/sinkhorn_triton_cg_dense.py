"""Dense Schur solves and HVPs with an optional reusable O(nm) plan."""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from ..cg import CGInfo as DenseCgInfo
from ._schur import TransportPlan, device_cg


def materialize_transport_plan(
    x: torch.Tensor,
    y: torch.Tensor,
    f_hat: torch.Tensor,
    g_hat: torch.Tensor,
    eps: float,
    x2: Optional[torch.Tensor] = None,
    y2: Optional[torch.Tensor] = None,
    cost_scale: float = 1.,
) -> torch.Tensor:
    """Materialize the transport plan P = exp((f_hat + g_hat - C) / eps).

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
    eps : float
        Entropy regularization
    x2 : Optional[torch.Tensor]
        Precomputed ||x_i||² (n,), optional
    y2 : Optional[torch.Tensor]
        Precomputed ||y_j||² (m,), optional

    Returns
    -------
    P : torch.Tensor
        Transport plan matrix (n, m), dtype=float32
    """
    return TransportPlan(x, y, f_hat, g_hat, eps=eps, x2=x2, y2=y2,
                         cost_scale=cost_scale, dense=True).P


def dense_cg_solve(
    P: torch.Tensor,
    diag_x: torch.Tensor,
    denom: torch.Tensor,
    rhs: torch.Tensor,
    max_iter: int = 100,
    rtol: float = 1e-6,
    atol: float = 1e-6,
) -> Tuple[torch.Tensor, DenseCgInfo]:
    """Solve the Schur complement system using dense matrix operations.

    Solves: (denom * I - P.T @ diag(1/diag_x) @ P) @ z = rhs

    This is the inner CG solve for the HVP. Instead of using streaming Triton
    kernels to apply the transport plan, we cache P and use dense matvecs.

    Parameters
    ----------
    P : torch.Tensor
        Materialized transport plan (n, m)
    diag_x : torch.Tensor
        Diagonal scaling for source marginal (n,)
    denom : torch.Tensor
        Diagonal of the Schur complement (m,), includes regularization
    rhs : torch.Tensor
        Right-hand side vector (m,)
    max_iter : int
        Maximum CG iterations
    rtol : float
        Relative tolerance
    atol : float
        Absolute tolerance

    Returns
    -------
    z : torch.Tensor
        Solution vector (m,)
    info : DenseCgInfo
        Convergence information
    """
    def matvec(v):
        return denom * v - P.T @ ((P @ v) / diag_x)

    return device_cg(matvec, rhs, max_iter=max_iter, rtol=rtol, atol=atol)


def hvp_dense_cg(
    x: torch.Tensor,
    y: torch.Tensor,
    f_hat: torch.Tensor,
    g_hat: torch.Tensor,
    A: torch.Tensor,
    *,
    eps: float,
    rho_x: Optional[float] = None,
    rho_y: Optional[float] = None,
    tau2: float = 1e-5,
    max_cg_iter: int = 100,
    cg_rtol: float = 1e-6,
    cg_atol: float = 1e-6,
    cost_scale: float = 1.,
    **options,
) -> Tuple[torch.Tensor, DenseCgInfo]:
    """Run the common HVP implementation with the dense backend."""
    from ..hvp import hvp_x_sqeuclid_from_potentials

    return hvp_x_sqeuclid_from_potentials(
        x, y, f_hat, g_hat, A, eps=eps, cost_scale=cost_scale, rho_x=rho_x, rho_y=rho_y,
        tau2=tau2, max_cg_iter=max_cg_iter, cg_rtol=cg_rtol, cg_atol=cg_atol,
        cg_backend="dense", **options,
    )


class CachedDenseHVP:
    """Reuse a dense plan across HVPs with the same coordinates and potentials."""

    def __init__(self, x, y, f_hat, g_hat, *, eps, rho_x=None, rho_y=None,
                 tau2=1e-5, max_cg_iter=100, cg_rtol=1e-6, cg_atol=1e-6, cost_scale=1.):
        self.plan = TransportPlan(x, y, f_hat, g_hat, eps=eps, cost_scale=cost_scale, dense=True)
        self.P = self.plan.P
        self.options = dict(rho_x=rho_x, rho_y=rho_y, tau2=tau2, max_cg_iter=max_cg_iter,
                            cg_rtol=cg_rtol, cg_atol=cg_atol)

    def hvp(self, A: torch.Tensor):
        from ..hvp import _hvp_from_plan

        return _hvp_from_plan(self.plan, A, backend="dense", **self.options)
