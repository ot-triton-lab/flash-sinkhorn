"""Batched and compiled CG wrappers for OTT potentials."""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from ..cg import CGInfo as PythonBatchedCgInfo
from ._schur import TransportPlan, device_cg, schur_diagonals


def python_batched_cg_solve(
    x: torch.Tensor,
    y: torch.Tensor,
    f: torch.Tensor,
    g: torch.Tensor,
    diag_x: torch.Tensor,
    denom: torch.Tensor,
    rhs: torch.Tensor,
    *,
    eps: float,
    x2: Optional[torch.Tensor] = None,
    y2: Optional[torch.Tensor] = None,
    x0: Optional[torch.Tensor] = None,
    max_iter: int = 50,
    rtol: float = 1e-6,
    atol: float = 1e-6,
    autotune: bool = False,
    cost_scale: float = 1.,
    allow_tf32: bool = False,
    use_exp2: bool = True,
) -> Tuple[torch.Tensor, PythonBatchedCgInfo]:
    """Solve (D_y - P.T D_x^-1 P) z = rhs with weights already in f and g."""
    return compiled_cg_solve(
        x, y, f, g, diag_x, denom, rhs, eps=eps, x2=x2, y2=y2, x0=x0,
        max_iter=max_iter, rtol=rtol, atol=atol, use_compile=False,
        cost_scale=cost_scale, allow_tf32=allow_tf32, use_exp2=use_exp2,
    )


def compiled_cg_solve(
    x: torch.Tensor,
    y: torch.Tensor,
    f: torch.Tensor,
    g: torch.Tensor,
    diag_x: torch.Tensor,
    denom: torch.Tensor,
    rhs: torch.Tensor,
    *,
    eps: float,
    x2: Optional[torch.Tensor] = None,
    y2: Optional[torch.Tensor] = None,
    x0: Optional[torch.Tensor] = None,
    max_iter: int = 50,
    rtol: float = 1e-6,
    atol: float = 1e-6,
    use_compile: bool = True,
    cost_scale: float = 1.,
    allow_tf32: bool = False,
    use_exp2: bool = True,
) -> Tuple[torch.Tensor, PythonBatchedCgInfo]:
    """Solve (D_y - P.T D_x^-1 P) z = rhs with weights already in f and g."""
    plan = TransportPlan(x, y, f, g, eps=eps, cost_scale=cost_scale, x2=x2, y2=y2,
                         allow_tf32=allow_tf32, use_exp2=use_exp2)

    diag_x, denom = schur_diagonals(diag_x, denom)
    x0 = x0.float() if x0 is not None else None

    def matvec(v):
        return denom * v - plan.coupling(v, diag_x)

    return device_cg(matvec, rhs.float(), x0=x0, max_iter=max_iter,
                     rtol=rtol, atol=atol, compile_steps=use_compile)
