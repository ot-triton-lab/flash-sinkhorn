"""The inverse HVP converges with its default arguments, against a dense FP64 solve of the same system."""

import pytest
import torch

from flash_sinkhorn import inverse_hvp_x_sqeuclid_from_potentials

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _potentials(cost, a, b, eps, tau_y):
    """OTT potentials after FP64 Sinkhorn sweeps. tau_y < 1 relaxes the target marginal."""
    g = torch.zeros_like(b)
    for _ in range(3000):
        f = -eps * torch.logsumexp((g - cost) / eps + b.log(), 1)
        g = -tau_y * eps * torch.logsumexp((f[:, None] - cost) / eps + a.log()[:, None], 0)
    return f + eps * a.log(), g + eps * b.log()


def _hessian(x, y, plan, eps, tau_y, shift):
    """Hessian of the OT cost with C = |x - y|^2 with respect to x, as an (n d, n d) matrix."""
    (n, d), m = x.shape, len(y)
    row, column, index = plan.sum(1), plan.sum(0), torch.arange(n, device=x.device)
    delta = x[:, None] - y
    explicit = x.new_zeros(n, d, n, d)
    explicit[index, :, index, :] = (2 * row[:, None, None] * torch.eye(d).to(x)
                                    - 4 / eps * torch.einsum("nm,nmd,nme->nde", plan, delta, delta))
    by_row = x.new_zeros(n, n, d)
    by_row[index, index] = 2 * torch.einsum("nm,nmd->nd", plan, delta)
    by_row = by_row.reshape(n, n * d)
    by_column = 2 * torch.einsum("nm,nmd->mnd", plan, delta).reshape(m, n * d)
    schur = torch.diag(column / tau_y + shift) - plan.T @ (plan / row[:, None])
    rest = by_column - plan.T @ (by_row / row[:, None])
    implicit = by_row.T @ (by_row / row[:, None]) + rest.T @ torch.linalg.solve(schur, rest)
    return explicit.reshape(n * d, n * d) + implicit / eps


@pytest.mark.parametrize("n, m, d, eps, rho_y", [(24, 19, 2, 1.0, None), (200, 150, 3, 0.3, None),
                                                 (200, 150, 3, 0.5, 2.0)])
def test_default_arguments_converge(n, m, d, eps, rho_y):
    gen = torch.Generator().manual_seed(n + m + d)
    x, y = (torch.randn(k, d, generator=gen, dtype=torch.float64).cuda() for k in (n, m))
    x, y = 0.5 * x / d ** 0.5, (0.5 * y + 0.2) / d ** 0.5
    a, b = (torch.rand(k, generator=gen, dtype=torch.float64).cuda() + 0.3 for k in (n, m))
    a, b = a / a.sum(), b / b.sum()
    rhs = torch.randn(n, d, generator=gen, dtype=torch.float64).cuda()
    tau_y = 1.0 if rho_y is None else rho_y / (rho_y + eps)
    cost = torch.cdist(x, y) ** 2
    f, g = _potentials(cost, a, b, eps, tau_y)
    plan = ((f[:, None] + g - cost) / eps).exp()
    # The balanced solver adds eps * tau2 to the target system, with tau2 = 1e-5 by default.
    hessian = _hessian(x, y, plan, eps, tau_y, 1e-5 * eps if rho_y is None else 0.0)
    assert torch.linalg.eigvalsh((hessian + hessian.T) / 2)[0] > 0
    expected = torch.linalg.solve(hessian, rhs.reshape(-1)).reshape(n, d)
    result, info = inverse_hvp_x_sqeuclid_from_potentials(
        *(t.float() for t in (x, y, f, g, rhs)), eps=eps, rho_y=rho_y, autotune=False)
    assert info.cg_converged, info
    assert (result - expected).norm() <= 1e-5 * expected.norm()


@pytest.mark.parametrize("shift_mode", ["raw", "mass"])
def test_top_k_keeps_its_smaller_inner_tolerance(shift_mode):
    # One source: the cost is the weighted mean of |x - y_j|^2, so its Hessian is 2 I without
    # the shift. Inner solves to 1e-6 instead of 1e-8 leave an error of 1.5e-5.
    angle = 2 * torch.pi * torch.arange(7, dtype=torch.float64, device="cuda") / 7
    x, y = angle.new_zeros(1, 2), torch.stack([angle.cos(), angle.sin()], 1)
    b, rhs = torch.arange(1, 8).to(angle) / 28, angle.new_tensor([[1.0, 0.0]])
    f, g = angle.new_ones(1), 0.01 * b.log()
    result, info = inverse_hvp_x_sqeuclid_from_potentials(
        x, y, f, g, rhs, eps=0.01, preconditioner="topk", topk=1, shift_mode=shift_mode, tau2=0.0,
        autotune=False)
    assert info.cg_converged
    assert (result - rhs / 2).norm() <= 1e-6 * (rhs / 2).norm()
