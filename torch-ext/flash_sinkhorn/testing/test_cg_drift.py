"""Balanced FP32 Hessian-vector products stay accurate when CG is asked for more than FP32 can give."""

import math

import pytest
import torch

from flash_sinkhorn import hvp_x_sqeuclid_from_potentials

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture(scope="module")
def balanced():
    """A small balanced problem with converged FP64 potentials, and an accurate HVP."""
    gen = torch.Generator().manual_seed(0)
    n, m, eps = 200, 150, 0.3
    x, y, v = (torch.randn(k, 3, generator=gen, dtype=torch.float64).cuda() * 0.3 for k in (n, m, n))
    cost, g = torch.cdist(x, y) ** 2, y.new_zeros(m)
    for _ in range(1000):
        f = -eps * torch.logsumexp((g - cost) / eps - math.log(m), 1)
        g = -eps * torch.logsumexp((f[:, None] - cost) / eps - math.log(n), 0)
    points = x, y, f - eps * math.log(n), g - eps * math.log(m), v
    reference, info = hvp_x_sqeuclid_from_potentials(*points, eps=eps, preconditioner="topk")
    assert info.cg_converged
    return points, eps, reference


@gpu
@pytest.mark.parametrize("backend", ["streaming", "batched", "dense"])
@pytest.mark.parametrize("tolerance", [1e-8, 1e-10])
def test_hvp_survives_a_tolerance_below_the_rounding_floor(balanced, backend, tolerance):
    points, eps, reference = balanced
    product, info = hvp_x_sqeuclid_from_potentials(
        *(t.float() for t in points), eps=eps, preconditioner="none", cg_backend=backend,
        cg_rtol=tolerance, cg_atol=tolerance, autotune=False)
    assert not info.cg_converged
    assert info.cg_relative_residual < 1e-5
    assert (product - reference).norm() < 1e-5 * reference.norm()


def _one_source(spacing, weights, tolerance, preconditioner):
    """FP32 HVP with one source at the origin and targets on a line, and its error against a dense FP64 solve."""
    b = torch.tensor(weights, dtype=torch.float64)
    b = b / b.sum()
    y = spacing * torch.arange(len(b), dtype=torch.float64)
    product, info = hvp_x_sqeuclid_from_potentials(
        torch.zeros(1, 1), y[:, None].float(), torch.zeros(1), (y ** 2 + b.log()).float(), torch.ones(1, 1),
        eps=1.0, preconditioner=preconditioner, cg_backend="dense", cg_rtol=tolerance, cg_atol=tolerance)
    schur = torch.diag(b + 1e-5) - torch.outer(b, b)  # with the default shift eps * tau2
    mean = b @ y
    rhs = 2 * b * (mean - y)
    exact = 2 - 4 * (b @ y ** 2) + 4 * mean ** 2 + rhs @ torch.linalg.solve(schur, rhs)
    return float((product - exact).abs()), info


@pytest.mark.parametrize("spacing, weights", [(1.0, [1.0] * 7), (5.0, [32768.0, 1.0, 1.0, 1.0])])
@pytest.mark.parametrize("tolerance", [1e-8, 1e-10])
def test_one_source_on_the_cpu(spacing, weights, tolerance):
    error, _ = _one_source(spacing, weights, tolerance, "none")
    assert error < 1e-3


@pytest.mark.parametrize("spacing, weights", [(1.0, [256.0, 1.0, 1.0, 1.0]), (5.0, [1024.0] + [1.0] * 6)])
@pytest.mark.parametrize("preconditioner", ["jacobi", "neumann"])
def test_preconditioners_match_the_added_curvature(spacing, weights, preconditioner):
    # A preconditioner that ignores the curvature of the constant mode makes CG report a negative one.
    error, info = _one_source(spacing, weights, 1e-6, preconditioner)
    assert "curvature" not in info.diagnostic_msg, info
    assert error < 1e-3
