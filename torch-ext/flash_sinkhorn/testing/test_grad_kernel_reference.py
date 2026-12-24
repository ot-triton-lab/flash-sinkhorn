"""Derivative kernels do not depend on the memory after their inputs, and the gradient is accurate."""

import pytest
import torch

from flash_sinkhorn.kernels.apply_flash import apply_plan_mat_flashstyle
from flash_sinkhorn.kernels.sinkhorn_triton_grad_sqeuclid import sinkhorn_geomloss_online_grad_sqeuclid

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _cloud(n, d, gen):
    """Coordinates that TF32 represents exactly."""
    mantissa, exponent = torch.frexp(0.25 * torch.rand(n, d, generator=gen))
    return torch.ldexp(torch.round(mantissa * 2048) / 2048, exponent)


def _padded(t, fill):
    """The same values with `fill` in the memory after the last entry, which must not matter."""
    padded = torch.full((t.shape[0] + 128, *t.shape[1:]), fill)
    padded[: t.shape[0]] = t
    return padded.cuda()[: t.shape[0]]


# On Triton 3.1 with two stages, NaN after a potential reached the gradients when BLOCK_K >= D, and
# the x gradient was off by several percent at TF32 when BLOCK_K == BLOCK_D.
@pytest.mark.parametrize("d, block_k", [(2, 16), (16, 16), (32, 32), (16, 32), (32, 16), (300, 32)])
@pytest.mark.parametrize("allow_tf32, tolerance", [(True, 1e-3), (False, 2e-5)])
def test_gradient_kernel_matches_dense_formula(d, block_k, allow_tf32, tolerance):
    n, m, eps, half = 257, 193, 0.04, 0.5
    gen = torch.Generator().manual_seed(0)
    x, y = _cloud(n, d, gen), _cloud(m, d, gen)
    a, b = torch.full((n,), 1 / n), torch.full((m,), 1 / m)
    f, g = (0.02 * torch.randn(k, generator=gen) for k in (n, m))
    actual, with_nan = (
        sinkhorn_geomloss_online_grad_sqeuclid(
            *(_padded(t, fill) for t in (x, y, a, b, f, g)), eps=eps, cost_scale=half,
            allow_tf32=allow_tf32, autotune=False,
            block_m=64, block_n=64, block_k=block_k, num_warps=4, num_stages=2,
        )
        for fill in (0.0, float("nan"))
    )
    x, y, a, b, f, g = (t.cuda().double() for t in (x, y, a, b, f, g))
    cost = half * torch.cdist(x, y) ** 2
    rows = torch.softmax((g - cost) / eps + b.log(), 1)
    columns = torch.softmax((f[:, None] - cost) / eps + a.log()[:, None], 0)
    expected = a[:, None] * (x - rows @ y), b[:, None] * (y - columns.T @ x)
    for got, want, other in zip(actual, expected, with_nan):
        assert (got - want).norm() <= tolerance * want.norm()
        assert torch.equal(got, other)


# On Triton 3.1 at FP32, NaN after the scale reached Hessian-vector products of small target clouds.
@pytest.mark.parametrize("m", [3, 60, 193])
@pytest.mark.parametrize("d", [1, 3, 16])
@pytest.mark.parametrize("allow_tf32", [True, False])
def test_scaled_plan_product_ignores_the_padding(m, d, allow_tf32):
    n, gen = 5, torch.Generator().manual_seed(0)
    x, y = torch.rand(n, d, generator=gen), torch.rand(m, d, generator=gen)
    f, g, log_a, log_b = torch.zeros(n), torch.zeros(m), torch.zeros(n), torch.zeros(m)
    scale = torch.randn(m, generator=gen)
    clean, with_nan = (
        apply_plan_mat_flashstyle(
            *(_padded(t, fill) for t in (x, y, f, g, log_a, log_b, y)), scale=_padded(scale, fill),
            eps=0.5, axis=1, allow_tf32=allow_tf32, autotune=False,
        )
        for fill in (0.0, float("nan"))
    )
    assert torch.equal(clean, with_nan)
