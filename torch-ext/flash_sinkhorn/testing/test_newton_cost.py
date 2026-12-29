"""CUDA distance checks used to certify Newton's returned potentials."""

import math

import pytest
import torch

import flash_sinkhorn.newton as module
from flash_sinkhorn import sinkhorn_newton

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def clouds(n, m, d):
    gen = torch.Generator(device="cuda").manual_seed(0)
    # Transposed views cover non-unit feature strides.
    return tuple(torch.randn((d, size), dtype=torch.float64, device="cuda", generator=gen).T
                 for size in (n, m))


@pytest.mark.parametrize("d,scale", [(3, 0.125), (17, 1.), (63, 8.), (512, 0.5), (1024, 3.25)])
@pytest.mark.parametrize("compensate", [True, False])
def test_cuda_cost_tiles(d, scale, compensate, monkeypatch):
    monkeypatch.setattr(module.FP64Plan, "_TILE_ENTRIES", 65536)
    x, y = clouds(257, 259, d)
    cost = x.new_full((len(x), len(y)), math.nan)
    for i, j, block in module._cost_tiles(x, y, scale, compensate):
        cost[i, j] = block
    for start in range(0, len(x), 16):
        i = slice(start, start + 16)
        delta = x[i, None] - y[None, :]
        ref = module._sum_squares(delta)
        rtol = 2e-15 if compensate else (d + 4) * torch.finfo(x.dtype).eps / 2
        torch.testing.assert_close(cost[i], ref * scale, rtol=rtol, atol=0.)


def test_cuda_cost_common_offset_and_small_terms():
    # A norm/dot expansion would lose the small differences. A plain
    # reduction can lose the tail when a single coordinate dominates.
    x = torch.full((257, 513), 2.**22, dtype=torch.float64, device="cuda")
    y = x.clone()
    y[:, 0] += 1.
    y[:, 1:] += 2.**-28
    y[-1] = x[0]
    expected = math.fsum([1.] + [2.**-56] * 512)
    for _, j, block in module._cost_tiles(x, y, 1., compensate=True):
        reference = torch.full_like(block, expected)
        if j.stop == len(y):
            reference[:, -1] = 0.
        torch.testing.assert_close(block, reference, rtol=0., atol=0.)


def test_cuda_final_marginal_check_and_zero_mass_extension(monkeypatch):
    x, y = clouds(520, 257, 9)
    a, b = x.new_ones(len(x)), y.new_ones(len(y))
    a[260:] = 0.
    a, b = a / a.sum(), b / b.sum()
    eps, scale = 5., .5
    # Split both the positive support and the zero-weight extension into tiles.
    monkeypatch.setattr(module.FP64Plan, "_TILE_ENTRIES", 8192)
    f, g, info = sinkhorn_newton(x, y, a, b, eps=eps, cost_scale=scale, tol=1e-10)
    assert info.converged
    cost = module._sum_squares(x[:, None] - y[None, :]) * scale
    p = a[:, None] * ((f[:, None] + g - cost) / eps).exp() * b
    err = max(float((p.sum(0) - b).abs().sum()), float((p.sum(1) - a).abs().sum()))
    assert err <= 1e-10 and abs(info.marginal_l1 - err) < 1e-13
    expected = -eps * torch.logsumexp((g - cost[260:]) / eps + b.log(), 1)
    torch.testing.assert_close(f[260:], expected, rtol=2e-13, atol=2e-13)


def test_cuda_wide_tile():
    # One row, more than 65535 four-column blocks. Expanded input avoids
    # allocating a full feature array for the repeated target.
    x = torch.zeros((1, 1024), dtype=torch.float64, device="cuda")
    y = torch.ones_like(x).expand(262145, -1)
    for _, _, cost in module._cost_tiles(x, y, 1.):
        torch.testing.assert_close(cost, torch.full_like(cost, 1024.), rtol=0., atol=0.)


def test_cuda_prescales_before_squaring(monkeypatch):
    monkeypatch.setattr(module.FP64Plan, "_TILE_ENTRIES", 65536)
    x = torch.zeros((257, 5), dtype=torch.float64, device="cuda")
    y = torch.full_like(x, 2.**520)
    for _, _, cost in module._cost_tiles(x, y, 2.**-1040):
        torch.testing.assert_close(cost, torch.full_like(cost, 5.), rtol=0., atol=0.)


def test_cuda_large_finite_distance(monkeypatch):
    monkeypatch.setattr(module.FP64Plan, "_TILE_ENTRIES", 65536)
    # The squared distance is representable but twice its value overflows.
    x = torch.zeros((257, 5), dtype=torch.float64, device="cuda")
    y = x.clone()
    y[:, :2] = 2.**511
    for _, _, cost in module._cost_tiles(x, y, 1.):
        torch.testing.assert_close(cost, torch.full_like(cost, 2.**1023), rtol=0., atol=0.)


def test_cuda_narrow_target(monkeypatch):
    monkeypatch.setattr(module.FP64Plan, "_TILE_ENTRIES", 8192)
    x, y = clouds(8193, 1, 13)
    for i, j, cost in module._cost_tiles(x, y, 1.):
        reference = module._sum_squares(x[i, None] - y[None, j])
        torch.testing.assert_close(cost, reference, rtol=2e-15, atol=0.)


def test_cuda_single_tile_avoids_jit(monkeypatch):
    from flash_sinkhorn.kernels import _newton_cost

    def unexpected_call(*args):
        pytest.fail("a single native tile should not launch the fused kernel")

    monkeypatch.setattr(_newton_cost, "distance_rows", unexpected_call)
    x, y = clouds(256, 256, 3)
    [(i, j, cost)] = module._cost_tiles(x, y, 1.)
    expected = module._sum_squares(x[i, None] - y[None, j])
    torch.testing.assert_close(cost, expected, rtol=0., atol=0.)
