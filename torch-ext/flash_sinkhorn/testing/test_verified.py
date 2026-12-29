"""Independent marginal and timing contracts for balanced OT benchmarks."""
import math

import pytest
import torch

from flash_sinkhorn import sinkhorn_newton
from flash_sinkhorn.bench import verified


devices = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"))]


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("tile", [1, 4, 64])
@pytest.mark.parametrize("scale", [.125, 3.5])
def test_rectangular_outputs_agree(device, tile, scale):
    generator = torch.Generator(device=device).manual_seed(0)

    def rand(*shape):
        return torch.rand(shape, generator=generator, device=device, dtype=torch.float64)

    x, y, a, b = rand(7, 3), rand(11, 3), rand(7), rand(11)
    a[2], b[9] = 0., 0.
    a, b = a / a.sum(), b / b.sum()
    f, g = rand(7) * .1, rand(11) * .2
    f[2], g[9] = -math.inf, -math.inf
    cost = scale * (x[:, None] - y).square().sum(2)
    plan = a[:, None] * b * ((f[:, None] + g - cost) / .7).exp()
    expected = torch.stack(((plan.sum(1) - a).abs().sum(), (plan.sum(0) - b).abs().sum()))
    seen = verified.check_potentials(x, y, a, b, f, g, eps=.7, cost_scale=scale, tile_size=tile)
    direct = verified.check_plan(plan, a, b, tile_size=tile)
    for pair in (seen, direct):
        torch.testing.assert_close(expected.new_tensor(pair), expected, rtol=2e-13, atol=2e-15)


def test_raw_plan_unmodified_and_no_renormalization():
    plan = torch.tensor([[.25, .5], [0., .25]], dtype=torch.float32)
    original = plan.clone()
    a = b = torch.tensor([.5, .5])
    assert verified.check_plan(plan, a, b) == (.5, .5)
    assert verified.check_plan(plan.T, 2*a, 2*b) == (1., 1.)
    torch.testing.assert_close(plan, original, rtol=0, atol=0)


@pytest.mark.parametrize("bad", [float("inf"), float("nan"), -.25])
def test_nonfinite_and_negative_plans_fail(bad):
    # A signed matrix can have exactly the requested marginal sums.
    plan = torch.tensor([[.75, bad], [bad, .75]], dtype=torch.float64)
    a = b = plan.new_tensor([.5, .5])
    _, r = verified.time_verified(lambda: plan, lambda p: verified.check_plan(p, a, b),
                                  device="cpu", tol=1e-8)
    assert r["status"] == "invalid"
    assert r["max_l1"] is None and r["time_to_target_s"] is None


@pytest.mark.parametrize("tile", [0, -1, True, 1.5])
def test_invalid_tiles(tile):
    weights = torch.ones(1)
    with pytest.raises(ValueError):
        verified.check_plan(torch.ones(1, 1), weights, weights, tile_size=tile)


def test_column_l2_success_can_still_fail_external_check():
    n = 10000
    a = torch.ones(1, dtype=torch.float64)
    b = a.new_full((n,), 1. / n)
    plan = b.clone()
    plan[::2] += 5.e-11
    plan[1::2] -= 5.e-11
    assert (plan - b).norm() < 1e-8
    _, r = verified.time_verified(lambda: plan[None, :], lambda p: verified.check_plan(p, a, b),
                                  device="cpu", tol=1e-8, converged=lambda p: True)
    assert r["row_l1"] < 1e-14 and r["col_l1"] == pytest.approx(5e-7)
    assert r["max_l1"] == r["col_l1"] and r["status"] == "missed"
    assert r["time_to_target_s"] is None


def test_timing_boundary_maximum_and_single_check(monkeypatch):
    events = []
    times = iter([2., 5., 5.25])
    monkeypatch.setattr(verified.time, "perf_counter", lambda: next(times))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda dev: events.append("sync"))

    def solve():
        events.append("solve")
        return "raw"

    def check(result):
        assert result == "raw"
        events.append("check")
        return .25, .125

    result, r = verified.time_verified(solve, check, device="cuda:0", tol=.25)
    assert events == ["sync", "solve", "sync", "check", "sync"]
    assert result == "raw" and r["status"] == "ok"
    assert r["max_l1"] == .25
    assert r["solve_s"] == 3 and r["verify_s"] == .25
    assert r["total_s"] == r["time_to_target_s"] == 3.25


def test_failed_solver_is_still_checked_but_never_qualified():
    _, r = verified.time_verified(lambda: 1, lambda x: (0., 0.), device="cpu",
                                  tol=1e-8, converged=lambda x: False)
    assert r["status"] == "solver_failed" and r["max_l1"] == 0
    assert r["time_to_target_s"] is None and r["total_s"] >= 0.


def test_solver_exception_is_not_a_timing_or_a_verification():
    def broken():
        raise RuntimeError("no plan")

    with pytest.raises(RuntimeError, match="no plan"):
        verified.time_verified(broken, lambda x: pytest.fail(), device="cpu", tol=1e-8)


@pytest.mark.parametrize("device", devices)
def test_public_newton_output(device):
    x = torch.tensor([[0.], [.5], [1.]], dtype=torch.float64, device=device)
    y = x.new_tensor([[.1], [.7]])
    a, b = x.new_tensor([.25, .5, .25]), x.new_tensor([.5, .5])

    def check(r):
        return verified.check_potentials(x, y, a, b, r[0], r[1], eps=.5)

    (_, _, info), timing = verified.time_verified(
        lambda: sinkhorn_newton(x, y, a, b, eps=.5, tol=1e-9), check,
        converged=lambda r: r[2].converged, device=device, tol=1e-9,
    )
    assert info.converged and timing["status"] == "ok"
    assert timing["max_l1"] <= 1e-9
    assert timing["total_s"] == pytest.approx(timing["solve_s"] + timing["verify_s"])


@pytest.mark.parametrize("scale", [2.**-1040, 2.**600])
def test_scaled_distances_in_original_units(scale):
    x = torch.tensor([[0.]], dtype=torch.float64)
    y = x.new_full((1, 1), 1. / math.sqrt(scale))
    a = b = torch.ones_like(x[:, 0])
    f, g = a, torch.zeros_like(b)
    assert verified.check_potentials(x, y, a, b, f, g, eps=.1, cost_scale=scale) == (0., 0.)


def test_gauge_cancellation_near_large_cost():
    x = torch.zeros(1, 1, dtype=torch.float64)
    y = x.new_full((1, 1), 2.**30)
    a = b = torch.ones_like(x[:, 0])
    # The rounded sum f + g would lose g and report a perfect match.
    f, g = a * 2.**60, b * .125
    row, col = verified.check_potentials(x, y, a, b, f, g, eps=1.)
    assert row == pytest.approx(math.expm1(.125))
    assert row == col


@pytest.mark.parametrize("tol", [0., -1., math.nan, math.inf])
def test_bad_tolerance_rejected_before_solver(tol):
    with pytest.raises(ValueError):
        verified.time_verified(lambda: pytest.fail(), lambda x: (0., 0.), device="cpu", tol=tol)


def test_plan_shape_and_weight_checks():
    p = torch.ones(2, 3)
    with pytest.raises(ValueError):
        verified.check_plan(p, torch.ones(3), torch.ones(2))
    for bad in (-1., math.nan, math.inf):
        with pytest.raises(ValueError):
            verified.check_plan(p, torch.tensor([bad, 1.]), torch.ones(3))
    with pytest.raises(ValueError):
        verified.check_plan(p, torch.ones(2), torch.zeros(3))


@pytest.mark.parametrize("backend", ["symmetric", "alternating"])
@pytest.mark.parametrize("limit", [2, 5])
def test_verified_benchmark_uses_returned_potentials(monkeypatch, backend, limit):
    from flash_sinkhorn.bench import bench_accuracy

    calls = []

    def solve(x, y, a, b, **kwargs):
        calls.append(kwargs)
        # Every marginal sums to 1.125, so max L1 is .125 and sum L1 is .25.
        return a.new_tensor([math.log(1.125)]), b.new_zeros(1), 2

    monkeypatch.setattr(bench_accuracy, "sinkhorn_flashstyle_" + backend, solve)
    x = torch.zeros((1, 3), dtype=torch.float64)
    w = torch.ones(1, dtype=torch.float64)
    r = bench_accuracy.time_to_accuracy(x, x, w, w, 1., .15, limit, backend, verified=True)
    assert len(calls) == 2 and calls[0] == calls[1]
    assert r["protocol"] == "verified_max_l1" and r["updates"] == 2
    assert r["reached_update_limit"] is (limit == 2)
    assert r["max_l1"] == pytest.approx(.125)
    assert r["time_to_target_s"] == r["total_s"]
    assert r["elapsed_s"] == r["solve_s"]


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("offset", [0., 2.**-51])
def test_rounded_distance_cannot_reverse_a_verdict(device, offset):
    # sqrt(2) squared in FP64 can differ from 2 by one ulp. Dividing
    # that error by eps=1e-8 would change the verdict in both directions.
    x = torch.tensor([[0., 0.]], device=device, dtype=torch.float64)
    y = torch.ones_like(x)
    a = b = x.new_ones(1)
    f, g = a * (2. + offset), a * 0.
    errors = verified.check_potentials(x, y, a, b, f, g, eps=1e-8)
    target = math.expm1(offset / 1e-8)
    assert errors == pytest.approx((target, target), abs=2e-16)
    assert (max(errors) <= 1e-8) == (offset == 0.)


@pytest.mark.parametrize("device", devices)
def test_prescale_tiny_differences_before_squaring(device):
    x = torch.zeros(1, 1, device=device, dtype=torch.float64)
    y = x + 2.**-550
    a, f = x.new_ones(1), x.new_zeros(1)
    errors = verified.check_potentials(x, y, a, a, f, f, eps=2.**-100, cost_scale=2.**1000)
    assert errors == pytest.approx((1. - math.exp(-1.),) * 2, abs=2e-16)


def test_rejects_nonfinite_active_potentials():
    x = torch.ones(2, 1)
    a, f = torch.tensor([.5, .5]), torch.tensor([-math.inf, 0.])
    assert verified.check_potentials(x, x, a, a, f, f, eps=1.) == (math.inf, math.inf)


def test_default_benchmark_retains_original_timing_and_sum(monkeypatch):
    from flash_sinkhorn.bench import bench_accuracy

    x = torch.ones((1, 2), dtype=torch.float64)
    a = torch.ones(1, dtype=torch.float64)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(bench_accuracy, "sinkhorn_flashstyle_alternating",
                        lambda *args, **kw: (a.log() + math.log(1.125), a.log(), 2))
    r = bench_accuracy.time_to_accuracy(x, x, a, a, 1., .15, 5, "alternating")
    assert r["protocol"] == "solve_only_sum_l1"
    assert r["status"] == "unconverged" and r["time_to_target_s"] is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("backend", ["symmetric", "alternating"])
def test_verified_dense_conventions(backend):
    from flash_sinkhorn.bench import bench_accuracy

    x = torch.linspace(0., 1., 32, device="cuda")[:, None]
    y = x.flip(0)
    w = torch.full((32,), 1./32, device="cuda")
    stats = bench_accuracy.time_to_accuracy(x, y, w, w, .5, 1e-4, 100, backend, verified=True)
    assert stats["max_l1"] <= 1.e-4
    assert stats["time_to_target_s"] == stats["total_s"]


@pytest.mark.parametrize("device", devices)
def test_small_squared_terms_change_the_verdict(device):
    x = torch.zeros(1, 5, device=device, dtype=torch.float64)
    y = x.new_tensor([[1., 2.**-27, 2.**-27, 2.**-27, 2.**-27]])
    a, g = x.new_ones(1), x.new_zeros(1)
    exact = math.fsum([1.] + [2.**-54] * 4)
    for f in (1., exact):
        row, col = verified.check_potentials(x, y, a, a, a*f, g, eps=1e-8)
        assert row == pytest.approx(abs(math.expm1((f-exact) / 1e-8)), abs=2e-16)
        assert col == row
        assert (row <= 1e-8) == (f == exact)


@pytest.mark.parametrize("device", devices)
def test_feature_reduction_against_fsum(device):
    generator = torch.Generator().manual_seed(0)
    vals = torch.randn((13, 17, 513), generator=generator, dtype=torch.float64)
    vals[..., 1:] *= 2.**-27
    expected = torch.tensor([[math.fsum(v*v for v in vec) for vec in line]
                             for line in vals.tolist()], dtype=vals.dtype)
    actual = verified._squared_distance(vals.to(device))
    torch.testing.assert_close(actual.cpu(), expected, rtol=0., atol=0.)
