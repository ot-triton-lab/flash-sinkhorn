"""Newton refinement against converged dense Sinkhorn potentials."""
import math
from dataclasses import replace

import pytest
import torch

import flash_sinkhorn.newton as module
from flash_sinkhorn import sinkhorn_newton

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
devices = ["cpu", pytest.param("cuda", marks=gpu)]


def problem(n=30, m=20, d=2, seed=0, device="cpu"):
    gen = torch.Generator().manual_seed(seed)
    x, y = (torch.randn(k, d, generator=gen, dtype=torch.float64) for k in (n, m))
    a, b = (torch.rand(k, generator=gen, dtype=torch.float64) + .1 for k in (n, m))
    return tuple(t.to(device) for t in (x, y, a / a.sum(), b / b.sum()))


def dense_plan(x, y, a, b, f, g, eps, c):
    return a[:, None] * torch.exp((f[:, None] + g - c * torch.cdist(x, y).square()) / eps) * b


def reference(x, y, a, b, eps, c, iters=6000):
    C, g = c * torch.cdist(x, y).square(), torch.zeros_like(b)
    for _ in range(iters):
        f = -eps * torch.logsumexp((g - C) / eps + b.log(), 1)
        g = -eps * torch.logsumexp((f[:, None] - C) / eps + a.log()[:, None], 0)
    return dense_plan(x, y, a, b, f, g, eps, c)


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("shape", [(30, 20), (15, 25)])
@pytest.mark.parametrize("cost_scale", [1., .5])
@pytest.mark.parametrize("preconditioner", ["topk", "jacobi"])
def test_reaches_the_sinkhorn_plan(device, shape, cost_scale, preconditioner):
    x, y, a, b = problem(*shape, device=device)
    f, g, info = sinkhorn_newton(x, y, a, b, eps=.2, cost_scale=cost_scale, tol=1e-12, preconditioner=preconditioner)
    assert info.converged and info.marginal_l1 <= 1e-12 and 0 < info.steps < 20 and not info.reason
    assert f.dtype == g.dtype == torch.float64
    P = dense_plan(x, y, a, b, f, g, .2, cost_scale)
    assert max((P.sum(1) - a).abs().sum(), (P.sum(0) - b).abs().sum()) <= 2e-12
    torch.testing.assert_close(P, reference(x, y, a, b, .2, cost_scale), rtol=1e-8, atol=1e-13)


def test_small_eps_where_sweeps_stall():
    """Two clusters exchange little mass, so the sweeps need thousands of iterations."""
    x, y, a, b = problem(40, 40)
    shift = torch.where(torch.arange(40) < 20, 0., 2.5).to(x)[:, None]
    x, y = .3 * x + shift, .3 * y + shift
    out = {s: sinkhorn_newton(x, y, a, b, eps=.15, sweeps=s, tol=1e-10, max_steps=k) for s, k in ((20, 60), (1000, 0))}
    assert out[20][2].converged
    assert not out[1000][2].converged and out[1000][2].marginal_l1 > 1e-6 and out[1000][2].reason == "step limit"


def test_warm_start_translation_and_gauge():
    x, y, a, b = problem()
    f, g, _ = sinkhorn_newton(x, y, a, b, eps=.2, tol=1e-12)
    _, again, info = sinkhorn_newton(x, y, a, b, eps=.2, g_init=g + 7., tol=1e-9)
    assert info.converged and info.steps == 0 and info.cg_iters == 0
    torch.testing.assert_close(again, g + 7.)
    f2, g2, info = sinkhorn_newton(x + 1e4, y + 1e4, a * 3, b * 3, eps=.2, tol=1e-9)
    assert info.converged
    torch.testing.assert_close((f2[:, None] + g2), (f[:, None] + g), rtol=0., atol=1e-6)


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("d", [2, 3])
def test_verified_warm_start_only_checks_result(monkeypatch, device, d):
    # Exercise both compensated and ordinary verification.
    x, y, a, b = problem(d=d, device=device)
    original, calls = module._all_pairs_l1, []

    def check(*args, **kwargs):
        assert args[8] == (d == 2)
        calls.append(args[5].clone())
        return original(*args, **kwargs)

    monkeypatch.setattr(module, "_all_pairs_l1", check)
    monkeypatch.setattr(module, "_improves", lambda *args: pytest.fail("unexpected warm-start comparison"))
    f, g, info = sinkhorn_newton(x, y, a, b, eps=.2, g_init=torch.zeros_like(b), tol=1e-9)
    assert info.converged and info.steps > 0
    assert len(calls) == 1 and torch.equal(calls[0], g)
    P = dense_plan(x, y, a, b, f, g, .2, 1.)
    assert max((P.sum(1) - a).abs().sum(), (P.sum(0) - b).abs().sum()) <= 1e-9


def test_zero_weights_get_finite_potentials():
    x, y, a, b = problem()
    f, g, _ = sinkhorn_newton(x, y, a, b, eps=.2, tol=1e-12)
    X, Y = (torch.cat((t, torch.full_like(t[:1], 3.))) for t in (x, y))
    A, B = (torch.cat((w, w.new_zeros(1))) for w in (a, b))
    F, G, info = sinkhorn_newton(X, Y, A, B, eps=.2, tol=1e-12)
    assert info.converged
    torch.testing.assert_close(F[:-1, None] + G[:-1], f[:, None] + g, rtol=1e-9, atol=1e-9)
    want = -.2 * torch.logsumexp((G[:-1] - (X[-1] - y).square().sum(1)) / .2 + b.log(), 0)
    torch.testing.assert_close(F[-1], want)
    want = -.2 * torch.logsumexp((F[:-1] - (Y[-1] - x).square().sum(1)) / .2 + a.log(), 0)
    torch.testing.assert_close(G[-1], want)


@pytest.mark.parametrize("entries,store", [(7, False), (1 << 24, True), (64, True)])
def test_blocks_and_storage_do_not_change_the_result(monkeypatch, entries, store):
    x, y, a, b = problem()
    f, g, info = sinkhorn_newton(x, y, a, b, eps=.2, tol=1e-11)
    monkeypatch.setattr(module.FP64Plan, "_TILE_ENTRIES", entries)
    monkeypatch.setattr(module, "fits_in_memory", lambda *a, **k: store)
    f2, g2, other = sinkhorn_newton(x, y, a, b, eps=.2, tol=1e-11)
    assert other.converged and other.steps == info.steps
    torch.testing.assert_close(f2, f, rtol=1e-9, atol=1e-10)
    torch.testing.assert_close(g2, g, rtol=1e-9, atol=1e-10)


def test_failed_steps_raise_the_shift_and_keep_the_iterate(monkeypatch):
    x, y, a, b = problem()
    original, shifts = module.solve_target, []

    def descent(plan, r, c, w, omega, h, **kwargs):
        shifts.append(omega)
        z, info, pre = original(plan, r, c, w, omega, h, **kwargs)
        return -z, info, pre

    start = torch.zeros_like(b)
    before = sinkhorn_newton(x, y, a, b, eps=.2, g_init=start, sweeps=0, max_steps=0)
    monkeypatch.setattr(module, "solve_target", descent)
    f, g, info = sinkhorn_newton(x, y, a, b, eps=.2, g_init=start, sweeps=0)
    assert not info.converged and info.reason == "no acceptable step" and info.steps == 0
    assert info.rejected == len(shifts) and all(math.isclose(q, 4 * p) for p, q in zip(shifts, shifts[1:]))
    torch.testing.assert_close(g, before[1])
    torch.testing.assert_close(f, before[0])
    assert info.marginal_l1 == before[2].marginal_l1

    def unsolved(*args, **kwargs):
        z, cg, pre = original(*args, **kwargs)
        return z, replace(cg, cg_converged=False), pre

    monkeypatch.setattr(module, "solve_target", unsolved)
    assert sinkhorn_newton(x, y, a, b, eps=.2)[2].reason == "no acceptable step"


def test_full_step_can_be_halved(monkeypatch):
    x, y, a, b = problem()
    original, omegas = module.solve_target, []

    def long(plan, r, c, w, omega, h, **kwargs):
        omegas.append(omega)
        z, info, pre = original(plan, r, c, w, omega, h, **kwargs)
        return (40 * z if len(omegas) == 1 else z), info, pre

    monkeypatch.setattr(module, "solve_target", long)
    _, _, info = sinkhorn_newton(x, y, a, b, eps=.2, tol=1e-11)
    assert info.converged and omegas[1] == 2 * omegas[0] and omegas[2] == omegas[1] / 2


def test_invalid_inputs():
    x, y, a, b = problem()
    for bad in (dict(eps=0.), dict(eps=.2, tol=0.), dict(eps=.2, preconditioner="none"), dict(eps=.2, topk=0),
                dict(eps=.2, g_init=a), dict(eps=.2, compare_warm_start="false")):
        with pytest.raises(ValueError):
            sinkhorn_newton(x, y, a, b, **bad)
    with pytest.raises(ValueError):
        sinkhorn_newton(x, y, -a, b, eps=.2)
    _, _, info = sinkhorn_newton(x, y, a, b, eps=.2, g_init=b * math.nan)
    assert not info.converged and info.reason == "nonfinite starting point"


def test_single_points():
    x, y, a, b = problem()
    for args in ((x, y[:1], a, None), (x[:1], y, None, b), (x[:1], y[:1], None, None)):
        _, _, info = sinkhorn_newton(*args, eps=.2, tol=1e-12)
        assert info.converged


@gpu
def test_refines_streaming_potentials():
    from flash_sinkhorn import SamplesLoss
    gen = torch.Generator(device="cuda").manual_seed(0)
    x, y = (torch.randn(2000, 3, device="cuda", generator=gen) for _ in range(2))
    _, g = SamplesLoss(blur=.1, scaling=.8, potentials=True, autotune=False)(x, y)
    f, g, info = sinkhorn_newton(x, y, eps=.01, g_init=g, tol=1e-9)
    assert info.converged and info.marginal_l1 <= 1e-9, info
