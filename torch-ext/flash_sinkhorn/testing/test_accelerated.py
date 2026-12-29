"""Acc-Sinkhorn against an independent dense iteration and the returned plan."""

import math

import pytest
import torch

from flash_sinkhorn import AccSinkhornInfo, sinkhorn_accelerated, sinkhorn_newton
from flash_sinkhorn import accelerated as acc

D = torch.float64
devices = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"))]


def problem(n=13, m=9, device="cpu"):
    gen = torch.Generator().manual_seed(12)
    x, y, a, b = [torch.rand(shape, generator=gen, dtype=D).to(device)
                   for shape in ((n, 3), (m, 3), n, m)]
    return x, y, a / a.sum(), b / b.sum()


def plan(x, y, a, b, f, g, eps, scale):
    c = (x[:, None] - y).square().sum(-1) * scale
    return a[:, None] * b * ((f[:, None] + g - c) / eps).exp()


def errors(p, a, b):
    return max(float((p.sum(1)-a).abs().sum()), float((p.sum(0)-b).abs().sum()))


def dense_steps(x, y, a, b, eps, scale, steps, gamma):
    """Direct formulas (2.2), (2.11), (2.18), and (3.2), without recentering the clouds."""
    cost = (x[:, None] - y).square().sum(-1) * (scale / eps)

    def state(v):
        u = a.log() - torch.logsumexp(v - cost, 1)
        p = (u[:, None] + v - cost).exp()
        c = p.sum(0)
        w = v + b.log() - c.log()
        return p, 1 - a @ u - b @ v, (b @ (b.log() - c.log())), w - w.mean()

    v = w = torch.zeros_like(b)
    restarts = used = count = 0
    parameter = gamma or 1.
    p, objective, kl, step = state(v)
    while used < steps:
        alpha = math.sqrt(2 * parameter)
        budget = math.ceil(math.log(4.) / math.log(1. + alpha)) if gamma is None else steps
        accepted = 0
        count += 1
        while accepted < budget and used < steps:
            trial = (alpha * w + step) / (1 + alpha)
            moved, value, next_kl, next_step = state(trial)
            if value <= objective - kl / (1 + math.sqrt(2.)):
                w = (alpha*w + 2*(parameter - 1)*trial + 2*next_step) / (alpha*(1 + alpha))
                v, step, p, objective, kl = trial, next_step, moved, value, next_kl
                accepted += 1
            else:
                restarts += 1
                v = w = step
                p, objective, kl, step = state(v)
            used += 1
        parameter *= .5
    return p, restarts, count


@pytest.mark.parametrize("cache", [False, True])
@pytest.mark.parametrize("gamma", [None, .02, 1.])
@pytest.mark.parametrize("steps", [0, 1, 5, 14])
def test_matches_published_updates(cache, gamma, steps):
    x, y, a, b = problem()
    eps, scale = .017, .5
    p, restarts, stages = dense_steps(x, y, a, b, eps, scale, steps, gamma)
    f, g, info = sinkhorn_accelerated(x, y, a, b, eps=eps, cost_scale=scale,
                                      max_iters=steps, tol=1e-14, cache=cache, gamma=gamma)
    assert isinstance(info, AccSinkhornInfo)
    assert (info.iterations, info.restarts, info.stages) == (steps, restarts, stages)
    assert not info.converged and info.reason == "iteration limit"
    torch.testing.assert_close(plan(x, y, a, b, f, g, eps, scale), p, atol=1e-13, rtol=1e-10)


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("cache", [False, True])
@pytest.mark.parametrize("n,m", [(29, 15), (15, 29), (5, 1), (1, 5)])
def test_both_marginals_and_zero_weights(n, m, device, cache):
    x, y, a, b = problem(n, m, device)
    if n > 1:
        a[1] = 0.
    if m > 1:
        b[-1] = 0.
    x.requires_grad_(True)
    f, g, info = sinkhorn_accelerated(x, y, 2*a, 3*b, eps=.025, tol=1e-10, cache=cache)
    assert info.converged and not info.reason
    assert f.dtype == g.dtype == D and not f.requires_grad and not g.requires_grad
    a, b = a/a.sum(), b/b.sum()
    c = (x.detach()[:, None] - y).square().sum(-1)
    p = plan(x.detach(), y, a, b, f, g, .025, 1.)
    assert errors(p,a,b) == pytest.approx(info.marginal_l1, abs=5e-14)
    assert errors(p,a,b) <= 1e-10
    torch.testing.assert_close(f, -.025*torch.logsumexp((g-c)/.025+b.log(),1), atol=5e-14, rtol=5e-14)
    torch.testing.assert_close(g[b==0], -.025*torch.logsumexp((f[:,None]-c[:,b==0])/.025+a.log()[:,None],0),
                               atol=5e-14, rtol=5e-14)


@pytest.mark.parametrize("device", devices)
def test_acc_to_acc_and_newton_warm_start(device):
    x, y, a, b = problem(17, 23, device)
    f0, g0, start = sinkhorn_accelerated(x, y, a, b, eps=.07, cost_scale=.5, tol=5e-4)
    assert start.converged
    f, g, same = sinkhorn_accelerated(x, y, a, b, eps=.07, cost_scale=.5, g_init=g0+2., tol=5e-4)
    assert same.converged and same.iterations == 0
    torch.testing.assert_close(f[:,None]+g, f0[:,None]+g0, atol=1e-13, rtol=1e-13)
    f, g, fin = sinkhorn_newton(x, y, a, b, eps=.07, cost_scale=.5, g_init=g0, sweeps=0, tol=1e-11)
    assert fin.converged and errors(plan(x,y,a,b,f,g,.07,.5),a,b) <= 1.e-11
    f, g, final = sinkhorn_accelerated(x, y, a, b, eps=.02, cost_scale=.5, g_init=g, tol=1e-9)
    assert final.converged and errors(plan(x,y,a,b,f,g,.02,.5),a,b) <= 1.e-9


def test_empty_gibbs_columns_and_tiling(monkeypatch):
    x = torch.tensor([[0.], [.1], [.2]], dtype=D)
    y = torch.tensor([[0.], [2.]], dtype=D)
    monkeypatch.setattr(acc.FP64Plan, "_TILE_ENTRIES", 3)
    for cache in (True, False):
        f, g, info = sinkhorn_accelerated(x, y, eps=.001, tol=1e-9, cache=cache)
        assert info.converged
        assert torch.isfinite(f).all() and torch.isfinite(g).all()
        assert info.marginal_l1 <= 1e-9


def test_final_check_can_veto(monkeypatch):
    x = torch.zeros(2,1,dtype=D)
    monkeypatch.setattr(acc, "_all_pairs_l1", lambda *args: 1e-5)
    _, _, info = sinkhorn_accelerated(x, x, eps=.1, tol=1e-9)
    assert not info.converged and info.reason == "final check" and info.marginal_l1 == 1e-5


@pytest.mark.parametrize("overrides", [dict(eps=0.), dict(tol=math.nan), dict(max_iters=-1),
     dict(gamma=0.), dict(gamma=1.1), dict(gamma=math.nan), dict(max_iters=True),
     dict(cache="no"), dict(g_init=torch.ones(3)), dict(g_init=torch.full((9,),math.inf))])
def test_invalid_arguments(overrides):
    with pytest.raises(ValueError):
        sinkhorn_accelerated(*problem(), **dict({"eps": .1}, **overrides))


@pytest.mark.parametrize("cache", [False, True])
def test_small_kl_does_not_certify_l1(cache):
    x = torch.tensor([[0.], [1.]], dtype=D)
    a = torch.tensor([.50005, .49995], dtype=D)
    b = torch.full((2,), .5, dtype=D)
    f, g, info = sinkhorn_accelerated(x, x, a, b, eps=.02, tol=1.e-8, max_iters=0, cache=cache)
    c = plan(x, x, a, b, f, g, .02, 1.).sum(0)
    assert (b @ (b.log() - c.log())) < 1.e-8
    assert info.marginal_l1 == pytest.approx(1.e-4)
    assert not info.converged and info.reason == "iteration limit"


def test_cached_and_tiled_agree_after_restarts():
    x, y, a, b = problem(21, 19)
    kw = dict(eps=.005, max_iters=2500, tol=1.e-10, gamma=.01)
    f, g, cached = sinkhorn_accelerated(x, y, a, b, cache=True, **kw)
    u, v, tiled = sinkhorn_accelerated(x, y, a, b, cache=False, **kw)
    assert cached.restarts and tiled.restarts
    assert cached.converged and tiled.converged
    torch.testing.assert_close(plan(x, y, a, b, f, g, .005, 1.),
                               plan(x, y, a, b, u, v, .005, 1.), atol=2.e-10, rtol=1.e-8)


def test_constant_warm_start_large_gauge():
    x, y, a, b = problem()
    z = b.new_zeros(len(b))
    shift = b.new_full((len(b),), 1.e308)
    out = [sinkhorn_accelerated(x, y, a, b, eps=.03, max_iters=0, g_init=g) for g in (z,shift)]
    for a0, a1 in zip(out[0][:2],out[1][:2]):
        torch.testing.assert_close(a0, a1, rtol=0., atol=0.)


@pytest.mark.parametrize("cache", [False, True])
def test_failed_candidate_check_can_recover(cache):
    # FP64 roundoff at the first internal stopping candidate is large
    # enough to reverse acceptance on the original coordinates.
    x = torch.zeros(1, 1, dtype=D)
    y = torch.tensor([[0.], [1.]], dtype=D)
    b = torch.tensor([15., 85.], dtype=D)
    f, g, info = sinkhorn_accelerated(x, y, b=b, eps=1.e-9, cache=cache)
    assert info.converged
    assert info.marginal_l1 <= 1.e-6


@pytest.mark.parametrize("cache", [False, True])
def test_zero_cost_at_subnormal_epsilon(cache):
    x = torch.zeros(1, 1, dtype=D)
    f, g, info = sinkhorn_accelerated(x, x, eps=1.e-310, cache=cache)
    assert info.converged and info.marginal_l1 == 0.
    assert f.item() == g.item() == 0.


def test_uneven_target_weights_and_small_epsilon():
    x, y, a, _ = problem(15, 11)
    b = torch.logspace(-12, 0, len(y), dtype=D)
    b /= b.sum()
    plans = []
    for cache in (True, False):
        f, g, info = sinkhorn_accelerated(x, y, a, b, eps=1.e-4, cache=cache, tol=1.e-9)
        p = plan(x, y, a, b, f, g, 1.e-4, 1.)
        assert info.converged and errors(p, a, b) < 1.e-9
        assert info.restarts > 0
        plans.append(p)
    torch.testing.assert_close(*plans, atol=2.e-9, rtol=1.e-8)


def test_tiled_trial_reuses_geometry(monkeypatch):
    x, y, a, b = problem()
    count = []
    original = acc._Kernel._scores

    def record(self, gram, x2, v):
        count.append(1)
        return original(self, gram, x2, v)

    monkeypatch.setattr(acc._Kernel, "_scores", record)
    _, _, info = sinkhorn_accelerated(x, y, a, b, eps=.017, cost_scale=.5,
                                     gamma=.02, max_iters=14, cache=False)
    assert info.restarts > 0
    assert len(count) == 1 + info.iterations + info.restarts


@pytest.mark.parametrize("cache", [False, True])
def test_recheck_after_borderline_failure(cache):
    # Several successive candidates can straddle the original-coordinate
    # tolerance. A larger budget must not skip an earlier verified solution.
    x = torch.zeros(1, 1, dtype=D)
    y = torch.tensor([[0.], [1.]], dtype=D)
    b = torch.tensor([24., 76.], dtype=D)
    kw = dict(eps=1.e-5, b=b, cache=cache, tol=1.e-11)
    f, g, short = sinkhorn_accelerated(x, y, **kw, max_iters=27)
    u, v, long = sinkhorn_accelerated(x, y, **kw, max_iters=40)
    assert short.converged and long.converged
    assert short.iterations == long.iterations
    torch.testing.assert_close(f, u, rtol=0., atol=0.)
    torch.testing.assert_close(g, v, rtol=0., atol=0.)
