"""Newton refinement at the limits of FP64, and its branch decisions."""

from dataclasses import replace
from itertools import product
import gc
import math
import weakref

import pytest
import torch
import flash_sinkhorn as package
import flash_sinkhorn.newton as mod
from flash_sinkhorn import sinkhorn_newton as solve

D = torch.float64


def vec(*v):
    return torch.tensor(v, dtype=D)


def cloud(*v):
    return vec(*v)[:, None]


def normalize(w):
    u = w / w.max()
    return u / u.sum()


def marginals(x, y, a, b, f, g, eps, scale=1.0):
    # Independent small-problem oracle. No recentering, cdist, OTT conversion,
    # Gram formula or premature addition of log weights to huge potentials.
    a, b = normalize(a.double()), normalize(b.double())
    rows, cols = [[] for _ in a], [[] for _ in b]
    for i, j in product(range(len(a)), range(len(b))):
        if a[i] == 0 or b[j] == 0:
            continue
        C = scale * math.fsum((float(s) - float(t)) ** 2 for s, t in zip(x[i], y[j]))
        logp = math.fsum((float(f[i]), float(g[j]), -C)) / eps + math.log(a[i]) + math.log(b[j])
        p = math.exp(logp) if logp < 710 else math.inf
        rows[i].append(p)
        cols[j].append(p)
    return tuple(
        math.fsum(abs(math.fsum(v) - float(w)) for v, w in zip(parts, weights))
        for parts, weights in ((rows, a), (cols, b))
    )


def dense(x, y, a, b, g, eps, scale):
    C = scale * (x[:, None] - y).square().sum(2)
    f = -eps * torch.logsumexp((g - C) / eps + b.log(), 1)
    p = ((f[:, None] + g - C) / eps + a.log()[:, None] + b.log()).exp()
    return f, p, b - p.sum(0)


def trace_solves(monkeypatch):
    orig = mod.solve_target
    calls = []

    def record(plan, a, c, w, omega, h, **kw):
        z, cg, pre = orig(plan, a, c, w, omega, h, **kw)
        calls.append((a, c, w, omega, h, kw, z, cg, pre.degree))
        return z, cg, pre

    monkeypatch.setattr(mod, "solve_target", record)
    return calls


@pytest.mark.parametrize("mode,k,expected", [("topk", 3, 3), ("topk", 1, 1), ("jacobi", 3, 1)])
@pytest.mark.parametrize("store", [False, True])
def test_schur_equation_gauge_and_step(monkeypatch, mode, k, expected, store):
    assert package.NewtonInfo is mod.NewtonInfo and solve is mod.sinkhorn_newton
    x, y = cloud(-0.2, 0.4, 1), cloud(-0.3, 0.9)
    A, B = vec(2, 3, 5), vec(3, 7)
    a, b = A / A.sum(), B / B.sum()
    eps, scale, g0 = 0.37, 0.5, vec(0.1, -0.04)
    f0, P, r = dense(x, y, a, b, g0, eps, scale)
    calls = trace_solves(monkeypatch)
    monkeypatch.setattr(mod, "fits_in_memory", lambda device, n, copies: store)
    f, g, info = solve(
        x,
        y,
        A,
        B,
        eps=eps,
        g_init=g0,
        sweeps=0,
        max_steps=1,
        topk=k,
        cost_scale=scale,
        preconditioner=mode,
        tol=1e-12,
    )
    ((wa, c, w, omega, h, kw, z, cg, degree),) = calls
    assert kw == dict(k=expected, max_iter=250, rtol=0.03)
    assert omega == 1e-4 and cg.cg_converged and (degree > 0) == (expected > 1)
    for actual, want in ((wa, a), (c, P.sum(0)), (w, b), (h, eps * r)):
        torch.testing.assert_close(actual, want, atol=2e-15, rtol=2e-14)
    T = c.diag() - P.T @ (P / a[:, None]) + omega * b.diag()
    exact = torch.linalg.solve(T, eps * r)
    torch.testing.assert_close(z, exact - b @ exact, rtol=1e-11, atol=1e-13)
    assert abs(b @ z) < 1e-15 and r @ z > 0 and abs(b @ (g - g0)) < 1e-14
    assert ((T @ z - h) / b.sqrt()).norm() <= 0.03 * (h / b.sqrt()).norm()
    assert info.steps == 1 and info.cg_iters == 1 and info.omega == 5e-5
    torch.testing.assert_close(g, g0 + z, rtol=1e-13, atol=1e-14)
    torch.testing.assert_close(f, dense(x, y, a, b, g, eps, scale)[0], rtol=1e-13, atol=1e-14)


def test_strict_armijo_first_passing_trial(monkeypatch):
    # Full step cuts the marginal residual, yet causes a large dual loss.
    x, y = cloud(0), cloud(0, 0)
    a, b, g0 = vec(1), vec(0.7, 0.3), vec(-6.0, 0.0)
    f0, _, r = dense(x, y, a, b, g0, 1.0, 1.0)
    calls = trace_solves(monkeypatch)
    _, g, info = solve(x, y, a, b, eps=1.0, sweeps=0, g_init=g0, max_steps=1)
    z = calls[0][6]
    noise = 16 * torch.finfo(D).eps * (a @ f0.abs() + b @ g0.abs() + 1.0)
    for j in range(20):
        t = 0.5**j
        gt = g0 + t * z
        ft, _, rt = dense(x, y, a, b, gt, 1.0, 1.0)
        change = a @ (ft - f0) + b @ (gt - g0)
        if j == 0:
            assert rt.abs().sum() < r.abs().sum() and change < -1
        if rt.abs().sum() < r.abs().sum() and change >= 1e-4 * t * (r @ z) - noise:
            break
    assert 0 < j < 19 and info.omega == 2e-4 and info.steps == 1
    torch.testing.assert_close(g, gt, atol=1e-12, rtol=0.0)


def test_rounding_allows_small_negative_change():
    x, y = cloud(0), cloud(0, 0)
    a, b, g0 = vec(1), vec(0.5, 0.5), vec(0.5 - 34 * 1e-11, 0.5 + 34 * 1e-11)
    f0, _, r = dense(x, y, a, b, g0, 1.0, 1.0)
    f, g, info = solve(
        x, y, a, b, g_init=g0, sweeps=0, max_steps=1, eps=1.0, tol=1e-12, preconditioner="jacobi"
    )
    delta = float(a @ (f - f0) + b @ (g - g0))
    noise = 16 * torch.finfo(D).eps * float(a @ f0.abs() + b @ g0.abs() + 1.0)
    assert info.converged and info.steps == 1 and info.omega == 5e-5
    assert 1e-4 * float(r @ (g - g0)) - noise <= delta < 0


@pytest.mark.parametrize("fault", ["descent", "nan", "zero", "cg", "all_trials"])
def test_retry_budget_and_plan_lifetime(monkeypatch, fault):
    x, y, g0 = cloud(0), cloud(0, 0), vec(-0.1, 0.1)
    original, init = mod.solve_target, mod._Point.__init__
    refs, peaks, omega_list, iterations = [], [], [], []

    def record(self, *args):
        init(self, *args)
        assert self.P is not None
        refs.append(weakref.ref(self.P))
        peaks.append(sum(ref() is not None for ref in refs))

    def injected(plan, a, c, w, omega, h, **kw):
        z, cg, pre = original(plan, a, c, w, omega, h, **kw)
        omega_list.append(omega)
        iterations.append(cg.cg_iters)
        if fault == "cg":
            cg = replace(cg, cg_converged=False)
        factor = dict(descent=-1, nan=math.nan, zero=0, cg=1, all_trials=1e9)[fault]
        return factor * z, cg, pre

    def force(device, n, copies):
        assert n == 2 and copies == 2
        return True

    monkeypatch.setattr(mod, "fits_in_memory", force)
    monkeypatch.setattr(mod._Point, "__init__", record)
    monkeypatch.setattr(mod, "solve_target", injected)
    f, g, info = solve(x, y, g_init=g0, sweeps=0, eps=1.0)
    assert not info.converged and info.reason == "no acceptable step" and info.steps == 0
    assert info.rejected == 8 and info.cg_iters == sum(iterations) and info.omega == 6.5536
    assert omega_list == [1e-4 * 4**i for i in range(8)]
    assert torch.equal(g, g0)
    assert len(refs) == (161 if fault == "all_trials" else 1)
    assert max(peaks) == (2 if fault == "all_trials" else 1)
    gc.collect()
    assert not any(ref() is not None for ref in refs)


def test_stored_plans_sweeps_and_acceptance(monkeypatch):
    x, y = cloud(-1, 0, 0.4, 2), cloud(-2, -0.5, 1)
    init = mod._Point.__init__
    refs, peaks = [], []

    def record(self, *args):
        init(self, *args)
        refs.append(weakref.ref(self.P))
        peaks.append(sum(ref() is not None for ref in refs))

    monkeypatch.setattr(mod, "fits_in_memory", lambda *a, **kw: True)
    monkeypatch.setattr(mod._Point, "__init__", record)
    f, g, info = solve(x, y, eps=0.5, tol=1e-11, sweeps=3)
    assert info.converged and info.steps > 1 and len(refs) >= 4 + info.steps
    assert max(peaks) == 2 and not any(ref() is not None for ref in refs)


@pytest.mark.parametrize("mode", ["topk", "jacobi"])
def test_empty_column_warm_and_cold(monkeypatch, mode):
    x, y = cloud(0), cloud(0, 1)
    calls = trace_solves(monkeypatch)
    _, _, cold = solve(x, y, eps=1e-3, sweeps=0, preconditioner=mode)
    assert calls[0][1][1] == 0 and calls[0][2][1] == 0.5
    assert all(c[7].cg_converged for c in calls)
    assert cold.reason == "no acceptable step" and cold.rejected == 8
    assert cold.topk_fallbacks == (8 if mode == "topk" else 0)
    f, g, warm = solve(x, y, eps=1e-3, sweeps=1, tol=1e-11, preconditioner=mode)
    assert warm.converged and warm.cg_iters == 0 and torch.isfinite(g).all()
    assert max(marginals(x, y, vec(1), vec(1, 1), f, g, 1e-3)) < 1e-11
    _, _, recover = solve(x, y, eps=1e-4, sweeps=0, preconditioner=mode)
    assert recover.converged and recover.steps == 1 and recover.omega == 2e-4


def test_step_limit_and_nonfinite():
    x, y = cloud(0), cloud(0, 1)
    _, _, info = solve(x, y, eps=1.0, sweeps=0, max_steps=0)
    assert not info.converged and info.reason == "step limit" and info.cg_iters == 0
    _, _, bad = solve(x, y, eps=1.0, g_init=vec(0, math.nan))
    assert not bad.converged and bad.reason == "nonfinite starting point"


def test_original_gauge_and_translation_and_detach():
    x, y = cloud(-0.5, 1.0, 1.25), cloud(0.5, -0.75, 1.25)
    a, b = vec(2, 0, 3), vec(3, 4, 0)
    g0 = vec(0.25, 0.5, math.nan)
    data = [v.requires_grad_() for v in (x, y, a, b, g0)]
    old = [v.detach().clone() for v in data]
    f, g, i = solve(x, y, a, b, eps=0.5, tol=1e-11, g_init=g0, sweeps=0)
    assert i.converged and i.steps > 0 and all(z.grad_fn is None and not z.requires_grad for z in (f, g))
    assert torch.is_grad_enabled() and all(v.grad is None for v in data)
    for v, u in zip(data, old):
        torch.testing.assert_close(v, u, equal_nan=True, atol=0.0, rtol=0.0)
    assert abs(normalize(b[:2]) @ (g[:2] - g0[:2])) < 1e-12
    shift = 2.0**30
    F, G, j = solve(x + shift, y + shift, 5 * a, 7 * b, eps=0.5, tol=1e-11, g_init=g0 + 3, sweeps=0)
    assert j.converged
    torch.testing.assert_close(F, f - 3, atol=2e-10, rtol=0.0)
    torch.testing.assert_close(G, g + 3, atol=2e-10, rtol=0.0)


@pytest.mark.parametrize("seed", range(12))
def test_random_clouds(seed):
    rng = torch.Generator().manual_seed(seed)
    n, m, d = 2 + seed % 6, 3 + seed % 5, 1 + seed % 3
    X, Y = [torch.randn(k, d, dtype=D, generator=rng) for k in (n, m)]
    a, b = [torch.rand(k, dtype=D, generator=rng) + 0.05 for k in (n, m)]
    if seed % 2:
        a[0] = b[-1] = 0
    A, B = a * 1e90, b * 1e-90
    eps, scale = (0.35, 0.5) if seed % 3 else (0.65, 1.0)
    f, g, i = solve(X, Y, A, B, eps=eps, cost_scale=scale, tol=1e-10, topk=2)
    actual = max(marginals(X, Y, A, B, f, g, eps, scale))
    assert i.converged and actual <= 1e-10 and abs(i.marginal_l1 - actual) < 1e-13
    wa, wb = normalize(a), normalize(b)
    on_x, on_y = wa > 0, wb > 0
    C = (X[:, None] - Y).square().sum(2) * scale
    ff = -eps * torch.logsumexp((g[on_y] - C[:, on_y]) / eps + wb[on_y].log(), 1)
    gg = -eps * torch.logsumexp((f[on_x, None] - C[on_x]) / eps + wa[on_x, None].log(), 0)
    torch.testing.assert_close(f, ff, atol=2e-13, rtol=1e-13)
    torch.testing.assert_close(g[~on_y], gg[~on_y], atol=2e-13, rtol=1e-13)


# Counterexamples. Each asserts the intended contract, without taking the reported error on trust.
@pytest.mark.parametrize("case", ["gauge", "ordinary", "center"])
def test_final_certificate(case):
    if case == "center":
        L = 2.0**60
        x, y, g0, eps, tol = cloud(0, L), cloud(1, L), vec(math.log(2), math.log(2)), 1.0, 1e-6
    elif case == "ordinary":
        x, y, g0, eps, tol = cloud(0), cloud(0.1), vec(17), 1e-4, 1e-12
    else:
        x, y, g0, eps, tol = cloud(0), cloud(1), vec(2.0**54), 1.0, 1e-6
    f, g, i = solve(x, y, g_init=g0, eps=eps, tol=tol)
    actual = max(marginals(x, y, torch.ones(len(x)), torch.ones(len(y)), f, g, eps))
    print(case, i, "actual", actual)
    assert not i.converged and i.reason == "final check" and actual > tol
    assert i.marginal_l1 == pytest.approx(actual, abs=1e-15, rel=1e-10)


@pytest.mark.parametrize("side", ["x", "y"])
def test_finite_weights_whose_sum_overflows(side):
    x = y = cloud(0, 1)
    a, b = vec(1, 1), vec(1, 1)
    (a if side == "x" else b).mul_(1e308)
    f, g, i = solve(x, y, a, b, eps=1.0)
    assert i.converged and max(marginals(x, y, a, b, f, g, 1.0)) <= 1e-6


def test_zero_weight_extension_cancellation():
    L = 2.0**30
    x = y = cloud(-L, L, -L + 1)
    w = vec(1, 1, 0)
    f, g, i = solve(x, y, w, w, g_init=vec(math.log(2), math.log(2), 0), eps=1.0)
    print("extension", f, g, i)
    assert i.converged
    assert f[-1] == pytest.approx(1.0, abs=1e-14)
    assert g[-1] == pytest.approx(1.0 + math.log(2), abs=1e-14)


def test_zero_weight_extension_overflow():
    x, y = cloud(-1, 1, 1e10), cloud(-1, 1)
    f, g, i = solve(x, y, vec(1, 1, 0), eps=1e-300, g_init=vec(*([1e-300 * math.log(2)] * 2)))
    assert i.converged and math.isfinite(f[-1]) and f[-1] == pytest.approx((1e10 - 1) ** 2)


@pytest.mark.parametrize("position", ["x", "g_init"])
def test_forward_ad_isolation(position):
    from torch.autograd.forward_ad import dual_level, make_dual, unpack_dual

    x, y, g0 = cloud(0), cloud(0.5), vec(0)
    with dual_level():
        if position == "x":
            x = make_dual(x, torch.ones_like(x))
        else:
            g0 = make_dual(g0, torch.ones_like(g0))
        f, g, info = solve(x, y, eps=0.25, g_init=g0)
        assert info.converged
        assert unpack_dual(f).tangent is None and unpack_dual(g).tangent is None


def test_negative_infinite_active_warm_start():
    _, g, i = solve(cloud(0), cloud(0, 1), b=vec(1, 1e-10), g_init=vec(0, -math.inf), eps=1.0)
    assert not i.converged and i.reason == "nonfinite starting point"


def test_large_common_translation():
    x = y = cloud(1e308)
    f, g, i = solve(x, y, eps=1.0)
    assert i.converged and float(f + g) == 0.0


def test_accepted_shift_upper_bound(monkeypatch):
    orig = mod.solve_target
    omegas = []

    def force(plan, a, c, w, omega, h, **kw):
        omegas.append(omega)
        z, cg, pre = orig(plan, a, c, w, omega, h, **kw)
        if len(omegas) == 1:
            z = 3 * z
        if 2 <= len(omegas) <= 8:
            cg = replace(cg, cg_converged=False)
        return z, cg, pre

    monkeypatch.setattr(mod, "solve_target", force)
    _, _, info = solve(cloud(0), cloud(0, 0), g_init=vec(-0.1, 0.1), eps=1.0, sweeps=0, max_steps=2)
    assert len(omegas) == 9 and omegas[-1] == 3.2768 and info.steps == 2 and info.rejected == 7
    assert info.omega == 1.0


def test_final_check_does_not_skip_recoverable_step():
    x, y, a, b = cloud(0), cloud(0, 1), vec(1), vec(0.25, 0.75)
    start = vec(0, 1 - 15 * math.ulp(1.0))
    for tol in (1.2e-9, 1.25e-9):
        f, g, i = solve(x, y, a, b, g_init=start, eps=1e-6, sweeps=0, tol=tol)
        actual = max(marginals(x, y, a, b, f, g, 1e-6))
        print("recoverable", tol, i, "actual", actual)
        assert i.steps == 1 and i.converged and actual <= tol


def test_final_check_veto_with_no_budget():
    # With zero accepted steps left a failed check still vetoes success.
    x, y, b = cloud(0), cloud(0, 1), vec(0.25, 0.75)
    _, _, i = solve(
        x, y, b=b, g_init=vec(0, 1 - 15 * math.ulp(1.0)), eps=1e-6, sweeps=0, tol=1.25e-9, max_steps=0
    )
    assert not i.converged and i.reason == "final check" and i.marginal_l1 > 1.25e-9


@pytest.mark.parametrize("tol,compare,keep_start,converged", [
    (2.5e-8, False, False, True),  # Both pass. Accept the new solution.
    (2.5e-8, True, True, True),    # Both pass. Prefer the smaller error.
    (1.5e-8, False, True, True),   # Only the start passes.
    (0.5e-8, False, True, False),  # Neither passes. Return the better start.
])
def test_warm_start_selection(monkeypatch, tol, compare, keep_start, converged):
    x, y, a, b = cloud(0), cloud(0, 0), vec(1), vec(0.5, 0.5)
    start = vec(-1e-8, 1e-8)
    init = mod._Point.__init__

    def biased_columns(self, *args):
        # Model a fixed rounding error in the working log masses. One sweep
        # cancels it there, but increases the actual L1 error from 1e-8 to 2e-8.
        init(self, *args)
        self.log_c += vec(-2e-8, 2e-8)
        self.c = self.log_c.exp()
        self.r = b - self.c
        self.error = float(self.r.abs().sum())

    monkeypatch.setattr(mod._Point, "__init__", biased_columns)
    f, g, info = solve(x, y, a, b, g_init=start, eps=1., tol=tol, sweeps=1, max_steps=0,
                       compare_warm_start=compare)
    assert torch.equal(g, start) == keep_start
    actual = max(marginals(x, y, a, b, f, g, 1.))
    assert actual == pytest.approx(1e-8 if keep_start else 2e-8, abs=1e-15)
    assert info.marginal_l1 == pytest.approx(actual, abs=1e-15)
    assert info.converged == converged == (actual <= tol)
    assert info.reason == ("" if converged else "final check")


def test_extension_failure_retains_better_warm_start():
    # The active solve can meet tol even though the c-transform overflows
    # at a distant zero-mass source. Preserve the exact active start on failure.
    x, y, a = cloud(0, 1e200), cloud(0, 1), vec(1, 0)
    start = vec(65536., 65537.)
    f, g, info = solve(x, y, a=a, eps=3e-5, tol=2e-7, g_init=start, sweeps=0, max_steps=1)
    assert info.steps == 1
    assert not info.converged and info.reason == "final check"
    assert not torch.isfinite(f[1])
    assert torch.equal(g, start) and info.marginal_l1 == 0.


def test_defaults_and_last_trial(monkeypatch):
    import inspect

    defaults = inspect.signature(solve).parameters
    assert [defaults[k].default for k in ("max_steps", "sweeps", "tol", "topk", "preconditioner")] == [
        60,
        5,
        1e-6,
        40,
        "topk",
    ]
    assert (mod.FORCING, mod.ARMIJO, mod.TRIALS, mod.MAX_CG) == (0.03, 1.0e-4, 20, 250)
    assert (mod.SHIFT_START, mod.SHIFT_MIN, mod.SHIFT_MAX, mod.SHIFT_FAIL) == (1.0e-4, 1.0e-9, 1.0, 5.0)
    orig = mod.solve_target
    steps = []

    def long(*args, **kw):
        z, cg, pre = orig(*args, **kw)
        steps.append(z)
        return 2.0**19 * z, cg, pre

    monkeypatch.setattr(mod, "solve_target", long)
    g0 = vec(-0.1, 0.1)
    _, g, i = solve(cloud(0), cloud(0, 0), g_init=g0, eps=1.0, sweeps=0, max_steps=1)
    assert i.steps == 1 and len(steps) == 1 and i.omega == 2.0e-4
    torch.testing.assert_close(g, g0 + steps[0], atol=1e-15, rtol=0.0)


def test_accepted_shift_floor(monkeypatch):
    orig = mod.solve_target
    shifts = []

    def short(plan, a, c, w, omega, h, **kw):
        shifts.append(omega)
        z, cg, pre = orig(plan, a, c, w, omega, h, **kw)
        return 0.1 * z, cg, pre

    monkeypatch.setattr(mod, "solve_target", short)
    _, _, i = solve(cloud(0), cloud(0, 0), g_init=vec(-0.1, 0.1), eps=1.0, sweeps=0, max_steps=20)
    assert i.steps == 20 and i.rejected == 0 and i.reason == "step limit"
    assert shifts == [max(1e-9, 1e-4 * 0.5**j) for j in range(20)]
    assert i.omega == 1e-9


def test_multiple_check_and_extension_tiles():
    x, y = torch.zeros(1026, 1, dtype=D), torch.zeros(1026, 1, dtype=D)
    x[-1], y[-1] = 1.0, 2.0
    w = torch.ones(1026, dtype=D)
    w[-1] = 0.0
    f, g, i = solve(x, y, w, w, eps=0.5, tol=1e-12)
    assert i.converged and i.marginal_l1 < 1e-12
    assert float(f[-1]) == pytest.approx(1.0, abs=1e-13)
    assert float(g[-1]) == pytest.approx(4.0, abs=1e-13)


def test_weight_validation():
    for bad in (vec(0, 0), vec(-1, 2), vec(math.nan, 1), vec(1, math.inf)):
        for side in ("a", "b"):
            with pytest.raises(ValueError, match="Weights"):
                solve(cloud(0, 1), cloud(1, 2), eps=0.1, **{side: bad})
