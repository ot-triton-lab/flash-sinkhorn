"""Alternating fine updates of the multiscale solver."""
import math

import pytest
import torch

import flash_sinkhorn.multiscale.alternating as alternating
import flash_sinkhorn.multiscale.coarse as coarse
import flash_sinkhorn.multiscale.solver as solver
from flash_sinkhorn import SamplesLoss
from flash_sinkhorn.multiscale import preprocess_coordinates, solve_multiscale
from flash_sinkhorn.multiscale.alternating import AlternatingFine, UncertifiedUpdate

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
TOL = 5e-3


def _randn(n, seed):
    return torch.randn(n, 3, generator=torch.Generator().manual_seed(seed))


def _problem(kind, n=16384):
    x, y = _randn(n, 0), _randn(n, 1) * torch.tensor([.5, 1., 1.5]) + torch.tensor([1., 0., 0.])
    a, b = torch.ones(n), torch.ones(n)
    if kind == "rectangular":
        y, b = y[:n // 3], b[:n // 3]
    elif kind == "zero weights":
        a[x[:, 0] > .8], b[::7] = 0., 0.
    elif kind == "lognormal weights":
        a, b = torch.exp(2 * _randn(n, 5)[:, 0]), torch.exp(2 * _randn(n, 6)[:, 0])
    elif kind == "separated clusters":   # far apart, with different masses in the two clouds
        centers = torch.tensor([[0., 0, 0], [8, 0, 0], [0, 8, 0], [0, 0, 8]]).repeat_interleave(n // 4, 0)
        x, y = .3 * x + centers, .3 * _randn(n, 1) + centers + .2
        a, b = (torch.tensor(m).repeat_interleave(n // 4) for m in ([.4, .3, .2, .1], [.1, .2, .3, .4]))
    x, y, a, b = x.cuda(), y.cuda(), (a / a.sum()).cuda(), (b / b.sum()).cuda()
    return (*preprocess_coordinates(x, y, a, b), a, b)


def _marginal_error(x, y, a, b, f, g, eps):
    """All pairs in FP64."""
    x, y, a, b, f, g = (t.double() for t in (x, y, a, b, f, g))
    col, row = torch.zeros_like(b), []
    for s in range(0, len(x), 1024):
        P = ((f[s:s + 1024, None] + g - torch.cdist(x[s:s + 1024], y).square()) / eps).exp() * a[s:s + 1024, None] * b
        row.append(P.sum(1))
        col += P.sum(0)
    return max(float((torch.cat(row) - a).abs().sum()), float((col - b).abs().sum()))


@gpu
@pytest.mark.parametrize("kind,blur", [("gaussian", .15), ("gaussian", .1), ("rectangular", .15), ("zero weights", .15),
                                       ("lognormal weights", .15), ("separated clusters", .15)])
def test_accepted_pairs_meet_the_tolerance(kind, blur):
    x, y, a, b = _problem(kind)
    f, g, info = solve_multiscale(x, y, a, b, blur ** 2, TOL, fine_method="alternating")
    assert info.accepted and info.stop == "accepted"
    assert info.fine_method == "alternating" and info.alternating_updates == info.fine_updates > 0
    assert _marginal_error(x, y, a, b, f, g, blur ** 2) <= 1.05 * TOL


@gpu
def test_fewer_updates_and_the_same_cost():
    x, y, a, b = _problem("gaussian", 32768)
    out = {}
    for method in ("symmetric", "alternating"):
        f, g, info = solve_multiscale(x, y, a, b, .01, 1e-3, fine_method=method)
        assert info.accepted and info.fine_method == method
        out[method] = float((a * f).sum() + (b * g).sum()), info
    (c0, i0), (c1, i1) = out["symmetric"], out["alternating"]
    assert i0.mask_builds == 0 and i1.mask_builds > 0 and i1.alternating_updates == i1.fine_updates
    assert i1.fine_updates < i0.fine_updates
    assert abs(c1 - c0) <= 1e-3 * abs(c0)


def _omitted_mass(geo, crow, col, f_hat, g_hat, eps):
    """FP64 mass outside the admitted tiles at a shifted pair."""
    B, f, g = geo["B"], (f_hat + geo["alpha"]).double(), (g_hat + geo["beta"]).double()
    x, y, a, b = (geo[k].double() for k in ("x_s", "y_s", "a_s", "b_s"))
    total, crow, col = 0., crow.tolist(), col.long()
    for i in range(len(crow) - 1):
        rows = slice(i * B, (i + 1) * B)
        P = ((f[rows, None] + g - torch.cdist(x[rows], y).square()) / eps).exp() * a[rows, None] * b
        blocks = P.view(B, -1, B).sum((0, 2))
        blocks[col[crow[i]:crow[i + 1]]] = 0.
        total += float(blocks.sum())
    return total


@gpu
@pytest.mark.parametrize("slack", [alternating.DRIFT_SLACK, 1.5])
def test_updates_stay_certified(monkeypatch, slack):
    """Sum the mass each producing mask omits, for both half-steps. A small slack forces retries."""
    x, y, a, b = _problem("gaussian", 16384)
    eps, omitted, produced = .01, [], {}
    update, source, target = AlternatingFine._update, alternating._ReusedMask.source, alternating._ReusedMask.target
    monkeypatch.setattr(alternating, "DRIFT_SLACK", slack)
    monkeypatch.setattr(alternating._ReusedMask, "source", lambda m, *p: (produced.update(source=m), source(m, *p))[1])
    monkeypatch.setattr(alternating._ReusedMask, "target", lambda m, *p: (produced.update(target=m), target(m, *p))[1])

    def checked(self, q):
        g_before = self.g
        error = update(self, q)
        pairs = [(produced["source"], g_before), (produced["target"], self.g)]
        if q == 1.:
            pairs.append((produced["target"], self.candidate.g_hat))
        for mask, g in pairs:
            omitted.append(_omitted_mass(self.geo, mask.crow, mask.col, self.f, g, eps))
        return error
    monkeypatch.setattr(AlternatingFine, "_update", checked)
    _, _, info = solve_multiscale(x, y, a, b, eps, TOL, fine_method="alternating")
    assert info.accepted and info.alternating_updates >= 5 and len(omitted) > 2 * info.alternating_updates
    assert info.mask_builds > 1 and (info.mask_retries > 0 or slack > 2)
    assert max(omitted) <= TOL / 4


@gpu
def test_uncertified_updates_return_to_the_symmetric_ones(monkeypatch):
    x, y, a, b = _problem("gaussian")
    update, calls = AlternatingFine._update, []

    def failing(self, q):
        calls.append(1)
        if len(calls) > 5:
            raise UncertifiedUpdate("test")
        return update(self, q)
    monkeypatch.setattr(AlternatingFine, "_update", failing)
    f, g, info = solve_multiscale(x, y, a, b, .01, TOL, fine_method="alternating")
    assert info.accepted and info.fine_method == "symmetric"
    assert info.alternating_updates == 5 and info.fine_updates > 5
    assert _marginal_error(x, y, a, b, f, g, .01) <= 1.05 * TOL


@gpu
def test_the_work_budget_stops_it(monkeypatch):
    x, y, a, b = _problem("gaussian")
    monkeypatch.setattr(solver, "WORK_PER_POINT", 1e5)
    f, g, info = solve_multiscale(x, y, a, b, .01, 1e-3, fine_method="alternating")
    assert not info.accepted and info.stop == "budget"
    assert info.alternating_updates == info.fine_updates > 0
    assert info.fine_work <= 1e5 * len(x) and torch.isfinite(f).all() and torch.isfinite(g).all()


@gpu
def test_a_stall_returns_the_best_candidate(monkeypatch):
    """Nothing is accepted: the solver must stop and return its best checked pair."""
    x, y, a, b = _problem("gaussian", 8192)
    evaluate = solver.C.SampledCheck.evaluate
    monkeypatch.setattr(solver.C.SampledCheck, "evaluate", lambda self, *p: dict(evaluate(self, *p), accepted=False))
    monkeypatch.setattr(solver.C.SampledCheck, "evaluate_fp64", lambda self, *p: dict(evaluate(self, *p), accepted=False))
    f, g, info = solve_multiscale(x, y, a, b, .02, TOL, fine_method="alternating")
    assert not info.accepted and info.stop in ("stalled", "ceiling")
    steps = [r["step"] for r in info.checks if r["kind"] == "ordinary"]
    assert {64, 128, 192} <= set(steps)      # one check at every window
    ranks = {r["candidate"]: r["rank"] for r in reversed(info.checks) if r["rank"] is not None}
    returned = {r["candidate"] for r in info.checks if r["returned"]}
    assert ranks[next(iter(returned))] == min(ranks.values())
    assert len({r["candidate"] for r in info.checks if r["returned"]}) == 1  # the FP64 re-check adds a record
    assert _marginal_error(x, y, a, b, f, g, .02) <= TOL


@gpu
def test_debiasing_uses_one_update_rule():
    x, y, a, b = _problem("gaussian", 16384)  # large enough that every solve needs sparse updates
    costs = {}
    for method in ("alternating", "symmetric"):
        loss = SamplesLoss(blur=.15, backend="multiscale", tol=TOL, debias=True, fine_method=method)
        costs[method] = float(loss(x, y))
        result = loss.last_multiscale_result
        assert result.all_accepted
        for info in (result.xy, result.xx, result.yy):
            assert info.fine_method == method and (info.alternating_updates > 0) == (method == "alternating")
    assert costs["alternating"] == pytest.approx(costs["symmetric"], rel=2e-3)
    same = float(SamplesLoss(blur=.15, backend="multiscale", tol=TOL, debias=True)(x, x.clone()))
    assert abs(same) < 1e-7  # mixed update rules gave -7e-7 and more


def test_options():
    with pytest.raises(ValueError, match="fine_method"):
        SamplesLoss(backend="multiscale", fine_method="newton")
    with pytest.raises(ValueError, match="multiscale"):
        SamplesLoss(fine_method="alternating")
    assert SamplesLoss(backend="multiscale").fine_method == "alternating"
    assert SamplesLoss(backend="multiscale", fine_method="symmetric").fine_method == "symmetric"
    other = SamplesLoss(backend="alternating", use_epsilon_scaling=False, eps=.01, n_iters=10)
    assert SamplesLoss().fine_method == other.fine_method == "symmetric"
    assert math.isclose(math.log(alternating.DRIFT_SLACK), 5.545, rel_tol=1e-3)


@gpu
def test_a_rebuild_does_not_discard_a_finished_update(monkeypatch):
    """The mask is rebuilt when the next update needs it, not after the last one."""
    x, y, a, b = _problem("gaussian")
    monkeypatch.setattr(alternating, "REBUILD_FRACTION", -1.)
    _, _, info = solve_multiscale(x, y, a, b, .0225, TOL, fine_method="alternating")
    assert info.accepted and info.alternating_updates > 0
    assert info.mask_builds == info.alternating_updates + info.mask_retries


@gpu
def test_the_error_is_split_between_rows_and_columns(monkeypatch):
    """Half of the last target update: neither marginal carries the whole error of a full one."""
    x, y, a, b = _problem("gaussian")
    eps, seen = .01, []
    update = AlternatingFine._update

    def recorded(self, q):
        before = self.g
        error = update(self, q)
        if q == 1. and self.updates >= 3:
            full, half = (solver.physical_pair(self.geo, solver.FineState(self.candidate.f_hat, g))
                          for g in (before, self.candidate.g_hat))
            seen.append((_marginal_error(x, y, a, b, *full, eps), _marginal_error(x, y, a, b, *half, eps), error))
        return error
    monkeypatch.setattr(AlternatingFine, "_update", recorded)
    _, _, info = solve_multiscale(x, y, a, b, eps, 1e-3, fine_method="alternating")
    assert info.accepted and len(seen) >= 3
    assert all(half <= .7 * full and abs(half - error) <= .1 * full + 1e-4 for full, half, error in seen)


def _scripted(errors, tol=TOL):
    """The probe schedule alone, on given errors. Needs no GPU."""
    fine = object.__new__(AlternatingFine)
    fine.updates, fine.relaxation, fine.last_error, fine.tol, used = 0, 1., None, tol, []

    def update(q):
        fine.updates += 1
        used.append(q)
        return errors[min(fine.updates, len(errors)) - 1]
    fine._update = update
    return fine, used


@pytest.mark.parametrize("errors", [[math.inf, 1.], [1., 0.], [1., 1.], [1., 2.], [1e-300, 1e-310], [1., math.nan]])
def test_the_probe_schedule_takes_any_error(errors):
    fine, _ = _scripted(errors)
    for _ in range(3):
        fine.advance(64)
    assert 1. <= fine.relaxation <= alternating.MAX_RELAXATION


def test_relaxation_waits_until_it_can_pay():
    fast, used = _scripted([.7 ** k for k in range(200)])      # within the tolerance in 15 updates
    while fast.advance(192) > TOL:
        pass
    assert fast.updates == 16 and max(used) == 1.
    slow, used = _scripted([.999 ** k for k in range(200)])
    for _ in range(3):
        slow.advance(192)
    assert max(used) > 1. and used[10] == 1. and used[-1] == 1.   # the probes stay plain


def _dense_lse(x, y, bias, eps, **_):
    """The shifted potential of the kernel, which leaves out the squared norms."""
    return (-eps * torch.logsumexp(bias.double()[None] + 2 * (x.double() @ y.double().T) / eps, 1)).float()


def _coarse_problem(n=60, m=45, eps=.02):
    gen = torch.Generator().manual_seed(4)
    x, y = torch.rand(n, 3, generator=gen), .3 + torch.rand(m, 3, generator=gen)
    a, b = torch.rand(n, generator=gen), torch.rand(m, generator=gen)
    a[3] = 0.
    a, b = a / a.sum(), b / b.sum()
    state = coarse.CoarseState(x=x, y=y, a=a, b=b, alpha=(x ** 2).sum(1), beta=(y ** 2).sum(1), log_a=a.log(),
                               log_b=b.log(), f_hat=torch.zeros(n), g_hat=torch.zeros(m))
    return state, eps


def _coarse_error(state, eps):
    plan = torch.exp(state.log_a.double()[:, None] + state.log_b.double()[None] +
                     (state.f_hat.double()[:, None] + state.g_hat.double()[None] + 2 * (state.x.double() @ state.y.double().T)) / eps)
    return max(float((plan.sum(1) - state.a).abs().sum()), float((plan.sum(0) - state.b).abs().sum()))


def test_coarse_continuation_meets_its_target(monkeypatch):
    monkeypatch.setattr(alternating, "flashsinkhorn_lse", _dense_lse)
    state, eps = _coarse_problem()
    out, committed, updates, stop, error = coarse.continue_coarse_alternating(state, eps, 2e-3)
    assert committed and stop == "target" and error <= 1e-3 and 0 < updates < 5000
    assert _coarse_error(out, eps) <= 1.2e-3
    assert not state.f_hat.any() and not state.g_hat.any()      # the input state is untouched


def test_coarse_continuation_stops_when_flat_at_the_cap_or_on_invalid_values(monkeypatch):
    monkeypatch.setattr(alternating, "flashsinkhorn_lse", _dense_lse)
    state, eps = _coarse_problem()
    # A target below zero is out of reach, also once rounding brings the error to zero.
    _, committed, updates, stop, _ = coarse.continue_coarse_alternating(state, eps, -1.)
    assert committed and stop == "flat" and updates % coarse.CONTINUATION_BATCH == 0
    monkeypatch.setattr(coarse, "CONTINUATION_MAX_UPDATES", 7)
    _, committed, updates, stop, _ = coarse.continue_coarse_alternating(state, eps, 1e-14)
    assert committed and stop == "cap" and updates == 7
    monkeypatch.setattr(alternating, "flashsinkhorn_lse", lambda x, *_, **__: x[:, 0] * math.nan)
    out, committed, _, stop, error = coarse.continue_coarse_alternating(state, eps, 2e-3)
    assert out is state and not committed and stop == "invalid" and error is None


@pytest.mark.parametrize("bad_call, value, expected", [(1, -math.inf, 1), (2, math.inf, 1), (23, -math.inf, 21)])
def test_invalid_coarse_potential_rolls_back_at_probe(monkeypatch, bad_call, value, expected):
    # Calls 1 and 2 are a plain pair. Call 23 is the source of relaxed update 12.
    state, eps = _coarse_problem()
    calls = 0

    def transform(*args, **kw):
        nonlocal calls
        calls += 1
        result = _dense_lse(*args, **kw)
        if calls == bad_call:
            result[0] = value
        return result

    monkeypatch.setattr(alternating, "flashsinkhorn_lse", transform)
    monkeypatch.setattr(coarse, "CONTINUATION_MAX_UPDATES", 21)
    out, committed, updates, stop, error = coarse.continue_coarse_alternating(state, eps, 1e-9)
    assert out is state and not committed and stop == "invalid" and error is None
    assert updates == expected and calls == 2 * updates


def test_coarse_flat_requires_a_new_minimum(monkeypatch):
    state, eps = _coarse_problem()
    errors = [.1, .2, .15, .14]

    def update(run, q):
        run.updates += 1
        if q == 1.:
            run.candidate = (run.f, run.g)
        return errors[(run.updates - 1) // coarse.CONTINUATION_BATCH]

    monkeypatch.setattr(alternating.AlternatingCoarse, "_update", update)
    _, committed, updates, stop, error = coarse.continue_coarse_alternating(state, eps, .01)
    assert committed and stop == "flat" and updates == 4 * coarse.CONTINUATION_BATCH and error == .14


def test_reductions_do_not_depend_on_the_slice_length(monkeypatch):
    monkeypatch.setattr(alternating, "flashsinkhorn_lse", _dense_lse)
    state, eps = _coarse_problem()
    whole = coarse.continue_coarse_alternating(state, eps, 2e-3)
    monkeypatch.setattr(alternating, "REDUCTION_CHUNK", 7)
    sliced = coarse.continue_coarse_alternating(state, eps, 2e-3)
    assert whole[1:4] == sliced[1:4] and sliced[4] == pytest.approx(whole[4], rel=1e-9)
    torch.testing.assert_close(sliced[0].f_hat, whole[0].f_hat, rtol=1e-6, atol=1e-6)


@gpu
@pytest.mark.parametrize("error", [solver.MaskTooLarge, torch.cuda.OutOfMemoryError])
@pytest.mark.parametrize("build, after", [(1, 0), (2, 0), (1, 1)])     # first mask, second mask, a mask after one update
def test_a_mask_that_does_not_fit_hands_over_to_the_symmetric_updates(monkeypatch, error, build, after):
    x, y, a, b = _problem("gaussian")
    original_build, original_update, original_step = AlternatingFine._build, AlternatingFine._update, solver.fine_step
    builds, entered, completed, resumed = [], [], [], []

    def limited(self, f, g):
        builds.append(len(completed))
        if len(builds) >= build and len(completed) >= after:
            raise error("does not fit")
        original_build(self, f, g)

    def update(self, q):
        entered.append((self.f.clone(), self.g.clone()))
        result = original_update(self, q)
        completed.append(q)
        return result

    def step(geo, state, *args, **kwargs):
        if kwargs.get("alpha", .5) == .5 and entered and not resumed:
            resumed.append((state.f_hat.clone(), state.g_hat.clone(), state.ordinary_steps))
        return original_step(geo, state, *args, **kwargs)
    monkeypatch.setattr(AlternatingFine, "_build", limited)
    monkeypatch.setattr(AlternatingFine, "_update", update)
    monkeypatch.setattr(solver, "fine_step", step)
    monkeypatch.setattr(alternating, "REBUILD_FRACTION", -1.)    # a new mask for every update
    f, g, info = solve_multiscale(x, y, a, b, .01, TOL, fine_method="alternating")
    assert info.accepted and info.fine_method == "symmetric"
    # The second mask can be a retry inside the first update, so count the updates that returned.
    assert after <= info.alternating_updates == len(completed) < info.fine_updates
    # The symmetric updates start from the potentials that entered the failed update.
    assert len(entered) == len(completed) + 1 and resumed[0][2] == len(completed)
    assert torch.equal(resumed[0][0], entered[-1][0]) and torch.equal(resumed[0][1], entered[-1][1])
    assert _marginal_error(x, y, a, b, f, g, .01) <= TOL


@gpu
def test_a_check_that_runs_out_of_memory_is_repeated_after_the_handover(monkeypatch):
    x, y, a, b = _problem("gaussian")
    original, steps = solver.physical_pair, []

    def limited(geo, state):
        steps.append(state.ordinary_steps)
        if state.ordinary_steps and len([s for s in steps if s]) == 1:
            raise torch.cuda.OutOfMemoryError("does not fit")
        return original(geo, state)
    monkeypatch.setattr(solver, "physical_pair", limited)
    f, g, info = solve_multiscale(x, y, a, b, .01, TOL, fine_method="alternating")
    checked = [s for s in steps if s]
    assert info.accepted and info.fine_method == "symmetric" and checked[0] == checked[1] == info.alternating_updates
    assert _marginal_error(x, y, a, b, f, g, .01) <= TOL
