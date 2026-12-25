"""Small exact cases for the coordinate Hessian and the potential adjoint."""
from dataclasses import replace

import pytest
import torch

from flash_sinkhorn import hvp_x_sqeuclid_from_potentials, implicit_grad_x_from_potentials
from flash_sinkhorn.cg import conjugate_gradient, steihaug_cg
from flash_sinkhorn.kernels.apply_ott import _mat5_prune_configs, mat5_sqeuclid
from flash_sinkhorn.kernels._common import _apply_mat_autotune_configs
from flash_sinkhorn.kernels.sinkhorn_triton_cg_dense import dense_cg_solve

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_mat5_pruning_uses_launch_dimension():
    configs = _apply_mat_autotune_configs()
    for d in (8, 64, 65, 128, 256, 257, 512, 768, 1024, 2048, 2049):
        selected = _mat5_prune_configs(configs, {}, D=d)
        assert selected == _mat5_prune_configs(configs, {"D": d})
        assert selected
    with pytest.raises(ValueError, match="D"):
        _mat5_prune_configs(configs, {})


@gpu
@pytest.mark.parametrize("d", [65, 257, 512, 2049])
@pytest.mark.parametrize("autotune", [True, False])
def test_mat5_tail_and_cache(d, autotune):
    x = torch.zeros(1, d, device="cuda")
    y = torch.zeros_like(x)
    y[0, -1] = 1
    for sign in (1, -1):
        out = mat5_sqeuclid(x, y, x[:, 0], y[:, -1], sign * y, eps=1., autotune=autotune)
        torch.testing.assert_close(out, -4 * sign * y)


@pytest.mark.parametrize("max_iter", [1, 5, 10])
def test_dense_cg_exact_step(max_iter):
    P = torch.full((2, 2), .25)
    q = torch.tensor([1., -1.])
    z, info = dense_cg_solve(P, P.sum(1), torch.full_like(q, .625), q, max_iter=max_iter)
    torch.testing.assert_close(z, q * 1.6)
    assert info.cg_converged and info.cg_iters == 1 and info.cg_residual == 0


def test_curvature_and_tiny_direction():
    g = torch.tensor([2e-6])
    p, info = steihaug_cg(lambda d: d, g, 1.)
    torch.testing.assert_close(p, -g)
    assert info.converged and not info.hit_boundary and info.predicted_reduction > 0
    p, info = steihaug_cg(lambda d: -d, g, 1.)
    torch.testing.assert_close(p, torch.tensor([-1.]))
    assert info.negative_curvature_detected and info.predicted_reduction > 0
    _, info = conjugate_gradient(lambda d: -d, g)
    assert not info.cg_converged and info.breakdown


@gpu
@pytest.mark.parametrize("cost_scale", [1., .5])
def test_potential_adjoint(cost_scale):
    x = torch.zeros(1, 1, device="cuda")
    v = torch.ones(1, device="cuda")
    dx, info = implicit_grad_x_from_potentials(x, x + 2, v * 0, v * 0, v, v,
                                               eps=1., cost_scale=cost_scale)
    assert info.cg_converged
    torch.testing.assert_close(dx, x - 4 * cost_scale)


def _problem(c):
    """FP64 Sinkhorn scaling and a direct solve of the full 6 by 6 system."""
    x = torch.tensor([[-1.], [0.], [1.]], dtype=torch.float64)
    y = x.clone()
    a = x.new_tensor([.2, .3, .5])
    b = x.new_tensor([.8, .15, .05])
    direction = x.new_tensor([[1.], [-.5], [.3]])
    diff = x - y.T
    eps = .5
    K = torch.exp(-c * diff.square() / eps)
    v = torch.ones_like(b)
    for _ in range(150):
        u = a / (K @ v)
        v = b / (K.T @ u)
    P = u[:, None] * K * v
    R = 2 * c * diff * direction
    M = torch.cat((torch.cat((a.diag(), P), 1), torch.cat((P.T, (b + eps * 1e-5).diag()), 1)))
    df, dg = torch.linalg.solve(M, torch.cat(((P * R).sum(1), (P * R).sum(0)))).chunk(2)
    dP = P * (df[:, None] + dg - R) / eps
    expected = 2 * c * (a[:, None] * direction + (dP * diff).sum(1, keepdim=True))
    return (x, y, eps * u.log(), eps * v.log(), direction), expected


@pytest.mark.parametrize("cost_scale", [1., .5])
@pytest.mark.parametrize("preconditioner", ["none", "jacobi", "neumann"])
def test_dense_hvp_full_system_and_scale(cost_scale, preconditioner):
    args, expected = _problem(cost_scale)
    x, y, f, g, A = (v.float() for v in args)
    for scale in (0., 1e-6, 1., 1e3):
        first, second, info = hvp_x_sqeuclid_from_potentials(
            x, y, f, g, A * scale, eps=.5, use_dense_cg=True, preconditioner=preconditioner,
            cost_scale=cost_scale, return_components=True, cg_rtol=5e-6,
        )
        assert info.cg_converged and info.cg_relative_residual <= 5e-6, info
        torch.testing.assert_close((first + second) / (scale or 1.), expected.float() * bool(scale),
                                   rtol=3e-5, atol=2e-6)


@gpu
@pytest.mark.parametrize("cost_scale", [1., .5])
@pytest.mark.parametrize("backend", ["dense", "streaming", "batched", "compiled"])
def test_backend_parity(backend, cost_scale):
    args, expected = _problem(cost_scale)
    out, info = hvp_x_sqeuclid_from_potentials(
        *(v.float().cuda() for v in args), eps=.5, cg_backend=backend, cost_scale=cost_scale,
        cg_rtol=2e-5, max_cg_iter=10, autotune=False,
    )
    assert info.cg_converged and info.cg_relative_residual <= 2e-5, info
    torch.testing.assert_close(out.cpu(), expected.float(), rtol=1e-4, atol=5e-6)


def test_backend_options():
    args, _ = _problem(1.)
    with pytest.raises(ValueError, match="only one"):
        hvp_x_sqeuclid_from_potentials(*args, eps=.5, use_dense_cg=True, use_compiled_cg=True)
    with pytest.raises(ValueError, match="Preconditioning"):
        hvp_x_sqeuclid_from_potentials(*args, eps=.5, cg_backend="compiled", preconditioner="jacobi")


@pytest.mark.parametrize("c", [1., .5])
def test_undamped_hvp_finite_difference_and_symmetry(c):
    (x, y, f, g, v), _ = _problem(c)
    a = x.new_tensor([.2, .3, .5])
    b = x.new_tensor([.8, .15, .05])

    def grad(points):
        K = (-2 * c * (points - y.T).square()).exp()
        t = torch.ones_like(b)
        for _ in range(150):
            s = a / (K @ t)
            t = b / (K.T @ s)
        return 2 * c * (a[:, None] * points - (s[:, None] * K * t) @ y)

    def hvp(direction):
        out, info = hvp_x_sqeuclid_from_potentials(x, y, f, g, direction, eps=.5, cost_scale=c,
                                                  tau2=0., cg_backend="dense", cg_rtol=1e-5)
        assert info.cg_converged
        return out.double()

    step = 1e-5
    hv = hvp(v)
    difference = (grad(x + step * v) - grad(x - step * v)) / (2 * step)
    torch.testing.assert_close(hv, difference, rtol=1e-5, atol=3e-6)
    w = x.new_tensor([[.4], [.1], [-.7]])
    torch.testing.assert_close((w * hv).sum(), (v * hvp(w)).sum(), rtol=1e-5, atol=3e-6)


def test_dense_cg_breakdown_is_reported():
    q = torch.ones(2)
    z, info = dense_cg_solve(torch.ones(2, 2), q, q, q, max_iter=5)
    assert info.breakdown == "nonpositive curvature"
    assert info.cg_iters == 0 and not info.cg_converged and torch.isfinite(z).all()


@gpu
def test_no_autotuning_in_double_backward(monkeypatch):
    from flash_sinkhorn import SamplesLoss
    from flash_sinkhorn.kernels import apply_ott

    class Forbidden:
        def __getitem__(self, grid):
            pytest.fail("Mat5 autotuning must be disabled")

    monkeypatch.setattr(apply_ott, "_mat5_axis1_kernel_autotune", Forbidden())
    x = torch.zeros(1, 512, device="cuda", requires_grad=True)
    y = torch.zeros_like(x)
    y[0, -1] = 1.
    loss = SamplesLoss(autotune=False, eps_list=[1.] * 3, allow_tf32=False, hvp_preconditioner="none")
    grad, = torch.autograd.grad(loss(x, y), x, create_graph=True)
    hv, = torch.autograd.grad((grad * y).sum(), x)
    torch.testing.assert_close(hv, 2 * y)


@gpu
def test_inverse_rejects_negative_coordinate_curvature():
    from flash_sinkhorn.hvp import inverse_hvp_x_sqeuclid_from_potentials

    x = torch.zeros(2, 1, device="cuda")
    y = x.new_tensor([[-1.], [1.]])
    f = x.new_zeros(2)
    g = 1. + x.new_full((2,), .25).log()
    _, info = inverse_hvp_x_sqeuclid_from_potentials(
        x, y, f, g, y, eps=1., autotune=False, inner_rtol=1e-5,
    )
    assert info.hit_neg_curv and not info.cg_converged


@pytest.mark.parametrize("mode", ["none", "jacobi", "neumann"])
@pytest.mark.parametrize("tau2", [0., 1e-5])
def test_preconditioning_ignores_zero_mass_support(mode, tau2):
    (x, y, f, g, v), _ = _problem(1.)
    opts = dict(cg_backend="dense", eps=.5, tau2=tau2, preconditioner=mode, cg_rtol=5e-6)
    ref, _ = hvp_x_sqeuclid_from_potentials(x, y, f, g, v, **opts)
    pad = torch.nn.functional.pad
    hp, info = hvp_x_sqeuclid_from_potentials(
        pad(x, (0, 0, 0, 29)), pad(y, (0, 0, 29, 0)),
        pad(f, (0, 29), value=-torch.inf), pad(g, (29, 0), value=-torch.inf),
        pad(v, (0, 0, 0, 29), value=1.), **opts,
    )
    assert info.cg_converged, info
    torch.testing.assert_close(hp, pad(ref, (0, 0, 0, 29)), atol=3e-6, rtol=1e-5)


@gpu
def test_compat_schur_ignores_zero_source_mass():
    from flash_sinkhorn.kernels.sinkhorn_triton_apply_fused_sqeuclid import fused_schur_matvec_sqeuclid

    x = torch.zeros(2, 1, device="cuda")
    a, b = x.new_tensor([1., 0.]), x.new_tensor([.25, .75])
    z = x.new_tensor([1., 3.])
    P = a[:, None] * b
    out, piz = fused_schur_matvec_sqeuclid(x, x, a.log(), b.log(), z, a, b, eps=1.)
    torch.testing.assert_close(piz, P @ z)
    torch.testing.assert_close(out, b * z - P[:1].T @ (P[:1] @ z))


@gpu
@pytest.mark.parametrize("mode", ["batched", "eager", "compiled"])
@pytest.mark.parametrize("warm", [False, True])
def test_compat_cg_fp64_diagonals(mode, warm):
    from flash_sinkhorn.kernels.sinkhorn_triton_cg_python_batched import (
        compiled_cg_solve, python_batched_cg_solve,
    )

    x = torch.zeros(2, 1, device="cuda")
    a, b = x.new_tensor([.5, .5]), x.new_tensor([.25, .75])
    diag_x, denom = a.double(), b.double() + .125
    q = x.new_tensor([1., -.25]).double()
    x0 = .1 * q if warm else None
    solver = python_batched_cg_solve if mode == "batched" else compiled_cg_solve
    options = {} if mode == "batched" else dict(use_compile=mode == "compiled")
    z, info = solver(x, x, a.log(), b.log(), diag_x, denom, q, eps=1.,
                     x0=x0, max_iter=5, rtol=1e-5, **options)
    P = diag_x[:, None] * b.double()
    S = denom.diag() - P.T @ (P / diag_x[:, None])
    assert info.cg_converged and z.dtype == torch.float32
    torch.testing.assert_close(z.double(), torch.linalg.solve(S, q), rtol=1e-5, atol=2e-6)


def test_gauge_check_is_scale_invariant_under_cancellation():
    from flash_sinkhorn.implicit_grad import _check_gauge

    gen = torch.Generator().manual_seed(330)
    v = 1000 * torch.randn(1024, generator=gen)
    v -= v.mean()
    assert v.double().sum().abs() > 1e-7
    for scale in (1e-10, 1., 1e5):
        _check_gauge(scale * v, torch.zeros(1))
        with pytest.raises(ValueError, match="sum"):
            _check_gauge(torch.tensor([scale]), torch.zeros(1))


@pytest.mark.parametrize("backend", ["dense", pytest.param("streaming", marks=gpu)])
@pytest.mark.parametrize("inactive", [1e20, float("inf")])
def test_hvp_masks_inactive_points_before_arithmetic(backend, inactive):
    device = "cuda" if backend == "streaming" else "cpu"
    x = torch.tensor([[0.], [inactive]], device=device)
    f = x.new_tensor([0., -torch.inf])
    direction = x.new_tensor([[1.], [inactive]])
    out, info = hvp_x_sqeuclid_from_potentials(
        x, x, f, f, direction, eps=1., cg_backend=backend, autotune=False,
    )
    torch.testing.assert_close(out, x.new_tensor([[2.], [0.]]))
    assert info.cg_converged


@gpu
@pytest.mark.parametrize("autotune", [False, True])
def test_mat5_uses_every_feature_in_each_dot_product(autotune):
    # A nonzero direction in every tile detects partial dot products even
    # when every output column is written.
    gen = torch.Generator(device="cuda").manual_seed(330)
    x, y, v = [torch.randn(n, 257, device="cuda", generator=gen) * .05 for n in (13, 19, 13)]
    result = mat5_sqeuclid(x, y, x.new_zeros(13), x.new_zeros(19), v, eps=1., autotune=autotune)
    diff = x.double()[:, None] - y.double()
    plan = (-diff.square().sum(2)).exp()
    target = -4 * (plan * (v.double() @ y.double().T)) @ y.double()
    assert (result.double() - target).norm() < 2e-5 * target.norm()


@pytest.mark.parametrize("padding", [0, 7])
@pytest.mark.parametrize("mode", ["none", "jacobi", "neumann"])
def test_single_active_target_reports_the_discarded_mode(padding, mode):
    gen = torch.Generator().manual_seed(0)
    x, site, v = [torch.randn(n, 3, generator=gen) * .2 for n in (8, 1, 8)]
    a = torch.rand(8, generator=gen)
    a /= a.sum()
    f = .5 * a.log() + (x - site).square().sum(1)
    y = torch.nn.functional.pad(site, (0, 0, padding, 0))
    g = y.new_full((len(y),), -torch.inf)
    g[-1] = 0.
    h, info = hvp_x_sqeuclid_from_potentials(
        x, y, f, g, v, eps=.5, cg_backend="dense", preconditioner=mode,
    )
    torch.testing.assert_close(h, 2 * a[:, None] * v)
    assert info.cg_converged and info.cg_iters == 0
    assert info.cg_projected_residual == 0.
    assert info.cg_discarded_residual == info.cg_residual


def test_mean_zero_check_does_not_hide_unresolved_directions():
    args, _ = _problem(1.)
    _, info = hvp_x_sqeuclid_from_potentials(
        *args, eps=.5, cg_backend="dense", max_cg_iter=0,
        cg_x0=torch.full_like(args[3], 1e8),
    )
    assert not info.cg_converged
    assert info.cg_projected_residual > info.cg_tolerance
    assert info.cg_tolerance < 1e-5
    assert info.cg_residual**2 == pytest.approx(
        info.cg_projected_residual**2 + info.cg_discarded_residual**2, rel=1e-5,
    )


def test_relaxed_system_keeps_the_entire_residual():
    args, _ = _problem(1.)
    _, info = hvp_x_sqeuclid_from_potentials(
        *args, eps=.5, rho_x=.7, cg_backend="dense", max_cg_iter=0,
    )
    assert info.cg_discarded_residual == 0.
    assert info.cg_projected_residual == info.cg_residual
    assert not info.cg_converged


@gpu
def test_single_target_double_backward_has_no_spurious_warning():
    import warnings
    from flash_sinkhorn import SamplesLoss

    gen = torch.Generator(device="cuda").manual_seed(0)
    x, y, v = [torch.randn(n, 3, device="cuda", generator=gen) * .2 for n in (8, 1, 8)]
    a = torch.rand(8, device="cuda", generator=gen)
    a /= a.sum()
    x.requires_grad_()
    loss = SamplesLoss(eps_list=[.5] * 70, autotune=False, allow_tf32=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        grad, = torch.autograd.grad(loss(a, x, a.new_ones(1), y), x, create_graph=True)
        hv, = torch.autograd.grad((grad * v).sum(), x)
    torch.testing.assert_close(hv, 2 * a[:, None] * v, rtol=1e-5, atol=2e-6)


@pytest.mark.parametrize("cols", [2, 8])
@pytest.mark.parametrize("cost_scale", [.5, 1.])
def test_fp64_row_and_column_tiling_matches_full_system(monkeypatch, cols, cost_scale):
    from flash_sinkhorn.hvp import _hvp_from_plan
    from flash_sinkhorn.kernels._schur import TiledFP64Plan, TransportPlan

    (x, y, f, g, v), ref = _problem(cost_scale)
    # Split both axes, or just the source axis. The last tile is partial.
    monkeypatch.setattr(TiledFP64Plan, "_ROWS", 2)
    monkeypatch.setattr(TiledFP64Plan, "_COLS", cols)
    plan = TiledFP64Plan(TransportPlan(x, y, f, g, eps=.5, cost_scale=cost_scale, dense=True))
    P = torch.exp((plan.f[:, None] + plan.g - cost_scale * (x - y.T).square()) / .5)
    a = P.sum(1)
    b = P.sum(0) + 5e-6
    schur = b.diag() - P.T @ (P / a[:, None])
    torch.testing.assert_close(plan.schur_diagonal(a, b), schur.diag(), atol=1e-12, rtol=1e-12)
    for scale in (1e-6, 1., 1e3):
        hv, info = _hvp_from_plan(
            plan, v * scale, backend="streaming", mode="schur", rho_x=None, rho_y=None,
            tau2=1e-5, max_cg_iter=30, cg_atol=1e-9, cg_rtol=1e-9,
        )
        assert info.cg_converged
        torch.testing.assert_close(hv / scale, ref, atol=1e-6, rtol=1e-5)


@gpu
@pytest.mark.parametrize("scale,seed", [(.01, 0), (.1, 0), (.1, 3), (1., 0)])
def test_default_streaming_double_backward_budget(monkeypatch, scale, seed):
    """Use the public API on the 4096 by 64 cases that used to exhaust CG, without room for a stored plan."""
    import warnings
    import flash_sinkhorn.hvp as hvp_module
    import flash_sinkhorn._autograd as autograd
    from flash_sinkhorn import SamplesLoss

    gen = torch.Generator(device="cuda").manual_seed(seed)
    x, y = [scale * torch.randn(4096, 64, device="cuda", generator=gen) for _ in range(2)]
    v = torch.randn(x.shape, generator=gen, device="cuda")
    x.requires_grad_()
    seen = []
    original = autograd.hvp_x_sqeuclid_from_potentials

    def record(*args, **kwargs):
        product, info = original(*args, **kwargs)
        seen.append(info)
        return product, info

    monkeypatch.setattr(autograd, "hvp_x_sqeuclid_from_potentials", record)
    monkeypatch.setattr(hvp_module, "fits_in_memory", lambda *_: False)
    loss = SamplesLoss()
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*conjugate gradients.*")
        grad, = torch.autograd.grad(loss(x, y), x, create_graph=True)
        hv, = torch.autograd.grad((grad * v).sum(), x)
    info, = seen
    assert hv.dtype == torch.float32 and torch.isfinite(hv).all()
    assert info.cg_converged and info.cg_projected_residual <= info.cg_tolerance
    assert 0 <= info.cg_fp64_iters <= info.cg_iters <= loss.hvp_max_cg_iter
    if scale == .01:
        assert info.cg_fp64_iters == 0


@gpu
def test_auto_retry_budget_and_opt_out(monkeypatch):
    import flash_sinkhorn.hvp as hvp_module
    from flash_sinkhorn.kernels._schur import TiledFP64Plan

    monkeypatch.setattr(hvp_module, "fits_in_memory", lambda *_: False)  # the retry is for plans that do not fit
    gen = torch.Generator(device="cuda").manual_seed(7)
    x, y, v = [torch.randn(96, 3, device="cuda", generator=gen) for _ in range(3)]
    f = x.new_full((len(x),), -.1)
    kwargs = dict(eps=.5, max_cg_iter=40, autotune=False, cg_atol=0., cg_rtol=0.)
    psd, other, info = hvp_x_sqeuclid_from_potentials(
        x, y, f, f, v, return_components=True, **kwargs,
    )
    assert psd.dtype == other.dtype == x.dtype
    assert 0 < info.cg_fp64_iters < info.cg_iters <= 40
    assert not info.cg_converged and info.cg_projected_residual > 0
    for controls in (dict(preconditioner="none"), dict(use_preconditioner=False), dict(tau2=0.)):
        _, plain = hvp_x_sqeuclid_from_potentials(x, y, f, f, v, **kwargs, **controls)
        assert plain.cg_fp64_iters == 0 and plain.cg_iters <= 40

    # Over the tile limit auto must leave the full budget to FP32.
    monkeypatch.setattr(TiledFP64Plan, "_MAX_AUTO_TILES", 0)
    _, capped = hvp_x_sqeuclid_from_potentials(x, y, f, f, v, **kwargs)
    assert capped.cg_fp64_iters == 0 and capped.cg_iters == 40


def test_auto_retry_caps_tile_count():
    from flash_sinkhorn.kernels._schur import TiledFP64Plan

    assert TiledFP64Plan.within_auto_budget(8192, 8192)
    assert not TiledFP64Plan.within_auto_budget(8193, 8192)
    assert not TiledFP64Plan.within_auto_budget(8192, 8193)
    assert not TiledFP64Plan.within_auto_budget(10**6, 10**6)


@gpu
@pytest.mark.parametrize("cost_scale", [.5, 1.])
def test_streaming_schur_diagonal_with_missing_mass(cost_scale):
    from flash_sinkhorn.kernels._schur import TransportPlan

    (x, y, f, g, _), _ = _problem(cost_scale)
    pad = torch.nn.functional.pad
    x, y = (pad(t.cuda(), (0, 0, 65, 0)) for t in (x, y))
    f, g = (pad(t.cuda(), (65, 0), value=-torch.inf) for t in (f, g))
    plan = TransportPlan(x, y, f, g, eps=.5, cost_scale=cost_scale)
    P = ((f[:, None] + g - cost_scale * (x - y.T).square()) / .5).exp()
    dx = P.sum(1).masked_fill(~plan.active_x, 1.)
    dy = (P.sum(0) + 5e-6).masked_fill(~plan.active_y, 1.)
    expected = dy - (P.square() / dx[:, None]).sum(0)
    diagonal = plan.schur_diagonal(dx.float(), dy.float())
    torch.testing.assert_close(diagonal.double(), expected, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("consistent", [True, False])
def test_fp64_retry_rechecks_iterate_and_keeps_original_tolerance(consistent):
    from flash_sinkhorn.hvp import _hvp_from_plan
    from flash_sinkhorn.kernels._schur import TiledFP64Plan, TransportPlan

    x = torch.zeros(1, 1)
    y = torch.tensor([[-1.], [1.]])
    f, g = torch.ones(1), torch.zeros(2)
    plan = TiledFP64Plan(TransportPlan(x, y, f, g, eps=1., dense=True))
    # P = [1, 1]. On the mean-zero subspace S = (1 + tau2) I.
    rhs = torch.tensor([2., -2.])
    half_solution = .5 * rhs / (1 + 1e-5)
    reported = .5 * rhs if consistent else -.5 * rhs
    _, info = _hvp_from_plan(
        plan, torch.ones_like(x), backend="streaming", mode="schur",
        rho_x=None, rho_y=None, tau2=1e-5, max_cg_iter=2, cg_rtol=.6, cg_atol=0.,
        previous_step=(half_solution, reported),
    )
    assert info.cg_converged and info.cg_tolerance == pytest.approx(.6 * rhs.norm().item())
    # The half solution already meets the original tolerance. An inconsistent
    # residual must force a fresh solve from zero, which takes one step.
    assert info.cg_iters == (0 if consistent else 1)
    assert info.cg_relative_residual == pytest.approx(.5 if consistent else 0., abs=1e-6)


@pytest.mark.parametrize("breakdown", ["", "nonpositive curvature"])
@pytest.mark.parametrize("missed", [1.01, 1.5])
def test_rounding_above_the_tolerance_resumes_cg(monkeypatch, missed, breakdown):
    """CG can meet the tolerance on the normalized system and miss it by rounding in original units."""
    import flash_sinkhorn.hvp as hvp
    gen = torch.Generator().manual_seed(0)
    x, y, v = (torch.randn(24, 3, generator=gen) for _ in range(3))
    potential = torch.full((24,), -0.5)
    plan = hvp.TransportPlan(x, y, potential, potential, eps=0.5, dense=True)
    options = dict(backend="streaming", rho_x=None, rho_y=1.0, tau2=0., cg_rtol=1e-5, cg_atol=1e-5, mode="none")
    expected, _ = hvp._hvp_from_plan(plan, v, max_cg_iter=100, **options)
    calls = []

    def rounded(matvec, b, **kwargs):
        u, info = conjugate_gradient(matvec, b, **kwargs)
        if not calls:  # leave a residual just above the tolerance, still reported as converged
            error = torch.ones_like(b)
            u = conjugate_gradient(matvec, b, max_iter=100, rtol=0., atol=1e-7)[0]
            u = u + error * (missed * 1e-5 / matvec(error).norm())
        else:
            info = replace(info, cg_converged=info.cg_converged and not breakdown, breakdown=breakdown)
        calls.append((kwargs, u, info))
        return u, info

    monkeypatch.setattr(hvp, "conjugate_gradient", rounded)
    out, info = hvp._hvp_from_plan(plan, v, max_cg_iter=100, **options)
    (_, start, first), (resumed, _, second) = calls
    assert resumed["x0"] is start and resumed["max_iter"] == 100 - first.cg_iters
    assert info.cg_iters == first.cg_iters + second.cg_iters
    assert info.cg_projected_residual <= info.cg_tolerance
    assert info.cg_converged is (not breakdown) and info.diagnostic_msg == breakdown
    torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-5)
