"""Small exact cases for the coordinate Hessian and the potential adjoint."""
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
    loss = SamplesLoss(autotune=False, eps_list=[1.] * 3, allow_tf32=False)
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
