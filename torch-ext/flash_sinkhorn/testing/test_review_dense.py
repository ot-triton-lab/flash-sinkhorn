"""Numerical and API regressions for the dense solvers."""

import pytest
import torch

from flash_sinkhorn import SamplesLoss, c_transform_cost, c_transform_fwd
from flash_sinkhorn._autograd import _dual_cost
from flash_sinkhorn.kernels._common import log_weights
from flash_sinkhorn.kernels.apply_flash import apply_plan_vec_flashstyle
from flash_sinkhorn.samples_loss import _process_args

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_large_reach_dual_value():
    w = torch.ones(1)
    torch.testing.assert_close(_dual_cost(w, w, .5*w, .5*w, 1e8, 1e8, 1.), torch.tensor(1.))


@pytest.mark.parametrize("options", [
    dict(eps=0.), dict(eps=float("nan")), dict(eps_list=[]), dict(eps_list=[1., -1.]),
    dict(eps_list=[float("inf")]), dict(n_iters=0), dict(inner_iterations=0), dict(inner_iterations=1.5),
    dict(backend="alternating", use_epsilon_scaling=False, eps=1., n_iters=1, eps_list=[2.]),
])
def test_schedule_validation(options):
    with pytest.raises(ValueError):
        SamplesLoss(**options)


@pytest.mark.parametrize("w", [[0., 0.], [-1., 2.], [float("nan"), 1.], [float("inf"), 0.]])
def test_invalid_weight_in_second_batch(w):
    a = torch.tensor([[.5, .5], w])
    x = torch.zeros(2, 2, 1)
    with pytest.raises(ValueError, match="weights"):
        _process_args(a, x, a, x, normalize=True)


def test_degenerate_inputs():
    x = torch.zeros(2, 1)
    assert SamplesLoss(blur=.5)._eps_list_for_inputs(x, x) == [.25]
    assert torch.isneginf(log_weights(torch.tensor([0.]))).all()
    with pytest.raises(ValueError, match="nonempty"):
        _process_args(x[:0], x, normalize=True)
    with pytest.raises(ValueError, match="probability"):
        _process_args(torch.ones(2), x, torch.ones(2), x, normalize=False)


@gpu
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("use_exp2", [True, False])
def test_strided_plan_and_empty_tiles(axis, use_exp2):
    x = torch.zeros(1, 2, device="cuda")
    y = torch.zeros(194, 2, device="cuda")
    # Include a full empty tile at each end and a strided view for every vector.
    storage = torch.full_like(y, 99.)
    storage[:, 0] = -torch.inf
    storage[64:66, 0] = .5
    log_w = storage[:, 0].clamp_min(0).log()
    storage[:, 0] = log_w
    vec = torch.full_like(y, 99.)
    vec[64:66, 0] = torch.tensor([1., 3.], device="cuda")
    args = (x, y, x[:, 0], y[:, 0], x[:, 0], storage[:, 0]) if axis else (
        y, x, y[:, 0], x[:, 0], storage[:, 0], x[:, 0])
    out = apply_plan_vec_flashstyle(*args, vec[:, 0], eps=1., axis=axis, use_exp2=use_exp2)
    torch.testing.assert_close(out, x.new_tensor([2.]))


@gpu
@pytest.mark.parametrize("backend", ["symmetric", "alternating"])
def test_large_reach_weight_gradient_and_detached_potentials(backend):
    x = torch.tensor([[-.5]], device="cuda", requires_grad=True)
    a = torch.ones(1, device="cuda", requires_grad=True)
    opts = dict(backend=backend, reach=1e4, normalize=False, use_epsilon_scaling=False,
                n_iters=4, eps=1., allow_tf32=False, autotune=False)
    value = SamplesLoss(**opts)(a, x, a, -x)
    torch.testing.assert_close(value, a[0])
    torch.testing.assert_close(torch.autograd.grad(value, a)[0], a)
    for v in (x, x.unsqueeze(0)):
        f, g = SamplesLoss(**opts, potentials=True)(v, -v)
        assert not f.requires_grad and not g.requires_grad


@gpu
def test_two_iterations_with_padding():
    x = torch.tensor([[-1.]], device="cuda")
    for pad in (None, 32):
        loss = SamplesLoss(pad_to_multiple=pad, eps_list=[1e-5]*2, allow_tf32=False, autotune=False)
        torch.testing.assert_close(loss(x, -x), x.new_tensor(4.))


@gpu
def test_debiased_batched_labels_and_versions():
    x = torch.zeros(2, 2, 1, device="cuda", requires_grad=True)
    labels = torch.tensor([[0, 1], [1, 1]], device="cuda")
    W = x.new_tensor([[0., 1.], [1., 0.]])
    loss = SamplesLoss(debias=True, label_cost_matrix=W, lambda_y=1., blur=1., pad_to_multiple=32,
                       autotune=False, allow_tf32=False)
    torch.testing.assert_close(loss(x, x, label_x=labels), x.new_zeros(2))
    value = loss(x, x, label_x=labels, label_y=labels[0])
    expected = torch.stack([loss(v, v, label_x=l, label_y=labels[0]) for v, l in zip(x, labels)])
    torch.testing.assert_close(value, expected)
    W[0, 1] = 0.
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        value.sum().backward()


@gpu
def test_translated_c_transform_and_danskin_gradients():
    x = torch.tensor([[10000.]], device="cuda", requires_grad=True)
    y = x.new_tensor([[10002.], [10001.]])
    psi = x.new_zeros(2, requires_grad=True)
    value, idx = c_transform_fwd(x, y, psi, allow_tf32=False, autotune=False)
    assert value.item() == 1. and idx.item() == 1
    cost = c_transform_cost(x, y, psi, allow_tf32=False, autotune=False)
    dx, dp = torch.autograd.grad(cost, (x, psi))
    torch.testing.assert_close(dx, x.new_tensor([[-2.]]))
    torch.testing.assert_close(dp, x.new_tensor([.5, -.5]))


@gpu
@pytest.mark.parametrize("backend", ["symmetric", "alternating"])
def test_final_diagnostics(backend):
    from flash_sinkhorn.sinkhorn_solvers import sinkhorn_flashstyle_alternating, sinkhorn_flashstyle_symmetric

    x = torch.tensor([[-1.], [0.]], device="cuda")
    a = x.new_tensor([.3, .7])
    kwargs = dict(allow_tf32=False, autotune=False, return_n_iters=True, return_diagnostics=True)
    if backend == "alternating":
        f, g, count, stats = sinkhorn_flashstyle_alternating(x, x, a, a, eps=.5, n_iters=2, **kwargs)
    else:
        f, g, count, stats = sinkhorn_flashstyle_symmetric(x, x, a, a, eps_list=[1., .5], **kwargs)
    assert stats["eps"] == .5 and stats["updates"] == count
    assert stats["last_extrapolation"] == (backend == "symmetric")
    K = ((f.double()[:, None] + g.double() - (x - x.T).square()) / .5).exp()
    P = a.double()[:, None] * K * a.double()
    assert stats["row_l1"] == pytest.approx(float((P.sum(1) - a).abs().sum()), abs=1e-12)
    assert stats["col_l1"] == pytest.approx(float((P.sum(0) - a).abs().sum()), abs=1e-12)


@pytest.mark.parametrize("axis", [-1, 2])
def test_invalid_vector_axis(axis):
    x = torch.zeros(1, 1)
    with pytest.raises(ValueError, match="axis"):
        apply_plan_vec_flashstyle(x, x, *([x[:, 0]] * 5), eps=1., axis=axis)


def test_fp64_offset_subtracted_before_cast():
    from flash_sinkhorn.samples_loss import _center_coords

    x = torch.tensor([[1e8]], dtype=torch.float64)
    y = x + 1.
    a = torch.ones(1)
    xc, yc = _center_coords(x, y, a, a, batched=False)
    torch.testing.assert_close(yc - xc, torch.ones_like(xc))


@gpu
@pytest.mark.parametrize("backend", ["symmetric", "alternating"])
def test_zero_weight_prefix_does_not_change_value_or_gradient(backend):
    x = torch.zeros(257, 1, device="cuda", requires_grad=True)
    y = torch.ones_like(x)
    weights = x.new_zeros(len(x))
    weights[-1] = 1.
    loss = SamplesLoss(backend=backend, use_epsilon_scaling=False, eps=.5, n_iters=2,
                       allow_tf32=False, autotune=False)
    value = loss(weights, x, weights, y)
    grad, = torch.autograd.grad(value, x)
    torch.testing.assert_close(value, x.new_tensor(1.))
    torch.testing.assert_close(grad[:, 0], -2 * weights)


def test_zero_mass_outlier_preserves_joint_schedule():
    from flash_sinkhorn.samples_loss import _center_coords

    x = torch.tensor([[100.], [0.]])
    y = torch.tensor([[0.], [1.]])
    a, b = torch.tensor([0., 1.]), torch.tensor([.5, .5])
    xc, yc = _center_coords(x, y, a, b, batched=False)
    loss = SamplesLoss(debias=True, pad_to_multiple=32)
    assert loss._eps_list_for_inputs(xc, yc, a, b) == loss._eps_list_for_inputs(xc[a > 0], yc)
