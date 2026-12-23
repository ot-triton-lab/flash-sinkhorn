"""A tuned configuration must not be reused by a different compiled variant."""
import pytest
import torch

from flash_sinkhorn.kernels import apply_flash, apply_ott

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required.")


def _keys_after_tuned_parameters(tuner):
    tuned = {name for config in tuner.configs for name in config.kwargs}
    order = list(tuner.arg_names)
    # Triton 3.1 stores positions and later versions store names.
    keys = tuner.keys if hasattr(tuner, "keys") else [order[i] for i in tuner.key_idx]
    return [key for key in keys if order.index(key) > min(map(order.index, tuned))]


def test_keys_precede_tuned_parameters():
    """Triton 3.1 indexes keys among the passed arguments, which omit the tuned block sizes."""
    for tuner in (apply_flash._apply_plan_axis1_mat_flashstyle_kernel_autotune,
                  apply_flash._apply_plan_axis0_mat_flashstyle_kernel_autotune,
                  apply_ott._mat5_axis1_kernel_autotune):
        assert not _keys_after_tuned_parameters(tuner)


def _clouds(n=256, d=3):
    gen = torch.Generator().manual_seed(0)
    x, y, mat = (torch.randn(n, d, generator=gen).cuda() for _ in range(3))
    return x, y, mat, torch.zeros(n, device="cuda")


def _plan_mat(x, y, mat, zero, *, axis=1, scale=None, use_exp2=True, allow_tf32=False, **blocks):
    log_w = zero - torch.log(torch.tensor(float(len(zero))))
    return apply_flash.apply_plan_mat_flashstyle(
        x, y, -(x**2).sum(1), -(y**2).sum(1), log_w, log_w, mat, eps=0.5, axis=axis,
        scale=scale, use_exp2=use_exp2, allow_tf32=allow_tf32, **blocks,
    )


@gpu
def test_scaled_and_unscaled_products_are_tuned_apart(monkeypatch):
    tuner = apply_flash._apply_plan_axis1_mat_flashstyle_kernel_autotune
    monkeypatch.setattr(tuner, "cache", {})
    x, y, mat, zero = _clouds()
    scale = torch.linspace(0.5, 2.0, len(y), device="cuda")
    _plan_mat(x, y, mat, zero)
    out = _plan_mat(x, y, mat, zero, scale=scale)
    assert len(tuner.cache) == 2
    torch.testing.assert_close(
        out, _plan_mat(x, y, mat * scale[:, None], zero, block_m=32, block_n=32, block_k=16),
        rtol=1e-5, atol=1e-6,
    )


@gpu
@pytest.mark.parametrize("change", [{"use_exp2": False}, {"allow_tf32": True}])
@pytest.mark.parametrize("kernel", ["axis1", "axis0", "mat5"])
def test_arithmetic_variants_are_tuned_apart(monkeypatch, kernel, change):
    tuner = {
        "axis1": apply_flash._apply_plan_axis1_mat_flashstyle_kernel_autotune,
        "axis0": apply_flash._apply_plan_axis0_mat_flashstyle_kernel_autotune,
        "mat5": apply_ott._mat5_axis1_kernel_autotune,
    }[kernel]
    monkeypatch.setattr(tuner, "cache", {})
    x, y, mat, zero = _clouds()
    for options in ({"use_exp2": True, "allow_tf32": False}, change):
        if kernel == "mat5":
            apply_ott.mat5_sqeuclid(x, y, zero, zero, mat, eps=0.5, **options)
        else:
            _plan_mat(x, y, mat, zero, axis=int(kernel[-1]), **options)
    assert len(tuner.cache) == 2


@gpu
@pytest.mark.parametrize("side", ["reduced", "output"])
@pytest.mark.parametrize("kernel", ["axis1", "axis0", "mat5"])
def test_single_point_clouds_are_tuned_apart(monkeypatch, kernel, side):
    """Triton compiles a size of 1 as a constant, so its shared memory use differs."""
    tuner = {
        "axis1": apply_flash._apply_plan_axis1_mat_flashstyle_kernel_autotune,
        "axis0": apply_flash._apply_plan_axis0_mat_flashstyle_kernel_autotune,
        "mat5": apply_ott._mat5_axis1_kernel_autotune,
    }[kernel]
    monkeypatch.setattr(tuner, "cache", {})
    x, y, mat, zero = _clouds()
    for size in (1, 2):
        # x and mat are the full cloud, small has one or two points.
        small, z = y[:size], zero[:size]
        if kernel == "mat5":
            args = (x, small, zero, z, mat) if side == "reduced" else (small, x, z, zero, mat[:size])
            apply_ott.mat5_sqeuclid(*args, eps=0.5)
            continue
        axis = int(kernel[-1])
        small_first = (axis == 0) == (side == "reduced")
        a, b, za, zb = (small, x, z, zero) if small_first else (x, small, zero, z)
        apply_flash.apply_plan_mat_flashstyle(
            a, b, za, zb, za, zb, mat[:size] if side == "reduced" else mat, eps=0.5, axis=axis,
        )
    assert len(tuner.cache) == 2
