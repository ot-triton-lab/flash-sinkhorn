"""Independent checks of screening, confirmation, and the sparse transpose."""
import pytest
import torch

from flash_sinkhorn._diagnostics import marginal_errors
from flash_sinkhorn.multiscale import check
from flash_sinkhorn.multiscale.block_mask import csr_transpose


def test_rare_point_fails_full_confirmation(monkeypatch):
    x = torch.tensor([[0., 0., 0.], [10., 0., 0.]], dtype=torch.float64)
    a = x.new_tensor([.9999, .0001])
    f = .5 * (x.new_tensor([.9999, .0101]) / a.square()).log()
    criterion = check.SampledCheck(x, x, a, a, 1., .005)
    # Simulate the positive screening result if the rare point is missed.
    monkeypatch.setattr(criterion, "_stage", lambda *args: dict(
        finite=True, row=[0., 0., 0.], col=[0., 0., 0.], score=0.,
    ))
    record = criterion.evaluate(f, f)
    assert not record["accepted"]
    assert record["confirmation"]["strategy"] == "full_fp64"
    assert record["confirmation"]["score"] == pytest.approx(.01)
    monkeypatch.setattr(check, "FULL_CHECK_PAIRS", 0)
    one = criterion._confirm(f, f, fp64=True)
    two = criterion._confirm(f, f, fp64=True)
    assert not one["accepted"] and not two["accepted"]
    assert len(set(one["seeds"] + two["seeds"])) == 4


@pytest.mark.parametrize("shape", [(0, 4), (5, 1), (17, 33), (8, 8)])
def test_transpose_order(shape):
    gen = torch.Generator().manual_seed(42)
    n, m = shape
    for p in (0., .07, .5, 1.):
        mask = torch.rand(n, m, generator=gen) < p
        crow = torch.nn.functional.pad(mask.sum(1).cumsum(0).int(), (1, 0))
        col = mask.nonzero()[:, 1].int()
        ptr, rows = csr_transpose(crow, col, n, m)
        torch.testing.assert_close(ptr, torch.nn.functional.pad(mask.sum(0).cumsum(0).int(), (1, 0)))
        torch.testing.assert_close(rows, mask.T.nonzero()[:, 1].int())


def test_diagnostics_are_for_the_returned_plan():
    x = torch.tensor([[0.], [1.]])
    a = torch.tensor([.3, .7])
    zeros = torch.zeros_like(a)
    result = marginal_errors(x, x, a, a, zeros, zeros, 1.)
    assert result["row_l1"] == pytest.approx(.42 * (1. - torch.exp(torch.tensor(-1.)).item()))
    assert result["row_l1"] == pytest.approx(result["col_l1"])


def test_cpu_csr_capacity_is_the_index_limit():
    from flash_sinkhorn.multiscale.block_mask import CSR_INDEX_MAX, csr_capacity

    assert csr_capacity(16, 16, torch.device("cpu")) == CSR_INDEX_MAX
