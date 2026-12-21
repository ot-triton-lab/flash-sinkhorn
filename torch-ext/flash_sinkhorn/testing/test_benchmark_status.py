"""Verify status classification and exports without launching benchmarks."""

import csv

import pytest
import torch

from flash_sinkhorn.bench import bench_forward, bench_backward
from flash_sinkhorn.bench._results import Unconverged, check_finite, measured


@pytest.mark.parametrize("exc,status", [
    (ImportError("missing dependency"), "unavailable"),
    (RuntimeError("unexpected runtime error"), "runtime_error"),
    (FloatingPointError("not finite"), "nonfinite"),
    (Unconverged("iteration limit"), "unconverged"),
    (torch.cuda.OutOfMemoryError("allocator exhausted"), "oom"),
    (type("CompilationError", (Exception,), {})("compiler failed"), "compile_error"),
])
@pytest.mark.parametrize("module,cls", [
    (bench_forward, bench_forward.TimingResult), (bench_backward, bench_backward.BackwardResult),
])
def test_benchmark_failures(module, cls, exc, status, tmp_path):
    @measured(cls, "flash_symmetric")
    def run(n, m, d, eps, n_iters):
        raise exc

    result = run(10, 9, 3, .1, 8)
    assert result.oom == (status == "oom")
    assert result.status == status
    assert result.error_type == type(exc).__name__ and result.error_message == str(exc)
    assert result.requested_iterations == 8
    path = tmp_path / "result.csv"
    module.save_results_csv([result], path)
    with path.open() as f:
        row = next(csv.DictReader(f))
    assert row["status"] == status
    assert row["peak_memory_mb"] == row.get("mean_ms", row.get("total_ms")) == ""
    module.print_summary([result])
    if module is bench_forward:
        assert module.timing_result_from_json(module.timing_result_to_json(result)) == result
        module.save_speedup_csv([result], tmp_path / "speedups.csv")
        with (tmp_path / "forward_d3_speedup.csv").open() as f:
            speed = next(csv.DictReader(f))
        assert speed["flash_symmetric_status"] == status
        assert speed["flash_symmetric_ms"] == speed["online_vs_keops"] == ""


def test_nonfinite_output():
    with pytest.raises(FloatingPointError):
        check_finite((None, torch.zeros(1), torch.tensor([torch.nan])))
