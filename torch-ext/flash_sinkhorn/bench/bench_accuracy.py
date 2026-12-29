"""Time both dense solvers to a common residual, separately from fixed-iteration runs.

Run with python -m flash_sinkhorn.bench.bench_accuracy. Use --verified to include
one external max-L1 check in the time to target. Use --csr to measure
the sparse transpose in isolation in a fresh process.
"""

import argparse
import json
import math
import time

import torch

from .._diagnostics import marginal_errors
from ..multiscale.block_mask import csr_transpose
from ..sinkhorn_solvers import sinkhorn_flashstyle_alternating, sinkhorn_flashstyle_symmetric
from ._results import failure_status, source_revision
from .verified import check_potentials, time_verified


@torch.no_grad()
def time_to_accuracy(x, y, a, b, eps, tol, limit, backend, *, verified=False):
    solve = sinkhorn_flashstyle_alternating if backend == "alternating" else sinkhorn_flashstyle_symmetric
    options = dict(eps=eps, n_iters=limit, threshold=tol, stop_mode="marginal_l1",
                   return_n_iters=True, check_every=5, allow_tf32=False)
    if backend == "symmetric":
        options.update(use_epsilon_scaling=False, last_extrapolation=False)

    def run():
        return solve(x, y, a, b, **options)

    if verified:
        def check(result):
            return check_potentials(x, y, a, b, result[0], result[1], eps=eps)

        check(run())  # warm both stages before the measured call
        (_, _, updates), stats = time_verified(run, check, device=x.device, tol=tol)
        return dict(stats, eps=float(eps), updates=updates, last_extrapolation=False,
                    elapsed_s=stats["solve_s"], protocol="verified_max_l1",
                    reached_update_limit=updates >= limit)

    run()  # warm up the same shapes
    torch.cuda.synchronize(x.device)
    start = time.perf_counter()
    f, g, updates = run()
    torch.cuda.synchronize(x.device)
    elapsed = time.perf_counter() - start
    stats = marginal_errors(x, y, a, b, f, g, eps)
    residual = stats["row_l1"] + stats["col_l1"]
    status = "ok" if residual <= tol else "unconverged" if math.isfinite(residual) else "nonfinite"
    if not math.isfinite(residual):
        stats = {k: v if math.isfinite(v) else None for k, v in stats.items()}
    return dict(stats, status=status, tol=tol, updates=updates, last_extrapolation=False,
                elapsed_s=elapsed, protocol="solve_only_sum_l1",
                time_to_target_s=elapsed if status == "ok" else None)


def transpose_profile(n, degree):
    if degree < 1 or degree > n:
        raise ValueError("The CSR degree must be between one and n.")
    device = torch.device("cuda")
    crow = torch.arange(n + 1, device=device, dtype=torch.int32) * degree
    col = (torch.arange(n, device=device, dtype=torch.int32)[:, None]
           + torch.arange(degree, device=device, dtype=torch.int32)).remainder_(n).flatten()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    baseline = torch.cuda.memory_allocated(device)
    start = time.perf_counter()
    ptr, rows = csr_transpose(crow, col, n, n)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated(device)
    reserved = torch.cuda.max_memory_reserved(device)
    ordered = rows.view(n, degree)
    if not torch.equal(ptr, crow) or not bool((ordered[:, 1:] > ordered[:, :-1]).all()):
        raise RuntimeError("Unexpected transpose counts or row order.")
    return dict(status="ok", entries=len(col), elapsed_s=elapsed, peak_allocated=peak,
                peak_reserved=reserved, extra_allocated=peak - baseline)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=4096)
    parser.add_argument("--d", type=int, default=3)
    parser.add_argument("--eps", type=float, default=.1)
    parser.add_argument("--tol", type=float, default=.001)
    parser.add_argument("--limit", type=int, default=500)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--csr", action="store_true")
    modes.add_argument("--verified", action="store_true",
                       help="Include the external max-L1 check in the time to target.")
    parser.add_argument("--degree", type=int, default=64)
    args = parser.parse_args()
    if not args.csr:
        gen = torch.Generator(device="cuda").manual_seed(0)
        x, y = (torch.rand(args.n, args.d, generator=gen, device="cuda") for _ in range(2))
        w = torch.full((args.n,), 1. / args.n, device="cuda")
    for name in (["csr"] if args.csr else ["symmetric", "alternating"]):
        try:
            result = (transpose_profile(args.n, args.degree) if args.csr else
                      time_to_accuracy(x, y, w, w, args.eps, args.tol, args.limit, name,
                                       verified=args.verified))
        except Exception as exc:
            result = dict(status=failure_status(exc), error_type=type(exc).__name__, error_message=str(exc)[:400])
        print(json.dumps(dict(result, method=name, options=vars(args), git_sha=source_revision(),
                              package_source=__file__), allow_nan=False))


if __name__ == "__main__":
    main()
