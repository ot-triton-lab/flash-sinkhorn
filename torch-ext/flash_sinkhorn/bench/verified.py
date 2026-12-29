"""End-to-end timing with one independent FP64 marginal check.

The problem weights are supplied in the solver's convention. Pass the
normalized target weights for a solver that normalizes them. The verifier
never rescales the plan or projects its marginals.
"""

import math
import time

import torch


def _targets(a, b):
    if (a.ndim != 1 or b.ndim != 1 or not a.numel() or not b.numel()
            or a.device != b.device or a.is_complex() or b.is_complex()):
        raise ValueError("Expected two nonempty real weight vectors on the same device.")
    a, b = a.double(), b.double()
    for w in (a, b):
        mass = w.sum()
        if not bool((w >= 0).all() & torch.isfinite(mass) & (mass > 0)):
            raise ValueError("Weights must be nonnegative with a finite positive sum.")
    return a, b


def _marginals(a, b, block, tile_size, *, features=1):
    if not isinstance(tile_size, int) or isinstance(tile_size, bool) or tile_size <= 0:
        raise ValueError("tile_size must be a positive integer.")
    # Cap a feature tile at 2^24 doubles, independent of the number of pairs.
    tile_size = min(tile_size, max(1, math.isqrt((1 << 24) // features)))
    rows, cols = torch.zeros_like(a), torch.zeros_like(b)
    valid = torch.ones((), dtype=torch.bool, device=a.device)
    for start in range(0, a.numel(), tile_size):
        i = slice(start, start + tile_size)
        for offset in range(0, b.numel(), tile_size):
            j = slice(offset, offset + tile_size)
            p = block(i, j)
            valid &= (p >= 0).all()
            rows[i] += p.sum(1)
            cols[j] += p.sum(0)
    r = (rows - a).abs().sum()
    c = (cols - b).abs().sum()
    # Negative entries invalidate even a matrix with the correct row and
    # column sums. Nonfinite entries propagate through the sums.
    errors = torch.stack((r, c))
    return tuple(errors.masked_fill(~valid | ~torch.isfinite(errors).all(), math.inf).tolist())


@torch.no_grad()
def check_plan(plan, a, b, *, tile_size=1024):
    """Return (row L1, column L1) for the unmodified dense transport plan."""
    a, b = _targets(a, b)
    if (plan.layout != torch.strided or plan.shape != (len(a), len(b))
            or plan.device != a.device or not plan.is_floating_point()):
        raise ValueError("Expected a dense real floating-point plan matching both supports.")
    return _marginals(a, b, lambda i, j: plan[i, j].double(), tile_size)


def _squared_distance(delta):
    """Compensate the feature reduction using a common large addend per pair."""
    squares = delta.square_()
    total = squares.sum(-1)
    if squares.shape[-1] <= 2:
        return total
    # FastTwoSum splits each square into a coarse grid value and a
    # residual. The grid values add exactly, so small components survive.
    safe = total < torch.finfo(total.dtype).max / 4
    offset = torch.where(safe, 2 * total, 0.)[..., None]
    coarse = (squares + offset).sub_(offset)
    fine = squares.sub_(coarse)
    return torch.where(safe, coarse.sum(-1) + fine.sum(-1), total)


@torch.no_grad()
def check_potentials(x, y, a, b, f, g, *, eps, cost_scale=1., tile_size=1024):
    """Check P_ij = a_i b_j exp((f_i + g_j - C_ij)/eps) over all pairs.

    C_ij is cost_scale times the squared Euclidean distance. Pass original
    coordinates and cost-unit potentials, including zero-mass points.
    The feature reduction uses compensated sums of squared differences in FP64. Nonfinite
    potentials on active atoms invalidate a call. This checks feasibility
    only and does not bound the objective or derivative error.
    """
    if not (math.isfinite(eps) and eps > 0 and math.isfinite(cost_scale) and cost_scale > 0):
        raise ValueError("Expected finite positive eps and cost_scale.")
    a, b = _targets(a, b)
    if (x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1] or not x.shape[1]
            or len(x) != len(a) or len(y) != len(b) or f.shape != a.shape or g.shape != b.shape
            or any(t.device != a.device or not t.is_floating_point() for t in (x, y, f, g))):
        raise ValueError("Geometry, weights and potentials must agree in shape and device.")
    x, y, f, g = (t.double() for t in (x, y, f, g))
    # Keep zero-mass atoms in the audit. Their duals can be -inf.
    f = f.masked_fill(a == 0., 0.)
    g = g.masked_fill(b == 0., 0.)
    if not bool(torch.isfinite(f).all() & torch.isfinite(g).all()
                & torch.isfinite(x).all() & torch.isfinite(y).all()):
        return math.inf, math.inf
    la, lb = a.log(), b.log()
    scale = math.ldexp(1., (math.frexp(cost_scale)[1] - 1) // 2)
    factor = cost_scale / scale / scale
    if scale < 1.:
        x, y, scale = x * scale, y * scale, 1.

    def block(i, j):
        # Squaring a rounded Euclidean norm can change a verdict at small
        # eps. Apply the power of two *before* squaring to avoid underflow.
        cost = carry = None
        width = (1 << 24) // (len(x[i]) * len(y[j]))
        for first in range(0, x.shape[1], width):
            s = slice(first, first + width)
            delta = x[i, None, s] - y[None, j, s]
            if scale != 1.:
                delta.mul_(scale)
            part = _squared_distance(delta)
            del delta
            if cost is None:
                cost = part
            else:
                running = cost + part
                z = running - cost
                rest = (cost - (running - z)) + (part - z)
                carry = rest if carry is None else carry + rest
                cost = running
        if carry is not None:
            cost.add_(carry)
        cost.mul_(factor)
        u, v = f[i, None], g[None, j]
        # Retain the smaller addend when the sum nearly cancels the cost.
        high = u + v
        z = high - u
        low = (u - (high - z)) + (v - z)
        logp = (high - cost).add_(low).div_(eps).add_(la[i, None]).add_(lb[None, j])
        return logp.exp_()

    return _marginals(a, b, block, tile_size, features=x.shape[1])


def time_verified(solve, check, *, device, tol, converged=None):
    """Time a complete solver call and one independent marginal check.

    Start with prepared coordinates and weights. Build any cost matrices,
    initialize, and perform all internal checks inside solve(). The check
    receives the raw result and returns two L1 errors. Optional converged
    reads a native convergence flag. Exceptions propagate to the driver.
    """
    if not (math.isfinite(tol) and tol > 0):
        raise ValueError("tol must be positive and finite.")
    device = torch.device(device)
    if device.type not in ("cuda", "cpu"):
        raise ValueError("Expected a CPU or CUDA device.")

    def clock():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return time.perf_counter()

    start = clock()
    result = solve()
    middle = clock()
    row, col = map(float, check(result))
    native_ok = converged is None or bool(converged(result))
    end = clock()
    valid = math.isfinite(row) and math.isfinite(col) and min(row, col) >= 0.
    error = max(row, col) if valid else None
    if not valid:
        status = "invalid"
    elif not native_ok:
        status = "solver_failed"
    elif error > tol:
        status = "missed"
    else:
        status = "ok"
    return result, dict(status=status, tol=tol, row_l1=row if valid else None,
                        col_l1=col if valid else None, max_l1=error,
                        solve_s=middle - start, verify_s=end - middle, total_s=end - start,
                        time_to_target_s=end - start if status == "ok" else None)
