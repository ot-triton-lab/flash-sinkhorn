"""Direct FP64 pairwise distances for Newton's final marginal check."""

import torch
import triton
import triton.language as tl


@triton.jit
def _distance_rows(
    X, Y, Scale, Out, m, d, tiles,
    X_ROW, X_DIM, Y_ROW, Y_DIM,
    BLOCK: tl.constexpr, WIDTH: tl.constexpr, COMPENSATE: tl.constexpr,
):
    # Grid over rows and short runs of columns. Don't materialize [n,m,d].
    # A single grid axis also covers very wide rectangular checks.
    pid = tl.program_id(0)
    i = (pid // tiles).to(tl.int64)
    j = (pid % tiles).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    t = tl.arange(0, WIDTH).to(tl.int64)
    x = tl.load(X + i * X_ROW + t * X_DIM, mask=t < d, other=0.)
    y = tl.load(Y + j[:, None] * Y_ROW + t[None, :] * Y_DIM,
                mask=(j[:, None] < m) & (t[None, :] < d), other=0.)
    delta = (x[None, :] - y) * tl.load(Scale)
    squares = delta * delta
    total = tl.sum(squares, 1)
    if COMPENSATE:
        # Same FastTwoSum split as _sum_squares. Keep the rounded square
        # separate from the addition to the offset.
        # Keep the same max(FP64) / 4 overflow guard as the torch path.
        offset = tl.where(total < 4.4942328371557893e307, 2. * total, 0.)
        high = (squares + offset[:, None]) - offset[:, None]
        low = squares - high
        total = tl.where(offset > 0., tl.sum(high, 1) + tl.sum(low, 1), total)
    tl.store(Out + i * m + j, total, mask=j < m)


def distance_rows(x, y, scale, compensate):
    """Sum squares of scaled coordinate differences, optionally compensated."""
    width = triton.next_power_of_2(x.shape[1])
    block = min(32, 4096 // width)
    # A narrow target would otherwise waste most lanes on masked columns.
    transpose = len(y) < block and len(x) > len(y)
    if transpose:
        x, y = y, x
    n, d = x.shape
    m = y.shape[0]
    out = x.new_empty((n, m))
    with torch.cuda.device(x.device):
        tiles = triton.cdiv(m, block)
        _distance_rows[(n * tiles,)](
            x, y, scale, out, m, d, tiles, *x.stride(), *y.stride(), BLOCK=block,
            WIDTH=width, COMPENSATE=compensate, enable_fp_fusion=False,
        )
    return out.T if transpose else out
