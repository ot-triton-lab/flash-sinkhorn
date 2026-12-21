"""Optional exact-support marginal checks with bounded pairwise workspace."""

import torch


@torch.no_grad()
def marginal_errors(x, y, a, b, f, g, eps, *, cost_scale=1., ott=False, labels=None,
                    lambda_x=1., lambda_y=0.):
    """Return both L1 and Linf residuals of the supplied plan in FP64."""
    x, y, a, b, f, g = (t.double() for t in (x, y, a, b, f, g))
    if not ott:
        f = f + eps * a.log()
        g = g + eps * b.log()
    f, g = f.masked_fill(a == 0, -torch.inf), g.masked_fill(b == 0, -torch.inf)
    row, col = torch.zeros_like(a), torch.zeros_like(b)
    if labels is not None:
        lx, ly, matrix = labels
        lx, ly = lx.long(), ly.long()
    for start in range(0, len(x), 1024):
        i = slice(start, start + 1024)
        for offset in range(0, len(y), 1024):
            j = slice(offset, offset + 1024)
            cost = torch.cdist(x[i], y[j], compute_mode="donot_use_mm_for_euclid_dist").square_()
            if labels is not None:
                cost.mul_(lambda_x).add_(matrix[lx[i, None], ly[None, j]], alpha=lambda_y)
            plan = cost.mul_(-cost_scale).add_(f[i, None]).add_(g[None, j]).div_(eps).exp_()
            row[i] += plan.sum(1)
            col[j] += plan.sum(0)
    row, col = (row - a).abs(), (col - b).abs()
    r1, c1, ri, ci = torch.stack((row.sum(), col.sum(), row.max(), col.max())).tolist()
    return dict(eps=float(eps), row_l1=r1, col_l1=c1, row_linf=ri, col_linf=ci)
