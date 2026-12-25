---
library_name: kernels
license: MIT
tags:
  - triton
  - optimal-transport
  - sinkhorn
---

# FlashSinkhorn

FlashSinkhorn provides streaming entropic optimal-transport kernels for PyTorch
and Triton. It computes squared-Euclidean Sinkhorn losses without materializing
the full cost matrix.

[FlashSinkhorn 2 (FS2)](https://arxiv.org/abs/2610.02395) was **accepted at ICLR 2027**.
It introduces a multiscale, block-sparse solver for large balanced 3-D point clouds.
The `multiscale` backend returns forward costs or detached potentials. It does
not support gradients or Hessian-vector products (HVPs).

Python package version **0.5.0** uses Hub API version `1`. Its FS2 solver uses
alternating updates by default; pass `fine_method="symmetric"` for those of 0.4.2.
Check `loss.last_multiscale_result.all_accepted` after a multiscale solve.
See the [release notes](https://github.com/ot-triton-lab/flash-sinkhorn/blob/v0.5.0/CHANGELOG.md)
for the new defaults, the Top-k preconditioner and Newton refinement.

Source code, documentation, and issues live in the GitHub repository:
[ot-triton-lab/flash-sinkhorn](https://github.com/ot-triton-lab/flash-sinkhorn).

## Usage

```python
from kernels import get_kernel

flash_sinkhorn = get_kernel("yexf308/flash-sinkhorn", version=1,
                            trust_remote_code=["yexf308/flash-sinkhorn"])
loss = flash_sinkhorn.SamplesLoss(loss="sinkhorn", blur=0.1, debias=True)
```

The input tensors must be CUDA tensors and require PyTorch and Triton.

## Links

- **GitHub repository:** https://github.com/ot-triton-lab/flash-sinkhorn
- **FlashSinkhorn:** https://arxiv.org/abs/2602.03067 (dense streaming kernels, ICML 2026 Oral)
- **FlashSinkhorn 2:** https://arxiv.org/abs/2610.02395 (multiscale method, ICLR 2027)
