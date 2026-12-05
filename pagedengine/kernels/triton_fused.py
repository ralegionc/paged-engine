"""Fused elementwise kernels for the decoder: residual add + RMSNorm, and RoPE.

The profile of a serving step (bench/step_profile.py) showed the GPU mostly
waiting on launches: RMSNorm as written for HF parity is seven small kernels
(cast, pow, mean, add, rsqrt, mul, cast, mul), RoPE about sixteen (two
gathers, casts, rotate-half via cat, multiplies, adds), and every residual
add is one more. Each does microseconds of work on a few hundred tokens.

Both kernels round where the eager code rounds, so greedy outputs stay
comparable with Hugging Face:
* residual add in the model dtype, then RMSNorm in fp32, cast back, times the
  weight in the model dtype;
* RoPE with cos/sin cast to the model dtype, each product rounded, then the sum.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _add_rmsnorm_kernel(X, DELTA, W, OUT_RES, OUT_H, stride_x, stride_d, stride_r, stride_h, N, eps,
                        HAS_DELTA: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    m = cols < N
    x = tl.load(X + row * stride_x + cols, mask=m, other=0.0)
    dt = x.dtype
    if HAS_DELTA:
        d = tl.load(DELTA + row * stride_d + cols, mask=m, other=0.0)
        x = (x.to(tl.float32) + d.to(tl.float32)).to(dt)  # one rounding, as a native add
        tl.store(OUT_RES + row * stride_r + cols, x, mask=m)
    xf = x.to(tl.float32)
    var = tl.sum(xf * xf, axis=0) / N
    y = (xf * tl.math.rsqrt(var + eps)).to(dt)
    w = tl.load(W + cols, mask=m, other=0.0)
    h = (w.to(tl.float32) * y.to(tl.float32)).to(dt)
    tl.store(OUT_H + row * stride_h + cols, h, mask=m)


def add_rmsnorm(x: torch.Tensor, delta: torch.Tensor | None, weight: torch.Tensor, eps: float):
    """Returns (x + delta, rmsnorm(x + delta) * weight). With delta=None, (x, rmsnorm(x) * weight)."""
    T, N = x.shape
    h = torch.empty_like(x)
    res = torch.empty_like(x) if delta is not None else x
    if T:
        _add_rmsnorm_kernel[(T,)](
            x, delta if delta is not None else x, weight, res, h,
            x.stride(0), (delta if delta is not None else x).stride(0), res.stride(0), h.stride(0), N, eps,
            HAS_DELTA=delta is not None, BLOCK=triton.next_power_of_2(N), num_warps=4 if N <= 2048 else 8,
        )
    return res, h


@triton.jit
def _rope_kernel(Q, K, COS, SIN, POS, stride_qt, stride_qh, stride_kt, stride_kh, stride_cos,
                 HQ: tl.constexpr, HALF: tl.constexpr):
    t = tl.program_id(0)
    h = tl.program_id(1)  # 0..HQ-1 query heads, then key heads
    pos = tl.load(POS + t)
    offs = tl.arange(0, HALF)
    if h < HQ:
        base = Q + t * stride_qt + h * stride_qh
    else:
        base = K + t * stride_kt + (h - HQ) * stride_kh
    x1 = tl.load(base + offs)
    x2 = tl.load(base + HALF + offs)
    dt = x1.dtype
    c1 = tl.load(COS + pos * stride_cos + offs).to(dt).to(tl.float32)
    c2 = tl.load(COS + pos * stride_cos + HALF + offs).to(dt).to(tl.float32)
    s1 = tl.load(SIN + pos * stride_cos + offs).to(dt).to(tl.float32)
    s2 = tl.load(SIN + pos * stride_cos + HALF + offs).to(dt).to(tl.float32)
    a1 = (x1.to(tl.float32) * c1).to(dt).to(tl.float32)
    b1 = (-x2.to(tl.float32) * s1).to(dt).to(tl.float32)
    a2 = (x2.to(tl.float32) * c2).to(dt).to(tl.float32)
    b2 = (x1.to(tl.float32) * s2).to(dt).to(tl.float32)
    tl.store(base + offs, (a1 + b1).to(dt))
    tl.store(base + HALF + offs, (a2 + b2).to(dt))


def rope_inplace(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, positions: torch.Tensor):
    """q [T, Hq, D], k [T, Hk, D] (views into the fused QKV output are fine); rotated in place."""
    T, HQ, D = q.shape
    HK = k.shape[1]
    assert q.stride(-1) == 1 and k.stride(-1) == 1 and cos.is_contiguous() and sin.is_contiguous()
    if T:
        _rope_kernel[(T, HQ + HK)](q, k, cos, sin, positions, q.stride(0), q.stride(1), k.stride(0), k.stride(1),
                                   cos.stride(0), HQ=HQ, HALF=D // 2, num_warps=1)
    return q, k
