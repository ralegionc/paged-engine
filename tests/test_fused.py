"""Fused add+RMSNorm and RoPE kernels against the eager modules they replace.

CUDA, or CPU through Triton's interpreter (fp32): ``TRITON_INTERPRET=1 python -m pytest tests/test_fused.py``.
"""
import os

import pytest
import torch

from pagedengine.model import RMSNorm, RotaryEmbedding

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
HAS_CUDA = torch.cuda.is_available()
DEVICE = "cuda" if HAS_CUDA else "cpu"
pytestmark = pytest.mark.skipif(not (HAS_CUDA or INTERPRET), reason="needs a CUDA GPU or TRITON_INTERPRET=1")
DTYPES = [torch.float32, torch.float16] if HAS_CUDA else [torch.float32]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n", [64, 896, 1536])
def test_add_rmsnorm(dtype, n):
    from pagedengine.kernels.triton_fused import add_rmsnorm

    g = torch.Generator().manual_seed(n)
    x = (torch.randn(37, n, generator=g) * 3).to(dtype).to(DEVICE)
    d = torch.randn(37, n, generator=g).to(dtype).to(DEVICE)
    norm = RMSNorm(n, 1e-6).to(DEVICE)
    with torch.no_grad():
        norm.weight.copy_(torch.randn(n, generator=g))
    norm = norm.to(dtype)
    res, h = add_rmsnorm(x, d, norm.weight, 1e-6)
    ref_res = x + d
    assert torch.equal(res, ref_res)
    tol = 1e-5 if dtype == torch.float32 else 2e-3
    torch.testing.assert_close(h, norm(ref_res), atol=tol, rtol=tol)
    _, h0 = add_rmsnorm(x, None, norm.weight, 1e-6)
    torch.testing.assert_close(h0, norm(x), atol=tol, rtol=tol)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("hq,hk,dim", [(14, 2, 64), (12, 2, 128)])
def test_rope_inplace(dtype, hq, hk, dim):
    from pagedengine.kernels.triton_fused import rope_inplace

    g = torch.Generator().manual_seed(dim)
    T = 29
    rope = RotaryEmbedding(dim, 1e6, 4096, torch.device(DEVICE))
    qkv = torch.randn(T, (hq + 2 * hk) * dim, generator=g).to(dtype).to(DEVICE)
    q, k, _ = qkv.split([hq * dim, hk * dim, hk * dim], dim=-1)
    q, k = q.view(T, hq, dim), k.view(T, hk, dim)  # strided views, as in the model
    pos = torch.randint(0, 4000, (T,), generator=g).to(DEVICE)
    ref_q, ref_k = rope(q.clone(), k.clone(), pos)
    rope_inplace(q, k, rope.cos, rope.sin, pos)
    tol = 1e-5 if dtype == torch.float32 else 1e-3
    torch.testing.assert_close(q, ref_q, atol=tol, rtol=tol)
    torch.testing.assert_close(k, ref_k, atol=tol, rtol=tol)
