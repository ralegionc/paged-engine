"""Fused Triton prefill against the gather + SDPA path, on chunked prefills with cached prefixes.

Runs on a CUDA GPU, or on CPU through Triton's interpreter (fp32 only):
``TRITON_INTERPRET=1 python -m pytest tests/test_prefill.py``.
"""
import os
import random

import pytest
import torch

from pagedengine.attention import LayerCache, PrefillChunk, _prefill_chunk
from pagedengine.kernels import dequantize_kv, quantize_kv

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
HAS_CUDA = torch.cuda.is_available()
DEVICE = "cuda" if HAS_CUDA else "cpu"
pytestmark = pytest.mark.skipif(not (HAS_CUDA or INTERPRET), reason="needs a CUDA GPU or TRITON_INTERPRET=1")


def make_step(H, KV, D, BS, chunks, dtype, seed=0):
    """chunks: (num_query, context_len) per prefill chunk. Returns q, cache, PrefillChunks, host tables."""
    g = torch.Generator().manual_seed(seed)
    rng = random.Random(seed)
    need = [-(-ctx // BS) for _, ctx in chunks]
    nb = sum(need) + 3
    k = torch.randn(nb, BS, KV, D, generator=g).to(dtype)
    v = torch.randn(nb, BS, KV, D, generator=g).to(dtype)
    k[0] = v[0] = float("nan")  # block 0 is never owned; a stray read shows up
    free = list(range(1, nb))
    rng.shuffle(free)
    n_tok = sum(nq for nq, _ in chunks)
    q = torch.randn(n_tok, H, D, generator=g).to(dtype)
    pcs, tables, cursor = [], [], 0
    for (nq, ctx), n in zip(chunks, need):
        t = [free.pop() for _ in range(n)]
        last = t[-1]
        k[last, ctx - (n - 1) * BS:] = float("nan")  # tail of the last block is not owned yet
        v[last, ctx - (n - 1) * BS:] = float("nan")
        pcs.append(PrefillChunk(cursor, nq, ctx, torch.tensor(t, device=DEVICE)))
        tables.append(t)
        cursor += nq
    return q.to(DEVICE), k.to(DEVICE), v.to(DEVICE), pcs, tables


CASES = [
    # H, KV, D, BS, [(num_query, context_len), ...]
    (14, 2, 64, 16, [(37, 37)]),  # whole prompt in one chunk
    (14, 2, 64, 16, [(64, 64), (20, 150), (1, 300)]),  # later chunks over a cached prefix
    (32, 8, 64, 16, [(100, 100), (65, 130)]),  # Llama heads
    (12, 2, 128, 16, [(70, 70), (33, 200)]),  # D = 128
    (6, 2, 64, 8, [(129, 129)]),  # G = 3, small blocks, tile edge
]


def _run(case, dtype, int8=False):
    from pagedengine.kernels.triton_prefill import PrefillBatch, paged_prefill_triton

    H, KV, D, BS, chunks = case
    q, k, v, pcs, tables = make_step(H, KV, D, BS, chunks, dtype)
    if int8:
        k = torch.nan_to_num(k, nan=0.0)
        v = torch.nan_to_num(v, nan=0.0)
        k8, ks = quantize_kv(k)
        v8, vs = quantize_kv(v)
        cache = LayerCache(k8, v8, ks, vs)
    else:
        cache = LayerCache(k, v)
    ref_cache = LayerCache(dequantize_kv(cache.k, cache.k_scale, torch.float64).double(),
                           dequantize_kv(cache.v, cache.v_scale, torch.float64).double())
    ref = torch.cat([_prefill_chunk(q[c.start : c.start + c.num_query].double(), ref_cache, c) for c in pcs])
    out = torch.full_like(q, float("nan"))
    paged_prefill_triton(q, out, cache.k, cache.v, PrefillBatch(pcs, tables, q.device), D ** -0.5, cache.k_scale, cache.v_scale)
    return (out.double() - ref).abs().max().item()


@pytest.mark.parametrize("case", CASES, ids=lambda c: f"H{c[0]}KV{c[1]}D{c[2]}BS{c[3]}x{len(c[4])}")
def test_prefill_fp32(case):
    assert _run(case, torch.float32) < 1e-4


@pytest.mark.skipif(not HAS_CUDA, reason="needs CUDA")
@pytest.mark.parametrize("case", CASES, ids=lambda c: f"H{c[0]}KV{c[1]}D{c[2]}BS{c[3]}x{len(c[4])}")
def test_prefill_fp16(case):
    assert _run(case, torch.float16) < 4e-3


@pytest.mark.skipif(not HAS_CUDA, reason="needs CUDA")
@pytest.mark.parametrize("case", CASES[:3], ids=lambda c: f"H{c[0]}KV{c[1]}D{c[2]}BS{c[3]}x{len(c[4])}")
def test_prefill_int8(case):
    assert _run(case, torch.float16, int8=True) < 4e-3
