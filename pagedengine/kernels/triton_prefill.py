"""Fused paged prefill attention in Triton.

A prefill chunk is ``num_query`` new tokens of a sequence whose first
``context_len - num_query`` tokens are already in the paged cache (earlier
chunks). Each new token attends causally to everything up to and including
itself. The torch path gathers the chunk's blocks into a contiguous copy,
builds a [num_query, context_len] mask and calls SDPA once per chunk; on
Turing, a mask plus GQA puts SDPA on its fp32 math path, which materialises
the whole score matrix.

Here one launch covers every chunk in the step. The host cuts each chunk into
tiles of BLOCK_M query rows; a program handles one (tile, query head), walks
the chunk's block table BLOCK_N keys at a time, and keeps a flash-attention
online softmax in fp32. Key tiles entirely in the causal future of the tile's
last row are never loaded. Caches may be int8 with per-(slot, KV head) scales.
"""
from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

LOG2E = 1.4426950408889634
INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"


@triton.jit(do_not_specialize=["stride_bt"])
def _prefill_kernel(
    Q, K, V, KS, VS, O, BT,
    TILE_CHUNK, TILE_M0, Q_START, NUM_Q, CTX,
    stride_qt, stride_qh, stride_ot, stride_oh,
    stride_kb, stride_kt, stride_kh,
    stride_bt, scale_log2,
    G: tl.constexpr, D: tl.constexpr, BS: tl.constexpr, QUANT: tl.constexpr, PRECISION: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    tile = tl.program_id(0)
    head = tl.program_id(1)
    kvh = head // G
    c = tl.load(TILE_CHUNK + tile)
    m0 = tl.load(TILE_M0 + tile)
    q_start = tl.load(Q_START + c)
    num_q = tl.load(NUM_Q + c)
    ctx = tl.load(CTX + c)
    past = ctx - num_q  # tokens cached before this chunk

    offs_m = m0 + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    offs_n = tl.arange(0, BLOCK_N)
    row_ok = offs_m < num_q
    q_pos = past + offs_m  # absolute position of each query row

    q_ptr = Q + (q_start + offs_m)[:, None].to(tl.int64) * stride_qt + head * stride_qh + offs_d[None, :]
    q = tl.load(q_ptr, mask=row_ok[:, None], other=0.0)
    q = (q.to(tl.float32) * scale_log2).to(Q.dtype.element_ty)

    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)

    # Keys past the last valid row's position are in every row's future: stop there.
    last_row = tl.minimum(m0 + BLOCK_M, num_q) - 1
    kv_end = past + last_row + 1
    bt_row = BT + c * stride_bt
    for n0 in range(0, kv_end, BLOCK_N):
        k_pos = n0 + offs_n
        k_ok = k_pos < kv_end
        blk = tl.load(bt_row + k_pos // BS, mask=k_ok, other=0).to(tl.int64)
        slot_off = blk * stride_kb + (k_pos % BS) * stride_kt + kvh * stride_kh
        k = tl.load(K + slot_off[None, :] + offs_d[:, None], mask=k_ok[None, :], other=0)  # [D, BLOCK_N]
        v = tl.load(V + slot_off[:, None] + offs_d[None, :], mask=k_ok[:, None], other=0)  # [BLOCK_N, D]
        if QUANT:
            sidx = (blk * BS + k_pos % BS) * (stride_kt // D) + kvh  # scales are [slot, KV]
            ks = tl.load(KS + sidx, mask=k_ok, other=0.0).to(tl.float32)
            vs = tl.load(VS + sidx, mask=k_ok, other=0.0).to(tl.float32)
            k = (k.to(tl.float32) * ks[None, :]).to(Q.dtype.element_ty)
            v = (v.to(tl.float32) * vs[:, None]).to(Q.dtype.element_ty)
        s = tl.dot(q, k, input_precision=PRECISION)  # [BLOCK_M, BLOCK_N]
        causal = (k_pos[None, :] <= q_pos[:, None]) & k_ok[None, :]
        s = tl.where(causal, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)  # padded rows see no keys
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(Q.dtype.element_ty), v, input_precision=PRECISION)
        m_i = m_new

    out = acc / tl.where(l_i == 0.0, 1.0, l_i)[:, None]
    o_ptr = O + (q_start + offs_m)[:, None].to(tl.int64) * stride_ot + head * stride_oh + offs_d[None, :]
    tl.store(o_ptr, out.to(O.dtype.element_ty), mask=row_ok[:, None])


class PrefillBatch:
    """Per-step tensors describing every prefill chunk, built once and shared by all layers."""

    def __init__(self, chunks, tables: list[list[int]], device, block_m: int = 64):
        """chunks: PrefillChunk-like (start, num_query, context_len); tables: each chunk's block ids, on the host."""
        self.block_m = block_m
        tile_chunk, tile_m0 = [], []
        for i, ch in enumerate(chunks):
            for m0 in range(0, ch.num_query, block_m):
                tile_chunk.append(i)
                tile_m0.append(m0)
        width = max(len(t) for t in tables)
        bt = torch.tensor([t + [0] * (width - len(t)) for t in tables], dtype=torch.int32)

        def t(xs):
            return torch.tensor(xs, dtype=torch.int32, device=device)

        self.tile_chunk, self.tile_m0 = t(tile_chunk), t(tile_m0)
        self.q_start = t([ch.start for ch in chunks])
        self.num_q = t([ch.num_query for ch in chunks])
        self.ctx = t([ch.context_len for ch in chunks])
        self.block_tables = bt.to(device)
        self.num_tiles = len(tile_chunk)


def paged_prefill_triton(q, out, k_cache, v_cache, batch: PrefillBatch, scale: float, k_scales=None, v_scales=None):
    """q, out: [num_tokens, H, D] flat batches; writes the rows of every prefill chunk in ``out``."""
    N, H, D = q.shape
    _, BS, KV, _ = k_cache.shape
    # q may be a strided view into the fused QKV output (RoPE runs in place there); out need not match it.
    assert q.stride(-1) == 1 and out.stride(-1) == 1 and k_cache.is_contiguous() and v_cache.is_contiguous()
    quant = k_scales is not None
    fp32 = q.dtype == torch.float32
    block_n = 16 if INTERPRET or fp32 else 64  # fp32 tiles at D=128 would need 96 KB of shared memory
    _prefill_kernel[(batch.num_tiles, H)](
        q, k_cache, v_cache, k_scales if quant else q, v_scales if quant else q, out, batch.block_tables,
        batch.tile_chunk, batch.tile_m0, batch.q_start, batch.num_q, batch.ctx,
        q.stride(0), q.stride(1), out.stride(0), out.stride(1),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        batch.block_tables.stride(0), scale * LOG2E,
        G=H // KV, D=D, BS=BS, QUANT=quant, PRECISION="ieee" if q.dtype == torch.float32 else "tf32",
        BLOCK_M=batch.block_m, BLOCK_N=block_n, num_warps=4, num_stages=1 if INTERPRET or fp32 else 2,
    )
    return out
