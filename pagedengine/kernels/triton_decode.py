"""Fused paged decode attention in Triton.

One program handles one (sequence, KV head, split). It loads the query rows of
every query head that shares this KV head (GQA, padded to 16 rows so the two
products can use ``tl.dot``), then walks the sequence's block table and reads
K/V straight from the paged cache: no gather, no padded copy, no mask tensor.
Softmax is computed online in base 2 with fp32 state.

With ``num_splits > 1`` the context is cut into equal token ranges (split-K,
also called flash-decoding). Each program writes an unnormalised partial
(running max, running sum, accumulator) and a second small kernel merges them.
That keeps the GPU full when there are few sequences but each is long.

Only shape facts that are fixed for a model (G, D, block size, dtype) are
compile-time constants. The split count and the longest context change at
almost every engine step, so they are runtime arguments: making them
constexpr (as a first version did) cost a compile plus a full autotune
sweep for every new value, which dominated end-to-end time.
"""
from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

LOG2E = 1.4426950408889634


def _configs():
    return [
        triton.Config({"T": t}, num_warps=w, num_stages=s)
        for t in (32, 64, 128)
        for w in (2, 4)
        for s in (1, 2)
    ]


@triton.jit(do_not_specialize=["tokens_per_split", "stride_bt", "num_splits"])
def _decode_kernel_impl(
    Q, K, V, BT, LENS, O, PART_ACC, PART_M, PART_L,
    stride_qb, stride_qh,
    stride_kb, stride_kt, stride_kh,
    stride_bt,
    tokens_per_split, scale_log2, num_splits,
    G: tl.constexpr, G_PAD: tl.constexpr, D: tl.constexpr, BS: tl.constexpr,
    SPLIT: tl.constexpr, PRECISION: tl.constexpr, T: tl.constexpr,
):
    b = tl.program_id(0)
    kvh = tl.program_id(1)
    sp = tl.program_id(2)
    H = tl.num_programs(1) * G

    length = tl.load(LENS + b)
    start = sp * tokens_per_split
    end = tl.minimum(start + tokens_per_split, length)

    offs_g = tl.arange(0, G_PAD)
    offs_d = tl.arange(0, D)
    offs_t = tl.arange(0, T)
    head = kvh * G + offs_g
    gmask = offs_g < G

    q = tl.load(Q + b * stride_qb + head[:, None] * stride_qh + offs_d[None, :], mask=gmask[:, None], other=0.0)
    q = (q.to(tl.float32) * scale_log2).to(Q.dtype.element_ty)  # [G_PAD, D]; G_PAD >= 16 for tl.dot

    m = tl.full([G_PAD], float("-inf"), tl.float32)
    l = tl.zeros([G_PAD], tl.float32)
    acc = tl.zeros([G_PAD, D], tl.float32)

    for t0 in range(start, end, T):
        pos = t0 + offs_t
        valid = pos < end
        blk = tl.load(BT + b * stride_bt + pos // BS, mask=valid, other=0).to(tl.int64)
        row = blk * stride_kb + (pos % BS) * stride_kt + kvh * stride_kh
        k = tl.load(K + row[None, :] + offs_d[:, None], mask=valid[None, :], other=0.0)  # [D, T]
        v = tl.load(V + row[:, None] + offs_d[None, :], mask=valid[:, None], other=0.0)  # [T, D]

        s = tl.dot(q, k, input_precision=PRECISION)  # [G_PAD, T] fp32
        s = tl.where(valid[None, :], s, float("-inf"))
        m_new = tl.maximum(m, tl.max(s, axis=1))
        alpha = tl.exp2(m - m_new)
        p = tl.exp2(s - m_new[:, None])
        l = l * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(V.dtype.element_ty), v, input_precision=PRECISION)
        m = m_new

    if not SPLIT:
        out = acc / l[:, None]
        tl.store(O + b * stride_qb + head[:, None] * stride_qh + offs_d[None, :], out.to(O.dtype.element_ty), mask=gmask[:, None])
    else:
        # Partials are [B, H, S] and [B, H, S, D], contiguous.
        row = (b * H + head) * num_splits + sp
        tl.store(PART_M + row, m, mask=gmask)
        tl.store(PART_L + row, l, mask=gmask)
        tl.store(PART_ACC + row[:, None] * D + offs_d[None, :], acc, mask=gmask[:, None])


INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
if INTERPRET:  # CPU interpreter: no timing, one fixed config
    def _decode_launch(grid, *args, **kw):
        _decode_kernel_impl[grid](*args, T=16, **kw)
else:
    _decode_kernel = triton.autotune(
        configs=_configs(),
        key=["G_PAD", "D", "BS", "SPLIT", "PRECISION"],
    )(_decode_kernel_impl)

    def _decode_launch(grid, *args, **kw):
        _decode_kernel[grid](*args, **kw)


@triton.jit(do_not_specialize=["num_splits"])
def _merge_kernel(O, PART_ACC, PART_M, PART_L, stride_ob, stride_oh, num_splits,
                  S_PAD: tl.constexpr, D: tl.constexpr):
    b = tl.program_id(0)
    h = tl.program_id(1)
    H = tl.num_programs(1)
    offs_s = tl.arange(0, S_PAD)
    offs_d = tl.arange(0, D)
    smask = offs_s < num_splits
    row = (b * H + h) * num_splits + offs_s
    m = tl.load(PART_M + row, mask=smask, other=float("-inf"))
    l = tl.load(PART_L + row, mask=smask, other=0.0)
    acc = tl.load(PART_ACC + row[:, None] * D + offs_d[None, :], mask=smask[:, None], other=0.0)
    m_max = tl.max(m, axis=0)
    w = tl.where(m == float("-inf"), 0.0, tl.exp2(m - m_max))  # empty splits contribute nothing
    out = tl.sum(acc * w[:, None], axis=0) / tl.sum(l * w, axis=0)
    tl.store(O + b * stride_ob + h * stride_oh + offs_d, out.to(O.dtype.element_ty))


def paged_decode_triton(
    q: torch.Tensor,  # [B, H, D]
    k_cache: torch.Tensor,  # [num_blocks, block_size, KV, D]
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,  # [B, max_blocks] int32
    context_lens: torch.Tensor,  # [B] int32
    max_context_len: int,
    scale: float,
    num_splits: int = 1,
) -> torch.Tensor:
    B, H, D = q.shape
    _, BS, KV, Dk = k_cache.shape
    assert D == Dk and H % KV == 0 and q.stride(-1) == 1 and k_cache.is_contiguous() and v_cache.is_contiguous()
    assert k_cache.stride() == v_cache.stride()
    G = H // KV
    out = torch.empty_like(q)
    tps = triton.cdiv(max_context_len, num_splits)
    if num_splits > 1:
        part_acc = torch.empty(B, H, num_splits, D, dtype=torch.float32, device=q.device)
        part_m = torch.empty(B, H, num_splits, dtype=torch.float32, device=q.device)
        part_l = torch.empty_like(part_m)
    else:
        part_acc = part_m = part_l = out  # unused
    _decode_launch(
        (B, KV, num_splits),
        q, k_cache, v_cache, block_tables, context_lens, out, part_acc, part_m, part_l,
        q.stride(0), q.stride(1),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        block_tables.stride(0),
        tps, scale * LOG2E, num_splits,
        G=G, G_PAD=max(16, triton.next_power_of_2(G)), D=D, BS=BS, SPLIT=num_splits > 1,
        # fp32 caches (equality checks) stay exact; fp16 runs on tensor cores.
        PRECISION="ieee" if q.dtype == torch.float32 else "tf32",
    )
    if num_splits > 1:
        _merge_kernel[(B, H)](out, part_acc, part_m, part_l, out.stride(0), out.stride(1), num_splits,
                              S_PAD=max(16, triton.next_power_of_2(num_splits)), D=D)
    return out
