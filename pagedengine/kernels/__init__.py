"""Paged decode attention kernels.

Backends:

* ``torch``  the original path: gather K/V into a padded tensor, mask, SDPA.
* ``triton`` a fused kernel that reads blocks in place (``triton_decode.py``).
* ``cuda``   the same algorithm hand-written in CUDA (``csrc/paged_decode.cu``).

All take ``q`` as ``[B, H, D]`` (one query token per sequence) and the cache as
``[num_blocks, block_size, KV, D]``, and return ``[B, H, D]``.

The cache may also be int8, in one of two layouts:

* per token (``quantize_kv``): one fp16 scale per (slot, KV head) for K and V;
  ``torch`` and ``cuda`` read it.
* per channel (``quantize_k_channel``): K has one fp16 scale per (block, KV head,
  channel) and the tokens of each sequence's unfinished last block live
  unquantised in ``k_tail`` (one block per sequence, chosen by ``tail_idx``); V is
  per token. This is what the engine uses. ``cuda`` reads it, and the reference
  loop below does.

``cuda`` with ``tensor_cores=True`` runs fp16 caches with G <= 8 on mma.sync
tensor-core instructions and everything else on the CUDA-core kernel.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F

BACKENDS = ("torch", "triton", "cuda")


def quantize_kv(x: torch.Tensor):
    """Symmetric int8 per (slot, KV head): x [..., KV, D] -> (int8 [..., KV, D], fp16 scale [..., KV])."""
    amax = x.float().abs().amax(-1)
    scale = (amax / 127.0).clamp(min=1e-8)
    q = torch.round(x.float() / scale[..., None]).clamp(-127, 127).to(torch.int8)
    return q, scale.to(torch.float16)


def quantize_k_channel(k: torch.Tensor):
    """Symmetric int8 per (block, KV head, channel) over the block's rows:
    k [num_blocks, block_size, KV, D] -> (int8, fp16 scale [num_blocks, KV, D]). Same rounding as the CUDA write."""
    amax = k.float().abs().amax(1)
    scale = (amax * (1.0 / 127.0)).clamp(min=1e-5).to(torch.float16)  # multiply, as the CUDA write does
    q = torch.round(k.float() / scale.float()[:, None]).clamp(-127, 127).to(torch.int8)
    return q, scale


def dequantize_k_channel(k8, k_scale, dtype, k_tail=None, tails=None, lens=None, blocks=None):
    """Per-channel int8 K of the given blocks ([..., M] block ids) -> [..., M, block_size, KV, D] in dtype.
    With k_tail, the block holding a sequence's unfinished tokens (index lens // block_size, when lens is not
    a multiple of block_size) is read from k_tail[tails] instead: tails and lens have blocks.shape[:-1]."""
    work = torch.float64 if dtype == torch.float64 else torch.float32
    k = k8[blocks].to(work) * k_scale[blocks].to(work).unsqueeze(-3)
    if k_tail is not None:
        bs = k8.shape[1]
        m = torch.arange(blocks.shape[-1], device=blocks.device)
        is_tail = (m == (lens // bs).unsqueeze(-1)) & (lens % bs != 0).unsqueeze(-1)  # [..., M]
        tail_rows = k_tail[tails.long()].to(work).unsqueeze(-4)  # [..., 1, bs, KV, D]
        k = torch.where(is_tail[..., None, None, None], tail_rows, k)
    return k.to(dtype)


def dequantize_kv(x: torch.Tensor, scale: torch.Tensor | None, dtype: torch.dtype) -> torch.Tensor:
    if scale is None:
        return x
    return (x.float() * scale.float()[..., None]).to(dtype)


def decode_torch(q, k_cache, v_cache, block_tables, context_lens, max_context_len=None, scale=None,
                 k_scales=None, v_scales=None):
    """Reference path, identical to what attention.py did before the kernels."""
    if k_scales is not None:  # dequantise only the gathered blocks
        bt = block_tables.long()
        k_cache = dequantize_kv(k_cache[bt].flatten(0, 1), k_scales[bt].flatten(0, 1), q.dtype)
        v_cache = dequantize_kv(v_cache[bt].flatten(0, 1), v_scales[bt].flatten(0, 1), q.dtype)
        block_tables = torch.arange(bt.numel(), device=bt.device).view_as(bt)
    B, H, D = q.shape
    _, BS, KV, _ = k_cache.shape
    bt = block_tables.long()
    length = bt.shape[1] * BS
    k = k_cache[bt].reshape(B, length, KV, D).transpose(1, 2)
    v = v_cache[bt].reshape(B, length, KV, D).transpose(1, 2)
    mask = torch.arange(length, device=q.device)[None, :] < context_lens[:, None]
    o = F.scaled_dot_product_attention(q.unsqueeze(2), k, v, attn_mask=mask[:, None, None, :], enable_gqa=True, scale=scale)
    return o.squeeze(2)


def decode_reference(q, k_cache, v_cache, block_tables, context_lens, scale=None, k_scales=None, v_scales=None,
                     k_tail=None, tail_idx=None):
    """Slow float64 loop, one sequence at a time. Ground truth for tests (of the dequantised cache, if int8)."""
    tails = None
    if k_tail is not None:  # per-channel K: dequantise every block, then each sequence's tail block
        k_cache = k_cache.double() * k_scales.double()[:, None]
        v_cache = dequantize_kv(v_cache, v_scales, torch.float64)
        tails = (k_tail.double(), tail_idx)
    elif k_scales is not None:
        k_cache = dequantize_kv(k_cache, k_scales, torch.float64)
        v_cache = dequantize_kv(v_cache, v_scales, torch.float64)
    B, H, D = q.shape
    _, BS, KV, _ = k_cache.shape
    scale = scale if scale is not None else 1.0 / math.sqrt(D)
    out = torch.empty(B, H, D, dtype=torch.float64, device=q.device)
    for b in range(B):
        n = int(context_lens[b])
        blocks = block_tables[b, : -(-n // BS)].long()
        k = k_cache[blocks].reshape(-1, KV, D)[:n].double()
        v = v_cache[blocks].reshape(-1, KV, D)[:n].double()
        if tails is not None and n % BS:
            full = n // BS * BS
            k[full:] = tails[0][int(tails[1][b])][: n - full]
        k = k.repeat_interleave(H // KV, dim=1)  # [n, H, D]
        v = v.repeat_interleave(H // KV, dim=1)
        s = torch.einsum("hd,nhd->hn", q[b].double(), k) * scale
        out[b] = torch.einsum("hn,nhd->hd", s.softmax(-1), v)
    return out


def default_num_splits(batch: int, num_kv_heads: int, max_context_len: int, num_sms: int,
                       min_tokens_per_split: int = 64, max_splits: int = 64) -> int:
    """First rule (still used for Triton): about four programs per SM, but no split shorter
    than min_tokens_per_split."""
    programs = batch * num_kv_heads
    want = -(-4 * num_sms // programs)
    cap = max(1, max_context_len // min_tokens_per_split)
    return max(1, min(want, cap, max_splits))


SPLIT_CANDIDATES = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64)
# Fitted to the split sweep in results/kernels_T4.json by bench/fit_splits.py.
SPLIT_MERGE_COST = 4.0  # tokens of work one extra split costs (partial write + its share of the merge)
SPLIT_PROGRAM_COST = 256.0  # tokens of work every program pays regardless of length (q load, block-level merge)
SPLIT_MIN_TOKENS = 16
if os.environ.get("PAGED_ENGINE_SPLIT_FIT"):  # a fresh bench/fit_splits.py result, e.g. right after a sweep
    _fit = json.loads(Path(os.environ["PAGED_ENGINE_SPLIT_FIT"]).read_text())["fit"]
    SPLIT_MERGE_COST, SPLIT_PROGRAM_COST, SPLIT_MIN_TOKENS = _fit["merge_cost"], _fit["program_cost"], _fit["min_tokens"]


def wave_num_splits(batch: int, num_kv_heads: int, max_context_len: int, num_sms: int, blocks_per_sm: int,
                    merge_cost: float | None = None, min_tokens: int | None = None,
                    program_cost: float | None = None) -> int:
    """Occupancy-aware rule for the CUDA kernel. A launch of P programs on S SMs that each hold
    r blocks runs in ceil(P / (S r)) waves, and every wave takes as long as its longest program
    (about max_context_len / splits tokens, plus a fixed per-program cost). Pick the split count
    that minimises
        waves(splits) * (ceil(max_context_len / splits) + program_cost) + merge_cost * (splits - 1)
    so splitting stops once the GPU is full, and partial waves are priced in."""
    merge_cost = SPLIT_MERGE_COST if merge_cost is None else merge_cost
    program_cost = SPLIT_PROGRAM_COST if program_cost is None else program_cost
    min_tokens = SPLIT_MIN_TOKENS if min_tokens is None else min_tokens
    slots = max(1, num_sms * blocks_per_sm)
    best, best_cost = 1, None
    for s in SPLIT_CANDIDATES:
        if s > 1 and max_context_len < s * min_tokens:
            break
        waves = -(-batch * num_kv_heads * s // slots)
        cost = waves * (-(-max_context_len // s) + program_cost) + merge_cost * (s - 1)
        if best_cost is None or cost < best_cost:
            best, best_cost = s, cost
    return best


_NUM_SMS: dict[int, int] = {}


def _num_sms(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _NUM_SMS:
        _NUM_SMS[idx] = torch.cuda.get_device_properties(idx).multi_processor_count
    return _NUM_SMS[idx]


def paged_decode(q, k_cache, v_cache, block_tables, context_lens, max_context_len: int,
                 backend: str = "triton", scale: float | None = None, num_splits: int | None = None,
                 k_scales=None, v_scales=None, fused_merge: bool = False, k_tail=None, tail_idx=None,
                 tensor_cores: bool = False):
    """fused_merge: combine splits in the last block to finish instead of a second kernel. The two-pass merge
    is the default since round three: it was faster in 83 of 102 benchmark cases."""
    D = q.shape[-1]
    scale = scale if scale is not None else 1.0 / math.sqrt(D)
    if k_tail is not None and backend != "cuda":
        raise NotImplementedError("per-channel int8 K is read by the cuda backend (and decode_reference)")
    if backend == "torch":
        return decode_torch(q, k_cache, v_cache, block_tables, context_lens, scale=scale, k_scales=k_scales, v_scales=v_scales)
    if backend == "triton":
        from .triton_decode import paged_decode_triton

        if k_scales is not None:
            raise NotImplementedError("the Triton kernel does not read int8 caches; use backend='cuda'")
        if num_splits is None:
            num_splits = default_num_splits(q.shape[0], k_cache.shape[2], max_context_len, _num_sms(q.device))
        return paged_decode_triton(q, k_cache, v_cache, block_tables, context_lens, max_context_len, scale, num_splits)
    if backend == "cuda":
        from .cuda_decode import blocks_per_sm, paged_decode_cuda

        if num_splits is None:
            num_splits = wave_num_splits(q.shape[0], k_cache.shape[2], max_context_len, _num_sms(q.device),
                                         blocks_per_sm(q, k_cache, k_tail is not None, tensor_cores))
        return paged_decode_cuda(q, k_cache, v_cache, block_tables, context_lens, max_context_len, scale, num_splits,
                                 k_scales, v_scales, fused_merge, k_tail, tail_idx, tensor_cores)
    raise ValueError(f"unknown backend {backend!r}; expected one of {BACKENDS}")
