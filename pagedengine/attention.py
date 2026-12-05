"""Paged attention in plain PyTorch.

The KV cache for one layer is two tensors of shape
``[num_blocks, block_size, num_kv_heads, head_dim]``. A step's tokens arrive
flattened into one ``[num_tokens, ...]`` batch with no padding; the metadata
says which tokens belong to which sequence and where their K/V live.

Two paths:

* **Decode** (one new token per sequence): every decoding sequence is handled
  in one call. With the ``torch`` backend, block tables are padded to the
  longest one, K/V are gathered block-wise into a padded copy, and a length
  mask hides the padding before a batched SDPA. The ``triton`` and ``cuda``
  backends (``pagedengine/kernels``) read the blocks in place instead.
* **Prefill chunks** (many new tokens, possibly after earlier chunks already
  in the cache): one SDPA call per chunk with a causal mask shifted by the
  number of tokens already in the cache.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .profiling import prange


@dataclass
class LayerCache:
    """One layer's paged KV cache. int8 caches carry one fp16 scale per (slot, KV head)."""
    k: torch.Tensor  # [num_blocks, block_size, KV, D]
    v: torch.Tensor
    k_scale: torch.Tensor | None = None  # [num_blocks, block_size, KV], int8 only
    v_scale: torch.Tensor | None = None

    @property
    def quantized(self) -> bool:
        return self.k_scale is not None

    def gather(self, blocks: torch.Tensor, dtype: torch.dtype):
        """K/V rows of the given blocks, dequantised: [*blocks.shape, block_size, KV, D] each."""
        k, v = self.k[blocks], self.v[blocks]
        if self.quantized:
            k = (k.float() * self.k_scale[blocks].float()[..., None]).to(dtype)
            v = (v.float() * self.v_scale[blocks].float()[..., None]).to(dtype)
        return k, v


@dataclass
class PrefillChunk:
    start: int  # offset of the chunk's first token in the flat batch
    num_query: int  # tokens computed this step
    context_len: int  # tokens in the cache after this step, chunk included
    block_table: torch.Tensor | None  # [ceil(context_len / block_size)] int64; None with the triton prefill backend


@dataclass
class AttentionMetadata:
    slot_mapping: torch.Tensor  # [num_tokens] physical cache slot of each new token
    block_size: int
    decode_token_idx: torch.Tensor | None = None  # [num_decode] positions in the flat batch
    decode_block_tables: torch.Tensor | None = None  # [num_decode, max_blocks], padded with 0
    decode_context_lens: torch.Tensor | None = None  # [num_decode]
    decode_max_len: int = 0  # longest decode context, known on the host
    decode_backend: str = "torch"  # torch | triton | cuda
    prefill_chunks: tuple[PrefillChunk, ...] = ()
    prefill_backend: str = "torch"  # torch (gather + SDPA per chunk) | triton (one fused launch)
    prefill_batch: object = None  # kernels.triton_prefill.PrefillBatch when prefill_backend == "triton"


def write_kv(k: torch.Tensor, v: torch.Tensor, cache: LayerCache, slots: torch.Tensor) -> None:
    num_kv_heads, head_dim = cache.k.shape[-2:]
    if cache.quantized:
        from .kernels import quantize_kv

        k, ks = quantize_kv(k)
        v, vs = quantize_kv(v)
        cache.k_scale.view(-1, num_kv_heads).index_copy_(0, slots, ks)
        cache.v_scale.view(-1, num_kv_heads).index_copy_(0, slots, vs)
    cache.k.view(-1, num_kv_heads, head_dim).index_copy_(0, slots, k)
    cache.v.view(-1, num_kv_heads, head_dim).index_copy_(0, slots, v)


def paged_attention(
    q: torch.Tensor,  # [num_tokens, num_heads, head_dim], RoPE already applied
    cache: LayerCache,
    meta: AttentionMetadata,
) -> torch.Tensor:
    out = torch.empty_like(q)
    if meta.decode_token_idx is not None:
        with prange("attn_decode"):
            out[meta.decode_token_idx] = _decode(q[meta.decode_token_idx], cache, meta)
    if meta.prefill_chunks:
        with prange("attn_prefill"):
            if meta.prefill_backend == "triton":
                from .kernels.triton_prefill import paged_prefill_triton

                paged_prefill_triton(q, out, cache.k, cache.v, meta.prefill_batch, q.shape[-1] ** -0.5,
                                     cache.k_scale, cache.v_scale)
                return out
            for ch in meta.prefill_chunks:
                out[ch.start : ch.start + ch.num_query] = _prefill_chunk(q[ch.start : ch.start + ch.num_query], cache, ch)
    return out


def _decode(qd, cache: LayerCache, meta: AttentionMetadata) -> torch.Tensor:
    """qd: [B, H, D], one query token per decoding sequence."""
    if meta.decode_backend != "torch":
        from .kernels import paged_decode

        return paged_decode(qd, cache.k, cache.v, meta.decode_block_tables, meta.decode_context_lens,
                            meta.decode_max_len, backend=meta.decode_backend, k_scales=cache.k_scale, v_scales=cache.v_scale)
    num_kv_heads, head_dim = cache.k.shape[-2:]
    bt = meta.decode_block_tables
    batch, max_blocks = bt.shape
    length = max_blocks * meta.block_size
    # [B, M, bs, KV, D] -> [B, KV, M*bs, D]
    k, v = cache.gather(bt, qd.dtype)
    k = k.reshape(batch, length, num_kv_heads, head_dim).transpose(1, 2)
    v = v.reshape(batch, length, num_kv_heads, head_dim).transpose(1, 2)
    mask = torch.arange(length, device=qd.device)[None, :] < meta.decode_context_lens[:, None]
    o = F.scaled_dot_product_attention(qd.unsqueeze(2), k, v, attn_mask=mask[:, None, None, :], enable_gqa=True)
    return o.squeeze(2)


def _prefill_chunk(q, cache: LayerCache, ch: PrefillChunk) -> torch.Tensor:
    """q: [num_query, H, D], the chunk's new tokens. Attends to everything cached so far plus itself, causally."""
    num_kv_heads, head_dim = cache.k.shape[-2:]
    qs = q.transpose(0, 1).unsqueeze(0)  # [1, H, Q, D]
    k, v = cache.gather(ch.block_table, q.dtype)
    k = k.reshape(-1, num_kv_heads, head_dim)[: ch.context_len]
    v = v.reshape(-1, num_kv_heads, head_dim)[: ch.context_len]
    k = k.transpose(0, 1).unsqueeze(0)
    v = v.transpose(0, 1).unsqueeze(0)
    if ch.num_query == ch.context_len:
        o = F.scaled_dot_product_attention(qs, k, v, is_causal=True, enable_gqa=True)
    else:
        # Query i sits at absolute position (context_len - num_query + i).
        offset = ch.context_len - ch.num_query
        rows = torch.arange(ch.num_query, device=q.device)[:, None] + offset
        mask = torch.arange(ch.context_len, device=q.device)[None, :] <= rows
        o = F.scaled_dot_product_attention(qs, k, v, attn_mask=mask, enable_gqa=True)
    return o[0].transpose(0, 1)
