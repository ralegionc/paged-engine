"""Qwen2 / Llama decoder written against a paged KV cache, plus weight loading.

Numerics deliberately follow the Hugging Face reference (RMSNorm in fp32,
RoPE tables computed in fp32 then cast, rotate-half layout) so greedy outputs
can be compared token for token.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from .attention import AttentionMetadata, LayerCache, paged_attention, write_kv
from .config import ModelConfig
from .profiling import prange


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, theta: float, max_positions: int, device: torch.device) -> None:
        super().__init__()
        exponent = torch.arange(0, head_dim, 2, dtype=torch.int64, device=device).float() / head_dim
        inv_freq = 1.0 / (theta**exponent)
        t = torch.arange(max_positions, device=device).float()
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos", emb.cos(), persistent=False)
        self.register_buffer("sin", emb.sin(), persistent=False)

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)

    def forward(self, q: torch.Tensor, k: torch.Tensor, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cos = self.cos[positions].to(q.dtype).unsqueeze(1)  # [T, 1, D]
        sin = self.sin[positions].to(q.dtype).unsqueeze(1)
        return q * cos + self._rotate_half(q) * sin, k * cos + self._rotate_half(k) * sin


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.num_heads, self.num_kv_heads, self.head_dim = cfg.num_heads, cfg.num_kv_heads, cfg.head_dim
        self.q_size = cfg.num_heads * cfg.head_dim
        self.kv_size = cfg.num_kv_heads * cfg.head_dim
        self.qkv_proj = nn.Linear(cfg.hidden_size, self.q_size + 2 * self.kv_size, bias=cfg.qkv_bias)
        self.o_proj = nn.Linear(self.q_size, cfg.hidden_size, bias=cfg.o_bias)

    def forward(self, x, positions, rope, kv_cache: LayerCache, meta: AttentionMetadata, fused: bool = False) -> torch.Tensor:
        q = self.pre(x, positions, rope, kv_cache, meta, fused)
        return self.post(paged_attention(q, kv_cache, meta))

    def post(self, o: torch.Tensor) -> torch.Tensor:
        with prange("linear"):
            return self.o_proj(o.reshape(o.shape[0], self.q_size))

    def pre(self, x, positions, rope, kv_cache: LayerCache, meta: AttentionMetadata, fused: bool = False) -> torch.Tensor:
        """Projections, RoPE and the cache write: everything before attention. Returns q [n, H, D]."""
        n = x.shape[0]
        with prange("linear"):
            qkv = self.qkv_proj(x)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q = q.view(n, self.num_heads, self.head_dim)
        k = k.view(n, self.num_kv_heads, self.head_dim)
        v = v.view(n, self.num_kv_heads, self.head_dim)
        with prange("rope"):
            if fused:
                from .kernels.triton_fused import rope_inplace

                q, k = rope_inplace(q, k, rope.cos, rope.sin, positions)
            else:
                q, k = rope(q, k, positions)
        with prange("kv_write"):
            write_kv(k, v, kv_cache, meta.slot_mapping, meta)
        return q


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.intermediate = cfg.intermediate_size
        self.gate_up_proj = nn.Linear(cfg.hidden_size, 2 * cfg.intermediate_size, bias=cfg.mlp_bias)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=cfg.mlp_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with prange("linear"):
            gu = self.gate_up_proj(x)
        gate, up = gu.split(self.intermediate, dim=-1)
        with prange("activation"):
            h = F.silu(gate) * up
        with prange("linear"):
            return self.down_proj(h)


class DecoderLayer(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = Attention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = MLP(cfg)

    def forward(self, x, positions, rope, kv_cache, meta) -> torch.Tensor:
        with prange("norm"):
            h = self.input_layernorm(x)
        x = x + self.self_attn(h, positions, rope, kv_cache, meta)
        with prange("norm"):
            h = self.post_attention_layernorm(x)
        return x + self.mlp(h)


class CausalLM(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.config = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(DecoderLayer(cfg) for _ in range(cfg.num_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.lm_head = None if cfg.tie_word_embeddings else nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.rope: RotaryEmbedding | None = None  # attached after weights are loaded
        self.fused = False  # Triton add+RMSNorm and RoPE instead of eager elementwise ops (EngineConfig.fused_ops)

    def forward(self, input_ids, positions, kv_caches, meta: AttentionMetadata) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        if self.fused:
            return self._forward_fused(x, positions, kv_caches, meta)
        for layer, kv_cache in zip(self.layers, kv_caches):
            x = layer(x, positions, self.rope, kv_cache, meta)
        return self.norm(x)

    def _forward_fused(self, x, positions, kv_caches, meta):
        """Same math as forward(), but the residual stream is carried separately so every
        "add the sublayer output, then normalise" is one kernel (vLLM's fused_add_rms_norm)."""
        from .kernels.triton_fused import add_rmsnorm

        eps = self.norm.eps
        with prange("norm"):
            res, h = add_rmsnorm(x, None, self.layers[0].input_layernorm.weight, eps)
        n = len(self.layers)
        for i, (layer, kv_cache) in enumerate(zip(self.layers, kv_caches)):
            a = layer.self_attn(h, positions, self.rope, kv_cache, meta, fused=True)
            with prange("norm"):
                res, h = add_rmsnorm(res, a, layer.post_attention_layernorm.weight, eps)
            m = layer.mlp(h)
            nxt = self.layers[i + 1].input_layernorm.weight if i + 1 < n else self.norm.weight
            with prange("norm"):
                res, h = add_rmsnorm(res, m, nxt, eps)
        return h

    def compute_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        weight = self.embed_tokens.weight if self.lm_head is None else self.lm_head.weight
        with prange("lm_head"):
            return F.linear(hidden, weight).float()


def _hf_to_local(state: dict[str, torch.Tensor], cfg: ModelConfig) -> dict[str, torch.Tensor]:
    """Rename HF checkpoint keys and fuse q/k/v and gate/up projections."""
    out: dict[str, torch.Tensor] = {
        "embed_tokens.weight": state["model.embed_tokens.weight"],
        "norm.weight": state["model.norm.weight"],
    }
    if not cfg.tie_word_embeddings:
        out["lm_head.weight"] = state["lm_head.weight"]
    for i in range(cfg.num_layers):
        src, dst = f"model.layers.{i}.", f"layers.{i}."
        out[dst + "input_layernorm.weight"] = state[src + "input_layernorm.weight"]
        out[dst + "post_attention_layernorm.weight"] = state[src + "post_attention_layernorm.weight"]
        attn = src + "self_attn."
        out[dst + "self_attn.qkv_proj.weight"] = torch.cat([state[attn + f"{p}_proj.weight"] for p in "qkv"])
        if cfg.qkv_bias:
            out[dst + "self_attn.qkv_proj.bias"] = torch.cat([state[attn + f"{p}_proj.bias"] for p in "qkv"])
        out[dst + "self_attn.o_proj.weight"] = state[attn + "o_proj.weight"]
        if cfg.o_bias:
            out[dst + "self_attn.o_proj.bias"] = state[attn + "o_proj.bias"]
        mlp = src + "mlp."
        out[dst + "mlp.gate_up_proj.weight"] = torch.cat([state[mlp + "gate_proj.weight"], state[mlp + "up_proj.weight"]])
        out[dst + "mlp.down_proj.weight"] = state[mlp + "down_proj.weight"]
        if cfg.mlp_bias:
            out[dst + "mlp.gate_up_proj.bias"] = torch.cat([state[mlp + "gate_proj.bias"], state[mlp + "up_proj.bias"]])
            out[dst + "mlp.down_proj.bias"] = state[mlp + "down_proj.bias"]
    return out


def load_model(path: Path, cfg: ModelConfig, device: torch.device, dtype: torch.dtype, max_positions: int) -> CausalLM:
    with torch.device("meta"):
        model = CausalLM(cfg)
    model = model.to_empty(device=device).to(dtype)

    state: dict[str, torch.Tensor] = {}
    files = sorted(Path(path).glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no .safetensors files in {path}")
    for f in files:
        with safe_open(str(f), framework="pt") as fh:
            for key in fh.keys():
                state[key] = fh.get_tensor(key)

    weights = _hf_to_local(state, cfg)
    params = dict(model.named_parameters())
    missing = set(params) - set(weights)
    if missing:
        raise KeyError(f"checkpoint is missing {sorted(missing)[:5]}")
    with torch.no_grad():
        for name, tensor in weights.items():
            params[name].copy_(tensor.to(dtype))
    model.rope = RotaryEmbedding(cfg.head_dim, cfg.rope_theta, max_positions, device)
    return model.eval()
