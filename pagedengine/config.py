"""Model and engine configuration."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch

SUPPORTED_MODEL_TYPES = ("qwen2", "llama")


@dataclass(frozen=True)
class ModelConfig:
    """The subset of a Hugging Face config.json this engine needs."""

    model_type: str
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    qkv_bias: bool
    o_bias: bool
    mlp_bias: bool
    tie_word_embeddings: bool
    max_position_embeddings: int
    eos_token_ids: tuple[int, ...]

    @classmethod
    def from_pretrained(cls, path: str | Path) -> "ModelConfig":
        path = Path(path)
        cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
        model_type = cfg["model_type"]
        if model_type not in SUPPORTED_MODEL_TYPES:
            raise ValueError(f"model_type {model_type!r} not supported; expected one of {SUPPORTED_MODEL_TYPES}")
        if model_type == "qwen2" and cfg.get("use_sliding_window"):
            raise NotImplementedError("sliding-window attention is not implemented")

        # transformers <5 writes rope_theta/rope_scaling; >=5 writes rope_parameters.
        rope = cfg.get("rope_parameters") or cfg.get("rope_scaling") or {}
        rope_type = rope.get("rope_type", rope.get("type", "default"))
        if rope_type != "default":
            raise NotImplementedError(f"rope type {rope_type!r} is not implemented")
        rope_theta = float(cfg.get("rope_theta") or rope.get("rope_theta") or 10000.0)

        eos: set[int] = set()
        sources = [cfg.get("eos_token_id")]
        gen_path = path / "generation_config.json"
        if gen_path.exists():
            sources.append(json.loads(gen_path.read_text(encoding="utf-8")).get("eos_token_id"))
        for src in sources:
            if src is None:
                continue
            eos.update(src if isinstance(src, list) else [src])

        attention_bias = bool(cfg.get("attention_bias", False))
        num_heads = cfg["num_attention_heads"]
        return cls(
            model_type=model_type,
            vocab_size=cfg["vocab_size"],
            hidden_size=cfg["hidden_size"],
            intermediate_size=cfg["intermediate_size"],
            num_layers=cfg["num_hidden_layers"],
            num_heads=num_heads,
            num_kv_heads=cfg.get("num_key_value_heads") or num_heads,
            head_dim=cfg.get("head_dim") or cfg["hidden_size"] // num_heads,
            rms_norm_eps=cfg["rms_norm_eps"],
            rope_theta=rope_theta,
            # Qwen2 always has q/k/v bias and never an o_proj bias.
            qkv_bias=True if model_type == "qwen2" else attention_bias,
            o_bias=False if model_type == "qwen2" else attention_bias,
            mlp_bias=bool(cfg.get("mlp_bias", False)),
            tie_word_embeddings=bool(cfg.get("tie_word_embeddings", False)),
            max_position_embeddings=cfg["max_position_embeddings"],
            eos_token_ids=tuple(sorted(eos)),
        )


@dataclass
class EngineConfig:
    """Knobs for the scheduler and the paged KV cache.

    Either give ``num_blocks`` directly or let it be derived from ``kv_cache_gb``.
    """

    block_size: int = 16
    num_blocks: int | None = None
    kv_cache_gb: float = 1.0
    max_num_seqs: int = 128
    max_num_batched_tokens: int = 2048
    max_model_len: int = 4096
    enable_chunked_prefill: bool = True
    watermark: float = 0.01
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    dtype: str = "auto"
    seed: int = 0
    attn_backend: str = "torch"  # decode attention: torch (gather + SDPA), triton, cuda
    prefill_backend: str = "torch"  # prefill attention: torch (gather + SDPA per chunk) or triton (fused, one launch)
    fused_ops: bool = False  # Triton residual-add + RMSNorm and RoPE kernels (fewer launches; CUDA only)
    # auto (the model dtype); int8 (per-channel K scales per block, unfinished blocks kept unquantised, V per token);
    # int8-token (per-(token, head) scales for K and V, the first int8 layout, kept for comparison)
    kv_cache_dtype: str = "auto"
    cuda_graphs: bool = False  # replay pure-decode steps from captured CUDA graphs (cuda backend only)
    mixed_graphs: bool = False  # also capture steps with prefill tokens, everything but attention (needs fused_ops)
    decode_tensor_cores: bool = False  # cuda backend: tensor-core (mma.sync) decode kernel for fp16, G <= 8

    def torch_dtype(self) -> torch.dtype:
        if self.dtype != "auto":
            return getattr(torch, self.dtype)
        if self.device.startswith("cuda"):
            # is_bf16_supported() is True on Turing (T4) through emulation, which is slow there.
            major, _ = torch.cuda.get_device_capability(torch.device(self.device))
            return torch.bfloat16 if major >= 8 else torch.float16
        return torch.float32

    def validate(self, model: ModelConfig) -> None:
        if self.attn_backend not in ("torch", "triton", "cuda"):
            raise ValueError(f"attn_backend must be torch, triton or cuda, not {self.attn_backend!r}")
        if self.prefill_backend not in ("torch", "triton"):
            raise ValueError(f"prefill_backend must be torch or triton, not {self.prefill_backend!r}")
        if self.kv_cache_dtype not in ("auto", "int8", "int8-token"):
            raise ValueError(f"kv_cache_dtype must be auto, int8 or int8-token, not {self.kv_cache_dtype!r}")
        if self.kv_cache_dtype == "int8" and self.prefill_backend == "triton":
            raise ValueError("the Triton prefill kernel reads per-token int8 only; use prefill_backend torch")
        if self.mixed_graphs and not (self.cuda_graphs and self.fused_ops and self.kv_cache_dtype == "auto"):
            raise ValueError("mixed_graphs needs cuda_graphs and fused_ops, with an fp16/fp32 cache")
        if self.decode_tensor_cores and self.attn_backend != "cuda":
            raise ValueError("decode_tensor_cores needs attn_backend='cuda'")
        if self.cuda_graphs and (self.attn_backend != "cuda" or not self.device.startswith("cuda")):
            raise ValueError("cuda_graphs needs attn_backend='cuda' on a CUDA device")
        if self.kv_cache_dtype != "auto" and self.attn_backend == "triton":
            raise ValueError("the Triton decode kernel does not read int8 caches; use attn_backend torch or cuda")
        if self.max_model_len > model.max_position_embeddings:
            raise ValueError(
                f"max_model_len {self.max_model_len} exceeds the model's "
                f"max_position_embeddings {model.max_position_embeddings}"
            )
        if not self.enable_chunked_prefill and self.max_num_batched_tokens < self.max_model_len:
            raise ValueError("without chunked prefill, max_num_batched_tokens must be >= max_model_len")
        if self.max_num_batched_tokens < self.max_num_seqs:
            raise ValueError("max_num_batched_tokens must be >= max_num_seqs so every running sequence can decode")
