"""JIT-builds csrc/paged_decode.cu on first use (about a minute) and caches it."""
from __future__ import annotations

import os
from pathlib import Path

import torch

_EXT = None


def _load():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load

        src = Path(__file__).parent / "csrc" / "paged_decode.cu"
        build = os.environ.get("PAGED_ENGINE_BUILD_DIR")
        if build:
            Path(build).mkdir(parents=True, exist_ok=True)
        major, minor = torch.cuda.get_device_capability()
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", f"{major}.{minor}")
        _EXT = load(
            name="paged_decode_ext",
            sources=[str(src)],
            # PAGED_ENGINE_VERBOSE_BUILD=1 prints ptxas register and spill counts per instantiation.
            extra_cuda_cflags=["-O3", "--use_fast_math", "-lineinfo"]
            + (["-Xptxas=-v"] if os.environ.get("PAGED_ENGINE_VERBOSE_BUILD") else []),
            build_directory=build,
            verbose=bool(os.environ.get("PAGED_ENGINE_VERBOSE_BUILD")),
        )
    return _EXT


def paged_decode_cuda(q, k_cache, v_cache, block_tables, context_lens, max_context_len, scale, num_splits=1,
                      k_scales=None, v_scales=None, fused_merge=False, k_tail=None, tail_idx=None, tensor_cores=False):
    """int8 caches need k_scales / v_scales: per token ([num_blocks, block_size, KV] fp16 each) or, with k_tail and
    tail_idx, per-channel K ([num_blocks, KV, D]). fused_merge=True merges splits in the last block to finish instead
    of a second kernel. tensor_cores=True uses the mma.sync kernel where it applies (fp16, G <= 8)."""
    return _load().paged_decode(q, k_cache, v_cache, block_tables, context_lens, int(max_context_len), float(scale),
                                int(num_splits), k_scales, v_scales, bool(fused_merge), k_tail, tail_idx,
                                bool(tensor_cores))


_OCC: dict = {}


def blocks_per_sm(q, k_cache, channel_k: bool = False, tensor_cores: bool = False) -> int:
    """Thread blocks of the kernel instantiation used for these tensors that fit on one SM."""
    key = (q.device.index, q.dtype, k_cache.dtype, q.shape[-1], q.shape[1] // k_cache.shape[2], channel_k, tensor_cores)
    if key not in _OCC:
        _OCC[key] = int(_load().blocks_per_sm(q, k_cache, bool(channel_k), bool(tensor_cores)))
    return _OCC[key]


def uses_tensor_cores(q, k_cache) -> bool:
    return bool(_load().uses_tensor_cores(q, k_cache))


def kv_write_int8(k, v, slots, tail_slots, flush, cache) -> None:
    """Per-channel int8 write of one layer's new K/V rows (see csrc/paged_decode.cu, kv_write_int8)."""
    _load().kv_write_int8(k, v, slots, tail_slots, flush, cache.k, cache.v, cache.k_scale, cache.v_scale, cache.k_tail)
