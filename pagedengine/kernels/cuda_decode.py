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
                      k_scales=None, v_scales=None, fused_merge=True):
    """int8 caches need k_scales / v_scales ([num_blocks, block_size, KV] fp16). fused_merge=False uses a
    second kernel to combine splits instead of the last-block-done merge (kept for benchmarking)."""
    return _load().paged_decode(q, k_cache, v_cache, block_tables, context_lens, int(max_context_len), float(scale),
                                int(num_splits), k_scales, v_scales, bool(fused_merge))


_OCC: dict = {}


def blocks_per_sm(q, k_cache) -> int:
    """Thread blocks of the kernel instantiation used for these tensors that fit on one SM."""
    key = (q.device.index, q.dtype, k_cache.dtype, q.shape[-1], q.shape[1] // k_cache.shape[2])
    if key not in _OCC:
        _OCC[key] = int(_load().blocks_per_sm(q, k_cache))
    return _OCC[key]
