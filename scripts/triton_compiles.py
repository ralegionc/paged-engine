"""Count Triton compilations and autotuning runs during a real engine workload.

The kernel benchmark calls each shape hundreds of times, so compile and
autotune cost disappears there. The engine changes batch size and longest
context every step; if either reaches a constexpr or the autotune key, every
new value pays a compile (and, for the autotuner, a sweep over all configs).

    python scripts/triton_compiles.py --num-prompts 200
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))

import triton  # noqa: E402

COMPILES = collections.Counter()


def _hook(*args, **kwargs):
    fn = kwargs.get("fn")
    name = getattr(getattr(fn, "fn", fn), "__name__", None) or getattr(fn, "name", "?")
    COMPILES[str(name)] += 1
    return False  # do not skip the compile


def install_hook():
    knobs = getattr(triton, "knobs", None)
    if knobs is not None and hasattr(knobs.runtime, "jit_cache_hook"):
        knobs.runtime.jit_cache_hook = _hook
        return "triton.knobs.runtime.jit_cache_hook"
    from triton.runtime.jit import JITFunction

    JITFunction.cache_hook = _hook
    return "JITFunction.cache_hook"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--num-prompts", type=int, default=200)
    ap.add_argument("--legacy", action="store_true", help="measure the first kernel (constexpr split count)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    how = install_hook()
    from common import load_requests
    from pagedengine import LLMEngine, SamplingParams
    from pagedengine.kernels import triton_decode

    if args.legacy:  # swap in the first version before anything compiles
        import importlib.util

        spec = importlib.util.spec_from_file_location("triton_decode_v1", ROOT / "bench" / "legacy" / "triton_decode_v1.py")
        legacy = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(legacy)
        triton_decode = legacy
        import pagedengine.kernels.triton_decode as live

        live.paged_decode_triton = legacy.paged_decode_triton

    engine = LLMEngine(args.model, dtype="float16", kv_cache_gb=6.0, max_num_seqs=128, max_num_batched_tokens=2048,
                       max_model_len=2048, attn_backend="triton")
    requests = load_requests(args.model, args.num_prompts, 0)
    for p, n in requests:
        engine.add_request(p, SamplingParams(max_tokens=n, ignore_eos=True))
    splits = collections.Counter()
    orig = triton_decode.paged_decode_triton

    def spy(*a, **kw):
        splits[kw.get("num_splits", a[7] if len(a) > 7 else 1)] += 1
        return orig(*a, **kw)

    import pagedengine.kernels.triton_decode as live

    live.paged_decode_triton = spy
    t0 = time.perf_counter()
    step_times = []
    while engine.has_unfinished_requests():
        s = time.perf_counter()
        engine.step()
        step_times.append(time.perf_counter() - s)
    total = time.perf_counter() - t0
    tuner = getattr(triton_decode, "_decode_kernel", None)
    result = {
        "kernel": "first version (constexpr splits)" if args.legacy else "current", "hook": how, "steps": len(step_times), "seconds": total,
        "compiles": dict(COMPILES), "autotune_runs": len(getattr(tuner, "cache", {}) or {}),
        "distinct_num_splits": len(splits), "num_splits_calls": dict(sorted(splits.items())),
        "first_half_ms_per_step": 1000 * sum(step_times[: len(step_times) // 2]) / (len(step_times) // 2),
        "second_half_ms_per_step": 1000 * sum(step_times[len(step_times) // 2 :]) / (len(step_times) - len(step_times) // 2),
    }
    print(json.dumps(result, indent=1))
    out = Path(args.out or f"results/triton_compiles_{'legacy' if args.legacy else 'current'}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
