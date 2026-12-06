"""Where does an engine step's GPU time go?

Runs the ShareGPT throughput workload, lets it warm up, then profiles a window
of steps with torch.profiler. GPU time is attributed to the named ranges in
model.py and attention.py (linear, attn_decode, attn_prefill, norm, rope, ...);
whatever is left is "other" (embedding, residual adds, sampling, copies).
Also reports how much of each step's wall time the GPU was busy at all.

    PAGED_ENGINE_PROFILE_RANGES=1 python bench/step_profile.py --attn-backend cuda
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import time

os.environ.setdefault("PAGED_ENGINE_PROFILE_RANGES", "1")

import torch  # noqa: E402

from common import load_requests, save  # noqa: E402

RANGES = ["linear", "attn_decode", "attn_prefill", "kv_write", "rope", "norm", "activation", "lm_head"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--attn-backend", default="cuda")
    ap.add_argument("--prefill-backend", default="torch", choices=["torch", "triton"])
    ap.add_argument("--fused-ops", action="store_true")
    ap.add_argument("--cuda-graphs", action="store_true")
    ap.add_argument("--mixed-graphs", action="store_true")
    ap.add_argument("--tensor-cores", action="store_true")
    ap.add_argument("--num-prompts", type=int, default=500)
    ap.add_argument("--skip-steps", type=int, default=200)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from pagedengine import LLMEngine, SamplingParams

    kw = dict(dtype="float16", kv_cache_gb=6.0, max_num_seqs=128, max_num_batched_tokens=2048, max_model_len=2048,
              attn_backend=args.attn_backend, prefill_backend=args.prefill_backend, fused_ops=args.fused_ops,
              cuda_graphs=args.cuda_graphs, mixed_graphs=args.mixed_graphs, decode_tensor_cores=args.tensor_cores)
    engine = LLMEngine(args.model, **kw)
    requests = load_requests(args.model, args.num_prompts, 0)
    engine.generate([p for p, _ in requests[:128]], SamplingParams(max_tokens=4, ignore_eos=True))  # compile / autotune
    for p, n in requests:
        engine.add_request(p, SamplingParams(max_tokens=n, ignore_eos=True))
    for _ in range(args.skip_steps):
        engine.step()

    # 1. Unprofiled window: honest wall time per step.
    engine.step_trace.clear()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(args.steps):
        engine.step()
    torch.cuda.synchronize()
    wall_plain = (time.perf_counter() - t0) / args.steps
    plain_trace = list(engine.step_trace)

    # 2. Profiled window right after it (similar batch mix).
    engine.step_trace.clear()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
        t0 = time.perf_counter()
        for _ in range(args.steps):
            engine.step()
        torch.cuda.synchronize()
        wall_prof = (time.perf_counter() - t0) / args.steps
    steps = args.steps
    CPU, CUDA = torch.autograd.DeviceType.CPU, torch.autograd.DeviceType.CUDA
    evs = list(prof.events())
    # A record_function range shows up twice: the CPU-side event, whose device_time_total is the
    # time of the kernels launched inside it, and a GPU-timeline span of the same name (first kernel
    # start to last kernel end, idle gaps included). Kernels are the CUDA events that are not spans.
    kernel_ms, span_ms = collections.Counter(), collections.Counter()
    for e in evs:
        if e.name in RANGES:
            if e.device_type == CPU:
                kernel_ms[e.name] += e.device_time_total / 1000 / steps
            elif e.device_type == CUDA:
                span_ms[e.name] += e.device_time / 1000 / steps
    kernels = [e for e in evs if e.device_type == CUDA and e.name not in RANGES]
    kernel_total = sum(e.device_time for e in kernels) / 1000 / steps
    kernel_ms["other"] = max(0.0, kernel_total - sum(kernel_ms.values()))
    spans = sorted((e.time_range.start, e.time_range.end) for e in kernels)
    busy, cur_s, cur_e = 0.0, None, None
    for st, en in spans:
        if cur_e is None or st > cur_e:
            if cur_e is not None:
                busy += cur_e - cur_s
            cur_s, cur_e = st, en
        else:
            cur_e = max(cur_e, en)
    if cur_e is not None:
        busy += cur_e - cur_s
    top = collections.Counter()
    for e in kernels:
        top[e.name[:90]] += e.device_time / 1000 / steps
    result = {
        "attn_backend": args.attn_backend, "prefill_backend": args.prefill_backend, "fused_ops": args.fused_ops,
        "cuda_graphs": args.cuda_graphs, "graph_steps": sum(1 for s in plain_trace if s.get("graph")),
        "mixed_graph_steps": sum(1 for s in plain_trace if s.get("graph") == "mixed"), "mixed_graphs": args.mixed_graphs,
        "tensor_cores": args.tensor_cores,
        "steps": steps,
        "wall_ms_per_step": 1000 * wall_plain,
        "wall_ms_per_step_profiled": 1000 * wall_prof,
        "kernel_ms_per_step": kernel_total,
        "gpu_busy_ms_per_step": busy / 1000 / steps,
        "gpu_busy_fraction_of_unprofiled_wall": kernel_total / (1000 * wall_plain),
        "kernels_per_step": len(kernels) / steps,
        "decode_tokens_per_step": sum(s["decode_tokens"] for s in plain_trace) / steps,
        "prefill_tokens_per_step": sum(s["prefill_tokens"] for s in plain_trace) / steps,
        "host_prepare_ms_per_step": 1000 * sum(s["schedule_prepare"] for s in plain_trace) / steps,
        "kernel_ms_per_step_by_range": dict(kernel_ms.most_common()),
        "gpu_span_ms_per_step_by_range": dict(span_ms.most_common()),
        "top_kernels_ms_per_step": dict(top.most_common(15)),
    }
    print(json.dumps({k: v for k, v in result.items() if k != "top_kernels_ms_per_step"}, indent=1))
    for k, v in result["top_kernels_ms_per_step"].items():
        print(f"  {v:7.3f} ms  {k}")
    tag = args.attn_backend + ("_tprefill" if args.prefill_backend == "triton" else "") + ("_fused" if args.fused_ops else "") + ("_tc" if args.tensor_cores else "") + ("_graphs" if args.cuda_graphs else "") + ("_mixed" if args.mixed_graphs else "")
    save(result, args.out or f"results/step_profile_{tag}.json")


if __name__ == "__main__":
    main()
