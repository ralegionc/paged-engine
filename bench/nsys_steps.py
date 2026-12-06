"""A few engine steps for Nsight Systems (or, without nsys, the PyTorch profiler).

Runs the ShareGPT workload of bench/step_profile.py, lets it warm up, then marks
`--steps` steps with NVTX ranges ("step 7 decode" / "step 8 mixed") between
cudaProfilerStart and cudaProfilerStop, so nsys records only those:

    nsys profile -t cuda,nvtx --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi \
        --capture-range-end=stop -o results/nsys_eager python bench/nsys_steps.py --fused-ops
    python bench/plot_timeline.py results/nsys_eager.nsys-rep results/nsys_graphs.nsys-rep

`--kineto out.json` records the same window with torch.profiler instead (a Chrome trace,
which plot_timeline.py also reads).
"""
from __future__ import annotations

import argparse

import torch

from common import load_requests  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--fused-ops", action="store_true")
    ap.add_argument("--cuda-graphs", action="store_true")
    ap.add_argument("--mixed-graphs", action="store_true")
    ap.add_argument("--tensor-cores", action="store_true")
    ap.add_argument("--num-prompts", type=int, default=500)
    ap.add_argument("--skip-steps", type=int, default=200)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--kineto", default=None, help="write a torch.profiler Chrome trace here instead")
    ap.add_argument("--steps-out", default=None, help="JSON list of what each marked step was")
    args = ap.parse_args()

    from pagedengine import LLMEngine, SamplingParams

    engine = LLMEngine(args.model, dtype="float16", kv_cache_gb=6.0, max_num_seqs=128, max_num_batched_tokens=2048,
                       max_model_len=2048, attn_backend="cuda", fused_ops=args.fused_ops, cuda_graphs=args.cuda_graphs,
                       mixed_graphs=args.mixed_graphs, decode_tensor_cores=args.tensor_cores)
    requests = load_requests(args.model, args.num_prompts, 0)
    engine.generate([p for p, _ in requests[:128]], SamplingParams(max_tokens=4, ignore_eos=True))
    for p, n in requests:
        engine.add_request(p, SamplingParams(max_tokens=n, ignore_eos=True))
    for _ in range(args.skip_steps):
        engine.step()
    torch.cuda.synchronize()

    steps = []

    def window():
        for i in range(args.steps):
            torch.cuda.nvtx.range_push(f"step {i}")
            with torch.profiler.record_function(f"step {i}"):
                engine.step()
            torch.cuda.nvtx.range_pop()
            t = engine.step_trace[-1]
            kind = "decode" if t["prefill_tokens"] == 0 else "mixed"
            steps.append({"step": i, "kind": kind, "num_seqs": t["num_seqs"], "graph": t["graph"],
                          "prefill_tokens": t["prefill_tokens"], "ms": t["duration"] * 1e3})
            print(f"step {i}: {kind}, {t['num_seqs']} seqs, graph={t['graph']}, {t['duration'] * 1e3:.1f} ms")
        torch.cuda.synchronize()

    if args.kineto:
        from torch.profiler import ProfilerActivity, profile

        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            window()
        prof.export_chrome_trace(args.kineto)
    else:
        torch.cuda.profiler.start()
        window()
        torch.cuda.profiler.stop()
    if args.steps_out:
        import json

        with open(args.steps_out, "w") as f:
            json.dump({"config": vars(args), "steps": steps}, f, indent=1)


if __name__ == "__main__":
    main()
