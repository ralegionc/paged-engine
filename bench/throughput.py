"""Offline throughput: hand every request to the engine at once and time it.

Requests are real ShareGPT prompts. Each one asks for exactly as many output
tokens as the real reply had (``ignore_eos``), so every engine does the same
work and tokens/s are comparable.

Engines:
  ours        this repo
  hf          Hugging Face generate() with static batches (the baseline
              continuous batching is meant to beat: a batch runs until its
              longest request is done)
  vllm        vLLM with CUDA graphs
  vllm-eager  vLLM with CUDA graphs off, to separate graph capture from the rest

    python bench/throughput.py --engine ours --num-prompts 500
"""
from __future__ import annotations

import argparse

import torch

from common import Timer, environment, load_requests, save


def run_ours(args, requests):
    from pagedengine import LLMEngine, SamplingParams

    engine = LLMEngine(
        args.model, dtype=args.dtype, kv_cache_gb=args.kv_cache_gb, max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens, max_model_len=args.max_model_len,
        attn_backend=args.attn_backend, kv_cache_dtype=args.kv_cache_dtype, prefill_backend=args.prefill_backend,
        fused_ops=args.fused_ops, cuda_graphs=args.cuda_graphs, mixed_graphs=args.mixed_graphs,
        decode_tensor_cores=args.tensor_cores,
    )
    # Warm-up: big enough that decode runs both with and without split-K, so any Triton compile
    # and autotune happens here, not in the timed run (scripts/triton_compiles.py measures that cost).
    engine.generate([p for p, _ in requests[:128]], SamplingParams(max_tokens=4, ignore_eos=True))
    engine.step_trace.clear()
    params = [SamplingParams(max_tokens=n, ignore_eos=True) for _, n in requests]
    with Timer() as t:
        outs = engine.generate([p for p, _ in requests], params)
    trace = engine.step_trace
    extra = {
        "num_blocks": engine.block_manager.num_blocks,
        "steps": len(trace),
        "preemptions": sum(s["preempted"] for s in trace),
        "mean_step_ms": 1000 * sum(s["duration"] for s in trace) / len(trace),
        "host_overhead_fraction": sum(s["schedule_prepare"] for s in trace) / sum(s["duration"] for s in trace),
        "mixed_steps_fraction": sum(1 for s in trace if s["prefill_tokens"] and s["decode_tokens"]) / len(trace),
        "graph_steps_fraction": sum(1 for s in trace if s.get("graph")) / len(trace),
        "mixed_graph_steps_fraction": sum(1 for s in trace if s.get("graph") == "mixed") / len(trace),
        "graph_capture_seconds": (engine.graph_runner.capture_seconds if engine.graph_runner else 0.0)
        + (engine.mixed_runner.capture_seconds if engine.mixed_runner else 0.0),
        "num_graphs": (len(engine.graph_runner.graphs) if engine.graph_runner else 0)
        + (len(engine.mixed_runner.graphs) if engine.mixed_runner else 0),
        "step_trace": trace,
    }
    return t.seconds, [len(o.token_ids) for o in outs], extra


def run_hf(args, requests):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, args.dtype)).cuda().eval()

    def run_batch(batch):
        width = max(len(p) for p, _ in batch)
        ids = torch.tensor([[pad] * (width - len(p)) + p for p, _ in batch], device="cuda")
        mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p, _ in batch], device="cuda")
        longest = max(n for _, n in batch)
        model.generate(ids, attention_mask=mask, max_new_tokens=longest, min_new_tokens=longest, do_sample=False,
                       temperature=None, top_p=None, top_k=None, pad_token_id=pad)

    run_batch(requests[:4])  # warm-up
    generated = 0
    with Timer() as t, torch.no_grad():
        for i in range(0, len(requests), args.hf_batch_size):
            batch = requests[i : i + args.hf_batch_size]
            run_batch(batch)
            generated += len(batch) * max(n for _, n in batch)
    useful = [n for _, n in requests]
    return t.seconds, useful, {"batch_size": args.hf_batch_size, "generated_tokens_incl_waste": generated}


def run_vllm(args, requests, eager: bool):
    from vllm import LLM
    from vllm import SamplingParams as VParams
    from vllm.inputs import TokensPrompt

    llm = LLM(
        model=args.model, dtype=args.dtype, gpu_memory_utilization=args.vllm_gpu_util, max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs, max_num_batched_tokens=args.max_num_batched_tokens,
        enforce_eager=eager, enable_prefix_caching=False, seed=0,
    )
    prompts = [TokensPrompt(prompt_token_ids=p) for p, _ in requests]
    params = [VParams(temperature=0, max_tokens=n, ignore_eos=True) for _, n in requests]
    llm.generate(prompts[:8], [VParams(temperature=0, max_tokens=8, ignore_eos=True)] * 8, use_tqdm=False)
    with Timer() as t:
        outs = llm.generate(prompts, params, use_tqdm=False)
    return t.seconds, [len(o.outputs[0].token_ids) for o in outs], {"enforce_eager": eager}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True, choices=["ours", "hf", "vllm", "vllm-eager"])
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--num-prompts", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-num-seqs", type=int, default=128)
    ap.add_argument("--max-num-batched-tokens", type=int, default=2048)
    ap.add_argument("--max-model-len", type=int, default=2048)
    ap.add_argument("--kv-cache-gb", type=float, default=6.0)
    ap.add_argument("--vllm-gpu-util", type=float, default=0.85)
    ap.add_argument("--attn-backend", default="torch", choices=["torch", "triton", "cuda"], help="decode attention (ours)")
    ap.add_argument("--kv-cache-dtype", default="auto", choices=["auto", "int8", "int8-token"])
    ap.add_argument("--prefill-backend", default="torch", choices=["torch", "triton"])
    ap.add_argument("--fused-ops", action="store_true", help="Triton add+RMSNorm and RoPE")
    ap.add_argument("--cuda-graphs", action="store_true", help="replay pure-decode steps from CUDA graphs")
    ap.add_argument("--mixed-graphs", action="store_true", help="also piecewise graphs for steps with prefill")
    ap.add_argument("--tensor-cores", action="store_true", help="tensor-core decode kernel (fp16, G <= 8)")
    ap.add_argument("--hf-batch-size", type=int, default=32)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    requests = load_requests(args.model, args.num_prompts, args.seed)
    if args.engine == "ours":
        seconds, out_lens, extra = run_ours(args, requests)
    elif args.engine == "hf":
        seconds, out_lens, extra = run_hf(args, requests)
    else:
        seconds, out_lens, extra = run_vllm(args, requests, eager=args.engine == "vllm-eager")

    expected = [n for _, n in requests]
    if out_lens != expected:
        raise RuntimeError("engine did not produce the requested number of tokens")
    prompt_tokens = sum(len(p) for p, _ in requests)
    output_tokens = sum(out_lens)
    result = {
        "engine": args.engine, "model": args.model, "dtype": args.dtype, "num_requests": len(requests),
        "prompt_tokens": prompt_tokens, "output_tokens": output_tokens, "seconds": seconds,
        "requests_per_s": len(requests) / seconds, "output_tokens_per_s": output_tokens / seconds,
        "total_tokens_per_s": (prompt_tokens + output_tokens) / seconds,
        "config": {k: v for k, v in vars(args).items() if k != "out"}, "env": environment(), **extra,
    }
    if args.engine == "ours":
        result["engine"] = ("ours" if args.attn_backend == "torch" else f"ours-{args.attn_backend}") +             ("-tprefill" if args.prefill_backend == "triton" else "") + ("-fused" if args.fused_ops else "") + ("-int8" if args.kv_cache_dtype == "int8" else "") + ("-int8tok" if args.kv_cache_dtype == "int8-token" else "") + ("-tc" if args.tensor_cores else "") + ("-graphs" if args.cuda_graphs else "") + ("-mixed" if args.mixed_graphs else "")
    print(f"{result['engine']}: {len(requests)} requests in {seconds:.1f}s | "
          f"{result['requests_per_s']:.2f} req/s | {result['output_tokens_per_s']:.0f} output tok/s")
    tag = result["engine"]
    save(result, args.out or f"results/throughput_{tag}.json")


if __name__ == "__main__":
    main()
