"""Online latency: requests arrive as a Poisson process and the engine loop serves them.

Both engines are driven the same way, from one Python loop: admit every
request whose arrival time has passed, run one engine step, repeat. This is
what a server's engine thread does, without HTTP in the way. Time to first
token (TTFT) is measured from a request's arrival, so it includes queueing.

    python bench/serving.py --engine ours --rate 4
    python bench/serving.py --engine vllm --rate 4
"""
from __future__ import annotations

import argparse
import random
import time

from common import environment, load_requests, percentiles, save


class OursAdapter:
    def __init__(self, args):
        from pagedengine import LLMEngine, SamplingParams

        self.SamplingParams = SamplingParams
        self.engine = LLMEngine(
            args.model, dtype=args.dtype, kv_cache_gb=args.kv_cache_gb, max_num_seqs=args.max_num_seqs,
            max_num_batched_tokens=args.max_num_batched_tokens, max_model_len=args.max_model_len,
            attn_backend=args.attn_backend,
        )
        self.engine.generate([[1, 2, 3, 4]] * 4, SamplingParams(max_tokens=8, ignore_eos=True))
        self.seqs = {}

    def add(self, rid, prompt, n, arrival):
        self.seqs[rid] = self.engine.add_request(prompt, self.SamplingParams(max_tokens=n, ignore_eos=True), rid, arrival)

    def busy(self):
        return self.engine.has_unfinished_requests()

    def step(self, record):
        self.engine.step()

    def finalize(self, record):
        for rid, seq in self.seqs.items():
            record[rid]["token_times"] = seq.token_times


class VllmAdapter:
    def __init__(self, args):
        from vllm import EngineArgs, LLMEngine
        from vllm import SamplingParams as VParams
        from vllm.inputs import TokensPrompt

        self.VParams, self.TokensPrompt = VParams, TokensPrompt
        self.engine = LLMEngine.from_engine_args(EngineArgs(
            model=args.model, dtype=args.dtype, gpu_memory_utilization=args.vllm_gpu_util,
            max_model_len=args.max_model_len, max_num_seqs=args.max_num_seqs,
            max_num_batched_tokens=args.max_num_batched_tokens, enable_prefix_caching=False,
            enforce_eager=args.engine == "vllm-eager", seed=0,
        ))
        self.engine.add_request("warmup", TokensPrompt(prompt_token_ids=[1, 2, 3, 4]), VParams(max_tokens=8, ignore_eos=True))
        while self.engine.has_unfinished_requests():
            self.engine.step()
        self.seen = {}

    def add(self, rid, prompt, n, arrival):
        self.engine.add_request(rid, self.TokensPrompt(prompt_token_ids=prompt), self.VParams(temperature=0, max_tokens=n, ignore_eos=True))
        self.seen[rid] = 0

    def busy(self):
        return self.engine.has_unfinished_requests()

    def step(self, record):
        outs = self.engine.step()
        now = time.perf_counter()
        for o in outs:
            n = len(o.outputs[0].token_ids)
            new = n - self.seen[o.request_id]
            record[o.request_id]["token_times"].extend([now] * new)
            self.seen[o.request_id] = n

    def finalize(self, record):
        pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True, choices=["ours", "vllm", "vllm-eager"])
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--rate", type=float, required=True, help="mean requests per second")
    ap.add_argument("--num-prompts", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-num-seqs", type=int, default=128)
    ap.add_argument("--max-num-batched-tokens", type=int, default=2048)
    ap.add_argument("--max-model-len", type=int, default=2048)
    ap.add_argument("--kv-cache-gb", type=float, default=6.0)
    ap.add_argument("--vllm-gpu-util", type=float, default=0.85)
    ap.add_argument("--attn-backend", default="torch", choices=["torch", "triton", "cuda"], help="decode attention (ours)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    requests = load_requests(args.model, args.num_prompts, args.seed)
    rng = random.Random(args.seed)
    offsets, t = [], 0.0
    for _ in requests:
        t += rng.expovariate(args.rate)
        offsets.append(t)

    adapter = OursAdapter(args) if args.engine == "ours" else VllmAdapter(args)
    record = {str(i): {"arrival": None, "token_times": [], "output_len": n} for i, (_, n) in enumerate(requests)}

    start = time.perf_counter()
    i = 0
    while i < len(requests) or adapter.busy():
        now = time.perf_counter()
        while i < len(requests) and start + offsets[i] <= now:
            rid = str(i)
            record[rid]["arrival"] = start + offsets[i]
            adapter.add(rid, requests[i][0], requests[i][1], start + offsets[i])
            i += 1
        if adapter.busy():
            adapter.step(record)
        elif i < len(requests):
            time.sleep(max(0.0, start + offsets[i] - time.perf_counter()))
    elapsed = time.perf_counter() - start
    adapter.finalize(record)

    ttft, tpot, e2e = [], [], []
    for r in record.values():
        times = r["token_times"]
        ttft.append(times[0] - r["arrival"])
        e2e.append(times[-1] - r["arrival"])
        if len(times) > 1:
            tpot.append((times[-1] - times[0]) / (len(times) - 1))
    output_tokens = sum(len(r["token_times"]) for r in record.values())
    result = {
        "engine": args.engine, "rate": args.rate, "num_requests": len(requests), "seconds": elapsed,
        "output_tokens_per_s": output_tokens / elapsed, "ttft_s": percentiles(ttft), "tpot_s": percentiles(tpot),
        "e2e_s": percentiles(e2e), "config": {k: v for k, v in vars(args).items() if k != "out"}, "env": environment(),
    }
    print(f"{args.engine} @ {args.rate} req/s: TTFT p50 {result['ttft_s']['p50']*1000:.0f} ms, "
          f"p99 {result['ttft_s']['p99']*1000:.0f} ms | TPOT p50 {result['tpot_s']['p50']*1000:.1f} ms")
    if args.engine == "ours" and args.attn_backend != "torch":
        result["engine"] = f"ours-{args.attn_backend}"
    save(result, args.out or f"results/serving_{result['engine']}_rate{args.rate:g}.json")


if __name__ == "__main__":
    main()
