"""Greedy outputs of the engine vs Hugging Face, on a real model and real prompts.

The reference runs one prompt at a time (no padding). The engine gets every
prompt at once under several scheduler settings, so batching, chunked prefill
and preemption all have to leave the tokens unchanged.

A mismatch is not automatically a bug in reduced precision: two candidate
tokens can be tied to within rounding error. For each first divergence the
script reports the reference's top-1/top-2 logit gap at that position, so a
near-tie can be told apart from a real error.

    python scripts/check_hf_equality.py --model Qwen/Qwen2.5-0.5B-Instruct --dtype float32
    python scripts/check_hf_equality.py --device cuda --dtype float16 --num-prompts 64
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pagedengine import LLMEngine, SamplingParams  # noqa: E402
from prompts import arc_prompts, pile_prompts  # noqa: E402

CONFIGS = {
    "roomy": dict(max_num_batched_tokens=4096, max_num_seqs=64),
    "chunked": dict(max_num_batched_tokens=64, max_num_seqs=16),
    "preempt": dict(max_num_batched_tokens=512, max_num_seqs=32, num_blocks=64, watermark=0.0),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--num-prompts", type=int, default=16, help="half ARC, half Pile")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0 = torch default)")
    ap.add_argument("--attn-backend", default="torch", choices=["torch", "triton", "cuda"])
    ap.add_argument("--kv-cache-dtype", default="auto", choices=["auto", "int8", "int8-token"])
    ap.add_argument("--prefill-backend", default="torch", choices=["torch", "triton"])
    ap.add_argument("--fused-ops", action="store_true")
    ap.add_argument("--cuda-graphs", action="store_true")
    ap.add_argument("--mixed-graphs", action="store_true")
    ap.add_argument("--tensor-cores", action="store_true")
    ap.add_argument("--out", default="results/equality.json")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    from pagedengine import ModelConfig
    from pagedengine.engine import resolve_model_path

    path = resolve_model_path(args.model)
    dtype = getattr(torch, args.dtype)
    tok = AutoTokenizer.from_pretrained(path)
    eos = ModelConfig.from_pretrained(path).eos_token_ids

    half = args.num_prompts // 2
    prompts = arc_prompts(tok, half) + pile_prompts(tok, args.num_prompts - half)
    print(f"{len(prompts)} prompts, lengths {min(map(len, prompts))}-{max(map(len, prompts))} tokens")

    hf = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(args.device).eval()
    t = time.perf_counter()
    reference = []
    with torch.no_grad():
        for p in prompts:
            ids = torch.tensor([p], device=args.device)
            out = hf.generate(
                ids, attention_mask=torch.ones_like(ids), max_new_tokens=args.max_new_tokens, do_sample=False,
                temperature=None, top_p=None, top_k=None, repetition_penalty=1.0,
                eos_token_id=sorted(eos), pad_token_id=sorted(eos)[0],
            )
            reference.append(out[0, len(p):].tolist())
    print(f"HF reference: {time.perf_counter() - t:.1f}s")

    def gap_at(prompt: list[int], prefix: list[int]) -> float:
        with torch.no_grad():
            logits = hf(torch.tensor([prompt + prefix], device=args.device)).logits[0, -1].float()
        top2 = logits.topk(2).values
        return float(top2[0] - top2[1])

    report = {"model": args.model, "device": args.device, "dtype": args.dtype, "attn_backend": args.attn_backend,
              "kv_cache_dtype": args.kv_cache_dtype, "prefill_backend": args.prefill_backend,
              "fused_ops": args.fused_ops, "cuda_graphs": args.cuda_graphs, "mixed_graphs": args.mixed_graphs, "tensor_cores": args.tensor_cores, "num_prompts": len(prompts),
              "max_new_tokens": args.max_new_tokens, "configs": {}}
    for name in args.configs.split(","):
        engine = LLMEngine(path, device=args.device, dtype=args.dtype, max_model_len=1024,
                           attn_backend=args.attn_backend, kv_cache_dtype=args.kv_cache_dtype,
                           prefill_backend=args.prefill_backend, fused_ops=args.fused_ops,
                           cuda_graphs=args.cuda_graphs, mixed_graphs=args.mixed_graphs,
                           decode_tensor_cores=args.tensor_cores, **CONFIGS[name])
        t = time.perf_counter()
        outs = engine.generate(prompts, SamplingParams(max_tokens=args.max_new_tokens))
        elapsed = time.perf_counter() - t
        exact, divergences = 0, []
        for i, (o, r) in enumerate(zip(outs, reference)):
            if o.token_ids == r:
                exact += 1
                continue
            k = next((j for j, (a, b) in enumerate(zip(o.token_ids, r)) if a != b), min(len(o.token_ids), len(r)))
            divergences.append({"prompt": i, "position": k, "hf_top2_gap": gap_at(prompts[i], r[:k])})
        preempted = sum(s["preempted"] for s in engine.step_trace)
        # Share of generated tokens produced before each prompt's first divergence (1.0 = all identical).
        agree = sum(min(d["position"] for d in divergences if d["prompt"] == i) if any(d["prompt"] == i for d in divergences)
                    else len(r) for i, r in enumerate(reference)) / sum(len(r) for r in reference)
        report["configs"][name] = {"exact": exact, "total": len(prompts), "divergences": divergences,
                                   "tokens_before_first_divergence": agree,
                                   "steps": len(engine.step_trace), "preemptions": preempted, "seconds": elapsed}
        print(f"[{name:8s}] {exact}/{len(prompts)} identical, {agree:.1%} of tokens before first divergence, {len(engine.step_trace)} steps, "
              f"{preempted} preemptions, {elapsed:.1f}s")
        for d in divergences:
            print(f"    prompt {d['prompt']}: first differs at token {d['position']}, HF top-2 gap {d['hf_top2_gap']:.2e}")
        del engine

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
