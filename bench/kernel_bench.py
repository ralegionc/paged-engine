"""Microbenchmark of the decode attention backends on one GPU.

For every case the useful work is fixed: each sequence's K and V rows must be
read from DRAM once. ``min_bytes`` counts exactly that (plus q and the output),
so ``min_bytes / time`` is the effective bandwidth, comparable across backends
and against the measured copy bandwidth of the card.

    python bench/kernel_bench.py                      # full sweep, writes results/kernels_<gpu>.json
    python bench/kernel_bench.py --quick              # a few cases, for a smoke test
    python bench/kernel_bench.py --ncu-case qwen0.5b,16,1024,ragged --backend torch   # one call, for ncu
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pagedengine.kernels import (SPLIT_CANDIDATES, decode_torch, default_num_splits, paged_decode,  # noqa: E402
                                 quantize_k_channel, quantize_kv, wave_num_splits)

# name: (query heads, kv heads, head_dim)
MODELS = {
    "qwen0.5b": (14, 2, 64),  # Qwen2.5-0.5B, the model the engine is benchmarked with
    "llama1b": (32, 8, 64),  # Llama-3.2-1B
    "qwen1.5b": (12, 2, 128),  # Qwen2.5-1.5B
}
VARIANTS = ["torch", "torch-memeff", "triton", "triton-nosplit", "cuda", "cuda-nosplit", "cuda-fused", "cuda-oldsplit",
            "cuda-tc", "cuda-int8tok", "cuda-int8"]
# cuda         CUDA-core kernel, occupancy-aware split rule, splits merged by a second kernel (default since round 3)
# cuda-fused   same splits, merged by the last block to finish (one launch; the round-2 default)
# cuda-oldsplit  the first split rule (about 4 programs per SM)
# cuda-tc      tensor-core (mma.sync) kernel, same split rule with its own occupancy
# cuda-int8tok int8 cache with fp16 per-(token, head) scales for K and V; bandwidth counts the int8 bytes
# cuda-int8    int8 cache, K scaled per (block, head, channel), each sequence's last partial block in fp16
MAX_TOKENS = 1 << 18  # cap on batch x context so the torch path's padded copies fit


def make_case(model, batch, ctx, pattern, block_size, dtype, seed=0):
    H, KV, D = MODELS[model]
    rng = random.Random(seed)
    lens = [ctx] * batch if pattern == "uniform" else [rng.randint(max(1, ctx // 8), ctx) for _ in range(batch)]
    need = [-(-n // block_size) for n in lens]
    num_blocks = sum(need) + 1
    g = torch.Generator(device="cuda").manual_seed(seed)
    k = torch.randn(num_blocks, block_size, KV, D, device="cuda", dtype=dtype, generator=g)
    v = torch.randn(num_blocks, block_size, KV, D, device="cuda", dtype=dtype, generator=g)
    perm = (torch.randperm(num_blocks - 1, generator=torch.Generator().manual_seed(seed)) + 1).tolist()
    table = torch.zeros(batch, max(need), dtype=torch.int32)
    for b, n in enumerate(need):
        table[b, :n] = torch.tensor(perm[:n])
        perm = perm[n:]
    q = torch.randn(batch, H, D, device="cuda", dtype=dtype, generator=g)
    lens_t = torch.tensor(lens, dtype=torch.int32, device="cuda")
    return q, k, v, table.cuda(), lens_t, lens


def min_bytes(q, k, lens, int8=False, channel=False):
    _, BS, KV, D = k.shape
    if channel:  # int8 K rows plus a block's D scales, int8 V rows plus a scale (tail rows counted as int8)
        return sum(lens) * KV * (2 * D + 2 + 2 * D / BS) + 2 * q.numel() * q.element_size()
    per_row = D + 2 if int8 else D * k.element_size()  # int8 rows carry a 2-byte scale
    return 2 * sum(lens) * KV * per_row + 2 * q.numel() * q.element_size()


def decode_torch_memeff(q, k_cache, v_cache, bt, cl):
    """A stronger baseline: same gather, but K/V repeated to every query head so SDPA
    can use its memory-efficient kernel instead of the fp32 math fallback that a
    boolean mask plus enable_gqa lands on."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    B, H, D = q.shape
    _, BS, KV, _ = k_cache.shape
    length = bt.shape[1] * BS
    k = k_cache[bt].reshape(B, length, KV, D).transpose(1, 2).repeat_interleave(H // KV, dim=1)
    v = v_cache[bt].reshape(B, length, KV, D).transpose(1, 2).repeat_interleave(H // KV, dim=1)
    mask = torch.arange(length, device=q.device)[None, :] < cl[:, None]
    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
        o = torch.nn.functional.scaled_dot_product_attention(q.unsqueeze(2), k, v, attn_mask=mask[:, None, None, :].expand(B, H, 1, length))
    return o.squeeze(2)


def num_splits_for(variant, q, k, max_len):
    if variant.startswith("torch") or variant.endswith("nosplit"):
        return 1
    if variant.startswith("cuda-s"):
        return int(variant[len("cuda-s"):])
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    if variant.startswith("triton") or variant == "cuda-oldsplit":
        return default_num_splits(q.shape[0], k.shape[2], max_len, sms)
    from pagedengine.kernels.cuda_decode import blocks_per_sm

    int8 = variant.startswith("cuda-int8")
    kk = torch.empty(1, 1, k.shape[2], k.shape[3], dtype=torch.int8 if int8 else k.dtype, device=k.device)
    return wave_num_splits(q.shape[0], k.shape[2], max_len, sms,
                           blocks_per_sm(q, kk, variant == "cuda-int8", variant == "cuda-tc"))


def runner(variant, q, k, v, bt, cl, max_len):
    if variant == "torch":
        bt64, cl64 = bt.long(), cl.long()
        return lambda: decode_torch(q, k, v, bt64, cl64)
    if variant == "torch-memeff":
        bt64, cl64 = bt.long(), cl.long()
        return lambda: decode_torch_memeff(q, k, v, bt64, cl64)
    splits = num_splits_for(variant, q, k, max_len)
    if variant == "cuda-int8tok":
        k8, ks = quantize_kv(k)
        v8, vs = quantize_kv(v)
        return lambda: paged_decode(q, k8, v8, bt, cl, max_len, backend="cuda", num_splits=splits, k_scales=ks, v_scales=vs)
    if variant == "cuda-int8":
        k8, ks = quantize_k_channel(k)
        v8, vs = quantize_kv(v)
        B, BS = q.shape[0], k.shape[1]
        kt = torch.empty(B, BS, k.shape[2], k.shape[3], dtype=k.dtype, device=k.device)
        for b, n in enumerate(cl.tolist()):  # each sequence's partial last block, unquantised
            if n % BS:
                kt[b] = k[int(bt[b, n // BS])]
        ti = torch.arange(B, dtype=torch.int32, device=k.device)
        return lambda: paged_decode(q, k8, v8, bt, cl, max_len, backend="cuda", num_splits=splits, k_scales=ks,
                                    v_scales=vs, k_tail=kt, tail_idx=ti)
    backend = variant.split("-")[0]
    return lambda: paged_decode(q, k, v, bt, cl, max_len, backend=backend, num_splits=splits,
                                fused_merge=variant in ("cuda-fused", "cuda-oldsplit"), tensor_cores=variant == "cuda-tc")


def bench(fn):
    """Wall time per call as Python sees it: kernel time plus launch overhead (L2 flushed)."""
    from triton.testing import do_bench

    fn()  # compile / autotune outside the timed region
    torch.cuda.synchronize()
    return do_bench(fn, warmup=25, rep=100, return_mode="median") * 1e-3


_FLUSH = None


def gpu_time(fn, n=20, reps=7):
    """GPU time per call with launch overhead removed: a CUDA graph of n x (flush L2, call)
    minus a graph of n x (flush L2). T4's L2 is 4 MB; the flush writes 64 MB."""
    global _FLUSH
    if _FLUSH is None:
        _FLUSH = torch.empty(64 << 20, dtype=torch.uint8, device="cuda")
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()

    def capture(with_fn):
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(n):
                _FLUSH.zero_()
                if with_fn:
                    fn()
        return g

    def timed(g):
        ts = []
        for _ in range(reps):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            g.replay()
            b.record()
            b.synchronize()
            ts.append(a.elapsed_time(b) * 1e-3)
        return sorted(ts)[reps // 2]

    g_both, g_flush = capture(True), capture(False)
    g_both.replay()
    g_flush.replay()
    torch.cuda.synchronize()
    t = (timed(g_both) - timed(g_flush)) / n
    del g_both, g_flush
    return t


def copy_bandwidth():
    """Achievable DRAM bandwidth: a large device-to-device copy (reads + writes)."""
    x = torch.empty(256 << 20, dtype=torch.uint8, device="cuda")
    y = torch.empty_like(x)
    t = bench(lambda: y.copy_(x))
    return 2 * x.numel() / t / 1e9


def run_case(model, batch, ctx, pattern, block_size, dtype, variants, check=True):
    q, k, v, bt, cl, lens = make_case(model, batch, ctx, pattern, block_size, dtype)
    max_len = max(lens)
    ref = decode_torch(q.float(), k.float(), v.float(), bt.long(), cl.long()) if check else None
    nbytes = min_bytes(q, k, lens)
    H, KV, D = MODELS[model]
    rows = []
    for var in variants:
        try:
            fn = runner(var, q, k, v, bt, cl, max_len)
            out = fn()
            err = (out.float() - ref).abs().max().item() if check else None
            t_wall = bench(fn)
            t = gpu_time(fn)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            rows.append({"variant": var, "oom": True})
            continue
        except RuntimeError as e:  # e.g. no SDPA kernel accepts these inputs
            rows.append({"variant": var, "error": str(e)[:300]})
            continue
        nb = min_bytes(q, k, lens, int8=var.startswith("cuda-int8"), channel=var == "cuda-int8")
        rows.append({"variant": var, "seconds": t, "gbps": nb / t / 1e9, "wall_seconds": t_wall,
                     "max_abs_err": err, "num_splits": num_splits_for(var, q, k, max_len)})
    base = dict(model=model, batch=batch, ctx=ctx, pattern=pattern, block_size=block_size, dtype=str(dtype).split(".")[-1],
                heads=H, kv_heads=KV, head_dim=D, tokens=sum(lens), max_len=max_len, min_bytes=nbytes,
                padded_tokens=batch * bt.shape[1] * block_size)
    del q, k, v, bt, cl
    torch.cuda.empty_cache()
    return [{**base, **r} for r in rows]


def profile_torch_path(model, batch, ctx, pattern, block_size, dtype):
    """Where the gather path spends its time, kernel by kernel."""
    from torch.profiler import ProfilerActivity, profile

    q, k, v, bt, cl, lens = make_case(model, batch, ctx, pattern, block_size, dtype)
    fn = runner("torch", q, k, v, bt, cl, max(lens))
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(20):
            fn()
        torch.cuda.synchronize()
    kernels = {}
    for e in prof.events():
        if e.device_type == torch.autograd.DeviceType.CUDA:
            kernels[e.name] = kernels.get(e.name, 0.0) + e.device_time_total / 20
    total = sum(kernels.values())
    top = sorted(kernels.items(), key=lambda kv: -kv[1])
    return {"case": dict(model=model, batch=batch, ctx=ctx, pattern=pattern, block_size=block_size),
            "total_us": total, "kernels": [{"name": n[:160], "us": us, "share": us / total} for n, us in top]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--out", default=None)
    ap.add_argument("--ncu-case", default=None, help="model,batch,ctx,pattern: run one call between profiler start/stop")
    ap.add_argument("--backend", default="torch", help="variant for --ncu-case")
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--split-sweep", action="store_true", help="time the CUDA kernel at every split count, for fit_splits.py")
    args = ap.parse_args()
    dtype = getattr(torch, args.dtype)

    if args.ncu_case:
        model, batch, ctx, pattern = args.ncu_case.split(",")
        q, k, v, bt, cl, lens = make_case(model, int(batch), int(ctx), pattern, args.block_size, dtype)
        fn = runner(args.backend, q, k, v, bt, cl, max(lens))
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        fn()
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()
        print(json.dumps({"min_bytes": min_bytes(q, k, lens), "padded_tokens": int(batch) * bt.shape[1] * args.block_size,
                          "tokens": sum(lens)}))
        return

    props = torch.cuda.get_device_properties(0)
    result = {"gpu": props.name, "sms": props.multi_processor_count, "torch": torch.__version__,
              "cuda": torch.version.cuda, "dtype": args.dtype}
    try:
        import triton

        result["triton"] = triton.__version__
    except ImportError:
        pass
    result["copy_gbps"] = copy_bandwidth()
    x = torch.empty(256 << 20, dtype=torch.uint8, device="cuda")
    y = torch.empty_like(x)
    result["copy_gbps_graph"] = 2 * x.numel() / gpu_time(lambda: y.copy_(x), n=5) / 1e9
    del x, y
    print(f"{props.name}: copy bandwidth {result['copy_gbps']:.0f} GB/s (graph-timed {result['copy_gbps_graph']:.0f})")

    models = ["qwen0.5b"] if args.quick else list(MODELS)
    batches = [1, 16, 64] if args.quick else [1, 4, 16, 64, 256]
    ctxs = [1024, 4096] if args.quick else [256, 1024, 4096, 16384]
    patterns = ["ragged"] if args.quick else ["uniform", "ragged"]

    rows = []
    t0 = time.time()
    if args.split_sweep:
        sweep = [f"cuda-s{s}" for s in SPLIT_CANDIDATES]
        from pagedengine.kernels.cuda_decode import blocks_per_sm

        result["blocks_per_sm"] = {}
        for m, (H, KV, D) in MODELS.items():
            qq = torch.empty(1, H, D, dtype=dtype, device="cuda")
            result["blocks_per_sm"][m] = {str(cd): blocks_per_sm(qq, torch.empty(1, 1, KV, D, dtype=cd, device="cuda"))
                                          for cd in (dtype, torch.int8)}
        print("blocks per SM:", result["blocks_per_sm"])
        for model in list(MODELS):
            for pattern in ["uniform", "ragged"]:
                for batch in [1, 2, 4, 8, 16, 32, 64, 128, 256]:
                    for ctx in [256, 512, 1024, 2048, 4096, 8192, 16384]:
                        if batch * ctx > MAX_TOKENS:
                            continue
                        # Two passes over the split counts, each in a fresh random order, keeping the faster
                        # time: a T4 that throttles for a few seconds then slows a run of neighbouring split
                        # counts, which a single in-order pass mistakes for a property of those counts.
                        cand = [v for v in sweep if int(v[6:]) == 1 or ctx >= 32 * int(v[6:])]
                        rng = random.Random(f"{model}-{pattern}-{batch}-{ctx}")
                        passes = []
                        for _ in range(2):
                            rng.shuffle(cand)
                            passes.append({r["variant"]: r for r in run_case(model, batch, ctx, pattern, args.block_size,
                                                                            dtype, list(cand), check=False)})
                        rs = []
                        for var in sorted(passes[0], key=lambda v: int(v[6:])):
                            a, b = passes[0][var], passes[1].get(var, {})
                            if "seconds" in a and "seconds" in b:
                                r = dict(min((a, b), key=lambda x: x["seconds"]))
                                r["seconds_passes"] = [a["seconds"], b["seconds"]]
                            else:
                                r = a
                            rs.append(r)
                        rows.extend({"sweep": "splits", **r} for r in rs)
                        best = min((r for r in rs if "seconds" in r), key=lambda r: r["seconds"])
                        print(f"{model:9s} {pattern:7s} B={batch:3d} L={ctx:5d} best splits {best['num_splits']:2d} "
                              f"{best['seconds']*1e6:8.1f} us", flush=True)
        result["rows"] = rows
        gpu = props.name.replace("Tesla ", "").replace("NVIDIA ", "").replace(" ", "")
        out = Path(args.out or ROOT / "results" / f"splits_{gpu}.json")
        out.write_text(json.dumps(result, indent=1))
        print(f"split sweep {time.time() - t0:.0f}s, wrote {out}")
        return
    for model in models:
        for pattern in patterns:
            for batch in batches:
                for ctx in ctxs:
                    if batch * ctx > MAX_TOKENS:
                        continue
                    for r in run_case(model, batch, ctx, pattern, args.block_size, dtype, VARIANTS):
                        rows.append({"sweep": "main", **r})
                        if "gbps" in r:
                            print(f"{model:9s} {pattern:7s} B={batch:3d} L={ctx:5d} {r['variant']:15s} "
                                  f"gpu {r['seconds']*1e6:8.1f} us {r['gbps']:6.1f} GB/s | wall {r['wall_seconds']*1e6:8.1f} us"
                                  f" | err {r['max_abs_err']:.1e}")
                        elif "error" in r:
                            print(f"{model:9s} {pattern:7s} B={batch:3d} L={ctx:5d} {r['variant']:15s} ERROR {r['error'][:120]}")
    print(f"main sweep {time.time() - t0:.0f}s")

    block_sizes = [16, 32] if args.quick else [8, 16, 32, 64, 128, 256]
    for bs in block_sizes:
        for batch, ctx in ([(16, 1024)] if args.quick else [(16, 4096), (64, 1024), (1, 16384)]):
            for r in run_case("qwen0.5b", batch, ctx, "ragged", bs, dtype, VARIANTS):
                rows.append({"sweep": "block_size", **r})
                if "gbps" in r:
                    print(f"block {bs:3d} B={batch:3d} L={ctx:5d} {r['variant']:15s} {r['gbps']:6.1f} GB/s")

    result["rows"] = rows
    result["torch_profile"] = [
        profile_torch_path("qwen0.5b", 64, 1024, "ragged", args.block_size, dtype),
        profile_torch_path("qwen0.5b", 4, 16384, "uniform", args.block_size, dtype),
    ]
    for p in result["torch_profile"]:
        print(f"torch path {p['case']}: {p['total_us']:.0f} us")
        for kk in p["kernels"][:6]:
            print(f"   {kk['share']*100:5.1f}%  {kk['us']:8.1f} us  {kk['name'][:90]}")

    gpu = props.name.replace("Tesla ", "").replace("NVIDIA ", "").replace(" ", "")
    out = Path(args.out or ROOT / "results" / f"kernels_{gpu}{'_quick' if args.quick else ''}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
