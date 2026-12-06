"""The fused kernels against production paged-decode kernels, same cases, same timer.

Baselines (each is skipped with a recorded error if it will not import or run):

* ``flashinfer``     FlashInfer BatchDecodeWithPagedKVCacheWrapper. Its "NHD" paged
                     layout is this repo's layout, so it reads the same cache tensors.
* ``flashinfer-tc``  the same with use_tensor_cores=True (its GQA path).
* ``vllm-v1``        vLLM's CUDA paged_attention_v1 (one block per sequence x head).
* ``vllm-v2``        vLLM's CUDA paged_attention_v2 (split into 512-token partitions).
  Both need vLLM's own cache layout, so the cache is copied into it once, untimed.
* ``vllm-triton``    vLLM's Triton unified attention, the path vLLM V1 takes on GPUs
                     without FlashAttention support. Same layout as ours.

Plus ``cuda`` and ``triton`` from this repo, run in the same process.

    python bench/external.py --introspect     # print what imported and the signatures
    python bench/external.py [--quick]        # writes results/external_<gpu>.json
"""
from __future__ import annotations

import argparse
import importlib
import inspect
import json
import math
import time
import traceback
from pathlib import Path

import torch

from kernel_bench import MAX_TOKENS, MODELS, ROOT, bench, gpu_time, make_case, min_bytes, runner  # noqa: E402
from pagedengine.kernels import decode_torch  # noqa: E402

OURS = ["cuda", "cuda-tc", "triton"]
EXTERNAL = ["flashinfer", "flashinfer-tc", "vllm-v1", "vllm-v2", "vllm-triton"]


# ---------------------------------------------------------------------------- FlashInfer
_FI_WS = None


def flashinfer_runner(q, k, v, bt, cl, lens, tensor_cores):
    import flashinfer

    global _FI_WS
    if _FI_WS is None:
        _FI_WS = torch.empty(256 << 20, dtype=torch.uint8, device="cuda")
    B, H, D = q.shape
    _, BS, KV, _ = k.shape
    pages = [-(-n // BS) for n in lens]
    indptr = torch.tensor([0] + list(_cumsum(pages)), dtype=torch.int32, device="cuda")
    indices = torch.cat([bt[b, :p] for b, p in enumerate(pages)]).to(torch.int32)
    last = torch.tensor([n - (p - 1) * BS for n, p in zip(lens, pages)], dtype=torch.int32, device="cuda")
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(_FI_WS, "NHD", use_tensor_cores=tensor_cores)
    _call(w.plan, indptr=indptr, indices=indices, last_page_len=last, num_qo_heads=H, num_kv_heads=KV, head_dim=D,
          page_size=BS, pos_encoding_mode="NONE", q_data_type=q.dtype, kv_data_type=k.dtype, data_type=k.dtype,
          sm_scale=1.0 / math.sqrt(D))
    return lambda: w.run(q, (k, v))


def _cumsum(xs):
    s = 0
    for x in xs:
        s += x
        yield s


# --------------------------------------------------------------------------------- vLLM
def _vllm_ops():
    return importlib.import_module("vllm._custom_ops")


def to_vllm_layout(k, v):
    """[nb, BS, KV, D] -> key [nb, KV, D/x, BS, x], value [nb, KV, D, BS], x = 16 bytes / element."""
    nb, BS, KV, D = k.shape
    x = 16 // k.element_size()
    kc = k.view(nb, BS, KV, D // x, x).permute(0, 2, 3, 1, 4).contiguous()
    vc = v.permute(0, 2, 3, 1).contiguous()
    return kc, vc


def _scale_arg(param):
    ann = str(param.annotation)
    return torch.tensor(1.0, dtype=torch.float32, device="cuda") if "Tensor" in ann or ann == "<class 'inspect._empty'>" else 1.0


def vllm_paged_runner(q, k, v, bt, cl, lens, version):
    ops = _vllm_ops()
    fn = getattr(ops, f"paged_attention_{version}")
    B, H, D = q.shape
    _, BS, KV, _ = k.shape
    kc, vc = to_vllm_layout(k, v)
    out = torch.empty_like(q)
    max_len = max(lens)
    sig = inspect.signature(fn).parameters
    args = dict(out=out, query=q, key_cache=kc, value_cache=vc, num_kv_heads=KV, scale=1.0 / math.sqrt(D),
                block_tables=bt, seq_lens=cl, context_lens=cl, block_size=BS, max_seq_len=max_len, max_context_len=max_len,
                alibi_slopes=None, kv_cache_dtype="auto", tp_rank=0, blocksparse_local_blocks=0,
                blocksparse_vert_stride=0, blocksparse_block_size=64, blocksparse_head_sliding_step=0)
    for name in ("k_scale", "v_scale"):
        if name in sig:
            args[name] = _scale_arg(sig[name])
    if version == "v2":
        part = 512
        P = -(-max_len // part)
        exp_sums = torch.empty(B, H, P, dtype=torch.float32, device="cuda")
        args.update(exp_sums=exp_sums, exp_sum=exp_sums,  # renamed across vLLM versions
                    max_logits=torch.empty(B, H, P, dtype=torch.float32, device="cuda"),
                    tmp_out=torch.empty(B, H, P, D, dtype=q.dtype, device="cuda"))
    kw = {n: args[n] for n in sig if n in args}
    missing = [n for n, p in sig.items() if n not in kw and p.default is inspect._empty]
    if missing:
        raise RuntimeError(f"unknown required args {missing}")

    def call():
        fn(**kw)
        return out
    return call


def _unified_attention():
    for mod in ("vllm.attention.ops.triton_unified_attention", "vllm.v1.attention.ops.triton_unified_attention",
                "vllm.v1.attention.backends.triton_unified_attention"):
        try:
            return importlib.import_module(mod).unified_attention
        except (ImportError, AttributeError):
            continue
    raise ImportError("unified_attention not found")


def vllm_triton_runner(q, k, v, bt, cl, lens):
    """Called the way vLLM's TritonAttentionBackend calls it (vllm/v1/attention/backends/triton_attn.py):
    split-K ("3D") mode below 128 // num_kv_heads sequences, 16 softmax segments, fp32 scratch,
    unit k/v descales expanded to (num_seqs, num_kv_heads)."""
    fn = _unified_attention()
    B, H, D = q.shape
    KV = k.shape[2]
    out = torch.empty_like(q)
    sig = inspect.signature(fn).parameters
    segs = 16
    dpad = 1 << (D - 1).bit_length()
    f32 = dict(dtype=torch.float32, device="cuda")
    ones = torch.ones(1, 1, **f32).expand(B, KV)
    args = dict(q=q, k=k, v=v, out=out, cu_seqlens_q=torch.arange(B + 1, dtype=torch.int32, device="cuda"),
                max_seqlen_q=1, seqused_k=cl, max_seqlen_k=max(lens), softmax_scale=1.0 / math.sqrt(D), causal=True,
                window_size=(-1, -1), block_table=bt, softcap=0.0, q_descale=None, k_descale=ones, v_descale=ones,
                alibi_slopes=None, seq_threshold_3D=128 // KV, num_par_softmax_segments=segs,
                softmax_segm_output=torch.empty(B, H, segs, dpad, **f32),
                softmax_segm_max=torch.empty(B, H, segs, **f32), softmax_segm_expsum=torch.empty(B, H, segs, **f32))
    kw = {n: args[n] for n in sig if n in args}
    missing = [n for n, p in sig.items() if n not in kw and p.default is inspect._empty]
    if missing:
        raise RuntimeError(f"unknown required args {missing}")

    def call():
        fn(**kw)
        return out
    return call


def _call(fn, **kwargs):
    """Call with only the keyword arguments fn accepts (APIs drift between versions)."""
    sig = inspect.signature(fn).parameters
    if any(p.kind == p.VAR_KEYWORD for p in sig.values()):
        return fn(**kwargs)
    return fn(**{k: v for k, v in kwargs.items() if k in sig})


def make_runner(var, q, k, v, bt, cl, lens):
    if var in OURS:
        return runner(var, q, k, v, bt, cl, max(lens))
    if var.startswith("flashinfer"):
        return flashinfer_runner(q, k, v, bt, cl, lens, tensor_cores=var.endswith("-tc"))
    if var in ("vllm-v1", "vllm-v2"):
        return vllm_paged_runner(q, k, v, bt, cl, lens, var.split("-")[1])
    if var == "vllm-triton":
        return vllm_triton_runner(q, k, v, bt, cl, lens)
    raise ValueError(var)


def run_case(model, batch, ctx, pattern, block_size, dtype, variants, broken):
    q, k, v, bt, cl, lens = make_case(model, batch, ctx, pattern, block_size, dtype)
    ref = decode_torch(q.float(), k.float(), v.float(), bt.long(), cl.long())
    nbytes = min_bytes(q, k, lens)
    rows = []
    for var in variants:
        if var in broken:
            continue
        try:
            fn = make_runner(var, q, k, v, bt, cl, lens)
            out = fn()
            err = (out.float() - ref).abs().max().item()
            if not err < 0.05:
                raise RuntimeError(f"wrong result, max abs err {err}")
            t = gpu_time(fn)
            rows.append({"variant": var, "seconds": t, "gbps": nbytes / t / 1e9, "wall_seconds": bench(fn), "max_abs_err": err})
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            rows.append({"variant": var, "oom": True})
        except Exception as e:  # noqa: BLE001  an external kernel refusing a shape is a result, not a crash
            msg = str(e)
            rows.append({"variant": var, "error": f"{type(e).__name__}: {msg[:200]} ... {msg[-1500:]}"})
            if isinstance(e, (ImportError, AttributeError)):
                broken[var] = rows[-1]["error"]
    H, KV, D = MODELS[model]
    base = dict(model=model, batch=batch, ctx=ctx, pattern=pattern, block_size=block_size, heads=H, kv_heads=KV,
                head_dim=D, tokens=sum(lens), max_len=max(lens), min_bytes=nbytes)
    del q, k, v, bt, cl
    torch.cuda.empty_cache()
    return [{**base, **r} for r in rows]


def introspect():
    info = {}
    for name, getter in [("flashinfer", lambda: importlib.import_module("flashinfer")),
                         ("vllm", lambda: importlib.import_module("vllm"))]:
        try:
            m = getter()
            info[name] = getattr(m, "__version__", "?")
        except Exception as e:  # noqa: BLE001
            info[name] = f"unavailable: {type(e).__name__}: {str(e)[:200]}"
    try:
        import flashinfer

        w = flashinfer.BatchDecodeWithPagedKVCacheWrapper
        info["flashinfer.plan"] = str(inspect.signature(w.plan))
    except Exception as e:  # noqa: BLE001
        info["flashinfer.plan"] = repr(e)[:200]
    for v in ("v1", "v2"):
        try:
            info[f"vllm.paged_attention_{v}"] = str(inspect.signature(getattr(_vllm_ops(), f"paged_attention_{v}")))
        except Exception as e:  # noqa: BLE001
            info[f"vllm.paged_attention_{v}"] = repr(e)[:200]
    try:
        info["vllm.unified_attention"] = str(inspect.signature(_unified_attention()))
    except Exception as e:  # noqa: BLE001
        info["vllm.unified_attention"] = repr(e)[:200]
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--introspect", action="store_true")
    ap.add_argument("--variants", default=",".join(OURS + EXTERNAL))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    info = introspect()
    print(json.dumps(info, indent=1))
    if args.introspect:
        return
    variants = args.variants.split(",")
    dtype = torch.float16
    props = torch.cuda.get_device_properties(0)
    result = {"gpu": props.name, "torch": torch.__version__, "libs": info, "rows": []}
    broken: dict[str, str] = {}
    batches = [1, 16, 64] if args.quick else [1, 4, 16, 64, 256]
    ctxs = [1024, 4096] if args.quick else [256, 1024, 4096, 16384]
    t0 = time.time()
    for model in (["qwen0.5b"] if args.quick else list(MODELS)):
        for pattern in (["ragged"] if args.quick else ["uniform", "ragged"]):
            for batch in batches:
                for ctx in ctxs:
                    if batch * ctx > MAX_TOKENS:
                        continue
                    try:
                        rows = run_case(model, batch, ctx, pattern, 16, dtype, variants, broken)
                    except Exception:  # noqa: BLE001
                        traceback.print_exc()
                        continue
                    result["rows"].extend(rows)
                    line = " ".join(f"{r['variant']}={r['gbps']:.0f}" if "gbps" in r else f"{r['variant']}=ERR"
                                    for r in rows)
                    print(f"{model:9s} {pattern:7s} B={batch:3d} L={ctx:5d} GB/s: {line}", flush=True)
    errors = {}
    for r in result["rows"]:
        if "error" in r:
            errors.setdefault(r["variant"], r["error"])
    print("first error per variant:", json.dumps(errors, indent=1))
    print("broken:", broken, f"{time.time() - t0:.0f}s")
    gpu = props.name.replace("Tesla ", "").replace("NVIDIA ", "").replace(" ", "")
    out = Path(args.out or ROOT / "results" / f"external_{gpu}{'_quick' if args.quick else ''}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
