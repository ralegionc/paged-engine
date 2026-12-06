"""Fused paged decode kernels against a float64 loop, then inside the engine.

Needs a CUDA GPU. The Triton kernel can also run on CPU through Triton's
interpreter: ``TRITON_INTERPRET=1 python -m pytest tests/test_kernels.py``.
"""
import os
import random

import pytest
import torch

from pagedengine.kernels import decode_reference, decode_torch, paged_decode

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
HAS_CUDA = torch.cuda.is_available()
DEVICE = "cuda" if HAS_CUDA else "cpu"


def _backends():
    out = []
    if HAS_CUDA or INTERPRET:
        out.append("triton")
    if HAS_CUDA:
        out.append("cuda")
    return out


BACKENDS = _backends()
pytestmark = pytest.mark.skipif(not BACKENDS, reason="needs a CUDA GPU or TRITON_INTERPRET=1")


def make_case(B, H, KV, D, BS, lens, dtype, seed=0, device=DEVICE, junk=float("nan")):
    """A shuffled paged cache with NaN in every slot no sequence owns, so reading one shows up."""
    g = torch.Generator().manual_seed(seed)
    need = [-(-n // BS) for n in lens]
    num_blocks = sum(need) + 5
    k = torch.randn(num_blocks, BS, KV, D, generator=g).to(dtype)
    v = torch.randn(num_blocks, BS, KV, D, generator=g).to(dtype)
    k[0] = junk
    v[0] = junk
    perm = (torch.randperm(num_blocks - 1, generator=g) + 1).tolist()
    bt = torch.zeros(B, max(need), dtype=torch.int32)  # padding points at the junk block 0
    for b, n in enumerate(need):
        for j in range(n):
            bt[b, j] = perm.pop()
    for b, n in enumerate(lens):  # junk in the tail of each sequence's last block
        last = int(bt[b, need[b] - 1])
        k[last, n - (need[b] - 1) * BS:] = junk
        v[last, n - (need[b] - 1) * BS:] = junk
    q = torch.randn(B, H, D, generator=g).to(dtype)
    cl = torch.tensor(lens, dtype=torch.int32)
    return [t.to(device) for t in (q, k, v, bt, cl)]


TOL = {torch.float32: 2e-5, torch.float16: 3e-3}

SHAPES = [
    # B, H, KV, D, BS, lens
    (1, 14, 2, 64, 16, [1]),  # single token
    (3, 14, 2, 64, 16, [17, 16, 300]),  # Qwen2.5-0.5B heads, block boundary cases
    (4, 32, 8, 64, 16, [5, 64, 129, 1000]),  # Llama-3.2-1B heads
    (2, 12, 2, 128, 16, [200, 33]),  # Qwen2.5-1.5B heads
    (2, 8, 8, 64, 8, [70, 9]),  # no GQA
    (2, 16, 2, 128, 32, [513, 2]),  # G = 8
    (2, 6, 2, 64, 128, [400, 129]),  # G = 3, large blocks
]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: f"B{s[0]}H{s[1]}KV{s[2]}D{s[3]}BS{s[4]}")
@pytest.mark.parametrize("num_splits", [1, 3, 8])
def test_matches_reference(backend, dtype, shape, num_splits):
    if INTERPRET and not HAS_CUDA and dtype == torch.float16:
        pytest.skip("interpreter: fp32 only")
    B, H, KV, D, BS, lens = shape
    q, k, v, bt, cl = make_case(B, H, KV, D, BS, lens, dtype)
    out = paged_decode(q, k, v, bt, cl, max(lens), backend=backend, num_splits=num_splits)
    ref = decode_reference(q, k, v, bt, cl)
    err = (out.double() - ref).abs().max().item()
    assert torch.isfinite(out).all()
    assert err < TOL[dtype] * max(1.0, ref.abs().max().item()), f"max abs err {err:.3e}"


@pytest.mark.skipif(not HAS_CUDA, reason="needs CUDA")
@pytest.mark.parametrize("backend", ["triton", "cuda"])
def test_random_ragged_batches(backend):
    rng = random.Random(0)
    for trial in range(20):
        H, KV = rng.choice([(14, 2), (32, 8), (12, 2), (8, 8), (16, 4)])
        D = 128 if (H, KV) == (12, 2) else rng.choice([64, 128])
        BS = rng.choice([8, 16, 32])
        lens = [rng.randint(1, 2000) for _ in range(rng.randint(1, 24))]
        q, k, v, bt, cl = make_case(len(lens), H, KV, D, BS, lens, torch.float16, seed=trial)
        out = paged_decode(q, k, v, bt, cl, max(lens), backend=backend)  # default split heuristic
        ref = decode_reference(q, k, v, bt, cl)
        assert (out.double() - ref).abs().max().item() < 3e-3, (trial, H, KV, D, BS, lens)


@pytest.mark.skipif(not HAS_CUDA, reason="needs CUDA")
def test_torch_backend_agrees():
    """The old gather path is the baseline in the benchmarks, so check it too."""
    q, k, v, bt, cl = make_case(3, 14, 2, 64, 16, [17, 16, 300], torch.float32, junk=0.0)  # it reads padding
    ref = decode_reference(q, k, v, bt, cl)
    assert (decode_torch(q, k, v, bt, cl).double() - ref).abs().max().item() < 2e-5


@pytest.mark.skipif(not HAS_CUDA, reason="needs CUDA")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: f"B{s[0]}H{s[1]}KV{s[2]}D{s[3]}BS{s[4]}")
@pytest.mark.parametrize("num_splits", [1, 3, 8])
def test_cuda_int8_cache(dtype, shape, num_splits):
    """int8 cache: the kernel must match the float64 loop over the same dequantised cache."""
    from pagedengine.kernels import quantize_kv

    B, H, KV, D, BS, lens = shape
    q, k, v, bt, cl = make_case(B, H, KV, D, BS, lens, dtype, junk=0.0)
    k[0] = v[0] = 1e4  # unowned slots: huge but finite, so int8 and its scale still show a wrong read
    k8, ks = quantize_kv(k)
    v8, vs = quantize_kv(v)
    ref = decode_reference(q, k8, v8, bt, cl, k_scales=ks, v_scales=vs)
    out = paged_decode(q, k8, v8, bt, cl, max(lens), backend="cuda", num_splits=num_splits, k_scales=ks, v_scales=vs)
    assert (out.double() - ref).abs().max().item() < TOL[dtype] * 2


@pytest.mark.skipif(not HAS_CUDA, reason="needs CUDA")
@pytest.mark.parametrize("shape", [s for s in SHAPES if s[1] // s[2] <= 8], ids=lambda s: f"B{s[0]}H{s[1]}KV{s[2]}D{s[3]}BS{s[4]}")
@pytest.mark.parametrize("num_splits", [1, 3, 8])
@pytest.mark.parametrize("fused", [False, True])
def test_tensor_core_kernel(shape, num_splits, fused):
    """mma.sync kernel against the float64 loop. P is rounded to fp16 before the second product,
    as in FlashAttention, so the tolerance is the fp16 one."""
    from pagedengine.kernels.cuda_decode import uses_tensor_cores

    B, H, KV, D, BS, lens = shape
    q, k, v, bt, cl = make_case(B, H, KV, D, BS, lens, torch.float16)
    if not uses_tensor_cores(q, k):
        pytest.skip("GPU older than sm_75")
    out = paged_decode(q, k, v, bt, cl, max(lens), backend="cuda", num_splits=num_splits, tensor_cores=True,
                       fused_merge=fused)
    ref = decode_reference(q, k, v, bt, cl)
    assert torch.isfinite(out).all()
    assert (out.double() - ref).abs().max().item() < TOL[torch.float16]


@pytest.mark.skipif(not HAS_CUDA, reason="needs CUDA")
def test_tensor_core_random_ragged():
    rng = random.Random(5)
    for trial in range(25):
        H, KV = rng.choice([(14, 2), (32, 8), (12, 2), (8, 8), (16, 2), (6, 2)])
        D = 128 if (H, KV) == (12, 2) else rng.choice([64, 128])
        BS = rng.choice([8, 16, 32])
        lens = [rng.randint(1, 3000) for _ in range(rng.randint(1, 24))]
        q, k, v, bt, cl = make_case(len(lens), H, KV, D, BS, lens, torch.float16, seed=trial)
        out = paged_decode(q, k, v, bt, cl, max(lens), backend="cuda", tensor_cores=True)
        ref = decode_reference(q, k, v, bt, cl)
        assert (out.double() - ref).abs().max().item() < 3e-3, (trial, H, KV, D, BS, lens)


def _channel_case(B, H, KV, D, BS, lens, dtype, seed=0):
    """A per-channel int8 cache: K quantised per (block, head, channel), every sequence's unfinished
    block in its own tail block, and junk (huge, finite) wherever nothing should be read."""
    from pagedengine.kernels import quantize_k_channel, quantize_kv

    q, k, v, bt, cl = make_case(B, H, KV, D, BS, lens, dtype, seed=seed, junk=0.0)
    k = k * torch.linspace(0.2, 6.0, D, device=k.device, dtype=k.dtype)  # uneven channels, as in Qwen's K
    k8, ks = quantize_k_channel(k)
    v8, vs = quantize_kv(v)
    k8[0] = v8[0] = 127
    ks[0] = vs[0] = 1e4
    g = torch.Generator().manual_seed(seed + 1)
    k_tail = (torch.randn(B + 2, BS, KV, D, generator=g) * 3).to(dtype).to(k.device)
    tail_idx = torch.randperm(B + 2, generator=g)[:B].to(torch.int32).to(k.device)
    for b, n in enumerate(lens):  # quantised rows of the unfinished block must never be read
        if n % BS:
            k8[int(bt[b, n // BS])] = 127
    return q, k8, v8, ks, vs, k_tail, tail_idx, bt, cl


@pytest.mark.skipif(not HAS_CUDA, reason="needs CUDA")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: f"B{s[0]}H{s[1]}KV{s[2]}D{s[3]}BS{s[4]}")
@pytest.mark.parametrize("num_splits", [1, 3, 8])
def test_cuda_int8_channel_cache(dtype, shape, num_splits):
    B, H, KV, D, BS, lens = shape
    q, k8, v8, ks, vs, kt, ti, bt, cl = _channel_case(B, H, KV, D, BS, lens, dtype)
    ref = decode_reference(q, k8, v8, bt, cl, k_scales=ks, v_scales=vs, k_tail=kt, tail_idx=ti)
    out = paged_decode(q, k8, v8, bt, cl, max(lens), backend="cuda", num_splits=num_splits, k_scales=ks, v_scales=vs,
                       k_tail=kt, tail_idx=ti)
    assert torch.isfinite(out).all()
    assert (out.double() - ref).abs().max().item() < TOL[dtype] * 4


@pytest.mark.skipif(not HAS_CUDA, reason="needs CUDA")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_kv_write_int8_matches_torch(dtype):
    """The two CUDA write kernels against write_kv_channel's PyTorch steps, over a random schedule."""
    from pagedengine.attention import AttentionMetadata, LayerCache, channel_write_plan, write_kv_channel

    rng = random.Random(2)
    KV, D, BS, NB, T = 2, 64, 16, 48, 4

    def make(device):
        z = lambda *s, dt=torch.int8: torch.zeros(s, dtype=dt, device=device)  # noqa: E731
        return LayerCache(z(NB, BS, KV, D), z(NB, BS, KV, D), z(NB, KV, D, dt=torch.float16),
                          z(NB, BS, KV, dt=torch.float16), z(T, BS, KV, D, dt=dtype))

    gpu, cpu = make("cuda"), make("cpu")
    free = list(range(NB))
    rng.shuffle(free)
    tables, done = [[] for _ in range(T)], [0] * T
    for step in range(25):
        slots, tslots, flush, n_rows = [], [], [], 0
        for s in range(T):
            n = rng.choice([1, 1, 1, 5, 16, 23])
            if done[s] + n > 160:
                continue
            start, stop = done[s], done[s] + n
            while len(tables[s]) * BS < stop:
                tables[s].append(free.pop())
            ts, fl = channel_write_plan(tables[s], s, start, stop, n_rows, BS)
            slots += [tables[s][p // BS] * BS + p % BS for p in range(start, stop)]
            tslots += ts
            flush += fl
            done[s] = stop
            n_rows += n
        qkv = torch.randn(n_rows, 3 * KV * D, dtype=dtype) * 4  # k and v as strided views, like the model's
        k = qkv[:, KV * D: 2 * KV * D].view(n_rows, KV, D)
        v = qkv[:, 2 * KV * D:].view(n_rows, KV, D)
        for cache, dev in ((cpu, "cpu"), (gpu, "cuda")):
            meta = AttentionMetadata(slot_mapping=torch.tensor(slots, device=dev), block_size=BS,
                                     kv_tail_slots=torch.tensor(tslots, device=dev),
                                     kv_flush=torch.tensor(flush, dtype=torch.int32, device=dev).view(-1, 4))
            qkv_d = qkv.to(dev)
            write_kv_channel(qkv_d[:, KV * D: 2 * KV * D].view(n_rows, KV, D),
                             qkv_d[:, 2 * KV * D:].view(n_rows, KV, D), cache, meta)
    for name in ("k_scale", "v_scale", "k_tail"):
        assert torch.equal(getattr(gpu, name).cpu(), getattr(cpu, name)), name
    for name in ("k", "v"):  # fast-math division may round a value sitting exactly on .5 the other way
        diff = (getattr(gpu, name).cpu().int() - getattr(cpu, name).int()).abs()
        assert diff.max() <= 1 and (diff > 0).float().mean() < 1e-3, name


@pytest.mark.skipif(not HAS_CUDA, reason="needs CUDA")
@pytest.mark.parametrize("fused", [True, False])
def test_split_merge_modes_agree(fused):
    """Fused (last block merges) and two-pass merges, many launches in a row so a counter
    that is not reset between launches would show up as a wrong answer on the next one."""
    rng = random.Random(3)
    for trial in range(30):
        B = rng.randint(1, 12)
        lens = [rng.randint(1, 900) for _ in range(B)]
        q, k, v, bt, cl = make_case(B, 14, 2, 64, 16, lens, torch.float16, seed=trial)
        ref = decode_reference(q, k, v, bt, cl)
        out = paged_decode(q, k, v, bt, cl, max(lens), backend="cuda", num_splits=rng.choice([2, 5, 16]),
                           fused_merge=fused)
        assert (out.double() - ref).abs().max().item() < TOL[torch.float16], f"trial {trial}"


@pytest.mark.skipif(not HAS_CUDA, reason="needs CUDA")
def test_wave_rule_choices_are_valid():
    from pagedengine.kernels import wave_num_splits
    from pagedengine.kernels.cuda_decode import blocks_per_sm

    q = torch.empty(1, 14, 64, dtype=torch.float16, device="cuda")
    r = blocks_per_sm(q, torch.empty(1, 1, 2, 64, dtype=torch.float16, device="cuda"))
    assert 1 <= r <= 16
    assert 1 <= blocks_per_sm(q, torch.empty(1, 1, 2, 64, dtype=torch.float16, device="cuda"), tensor_cores=True) <= 16
    assert 1 <= blocks_per_sm(q, torch.empty(1, 1, 2, 64, dtype=torch.int8, device="cuda"), channel_k=True) <= 16
    for b in (1, 7, 64, 256):
        for n in (1, 17, 1000, 16384):
            s = wave_num_splits(b, 2, n, 40, r)
            assert s >= 1 and (s == 1 or n >= 16 * s)


# --------------------------------------------------------------------- engine
transformers = pytest.importorskip("transformers")


@pytest.fixture(scope="module", params=["qwen2", "llama"])
def tiny_d64(request, tmp_path_factory):
    """Like test_tiny_models but head_dim 64, which the CUDA kernel is compiled for."""
    common = dict(
        vocab_size=320, hidden_size=256, intermediate_size=256, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
        initializer_range=0.1, eos_token_id=None, bos_token_id=None, pad_token_id=0,
    )
    torch.manual_seed(0)
    if request.param == "qwen2":
        model = transformers.Qwen2ForCausalLM(transformers.Qwen2Config(tie_word_embeddings=True, **common))
    else:
        model = transformers.LlamaForCausalLM(transformers.LlamaConfig(tie_word_embeddings=False, **common))
    path = tmp_path_factory.mktemp(request.param)
    model.save_pretrained(path, safe_serialization=True)
    hf = model.to(torch.float64).eval()
    rng = random.Random(1)
    prompts = [[rng.randrange(1, 320) for _ in range(rng.randint(1, 120))] for _ in range(10)]
    max_new = [rng.randint(1, 60) for _ in prompts]
    ref = []
    with torch.no_grad():
        for p, n in zip(prompts, max_new):
            out = hf.generate(torch.tensor([p]), max_new_tokens=n, min_new_tokens=n, do_sample=False,
                              attention_mask=torch.ones(1, len(p), dtype=torch.long), pad_token_id=0)
            ref.append(out[0, len(p):].tolist())
    return path, prompts, max_new, ref


@pytest.mark.skipif(not HAS_CUDA, reason="needs CUDA")
@pytest.mark.parametrize("backend", ["triton", "cuda", "cuda+prefill", "cuda+prefill+fused", "cuda+graphs", "cuda+fused+graphs",
                                     "cuda+fused+graphs+mixed"])
@pytest.mark.parametrize("cfg", [
    dict(num_blocks=256, max_num_batched_tokens=1024, max_num_seqs=16),
    dict(num_blocks=40, max_num_batched_tokens=64, max_num_seqs=8, watermark=0.0),  # chunked + preemption
], ids=["roomy", "preempt"])
def test_engine_matches_hf(tiny_d64, backend, cfg):
    from pagedengine import LLMEngine, SamplingParams

    path, prompts, max_new, ref = tiny_d64
    decode, *extra = backend.split("+")
    engine = LLMEngine(path, device="cuda", dtype="float32", block_size=8, max_model_len=256, attn_backend=decode,
                       prefill_backend="triton" if "prefill" in extra else "torch", fused_ops="fused" in extra,
                       cuda_graphs="graphs" in extra, mixed_graphs="mixed" in extra, **cfg)
    outs = engine.generate(prompts, [SamplingParams(max_tokens=n, ignore_eos=True) for n in max_new])
    same = sum(o.token_ids == r for o, r in zip(outs, ref))
    assert same == len(ref), f"{same}/{len(ref)} prompts identical"
    if "graphs" in extra:
        assert any(t["graph"] for t in engine.step_trace), "no step replayed a graph"
    if "mixed" in extra:
        assert any(t["graph"] == "mixed" for t in engine.step_trace), "no mixed step replayed graphs"


@pytest.mark.skipif(not HAS_CUDA, reason="needs CUDA")
@pytest.mark.parametrize("graphs", [False, True])
def test_engine_tensor_cores_fp16(tiny_d64, graphs):
    """fp16 engine with the tensor-core kernel against the CUDA-core one. P is rounded to fp16 in the
    tensor-core kernel, so near-ties may flip; nearly every prompt must still agree."""
    from pagedengine import LLMEngine, SamplingParams

    path, prompts, max_new, _ = tiny_d64
    outs = {}
    for tc in (False, True):
        engine = LLMEngine(path, device="cuda", dtype="float16", block_size=16, max_model_len=256, num_blocks=256,
                           max_num_batched_tokens=1024, max_num_seqs=16, attn_backend="cuda", decode_tensor_cores=tc,
                           cuda_graphs=graphs, fused_ops=graphs)
        outs[tc] = [o.token_ids for o in engine.generate(prompts, [SamplingParams(max_tokens=n, ignore_eos=True) for n in max_new])]
    same = sum(a == b for a, b in zip(outs[False], outs[True]))
    assert same >= len(prompts) - 2, f"{same}/{len(prompts)}"


@pytest.mark.skipif(not HAS_CUDA, reason="needs CUDA")
@pytest.mark.parametrize("kv", ["int8", "int8-token"])
def test_engine_int8_backends_agree(tiny_d64, kv):
    """With an int8 cache the engine no longer matches HF exactly (that is measured, not tested,
    in check_hf_equality.py), but the gather path and the CUDA kernel read the same quantised
    cache, so in float32 they must produce the same tokens."""
    from pagedengine import LLMEngine, SamplingParams

    path, prompts, max_new, _ = tiny_d64
    outs = {}
    for backend in ("torch", "cuda"):
        engine = LLMEngine(path, device="cuda", dtype="float32", block_size=8, max_model_len=256, num_blocks=256,
                           max_num_batched_tokens=1024, max_num_seqs=16, attn_backend=backend, kv_cache_dtype=kv)
        outs[backend] = [o.token_ids for o in engine.generate(prompts, [SamplingParams(max_tokens=n, ignore_eos=True) for n in max_new])]
    assert outs["torch"] == outs["cuda"]


@pytest.mark.skipif(not HAS_CUDA, reason="needs CUDA")
@pytest.mark.parametrize("kv", ["int8", "int8-token"])
def test_graphs_int8_agree_with_eager(tiny_d64, kv):
    """Replaying captured graphs must give exactly the tokens of the same padded path run without capture.
    Against the plain eager engine only near-agreement is required: graphs pick the split length from the
    context bucket rather than the true longest context, so sums run in a different order, and with an int8
    cache a last-bit difference in K can move a value across a rounding boundary."""
    from pagedengine import LLMEngine, SamplingParams
    from pagedengine.cuda_graph import DecodeGraphRunner

    path, prompts, max_new, _ = tiny_d64
    params = [SamplingParams(max_tokens=n, ignore_eos=True) for n in max_new]
    outs = {}
    for mode in ("eager", "uncaptured", "graphs"):
        engine = LLMEngine(path, device="cuda", dtype="float32", block_size=8, max_model_len=256, num_blocks=256,
                           max_num_batched_tokens=1024, max_num_seqs=16, attn_backend="cuda", kv_cache_dtype=kv,
                           cuda_graphs=mode != "eager")
        if mode == "uncaptured":
            engine.graph_runner = DecodeGraphRunner(engine, capture=False)
        outs[mode] = [o.token_ids for o in engine.generate(prompts, params)]
    assert outs["uncaptured"] == outs["graphs"]
    same = sum(a == b for a, b in zip(outs["eager"], outs["graphs"]))
    assert same >= len(prompts) - 2, f"{same}/{len(prompts)}"
