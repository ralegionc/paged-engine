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
@pytest.mark.parametrize("backend", ["triton", "cuda", "cuda+prefill", "cuda+prefill+fused", "cuda+graphs", "cuda+fused+graphs"])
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
                       cuda_graphs="graphs" in extra, **cfg)
    outs = engine.generate(prompts, [SamplingParams(max_tokens=n, ignore_eos=True) for n in max_new])
    same = sum(o.token_ids == r for o, r in zip(outs, ref))
    assert same == len(ref), f"{same}/{len(ref)} prompts identical"
    if "graphs" in extra:
        assert any(t["graph"] for t in engine.step_trace), "no step replayed a graph"


@pytest.mark.skipif(not HAS_CUDA, reason="needs CUDA")
def test_engine_int8_backends_agree(tiny_d64):
    """With an int8 cache the engine no longer matches HF exactly (that is measured, not tested,
    in check_hf_equality.py), but the gather path and the CUDA kernel read the same quantised
    cache, so in float32 they must produce the same tokens."""
    from pagedengine import LLMEngine, SamplingParams

    path, prompts, max_new, _ = tiny_d64
    outs = {}
    for backend in ("torch", "cuda"):
        engine = LLMEngine(path, device="cuda", dtype="float32", block_size=8, max_model_len=256, num_blocks=256,
                           max_num_batched_tokens=1024, max_num_seqs=16, attn_backend=backend, kv_cache_dtype="int8")
        outs[backend] = [o.token_ids for o in engine.generate(prompts, [SamplingParams(max_tokens=n, ignore_eos=True) for n in max_new])]
    assert outs["torch"] == outs["cuda"]


@pytest.mark.skipif(not HAS_CUDA, reason="needs CUDA")
def test_graphs_int8_agree_with_eager(tiny_d64):
    """Graph replay with an int8 cache must give the eager path's tokens exactly."""
    from pagedengine import LLMEngine, SamplingParams

    path, prompts, max_new, _ = tiny_d64
    outs = {}
    for graphs in (False, True):
        engine = LLMEngine(path, device="cuda", dtype="float32", block_size=8, max_model_len=256, num_blocks=256,
                           max_num_batched_tokens=1024, max_num_seqs=16, attn_backend="cuda", kv_cache_dtype="int8",
                           cuda_graphs=graphs)
        outs[graphs] = [o.token_ids for o in engine.generate(prompts, [SamplingParams(max_tokens=n, ignore_eos=True) for n in max_new])]
    assert outs[False] == outs[True]
