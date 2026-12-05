"""Token-for-token equality with Hugging Face on tiny random models, in float64.

float64 makes argmax ties practically impossible, so any mismatch here is a
real bug (wrong mask, wrong slot, wrong RoPE position), not rounding noise.
Each configuration stresses a different part of the scheduler.
"""
import random

import pytest
import torch

transformers = pytest.importorskip("transformers")

from pagedengine import LLMEngine, SamplingParams  # noqa: E402

CONFIGS = {
    "roomy": dict(num_blocks=256, max_num_batched_tokens=1024, max_num_seqs=16),
    "chunked": dict(num_blocks=256, max_num_batched_tokens=24, max_num_seqs=8),  # prompts split across steps
    "preempt": dict(num_blocks=24, max_num_batched_tokens=64, max_num_seqs=8, watermark=0.0),  # cache too small
    "unchunked": dict(num_blocks=256, max_num_batched_tokens=256, max_num_seqs=16, enable_chunked_prefill=False),
}


def _build(tmp_path_factory, kind: str):
    common = dict(
        vocab_size=320, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
        initializer_range=0.1, eos_token_id=None, bos_token_id=None, pad_token_id=0,
    )
    torch.manual_seed(0)
    if kind == "qwen2":
        cfg = transformers.Qwen2Config(tie_word_embeddings=True, **common)
        model = transformers.Qwen2ForCausalLM(cfg)
    else:
        cfg = transformers.LlamaConfig(tie_word_embeddings=False, attention_bias=False, **common)
        model = transformers.LlamaForCausalLM(cfg)
    path = tmp_path_factory.mktemp(kind)
    model.save_pretrained(path, safe_serialization=True)
    return path, model.to(torch.float64).eval()


@pytest.fixture(scope="module", params=["qwen2", "llama"])
def tiny(request, tmp_path_factory):
    return _build(tmp_path_factory, request.param)


@pytest.fixture(scope="module")
def prompts_and_reference(tiny):
    path, hf = tiny
    rng = random.Random(1)
    prompts = [[rng.randrange(1, 320) for _ in range(rng.randint(1, 50))] for _ in range(10)]
    max_new = [rng.randint(1, 30) for _ in prompts]
    ref = []
    with torch.no_grad():
        for p, n in zip(prompts, max_new):
            out = hf.generate(
                torch.tensor([p]), max_new_tokens=n, min_new_tokens=n, do_sample=False,
                attention_mask=torch.ones(1, len(p), dtype=torch.long), pad_token_id=0,
            )
            ref.append(out[0, len(p):].tolist())
    return path, prompts, max_new, ref


@pytest.mark.parametrize("name", list(CONFIGS))
def test_matches_hf(prompts_and_reference, name):
    path, prompts, max_new, ref = prompts_and_reference
    engine = LLMEngine(path, device="cpu", dtype="float64", block_size=4, max_model_len=128, **CONFIGS[name])
    params = [SamplingParams(max_tokens=n, ignore_eos=True) for n in max_new]
    outs = engine.generate(prompts, params)
    for i, (o, r) in enumerate(zip(outs, ref)):
        assert o.token_ids == r, f"prompt {i} diverged under config {name!r}"
    assert engine.block_manager.num_free_blocks == engine.block_manager.num_blocks
    if name == "preempt":
        assert sum(t["preempted"] for t in engine.step_trace) > 0
    if name == "chunked":
        assert max(t["prefill_tokens"] + t["decode_tokens"] for t in engine.step_trace) <= 24


def test_seeded_sampling_is_reproducible(tiny):
    path, _ = tiny
    prompts = [[5, 6, 7], [9, 10, 11, 12]]
    params = SamplingParams(max_tokens=12, temperature=0.8, top_p=0.9, top_k=50, seed=123, ignore_eos=True)
    a = LLMEngine(path, device="cpu", dtype="float64", num_blocks=64, block_size=4, max_model_len=128,
                  max_num_batched_tokens=128, max_num_seqs=8).generate(prompts, params)
    b = LLMEngine(path, device="cpu", dtype="float64", num_blocks=64, block_size=4, max_model_len=128,
                  max_num_batched_tokens=128, max_num_seqs=8).generate(prompts, params)
    assert [o.token_ids for o in a] == [o.token_ids for o in b]


@pytest.mark.parametrize("name", ["roomy", "preempt"])
def test_static_decode_path_matches_hf(prompts_and_reference, name):
    """The CUDA-graph decode path, run eagerly: padded batches, scratch-block padding rows, static
    buffers refilled every step, context-length buckets. Must give Hugging Face's tokens exactly."""
    from pagedengine.cuda_graph import DecodeGraphRunner, batch_buckets, length_buckets

    assert batch_buckets(128)[:6] == [1, 2, 4, 8, 16, 24] and batch_buckets(128)[-1] == 128
    assert batch_buckets(6) == [1, 2, 4, 6]
    assert length_buckets(2048) == [256, 512, 1024, 2048] and length_buckets(100) == [100]
    path, prompts, max_new, ref = prompts_and_reference
    engine = LLMEngine(path, device="cpu", dtype="float64", block_size=4, max_model_len=128, **CONFIGS[name])
    # Small buckets so most steps are padded (3 sequences run as 4, a 33-token context as 64).
    engine.graph_runner = DecodeGraphRunner(engine, capture=False, batch_sizes=[1, 2, 4, 6], lengths=[16, 32, 64, 128])
    params = [SamplingParams(max_tokens=n, ignore_eos=True) for n in max_new]
    outs = engine.generate(prompts, params)
    for i, (o, r) in enumerate(zip(outs, ref)):
        assert o.token_ids == r, f"prompt {i} diverged on the static decode path under {name!r}"
    graph_steps = [t for t in engine.step_trace if t["graph"]]
    assert graph_steps and any(t["num_seqs"] not in (1, 2, 4, 6) for t in graph_steps)  # padding exercised
    big = [t for t in engine.step_trace if t["prefill_tokens"] == 0 and t["num_seqs"] > 6]
    assert all(not t["graph"] for t in big)  # no bucket fits: the step falls back to the eager path
    if name == "roomy":
        assert big  # and that fallback was exercised
    assert engine.block_manager.num_free_blocks == engine.block_manager.num_blocks
