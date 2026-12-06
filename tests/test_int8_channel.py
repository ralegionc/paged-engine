"""The per-channel int8 KV layout: bookkeeping on CPU, then in the engine.

K is quantised per (block, KV head, channel) once a block is full; until then a
sequence's newest tokens wait unquantised in a tail block. These tests check that
whatever the chunking, the cache always reads back as "every full block quantised
from its exact rows, the unfinished block exact".
"""
import random

import pytest
import torch

from pagedengine.attention import AttentionMetadata, LayerCache, channel_write_plan, write_kv
from pagedengine.kernels import dequantize_k_channel, quantize_k_channel


def _cache(num_blocks, bs, kv, d, tails, dtype=torch.float64):
    z = lambda *s, dt=torch.int8: torch.zeros(s, dtype=dt)  # noqa: E731
    return LayerCache(z(num_blocks, bs, kv, d), z(num_blocks, bs, kv, d), z(num_blocks, kv, d, dt=torch.float16),
                      z(num_blocks, bs, kv, d, dt=torch.float16).sum(-1), z(tails, bs, kv, d, dt=dtype))


@pytest.mark.parametrize("bs", [4, 16])
def test_any_chunking_reads_back_exactly(bs):
    """Two sequences written in random chunk sizes, interleaved in the same batches."""
    rng = random.Random(bs)
    KV, D, T = 2, 8, 70
    cache = _cache(64, bs, KV, D, tails=3)
    gen = torch.Generator().manual_seed(0)
    k_all = [torch.randn(T, KV, D, generator=gen, dtype=torch.float64) * torch.linspace(0.1, 20, D) for _ in range(2)]
    v_all = [torch.randn(T, KV, D, generator=gen, dtype=torch.float64) for _ in range(2)]
    free = list(range(64))
    rng.shuffle(free)
    tables, tails, done = [[], []], [2, 0], [0, 0]
    while min(done) < T:
        ks, vs, slots, tslots, flush = [], [], [], [], []
        cursor = 0
        for s in range(2):
            if done[s] == T:
                continue
            n = min(T - done[s], rng.choice([1, 1, 2, 3, bs - 1, bs, bs + 1, 2 * bs + 3]))
            start, stop = done[s], done[s] + n
            while len(tables[s]) * bs < stop:
                tables[s].append(free.pop())
            ts, fl = channel_write_plan(tables[s], tails[s], start, stop, cursor, bs)
            ks.append(k_all[s][start:stop])
            vs.append(v_all[s][start:stop])
            slots += [tables[s][p // bs] * bs + p % bs for p in range(start, stop)]
            tslots += ts
            flush += fl
            done[s] = stop
            cursor += n
        meta = AttentionMetadata(slot_mapping=torch.tensor(slots), block_size=bs,
                                 kv_tail_slots=torch.tensor(tslots), kv_flush=torch.tensor(flush, dtype=torch.int32).view(-1, 4))
        write_kv(torch.cat(ks), torch.cat(vs), cache, meta.slot_mapping, meta)
        for s in range(2):  # read back and compare with quantising the exact rows in one go
            n = done[s]
            blocks = torch.tensor(tables[s][: -(-n // bs)])
            k = dequantize_k_channel(cache.k, cache.k_scale, torch.float64, cache.k_tail, torch.tensor(tails[s]),
                                     torch.tensor(n), blocks).reshape(-1, KV, D)[:n]
            full = n // bs * bs
            exact = k_all[s][:n]
            if full:
                q8, sc = quantize_k_channel(exact[:full].reshape(-1, bs, KV, D))
                want = (q8.double() * sc.double()[:, None]).reshape(-1, KV, D)
                assert torch.equal(k[:full], want), f"seq {s}: quantised blocks differ at length {n}"
            assert torch.equal(k[full:], exact[full:]), f"seq {s}: tail rows differ at length {n}"


transformers = pytest.importorskip("transformers")
from pagedengine import LLMEngine, SamplingParams  # noqa: E402
from test_tiny_models import CONFIGS, _build  # noqa: E402


@pytest.fixture(scope="module", params=["qwen2", "llama"])
def setup(request, tmp_path_factory):
    path, hf = _build(tmp_path_factory, request.param)
    rng = random.Random(1)
    prompts = [[rng.randrange(1, 320) for _ in range(rng.randint(1, 50))] for _ in range(10)]
    max_new = [rng.randint(1, 30) for _ in prompts]
    ref = []
    with torch.no_grad():
        for p, n in zip(prompts, max_new):
            out = hf.generate(torch.tensor([p]), max_new_tokens=n, min_new_tokens=n, do_sample=False,
                              attention_mask=torch.ones(1, len(p), dtype=torch.long), pad_token_id=0)
            ref.append(out[0, len(p):].tolist())
    return path, prompts, max_new, ref


def _run(path, prompts, max_new, kv, name, static=False):
    engine = LLMEngine(path, device="cpu", dtype="float64", block_size=4, max_model_len=128, kv_cache_dtype=kv,
                       **CONFIGS[name])
    if static:
        from pagedengine.cuda_graph import DecodeGraphRunner

        engine.graph_runner = DecodeGraphRunner(engine, capture=False, batch_sizes=[1, 2, 4, 6], lengths=[16, 32, 64, 128])
    outs = engine.generate(prompts, [SamplingParams(max_tokens=n, ignore_eos=True) for n in max_new])
    assert engine.block_manager.num_free_blocks == engine.block_manager.num_blocks
    if kv == "int8":
        assert len(engine.block_manager._free_tails) == engine.config.max_num_seqs  # every tail block returned
    return [o.token_ids for o in outs], engine


def test_engine_schedules_agree(setup):
    """Chunking, preemption and the padded static decode path change which step fills which block,
    never what ends up in it, so every schedule must give the same tokens."""
    path, prompts, max_new, _ = setup
    base, _ = _run(path, prompts, max_new, "int8", "roomy")
    for name in ("chunked", "preempt", "unchunked"):
        assert _run(path, prompts, max_new, "int8", name)[0] == base, name
    toks, engine = _run(path, prompts, max_new, "int8", "roomy", static=True)
    assert toks == base and any(t["graph"] for t in engine.step_trace)


def test_channel_k_tracks_hf_at_least_as_well_as_per_token(setup):
    path, prompts, max_new, ref = setup
    score = {}
    for kv in ("int8", "int8-token"):
        toks, _ = _run(path, prompts, max_new, kv, "roomy")
        score[kv] = sum(sum(a == b for a, b in zip(t, r)) for t, r in zip(toks, ref))
    assert score["int8"] >= score["int8-token"], score
