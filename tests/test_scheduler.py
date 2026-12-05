"""Scheduler and block manager, driven without a model.

Random token ids are fine here: these tests check bookkeeping, not outputs.
"""
import random

import pytest

from pagedengine.block_manager import BlockManager
from pagedengine.config import EngineConfig
from pagedengine.scheduler import Scheduler
from pagedengine.sequence import SamplingParams, Sequence, SeqStatus


def make(prompt_len: int, max_tokens: int) -> Sequence:
    return Sequence(list(range(1, prompt_len + 1)), SamplingParams(max_tokens=max_tokens, ignore_eos=True))


def run_to_completion(sched: Scheduler, max_steps: int = 10_000) -> list[dict]:
    """Mimic the engine's post-processing with a fake model that always emits token 7."""
    trace = []
    for _ in range(max_steps):
        if not sched.has_unfinished():
            return trace
        batch = sched.schedule()
        assert batch.seqs, "scheduler stalled"
        assert batch.total_tokens <= sched.config.max_num_batched_tokens
        assert len(sched.running) <= sched.config.max_num_seqs
        for seq in batch.seqs:  # every scheduled token has a slot
            assert len(seq.block_table) * sched.bm.block_size >= seq.num_computed_tokens
        for seq, n in zip(batch.seqs, batch.num_tokens):
            seq.num_computed_tokens += n
            assert len(seq.block_table) == sched.bm.blocks_for(seq.num_computed_tokens)
        for seq in batch.seqs:
            if seq.num_computed_tokens == len(seq):
                seq.append_token(7, 0.0)
                if len(seq.output_token_ids) >= seq.params.max_tokens:
                    sched.finish(seq, "length", 0.0)
        trace.append({"tokens": batch.num_tokens, "preempted": len(batch.preempted)})
    raise AssertionError("did not finish")


def test_block_math():
    bm = BlockManager(num_blocks=10, block_size=4)
    seq = make(5, 1)
    assert bm.blocks_needed(seq, 5) == 2
    bm.allocate(seq, 5)
    assert len(seq.block_table) == 2 and bm.num_free_blocks == 8
    seq.num_computed_tokens = 5
    assert bm.blocks_needed(seq, 3) == 0  # slots 5..7 fit in block 2
    assert bm.blocks_needed(seq, 4) == 1
    bm.free(seq)
    assert bm.num_free_blocks == 10 and seq.block_table == []


def test_double_free_is_caught():
    bm = BlockManager(num_blocks=4, block_size=4)
    seq = make(4, 1)
    bm.allocate(seq, 4)
    table = list(seq.block_table)
    bm.free(seq)
    seq.block_table = table
    with pytest.raises(RuntimeError):
        bm.free(seq)


def test_chunked_prefill_respects_budget():
    cfg = EngineConfig(max_num_batched_tokens=64, max_num_seqs=8, num_blocks=100, block_size=16, device="cpu")
    sched = Scheduler(cfg, BlockManager(100, 16, watermark=0))
    sched.add(make(150, 2))
    first = sched.schedule()
    assert first.num_tokens == [64]
    assert sched.running[0].status is SeqStatus.RUNNING


def test_decodes_go_before_new_prefills():
    cfg = EngineConfig(max_num_batched_tokens=32, max_num_seqs=8, num_blocks=100, block_size=16, device="cpu")
    sched = Scheduler(cfg, BlockManager(100, 16, watermark=0))
    a = make(10, 5)
    sched.add(a)
    batch = sched.schedule()
    a.num_computed_tokens += batch.num_tokens[0]
    a.append_token(7, 0.0)
    b = make(100, 5)
    sched.add(b)
    batch = sched.schedule()
    assert batch.seqs == [a, b]
    assert batch.num_tokens == [1, 31]  # a decodes, b gets the rest of the budget


def test_preemption_recovers_and_frees_everything():
    rng = random.Random(0)
    cfg = EngineConfig(max_num_batched_tokens=64, max_num_seqs=16, num_blocks=24, block_size=4, device="cpu")
    bm = BlockManager(24, 4, watermark=0)
    sched = Scheduler(cfg, bm)
    seqs = [make(rng.randint(1, 40), rng.randint(1, 40)) for _ in range(20)]
    for s in seqs:
        sched.add(s)
    trace = run_to_completion(sched)
    assert sum(t["preempted"] for t in trace) > 0, "test should exercise preemption"
    assert all(s.status is SeqStatus.FINISHED for s in seqs)
    assert all(len(s.output_token_ids) == s.params.max_tokens for s in seqs)
    assert bm.num_free_blocks == 24


def test_oversized_request_rejected():
    cfg = EngineConfig(num_blocks=4, block_size=4, max_num_batched_tokens=64, max_num_seqs=4, device="cpu")
    sched = Scheduler(cfg, BlockManager(4, 4))
    with pytest.raises(ValueError):
        sched.add(make(10, 10))  # needs 5 blocks


def test_no_chunking_waits_for_whole_prompt():
    cfg = EngineConfig(
        max_num_batched_tokens=64, max_model_len=64, max_num_seqs=8, num_blocks=100, block_size=16,
        enable_chunked_prefill=False, device="cpu",
    )
    sched = Scheduler(cfg, BlockManager(100, 16, watermark=0))
    sched.add(make(40, 2))
    sched.add(make(40, 2))
    batch = sched.schedule()
    assert batch.num_tokens == [40]  # the second prompt does not fit and is not split
