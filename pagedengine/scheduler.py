"""Continuous batching with chunked prefill and preemption by recomputation.

Every step has a token budget (``max_num_batched_tokens``). It is spent in order:

1. Running sequences, oldest first. A decoding sequence costs 1 token; a sequence
   still part-way through its prompt gets the next chunk that fits the budget.
2. Waiting sequences, first come first served, as long as there is budget, a
   free sequence slot and KV blocks to spare above the watermark. Their prompt
   may be split across steps (chunked prefill).

If a running sequence needs a new KV block and none is free, the newest running
sequence that has not been scheduled this step is preempted: its blocks are
freed and it goes back to the front of the queue to be recomputed later. If
there is no such sequence, the one asking is preempted. Nothing is admitted
in a step that preempted, so admission cannot immediately undo the preemption.

Decode and prefill tokens share a batch, so long prompts never stall the
sequences that are already generating.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

from .block_manager import BlockManager
from .config import EngineConfig
from .sequence import Sequence, SeqStatus


@dataclass
class ScheduledBatch:
    seqs: list[Sequence] = field(default_factory=list)
    num_tokens: list[int] = field(default_factory=list)
    preempted: list[Sequence] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return sum(self.num_tokens)


class Scheduler:
    def __init__(self, config: EngineConfig, block_manager: BlockManager) -> None:
        self.config = config
        self.bm = block_manager
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []  # in admission order, oldest first

    def add(self, seq: Sequence) -> None:
        limit = self.config.max_model_len
        if len(seq) > limit:
            raise ValueError(f"prompt has {len(seq)} tokens; max_model_len is {limit}")
        worst_case = min(len(seq) + seq.params.max_tokens, limit)
        if self.bm.blocks_for(worst_case) > self.bm.num_blocks:
            raise ValueError(
                f"request may need {self.bm.blocks_for(worst_case)} blocks but the cache only has {self.bm.num_blocks}"
            )
        self.waiting.append(seq)

    def has_unfinished(self) -> bool:
        return bool(self.waiting or self.running)

    def schedule(self) -> ScheduledBatch:
        batch = ScheduledBatch()
        budget = self.config.max_num_batched_tokens
        chunked = self.config.enable_chunked_prefill

        pending = list(self.running)
        still_running: list[Sequence] = []
        while pending:
            seq = pending.pop(0)
            n = min(seq.num_uncomputed_tokens, budget)
            if n == 0:
                still_running.append(seq)  # out of budget this step; keeps its blocks
                continue
            while not self.bm.can_allocate(self.bm.blocks_needed(seq, n)):
                victim = pending.pop() if pending else seq
                self._preempt(victim)
                batch.preempted.append(victim)
                if victim is seq:
                    break
            if seq.status is not SeqStatus.RUNNING:
                break  # seq preempted itself, so nothing older is left to schedule
            self.bm.allocate(seq, n)
            batch.seqs.append(seq)
            batch.num_tokens.append(n)
            still_running.append(seq)
            budget -= n

        while self.waiting and budget > 0 and not batch.preempted:
            if len(still_running) >= self.config.max_num_seqs:
                break
            seq = self.waiting[0]
            n = seq.num_uncomputed_tokens
            if n > budget:
                if not chunked:
                    break
                n = budget
            if not self.bm.can_allocate(self.bm.blocks_needed(seq, n), keep_watermark=True):
                break
            self.waiting.popleft()
            self.bm.allocate(seq, n)
            seq.status = SeqStatus.RUNNING
            if seq.first_scheduled_time is None:
                seq.first_scheduled_time = time.perf_counter()
            batch.seqs.append(seq)
            batch.num_tokens.append(n)
            still_running.append(seq)
            budget -= n

        self.running = still_running
        return batch

    def finish(self, seq: Sequence, reason: str, now: float) -> None:
        seq.status = SeqStatus.FINISHED
        seq.finish_reason = reason
        seq.finish_time = now
        self.bm.free(seq)
        self.running.remove(seq)

    def _preempt(self, seq: Sequence) -> None:
        self.bm.free(seq)
        seq.status = SeqStatus.WAITING
        seq.num_computed_tokens = 0  # recompute prompt + generated tokens later
        seq.num_preemptions += 1
        self.waiting.appendleft(seq)
