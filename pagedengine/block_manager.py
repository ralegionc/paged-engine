"""Hands out fixed-size KV-cache blocks to sequences.

The cache is one pool of ``num_blocks`` blocks of ``block_size`` token slots.
A sequence owns a list of block ids (its block table); logical token position
``p`` lives in physical slot ``block_table[p // block_size] * block_size + p % block_size``.
Blocks need not be contiguous, so memory is never fragmented and a sequence
only holds the blocks it has actually filled.
"""
from __future__ import annotations

from collections import deque

from .sequence import Sequence


class BlockManager:
    def __init__(self, num_blocks: int, block_size: int, watermark: float = 0.01, num_tails: int = 0) -> None:
        if num_blocks <= 0 or block_size <= 0:
            raise ValueError("num_blocks and block_size must be positive")
        self.num_blocks = num_blocks
        self.block_size = block_size
        # Kept free when admitting new sequences so running ones can still grow.
        self.watermark_blocks = int(watermark * num_blocks)
        self._free: deque[int] = deque(range(num_blocks))
        self._used: set[int] = set()
        # Per-channel int8 caches keep each running sequence's unfinished block unquantised in a tail
        # buffer with one block per sequence slot; a sequence holds one from its first step until it is
        # freed (finished or preempted).
        self._free_tails: deque[int] | None = deque(range(num_tails)) if num_tails else None

    @property
    def num_free_blocks(self) -> int:
        return len(self._free)

    def blocks_for(self, num_tokens: int) -> int:
        return -(-num_tokens // self.block_size)

    def blocks_needed(self, seq: Sequence, num_new_tokens: int) -> int:
        """Extra blocks ``seq`` needs to hold ``num_new_tokens`` more computed tokens."""
        total = seq.num_computed_tokens + num_new_tokens
        return max(0, self.blocks_for(total) - len(seq.block_table))

    def can_allocate(self, num_blocks: int, keep_watermark: bool = False) -> bool:
        reserve = self.watermark_blocks if keep_watermark else 0
        return len(self._free) - reserve >= num_blocks

    def allocate(self, seq: Sequence, num_new_tokens: int) -> None:
        need = self.blocks_needed(seq, num_new_tokens)
        if need > len(self._free):
            raise RuntimeError(f"out of KV blocks: need {need}, have {len(self._free)}")
        for _ in range(need):
            block = self._free.popleft()
            self._used.add(block)
            seq.block_table.append(block)
        if self._free_tails is not None and seq.tail_slot is None:
            if not self._free_tails:
                raise RuntimeError("out of tail blocks: more running sequences than max_num_seqs")
            seq.tail_slot = self._free_tails.popleft()

    def free(self, seq: Sequence) -> None:
        for block in seq.block_table:
            if block not in self._used:
                raise RuntimeError(f"double free of block {block}")
            self._used.remove(block)
            self._free.append(block)
        seq.block_table = []
        if self._free_tails is not None and seq.tail_slot is not None:
            self._free_tails.append(seq.tail_slot)
            seq.tail_slot = None
