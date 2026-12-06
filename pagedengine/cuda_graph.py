"""CUDA graphs for pure-decode steps.

The step profile (bench/step_profile.py) showed the GPU idle for over half of
every step while Python launched about 600 small kernels. A CUDA graph records
one whole decode step (embedding, every layer, final norm) once and
replays it with a single launch.

A graph replays fixed shapes and fixed pointers, so:

* Inputs live in static buffers, refilled each step. The batch is padded up to
  a captured batch size; padding rows decode position 0 of a one-token context
  in a scratch block no sequence owns, so their K/V writes and reads touch
  nothing real.
* The decode kernel bakes its split length (``ceil(max_len / splits)``) into
  the launch, so graphs are also keyed by a context-length bucket: a step whose
  longest context is L uses the smallest captured bucket >= L. Splits that
  start past a sequence's end are empty and skipped, so a longer bucket is
  correct, just slightly wasteful.
* Every bucket is run once eagerly before capture, so lazy allocations (the
  split-merge counters, Triton compiles) happen outside the graph.

Steps with any prefill tokens run eagerly as before: their shapes vary too much
to capture. On the ShareGPT workload about 80% of steps are pure decode.

With ``capture=False`` the runner executes the same padded, static-buffer path
eagerly, which lets the padding and bucketing logic be tested without a GPU.
"""
from __future__ import annotations

import time

import torch

from .attention import AttentionMetadata, channel_write_plan


def batch_buckets(max_num_seqs: int) -> list[int]:
    sizes = [b for b in (1, 2, 4, 8) if b < max_num_seqs] + list(range(16, max_num_seqs, 8))
    return sorted(set(sizes + [max_num_seqs]))


def length_buckets(max_model_len: int, smallest: int = 256) -> list[int]:
    out, n = [], smallest
    while n < max_model_len:
        out.append(n)
        n *= 2
    return out + [max_model_len]


class DecodeGraphRunner:
    def __init__(self, engine, capture: bool = True, batch_sizes: list[int] | None = None,
                 lengths: list[int] | None = None) -> None:
        cfg = engine.config
        self.model = engine.model
        self.kv_caches = engine.kv_caches
        self.block_size = cfg.block_size
        self.backend = cfg.attn_backend
        self.scratch_block = engine.scratch_block
        self.batch_sizes = batch_sizes or batch_buckets(cfg.max_num_seqs)
        self.lengths = lengths or length_buckets(cfg.max_model_len)
        self.max_batch = self.batch_sizes[-1]
        self.max_blocks = -(-self.lengths[-1] // self.block_size)
        self.capture = capture
        dev = engine.device
        index_dtype = torch.long if self.backend == "torch" else torch.int32
        # ids, positions and slots share one buffer so a step needs one copy for them.
        self.tok = torch.zeros(3, self.max_batch, dtype=torch.long, device=dev)
        self.tables = torch.full((self.max_batch, self.max_blocks), self.scratch_block, dtype=index_dtype, device=dev)
        self.lens = torch.ones(self.max_batch, dtype=index_dtype, device=dev)
        self.idx = torch.arange(self.max_batch, device=dev)
        self.tok[2].fill_(self.scratch_block * self.block_size)
        self.index_dtype = index_dtype
        self.tensor_cores = cfg.decode_tensor_cores
        # Per-channel int8 caches: where each row's K goes (tail block or -1), the block it finishes (if any)
        # and its tail block. Padding rows use the scratch tail block and finish nothing.
        self.channel_k = engine.channel_k
        if self.channel_k:
            self.scratch_tail = engine.scratch_tail
            self.tail_slots = torch.full((self.max_batch,), self.scratch_tail * self.block_size, dtype=torch.long, device=dev)
            self.flush = torch.full((self.max_batch, 4), -1, dtype=torch.int32, device=dev)
            self.tails = torch.full((self.max_batch,), self.scratch_tail, dtype=index_dtype, device=dev)
        self.graphs: dict[tuple[int, int], torch.cuda.CUDAGraph] = {}
        # Each graph's output is the final hidden state [b, hidden]: small, so every graph keeps its own.
        # The LM head runs eagerly on the real rows only (graph-held logits would be b x vocab floats each).
        self.hidden: dict[tuple[int, int], torch.Tensor] = {}
        self.capture_seconds = 0.0
        if capture:
            with torch.inference_mode():
                self._capture_all(dev)

    # ------------------------------------------------------------------ shapes
    def bucket(self, n: int, max_len: int) -> tuple[int, int] | None:
        if n > self.max_batch or max_len > self.lengths[-1]:
            return None
        b = next(x for x in self.batch_sizes if x >= n)
        L = next(x for x in self.lengths if x >= max_len)
        return b, L

    def _meta(self, b: int, L: int) -> AttentionMetadata:
        return AttentionMetadata(
            slot_mapping=self.tok[2, :b], block_size=self.block_size, decode_token_idx=self.idx[:b],
            decode_block_tables=self.tables[:b, : -(-L // self.block_size)], decode_context_lens=self.lens[:b],
            decode_max_len=L, decode_backend=self.backend, decode_tensor_cores=self.tensor_cores,
            kv_tail_slots=self.tail_slots[:b] if self.channel_k else None,
            kv_flush=self.flush[:b] if self.channel_k else None,
            decode_tail_idx=self.tails[:b] if self.channel_k else None,
        )

    def _forward(self, b: int, L: int) -> torch.Tensor:
        return self.model(self.tok[0, :b], self.tok[1, :b], self.kv_caches, self._meta(b, L))

    # ----------------------------------------------------------------- capture
    def _capture_all(self, dev) -> None:
        t0 = time.perf_counter()
        pool = torch.cuda.graph_pool_handle()
        # Largest first, so later (smaller) graphs reuse the pool's blocks.
        for b in reversed(self.batch_sizes):
            for L in reversed(self.lengths):
                side = torch.cuda.Stream(dev)
                side.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.stream(side):
                    for _ in range(2):  # compiles, autotunes and lazy allocations happen here, not in the graph
                        self._forward(b, L)
                torch.cuda.current_stream(dev).wait_stream(side)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=pool):
                    self.hidden[(b, L)] = self._forward(b, L)
                self.graphs[(b, L)] = g
        torch.cuda.synchronize(dev)
        self.capture_seconds = time.perf_counter() - t0

    # --------------------------------------------------------------------- run
    def run(self, seqs) -> torch.Tensor | None:
        """One decode token for each sequence; returns final hidden states [len(seqs), hidden], or None if
        no captured bucket fits (the caller then runs the step eagerly)."""
        n = len(seqs)
        bs = self.block_size
        lens = [s.num_computed_tokens + 1 for s in seqs]
        key = self.bucket(n, max(lens))
        if key is None:
            return None
        b, L = key
        width = -(-L // bs)
        pad_slot = self.scratch_block * bs
        ids, pos, slots = [0] * b, [0] * b, [pad_slot] * b
        tables = [[self.scratch_block] * width for _ in range(b)]
        lens_b = lens + [1] * (b - n)
        for i, (s, ln) in enumerate(zip(seqs, lens)):
            p = ln - 1
            table = s.block_table
            ids[i] = s.token_ids(p, ln)[0]
            pos[i] = p
            slots[i] = table[p // bs] * bs + p % bs
            nb = -(-ln // bs)
            tables[i][:nb] = table[:nb]
        self.tok[:, :b].copy_(torch.tensor([ids, pos, slots], dtype=torch.long))
        self.tables[:b, :width].copy_(torch.tensor(tables, dtype=self.index_dtype))
        self.lens[:b].copy_(torch.tensor(lens_b, dtype=self.index_dtype))
        if self.channel_k:
            st = self.scratch_tail
            tslots, flush, tails = [st * bs] * b, [[-1, 0, 0, 0] for _ in range(b)], [st] * b
            for i, (s, ln) in enumerate(zip(seqs, lens)):
                tails[i] = s.tail_slot
                ts, fl = channel_write_plan(s.block_table, s.tail_slot, ln - 1, ln, i, bs)
                tslots[i] = ts[0]
                if fl:  # this token fills its block: quantise the block now
                    flush[i] = fl[0]
            self.tail_slots[:b].copy_(torch.tensor(tslots, dtype=torch.long))
            self.flush[:b].copy_(torch.tensor(flush, dtype=torch.int32))
            self.tails[:b].copy_(torch.tensor(tails, dtype=self.index_dtype))
        if self.capture:
            self.graphs[key].replay()
            hidden = self.hidden[key]
        else:
            hidden = self._forward(b, L)
        return hidden[:n]
