"""Piecewise CUDA graphs for steps that carry prefill tokens.

The decode graphs (cuda_graph.py) cover whole steps, but only pure-decode ones:
a step with prefill chunks has attention whose shape depends on every chunk's
length and position, which a graph cannot replay. The rest of the step (embedding,
projections, RoPE, the cache write, norms, MLPs) depends only on the number of
tokens. So, as vLLM does, the model is cut at attention: for each token-count
bucket, layer i's "piece" (the previous layer's output projection, norm and MLP,
then this layer's norm, projections, RoPE and cache write) is one graph, and
attention runs eagerly in between, reading q from and writing its output to
static buffers.

Pieces pass values through fixed buffers (residual, q, attention output), so the
graphs hold no live memory of their own and can share one pool. Padding rows
write their K/V to the scratch block, like the decode graphs' padding rows.

Needs fused_ops (the residual stream is carried separately there) and an fp16/fp32
cache.
"""
from __future__ import annotations

import time

import torch

from .attention import AttentionMetadata, paged_attention


def token_buckets(max_tokens: int, cap: int = 512) -> list[int]:
    """16, 32, 48, 64, then every 32 to 256, every 64 to `cap`. Steps with more tokens than the largest
    bucket run eagerly: their GPU work dwarfs the launch overhead, and padding them would cost more."""
    sizes = [16, 32, 48, 64] + list(range(96, 257, 32)) + list(range(320, cap + 1, 64))
    out = [s for s in sizes if s < max_tokens]
    if max_tokens <= cap:
        out.append(max_tokens)
    return sorted(set(out))


class MixedGraphRunner:
    def __init__(self, engine, capture: bool = True, sizes: list[int] | None = None) -> None:
        cfg = engine.config
        self.model = engine.model
        self.kv_caches = engine.kv_caches
        self.block_size = cfg.block_size
        self.sizes = sizes or token_buckets(cfg.max_num_batched_tokens)
        self.capture = capture
        mc = engine.model_config
        n, dev, dt = self.sizes[-1], engine.device, engine.dtype
        self.scratch_slot = engine.scratch_block * cfg.block_size
        self.ids = torch.zeros(n, dtype=torch.long, device=dev)
        self.pos = torch.zeros(n, dtype=torch.long, device=dev)
        self.slots = torch.full((n,), self.scratch_slot, dtype=torch.long, device=dev)
        self.res = torch.zeros(n, mc.hidden_size, dtype=dt, device=dev)
        self.q = torch.zeros(n, mc.num_heads, mc.head_dim, dtype=dt, device=dev)
        self.o = torch.zeros(n, mc.num_heads, mc.head_dim, dtype=dt, device=dev)
        self.out = torch.zeros(n, mc.hidden_size, dtype=dt, device=dev)
        self.num_layers = mc.num_layers
        self.graphs: dict[tuple[int, int], torch.cuda.CUDAGraph] = {}
        self.capture_seconds = 0.0
        if capture:
            with torch.inference_mode():
                self._capture_all(dev)

    def bucket(self, n: int) -> int | None:
        return next((s for s in self.sizes if s >= n), None)

    # ------------------------------------------------------------------ pieces
    def _piece(self, i: int, b: int) -> None:
        """Piece i of a b-token step. 0: embedding to layer 0's cache write; i in 1..L-1: layer i-1's
        output projection and MLP to layer i's cache write; L: layer L-1's tail and the final norm."""
        from .kernels.triton_fused import add_rmsnorm

        m = self.model
        layers, eps = m.layers, m.norm.eps
        meta = AttentionMetadata(slot_mapping=self.slots[:b], block_size=self.block_size)
        if i == 0:
            res, h = add_rmsnorm(m.embed_tokens(self.ids[:b]), None, layers[0].input_layernorm.weight, eps)
        else:
            prev = layers[i - 1]
            a = prev.self_attn.post(self.o[:b])
            res, h = add_rmsnorm(self.res[:b], a, prev.post_attention_layernorm.weight, eps)
            nxt = layers[i].input_layernorm.weight if i < self.num_layers else m.norm.weight
            res, h = add_rmsnorm(res, prev.mlp(h), nxt, eps)
        if i == self.num_layers:
            self.out[:b].copy_(h)
            return
        self.res[:b].copy_(res)
        q = layers[i].self_attn.pre(h, self.pos[:b], m.rope, self.kv_caches[i], meta, fused=True)
        self.q[:b].copy_(q)

    def _capture_all(self, dev) -> None:
        t0 = time.perf_counter()
        pool = torch.cuda.graph_pool_handle()
        for b in reversed(self.sizes):
            for i in range(self.num_layers + 1):
                side = torch.cuda.Stream(dev)
                side.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.stream(side):
                    for _ in range(2):
                        self._piece(i, b)
                torch.cuda.current_stream(dev).wait_stream(side)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=pool):
                    self._piece(i, b)
                self.graphs[(b, i)] = g
        torch.cuda.synchronize(dev)
        self.capture_seconds = time.perf_counter() - t0

    # --------------------------------------------------------------------- run
    def run(self, input_ids: torch.Tensor, positions: torch.Tensor, meta: AttentionMetadata) -> torch.Tensor | None:
        """Final hidden states [n, hidden] for a prepared batch, or None if it is bigger than every bucket."""
        n = input_ids.shape[0]
        b = self.bucket(n)
        if b is None:
            return None
        self.ids[:n].copy_(input_ids)
        self.pos[:n].copy_(positions)
        self.slots[:n].copy_(meta.slot_mapping)
        if b > n:
            self.slots[n:b].fill_(self.scratch_slot)  # padding rows must never write a real block
        for i in range(self.num_layers + 1):
            if self.capture:
                self.graphs[(b, i)].replay()
            else:
                self._piece(i, b)
            if i < self.num_layers:
                paged_attention(self.q[:n], self.kv_caches[i], meta, out=self.o[:n])
        return self.out[:n]
