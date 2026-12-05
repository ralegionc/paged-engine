"""The engine loop: schedule, build the flat batch, run the model, sample, retire."""
from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from .attention import AttentionMetadata, LayerCache, PrefillChunk
from .block_manager import BlockManager
from .config import EngineConfig, ModelConfig
from .model import load_model
from .scheduler import ScheduledBatch, Scheduler
from .sequence import SamplingParams, Sequence


@dataclass
class RequestOutput:
    request_id: str
    prompt_token_ids: list[int]
    token_ids: list[int]
    text: str | None
    finish_reason: str | None
    num_preemptions: int
    arrival_time: float
    first_token_time: float | None
    finish_time: float | None

    @property
    def ttft(self) -> float | None:
        return None if self.first_token_time is None else self.first_token_time - self.arrival_time

    @property
    def tpot(self) -> float | None:
        if self.finish_time is None or self.first_token_time is None or len(self.token_ids) < 2:
            return None
        return (self.finish_time - self.first_token_time) / (len(self.token_ids) - 1)


def resolve_model_path(model: str | Path) -> Path:
    p = Path(model)
    if p.exists():
        return p
    from huggingface_hub import snapshot_download

    patterns = ["*.json", "*.safetensors", "*.txt", "*.model", "tokenizer*"]
    try:
        return Path(snapshot_download(str(model), allow_patterns=patterns, local_files_only=True))
    except Exception:
        return Path(snapshot_download(str(model), allow_patterns=patterns))


class Sampler:
    def __call__(self, logits: torch.Tensor, seqs: list[Sequence]) -> list[int]:
        tokens = logits.argmax(dim=-1)
        for i, seq in enumerate(seqs):
            p = seq.params
            if p.temperature <= 0:
                continue
            row = logits[i] / p.temperature
            if p.top_k > 0:
                kth = torch.topk(row, min(p.top_k, row.numel())).values[-1]
                row = row.masked_fill(row < kth, float("-inf"))
            if p.top_p < 1.0:
                sorted_logits, order = row.sort(descending=True)
                cum = sorted_logits.softmax(-1).cumsum(-1)
                drop = cum - sorted_logits.softmax(-1) > p.top_p  # keep the token that crosses top_p
                row = row.scatter(0, order[drop], float("-inf"))
            tokens[i] = torch.multinomial(row.softmax(-1), 1, generator=seq.generator)[0]
        return tokens.tolist()


@dataclass
class _ModelInputs:
    input_ids: torch.Tensor
    positions: torch.Tensor
    meta: AttentionMetadata
    sample_idx: torch.Tensor
    sample_seqs: list[Sequence]
    num_prefill_tokens: int
    num_decode_tokens: int


class LLMEngine:
    def __init__(self, model: str | Path, config: EngineConfig | None = None, **overrides) -> None:
        cfg = dataclasses.replace(config or EngineConfig(), **overrides)
        self.config = cfg
        self.model_path = resolve_model_path(model)
        self.model_config = ModelConfig.from_pretrained(self.model_path)
        cfg.validate(self.model_config)
        self.device = torch.device(cfg.device)
        self.dtype = cfg.torch_dtype()
        torch.manual_seed(cfg.seed)

        mc = self.model_config
        self.model = load_model(self.model_path, mc, self.device, self.dtype, cfg.max_model_len)
        self.model.fused = cfg.fused_ops

        int8 = cfg.kv_cache_dtype == "int8"
        # int8 rows carry a 2-byte fp16 scale per (token, KV head).
        bytes_per_row = mc.head_dim + 2 if int8 else mc.head_dim * self.dtype.itemsize
        bytes_per_block = 2 * mc.num_layers * cfg.block_size * mc.num_kv_heads * bytes_per_row
        num_blocks = cfg.num_blocks or int(cfg.kv_cache_gb * 1024**3 // bytes_per_block)
        # One extra block that no sequence ever owns: padding rows of a CUDA-graph decode batch write
        # and read there, so a fixed-shape batch never touches a real sequence's cache.
        self.scratch_block = num_blocks
        shape = (num_blocks + 1, cfg.block_size, mc.num_kv_heads, mc.head_dim)
        cache_dtype = torch.int8 if int8 else self.dtype

        # Zeros, not empty: padded decode slots are masked, but 0 * NaN would still poison the output.
        def zeros(*s, dtype=cache_dtype):
            return torch.zeros(s, dtype=dtype, device=self.device)

        self.kv_caches = [
            LayerCache(zeros(*shape), zeros(*shape),
                       zeros(*shape[:3], dtype=torch.float16) if int8 else None,
                       zeros(*shape[:3], dtype=torch.float16) if int8 else None)
            for _ in range(mc.num_layers)
        ]
        self.block_manager = BlockManager(num_blocks, cfg.block_size, cfg.watermark)
        self.scheduler = Scheduler(cfg, self.block_manager)
        self.sampler = Sampler()
        self.eos_token_ids = frozenset(mc.eos_token_ids)
        self.step_trace: list[dict] = []
        self._tokenizer = None
        self.graph_runner = None
        if cfg.cuda_graphs:
            from .cuda_graph import DecodeGraphRunner

            self.graph_runner = DecodeGraphRunner(self)

    # ------------------------------------------------------------------ requests
    @property
    def tokenizer(self):
        if self._tokenizer is None:
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        return self._tokenizer

    def add_request(
        self,
        prompt: str | list[int],
        params: SamplingParams | None = None,
        request_id: str | None = None,
        arrival_time: float | None = None,
    ) -> Sequence:
        params = params or SamplingParams()
        token_ids = self.tokenizer.encode(prompt) if isinstance(prompt, str) else list(prompt)
        seq = Sequence(token_ids, params, request_id, arrival_time)
        if params.temperature > 0:
            seed = params.seed if params.seed is not None else self.config.seed + seq.seq_id
            seq.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.scheduler.add(seq)
        return seq

    def has_unfinished_requests(self) -> bool:
        return self.scheduler.has_unfinished()

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        params: SamplingParams | list[SamplingParams] | None = None,
        detokenize: bool | None = None,
    ) -> list[RequestOutput]:
        if not isinstance(params, list):
            params = [params or SamplingParams()] * len(prompts)
        seqs = [self.add_request(p, sp) for p, sp in zip(prompts, params)]
        while self.has_unfinished_requests():
            self.step()
        if detokenize is None:
            detokenize = bool(prompts) and isinstance(prompts[0], str)
        return [self.output(s, detokenize) for s in seqs]

    def output(self, seq: Sequence, detokenize: bool = False) -> RequestOutput:
        text = self.tokenizer.decode(seq.output_token_ids, skip_special_tokens=True) if detokenize else None
        return RequestOutput(
            request_id=seq.request_id,
            prompt_token_ids=seq.prompt_token_ids,
            token_ids=list(seq.output_token_ids),
            text=text,
            finish_reason=seq.finish_reason,
            num_preemptions=seq.num_preemptions,
            arrival_time=seq.arrival_time,
            first_token_time=seq.token_times[0] if seq.token_times else None,
            finish_time=seq.finish_time,
        )

    # ---------------------------------------------------------------------- step
    @torch.inference_mode()
    def step(self) -> list[Sequence]:
        """Run one scheduler iteration. Returns the sequences that finished in it."""
        t0 = time.perf_counter()
        batch = self.scheduler.schedule()
        if not batch.seqs:
            if self.scheduler.has_unfinished():
                raise RuntimeError("scheduler made no progress: the KV cache is too small for any waiting request")
            return []

        hidden = None
        if self.graph_runner is not None and all(n == 1 for n in batch.num_tokens):
            # Pure decode: every sequence's whole context is cached after this step, so every row samples.
            hidden = self.graph_runner.run(batch.seqs)
        used_graph = hidden is not None
        if used_graph:
            t_prepared = time.perf_counter()
            sample_seqs, n_prefill, n_decode = batch.seqs, 0, len(batch.seqs)
            logits = self.model.compute_logits(hidden)
        else:
            inputs = self._prepare(batch)
            t_prepared = time.perf_counter()
            sample_seqs, n_prefill, n_decode = inputs.sample_seqs, inputs.num_prefill_tokens, inputs.num_decode_tokens
            hidden = self.model(inputs.input_ids, inputs.positions, self.kv_caches, inputs.meta)
            logits = self.model.compute_logits(hidden[inputs.sample_idx]) if sample_seqs else None
        next_tokens: list[int] = self.sampler(logits, sample_seqs) if sample_seqs else []  # .tolist() syncs
        now = time.perf_counter()

        for seq, n in zip(batch.seqs, batch.num_tokens):
            seq.num_computed_tokens += n
        finished = []
        for seq, token in zip(sample_seqs, next_tokens):
            seq.append_token(token, now)
            reason = self._stop_reason(seq)
            if reason is not None:
                self.scheduler.finish(seq, reason, now)
                finished.append(seq)

        self.step_trace.append(
            {
                "start": t0,
                "duration": now - t0,
                "schedule_prepare": t_prepared - t0,  # host-side work before the model runs
                "num_seqs": len(batch.seqs),
                "prefill_tokens": n_prefill,
                "decode_tokens": n_decode,
                "graph": used_graph,
                "preempted": len(batch.preempted),
                "free_blocks": self.block_manager.num_free_blocks,
                "waiting": len(self.scheduler.waiting),
            }
        )
        return finished

    def _stop_reason(self, seq: Sequence) -> str | None:
        p, token = seq.params, seq.last_token_id
        if not p.ignore_eos and token in self.eos_token_ids:
            return "stop"
        if token in p.stop_token_ids:
            return "stop"
        if len(seq.output_token_ids) >= p.max_tokens or len(seq) >= self.config.max_model_len:
            return "length"
        return None

    def _prepare(self, batch: ScheduledBatch) -> _ModelInputs:
        bs = self.config.block_size
        dev = self.device
        ids: list[int] = []
        positions: list[int] = []
        slots: list[int] = []
        dec_idx: list[int] = []
        dec_tables: list[list[int]] = []
        dec_lens: list[int] = []
        chunks: list[PrefillChunk] = []
        chunk_tables: list[list[int]] = []
        sample_idx: list[int] = []
        sample_seqs: list[Sequence] = []
        cursor = n_prefill = 0

        for seq, n in zip(batch.seqs, batch.num_tokens):
            start = seq.num_computed_tokens
            stop = start + n
            ids.extend(seq.token_ids(start, stop))
            positions.extend(range(start, stop))
            table = seq.block_table
            slots.extend(table[p // bs] * bs + p % bs for p in range(start, stop))
            if n == 1:
                dec_idx.append(cursor)
                dec_tables.append(table[: -(-stop // bs)])
                dec_lens.append(stop)
            else:
                n_prefill += n
                host_blocks = table[: -(-stop // bs)]
                blocks = torch.tensor(host_blocks, dtype=torch.long, device=dev) if self.config.prefill_backend == "torch" else None
                chunks.append(PrefillChunk(cursor, n, stop, blocks))
                chunk_tables.append(host_blocks)
            if stop == len(seq):  # the whole sequence is now in the cache: sample its next token
                sample_idx.append(cursor + n - 1)
                sample_seqs.append(seq)
            cursor += n

        meta = AttentionMetadata(
            slot_mapping=torch.tensor(slots, dtype=torch.long, device=dev),
            block_size=bs,
            prefill_chunks=tuple(chunks),
            prefill_backend=self.config.prefill_backend,
        )
        if chunks and self.config.prefill_backend == "triton":
            from .kernels.triton_prefill import PrefillBatch

            meta.prefill_batch = PrefillBatch(chunks, chunk_tables, dev)
        if dec_idx:
            width = max(len(t) for t in dec_tables)
            padded = [t + [0] * (width - len(t)) for t in dec_tables]
            meta.decode_token_idx = torch.tensor(dec_idx, dtype=torch.long, device=dev)
            index_dtype = torch.long if self.config.attn_backend == "torch" else torch.int32
            meta.decode_block_tables = torch.tensor(padded, dtype=index_dtype, device=dev)
            meta.decode_context_lens = torch.tensor(dec_lens, dtype=index_dtype, device=dev)
            meta.decode_max_len = max(dec_lens)
            meta.decode_backend = self.config.attn_backend

        return _ModelInputs(
            input_ids=torch.tensor(ids, dtype=torch.long, device=dev),
            positions=torch.tensor(positions, dtype=torch.long, device=dev),
            meta=meta,
            sample_idx=torch.tensor(sample_idx, dtype=torch.long, device=dev),
            sample_seqs=sample_seqs,
            num_prefill_tokens=n_prefill,
            num_decode_tokens=len(dec_idx),
        )
