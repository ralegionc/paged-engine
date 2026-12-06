# paged-engine

A small LLM inference engine written from scratch in about 960 lines of PyTorch, plus fused paged-attention decode kernels in **Triton** and **CUDA**. It has a **paged KV cache**, **continuous batching**, **chunked prefill** and **preemption by recomputation**. It loads real Hugging Face checkpoints (Qwen2 and Llama architectures) and checks its greedy outputs against Hugging Face **token for token**, and benchmarks itself against vLLM, FlashInfer and vLLM's kernels on the same requests and caches. On a T4, with CUDA graphs and a tensor-core decode kernel, it serves the same requests 11% faster than vLLM 0.34 run in the same session, and its decode kernel is 14% faster than FlashInfer's tensor-core decode.

The goal is not to beat vLLM. It's to build the core of one, prove it computes the same thing, and measure where the remaining gap comes from.

## How it works

```
 requests ──► Scheduler ──► ScheduledBatch ──► LLMEngine._prepare ──► CausalLM ──► Sampler
              │  token budget per step           flat varlen batch      paged        │
              │  decodes first, then prefill     slot_mapping,          attention    │
              │  chunks; preempt when blocks     block tables           (fused or    │
              │  run out                                                 SDPA)       │
              └──────────────── BlockManager ◄──── finish / preempt ◄────────────────┘
                                free-list of fixed-size KV blocks
```

| File | What it does |
|---|---|
| `block_manager.py` | Pool of fixed-size KV blocks. A sequence owns a block table. Token position `p` lives in slot `table[p // B] * B + p % B`, so memory never fragments and nothing is reserved for tokens not yet generated. |
| `scheduler.py` | Each step has a token budget. Running sequences go first (1 token if decoding, the next chunk if still prefilling), then waiting ones are admitted in arrival order, with their prompts split across steps when needed. When blocks run out, the newest running sequence is evicted and later recomputed. |
| `attention.py` | Paged attention. Decode either calls a fused kernel that reads K/V blocks in place (`attn_backend="triton"` or `"cuda"`) or, by default, gathers K/V through padded block tables into one batched SDPA call with a length mask. Prefill chunks get a causal mask shifted by how much of the sequence is already cached. |
| `kernels/` | The decode kernels (`triton_decode.py`, `csrc/paged_decode.cu`, JIT-built on first use), the split-K merge and split rule, int8 KV quantization, a Triton prefill kernel, fused add + RMSNorm and RoPE (`triton_fused.py`), and a float64 reference. |
| `model.py` | Qwen2/Llama decoder over the flat, unpadded token batch: fused QKV and gate/up projections, GQA, RoPE, RMSNorm. Numerics match HF (fp32 RMSNorm, fp32 RoPE tables). |
| `engine.py` | The step loop: schedule, build `input_ids`/`positions`/`slot_mapping`/block tables, run the model, sample only the sequences whose context is complete, retire finished ones. Records a per-step trace. |

Decode and prefill tokens share a batch. A long prompt arriving mid-stream is cut into chunks that ride along with the running decodes, instead of pausing them.

## Correctness

**Unit tests** (`pytest`, ~1 min on CPU) build tiny random Qwen2 and Llama models with `transformers`, run both in **float64**, and require identical greedy tokens under four scheduler settings:

| setting | what it stresses |
|---|---|
| roomy | plain batching |
| chunked | a 24-token budget, so every prompt is split across steps |
| preempt | a cache too small for the batch, so sequences are evicted and recomputed |
| unchunked | whole-prompt admission only |

float64 makes accidental argmax ties essentially impossible, so a mismatch there means a real indexing, masking or RoPE bug. The scheduler is also tested on its own (budget, decode priority, block accounting under random preemption, double-free detection).

**Real model** (`scripts/check_hf_equality.py`): Qwen2.5-0.5B-Instruct on real prompts. Half are ARC-Challenge questions in the chat template; half are 200 to 600 token openings of Pile documents, which span many blocks and force chunked prefill. The reference generates one prompt at a time; the engine gets all of them at once.

CPU, float32, 16 prompts of 77 to 585 tokens, 64 new tokens each ([results/equality_cpu_fp32.json](results/equality_cpu_fp32.json)):

| scheduler setting | identical outputs | engine steps | preemptions |
|---|---|---|---|
| roomy (4096-token budget) | **16 / 16** | 64 | 0 |
| chunked (64-token budget) | **16 / 16** | 129 | 0 |
| preempt (64 blocks = 1024 slots for ~5k tokens of work) | **16 / 16** | 322 | 7 |

Evicting a sequence part-way through and recomputing it later left every token unchanged. GPU results in fp32 and fp16 come from the Kaggle notebook.

## Decode attention kernels

During decode each sequence contributes one query token, so attention is a matrix-vector product over that sequence's whole KV cache. The work is almost all memory traffic: at fp16 the kernel must read 4·KV·D bytes per cached token and does very little arithmetic with them. The right yardstick is therefore **effective bandwidth**, the minimum bytes that must be read (K and V for the real tokens, q, the output) divided by GPU time, against what a plain device-to-device copy reaches on the same card (**241 GB/s on a T4**).

**Why the original path is slow.** `gather + SDPA` copies every sequence's blocks into a padded `[B, KV, L_max, D]` tensor and passes a boolean mask. With a mask and GQA, PyTorch's SDPA on Turing falls back to its math path: it casts to fp32, scales, masks and runs two fp32 matrix-vector products. `torch.profiler` shows where an 8 ms call goes (batch 64, ragged contexts up to 1,024): 44% in copies and casts, 25% in an elementwise scale, 26% in fp32 gemv, only 3% in the gather itself. Forcing the memory-efficient SDPA kernel (K/V repeated to every head) halves the time but is still 5 GB/s.

![Where the gather path spends its time](results/fig_torch_path_profile.png)

**The fused kernels.** Both read K and V straight from the block pool through the block table, never materialise a padded copy, and keep one online softmax (base 2, fp32 state) per head.

| | Triton (`triton_decode.py`) | CUDA (`csrc/paged_decode.cu`) |
|---|---|---|
| one program handles | one sequence × one KV head × one split | same |
| GQA | the G query heads sharing a KV head are one `[G, D]` tile, padded to 16 rows so `q·Kᵀ` and `p·V` are `tl.dot` | each group of D/8 threads owns a token; each thread holds 8 elements (one 16-byte load) of every one of the G heads, so K/V are read once for all G |
| reductions | inside `tl.dot` | xor-shuffles inside the thread group, then shuffles across the groups of a warp, then a small shared-memory merge across the 4 warps |
| latency hiding | autotuned tile size, warps, stages | scores for a whole chunk of tokens before one softmax update; the next chunk's K/V prefetched into registers while this one computes (Turing has no `cp.async`) |
| specialised on | G padding, D, block size (the split count is a runtime argument, see below) | dtype, cache dtype (fp16 or int8), D ∈ {64, 128}, G ≤ {1, 2, 4, 8}. ptxas: 80 to 243 registers; 3 of the 68 instantiations spill 16 bytes ([results/ptxas.txt](results/ptxas.txt)) |

**Split-K.** One sequence × one KV head is too little work to fill 40 SMs at small batch. Both kernels can split a sequence's context across programs and merge the partial `(max, sum, acc)` triples (flash-decoding). The CUDA kernel can merge in a second kernel or in the same launch: the last program of each (sequence, head) to finish, found with an atomic counter, merges all the splits. How many splits to use is chosen by a fitted cost model (below). Empty splits (a short sequence in a batch with a long one) write `-inf` and are skipped by the merge, which is one of the tested edge cases.

**Tests** (190 in all, every one passes on a T4). [tests/test_kernels.py](tests/test_kernels.py) runs every backend × fp32/fp16 × 7 head layouts (including G = 3 and 7, D = 128, 128-token blocks) × 1/3/8 splits against a float64 loop, ragged random batches, length-1 contexts, int8 caches, and both merge modes against each other. Every cache slot a sequence does not own is filled with **NaN**, so a kernel that reads one wrong slot fails loudly instead of being slightly off. Engine-level tests run tiny Qwen2 and Llama models end to end with each backend combination and require Hugging Face's tokens exactly. [tests/test_prefill.py](tests/test_prefill.py) and [tests/test_fused.py](tests/test_fused.py) cover the prefill and fused elementwise kernels.

### Results on a Tesla T4

[bench/kernel_bench.py](bench/kernel_bench.py) sweeps 3 head layouts (Qwen2.5-0.5B 14q/2kv/64, Llama-3.2-1B 32/8/64, Qwen2.5-1.5B 12/2/128), two length patterns (**uniform**: every sequence has length L; **ragged**: lengths drawn uniformly from [L/8, L]), batch 1 to 256 and context 256 to 16,384, everything that fits in 2^18 cached tokens: 102 cases. GPU time is measured with CUDA graphs and a 64 MB L2 flush before every call, so nothing is served from cache and no launch overhead is counted. Raw rows: [results/kernels_T4.json](results/kernels_T4.json).

![Effective bandwidth by batch and context](results/fig_kernel_bandwidth.png)

| | over gather + SDPA (median, range) | best effective bandwidth |
|---|---|---|
| Triton | 10.1x (2.9x to 24.0x) | 66 GB/s (27% of copy) |
| CUDA | **33.0x (4.8x to 69.6x)** | **217 GB/s (90% of copy)**, Llama heads, batch 1, 16k context |

![CUDA speed-up over the gather path](results/fig_kernel_speedup.png)

What the sweep shows:

- **Long contexts are where fusing matters most.** The gather path costs the same 2.5 to 5 GB/s everywhere, so the speed-up grows with context, up to 70x on ragged batches, where the gather path also pays for every padded slot.
- **Split-K is what makes small batches work.** At batch 1 × 16k the CUDA kernel goes from about 15 GB/s unsplit to over 200 GB/s split.
- **CUDA beats Triton by a median 2.9x** on this card (99 of 102 cases). Triton's software pipelining relies on asynchronous copies Turing does not have, and padding G up to 16 rows for `tl.dot` wastes most of the tile when G is 2 to 7.
- **Block size barely matters** from 8 to 256 tokens for either kernel, because each thread group reads whole 128- or 256-byte rows regardless.

![Block size](results/fig_kernel_block_size.png)

### Round two: what I went back to

After the first version worked I listed what was weakest about it and went after each one.

**1. An occupancy limit hidden in shared memory.** The CUDA kernel merged the partial results of its token groups through a shared-memory buffer of `[groups, G, D]` floats, about 33 KB for Qwen's G = 8 padding. That capped Qwen layouts at **one block per SM**, so a single block's memory latency was never overlapped with another's. Merging first with warp shuffles across the groups of each warp shrinks the buffer to one row per warp (1 to 17 KB). `cudaOccupancyMaxActiveBlocksPerMultiprocessor` now reports 2 blocks per SM for both Qwen layouts and 3 for Llama, and batch 64 × 4k context went from **130 to 193 GB/s**.

**2. Choosing the split count from data.** The first rule (aim for about four programs per SM) was a guess. [bench/kernel_bench.py](bench/kernel_bench.py) `--split-sweep` times the CUDA kernel at every split count from 1 to 64 on 318 cases, and [bench/fit_splits.py](bench/fit_splits.py) fits a three-parameter wave-quantization model: programs run in waves of `SMs × blocks per SM`, each wave costs the tokens of one split plus a fixed program cost, and every extra split adds a merge cost. Fitted on all three layouts, it lands 6% from the best split count on geometric mean, where never splitting is 1.58x slower on average and up to 12.8x:

| rule | mean slowdown vs best split (geometric) | worst case | cases more than 10% slow |
|---|---|---|---|
| never split | 1.58x | 12.75x | 51% |
| first rule (4 programs per SM) | 1.17x | 2.01x | 58% |
| **fitted wave model** | **1.06x** | **1.39x** | 26% |

Leave-one-layout-out, fitting on two layouts and testing on the third, gives 1.06x to 1.09x, so the model is not just memorising. In the kernel benchmark the new rule is 12% faster than the first one (geometric mean, 81 of 102 cases).

![Split rule](results/fig_split_rule.png)

The first sweep was misleading: in some cases a whole run of neighbouring split counts came out twice as slow as the counts on either side. Timings were taken in order, and a logged trace ([results/gpu_clocks.csv](results/gpu_clocks.csv)) shows why: under load the T4 sits at its 70 W power cap in 58% of samples, at 77 to 82 °C, with the SM clock at a median 1,020 MHz against a 1,590 MHz maximum. The sweep now times every case twice, each pass in a fresh random order of split counts, and keeps the faster time.

**3. Fusing the merge into the main kernel was not a win.** The single-launch merge (last program to finish merges, via an atomic counter) saves a launch, but in the benchmark the two-pass version is faster in 83 of 102 cases, by 7% on geometric mean: the last program does all the merging alone, which lengthens the tail. The engine and the split-rule fit still use the fused merge. Switching means refitting the split costs and rerunning the end-to-end benchmarks, which I have not done yet.

**4. Why Triton looked much worse in the engine than in the benchmark.** The first Triton kernel took the split count as a `constexpr` and in its autotune key, so every new split count the scheduler produced meant a new compile and a new autotuning sweep. With a compile hook ([scripts/triton_compiles.py](scripts/triton_compiles.py)) on 200 real requests: **166 kernel compiles, 12 merge compiles and 13 autotuning runs, 302.6 s**. Passing the split count as a runtime argument (`do_not_specialize`) leaves **24 compiles (2 autotuning runs × 12 configs) and 1 merge compile, 35.1 s**. End to end, Triton decode went from **572 to 2,000 output tok/s**.

**5. Against production kernels.** [bench/external.py](bench/external.py) runs FlashInfer and vLLM's kernels on the exact same caches, with the same timer. vLLM 0.34 no longer ships its CUDA `paged_attention_v1/v2`, and on a T4 it uses its Triton `unified_attention` instead, called here with the arguments vLLM's own backend passes (16 softmax segments, its split path for small batches). vLLM 0.10.2, the last version with the CUDA kernels, runs in a second environment.

| CUDA kernel here vs | time ratio, geometric mean (above 1 = ours faster) | ours faster in | at batch ≤ 4 | at batch ≥ 16 |
|---|---|---|---|---|
| vLLM 0.34 Triton unified attention | **3.37x** | 98 / 102 | 2.82x | 3.96x |
| vLLM 0.10 CUDA `paged_attention_v1` | 1.46x | 68 / 93 | 1.72x | 1.27x |
| vLLM 0.10 CUDA `paged_attention_v2` | 1.26x | 77 / 102 | 1.17x | 1.34x |
| FlashInfer 0.7.6 decode | 1.04x | 35 / 68 | 1.06x | 1.02x |
| FlashInfer 0.7.6 decode, tensor cores | **0.94x** | 30 / 102 | 0.92x | 0.95x |

So the kernel here is well ahead of what vLLM actually runs on Turing today, ahead of vLLM's old CUDA kernels, level with FlashInfer's CUDA-core decode, and **about 6% behind FlashInfer's tensor-core decode**, which wins most clearly at long context. FlashInfer's CUDA-core path refuses Qwen2.5-0.5B outright (`Unsupported group_size: 7`), so it has 68 cases instead of 102.

![Against production kernels](results/fig_external.png)

**6. Where a whole engine step goes.** [bench/step_profile.py](bench/step_profile.py) runs the ShareGPT workload, warms up, and profiles 100 steps (about 128 decodes and 100 prefill tokens each). Two lessons about the profiler first: kernels launched from a C++ extension or from Triton are not attributed to the `record_function` range around them, so for those ranges the GPU-timeline span is the honest number; and profiling slows the step, so wall time comes from a separate unprofiled window.

With the CUDA decode kernel a step took 49.5 ms, but the GPU was busy for only 20 ms of it. Decode attention was down to 5 ms. The step launched **1,318 kernels**, most of them tiny: RMSNorm written to match Hugging Face's rounding is seven kernels, RoPE about sixteen, and every residual add is one more.

So the next fix was not a faster attention kernel but fewer launches: a Triton **add + RMSNorm** kernel and a **RoPE** kernel that round at exactly the same points as the eager code (so fp32 outputs still match Hugging Face token for token, below). That cut a step to **39.7 ms and 615 kernels**.

![Engine step profile](results/fig_step_profile.png)

A fused paged **prefill** attention kernel in Triton (one launch for every chunk in the step, causal tiles skipped) was the other candidate. It is correct and tested but **slower**: 13.5 ms of GPU time per step against 3.3 ms for the existing SDPA path, so it stays off by default (`prefill_backend="triton"`). My best guess is that on Turing, without asynchronous copies, Triton's 64 × 64 tiles do not keep up with the cuBLAS matrix products SDPA uses at these chunk sizes; I have not profiled it.

**7. int8 KV cache.** With `kv_cache_dtype="int8"`, K and V are stored as int8 with one fp16 scale per (token, KV head); the CUDA kernel multiplies the K scale into the finished dot product and folds the V scale into the softmax weight. It reads about half the bytes.

- **Speed:** the kernel takes 12% less time than fp16 on geometric mean, and is up to 1.44x faster on the largest cases. That is far from 2x because the fp16 kernel is not purely DRAM-bound at these sizes. End to end it is **slower** (2,177 vs 2,896 tok/s), probably because quantizing each new K/V row is still several unfused eager kernels per layer in a step that is already launch-bound. I have not profiled that yet.
- **Accuracy is the real problem.** In fp16 only **1 of 32** prompts matches Hugging Face, against 26 to 28 with an fp16 cache, and divergences come early and at confident tokens. [scripts/int8_kv_probe.py](scripts/int8_kv_probe.py) (CPU, teacher-forced, [results/int8_kv_probe.txt](results/int8_kv_probe.txt)) finds where the error comes from:

| int8 scheme | top-1 agreement with fp32 | mean KL |
|---|---|---|
| per-token K and V (what the engine does) | 97.4% | 0.0035 |
| per-token K, exact V | 97.4% | 0.0035 |
| exact K, per-token V | 100% | 0.0000 |
| per-channel K, per-token V | 99.1% | 0.0001 |

All of the error is in K. Qwen2.5 has a bias on its K projection, which leaves a few channels much larger than the rest (the largest channel's magnitude is on average 6x the median channel's, up to 31x). A per-token scale is set by those channels and crushes the others. Per-channel K scales, as in KIVI, cut the KL 35-fold. They do not fit a paged cache that appends one token at a time without keeping the newest tokens unquantized, so that is a design change, not a flag.

**What I could not test.** Kaggle's L4 queue never started a session (over 75 minutes waiting), so everything here is Turing only. Kaggle also denies hardware counters (`ERR_NVGPUCTRPERM`), so there is no `ncu` confirmation of DRAM bytes; the bandwidth numbers are computed from the minimum byte count.

### End to end

Same engine, same 500 ShareGPT requests (103k prompt tokens, 110k output tokens), Qwen2.5-0.5B-Instruct in fp16 on one T4. vLLM 0.34 ran in its own environment on the same card and requests ([bench/throughput.py](bench/throughput.py)).

| engine | output tok/s | wall time |
|---|---|---|
| gather + SDPA (original) | 262 | 419 s |
| Triton decode | 2,000 | 55 s |
| vLLM 0.34, eager (no CUDA graphs) | 2,203 | 50 s |
| CUDA decode | 2,302 | 48 s |
| CUDA decode + fused norm and RoPE + int8 KV | 2,177 | 50 s |
| **CUDA decode + fused norm and RoPE** | **2,896** | **38 s** |
| vLLM 0.34 (CUDA graphs, torch.compile) | 3,100 | 35 s |

![Throughput](results/fig_throughput.png)

The engine is now **11x faster than where it started**, **31% faster than vLLM without CUDA graphs**, and at **93% of vLLM with them**. The profile says where the rest is: the GPU is still idle for about half of every step while Python prepares and launches kernels, which is exactly what CUDA graphs remove. (The first-round CUDA run measured 2,405 tok/s and this one 2,302 for the same configuration; on a power-capped T4, run-to-run noise of a few percent is normal.)

### CUDA graphs

On this workload 79% of steps are pure decode (one new token per sequence, no prefill). Those steps took about 20 ms each, while their GPU work was only a few milliseconds; the rest was Python preparing inputs and launching about 600 kernels. [pagedengine/cuda_graph.py](pagedengine/cuda_graph.py) records one whole decode step (embedding, every layer, final norm) as a CUDA graph and replays it with a single launch.

A graph replays fixed shapes and fixed memory addresses, so:

- **Inputs live in static buffers** that are refilled each step with one copy each for token ids, positions and slots, block tables, and context lengths.
- **Batches are padded** up to a captured size (1, 2, 4, 8, then every 8 up to the maximum). Padding rows decode a one-token context in a spare cache block that no sequence ever owns, so their K/V writes and reads touch nothing real.
- **Graphs are also keyed by context length.** The decode kernel bakes its split length into the launch, so a step whose longest context is L uses the smallest captured bucket at or above L (256, 512, ... up to the model's maximum). Splits that start past a sequence's end are empty and skipped, so a longer bucket costs a little time but stays correct.
- **The LM head runs outside the graph** on the real rows only. Keeping a `batch × vocab` logits buffer for each of the 76 graphs would have cost about 2.7 GB; their hidden states cost almost nothing.
- Steps with any prefill tokens, and batches larger than every bucket, run eagerly as before. Capturing all 76 graphs takes about 5 seconds at start-up.

Same 500 requests, with every engine run in one Kaggle session so they share the card's power cap and clocks:

| engine | output tok/s | wall time |
|---|---|---|
| vLLM 0.34, eager | 2,403 | 46 s |
| CUDA decode + fused norm and RoPE | 2,969 | 37 s |
| CUDA decode + CUDA graphs | 3,225 | 34 s |
| vLLM 0.34 (CUDA graphs, torch.compile) | 3,317 | 33 s |
| **CUDA decode + fused norm and RoPE + CUDA graphs** | **3,699** | **30 s** |

![Throughput with CUDA graphs](results/fig_throughput_graphs.png)

Graphs add **25%** on top of the fused ops, which puts the engine **12% ahead of vLLM** on this workload. The eager configuration was measured twice in the session, before and after the graph runs, at 2,964 and 2,969 tok/s, so the card's speed did not drift between them. The step profile ([results/step_profile_cuda_fused_graphs.json](results/step_profile_cuda_fused_graphs.json)) shows mean step time falling from 39.7 to 30.9 ms and the GPU busy for 65% of each step instead of 44%. GPU time per step went *up* slightly (17.6 to 20.1 ms) because padded rows and rounded-up context buckets do some wasted work; the time saved on the host is much larger. vLLM still does things this engine does not (prefix caching, sampling options, many more models), so this is a comparison of one workload, not of the two engines in general.

### Still the same tokens

[scripts/check_hf_equality.py](scripts/check_hf_equality.py) on the T4, 32 prompts of 73 to 585 tokens, 128 new tokens each, all three scheduler settings (roomy / chunked / preempt with 75 evictions):

| prompts identical to Hugging Face | gather + SDPA | Triton | CUDA | CUDA + fused ops | CUDA + fused ops + graphs | CUDA + int8 KV |
|---|---|---|---|---|---|---|
| fp32 | 32 / 32 / 32 | 32 / 32 / 32 | 32 / 32 / 32 | 32 / 32 / 32 | 32 / 32 / 32 | |
| fp16 | 28 / 27 / 27 | 25 / 27 / 30 | 26 / 28 / 27 | 28 / 26 / 28 | 28 / 27 / 24 | 1 / 1 / 1 |

In fp32 every backend, including the fused norm and RoPE kernels and the CUDA graph path with its padded batches, matches Hugging Face token for token under batching, chunking and preemption. In fp16 every backend, including the original one, drifts on a few prompts. Those divergences are at tokens where Hugging Face's own top two logits are within 0.03 of each other (0 in several cases), so a different summation order is enough to flip the argmax, and prompt 20, for instance, flips under every backend. int8 is different in kind, as above.

### Round three: tensor cores, per-channel int8, mixed graphs, a timeline

Five more changes, all measured in one Kaggle session on the same T4 ([results/round3/](results/round3/)). All 309 tests pass on the GPU.

**A tensor-core decode kernel.** In round two FlashInfer's tensor-core decode was 6% ahead of mine. The new kernel (`paged_decode_tc_kernel` in [paged_decode.cu](pagedengine/kernels/csrc/paged_decode.cu)) runs both products of attention on `mma.sync` (m16n8k8, the shape Turing has). The query heads that share one K/V head become the rows of the first product, padded to 16. The S = QK^T accumulator registers already have the layout the second product needs for P, so softmax happens in registers and P never touches shared memory. It covers fp16 with up to 8 query heads per K/V head and head size 64 or 128, and is switched on with `decode_tensor_cores=True`.

| decode kernel, geo mean over the same cases | speed-up |
|---|---|
| tensor cores vs my CUDA-core kernel (117 cases) | 1.13x, faster in 94 |
| tensor cores vs FlashInfer tensor-core decode (102 cases) | **1.14x**, faster in 74 |
| tensor cores vs FlashInfer CUDA-core decode (68 cases it accepts) | 1.20x |
| tensor cores vs vLLM 0.10 CUDA `paged_attention_v1` / `v2` | 1.69x / 1.46x |

![Against production kernels](results/round3/fig_external.png)

The win is largest with many sequences and long contexts (230 vs 169 GB/s at 256 sequences of up to 1,024 tokens). At small batches with short contexts the CUDA-core kernel is still a little faster, and on Qwen2.5-1.5B (6 query heads per K/V head) the two are level with FlashInfer.

**int8 with per-channel K.** Round two found that an int8 cache with one scale per token broke the model (1 of 32 prompts matched Hugging Face), and that all the error was in K: Qwen's K has a few channels with large outliers from the projection bias, so one scale per token wastes almost all of the 8 bits on them. Now K gets one scale per channel for each full cache block (the KIVI layout), and V keeps one per token. A channel scale needs the whole block, so each running sequence's last, unfinished block stays in fp16 in a small spare buffer; when a token fills the block, its 16 rows are quantised together and written. The write is two fused CUDA launches per layer instead of about 14 PyTorch operations.

| prompts identical to Hugging Face, fp16 (roomy / chunked / preempt) | |
|---|---|
| fp16 cache | 26 / 28 / 24 |
| int8, per-token K (round two) | 1 / 2 / 1 |
| **int8, per-channel K** | **16 / 15 / 19** |
| int8, per-channel K, with CUDA graphs | 21 / 17 / 19 |

That is most of the way back, but not all of it. Speed is still the weak part: in the kernel int8 is only 6% faster than fp16 (and 9% slower than the per-token layout, which has fewer scales to read), and end to end it is slower than fp16 (2,464 vs 2,893 tok/s eager) because the extra write work costs more than the smaller reads save at these context lengths. int8 is worth it for memory (twice the sequences in the same cache), not for speed, on this card.

**Graphs for steps with prefill.** About 21% of steps carry prompt tokens and could not be captured, because their shapes change every step. [pagedengine/piecewise.py](pagedengine/piecewise.py) captures each layer's work except attention (norms, projections, RoPE, the K/V write, the MLP) for token counts rounded up to a bucket (16 to 512), and runs attention eagerly between the pieces, the same split vLLM uses. With it 93% of steps replay from graphs instead of 79%. It did not pay off: throughput moved by -1% without tensor cores and +1% with them, inside the run-to-run noise. Steps with prefill take 40 to 100 ms against 26 ms for decode, so their cost is GPU work on many tokens, not launch overhead, and the launches it removes were a small part of them. It stays an option (`mixed_graphs=True`), off by default.

**An Nsight Systems timeline.** [bench/nsys_steps.py](bench/nsys_steps.py) marks each engine step with an NVTX range, and [bench/plot_timeline.py](bench/plot_timeline.py) reads the exported trace and draws host launches against GPU kernels for one decode step of 128 sequences:

![Timeline](results/round3/fig_timeline.png)

Eager, the step takes 26.1 ms and the GPU is busy for 14.8 ms of it (57%): 374 kernels, each launched from Python, with gaps between them. With CUDA graphs the same work (393 kernels, counting the padded rows) is 8 launch calls, and the step takes 18.3 ms with the GPU busy 84% of the time. The remaining 16% is the step's own Python (scheduling, building the inputs, sampling).

**Cleanups.** The two-pass merge is now the default; it beats the fused last-block merge by 12% (geo mean, faster in 105 of 117 cases). The split rule was refitted for it: one extra split now costs about 4 tokens of work instead of 16, so the rule splits more. The fitted rule is 1.06x slower than the best split count per case (geo mean). Its worst case is 2.16x, on Llama 1B, against 1.39x before the refit, so a few cases got worse. Holding each model out of the fit gives the same constants for two of the three models.

**End to end, same session:**

| engine | output tok/s |
|---|---|
| vLLM 0.34, eager | 2,351 |
| CUDA decode + fused ops | 2,893 |
| vLLM 0.34 (CUDA graphs, torch.compile) | 3,285 |
| fused ops + CUDA graphs | 3,496 |
| fused ops + CUDA graphs + tensor cores | 3,592 |
| **fused ops + CUDA graphs + mixed graphs + tensor cores** | **3,635** |

![Throughput, round three](results/round3/fig_throughput.png)

The best configuration is **11% faster than vLLM** in the same session. Tensor cores add 3% end to end, much less than in the kernel benchmark, because decode attention is only about a fifth of a step's GPU time at this workload's context lengths. The eager configuration was run first and last in the session (2,863 and 2,893 tok/s), so the card did not drift. In fp32, CUDA graphs with mixed graphs still match Hugging Face on 32 of 32 prompts in all three scheduler settings; in fp16 the tensor-core paths match 25 to 28 of 32, the same as the other fp16 backends.

## Benchmarks

Real ShareGPT conversations, sampled the way vLLM's own benchmark does: first human turn as the prompt, the real reply's length as the output length, `ignore_eos` so every engine does identical work. Results are in [End to end](#end-to-end) above. The Kaggle runner packs this repository into one script and runs a list of stages (tests, kernel sweeps, profiles, external baselines, throughput); every number in this README comes from [results/](results/).

## What's missing compared with vLLM

- **int8 that pays for itself in speed.** Per-channel K fixed most of the accuracy, but the write path still costs more than the smaller reads save on a T4.
- **Kernels for Ampere and newer**, where `cp.async`, bf16 and the larger m16n8k16 tensor-core shape change the trade-offs. Everything here is Turing only.
- **Prefix caching**, **speculative decoding**, **tensor parallelism**, **sampling on the GPU without a host sync per step**.

## Run it

```bash
pip install -r requirements.txt
python -m pytest
python scripts/check_hf_equality.py --model Qwen/Qwen2.5-0.5B-Instruct --dtype float32
python bench/kernel_bench.py --quick          # needs a CUDA GPU; the CUDA kernel JIT-builds on first use
python bench/kernel_bench.py --split-sweep   # then: python bench/fit_splits.py results/splits_T4.json
python bench/external.py --quick              # needs flashinfer and/or vllm installed
PAGED_ENGINE_PROFILE_RANGES=1 python bench/step_profile.py --attn-backend cuda --fused-ops
python bench/throughput.py --engine ours --attn-backend cuda --fused-ops --cuda-graphs --tensor-cores
nsys profile -t cuda,nvtx --capture-range=cudaProfilerApi --cuda-graph-trace=node -o eager python bench/nsys_steps.py --fused-ops
nsys export --type sqlite -o eager.sqlite eager.nsys-rep; python bench/plot_timeline.py eager.sqlite --labels eager
python bench/plot_kernels.py results/kernels_T4.json
```

```python
from pagedengine import LLMEngine, SamplingParams

engine = LLMEngine("Qwen/Qwen2.5-0.5B-Instruct", kv_cache_gb=1.0, attn_backend="cuda", fused_ops=True,
                   cuda_graphs=True, decode_tensor_cores=True)
out = engine.generate(["The capital of France is"], SamplingParams(max_tokens=20))
print(out[0].text)
```
