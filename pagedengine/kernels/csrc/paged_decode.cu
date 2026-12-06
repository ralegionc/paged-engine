// Fused paged decode attention, hand-written CUDA.
//
// Two decode kernels share one epilogue:
//
// paged_decode_kernel (CUDA cores). Grid: (batch, kv_heads, splits). Block: NUM_WARPS warps.
//   A "lane group" of D/8 threads owns one token at a time: each thread holds 8
//   contiguous elements of the head dimension, so one K row is a single 16-byte
//   load per thread (fp16) and a dot product needs log2(D/8) shuffles. A warp
//   therefore works on 32/(D/8) tokens at once (4 for D=64, 2 for D=128).
//   Every query head that shares this KV head (GQA group of size G) is kept in
//   registers, so each K/V row is read from DRAM once and used G times.
//   Each lane group keeps its own online-softmax state (max, sum, accumulator)
//   in base 2. At the end the groups of a warp are merged with shuffles and the
//   warps through shared memory.
//
// paged_decode_tc_kernel (tensor cores, fp16 only, G <= 8). Same grid. Each warp
//   takes 8 tokens at a time and runs both matrix products on mma.sync m16n8k8:
//   S = Q K^T with the G query heads as the M rows (padded to 16), and O += P V
//   with P taken straight from the S accumulator registers. The operand layouts
//   are chosen so that every thread loads whole 16-byte pieces of K and V rows
//   and the softmax probabilities never leave registers (see the kernel).
//
// With more than one split the merged state is written unnormalised and combined
// either by a second kernel (two-pass, default) or by the last block to finish for
// this (sequence, KV head) (fused).
//
// int8 caches come in two layouts:
//   per token   : one fp16 scale per (token, KV head) for K and for V. The K scale
//                 multiplies the finished dot product and the V scale is folded into
//                 the softmax weight.
//   per channel : K has one fp16 scale per (block, KV head, channel), set when the
//                 block is full; V stays per token. Tokens of a sequence's last,
//                 unfinished block are kept unquantised in a small "tail" buffer of
//                 one block per running sequence (KIVI keeps a recent window in full
//                 precision for the same reason). Per-token K scales are set by a
//                 few outlier channels (Qwen2.5's K bias) and crush the others;
//                 per-channel scales do not have that problem.
// kv_flush_kernel and kv_write_kernel write new tokens into the per-channel layout.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <type_traits>
#include <vector>

namespace {

constexpr int EPT = 8;  // elements of the head dimension per thread (CUDA-core kernel)

// 8 elements kept in their storage type until used, so a prefetched chunk costs
// 4 registers per row in fp16 instead of 8.
template <typename T> struct Raw8;

template <> struct Raw8<half> {
  uint4 x;
  __device__ __forceinline__ void load(const half* p) { x = *reinterpret_cast<const uint4*>(p); }
  __device__ __forceinline__ void zero() { x = make_uint4(0, 0, 0, 0); }
  __device__ __forceinline__ void to_float(float* out) const {
    const half2* h = reinterpret_cast<const half2*>(&x);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 f = __half22float2(h[i]);
      out[2 * i] = f.x;
      out[2 * i + 1] = f.y;
    }
  }
};

template <> struct Raw8<float> {
  float4 a, b;
  __device__ __forceinline__ void load(const float* p) {
    a = *reinterpret_cast<const float4*>(p);
    b = *reinterpret_cast<const float4*>(p + 4);
  }
  __device__ __forceinline__ void zero() { a = b = make_float4(0.f, 0.f, 0.f, 0.f); }
  __device__ __forceinline__ void to_float(float* out) const {
    out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
    out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
  }
};

template <> struct Raw8<int8_t> {
  uint2 x;
  __device__ __forceinline__ void load(const int8_t* p) { x = *reinterpret_cast<const uint2*>(p); }
  __device__ __forceinline__ void zero() { x = make_uint2(0, 0); }
  __device__ __forceinline__ void to_float(float* out) const {
    const char4* c = reinterpret_cast<const char4*>(&x);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      out[4 * i] = c[i].x; out[4 * i + 1] = c[i].y; out[4 * i + 2] = c[i].z; out[4 * i + 3] = c[i].w;
    }
  }
};

// 8 K elements in the per-channel int8 layout: either int8 values plus their 8 channel
// scales, or (for a token in the unfinished last block) 8 unquantised values.
template <typename T> struct KC8;

template <> struct KC8<half> {
  uint4 a;  // 8 fp16 scales, or 8 fp16 values when tail
  uint2 b;  // 8 int8 values
  bool tail;
  __device__ __forceinline__ void load_quant(const int8_t* k, const half* s) {
    b = *reinterpret_cast<const uint2*>(k);
    a = *reinterpret_cast<const uint4*>(s);
    tail = false;
  }
  __device__ __forceinline__ void load_tail(const half* t) { a = *reinterpret_cast<const uint4*>(t); tail = true; }
  __device__ __forceinline__ void zero() { a = make_uint4(0, 0, 0, 0); b = make_uint2(0, 0); tail = true; }
  __device__ __forceinline__ void to_float(float* out) const {
    const half2* h = reinterpret_cast<const half2*>(&a);
    float f[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 x = __half22float2(h[i]);
      f[2 * i] = x.x;
      f[2 * i + 1] = x.y;
    }
    if (tail) {
#pragma unroll
      for (int e = 0; e < 8; ++e) out[e] = f[e];
    } else {
      const char4* c = reinterpret_cast<const char4*>(&b);
      out[0] = c[0].x * f[0]; out[1] = c[0].y * f[1]; out[2] = c[0].z * f[2]; out[3] = c[0].w * f[3];
      out[4] = c[1].x * f[4]; out[5] = c[1].y * f[5]; out[6] = c[1].z * f[6]; out[7] = c[1].w * f[7];
    }
  }
};

template <> struct KC8<float> {
  float4 a0, a1;  // 8 scales, or 8 values when tail
  uint2 b;
  bool tail;
  __device__ __forceinline__ void load_quant(const int8_t* k, const half* s) {
    b = *reinterpret_cast<const uint2*>(k);
    const uint4 raw = *reinterpret_cast<const uint4*>(s);
    const half2* h = reinterpret_cast<const half2*>(&raw);
    const float2 f0 = __half22float2(h[0]), f1 = __half22float2(h[1]), f2 = __half22float2(h[2]), f3 = __half22float2(h[3]);
    a0 = make_float4(f0.x, f0.y, f1.x, f1.y);
    a1 = make_float4(f2.x, f2.y, f3.x, f3.y);
    tail = false;
  }
  __device__ __forceinline__ void load_tail(const float* t) {
    a0 = *reinterpret_cast<const float4*>(t);
    a1 = *reinterpret_cast<const float4*>(t + 4);
    tail = true;
  }
  __device__ __forceinline__ void zero() { a0 = a1 = make_float4(0.f, 0.f, 0.f, 0.f); b = make_uint2(0, 0); tail = true; }
  __device__ __forceinline__ void to_float(float* out) const {
    const float f[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
    if (tail) {
#pragma unroll
      for (int e = 0; e < 8; ++e) out[e] = f[e];
    } else {
      const char4* c = reinterpret_cast<const char4*>(&b);
      out[0] = c[0].x * f[0]; out[1] = c[0].y * f[1]; out[2] = c[0].z * f[2]; out[3] = c[0].w * f[3];
      out[4] = c[1].x * f[4]; out[5] = c[1].y * f[5]; out[6] = c[1].z * f[6]; out[7] = c[1].w * f[7];
    }
  }
};

__device__ __forceinline__ float to_float(half x) { return __half2float(x); }
__device__ __forceinline__ float to_float(float x) { return x; }
template <typename T> __device__ __forceinline__ T from_float(float x);
template <> __device__ __forceinline__ half from_float<half>(float x) { return __float2half(x); }
template <> __device__ __forceinline__ float from_float<float>(float x) { return x; }

__device__ __forceinline__ float exp2_safe(float x) { return x == -INFINITY ? 0.f : exp2f(x); }

// After every warp has written (max, sum, unnormalised accumulator) for each of the MAX_G
// heads to shared memory: merge the warps, then either write the output (one split) or
// this split's partial state, and with FUSED let the last split to finish merge them all.
template <typename scalar_t, int D, int MAX_G, int NW, bool FUSED>
__device__ __forceinline__ void finish_block(float (*sm_m)[MAX_G], float (*sm_l)[MAX_G],
                                             float (*sm_acc)[MAX_G][D], int* __restrict__ counters,
                                             scalar_t* __restrict__ out, float* __restrict__ part_acc,
                                             float* __restrict__ part_m, float* __restrict__ part_l,
                                             int b, int kvh, int sp, int G, int KV, int num_splits,
                                             int q_stride_b, int q_stride_h) {
  const int H = KV * G;
  for (int idx = threadIdx.x; idx < G * D; idx += NW * 32) {
    const int g = idx / D, d = idx % D;
    float mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < NW; ++i) mx = fmaxf(mx, sm_m[i][g]);
    float lsum = 0.f, a = 0.f;
    // A split with no tokens has mx = -inf; -inf - -inf would be NaN, so skip the sum.
    if (mx != -INFINITY) {
#pragma unroll
      for (int i = 0; i < NW; ++i) {
        const float w = exp2_safe(sm_m[i][g] - mx);
        lsum += w * sm_l[i][g];
        a += w * sm_acc[i][g][d];
      }
    }
    const int h = kvh * G + g;
    if (num_splits == 1) {
      out[(long)b * q_stride_b + (long)h * q_stride_h + d] = from_float<scalar_t>(a / lsum);
    } else {
      const long row = ((long)b * H + h) * num_splits + sp;
      part_acc[row * D + d] = a;
      if (d == 0) {
        part_m[row] = mx;
        part_l[row] = lsum;
      }
    }
  }

  if constexpr (FUSED) {
    if (num_splits == 1) return;
    // The last block to finish for this (b, kvh) merges every split (threadFenceReduction pattern).
    __shared__ bool is_last;
    __threadfence();  // this block's partials are visible device-wide before it is counted
    __syncthreads();
    if (threadIdx.x == 0) {
      const int done = atomicAdd(&counters[b * KV + kvh], 1);
      is_last = done == num_splits - 1;
      if (is_last) counters[b * KV + kvh] = 0;  // ready for the next launch
    }
    __syncthreads();
    if (!is_last) return;
    __threadfence();
    for (int idx = threadIdx.x; idx < G * D; idx += NW * 32) {
      const int g = idx / D, d = idx % D, h = kvh * G + g;
      const long row0 = ((long)b * H + h) * num_splits;
      float mx = -INFINITY;
      for (int s = 0; s < num_splits; ++s) mx = fmaxf(mx, __ldcg(part_m + row0 + s));
      float lsum = 0.f, a = 0.f;
      for (int s = 0; s < num_splits; ++s) {
        const float ms = __ldcg(part_m + row0 + s);
        if (ms == -INFINITY) continue;  // empty split
        const float w = exp2f(ms - mx);
        lsum += w * __ldcg(part_l + row0 + s);
        a += w * __ldcg(part_acc + (row0 + s) * D + d);
      }
      out[(long)b * q_stride_b + (long)h * q_stride_h + d] = from_float<scalar_t>(a / lsum);
    }
  }
}

template <typename scalar_t, typename cache_t, int D, int MAX_G, int NUM_WARPS, int UNROLL, bool FUSED_MERGE, bool KCH>
__global__ void __launch_bounds__(NUM_WARPS * 32)
paged_decode_kernel(
    const scalar_t* __restrict__ q,        // [B, H, D], row stride q_stride_b / q_stride_h
    const cache_t* __restrict__ k_cache,   // [num_blocks, block_size, KV, D]
    const cache_t* __restrict__ v_cache,
    const half* __restrict__ k_scales,     // int8: [num_blocks, block_size, KV] (per token) or [num_blocks, KV, D] (KCH)
    const half* __restrict__ v_scales,     // int8: [num_blocks, block_size, KV]
    const scalar_t* __restrict__ k_tail,   // KCH: [num_tails, block_size, KV, D], the unfinished last blocks
    const int* __restrict__ tail_idx,      // KCH: [B] tail block of each sequence
    int* __restrict__ counters,            // [B, KV], zero between launches (fused merge)
    const int* __restrict__ block_tables,  // [B, bt_stride]
    const int* __restrict__ context_lens,  // [B]
    scalar_t* __restrict__ out,            // [B, H, D] (used when num_splits == 1)
    float* __restrict__ part_acc,          // [B, H, S, D]
    float* __restrict__ part_m,            // [B, H, S]
    float* __restrict__ part_l,
    int q_stride_b, int q_stride_h, int bt_stride, int G, int block_size,
    int tokens_per_split, int num_splits, float scale_log2) {
  constexpr int TPT = D / EPT;              // threads per token (lane group size)
  constexpr int GROUPS_PER_WARP = 32 / TPT;
  constexpr int NUM_GROUPS = NUM_WARPS * GROUPS_PER_WARP;
  constexpr int TOKENS_PER_ITER = NUM_GROUPS * UNROLL;
  constexpr bool QUANT = std::is_same<cache_t, int8_t>::value;
  static_assert(!KCH || QUANT, "per-channel K is an int8 layout");
  using KStore = typename std::conditional<KCH, KC8<scalar_t>, Raw8<cache_t>>::type;

  const int b = blockIdx.x, kvh = blockIdx.y, sp = blockIdx.z;
  const int KV = gridDim.y;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int group_in_warp = lane / TPT, sub = lane % TPT;
  const int group = warp * GROUPS_PER_WARP + group_in_warp;
  const int d0 = sub * EPT;

  const int length = context_lens[b];
  const int start = sp * tokens_per_split;
  const int end = min(start + tokens_per_split, length);
  const int full = (length / block_size) * block_size;  // KCH: tokens before this are quantised
  const int tail = KCH ? tail_idx[b] : 0;

  float qr[MAX_G][EPT];
#pragma unroll
  for (int g = 0; g < MAX_G; ++g) {
    if (g < G) {
      const scalar_t* qp = q + (long)b * q_stride_b + (long)(kvh * G + g) * q_stride_h + d0;
#pragma unroll
      for (int e = 0; e < EPT; ++e) qr[g][e] = to_float(qp[e]) * scale_log2;
    } else {
#pragma unroll
      for (int e = 0; e < EPT; ++e) qr[g][e] = 0.f;
    }
  }

  float m[MAX_G], l[MAX_G], acc[MAX_G][EPT];
#pragma unroll
  for (int g = 0; g < MAX_G; ++g) {
    m[g] = -INFINITY;
    l[g] = 0.f;
#pragma unroll
    for (int e = 0; e < EPT; ++e) acc[g][e] = 0.f;
  }

  const long tok_stride = (long)KV * D;
  const int* bt = block_tables + (long)b * bt_stride;

  // Software pipelining by hand: Turing has no cp.async, so the next chunk's K/V are
  // loaded into registers (still in storage format) while the current chunk is computed.
  KStore kc[UNROLL];
  Raw8<cache_t> vc[UNROLL];
  half ksc[UNROLL], vsc[UNROLL];  // dead code unless QUANT (ksc unless per-token K)
  bool valid[UNROLL];
  auto load_chunk = [&](int t0, KStore* kd, Raw8<cache_t>* vd, half* ks, half* vs, bool* ok) {
#pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
      const int pos = t0 + u * NUM_GROUPS + group;
      ok[u] = pos < end;
      if (ok[u]) {
        const int blk = bt[pos / block_size];
        const long slot = (long)blk * block_size + pos % block_size;
        const long off = slot * tok_stride + (long)kvh * D + d0;
        if constexpr (KCH) {
          if (pos < full)
            kd[u].load_quant(reinterpret_cast<const int8_t*>(k_cache) + off, k_scales + ((long)blk * KV + kvh) * D + d0);
          else
            kd[u].load_tail(k_tail + ((long)tail * block_size + pos % block_size) * tok_stride + (long)kvh * D + d0);
        } else {
          kd[u].load(k_cache + off);
        }
        vd[u].load(v_cache + off);
        if constexpr (QUANT) {
          if constexpr (!KCH) ks[u] = k_scales[slot * KV + kvh];
          vs[u] = v_scales[slot * KV + kvh];
        }
      } else {
        kd[u].zero();
        vd[u].zero();
        if constexpr (QUANT) ks[u] = vs[u] = __float2half(0.f);
      }
    }
  };
  load_chunk(start, kc, vc, ksc, vsc, valid);

  for (int t0 = start; t0 < end; t0 += TOKENS_PER_ITER) {
    KStore kn[UNROLL];
    Raw8<cache_t> vn[UNROLL];
    half ksn[UNROLL], vsn[UNROLL];
    bool valid_next[UNROLL];
    load_chunk(t0 + TOKENS_PER_ITER, kn, vn, ksn, vsn, valid_next);  // in flight during the math below

    float kr[UNROLL][EPT];
#pragma unroll
    for (int u = 0; u < UNROLL; ++u) kc[u].to_float(kr[u]);
    // All UNROLL x MAX_G scores first: they are independent, so the dot products and
    // shuffles of different heads and tokens overlap instead of forming one long chain.
    // Padded heads (g >= G) have q = 0 and are computed and thrown away; that is cheaper
    // than a branch that stops the loop from unrolling.
    float s[UNROLL][MAX_G];
#pragma unroll
    for (int u = 0; u < UNROLL; ++u)
#pragma unroll
      for (int g = 0; g < MAX_G; ++g) {
        float x = 0.f;
#pragma unroll
        for (int e = 0; e < EPT; ++e) x += qr[g][e] * kr[u][e];
        s[u][g] = x;
      }
#pragma unroll
    for (int off = TPT / 2; off > 0; off >>= 1)
#pragma unroll
      for (int u = 0; u < UNROLL; ++u)
#pragma unroll
        for (int g = 0; g < MAX_G; ++g) s[u][g] += __shfl_xor_sync(0xffffffff, s[u][g], off);
    if constexpr (QUANT && !KCH) {
#pragma unroll
      for (int u = 0; u < UNROLL; ++u) {
        const float ks = __half2float(ksc[u]);
#pragma unroll
        for (int g = 0; g < MAX_G; ++g) s[u][g] *= ks;
      }
    }

    if (valid[0]) {  // uniform within a lane group; no shuffles inside
    float vr[UNROLL][EPT];
#pragma unroll
    for (int u = 0; u < UNROLL; ++u) vc[u].to_float(vr[u]);
    // One max / rescale per chunk of UNROLL tokens, not one per token.
#pragma unroll
    for (int g = 0; g < MAX_G; ++g) {
      float mx = m[g];
#pragma unroll
      for (int u = 0; u < UNROLL; ++u)
        if (valid[u]) mx = fmaxf(mx, s[u][g]);
      const float alpha = exp2_safe(m[g] - mx);
      float p[UNROLL];
      float psum = 0.f;
#pragma unroll
      for (int u = 0; u < UNROLL; ++u) {
        p[u] = valid[u] ? exp2f(s[u][g] - mx) : 0.f;
        psum += p[u];
        if constexpr (QUANT) p[u] *= __half2float(vsc[u]);  // after the sum: l counts softmax weight only
      }
      l[g] = l[g] * alpha + psum;
#pragma unroll
      for (int e = 0; e < EPT; ++e) {
        float a = acc[g][e] * alpha;
#pragma unroll
        for (int u = 0; u < UNROLL; ++u) a += p[u] * vr[u][e];
        acc[g][e] = a;
      }
      m[g] = mx;
    }
    }
#pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
      kc[u] = kn[u];
      vc[u] = vn[u];
      if constexpr (QUANT) {
        ksc[u] = ksn[u];
        vsc[u] = vsn[u];
      }
      valid[u] = valid_next[u];
    }
  }

  // Merge the NUM_GROUPS partial states in two levels. First the lane groups of a warp, through
  // register shuffles (lanes with the same `sub` hold the same head-dim slice); then the warps,
  // through shared memory. Merging per group in shared memory instead needed
  // NUM_GROUPS x MAX_G x D floats (33 KB for D=64, G=8), which held occupancy to one block per SM.
#pragma unroll
  for (int off = TPT; off < 32; off <<= 1) {
#pragma unroll
    for (int g = 0; g < MAX_G; ++g) {
      const float mo = __shfl_xor_sync(0xffffffff, m[g], off);
      const float lo = __shfl_xor_sync(0xffffffff, l[g], off);
      const float mx = fmaxf(m[g], mo);
      const float wa = mx == -INFINITY ? 0.f : exp2f(m[g] - mx);  // both empty: no NaN from -inf - -inf
      const float wb = mx == -INFINITY ? 0.f : exp2f(mo - mx);
      l[g] = l[g] * wa + lo * wb;
#pragma unroll
      for (int e = 0; e < EPT; ++e) acc[g][e] = acc[g][e] * wa + __shfl_xor_sync(0xffffffff, acc[g][e], off) * wb;
      m[g] = mx;
    }
  }
  __shared__ float sm_m[NUM_WARPS][MAX_G];
  __shared__ float sm_l[NUM_WARPS][MAX_G];
  __shared__ float sm_acc[NUM_WARPS][MAX_G][D];
  if (group_in_warp == 0) {
#pragma unroll
    for (int g = 0; g < MAX_G; ++g) {
      if (sub == 0) {
        sm_m[warp][g] = m[g];
        sm_l[warp][g] = l[g];
      }
#pragma unroll
      for (int e = 0; e < EPT; ++e) sm_acc[warp][g][d0 + e] = acc[g][e];
    }
  }
  __syncthreads();
  finish_block<scalar_t, D, MAX_G, NUM_WARPS, FUSED_MERGE>(sm_m, sm_l, sm_acc, counters, out, part_acc, part_m, part_l,
                                                           b, kvh, sp, G, KV, num_splits, q_stride_b, q_stride_h);
}

// ---------------------------------------------------------------- tensor cores
__device__ __forceinline__ void mma_m16n8k8(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(b0));
}

__device__ __forceinline__ uint32_t pack_half2(float lo, float hi) {
  half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}

// Lane l of a warp is (g, c) = (l / 4, l % 4). In m16n8k8 a thread holds A at row g, columns
// 2c and 2c+1 (plus row g+8), B at rows 2c and 2c+1, column g, and C at row g, columns 2c and
// 2c+1 (plus row g+8). Rows g+8 are padding here: G <= 8 heads fill rows 0..7.
//
// S = Q K^T, per 8 tokens. A = Q (rows: heads). B = K^T, column n = token n of the 8, so
// thread (g, c) needs dimensions {2c, 2c+1} of every k-step for token g. Any order of the
// head dimension works as long as Q uses the same one, so k-step kk, column 2c+i means
// dimension c*D/4 + 2kk + i: thread (g, c) loads one contiguous quarter of token g's K row,
// and its Q registers are the same quarter of head g's query.
//
// O += P V. The S accumulator holds S[head g][tokens 2c, 2c+1], which is exactly the A operand
// layout of the second product (rows: heads, k: tokens), so P goes from S to the tensor core
// without shared memory. B = V, k = token, column n = dimension: thread (g, c) needs tokens
// 2c and 2c+1 at column g of each 8-wide n-tile. Letting n-tile nt, column g mean dimension
// g*D/8 + nt, thread (g, c) loads one contiguous eighth of the V rows of tokens 2c and 2c+1.
// The output C then holds O[head g][dimension (2c+i)*D/8 + nt].
template <int D, int NW, int UNROLL, bool FUSED_MERGE>
__global__ void __launch_bounds__(NW * 32)
paged_decode_tc_kernel(
    const half* __restrict__ q, const half* __restrict__ k_cache, const half* __restrict__ v_cache,
    int* __restrict__ counters, const int* __restrict__ block_tables, const int* __restrict__ context_lens,
    half* __restrict__ out, float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l,
    int q_stride_b, int q_stride_h, int bt_stride, int G, int block_size, int tokens_per_split, int num_splits,
    float scale_log2) {
  constexpr int KCH = D / 4;       // halves of a K row per thread
  constexpr int KW = KCH / 8;      // ... as 16-byte words
  constexpr int KSTEPS = D / 8;    // k-steps of S = Q K^T
  constexpr int VCH = D / 8;       // halves of a V row per thread
  constexpr int VW = VCH / 8;
  constexpr int NT = D / 8;        // n-tiles of O
  constexpr int TPW = 8 * UNROLL;  // tokens per warp per iteration
  constexpr int TPI = NW * TPW;
  constexpr int MAX_G = 8;

  const int b = blockIdx.x, kvh = blockIdx.y, sp = blockIdx.z, KV = gridDim.y;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane >> 2, c = lane & 3;
  const int length = context_lens[b];
  const int start = sp * tokens_per_split;
  const int end = min(start + tokens_per_split, length);

  uint32_t qa[KSTEPS];
  {
    const half* qp = q + (long)b * q_stride_b + (long)(kvh * G + g) * q_stride_h + c * KCH;
#pragma unroll
    for (int kk = 0; kk < KSTEPS; ++kk) {
      half2 h = g < G ? __halves2half2(qp[2 * kk], qp[2 * kk + 1]) : __float2half2_rn(0.f);
      qa[kk] = *reinterpret_cast<uint32_t*>(&h);
    }
  }

  float acc[NT][4];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
  float m = -INFINITY, l = 0.f;  // row g; l covers only this thread's columns until the end

  const long tok_stride = (long)KV * D;
  const int* bt = block_tables + (long)b * bt_stride;
  auto slot_of = [&](int pos) { return (long)bt[pos / block_size] * block_size + pos % block_size; };
  auto load = [&](int t0, uint4 (*kd)[KW], uint4 (*vd)[2][VW]) {
#pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
      const int pk = t0 + u * 8 + g;
      if (pk < end) {
        const uint4* p = reinterpret_cast<const uint4*>(k_cache + slot_of(pk) * tok_stride + (long)kvh * D + c * KCH);
#pragma unroll
        for (int w = 0; w < KW; ++w) kd[u][w] = p[w];
      } else {
#pragma unroll
        for (int w = 0; w < KW; ++w) kd[u][w] = make_uint4(0, 0, 0, 0);
      }
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int pv = t0 + u * 8 + 2 * c + j;
        if (pv < end) {
          const uint4* p = reinterpret_cast<const uint4*>(v_cache + slot_of(pv) * tok_stride + (long)kvh * D + g * VCH);
#pragma unroll
          for (int w = 0; w < VW; ++w) vd[u][j][w] = p[w];
        } else {
#pragma unroll
          for (int w = 0; w < VW; ++w) vd[u][j][w] = make_uint4(0, 0, 0, 0);
        }
      }
    }
  };

  int t0 = start + warp * TPW;
  uint4 kc[UNROLL][KW], vc[UNROLL][2][VW];
  load(t0, kc, vc);
  for (; t0 < end; t0 += TPI) {
    uint4 kn[UNROLL][KW], vn[UNROLL][2][VW];
    load(t0 + TPI, kn, vn);  // in flight during the math below

    float s[UNROLL][4];
#pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
      s[u][0] = s[u][1] = s[u][2] = s[u][3] = 0.f;
      const uint32_t* kw = reinterpret_cast<const uint32_t*>(kc[u]);
#pragma unroll
      for (int kk = 0; kk < KSTEPS; ++kk) mma_m16n8k8(s[u], qa[kk], 0u, kw[kk]);
    }
    float mx = m;
#pragma unroll
    for (int u = 0; u < UNROLL; ++u)
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int pos = t0 + u * 8 + 2 * c + j;
        s[u][j] = pos < end ? s[u][j] * scale_log2 : -INFINITY;
        mx = fmaxf(mx, s[u][j]);
      }
    // The 4 lanes of a quad hold row g's 8 columns. Token t0 is valid, so mx is finite.
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
    const float alpha = exp2_safe(m - mx);
    float psum = 0.f;
    uint32_t pa[UNROLL];
#pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
      const float p0 = exp2_safe(s[u][0] - mx), p1 = exp2_safe(s[u][1] - mx);
      psum += p0 + p1;
      pa[u] = pack_half2(p0, p1);
    }
    l = l * alpha + psum;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      acc[nt][0] *= alpha;
      acc[nt][1] *= alpha;
    }
#pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
      const uint32_t* v0 = reinterpret_cast<const uint32_t*>(vc[u][0]);
      const uint32_t* v1 = reinterpret_cast<const uint32_t*>(vc[u][1]);
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const uint32_t bv = __byte_perm(v0[nt / 2], v1[nt / 2], (nt & 1) ? 0x7632 : 0x5410);
        mma_m16n8k8(acc[nt], pa[u], 0u, bv);
      }
    }
    m = mx;
#pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
#pragma unroll
      for (int w = 0; w < KW; ++w) kc[u][w] = kn[u][w];
#pragma unroll
      for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int w = 0; w < VW; ++w) vc[u][j][w] = vn[u][j][w];
    }
  }
  l += __shfl_xor_sync(0xffffffff, l, 1);
  l += __shfl_xor_sync(0xffffffff, l, 2);

  __shared__ float sm_m[NW][MAX_G];
  __shared__ float sm_l[NW][MAX_G];
  __shared__ float sm_acc[NW][MAX_G][D];
  if (c == 0) {
    sm_m[warp][g] = m;
    sm_l[warp][g] = l;
  }
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    sm_acc[warp][g][(2 * c) * VCH + nt] = acc[nt][0];
    sm_acc[warp][g][(2 * c + 1) * VCH + nt] = acc[nt][1];
  }
  __syncthreads();
  finish_block<half, D, MAX_G, NW, FUSED_MERGE>(sm_m, sm_l, sm_acc, counters, out, part_acc, part_m, part_l,
                                               b, kvh, sp, G, KV, num_splits, q_stride_b, q_stride_h);
}

template <typename scalar_t, int D>
__global__ void merge_splits_kernel(scalar_t* __restrict__ out, const float* __restrict__ part_acc,
                                    const float* __restrict__ part_m, const float* __restrict__ part_l,
                                    int out_stride_b, int out_stride_h, int num_splits) {
  const int b = blockIdx.x, h = blockIdx.y, H = gridDim.y, d = threadIdx.x;
  const long row0 = ((long)b * H + h) * num_splits;
  float mx = -INFINITY;
  for (int s = 0; s < num_splits; ++s) mx = fmaxf(mx, part_m[row0 + s]);
  float lsum = 0.f, a = 0.f;
  for (int s = 0; s < num_splits; ++s) {
    if (part_m[row0 + s] == -INFINITY) continue;  // empty split: its acc and l are zero, skip them outright
    const float w = exp2f(part_m[row0 + s] - mx);
    lsum += w * part_l[row0 + s];
    a += w * part_acc[(row0 + s) * D + d];
  }
  out[(long)b * out_stride_b + (long)h * out_stride_h + d] = from_float<scalar_t>(a / lsum);
}

// ------------------------------------------------------------ cache writes (per-channel int8)
// One block per (finished cache block, KV head), one thread per channel: the block's rows come
// from the tail buffer (rows written in earlier steps) and from this step's new K rows.
template <typename scalar_t>
__global__ void kv_flush_kernel(const scalar_t* __restrict__ k_new, long k_row_stride, const scalar_t* __restrict__ k_tail,
                                int8_t* __restrict__ k_cache, half* __restrict__ k_scales, const int* __restrict__ flush,
                                int block_size) {
  const int f = blockIdx.x, kvh = blockIdx.y, KV = gridDim.y, D = blockDim.x, d = threadIdx.x;
  const int blk = flush[4 * f], tail = flush[4 * f + 1], staged = flush[4 * f + 2], src = flush[4 * f + 3];
  if (blk < 0) return;
  auto row = [&](int r) {
    return r < staged ? to_float(k_tail[(((long)tail * block_size + r) * KV + kvh) * D + d])
                      : to_float(k_new[(long)(src + r - staged) * k_row_stride + (long)kvh * D + d]);
  };
  float amax = 0.f;
  for (int r = 0; r < block_size; ++r) amax = fmaxf(amax, fabsf(row(r)));
  const half sh = __float2half(fmaxf(amax * (1.f / 127.f), 1e-5f));
  const float sc = __half2float(sh);  // quantise with the scale as stored
  k_scales[((long)blk * KV + kvh) * D + d] = sh;
  for (int r = 0; r < block_size; ++r)
    k_cache[(((long)blk * block_size + r) * KV + kvh) * D + d] =
        static_cast<int8_t>(fminf(fmaxf(rintf(row(r) / sc), -127.f), 127.f));
}

// One warp per (new token, KV head): V quantised per token into its slot, K copied into the
// tail buffer when the token's block is not finished in this step (tail_slots[t] >= 0).
template <typename scalar_t>
__global__ void kv_write_kernel(const scalar_t* __restrict__ k_new, long k_row_stride, const scalar_t* __restrict__ v_new,
                                long v_row_stride, const int64_t* __restrict__ slots, const int64_t* __restrict__ tail_slots,
                                scalar_t* __restrict__ k_tail, int8_t* __restrict__ v_cache, half* __restrict__ v_scales,
                                int D) {
  const int t = blockIdx.x, kvh = blockIdx.y, KV = gridDim.y, lane = threadIdx.x;
  const scalar_t* vrow = v_new + (long)t * v_row_stride + (long)kvh * D;
  float x[4];
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int d = lane + 32 * i;
    x[i] = d < D ? to_float(vrow[d]) : 0.f;
    amax = fmaxf(amax, fabsf(x[i]));
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
  const half sh = __float2half(fmaxf(amax * (1.f / 127.f), 1e-5f));
  const float sc = __half2float(sh);
  const long slot = slots[t];
  if (lane == 0) v_scales[slot * KV + kvh] = sh;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int d = lane + 32 * i;
    if (d < D) v_cache[(slot * KV + kvh) * D + d] = static_cast<int8_t>(fminf(fmaxf(rintf(x[i] / sc), -127.f), 127.f));
  }
  const long ts = tail_slots[t];
  if (ts >= 0) {
    const scalar_t* krow = k_new + (long)t * k_row_stride + (long)kvh * D;
    for (int d = lane; d < D; d += 32) k_tail[(ts * KV + kvh) * D + d] = krow[d];
  }
}

// ---------------------------------------------------------------------- host side
constexpr int NUM_WARPS = 4;
template <int MAX_G> constexpr int unroll_for() { return MAX_G >= 8 ? 2 : 4; }  // registers: q and acc are MAX_G x 8
template <int D> constexpr int tc_unroll() { return D >= 128 ? 1 : 2; }

struct Args {
  const torch::Tensor *q, *k, *v, *ks, *vs, *bt, *lens, *ktail, *tidx;
  torch::Tensor* out;
  int tokens_per_split, num_splits;
  float scale_log2;
  bool fused_merge;
};

std::vector<torch::Tensor> g_counters;  // per device, grown on demand, always zero between launches

int* counters_for(const torch::Tensor& q, int n) {
  const int dev = q.get_device();
  if ((int)g_counters.size() <= dev) g_counters.resize(dev + 1);
  auto& c = g_counters[dev];
  if (!c.defined() || c.numel() < n) c = torch::zeros({std::max(n, 1024)}, q.options().dtype(torch::kInt32));
  return c.data_ptr<int>();
}

struct Partials {
  torch::Tensor acc, m, l;
  float *pa = nullptr, *pm = nullptr, *pl = nullptr;
  int* counters = nullptr;
};

Partials partials_for(const Args& a, int B, int H, int KV, int D) {
  Partials p;
  const int ns = a.num_splits;
  if (ns > 1) {
    auto f = a.q->options().dtype(torch::kFloat32);
    p.acc = torch::empty({B, H, ns, D}, f);
    p.m = torch::empty({B, H, ns}, f);
    p.l = torch::empty({B, H, ns}, f);
    p.pa = p.acc.data_ptr<float>(); p.pm = p.m.data_ptr<float>(); p.pl = p.l.data_ptr<float>();
    if (a.fused_merge) p.counters = counters_for(*a.q, B * KV);
  }
  return p;
}

template <typename scalar_t, int D>
void merge_if_two_pass(const Args& a, const Partials& p, int B, int H, cudaStream_t stream) {
  if (a.num_splits > 1 && !a.fused_merge) {
    merge_splits_kernel<scalar_t, D><<<dim3(B, H), D, 0, stream>>>(
        reinterpret_cast<scalar_t*>(a.out->data_ptr()), p.pa, p.pm, p.pl, a.out->stride(0), a.out->stride(1), a.num_splits);
  }
}

template <typename scalar_t, typename cache_t, int D, int MAX_G, bool FUSED, bool KCH>
auto kernel_ptr() {
  return paged_decode_kernel<scalar_t, cache_t, D, MAX_G, NUM_WARPS, unroll_for<MAX_G>(), FUSED, KCH>;
}

template <typename scalar_t, typename cache_t, int D, int MAX_G, bool KCH>
void launch(const Args& a) {
  const auto& q = *a.q;
  const int B = q.size(0), H = q.size(1), KV = a.k->size(2), G = H / KV, ns = a.num_splits;
  auto stream = at::cuda::getCurrentCUDAStream();
  Partials p = partials_for(a, B, H, KV, D);
  const half* ks = a.ks->defined() ? reinterpret_cast<const half*>(a.ks->data_ptr()) : nullptr;
  const half* vs = a.vs->defined() ? reinterpret_cast<const half*>(a.vs->data_ptr()) : nullptr;
  const scalar_t* kt = a.ktail->defined() ? reinterpret_cast<const scalar_t*>(a.ktail->data_ptr()) : nullptr;
  const int* ti = a.tidx->defined() ? a.tidx->data_ptr<int>() : nullptr;
  dim3 grid(B, KV, ns);
  auto kern = a.fused_merge ? kernel_ptr<scalar_t, cache_t, D, MAX_G, true, KCH>()
                            : kernel_ptr<scalar_t, cache_t, D, MAX_G, false, KCH>();
  kern<<<grid, NUM_WARPS * 32, 0, stream>>>(
      reinterpret_cast<const scalar_t*>(q.data_ptr()), reinterpret_cast<const cache_t*>(a.k->data_ptr()),
      reinterpret_cast<const cache_t*>(a.v->data_ptr()), ks, vs, kt, ti, p.counters, a.bt->data_ptr<int>(),
      a.lens->data_ptr<int>(), reinterpret_cast<scalar_t*>(a.out->data_ptr()), p.pa, p.pm, p.pl,
      q.stride(0), q.stride(1), a.bt->stride(0), G, a.k->size(1), a.tokens_per_split, ns, a.scale_log2);
  merge_if_two_pass<scalar_t, D>(a, p, B, H, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int D, bool FUSED>
auto tc_kernel_ptr() {
  return paged_decode_tc_kernel<D, NUM_WARPS, tc_unroll<D>(), FUSED>;
}

template <int D>
void launch_tc(const Args& a) {
  const auto& q = *a.q;
  const int B = q.size(0), H = q.size(1), KV = a.k->size(2), G = H / KV, ns = a.num_splits;
  auto stream = at::cuda::getCurrentCUDAStream();
  Partials p = partials_for(a, B, H, KV, D);
  auto kern = a.fused_merge ? tc_kernel_ptr<D, true>() : tc_kernel_ptr<D, false>();
  kern<<<dim3(B, KV, ns), NUM_WARPS * 32, 0, stream>>>(
      reinterpret_cast<const half*>(q.data_ptr()), reinterpret_cast<const half*>(a.k->data_ptr()),
      reinterpret_cast<const half*>(a.v->data_ptr()), p.counters, a.bt->data_ptr<int>(), a.lens->data_ptr<int>(),
      reinterpret_cast<half*>(a.out->data_ptr()), p.pa, p.pm, p.pl, q.stride(0), q.stride(1), a.bt->stride(0), G,
      a.k->size(1), a.tokens_per_split, ns, a.scale_log2);
  merge_if_two_pass<half, D>(a, p, B, H, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename K>
int occupancy_of(K kern) {
  int n = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kern, NUM_WARPS * 32, 0));
  return n;
}

// One dispatcher for launching (a != nullptr) and for the occupancy query.
template <typename scalar_t, typename cache_t, int D, bool KCH>
int dispatch_g(int G, const Args* a) {
#define CASE(MG) { if (a) { launch<scalar_t, cache_t, D, MG, KCH>(*a); return 0; } \
                   return occupancy_of(kernel_ptr<scalar_t, cache_t, D, MG, false, KCH>()); }
  if (G == 1) CASE(1)
  if (G == 2) CASE(2)
  if (G <= 4) CASE(4)
  if (G <= 8) CASE(8)
#undef CASE
  TORCH_CHECK(false, "GQA group size ", G, " > 8 is not compiled in");
  return 0;
}

template <typename scalar_t, typename cache_t, bool KCH>
int dispatch_d(int D, int G, const Args* a) {
  if (D == 64) return dispatch_g<scalar_t, cache_t, 64, KCH>(G, a);
  if (D == 128) return dispatch_g<scalar_t, cache_t, 128, KCH>(G, a);
  TORCH_CHECK(false, "head_dim ", D, " not compiled in (64, 128)");
  return 0;
}

bool tc_supported(const torch::Tensor& q, const torch::Tensor& k) {
  const int D = q.size(2), G = q.size(1) / k.size(2);
  return q.scalar_type() == torch::kHalf && k.scalar_type() == torch::kHalf && G <= 8 && (D == 64 || D == 128) &&
         at::cuda::getCurrentDeviceProperties()->major * 10 + at::cuda::getCurrentDeviceProperties()->minor >= 75;
}

int dispatch(const torch::Tensor& q, const torch::Tensor& k, const Args* a, bool kch, bool tc) {
  const int D = q.size(2), G = q.size(1) / k.size(2);
  if (tc && tc_supported(q, k)) {
    if (D == 64) { if (a) { launch_tc<64>(*a); return 0; } return occupancy_of(tc_kernel_ptr<64, false>()); }
    if (a) { launch_tc<128>(*a); return 0; }
    return occupancy_of(tc_kernel_ptr<128, false>());
  }
  const auto qt = q.scalar_type(), ct = k.scalar_type();
  if (qt == torch::kHalf && ct == torch::kHalf) return dispatch_d<half, half, false>(D, G, a);
  if (qt == torch::kFloat32 && ct == torch::kFloat32) return dispatch_d<float, float, false>(D, G, a);
  if (qt == torch::kHalf && ct == torch::kChar)
    return kch ? dispatch_d<half, int8_t, true>(D, G, a) : dispatch_d<half, int8_t, false>(D, G, a);
  if (qt == torch::kFloat32 && ct == torch::kChar)
    return kch ? dispatch_d<float, int8_t, true>(D, G, a) : dispatch_d<float, int8_t, false>(D, G, a);
  TORCH_CHECK(false, "supported (q, cache) dtypes: (fp16, fp16), (fp16, int8), (fp32, fp32), (fp32, int8)");
  return 0;
}

}  // namespace

torch::Tensor paged_decode(torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor block_tables,
                           torch::Tensor context_lens, int64_t max_context_len, double scale, int64_t num_splits,
                           c10::optional<torch::Tensor> k_scales, c10::optional<torch::Tensor> v_scales, bool fused_merge,
                           c10::optional<torch::Tensor> k_tail, c10::optional<torch::Tensor> tail_idx, bool tensor_cores) {
  TORCH_CHECK(q.is_cuda() && q.dim() == 3 && q.stride(2) == 1, "q must be a CUDA [B, H, D] tensor, last dim contiguous");
  TORCH_CHECK(k_cache.is_contiguous() && v_cache.is_contiguous(), "caches must be contiguous");
  TORCH_CHECK(block_tables.scalar_type() == torch::kInt32 && context_lens.scalar_type() == torch::kInt32, "int32 tables");
  TORCH_CHECK(block_tables.stride(1) == 1 && context_lens.is_contiguous(), "tables must be row-contiguous");
  const bool quant = k_cache.scalar_type() == torch::kChar;
  const bool kch = k_tail.has_value();
  TORCH_CHECK(quant == (k_scales.has_value() && v_scales.has_value()), "int8 caches need k_scales and v_scales, others none");
  if (quant) {
    TORCH_CHECK(k_scales->scalar_type() == torch::kHalf && k_scales->is_contiguous() && v_scales->is_contiguous(), "fp16 contiguous scales");
    TORCH_CHECK(v_scales->numel() == v_cache.numel() / v_cache.size(3), "one V scale per (slot, kv head)");
    if (kch) {
      TORCH_CHECK(tail_idx.has_value() && tail_idx->scalar_type() == torch::kInt32 && tail_idx->is_contiguous(), "int32 tail_idx");
      TORCH_CHECK(k_tail->scalar_type() == q.scalar_type() && k_tail->is_contiguous(), "k_tail in q's dtype, contiguous");
      TORCH_CHECK(k_scales->numel() == k_cache.size(0) * k_cache.size(2) * k_cache.size(3), "one K scale per (block, kv head, channel)");
    } else {
      TORCH_CHECK(k_scales->numel() == k_cache.numel() / k_cache.size(3), "one K scale per (slot, kv head)");
    }
  } else {
    TORCH_CHECK(!kch, "k_tail is only for per-channel int8 caches");
  }
  const c10::cuda::CUDAGuard guard(q.device());
  const int D = q.size(2);
  TORCH_CHECK(q.size(1) % k_cache.size(2) == 0 && k_cache.size(3) == D, "shape mismatch");
  auto out = torch::empty_like(q);
  const int ns = static_cast<int>(num_splits);
  torch::Tensor ks = quant ? *k_scales : torch::Tensor(), vs = quant ? *v_scales : torch::Tensor();
  torch::Tensor kt = kch ? *k_tail : torch::Tensor(), ti = kch ? *tail_idx : torch::Tensor();
  Args a{&q, &k_cache, &v_cache, &ks, &vs, &block_tables, &context_lens, &kt, &ti, &out,
         static_cast<int>((max_context_len + ns - 1) / ns), ns, static_cast<float>(scale * 1.4426950408889634), fused_merge};
  dispatch(q, k_cache, &a, kch, tensor_cores);
  return out;
}

int64_t blocks_per_sm(torch::Tensor q, torch::Tensor k_cache, bool channel_k, bool tensor_cores) {
  const c10::cuda::CUDAGuard guard(q.device());
  return dispatch(q, k_cache, nullptr, channel_k, tensor_cores);
}

bool uses_tensor_cores(torch::Tensor q, torch::Tensor k_cache) {
  const c10::cuda::CUDAGuard guard(q.device());
  return tc_supported(q, k_cache);
}

// Per-channel int8 cache write for one layer: finish the blocks listed in `flush` ([F, 4] int32:
// block id or -1, tail block, rows already in the tail, row of the block's first new token in
// k_new), then quantise V per token and copy K rows of unfinished blocks into the tail buffer.
// Two launches in this order, because a prefill chunk may finish a block whose first rows sit in
// the same tail block that its own last, unfinished block is about to overwrite.
void kv_write_int8(torch::Tensor k_new, torch::Tensor v_new, torch::Tensor slots, torch::Tensor tail_slots,
                   torch::Tensor flush, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scales,
                   torch::Tensor v_scales, torch::Tensor k_tail) {
  TORCH_CHECK(k_new.dim() == 3 && k_new.stride(2) == 1 && k_new.stride(1) == k_new.size(2), "k_new [N, KV, D], heads contiguous");
  TORCH_CHECK(v_new.dim() == 3 && v_new.stride(2) == 1 && v_new.stride(1) == v_new.size(2), "v_new [N, KV, D], heads contiguous");
  TORCH_CHECK(k_cache.scalar_type() == torch::kChar && k_tail.scalar_type() == k_new.scalar_type(), "dtypes");
  TORCH_CHECK(slots.scalar_type() == torch::kInt64 && tail_slots.scalar_type() == torch::kInt64, "int64 slots");
  TORCH_CHECK(flush.scalar_type() == torch::kInt32 && flush.is_contiguous() && flush.size(1) == 4, "flush [F, 4] int32");
  const int N = k_new.size(0), KV = k_new.size(1), D = k_new.size(2), F = flush.size(0), BS = k_cache.size(1);
  TORCH_CHECK(D <= 128, "head_dim <= 128");
  const c10::cuda::CUDAGuard guard(k_new.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  auto run = [&](auto tag) {
    using T = decltype(tag);
    if (F > 0)
      kv_flush_kernel<T><<<dim3(F, KV), D, 0, stream>>>(
          reinterpret_cast<const T*>(k_new.data_ptr()), k_new.stride(0), reinterpret_cast<const T*>(k_tail.data_ptr()),
          k_cache.data_ptr<int8_t>(), reinterpret_cast<half*>(k_scales.data_ptr()), flush.data_ptr<int>(), BS);
    if (N > 0)
      kv_write_kernel<T><<<dim3(N, KV), 32, 0, stream>>>(
          reinterpret_cast<const T*>(k_new.data_ptr()), k_new.stride(0), reinterpret_cast<const T*>(v_new.data_ptr()),
          v_new.stride(0), slots.data_ptr<int64_t>(), tail_slots.data_ptr<int64_t>(), reinterpret_cast<T*>(k_tail.data_ptr()),
          v_cache.data_ptr<int8_t>(), reinterpret_cast<half*>(v_scales.data_ptr()), D);
  };
  if (k_new.scalar_type() == torch::kHalf) run(half());
  else if (k_new.scalar_type() == torch::kFloat32) run(float());
  else TORCH_CHECK(false, "k_new must be fp16 or fp32");
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("paged_decode", &paged_decode, "fused paged decode attention");
  m.def("blocks_per_sm", &blocks_per_sm, "resident thread blocks per SM for this (dtype, cache layout, D, G, kernel)");
  m.def("uses_tensor_cores", &uses_tensor_cores, "whether the tensor-core kernel handles these tensors");
  m.def("kv_write_int8", &kv_write_int8, "per-channel int8 cache write (flush finished blocks, V per token, K tail)");
}
