// Fused paged decode attention, hand-written CUDA.
//
// Grid: (batch, kv_heads, splits). Block: NUM_WARPS warps.
//
// A "lane group" of D/8 threads owns one token at a time: each thread holds 8
// contiguous elements of the head dimension, so one K row is a single 16-byte
// load per thread (fp16) and a dot product needs log2(D/8) shuffles. A warp
// therefore works on 32/(D/8) tokens at once (4 for D=64, 2 for D=128).
//
// Every query head that shares this KV head (GQA group of size G) is kept in
// registers, so each K/V row is read from DRAM once and used G times.
//
// Each lane group keeps its own online-softmax state (max, sum, accumulator)
// in base 2. At the end the groups of a warp are merged with shuffles and the
// warps through shared memory. With more
// than one split the merged state is written unnormalised and combined either by
// the last block to finish for this (sequence, KV head) (fused, default) or by a
// second kernel (two-pass, kept for comparison).
//
// The cache may be stored as int8 with one fp16 scale per (token, KV head). The
// K scale multiplies the finished dot product and the V scale is folded into the
// softmax weight, so dequantisation costs two multiplies per token, not per element.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <type_traits>
#include <vector>

namespace {

constexpr int EPT = 8;  // elements of the head dimension per thread

template <typename T> struct Load8;

template <> struct Load8<half> {
  __device__ __forceinline__ static void run(const half* p, float* out) {
    uint4 raw = *reinterpret_cast<const uint4*>(p);
    const half2* h = reinterpret_cast<const half2*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 f = __half22float2(h[i]);
      out[2 * i] = f.x;
      out[2 * i + 1] = f.y;
    }
  }
};

template <> struct Load8<float> {
  __device__ __forceinline__ static void run(const float* p, float* out) {
    float4 a = *reinterpret_cast<const float4*>(p);
    float4 b = *reinterpret_cast<const float4*>(p + 4);
    out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
    out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
  }
};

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

__device__ __forceinline__ float to_float(half x) { return __half2float(x); }
__device__ __forceinline__ float to_float(float x) { return x; }
template <typename T> __device__ __forceinline__ T from_float(float x);
template <> __device__ __forceinline__ half from_float<half>(float x) { return __float2half(x); }
template <> __device__ __forceinline__ float from_float<float>(float x) { return x; }

__device__ __forceinline__ float exp2_safe(float x) { return x == -INFINITY ? 0.f : exp2f(x); }

template <typename scalar_t, typename cache_t, int D, int MAX_G, int NUM_WARPS, int UNROLL, bool FUSED_MERGE>
__global__ void __launch_bounds__(NUM_WARPS * 32)
paged_decode_kernel(
    const scalar_t* __restrict__ q,        // [B, H, D], row stride q_stride_b / q_stride_h
    const cache_t* __restrict__ k_cache,   // [num_blocks, block_size, KV, D]
    const cache_t* __restrict__ v_cache,
    const half* __restrict__ k_scales,     // [num_blocks, block_size, KV], int8 caches only
    const half* __restrict__ v_scales,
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

  const int b = blockIdx.x, kvh = blockIdx.y, sp = blockIdx.z;
  const int KV = gridDim.y, H = KV * G;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int group_in_warp = lane / TPT, sub = lane % TPT;
  const int group = warp * GROUPS_PER_WARP + group_in_warp;
  const int d0 = sub * EPT;

  const int length = context_lens[b];
  const int start = sp * tokens_per_split;
  const int end = min(start + tokens_per_split, length);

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
  // loaded into registers (still fp16) while the current chunk is being computed.
  Raw8<cache_t> kc[UNROLL], vc[UNROLL];
  half ksc[UNROLL], vsc[UNROLL];  // dead code unless QUANT
  bool valid[UNROLL];
  auto load_chunk = [&](int t0, Raw8<cache_t>* kd, Raw8<cache_t>* vd, half* ks, half* vs, bool* ok) {
#pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
      const int pos = t0 + u * NUM_GROUPS + group;
      ok[u] = pos < end;
      if (ok[u]) {
        const long slot = (long)bt[pos / block_size] * block_size + pos % block_size;
        const long off = slot * tok_stride + (long)kvh * D + d0;
        kd[u].load(k_cache + off);
        vd[u].load(v_cache + off);
        if constexpr (QUANT) {
          ks[u] = k_scales[slot * KV + kvh];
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
    Raw8<cache_t> kn[UNROLL], vn[UNROLL];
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
    if constexpr (QUANT) {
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

  for (int idx = threadIdx.x; idx < G * D; idx += NUM_WARPS * 32) {
    const int g = idx / D, d = idx % D;
    float mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < NUM_WARPS; ++i) mx = fmaxf(mx, sm_m[i][g]);
    float lsum = 0.f, a = 0.f;
    // A split with no tokens has mx = -inf; -inf - -inf would be NaN, so skip the sum.
    if (mx != -INFINITY) {
#pragma unroll
      for (int i = 0; i < NUM_WARPS; ++i) {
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

  if constexpr (FUSED_MERGE) {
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
    for (int idx = threadIdx.x; idx < G * D; idx += NUM_WARPS * 32) {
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

constexpr int NUM_WARPS = 4;
template <int MAX_G> constexpr int unroll_for() { return MAX_G >= 8 ? 2 : 4; }  // registers: q and acc are MAX_G x 8

struct Args {
  const torch::Tensor *q, *k, *v, *ks, *vs, *bt, *lens;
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

template <typename scalar_t, typename cache_t, int D, int MAX_G, bool FUSED>
auto kernel_ptr() {
  return paged_decode_kernel<scalar_t, cache_t, D, MAX_G, NUM_WARPS, unroll_for<MAX_G>(), FUSED>;
}

template <typename scalar_t, typename cache_t, int D, int MAX_G>
void launch(const Args& a) {
  const auto& q = *a.q;
  const int B = q.size(0), H = q.size(1), KV = a.k->size(2), G = H / KV, ns = a.num_splits;
  auto stream = at::cuda::getCurrentCUDAStream();
  torch::Tensor part_acc, part_m, part_l;
  float *pa = nullptr, *pm = nullptr, *pl = nullptr;
  int* counters = nullptr;
  if (ns > 1) {
    auto f = q.options().dtype(torch::kFloat32);
    part_acc = torch::empty({B, H, ns, D}, f);
    part_m = torch::empty({B, H, ns}, f);
    part_l = torch::empty({B, H, ns}, f);
    pa = part_acc.data_ptr<float>(); pm = part_m.data_ptr<float>(); pl = part_l.data_ptr<float>();
    if (a.fused_merge) counters = counters_for(q, B * KV);
  }
  const half* ks = a.ks->defined() ? reinterpret_cast<const half*>(a.ks->data_ptr()) : nullptr;
  const half* vs = a.vs->defined() ? reinterpret_cast<const half*>(a.vs->data_ptr()) : nullptr;
  dim3 grid(B, KV, ns);
  auto kern = a.fused_merge ? kernel_ptr<scalar_t, cache_t, D, MAX_G, true>() : kernel_ptr<scalar_t, cache_t, D, MAX_G, false>();
  kern<<<grid, NUM_WARPS * 32, 0, stream>>>(
      reinterpret_cast<const scalar_t*>(q.data_ptr()), reinterpret_cast<const cache_t*>(a.k->data_ptr()),
      reinterpret_cast<const cache_t*>(a.v->data_ptr()), ks, vs, counters, a.bt->data_ptr<int>(), a.lens->data_ptr<int>(),
      reinterpret_cast<scalar_t*>(a.out->data_ptr()), pa, pm, pl,
      q.stride(0), q.stride(1), a.bt->stride(0), G, a.k->size(1), a.tokens_per_split, ns, a.scale_log2);
  if (ns > 1 && !a.fused_merge) {
    merge_splits_kernel<scalar_t, D><<<dim3(B, H), D, 0, stream>>>(
        reinterpret_cast<scalar_t*>(a.out->data_ptr()), pa, pm, pl, a.out->stride(0), a.out->stride(1), ns);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename scalar_t, typename cache_t, int D, int MAX_G>
int occupancy() {
  int n = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kernel_ptr<scalar_t, cache_t, D, MAX_G, true>(), NUM_WARPS * 32, 0));
  return n;
}

// One dispatcher for launching and for the occupancy query.
template <typename scalar_t, typename cache_t, int D>
int dispatch_g(int G, const Args* a) {
#define CASE(MG) { if (a) { launch<scalar_t, cache_t, D, MG>(*a); return 0; } return occupancy<scalar_t, cache_t, D, MG>(); }
  if (G == 1) CASE(1)
  if (G == 2) CASE(2)
  if (G <= 4) CASE(4)
  if (G <= 8) CASE(8)
#undef CASE
  TORCH_CHECK(false, "GQA group size ", G, " > 8 is not compiled in");
  return 0;
}

template <typename scalar_t, typename cache_t>
int dispatch_d(int D, int G, const Args* a) {
  if (D == 64) return dispatch_g<scalar_t, cache_t, 64>(G, a);
  if (D == 128) return dispatch_g<scalar_t, cache_t, 128>(G, a);
  TORCH_CHECK(false, "head_dim ", D, " not compiled in (64, 128)");
  return 0;
}

int dispatch(const torch::Tensor& q, const torch::Tensor& k, const Args* a) {
  const int D = q.size(2), G = q.size(1) / k.size(2);
  const auto qt = q.scalar_type(), ct = k.scalar_type();
  if (qt == torch::kHalf && ct == torch::kHalf) return dispatch_d<half, half>(D, G, a);
  if (qt == torch::kHalf && ct == torch::kChar) return dispatch_d<half, int8_t>(D, G, a);
  if (qt == torch::kFloat32 && ct == torch::kFloat32) return dispatch_d<float, float>(D, G, a);
  if (qt == torch::kFloat32 && ct == torch::kChar) return dispatch_d<float, int8_t>(D, G, a);
  TORCH_CHECK(false, "supported (q, cache) dtypes: (fp16, fp16), (fp16, int8), (fp32, fp32), (fp32, int8)");
  return 0;
}

}  // namespace

torch::Tensor paged_decode(torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor block_tables,
                           torch::Tensor context_lens, int64_t max_context_len, double scale, int64_t num_splits,
                           c10::optional<torch::Tensor> k_scales, c10::optional<torch::Tensor> v_scales, bool fused_merge) {
  TORCH_CHECK(q.is_cuda() && q.dim() == 3 && q.stride(2) == 1, "q must be a CUDA [B, H, D] tensor, last dim contiguous");
  TORCH_CHECK(k_cache.is_contiguous() && v_cache.is_contiguous(), "caches must be contiguous");
  TORCH_CHECK(block_tables.scalar_type() == torch::kInt32 && context_lens.scalar_type() == torch::kInt32, "int32 tables");
  TORCH_CHECK(block_tables.stride(1) == 1 && context_lens.is_contiguous(), "tables must be row-contiguous");
  const bool quant = k_cache.scalar_type() == torch::kChar;
  TORCH_CHECK(quant == (k_scales.has_value() && v_scales.has_value()), "int8 caches need k_scales and v_scales, others none");
  if (quant) {
    TORCH_CHECK(k_scales->scalar_type() == torch::kHalf && k_scales->is_contiguous() && v_scales->is_contiguous(), "fp16 contiguous scales");
    TORCH_CHECK(k_scales->numel() == k_cache.numel() / k_cache.size(3), "one scale per (slot, kv head)");
  }
  const c10::cuda::CUDAGuard guard(q.device());
  const int D = q.size(2);
  TORCH_CHECK(q.size(1) % k_cache.size(2) == 0 && k_cache.size(3) == D, "shape mismatch");
  auto out = torch::empty_like(q);
  const int ns = static_cast<int>(num_splits);
  torch::Tensor ks = quant ? *k_scales : torch::Tensor(), vs = quant ? *v_scales : torch::Tensor();
  Args a{&q, &k_cache, &v_cache, &ks, &vs, &block_tables, &context_lens, &out,
         static_cast<int>((max_context_len + ns - 1) / ns), ns, static_cast<float>(scale * 1.4426950408889634), fused_merge};
  dispatch(q, k_cache, &a);
  return out;
}

int64_t blocks_per_sm(torch::Tensor q, torch::Tensor k_cache) {
  const c10::cuda::CUDAGuard guard(q.device());
  return dispatch(q, k_cache, nullptr);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("paged_decode", &paged_decode, "fused paged decode attention");
  m.def("blocks_per_sm", &blocks_per_sm, "resident thread blocks per SM for this (dtype, cache dtype, D, G)");
}
