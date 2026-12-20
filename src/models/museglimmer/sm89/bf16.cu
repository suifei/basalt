// Muse TP4: a single Q/G/K/V projection per rank, one warp per 128-channel Q or K.
// The two KV heads are replicated in rank pairs, each feeding eight local queries.
#include "basalt/models/museglimmer/kernels.hpp"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>

namespace mg = basalt::models::museglimmer;
using B = __nv_bfloat16;

namespace {
constexpr int D = mg::kHeadDim;
constexpr int Q = 8 * D;
constexpr int stride = 2 * Q + 2 * D;

__global__ void prepare(const B* __restrict__ fused, const float* __restrict__ cs,
                        B* __restrict__ q, B* __restrict__ k, B* __restrict__ v, int rows) {
    const int h = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31, r = h / 9, j = h % 9;
    if (r >= rows) return;
    const B* row = fused + r * stride;
    const bool key = j == 8;
    const B* a = row + (key ? 2 * Q : j * D);
    B* out = key ? k + r * D : q + r * Q + j * D;
    float x[4], sum = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        x[i] = __bfloat162float(a[lane + i * 32]);
        sum = fmaf(x[i], x[i], sum);
        if (key) v[r * D + lane + i * 32] = a[D + lane + i * 32];
    }
    #pragma unroll
    for (int d = 16; d; d >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, d);
    const float m = rsqrtf(sum / D + 1.e-5f) * (key ? 1.f : 3.87f);
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int t = lane + 32 * i;
        const float c = cs ? cs[r * D + t] : 1.f;
        const float s = cs ? cs[r * D + t + 64] : 0.f;
        out[t] = __float2bfloat16_rn(m * (x[i] * c - x[i+2] * s));
        out[t+64] = __float2bfloat16_rn(m * (x[i+2] * c + x[i] * s));
    }
}

// One warp per (position, Q head). Merge the noncausal shared prefix
// with this row's causal suffix. The prefix logsumexp is in natural units.
__global__ void merge_tail(const B* q, const B* k, const B* v, const B* history,
                           const float* lse, B* dst, const int* parents, int branch) {
    const int r = blockIdx.x, lane = threadIdx.x;
    const int end = r / 8;
    float x[4], y[4], z = 1.f, m = lse[r];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int u = r * D + lane + i * 32;
        x[i] = __bfloat162float(q[u]);
        y[i] = __bfloat162float(history[u]);
    }
    // Each leaf sees its ancestors and itself. A negative branch merges only self.
    const int parent = (branch > 0 && end >= branch) ? parents[end - branch] : end;
    for (int t = branch < 0 ? end : 0; t <= end; ++t) {
        if (t > parent && t != end) continue;
        float score = 0.f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            score = fmaf(x[i], __bfloat162float(k[t * D + lane + i * 32]), score);
        }
        #pragma unroll
        for (int d = 16; d; d >>= 1) score += __shfl_xor_sync(0xffffffff, score, d);
        score *= rsqrtf(float(D));
        const float next = fmaxf(m, score);
        const float keep = expf(m - next), add = expf(score - next);
        z = fmaf(z, keep, add);
        m = next;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            y[i] = fmaf(y[i], keep, add * __bfloat162float(v[t * D + lane + i * 32]));
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        dst[r * D + lane + i * 32] = __float2bfloat16_rn(y[i] / z);
    }
}

template<bool Mlp>
__global__ void gate(const B* fused, const B* attn, B* y, int n) {
    constexpr int width = Mlp ? 4992 : Q;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int r = i / width, j = i % width;
    const B* row = fused + r * (Mlp ? 2 * width : stride);
    const float a = __bfloat162float(row[j + (Mlp ? 0 : width)]);
    const float b = __bfloat162float(Mlp ? row[width + j] : attn[i]);
    y[i] = __float2bfloat16_rn((Mlp ? a : 1.f) * b / (1.f + __expf(-a)));
}
} // namespace

extern "C" int sm89_merge_paths(const B* q, const B* k, const B* v, const B* history, const float* lse,
                           B* dst, const int* parents, int n, int branch, cudaStream_t st) {
    if (n < 1 || n > 16 || (branch > 0 && !parents)) return cudaErrorInvalidValue;
    merge_tail<<<n * 8, 32, 0, st>>>(q, k, v, history, lse, dst, parents, branch);
    return cudaGetLastError();
}

extern "C" int sm89_qkv(const B* fused, const float* cs, B* q, B* k, B* v, int rows, cudaStream_t st) {
    prepare<<<(rows * 9 + 3) / 4, 128, 0, st>>>(fused, cs, q, k, v, rows);
    return cudaGetLastError();
}

extern "C" int sm89_gate(const B* fused, const B* attn, B* y, int rows, cudaStream_t st) {
    if (attn) gate<false><<<(rows * Q + 255)/256, 256, 0, st>>>(fused, attn, y, rows * Q);
    else gate<true><<<(rows * 4992 + 255)/256, 256, 0, st>>>(fused, nullptr, y, rows * 4992);
    return cudaGetLastError();
}

// Keep Basalt's residual accumulator and reduction order. GEMM operands and KV are BF16.
extern "C" int sm89_residual(float* x, const float* update, const float* post, const float* next,
                             B* act, int rows, cudaStream_t st) {
    try {
        mg::add_norm_pack(x, update, post, 1.e-8f, next, 1.e-5f, act, rows, 6656, st);
        return cudaSuccess;
    } catch (...) { return cudaErrorLaunchFailure; }
}

extern "C" int sm89_cap(const float* raw, float* logits, int rows, int cols, cudaStream_t st) {
    try {
        mg::softcap_rows(raw, cols, rows, cols, 0.19611613513818404f, 20.f, logits, st);
        return cudaSuccess;
    } catch (...) { return cudaErrorLaunchFailure; }
}
