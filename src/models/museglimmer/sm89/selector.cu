// Reuse Basalt's DFlash 2 selector, including its pair-parallel walk.
#include "dense_ops_candidates_entry.cuh"
#include "basalt/kernels/logprobs.hpp"

namespace bk = basalt::kernels;
extern "C" int sm89_select(const float* logits, const float* hidden, const uint16_t* pred,
                           const uint16_t* succ, const int32_t* anchor, int32_t* ids, float* scratch,
                           int rows, int vocab, cudaStream_t stream) {
    constexpr int top = 16;
    float* lp = scratch + bk::row_logprobs_scratch_floats(rows, vocab);
    float* conf = lp + rows * bk::kLogprobStride;
    float* pairs = conf + rows;
    bk::row_logprobs(logits, rows, vocab, ids, top, lp, scratch, stream);
    bk::candidate_path(lp, bk::kLogprobStride, top, hidden, pred, succ, 256, anchor, rows, ids,
                       conf, {}, stream, nullptr, nullptr, pairs);
    return cudaGetLastError();
}

extern "C" int sm89_scratch(int rows, int vocab) {
    return int(bk::row_logprobs_scratch_floats(rows, vocab) + rows * (bk::kLogprobStride + 1)
               + bk::candidate_path_pair_floats(rows, 16));
}

// Each row holds 16 (id bits, raw logit) pairs from the four shards.
// Subtracting a row's logsumexp adds the same constant to every candidate.
// This entry only performs a greedy walk; its confidence is not exported.
extern "C" int sm89_shortlist(const float* rows, const float* hidden, const uint16_t* pred,
                              const uint16_t* succ, const int32_t* anchor, int32_t* ids, float* scratch,
                              int n, int slots, cudaStream_t stream) {
    constexpr int stride = 34;
    if (slots == 1) {
        bk::candidate_path(rows, stride, 16, hidden, pred, succ, 256, anchor, n, ids,
                           scratch, {}, stream, nullptr, nullptr, scratch + n);
    } else {
        bk::candidate_path_slots(rows, stride, 16, hidden, pred, succ, 256, anchor, n, ids,
                                 scratch, slots, n * stride, n * 256, 1, n, stream, {}, nullptr);
    }
    return cudaGetLastError();
}

// One counter interval per verification attempt. A rejection can revisit an
// absolute token position; its next attempt must not reuse the old draw.
static __global__ void initialize_draws(bk::CandidateDraw* draws, const int64_t* seeds,
                                        const int32_t* pos, const float* temp, float* probabilities,
                                        float* uniforms, int n) {
    const int b = blockIdx.x;
    const int p = threadIdx.x;
    const uint64_t seed = uint64_t(seeds[b]) ^ 0x517cc1b727220a95ULL;
    const int64_t start = int64_t(pos[b]) * 32;
    if (p == 0) {
        draws[b] = bk::CandidateDraw{temp[b], seed, start, nullptr, probabilities + b * n * 16};
    }
    if (p <= n) {
        float* row = uniforms + 2 * (b * (n + 1) + p);
        row[0] = bk::philox_uniform(seed, start + p, bk::kPhiloxKeep);
        row[1] = bk::philox_uniform(seed, start + p, bk::kPhiloxPick);
    }
}

extern "C" int sm89_draft(const float* rows, const float* hidden, const uint16_t* pred,
                          const uint16_t* succ, const int32_t* anchor, int32_t* ids,
                          float* scratch, const int64_t* seeds, const int32_t* pos,
                          const float* temp, float* probabilities, float* uniforms,
                          int n, int slots, cudaStream_t stream) {
    static_assert(sizeof(bk::CandidateDraw) <= 64);
    if (n < 1 || n > 15 || slots < 1 || slots > 32) return int(cudaErrorInvalidValue);
    auto* draws = reinterpret_cast<bk::CandidateDraw*>(scratch);
    initialize_draws<<<slots, 32, 0, stream>>>(draws, seeds, pos, temp, probabilities, uniforms, n);
    bk::candidate_path_slots(rows, 34, 16, hidden, pred, succ, 256, anchor, n, ids, scratch + slots * 16,
                             slots, n * 34, n * 256, 1, n, stream, {}, draws);
    return cudaGetLastError();
}
