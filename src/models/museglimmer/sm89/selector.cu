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
