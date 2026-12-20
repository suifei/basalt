// Small BF16 GEMM plans used only after comparison against the local ATen path.
#include <cublasLt.h>
#include <new>

namespace {
struct Plan {
    cublasLtHandle_t handle = nullptr;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t weight = nullptr, x = nullptr, y = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulHeuristicResult_t candidates[32]{};
    int count = 0;

    bool init(int m, int n, int k, size_t workspace) {
        cublasOperation_t trans = CUBLAS_OP_T;
        return cublasLtCreate(&handle) == CUBLAS_STATUS_SUCCESS &&
               cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
               cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)) == CUBLAS_STATUS_SUCCESS &&
               cublasLtMatrixLayoutCreate(&weight, CUDA_R_16BF, k, n, k) == CUBLAS_STATUS_SUCCESS &&
               cublasLtMatrixLayoutCreate(&x, CUDA_R_16BF, k, m, k) == CUBLAS_STATUS_SUCCESS &&
               cublasLtMatrixLayoutCreate(&y, CUDA_R_16BF, n, m, n) == CUBLAS_STATUS_SUCCESS &&
               cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS &&
               cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                   &workspace, sizeof(workspace)) == CUBLAS_STATUS_SUCCESS &&
               cublasLtMatmulAlgoGetHeuristic(handle, op, weight, x, y, y, pref, 32, candidates,
                                              &count) == CUBLAS_STATUS_SUCCESS;
    }

    ~Plan() {
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (y) cublasLtMatrixLayoutDestroy(y);
        if (x) cublasLtMatrixLayoutDestroy(x);
        if (weight) cublasLtMatrixLayoutDestroy(weight);
        if (op) cublasLtMatmulDescDestroy(op);
        if (handle) cublasLtDestroy(handle);
    }
};
}  // namespace

extern "C" void* sm89_plan(int m, int n, int k, size_t bytes, int* count) {
    auto* p = new(std::nothrow) Plan();
    if (!p || !p->init(m,n,k,bytes)) {
        delete p;
        return nullptr;
    }
    *count = p->count;
    return p;
}

extern "C" int sm89_mm(Plan* p, int i, const void* x, const void* w, void* y, void* work,
                        size_t bytes, cudaStream_t stream) {
    if (!p || i < 0 || i >= p->count || p->candidates[i].state != CUBLAS_STATUS_SUCCESS ||
        p->candidates[i].workspaceSize > bytes) return CUBLAS_STATUS_INVALID_VALUE;
    constexpr float one = 1.f, zero = 0.f;
    return cublasLtMatmul(p->handle, p->op, &one, w, p->weight, x, p->x, &zero, y, p->y, y, p->y,
                          &p->candidates[i].algo, work, bytes, stream);
}

extern "C" void sm89_free_plan(Plan* p) { delete p; }
