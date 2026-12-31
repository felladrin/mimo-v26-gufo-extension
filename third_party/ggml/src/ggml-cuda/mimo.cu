// MiMo-V2.6 prefill matmuls for RDNA3/3.5, from the MiniMax-M3.1 extension (felladrin/minimax-m31-gufo-extension,
// third_party/ggml/src/ggml-cuda/mm31.cu at 32334b6; the measurements quoted below are that extension's, on gfx1151):
// the routed experts through mimo::moe_hgemm (mimo-moe.cuh), and the dense quantized matmuls through F16 and hipBLASLt.
#include "common-context.cuh"
#include "convert.cuh"
#include "fusion.cuh"
#include "unary.cuh"
#include "mimo-moe.cuh"
#include "mimo.cuh"
#include "mmid.cuh"

#include <hipblaslt/hipblaslt.h>

#include <map>
#include <mutex>
#include <tuple>

static bool mimo_wmma_device() {
    return GGML_CUDA_CC_IS_RDNA3(ggml_cuda_info().devices[ggml_cuda_get_device()].cc);
}

// Dense quantized matmuls over many tokens (prefill) through F16 and hipBLASLt instead of MMQ. On gfx1151 hipBLASLt runs
// F16 x F16 with F32 accumulation at 26-48 TOPS on MiniMax-M3.1's dense shapes, MMQ at about 23 (kbench/lt, kbench/hgemm).
// Only an F16 output is fast: with an F32 output its best kernel reaches 26 TOPS, its default 5.7. So the product goes to
// F16 scaled by 2^-6, far below the F16 limit of 65504, and is widened to F32 with the scale undone.
static constexpr int64_t kBltMinTokens = 512;
static constexpr float   kBltScale     = 64.0f;

#define MIMO_BLT_CHECK(x)                                                              \
    do {                                                                               \
        const hipblasStatus_t st_ = (x);                                               \
        if (st_ != HIPBLAS_STATUS_SUCCESS) {                                           \
            GGML_ABORT("%s failed: hipBLASLt status %d", #x, (int) st_);                \
        }                                                                              \
    } while (0)

// y = s*x, with add y = add + s*x: the rounding of a widen followed by an ADD (add may be y itself)
static __global__ void mimo_widen_f16(const half2 * __restrict__ x, float4 * y, const int64_t n4, const float s,
                                      const float4 * add) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        const float2 a = __half22float2(x[2*i]);
        const float2 b = __half22float2(x[2*i + 1]);
        float4 v = make_float4(s*a.x, s*a.y, s*b.x, s*b.y);
        if (add) {
            const float4 r = add[i];
            v = make_float4(r.x + v.x, r.y + v.y, r.z + v.z, r.w + v.w);
        }
        y[i] = v;
    }
}

namespace {
struct mimo_blt_plan {
    hipblasLtMatrixLayout_t a, b, c;
    hipblasLtMatmulAlgo_t   algo;
    size_t                  workspace;
};

struct mimo_blt_state {
    std::mutex            mu;
    hipblasLtHandle_t     handle = nullptr;
    hipblasLtMatmulDesc_t desc   = nullptr;
    // nullptr: hipBLASLt has no algorithm for that shape
    std::map<std::tuple<int64_t, int64_t, int64_t>, const mimo_blt_plan *> plans;
};
}

static const mimo_blt_plan * mimo_blt_get_plan(const int device, const int64_t M, const int64_t N, const int64_t K,
                                               hipblasLtHandle_t * handle, hipblasLtMatmulDesc_t * desc) {
    static mimo_blt_state states[GGML_CUDA_MAX_DEVICES];
    mimo_blt_state & s = states[device];
    std::lock_guard<std::mutex> lock(s.mu);
    if (!s.handle) {
        MIMO_BLT_CHECK(hipblasLtCreate(&s.handle));
        MIMO_BLT_CHECK(hipblasLtMatmulDescCreate(&s.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F));
        const hipblasOperation_t op_t = HIPBLAS_OP_T, op_n = HIPBLAS_OP_N;
        MIMO_BLT_CHECK(hipblasLtMatmulDescSetAttribute(s.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof op_t));
        MIMO_BLT_CHECK(hipblasLtMatmulDescSetAttribute(s.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof op_n));
    }
    *handle = s.handle;
    *desc   = s.desc;
    const auto key = std::make_tuple(M, N, K);
    const auto it  = s.plans.find(key);
    if (it != s.plans.end()) {
        return it->second;
    }
    mimo_blt_plan * p = new mimo_blt_plan{};
    MIMO_BLT_CHECK(hipblasLtMatrixLayoutCreate(&p->a, HIP_R_16F, K, M, K));
    MIMO_BLT_CHECK(hipblasLtMatrixLayoutCreate(&p->b, HIP_R_16F, K, N, K));
    MIMO_BLT_CHECK(hipblasLtMatrixLayoutCreate(&p->c, HIP_R_16F, M, N, M));
    hipblasLtMatmulPreference_t pref;
    MIMO_BLT_CHECK(hipblasLtMatmulPreferenceCreate(&pref));
    const uint64_t max_workspace = 64ull << 20;
    MIMO_BLT_CHECK(hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_workspace, sizeof max_workspace));
    hipblasLtMatmulHeuristicResult_t res;
    int n = 0;
    // an error status is "no algorithm" too: the caller then runs ggml's kernels
    const hipblasStatus_t st = hipblasLtMatmulAlgoGetHeuristic(s.handle, s.desc, p->a, p->b, p->c, p->c, pref, 1, &res, &n);
    MIMO_BLT_CHECK(hipblasLtMatmulPreferenceDestroy(pref));
    if (st != HIPBLAS_STATUS_SUCCESS || n < 1) {
        GGML_LOG_WARN("%s: hipBLASLt has no algorithm for M %lld N %lld K %lld (status %d), using MMQ\n", __func__, (long long) M,
                      (long long) N, (long long) K, (int) st);
        MIMO_BLT_CHECK(hipblasLtMatrixLayoutDestroy(p->a));
        MIMO_BLT_CHECK(hipblasLtMatrixLayoutDestroy(p->b));
        MIMO_BLT_CHECK(hipblasLtMatrixLayoutDestroy(p->c));
        delete p;
        p = nullptr;
    } else {
        p->algo      = res.algo;
        p->workspace = res.workspaceSize;
    }
    s.plans.emplace(key, p);
    return p;
}

bool ggml_cuda_mimo_blaslt(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
                           const ggml_tensor * add) {
    const int64_t K = src0->ne[0], M = src0->ne[1], N = src1->ne[1];
    if (add && (add->type != GGML_TYPE_F32 || !ggml_are_same_shape(add, dst) || !ggml_is_contiguous(add) ||
                ((uintptr_t) add->data) % 16 != 0)) {
        return false;
    }
    if (!mimo_wmma_device() || !ggml_is_quantized(src0->type) || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        N < kBltMinTokens || K % 8 != 0 || M % 4 != 0 || src1->ne[0] != K || dst->ne[0] != M || dst->ne[1] != N ||
        ggml_nrows(src0) != M || ggml_nrows(src1) != N || ggml_nrows(dst) != N ||
        !ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst) ||
        ((uintptr_t) dst->data) % 16 != 0) {
        return false;
    }
    const to_fp16_cuda_t to_f16_w = ggml_get_to_fp16_cuda(src0->type);
    const to_fp16_cuda_t to_f16_x = ggml_get_to_fp16_cuda(GGML_TYPE_F32);
    if (!to_f16_w || !to_f16_x) {
        return false;
    }
    hipblasLtHandle_t     handle;
    hipblasLtMatmulDesc_t desc;
    const mimo_blt_plan * p = mimo_blt_get_plan(ctx.device, M, N, K, &handle, &desc);
    if (!p) {
        return false;
    }
    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<half> w(ctx.pool(), M*K);
    ggml_cuda_pool_alloc<half> x(ctx.pool(), N*K);
    ggml_cuda_pool_alloc<half> y(ctx.pool(), M*N);
    ggml_cuda_pool_alloc<char> workspace(ctx.pool());
    void * ws = p->workspace ? workspace.alloc(p->workspace) : nullptr;
    to_f16_w(src0->data, w.get(), M*K, stream);
    to_f16_x(src1->data, x.get(), N*K, stream);
    const float alpha = 1.0f / kBltScale, beta = 0.0f;
    MIMO_BLT_CHECK(hipblasLtMatmul(handle, desc, &alpha, w.get(), p->a, x.get(), p->b, &beta, y.get(), p->c, y.get(), p->c,
                                   &p->algo, ws, p->workspace, stream));
    const int64_t n4 = M*N/4;
    mimo_widen_f16<<<(n4 + 255) / 256, 256, 0, stream>>>((const half2 *) y.get(), (float4 *) dst->data, n4, kBltScale,
                                                         add ? (const float4 *) add->data : nullptr);
    CUDA_CHECK(cudaGetLastError());
    if (!add) {
        ggml_cuda_fusion_count(ctx.device, "MUL_MAT_MIMO_BLT");  // the fused MUL_MAT + ADD counts in fusion.cu
    }
    return true;
}


namespace mimo {
// F32 GEMM for ggml's layout, both operands contiguous along k: C[n][m] = sum_k A[m][k] * B[n][k] (row strides lda,
// ldb, ldc in floats). rocBLAS has no tuned F32 kernels for gfx1151: its SGEMM ran the indexer projection
// (640 x 6144 x 6144) at 2.7 TFLOPS and the router (84 x 6144 x 6144) at 1.2 (kbench/gemm32, 2026-12-29).
// A block of 256 threads computes a 128 x 16*NJ tile (m x n), each thread an 8 x NJ piece: m = 4*tm + {0..3} and
// 64 + 4*tm + {0..3}, n = 4*tn + {0..3} (and 64 + 4*tn + {0..3} when NJ is 8). Tiles go through LDS 16 values of k at a
// time, and the next step's tiles are read into registers while the current one is multiplied. NJ 4 doubles the blocks
// for a matrix of few rows. Requires K % 16 == 0 and 16-byte aligned rows. The k loop is not unrolled: unrolled, the
// compiler hoisted every LDS load and spilled 106 registers (1.9 TFLOPS against 9.0).
static constexpr int kSgB = 128, kSgK = 16, kSgLS = kSgB + 4;

template <int NJ>
__global__ void __launch_bounds__(256) sgemm_tn(
        const float * __restrict__ A, const int64_t lda, const float * __restrict__ B, const int64_t ldb,
        float * __restrict__ C, const int64_t ldc, const int M, const int N, const int K) {
    __shared__ float as[kSgK * kSgLS];
    __shared__ float bs[kSgK * (16 * NJ + 4)];
    static_assert(NJ == 4 || NJ == 8, "NJ");
    constexpr int BN = 16 * NJ, BLS = BN + 4, NRB = NJ / 4;  // NRB: B staging items per thread
    const int tid = threadIdx.x;
    const int tm  = tid & 15, tn = tid >> 4;
    const int m0  = blockIdx.x * kSgB, n0 = blockIdx.y * BN;

    // staging: item tid + 256*r is row item/4 of the tile and k values 4*(item%4) .. +3 of the step
    const float * ap[2];
    const float * bp[NRB];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int item = tid + 256 * r, row = item >> 2, kq = item & 3;
        ap[r] = A + (int64_t) min(m0 + row, M - 1) * lda + 4 * kq;
        if (r < NRB) {
            bp[r] = B + (int64_t) min(n0 + row, N - 1) * ldb + 4 * kq;
        }
    }
    float4 ra[2], rb[NRB];
    auto gload = [&](const int k0) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            ra[r] = *(const float4 *) (ap[r] + k0);
            if (r < NRB) {
                rb[r] = *(const float4 *) (bp[r] + k0);
            }
        }
    };
    auto sstore = [&]() {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int item = tid + 256 * r, row = item >> 2, k4 = 4 * (item & 3);
            as[(k4 + 0) * kSgLS + row] = ra[r].x;
            as[(k4 + 1) * kSgLS + row] = ra[r].y;
            as[(k4 + 2) * kSgLS + row] = ra[r].z;
            as[(k4 + 3) * kSgLS + row] = ra[r].w;
            if (r < NRB) {
                bs[(k4 + 0) * BLS + row] = rb[r].x;
                bs[(k4 + 1) * BLS + row] = rb[r].y;
                bs[(k4 + 2) * BLS + row] = rb[r].z;
                bs[(k4 + 3) * BLS + row] = rb[r].w;
            }
        }
    };

    float acc[NJ][8];
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[j][i] = 0.0f;
        }
    }
    gload(0);
    sstore();
    __syncthreads();
    for (int k0 = 0; k0 < K; k0 += kSgK) {
        const bool more = k0 + kSgK < K;
        if (more) {
            gload(k0 + kSgK);
        }
#pragma unroll 1
        for (int kk = 0; kk < kSgK; ++kk) {
            const float4 a0 = *(const float4 *) (as + kk * kSgLS + 4 * tm);
            const float4 a1 = *(const float4 *) (as + kk * kSgLS + 64 + 4 * tm);
            const float4 b0 = *(const float4 *) (bs + kk * BLS + 4 * tn);
            const float4 b1 = NJ == 8 ? *(const float4 *) (bs + kk * BLS + 64 + 4 * tn) : b0;
            const float a[8] = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w };
            const float b[8] = { b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w };
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[j][i] = fmaf(a[i], b[j], acc[j][i]);
                }
            }
        }
        __syncthreads();
        if (more) {
            sstore();
            __syncthreads();
        }
    }
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
        const int n = n0 + (j < 4 ? 4 * tn + j : 64 + 4 * tn + j - 4);
        if (n >= N) {
            continue;
        }
        float * cp = C + (int64_t) n * ldc;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int m = m0 + 64 * h + 4 * tm;
            if (m + 3 < M) {
                *(float4 *) (cp + m) = make_float4(acc[j][4 * h], acc[j][4 * h + 1], acc[j][4 * h + 2], acc[j][4 * h + 3]);
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (m + i < M) {
                        cp[m + i] = acc[j][4 * h + i];
                    }
                }
            }
        }
    }
}
} // namespace mimo

// The router's F32 matmul (256 x 4096 weights) over many tokens through mimo::sgemm_tn in place of hipBLAS's SGEMM: 2D,
// rows contiguous along k and 16-byte aligned, k a multiple of 16, at least 32 columns (fewer go to ggml's mat-vec
// kernels). Returns false, having done nothing, when the shapes do not fit.
static bool mimo_aligned16(const ggml_tensor * t) {
    return ((uintptr_t) t->data) % 16 == 0 && t->nb[0] == ggml_type_size(t->type) &&
        t->nb[1] % 16 == 0 && t->nb[2] % 16 == 0 && t->nb[3] % 16 == 0;
}

bool ggml_cuda_mimo_sgemm(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    if (!mimo_wmma_device() || src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t K = src0->ne[0], M = src0->ne[1], N = src1->ne[1];
    if (src1->ne[0] != K || dst->ne[0] != M || dst->ne[1] != N || K % mimo::kSgK != 0 || N < 32 || M > INT32_MAX || N > INT32_MAX ||
        src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1 ||
        !mimo_aligned16(src0) || !mimo_aligned16(src1) || !mimo_aligned16(dst) || (N + mimo::kSgB - 1) / mimo::kSgB > 65535) {
        return false;
    }
    mimo::sgemm_tn<8><<<dim3((M + mimo::kSgB - 1) / mimo::kSgB, (N + mimo::kSgB - 1) / mimo::kSgB), 256, 0, ctx.stream()>>>(
        (const float *) src0->data, src0->nb[1] / 4, (const float *) src1->data, src1->nb[1] / 4,
        (float *) dst->data, dst->nb[1] / 4, (int) M, (int) N, (int) K);
    CUDA_CHECK(cudaGetLastError());
    ggml_cuda_fusion_count(ctx.device, "MUL_MAT_MIMO_SGEMM");
    return true;
}

// Routed experts at prefill (mimo-moe.cuh): iq2_xxs / iq3_xxs / iq2_xs / iq1_m / q2_K MUL_MAT_ID, ahead of ggml's MMQ,
// once the routed entries average kMoeMinPerExpert per expert. ggml's helper sorts them by expert into tiles of BN; the
// input goes to F16 once per call. kbench/mmid on layer 30's experts (84, 4 used), against MMQ: 288 tokens (13.7 per expert) 0-13% slower,
// 352 tokens 30-40% faster, 512 26-41%, 1024 33-53%, 8192 27-37%. Below kMoeWidePerExpert the 64-token tile wins on
// uniform routing (512 tokens: 5.01 against 5.56 ms), above it the 128-token one (1024: 6.71 against 7.26).
static constexpr int64_t kMoeMinPerExpert = 16, kMoeWidePerExpert = 32;

static mimo::moe_tables * mimo_moe_tables(cudaStream_t stream) {
    static std::mutex mu;
    static mimo::moe_tables * t = nullptr;
    std::lock_guard<std::mutex> lock(mu);
    if (!t) {
        hipStreamCaptureStatus st;
        CUDA_CHECK(hipStreamIsCapturing(stream, &st));
        if (st != hipStreamCaptureStatusNone) {
            return nullptr;  // built at the first call outside a graph capture
        }
        CUDA_CHECK(cudaMalloc(&t, sizeof(*t)));
        mimo::moe_tables_init<<<1, 256, 0, stream>>>(t);
        CUDA_CHECK(cudaGetLastError());
    }
    return t;
}

// up == nullptr: dst = MUL_MAT_ID(src0, src1, ids). Otherwise src0 is the gate projection and dst = swiglu(MUL_MAT_ID(src0),
// MUL_MAT_ID(up)), in one pass over the routed entries.
static bool mimo_moe_run(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * up, const ggml_tensor * src1,
                         const ggml_tensor * ids, ggml_tensor * dst) {
    const int type = src0->type == GGML_TYPE_IQ2_XXS ? 0 : src0->type == GGML_TYPE_IQ3_XXS ? 1 : src0->type == GGML_TYPE_IQ2_XS ? 2 :
                     src0->type == GGML_TYPE_IQ1_M ? 3 : src0->type == GGML_TYPE_Q2_K ? 4 : -1;
    const int walign = type == 4 ? 4 : 2;  // q2_K reads 32-bit words
    if (type < 0 || !mimo_wmma_device() || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        ids->type != GGML_TYPE_I32) {
        return false;
    }
    const int64_t K = src0->ne[0], M = src0->ne[1], n_exp = src0->ne[2];
    const int64_t n_used = ids->ne[0], n_tok = ids->ne[1], n_ent = n_used * n_tok;
    // gate + up: 256-row blocks (8 waves along M), 128 gate rows each; one projection: 128-row blocks (4 waves).
    // kbench/moe: 8 waves along M take 1.3-2.5 % less on gate + up from 1209 to 8192 tokens (5-6 % at 400-512), and the
    // same or up to 4 % more on the down projection.
    const int64_t bm = 128;
    if (n_ent < kMoeMinPerExpert * n_exp || K % QK_K != 0 || M % bm != 0 || src0->ne[3] != 1 || src1->ne[3] != 1 ||
        src0->nb[1] != (size_t) ggml_row_size(src0->type, K) || ((uintptr_t) src0->data) % walign != 0 ||
        src0->nb[1] % walign != 0 || src0->nb[2] % walign != 0 ||
        src1->ne[0] != K || (src1->ne[1] != 1 && src1->ne[1] != n_used) || src1->ne[2] != n_tok ||
        dst->ne[0] != M || dst->ne[1] != n_used || dst->ne[2] != n_tok || ids->nb[0] != sizeof(int32_t) ||
        !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (up && (up->type != src0->type || !ggml_are_same_shape(up, src0) || up->nb[1] != src0->nb[1] || up->nb[2] != src0->nb[2] ||
               ((uintptr_t) up->data) % walign != 0)) {
        return false;
    }
    cudaStream_t stream = ctx.stream();
    const mimo::moe_tables * tab = mimo_moe_tables(stream);
    if (!tab) {
        return false;
    }
    const int BN = n_ent >= kMoeWidePerExpert * n_exp ? 128 : 64;
    const int64_t ntiles = ggml_cuda_mm_ids_n_tiles(n_exp, n_ent, BN);
    if (ntiles > 65535) {
        return false;
    }
    // src1 to F16 first: the helper zeroes dst rows of unused slots, and dst may take memory that src1 frees
    ggml_cuda_pool_alloc<half> x16(ctx.pool(), ggml_nelements(src1));
    ggml_get_to_fp16_cuda(GGML_TYPE_F32)(src1->data, x16.get(), ggml_nelements(src1), stream);
    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), n_ent);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), n_ent);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tiles(ctx.pool(), ntiles);
    const int64_t s1 = dst->nb[1] / sizeof(float), s2 = dst->nb[2] / sizeof(float);
    ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), tiles.get(), (int) n_exp, (int) n_tok,
                                   (int) n_used, (int) src1->ne[1], BN, (int) (ids->nb[1] / sizeof(int32_t)),
                                   (int) (src1->nb[2] / src1->nb[1]), /*write_inverse =*/ false, dst->data, (int) M, s1, s2, GGML_TYPE_F32,
                                    stream);
    CUDA_CHECK(cudaGetLastError());
    const dim3 grid((unsigned) (M / bm), (unsigned) ntiles);
    const char * w = (const char *) src0->data;
    const char * w2 = up ? (const char *) up->data : nullptr;
    const _Float16 * x = (const _Float16 *) x16.get();
    float * c = (float *) dst->data;
    const int4 * tl = (const int4 *) tiles.get();
#define MIMO_MOE_LAUNCH(T_, B_, G_)                                                                                         \
    mimo::moe_hgemm<T_, B_, G_, G_ ? 8 : 4><<<grid, G_ ? 512 : 256, 0, stream>>>(tab, w, w2, src0->nb[2], src0->nb[1], x, K,   \
                                                                                ids_src1.get(), c, s1, ids_dst.get(), tl,     \
                                                                                (int) K)
#define MIMO_MOE_TYPE(T_)                                                                                                    \
    if (up) {                                                                                                                \
        if (BN == 128) { MIMO_MOE_LAUNCH(T_, 128, true); } else { MIMO_MOE_LAUNCH(T_, 64, true); }                          \
    } else {                                                                                                                 \
        if (BN == 128) { MIMO_MOE_LAUNCH(T_, 128, false); } else { MIMO_MOE_LAUNCH(T_, 64, false); }                        \
    }
    switch (type) {
        case 0: MIMO_MOE_TYPE(0); break;
        case 1: MIMO_MOE_TYPE(1); break;
        case 2: MIMO_MOE_TYPE(2); break;
        case 3: MIMO_MOE_TYPE(3); break;
        default: MIMO_MOE_TYPE(4); break;
    }
#undef MIMO_MOE_TYPE
#undef MIMO_MOE_LAUNCH
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_mimo_moe(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
                        ggml_tensor * dst) {
    if (!mimo_moe_run(ctx, src0, nullptr, src1, ids, dst)) {
        return false;
    }
    ggml_cuda_fusion_count(ctx.device, "MUL_MAT_ID_MIMO_MOE");  // the fused gate + up counts in fusion.cu
    return true;
}

bool ggml_cuda_mimo_moe_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, ggml_tensor * glu) {
    if (gate->op != GGML_OP_MUL_MAT_ID || up->op != GGML_OP_MUL_MAT_ID || glu->op != GGML_OP_GLU ||
        ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(glu, 1) != 0 || glu->src[0] != gate || glu->src[1] != up ||
        gate->src[1] != up->src[1] || gate->src[2] != up->src[2] || ggml_get_src_scale(gate, 0) || ggml_get_src_scale(up, 0) ||
        ggml_get_op_params_i32(gate, 1) != GGML_HINT_NONE || ggml_get_op_params_i32(up, 1) != GGML_HINT_NONE ||
        !ggml_are_same_shape(glu, gate)) {
        return false;
    }
    return mimo_moe_run(ctx, gate->src[0], up->src[0], gate->src[1], gate->src[2], glu);
}
