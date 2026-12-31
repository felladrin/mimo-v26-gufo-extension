#pragma once

#include "common-context.cuh"

// MiMo-V2.6 prefill matmuls (mimo.cu), RDNA3/3.5 only. Each returns false, having done nothing, when the device, the
// types or the shapes do not fit, and the caller then runs ggml's own kernels.

// Dense quantized MUL_MAT over at least 512 tokens through F16 and hipBLASLt. add != nullptr: dst = add + src0 x src1 (the
// ADD node of a MUL_MAT + ADD pair, add its other operand); with add2 too, dst = add2 + (add + src0 x src1).
bool ggml_cuda_mimo_blaslt(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
                           const ggml_tensor * add = nullptr, const ggml_tensor * add2 = nullptr);

// F32 MUL_MAT (the router) over at least 32 tokens through mimo::sgemm_tn
bool ggml_cuda_mimo_sgemm(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

// iq2_xxs / iq3_xxs / iq2_xs / iq1_m / q2_K MUL_MAT_ID once the routed entries average 16 per expert, through F16 WMMA
// (mimo-moe.cuh)
bool ggml_cuda_mimo_moe(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
                        ggml_tensor * dst);

// glu = swiglu(gate, up) of two such MUL_MAT_IDs of one input in one kernel, the gate and up values never leaving it
bool ggml_cuda_mimo_moe_glu(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, ggml_tensor * glu);
