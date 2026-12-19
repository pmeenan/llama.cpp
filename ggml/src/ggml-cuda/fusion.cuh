#pragma once

#include "common.cuh"
#include "ggml-backend-impl.h"

// whether a mat-vec node can use the fused MMVQ path
bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor);
bool ggml_cuda_should_fold_mmvq_scale(const ggml_tensor * dst);

// returns true if a scaled matmul applied its weight scale in-kernel
bool ggml_cuda_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_mul_mat_scale(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Consumer indices of private F32 buffers and deferred fusions for this evaluation.
struct ggml_cuda_fusion_carry {
    int expert_node = -1;
    int hc_residual_node = -1;
    int factored_attn = -1;
};

// try and fuse nodes starting at node i and return the number of nodes to skip
int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i, ggml_cuda_fusion_carry & carry);

#if defined(FLASH_ATTN_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
int ggml_cuda_find_factored_attn(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i, ggml_backend_graph_optimize_params * params);
#endif

// add alloc deps for the fusions that need their inputs to stay alive (called from graph_optimize)
void ggml_cuda_fusion_add_alloc_deps(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);

// [TAG_CONVERT_SCRATCH] reserve the converted copy of producer outputs read by quantized matmuls (called from graph_optimize)
void ggml_cuda_convert_add_scratch(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);

// [TAG_CONVERT_SCRATCH] the rows of src1 as type, written by its producer in this evaluation, or nullptr
const void * ggml_cuda_convert_lookup(const ggml_backend_cuda_context & ctx, const ggml_tensor * src1, ggml_type type);
