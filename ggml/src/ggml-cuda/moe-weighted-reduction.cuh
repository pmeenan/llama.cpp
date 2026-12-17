#include "common.cuh"

// with ids, expert_scale has one value per expert and each slot takes the scale of its expert id
void ggml_cuda_op_moe_weighted_reduction(ggml_backend_cuda_context & ctx,
                                         const ggml_tensor *         experts,
                                         const ggml_tensor *         expert_scale,
                                         const ggml_tensor *         weights,
                                         ggml_tensor *               dst,
                                         const ggml_tensor *         ids = nullptr);

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
void ggml_cuda_op_moe_combine(ggml_backend_cuda_context & ctx, const ggml_tensor * experts,
                              const ggml_tensor * weights, ggml_tensor * dst, bool compact);
#endif
