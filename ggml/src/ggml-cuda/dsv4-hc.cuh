#include "common.cuh"
#include "ggml.h"

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst, bool compact = false);
// gate_scale_in/gate_scale_out: the SCALE nodes of a fused [SCALE ->] SIGMOID -> SCALE chain feeding src[2]
void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in = nullptr, const ggml_tensor * gate_scale_out = nullptr);
// fused MUL(x, scale_in) -> ADD(base) -> SIGMOID -> SCALE, dst is the SCALE node
void ggml_cuda_op_dsv4_hc_weights(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * scale_in,
        const ggml_tensor * base, ggml_tensor * dst);

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
void ggml_cuda_op_dsv4_hc_corridor(ggml_backend_cuda_context & ctx, ggml_tensor * streams, ggml_tensor * post,
        ggml_tensor * comb, ggml_tensor * dst);
void ggml_cuda_op_dsv4_hc_post_norm(ggml_backend_cuda_context & ctx, ggml_tensor * post, ggml_tensor * dst,
        bool input, bool output);

// the block output of an HC post: the weighted sum of the expert rows plus the shared expert times SIGMOID(gate)
struct ggml_cuda_dsv4_hc_moe {
    const ggml_tensor * experts; // [n_embd, n_expert_used, n_tokens]
    const ggml_tensor * weights; // [1, n_expert_used, n_tokens]
    const ggml_tensor * shared;  // [n_embd, n_tokens]
    const ggml_tensor * gate;    // [1, n_tokens]
};

// fused RMS_NORM -> MUL -> MUL_MAT -> SCALE -> SILU -> MUL_MAT -> DSV4_HC_PRE of qwen4exp, see ggml_cuda_try_fuse
// gains: the logits of a fused SIGMOID -> SCALE -> DSV4_HC_POST that produces the streams, or nullptr
// moe: computes the block output of that post, or nullptr
void ggml_cuda_op_dsv4_hc_mix(ggml_backend_cuda_context & ctx, const ggml_tensor * rms, const ggml_tensor * gamma,
        const ggml_tensor * down_mm, ggml_tensor * scaled, const ggml_tensor * up_mm, ggml_tensor * mixed,
        const ggml_tensor * gains, float gain_scale, const ggml_cuda_dsv4_hc_moe * moe, bool expert, bool input, bool output);
#endif
