#include "common.cuh"
#include "ggml.h"

// fused-kernel recurrent-state output; strides in elements (per-seq stride is always D, set in-kernel)
struct ggml_cuda_gated_delta_net_fused_cache {
    float * data;        // rollback slot 0
    int64_t slot_stride; // between rollback slots (0 when K==1)

    // rs_replay: the cpys of the k, v, g, beta inputs into the pending rows, null when not fused
    float * in_dst[4] = {};
    int64_t in_nb2[4] = {}; // token stride in elements
    int64_t in_nb3[4] = {}; // seq stride in elements
};

void ggml_cuda_op_gated_delta_net(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// same op, but writes the snapshot(s) into the cache instead of dst (see ggml_cuda_try_gdn_cache_fusion)
void ggml_cuda_op_gated_delta_net_fused_cache(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                                              ggml_cuda_gated_delta_net_fused_cache cache);

// the inputs that the kernel computes itself: q and k as rms_norm + scale of the raw rows, beta as the sigmoid of
// the logits, the gate as softplus(alpha + dt)*a. alpha has the strides of beta
struct ggml_cuda_gated_delta_net_prologue {
    const float * q;
    const float * k;
    int64_t       sq1, sq2, sq3; // head, token and seq strides of q and k in elements
    float         eps;           // of the rms_norm
    float         qk_scale;      // of the scale after it
    const float * beta;
    int64_t       sb1, sb2, sb3;
    const float * alpha;
    const float * dt;            // [H]
    const float * a;             // [H]
};

// whether dst with these fused stores runs the kernel that takes the tokens one by one, the only one with a prologue
bool ggml_cuda_gated_delta_net_prologue_supported(int device, const ggml_tensor * dst, const ggml_cuda_gated_delta_net_fused_cache & cache);

// the gdn with the fused stores and the prologue (see ggml_cuda_try_fuse_gdn_prologue)
void ggml_cuda_op_gated_delta_net_prologue(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                                           ggml_cuda_gated_delta_net_fused_cache cache,
                                           ggml_cuda_gated_delta_net_prologue pro);

// one sequence of a layer with 128-wide heads, from the convolution to the gated output norm (see
// ggml_cuda_try_fuse_gdn_chunk): SILU(SSM_CONV) of the qkv rows, the q and k norms, softplus(alpha + dt)*a,
// sigmoid(beta), the gdn, then RMS_NORM * norm_w * act(z), in the arithmetic of the separate ops
struct ggml_cuda_gdn_chunk_args {
    const float * x;         // qkv rows before the convolution, row t at t * x_stride
    float *       history;   // the 3 rows before x, channel c at 3 c; gets the last 3 rows of x
    const float * weight;    // [4, channels]
    const float * alpha;     // head h of token t at t * ab_stride + h
    const float * beta;      // as alpha
    const float * dt;        // [heads]
    const float * ssm_a;     // [heads]
    const float * state_in;  // [heads][128 v][128 k]
    float *       state_out; // as state_in, may be state_in
    const float * z;         // head h of token t at t * z_stride + 128 h
    const float * norm_w;    // [128]
    float *       dst;       // [128, heads, tokens], may be z
    int           heads;
    int           qk_heads;
    int           tokens;
    int64_t       x_stride;
    int64_t       z_stride;
    int64_t       ab_stride;
    float         eps;       // of the q and k norms
    float         l2_scale;  // of the q and k norms
    float         norm_eps;
    bool          silu;      // act: SILU, else SIGMOID
};

// the kernel can run for some batch of one sequence with these heads: where GATED_DELTA_NET takes its MMA path
bool ggml_cuda_gdn_chunk_available(int device, int64_t heads, int64_t qk_heads);

bool ggml_cuda_gdn_chunk_supported(int device, const ggml_cuda_gdn_chunk_args & args);

// also stores the last 3 rows of x into the history
void ggml_cuda_gdn_chunk_launch(const ggml_cuda_gdn_chunk_args & args, cudaStream_t stream);
