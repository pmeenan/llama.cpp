#include "moe-weighted-reduction.cuh"
#include "convert.cuh"

// ids of the selected experts, [n_expert_used, n_tokens] with row stride in elements
struct moe_expert_ids {
    const int32_t * ids;
    int64_t         stride;
    int64_t         n_expert;
};

// T: type of the experts and of dst (float or nv_bfloat16), the sum is F32
// by_id: expert_scale has one value per expert, a slot takes the scale of its id (1 for a skipped slot)
template <typename T, bool by_id>
static __global__ void moe_weighted_reduction(const T *     __restrict__ experts,
                                              const float * __restrict__ expert_scale,
                                              const float * __restrict__ weights,
                                              T *           __restrict__ dst,
                                              const int64_t n_embd,
                                              const int     n_expert_used,
                                              const moe_expert_ids expert_ids) {
    const int64_t token = blockIdx.x;
    const int64_t col   = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= n_embd) {
        return;
    }

    const uint64_t first_row   = (uint64_t) token * n_expert_used;
    auto slot_scale = [&](const int slot) {
        if constexpr (by_id) {
            const int32_t id = expert_ids.ids[token * expert_ids.stride + slot];
            return id >= 0 && id < expert_ids.n_expert ? expert_scale[id] : 1.0f;
        } else {
            return expert_scale != nullptr ? expert_scale[first_row + slot] : 1.0f;
        }
    };

    const float    first_scale = slot_scale(0);
    float          sum         = (ggml_cuda_cast<float>(experts[first_row * n_embd + col]) * first_scale) * weights[first_row];

    for (int expert = 1; expert < n_expert_used; ++expert) {
        const uint64_t row   = first_row + expert;
        const float   scale = slot_scale(expert);
        sum += (ggml_cuda_cast<float>(experts[row * n_embd + col]) * scale) * weights[row];
    }
    dst[token * n_embd + col] = ggml_cuda_cast<T>(sum);
}

template <typename T, bool by_id = false>
static void launch_moe_weighted_reduction(const T *     experts,
                                          const float * expert_scale,
                                          const float * weights,
                                          T *           dst,
                                          int64_t       n_embd,
                                          int64_t       n_tokens,
                                          int           n_expert_used,
                                          cudaStream_t  stream,
                                          moe_expert_ids expert_ids = {}) {
    constexpr int threads = 256;
    const dim3 blocks(n_tokens, (n_embd + threads - 1) / threads, 1);
    moe_weighted_reduction<T, by_id>
        <<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, dst, n_embd, n_expert_used, expert_ids);
}

void ggml_cuda_op_moe_weighted_reduction(ggml_backend_cuda_context & ctx,
                                         const ggml_tensor *         experts,
                                         const ggml_tensor *         expert_scale,
                                         const ggml_tensor *         weights,
                                         ggml_tensor *               dst,
                                         const ggml_tensor *         ids) {
    GGML_ASSERT(experts->type == GGML_TYPE_F32 || experts->type == GGML_TYPE_BF16);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(expert_scale == nullptr || expert_scale->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == experts->type);
    GGML_ASSERT(ggml_is_contiguous(experts));
    GGML_ASSERT(ggml_is_contiguous(weights));
    GGML_ASSERT(expert_scale == nullptr || ggml_is_contiguous(expert_scale));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int64_t n_embd        = experts->ne[0];
    const int64_t n_expert_used = experts->ne[1];
    const int64_t n_tokens      = experts->ne[2] * experts->ne[3];
    cudaStream_t  stream        = ctx.stream();

    const float * expert_scale_d = expert_scale ? (const float *) expert_scale->data : nullptr;
    if (ids) {
        GGML_ASSERT(experts->type == GGML_TYPE_F32 && expert_scale && ggml_is_vector(expert_scale));
        GGML_ASSERT(ids->type == GGML_TYPE_I32 && ids->ne[0] == n_expert_used && ids->ne[1] == n_tokens);
        GGML_ASSERT(ids->nb[0] == sizeof(int32_t) && ids->nb[1] % sizeof(int32_t) == 0);
        const moe_expert_ids expert_ids = { (const int32_t *) ids->data, (int64_t) (ids->nb[1] / sizeof(int32_t)), expert_scale->ne[0] };
        launch_moe_weighted_reduction<float, true>((const float *) experts->data, expert_scale_d, (const float *) weights->data,
                                                   (float *) dst->data, n_embd, n_tokens, (int) n_expert_used, stream, expert_ids);
    } else if (experts->type == GGML_TYPE_BF16) {
        launch_moe_weighted_reduction((const nv_bfloat16 *) experts->data, expert_scale_d, (const float *) weights->data,
                                      (nv_bfloat16 *) dst->data, n_embd, n_tokens, (int) n_expert_used, stream);
    } else {
        launch_moe_weighted_reduction((const float *) experts->data, expert_scale_d, (const float *) weights->data,
                                      (float *) dst->data, n_embd, n_tokens, (int) n_expert_used, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
template <bool compact>
static __device__ __forceinline__ float4 moe_load_expert(const float4 * x, size_t i) {
    if constexpr (!compact) {
        return x[i];
    }
    const auto * p = (const nv_bfloat162 *) x;
    const float2 a = __bfloat1622float2(p[2*i]);
    const float2 b = __bfloat1622float2(p[2*i+1]);
    return make_float4(a.x, a.y, b.x, b.y);
}

template <bool compact>
static __global__ void moe_combine(const float4 * __restrict__ experts,
                                   const float *  __restrict__ weights,
                                   const float4 * __restrict__ shared,
                                   const float *  __restrict__ gate,
                                   float4 *       __restrict__ dst,
                                   uint32_t width, uint32_t slots) {
    const uint32_t token = blockIdx.y;
    const uint32_t col   = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width) {
        return;
    }

    const uint32_t i     = token * width + col;
    const uint32_t first = token * slots;
    const float    g     = 1.0f / (1.0f + expf(-gate[token]));
    const float4   s     = shared[i];
    const float4   x     = moe_load_expert<compact>(experts, first * width + col);
    const float    w     = weights[first];
    float4 sum = make_float4(x.x * w, x.y * w, x.z * w, x.w * w);
    for (uint32_t j = 1; j < slots; ++j) {
        const float4 v = moe_load_expert<compact>(experts, (first + j) * width + col);
        const float  a = weights[first + j];
        sum.x += v.x * a;
        sum.y += v.y * a;
        sum.z += v.z * a;
        sum.w += v.w * a;
    }

    // Round the shared product before adding it to the routed sum.
    dst[i] = make_float4(sum.x + __fmul_rn(s.x, g), sum.y + __fmul_rn(s.y, g),
                         sum.z + __fmul_rn(s.z, g), sum.w + __fmul_rn(s.w, g));
}

void ggml_cuda_op_moe_combine(ggml_backend_cuda_context & ctx, const ggml_tensor * experts,
                              const ggml_tensor * weights, ggml_tensor * dst, bool compact) {
    const ggml_tensor * mul = dst->src[1];
    const uint32_t width = (uint32_t) (dst->ne[0] / 4);
    constexpr int threads = 256;
    const dim3 blocks((width + threads - 1) / threads, dst->ne[1]);
    auto kernel = compact ? moe_combine<true> : moe_combine<false>;
    kernel<<<blocks, threads, 0, ctx.stream()>>>(
        (const float4 *) experts->data, (const float *) weights->data, (const float4 *) mul->src[0]->data,
        (const float *) mul->src[1]->src[0]->data, (float4 *) dst->data, width, (uint32_t) experts->ne[1]);
    CUDA_CHECK(cudaGetLastError());
}
#endif
