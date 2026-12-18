#include "common.cuh"
#include "convert.cuh"
#include "dsv4-hc.cuh"
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "cp-async.cuh"
#include "mma.cuh"
#include "mmq.cuh"
#include "unary.cuh"
#endif


static constexpr int DSV4_HC = 4;


static __device__ void dsv4_hc_comb_norm_cols(float * comb, float eps) {
    for (int idst = 0; idst < DSV4_HC; ++idst) {
        float sum = eps;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __device__ void dsv4_hc_comb_norm_rows(float * comb, float eps) {
    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float sum = eps;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __global__ void dsv4_hc_comb_f32(
        const float * mixes,
        const float * scale,
        const float * base,
        float * dst,
        int64_t n_tokens,
        int64_t sm0,
        int64_t sm1,
        int64_t ss0,
        int64_t sb0,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float eps,
        int32_t n_iter) {
    constexpr int comb_offset = 2*DSV4_HC;

    ggml_cuda_pdl_lc();
    const int64_t it = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (it >= n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const float scale_comb = scale[2*ss0];
    float comb[DSV4_HC*DSV4_HC];

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float max = -INFINITY;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = mixes[(comb_offset + idx)*sm0 + it*sm1] * scale_comb + base[(comb_offset + idx)*sb0];
            comb[idx] = v;
            max = fmaxf(max, v);
        }

        float sum = 0.0f;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = expf(comb[idx] - max);
            comb[idx] = v;
            sum += v;
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            comb[idx] = comb[idx] * inv_sum + eps;
        }
    }

    dsv4_hc_comb_norm_cols(comb, eps);
    for (int32_t i = 1; i < n_iter; ++i) {
        dsv4_hc_comb_norm_rows(comb, eps);
        dsv4_hc_comb_norm_cols(comb, eps);
    }

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            dst[idst*sd0 + isrc*sd1 + it*sd2] = comb[idx];
        }
    }
}

template <bool gated, typename T, typename X>
static __global__ void dsv4_hc_pre(
        const X * x,
        const T * weights,
        T * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sx2,
        int64_t sw0,
        int64_t sw1,
        int64_t sw2,
        int64_t sd0,
        int64_t sd1,
        float   scale) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0 = ir % n_embd;
    const int64_t it = ir / n_embd;

    float sum = 0.0f;
    for (int64_t ih = 0; ih < hc; ++ih) {
        const float xv = ggml_cuda_cast<float>(x[i0*sx0 + ih*sx1 + it*sx2]);
        float wv;
        if constexpr (gated) {
            wv = 1.0f / (1.0f + expf(-ggml_cuda_cast<float>(weights[i0*sw0 + ih*sw1 + it*sw2])));
        } else {
            wv = ggml_cuda_cast<float>(weights[ih*sw0 + it*sw1]);
        }
        sum += xv * wv;
    }

    dst[i0*sd0 + it*sd1] = ggml_cuda_cast<T>(scale * sum);
}

// gated: post = gate_scale_out*sigmoid(gate_scale_in*post), the fused SCALE -> SIGMOID -> SCALE chain of qwen4exp
template <bool has_comb, bool gated, typename T>
static __global__ void dsv4_hc_post(
        const T * x,
        const T * residual,
        const T * post,
        const T * comb,
        T * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sr0,
        int64_t sr1,
        int64_t sr2,
        int64_t sp0,
        int64_t sp1,
        int64_t sc0,
        int64_t sc1,
        int64_t sc2,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float gate_scale_in,
        float gate_scale_out) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * hc * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0   = ir % n_embd;
    const int64_t idst = (ir / n_embd) % hc;
    const int64_t it   = ir / (n_embd * hc);

    float p = ggml_cuda_cast<float>(post[idst*sp0 + it*sp1]);
    if constexpr (gated) {
        p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
    }

    float sum = ggml_cuda_cast<float>(x[i0*sx0 + it*sx1]) * p;
    if constexpr (has_comb) {
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            sum += ggml_cuda_cast<float>(residual[i0*sr0 + isrc*sr1 + it*sr2]) * ggml_cuda_cast<float>(comb[idst*sc0 + isrc*sc1 + it*sc2]);
        }
    } else {
        sum += ggml_cuda_cast<float>(residual[i0*sr0 + idst*sr1 + it*sr2]);
    }

    dst[i0*sd0 + idst*sd1 + it*sd2] = ggml_cuda_cast<T>(sum);
}

// fused dst = scale_out*sigmoid(x*scale_in + base) + bias_out
static __global__ void dsv4_hc_weights_f32(
        const float * x,
        const float * scale_in,
        const float * base,
        float * dst,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx1,
        int64_t sd1,
        float scale_out,
        float bias_out) {
    ggml_cuda_pdl_lc();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= hc * n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t ih = i % hc;
    const int64_t it = i / hc;

    const float v = x[ih + it*sx1] * scale_in[0] + base[ih];
    dst[ih + it*sd1] = scale_out / (1.0f + expf(-v)) + bias_out;
}

void ggml_cuda_op_dsv4_hc_weights(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * scale_in,
        const ggml_tensor * base, ggml_tensor * dst) {
    const int64_t hc       = x->ne[0];
    const int64_t n_tokens = x->ne[1];

    const int block_size = 256;
    const int64_t nr = hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_weights_f32, launch_params,
            (const float *) x->data, (const float *) scale_in->data, (const float *) base->data, (float *) dst->data,
            hc, n_tokens,
            (int64_t) (x->nb[1] / sizeof(float)), (int64_t) (dst->nb[1] / sizeof(float)),
            ggml_get_op_params_f32(dst, 0), ggml_get_op_params_f32(dst, 1));
}

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mixes = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    const ggml_tensor * base  = dst->src[2];

    GGML_ASSERT(mixes->type == GGML_TYPE_F32);
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(base->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    constexpr int64_t hc_mix_dim = (2 + DSV4_HC)*DSV4_HC;

    GGML_ASSERT(mixes->ne[0] == hc_mix_dim);
    GGML_ASSERT(dst->ne[0] == DSV4_HC);
    GGML_ASSERT(dst->ne[1] == DSV4_HC);
    GGML_ASSERT(dst->ne[2] == mixes->ne[1]);
    GGML_ASSERT(scale->ne[0] >= 3);
    GGML_ASSERT(base->ne[0] == hc_mix_dim);

    GGML_TENSOR_LOCALS(size_t, nbm, mixes, nb);
    GGML_TENSOR_LOCALS(size_t, nbs, scale, nb);
    GGML_TENSOR_LOCALS(size_t, nbb, base,  nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,   nb);

    const int64_t n_tokens = mixes->ne[1];
    const float eps = ggml_get_op_params_f32(dst, 0);
    const int32_t n_iter = ggml_get_op_params_i32(dst, 1);

    const int block_size = 256;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((n_tokens + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_comb_f32, launch_params,
            (const float *) mixes->data, (const float *) scale->data, (const float *) base->data, (float *) dst->data,
            n_tokens,
            nbm0 / sizeof(float), nbm1 / sizeof(float),
            nbs0 / sizeof(float),
            nbb0 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            eps, n_iter);
}

template <typename T, typename X = T>
static void dsv4_hc_pre_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x       = dst->src[0];
    const ggml_tensor * weights = dst->src[1];

    GGML_ASSERT(x->type == dst->type);
    GGML_ASSERT(weights->type == dst->type);

    GGML_TENSOR_LOCALS(size_t, nbx, x,       nb);
    GGML_TENSOR_LOCALS(size_t, nbw, weights, nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,     nb);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;

    const int block_size = 256;
    const int64_t nr = n_embd * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = gated ? dsv4_hc_pre<true, T, X> : dsv4_hc_pre<false, T, X>;
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const X *) x->data, (const T *) weights->data, (T *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(T), nbx1 / sizeof(T), nbx2 / sizeof(T),
            nbw0 / sizeof(T), nbw1 / sizeof(T), nbw2 / sizeof(T),
            nbd0 / sizeof(T), nbd1 / sizeof(T),
            scale);
}

void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst, bool compact) {
    if (compact) {
        GGML_ASSERT(dst->type == GGML_TYPE_F32);
        dsv4_hc_pre_cuda<float, nv_bfloat16>(ctx, dst);
        return;
    }
    switch (dst->type) {
        case GGML_TYPE_F32:
            dsv4_hc_pre_cuda<float>(ctx, dst);
            break;
        case GGML_TYPE_BF16:
            dsv4_hc_pre_cuda<nv_bfloat16>(ctx, dst);
            break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(dst->type));
    }
}

template <typename T>
static void dsv4_hc_post_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * comb     = dst->src[3];

    // when fused, read the raw post weights from before the [SCALE ->] SIGMOID -> SCALE chain
    const bool          gated = gate_scale_out != nullptr;
    const ggml_tensor * post  = gated
        ? (gate_scale_in != nullptr ? gate_scale_in->src[0] : gate_scale_out->src[0]->src[0])
        : dst->src[2];

    const float gate_in  = (gated && gate_scale_in != nullptr) ? ggml_get_op_params_f32(gate_scale_in,  0) : 1.0f;
    const float gate_out = gated ? ggml_get_op_params_f32(gate_scale_out, 0) : 1.0f;

    GGML_ASSERT(x->type == dst->type);
    GGML_ASSERT(residual->type == dst->type);
    GGML_ASSERT(post->type == dst->type);
    GGML_ASSERT(comb == nullptr || comb->type == dst->type);

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    const size_t nbc0 = comb ? comb->nb[0] : 0;
    const size_t nbc1 = comb ? comb->nb[1] : 0;
    const size_t nbc2 = comb ? comb->nb[2] : 0;

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    const int block_size = 256;
    const int64_t nr = n_embd * hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = comb ? (gated ? dsv4_hc_post<true,  true, T> : dsv4_hc_post<true,  false, T>)
                       : (gated ? dsv4_hc_post<false, true, T> : dsv4_hc_post<false, false, T>);
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const T *) x->data, (const T *) residual->data,
            (const T *) post->data, comb ? (const T *) comb->data : nullptr, (T *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(T), nbx1 / sizeof(T),
            nbr0 / sizeof(T), nbr1 / sizeof(T), nbr2 / sizeof(T),
            nbp0 / sizeof(T), nbp1 / sizeof(T),
            nbc0 / sizeof(T), nbc1 / sizeof(T), nbc2 / sizeof(T),
            nbd0 / sizeof(T), nbd1 / sizeof(T), nbd2 / sizeof(T),
            gate_in, gate_out);
}

void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    switch (dst->type) {
        case GGML_TYPE_F32:
            dsv4_hc_post_cuda<float>(ctx, dst, gate_scale_in, gate_scale_out);
            break;
        case GGML_TYPE_BF16:
            dsv4_hc_post_cuda<nv_bfloat16>(ctx, dst, gate_scale_in, gate_scale_out);
            break;
        default:
            GGML_ABORT("unsupported type: %s", ggml_type_name(dst->type));
    }
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static __device__ __forceinline__ float4 dsv4_hc_unpack_bf16(uint2 raw) {
    nv_bfloat162 pair[2];
    memcpy(pair, &raw, sizeof(raw));
    const float2 a = __bfloat1622float2(pair[0]);
    const float2 b = __bfloat1622float2(pair[1]);
    return make_float4(a.x, a.y, b.x, b.y);
}

static __device__ __forceinline__ float4 dsv4_hc_load(const float4 * p, int64_t idx, bool compact) {
    return compact ? dsv4_hc_unpack_bf16(__ldcs((const uint2 *) p + idx)) : __ldcs(p + idx);
}

struct dsv4_hc_mix_input {
    bool expert;
    bool input;
    bool output;
    const float4 * residual;    // streams, or the residual of the HC post
    const float4 * block;       // block output of the HC post
    const float *  gains;       // gate logits of the HC post
    size_t         gain_stride;
    float          gain_scale;
    const float4 * gamma;
    float *        inv_rms;
    const float4 * experts;     // weighted expert rows that make up the block output with block as shared expert
    const float *  weights;
    const float *  gate;        // gate logits of the shared expert
    int            slots;
};

static __device__ __forceinline__ float dsv4_hc_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static __device__ float dsv4_hc_sum4(float v, int stride) {
    v += ggml_cuda_shfl_xor(v, stride);
    v += ggml_cuda_shfl_xor(v, 2*stride);
    return v;
}

static __device__ void dsv4_hc_sinkhorn(const float * mixes, float inv, const float * scale, const float * base,
        float eps, int iters, float * pre, float * post, float * comb) {
    const int lane = threadIdx.x % WARP_SIZE;
    if (lane < 8) {
        const float gate = dsv4_hc_sigmoid(mixes[lane]*inv*scale[lane/4] + base[lane]);
        if (lane < 4) {
            pre[lane] = gate + eps;
        } else {
            post[lane - 4] = 2.0f*gate;
        }
    }

    // The low two lane bits select the destination, the next two select the source.
    float v = lane < 16 ? mixes[8 + lane]*inv*scale[2] + base[8 + lane] : 0.0f;
    const float mx = warp_reduce_max<4>(v);
    v = expf(v - mx);
    v = v / dsv4_hc_sum4(v, 1) + eps;
    v /= dsv4_hc_sum4(v, 4) + eps;
    for (int i = 1; i < iters; ++i) {
        v /= dsv4_hc_sum4(v, 1) + eps;
        v /= dsv4_hc_sum4(v, 4) + eps;
    }
    if (lane < 16) {
        comb[lane] = v;
    }
}

static __device__ float4 dsv4_hc_madd(float4 a, float w, float4 b) {
    return make_float4(a.x*w + b.x, a.y*w + b.y, a.z*w + b.z, a.w*w + b.w);
}

static __device__ float dsv4_hc_sq(float4 v) {
    return v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
}

static __global__ __launch_bounds__(256) void dsv4_hc_corridor(
        const float4 * x, const float4 * residual, const float * post, const float * comb,
        const half2 * fn, const float * scale, const float * base, const float4 * gamma,
        float4 * streams, float * next_post, float * next_comb, float4 * dst,
        int64_t width, int64_t tokens, float eps_flat, float eps_hc, int iters, float eps_norm) {
    constexpr int strip = 4;
    constexpr int tile = 64;
    const int tid = threadIdx.x;
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;
    const int row = tid / tile;
    const int col = tid % tile;
    __shared__ float h[4][strip][4][tile];
    __shared__ float mixes[strip][24];
    __shared__ float partial[strip][2];
    __shared__ float pre[strip][4];
    __shared__ float sums[strip][8];

    for (int64_t start = strip*(int64_t) blockIdx.x; start < tokens; start += strip*(int64_t) gridDim.x) {
        const int count = tokens - start < strip ? int(tokens - start) : strip;
        const int64_t t = start + row;
        float ss = 0.0f;
        float acc[3][strip] = {};

        for (int64_t offset = 0; offset < width; offset += tile) {
            // Two warps per token produce the four residual streams.
            const int64_t d = offset + col;
            if (row < count && d < width) {
                const float4 a = x[t*width + d];
                float4 r[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    r[j] = residual[(4*t + j)*width + d];
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float p = post[4*t + i];
                    float4 v = make_float4(a.x*p, a.y*p, a.z*p, a.w*p);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        v = dsv4_hc_madd(r[j], comb[16*t + 4*j + i], v);
                    }
                    streams[(4*t + i)*width + d] = v;
                    ss += dsv4_hc_sq(v);
                    h[i][row][0][col] = v.x;
                    h[i][row][1][col] = v.y;
                    h[i][row][2][col] = v.z;
                    h[i][row][3][col] = v.w;
                }
            }
            __syncthreads();

            // Each warp projects three filters, reusing each weight across four tokens.
#pragma unroll
            for (int k = lane; k < tile; k += WARP_SIZE) {
                if (offset + k >= width) {
                    continue;
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
#pragma unroll
                    for (int f = 0; f < 3; ++f) {
                        const int64_t idx = ((warp + 8*f)*4 + i)*width + offset + k;
                        const float2 a = __half22float2(fn[2*idx]);
                        const float2 b = __half22float2(fn[2*idx + 1]);
#pragma unroll
                        for (int j = 0; j < strip; ++j) {
                            if (j < count) {
                                acc[f][j] += a.x*h[i][j][0][k] + a.y*h[i][j][1][k] +
                                             b.x*h[i][j][2][k] + b.y*h[i][j][3][k];
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }

        ss = warp_reduce_sum(ss);
        if (lane == 0) {
            partial[row][warp % 2] = ss;
        }
#pragma unroll
        for (int f = 0; f < 3; ++f) {
#pragma unroll
            for (int j = 0; j < strip; ++j) {
                const float sum = warp_reduce_sum(acc[f][j]);
                if (lane == 0) {
                    mixes[j][warp + 8*f] = sum;
                }
            }
        }
        __syncthreads();
        if (warp < count) {
            const float inv = rsqrtf((partial[warp][0] + partial[warp][1]) / (16*width) + eps_flat);
            dsv4_hc_sinkhorn(mixes[warp], inv, scale, base, eps_hc, iters, pre[warp],
                    next_post + 4*(start + warp), next_comb + 16*(start + warp));
        }
        __syncthreads();

        for (int j = 0; j < count; ++j) {
            const int64_t off = (start + j)*width;
            float sum = 0.0f;
            for (int64_t d = tid; d < width; d += blockDim.x) {
                float4 v = {};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    v = dsv4_hc_madd(streams[4*off + i*width + d], pre[j][i], v);
                }
                sum += dsv4_hc_sq(v);
                dst[off + d] = v;
            }
            const float inv = rsqrtf(block_reduce<block_reduce_method::SUM, 256>(sum, sums[j]) / (4*width) + eps_norm);
            for (int64_t d = tid; d < width; d += blockDim.x) {
                const float4 v = dst[off + d];
                const float4 g = gamma[d];
                dst[off + d] = make_float4(v.x*inv*g.x, v.y*inv*g.y, v.z*inv*g.z, v.w*inv*g.w);
            }
        }
        __syncthreads();
    }
}

void ggml_cuda_op_dsv4_hc_corridor(ggml_backend_cuda_context & ctx, ggml_tensor * streams, ggml_tensor * post,
        ggml_tensor * comb, ggml_tensor * dst) {
    const ggml_tensor * mm = comb->src[0];
    const int64_t tokens = streams->ne[2];
    const int blocks = std::min<int64_t>((tokens + 3)/4, 65535);
    dsv4_hc_corridor<<<blocks, 256, 0, ctx.stream()>>>(
        (const float4 *) streams->src[0]->data, (const float4 *) streams->src[1]->data,
        (const float *) streams->src[2]->data, (const float *) streams->src[3]->data,
        (const half2 *) mm->src[0]->data, (const float *) comb->src[1]->data,
        (const float *) comb->src[2]->data, (const float4 *) dst->src[1]->data,
        (float4 *) streams->data, (float *) post->data, (float *) comb->data, (float4 *) dst->data,
        streams->ne[0]/4, tokens, ggml_get_op_params_f32(mm->src[1], 0), ggml_get_op_params_f32(comb, 0),
        ggml_get_op_params_i32(comb, 1), ggml_get_op_params_f32(dst->src[0], 0));
    CUDA_CHECK(cudaGetLastError());
}

static __device__ __forceinline__ float4 dsv4_hc_store(float4 * streams, int i, float4 v, bool output) {
    if (output) {
        const nv_bfloat162 packed[2] = { __floats2bfloat162_rn(v.x, v.y), __floats2bfloat162_rn(v.z, v.w) };
        uint2 raw;
        memcpy(&raw, packed, sizeof(raw));
        ((uint2 *) streams)[i] = raw;
        v = dsv4_hc_unpack_bf16(raw);
    } else {
        streams[i] = v;
    }
    return v;
}

static __global__ __launch_bounds__(1024) void hc_post_norm(const float4 * x, const float4 * residual, const float * logits,
        const float4 * gamma, float4 * streams, float4 * norm, int width, float scale, float eps, bool input, bool output) {
    const int row = blockIdx.x;
    const int col = threadIdx.x;
    const int i = row * width + col;
    const float p = scale * dsv4_hc_sigmoid(logits[row]);
    const float4 a = x[(row / DSV4_HC) * width + col];
    const float4 b = dsv4_hc_load(residual, i, input);
    const float4 w = gamma[(row % DSV4_HC) * width + col];
    const float4 v = make_float4(a.x*p + b.x, a.y*p + b.y, a.z*p + b.z, a.w*p + b.w);
    // norm is final here; no kernel reapplies its scale to the BF16 streams.
    dsv4_hc_store(streams, i, v, output);

    __shared__ float partial[1024 / WARP_SIZE];
    const float ss = v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
    const float sum = block_reduce<block_reduce_method::SUM, 0>(ss, partial);
    const float r = rsqrtf(sum / (4 * width) + eps);
    norm[i] = make_float4(v.x*r*w.x, v.y*r*w.y, v.z*r*w.z, v.w*r*w.w);
}

void ggml_cuda_op_dsv4_hc_post_norm(ggml_backend_cuda_context & ctx, ggml_tensor * post, ggml_tensor * dst,
        bool input, bool output) {
    const ggml_tensor * scale = post->src[2];
    const int width = post->ne[0] / 4;
    hc_post_norm<<<post->ne[2] * DSV4_HC, width, 0, ctx.stream()>>>(
        (const float4 *) post->src[0]->data, (const float4 *) post->src[1]->data, (const float *) scale->src[0]->src[0]->data,
        (const float4 *) dst->src[1]->data, (float4 *) post->data, (float4 *) dst->data, width,
        ggml_get_op_params_f32(scale, 0), ggml_get_op_params_f32(dst->src[0], 0), input, output);
    CUDA_CHECK(cudaGetLastError());
}

// Quantize like quantize_mmq_q8_1 with the D4 layout. The eight lanes of a 32-value group are in one warp.
static __device__ __forceinline__ void dsv4_hc_quantize_d4(float4 x, block_q8_1_mmq * dst, int k) {
    float amax = fabsf(x.x);
    amax = fmaxf(amax, fabsf(x.y));
    amax = fmaxf(amax, fabsf(x.z));
    amax = fmaxf(amax, fabsf(x.w));
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, offset, WARP_SIZE));
    }
    const float d_inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    char4 q;
    q.x = roundf(x.x * d_inv);
    q.y = roundf(x.y * d_inv);
    q.z = roundf(x.z * d_inv);
    q.w = roundf(x.w * d_inv);
    const int iqs = k % QK8_1_MMQ;
    ggml_cuda_memcpy_1<4>(dst->qs + iqs, &q);
    if (iqs % QK8_1 == 0) {
        dst->d4[iqs / QK8_1] = amax > 0.0f ? 1.0f / d_inv : 0.0f;
    }
}

// One block per token. Keep the float4 sum of squares, the reduction tree and the scaling of rms_norm_f32.
// For block_q8_1_mmq the width must be a multiple of QK8_1_MMQ and gridDim.y the number of tokens.
template <typename T>
static __global__ void __launch_bounds__(1024) dsv4_hc_mix_prepare(
        dsv4_hc_mix_input in, float4 * streams, T * normed, int width, int offset, float eps, bool resident) {
    __shared__ float partial[DSV4_HC][1024 / WARP_SIZE];
    __shared__ float gains[DSV4_HC];
    __shared__ float weights[WARP_SIZE];
    __shared__ float gate;
    const int t    = offset + blockIdx.y;
    const int col  = threadIdx.x;
    const int lane = col % WARP_SIZE;
    const int w4   = width / 4;

    float4 out = {};
    if (streams) {
        if (col < DSV4_HC) {
            gains[col] = in.gain_scale * dsv4_hc_sigmoid(in.gains[t * in.gain_stride + col]);
        }
        if (col < in.slots) {
            weights[col] = in.weights[t * in.slots + col];
        }
        if (col == 0 && in.slots) {
            gate = dsv4_hc_sigmoid(in.gate[t]);
        }
        __syncthreads();
        if (col < w4) {
            out = in.block[t * w4 + col];
            if (in.slots) {
                // the sum order of moe_weighted_reduction, then add the gated shared expert after rounding
                const int64_t row = int64_t(t) * in.slots * w4 + col;
                const float4 e = dsv4_hc_load(in.experts, row, in.expert);
                float4 sum = make_float4(e.x * weights[0], e.y * weights[0], e.z * weights[0], e.w * weights[0]);
                for (int j = 1; j < in.slots; ++j) {
                    const float4 x = dsv4_hc_load(in.experts, row + j * w4, in.expert);
                    sum.x += x.x * weights[j];
                    sum.y += x.y * weights[j];
                    sum.z += x.z * weights[j];
                    sum.w += x.w * weights[j];
                }
                out = make_float4(sum.x + __fmul_rn(out.x, gate), sum.y + __fmul_rn(out.y, gate),
                                  sum.z + __fmul_rn(out.z, gate), sum.w + __fmul_rn(out.w, gate));
            }
        }
    }

    float4 values[DSV4_HC] = {};
#pragma unroll
    for (int s = 0; s < DSV4_HC; ++s) {
        float sum = 0.0f;
        if (col < w4) {
            const int i = (t * DSV4_HC + s) * w4 + col;
            float4 v = dsv4_hc_load(in.residual, i, in.input);
            if (streams) {
                const float g = gains[s];
                v = make_float4(out.x * g + v.x, out.y * g + v.y, out.z * g + v.z, out.w * g + v.w);
                v = dsv4_hc_store(streams, i, v, in.output);
            }
            values[s] = v;
            // the contraction that rms_norm_f32 compiles to
            sum = __fmaf_rn(v.w, v.w, __fmaf_rn(v.z, v.z, __fmaf_rn(v.x, v.x, __fmul_rn(v.y, v.y))));
        }
        sum = warp_reduce_sum(sum);
        if (lane == 0) {
            partial[s][col / WARP_SIZE] = sum;
        }
    }
    __syncthreads();

#pragma unroll
    for (int s = 0; s < DSV4_HC; ++s) {
        const float sum = warp_reduce_sum(lane < int(blockDim.x) / WARP_SIZE ? partial[s][lane] : 0.0f);
        if (col >= w4) {
            continue;
        }
        const int row = blockIdx.y * DSV4_HC + s;
        const float r = rsqrtf(sum / width + eps);
        if (col == 0) {
            in.inv_rms[row] = r;
        }
        const float4 v = values[s];
        const float4 a = in.gamma[s * w4 + col];
        const float4 x = make_float4(r * v.x * a.x, r * v.y * a.y, r * v.z * a.z, r * v.w * a.w);
        if constexpr (std::is_same_v<T, float>) {
            ((float4 *) normed)[row * w4 + col] = x;
        } else if constexpr (std::is_same_v<T, block_q8_1_mmq>) {
            const int k = s * width + col * 4;
            dsv4_hc_quantize_d4(x, normed + (k / QK8_1_MMQ) * gridDim.y + blockIdx.y, k);
        } else {
            static_assert(std::is_same_v<T, nv_bfloat16>, "unsupported type");
            const __align__(8) nv_bfloat162 packed[2] = { __floats2bfloat162_rn(x.x, x.y), __floats2bfloat162_rn(x.z, x.w) };
            uint2 pair;
            ggml_cuda_memcpy_1<sizeof(pair)>(&pair, packed);
            uint2 * dst = (uint2 *) normed + row * w4 + col;
            if (resident) {
                *dst = pair;
            } else {
                __stcs(dst, pair);
            }
        }
    }
}

// Scale all rank + DSV4_HC columns like the SCALE node and write the activation of the low columns.
template <typename T>
static __global__ void dsv4_hc_silu(float * scaled, T * dst, int rank, float scale) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    if (col >= rank) {
        return;
    }
    const int i = row * (rank + DSV4_HC) + col;
    const float x = scaled[i] * scale;
    scaled[i] = x;
    if (col < DSV4_HC) {
        scaled[i + rank] *= scale;
    }
    dst[row * rank + col] = ggml_cuda_cast<T>(ggml_cuda_op_silu_single(x));
}

// Run the graph's matrix multiplication on count tokens of other buffers.
static void dsv4_hc_mmq(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, void * x, float * dst, int count) {
    ggml_tensor src = *mm->src[1];
    ggml_tensor out = *mm;
    src.ne[1] = out.ne[1] = count;
    src.data = x;
    out.data = dst;
    ggml_cuda_mul_mat_q(ctx, mm->src[0], &src, nullptr, &out);
}

static __global__ void dsv4_hc_fold_q8(
        const float4 * gate, const float4 * streams, const float4 * gamma,
        const float * inv_rms, float4 * mixed, int width4, int n, float scale, bool compact) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }

    const int row = i / width4;
    const int col = i - row * width4;
    float4 sum = {};
#pragma unroll
    for (int s = 0; s < DSV4_HC; ++s) {
        const int j = (row * DSV4_HC + s) * width4 + col;
        const float4 z = dsv4_hc_load(streams, j, compact);
        const float4 v = __ldcs(gate + j);
        const float4 w = gamma[s * width4 + col];
        const float r = inv_rms[row * DSV4_HC + s];
        sum.x += r * z.x * w.x * dsv4_hc_sigmoid(v.x);
        sum.y += r * z.y * w.y * dsv4_hc_sigmoid(v.y);
        sum.z += r * z.z * w.z * dsv4_hc_sigmoid(v.z);
        sum.w += r * z.w * w.w * dsv4_hc_sigmoid(v.w);
    }
    __stcs(mixed + i, make_float4(scale * sum.x, scale * sum.y, scale * sum.z, scale * sum.w));
}

// BF16 up product of a 128-token x 32-column tile for all four streams, folded with the gates in registers.
// Each warp owns all four gates for its eight output columns.
static __global__ void __launch_bounds__(256, 2) dsv4_hc_fold(
        const nv_bfloat16 * up, const nv_bfloat16 * lo, const float2 * streams, const float2 * gamma,
        const float * inv_rms, float * mixed, int tokens, int width, int rank, float scale, bool compact) {
#if defined(AMPERE_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE)
    using namespace ggml_cuda_mma;
    constexpr int stride = 16; // BF16 pairs
    __shared__ uint4 storage[2][2][128][4];
    // load_ldmatrix_swizzled uses threadIdx.x as the lane within a warp.
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid  = warp * ggml_cuda_get_physical_warp_size() + lane;
    const int wm   = warp / 4;
    const int wn   = warp % 4;

    // Group up to eight token tiles to reuse one weight tile in L2.
    const int linear = blockIdx.y * gridDim.x + blockIdx.x;
    const int first  = linear / (8 * gridDim.x) * 8;
    const int height = min(8, int(gridDim.y) - first);
    const int local  = linear - first * gridDim.x;
    const int row0   = (first + local % height) * 128;
    const int col0   = local / height * 32;

    auto stage = [&](int step) {
        const int k = step * 32 + tid % 4 * 8;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r = tid / 4 + i * 64;
            const int j = (tid % 4) ^ ((r / 2) % 4);
            // A padded row never contributes to another token or reaches the epilogue.
            const int row = min(row0 + r, tokens - 1);
            const int col = (r / 8 % 4) * width + col0 + (r / 32) * 8 + r % 8;
            cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared(&storage[0][step % 2][r][j]), lo + row * rank + k);
            cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared(&storage[1][step % 2][r][j]), up + col * rank + k);
        }
        cp_async_commit_group();
    };

    tile<16, 8, float> acc[4][DSV4_HC] = {};
    stage(0);
    for (int step = 0; step < rank / 32; ++step) {
        if (step + 1 < rank / 32) {
            stage(step + 1);
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();

        const nv_bfloat162 * a = (const nv_bfloat162 *) storage[0][step % 2];
        const nv_bfloat162 * b = (const nv_bfloat162 *) storage[1][step % 2];
#pragma unroll
        for (int k = 0; k < stride; k += 8) {
            tile<8, 8, nv_bfloat162> w[DSV4_HC];
#pragma unroll
            for (int s = 0; s < DSV4_HC; ++s) {
                load_ldmatrix_swizzled<stride>(w[s], b, (wn * 32 + s * 8) * stride + k);
            }
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                tile<16, 8, nv_bfloat162> x;
                load_ldmatrix_swizzled<stride>(x, a, (wm * 64 + m * 16) * stride + k);
#pragma unroll
                for (int s = 0; s < DSV4_HC; ++s) {
                    mma(acc[m][s], x, w[s]);
                }
            }
        }
        __syncthreads();
    }

    const int col = col0 + wn * 8 + lane % 4 * 2;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = row0 + wm * 64 + m * 16 + lane / 4 + h * 8;
            if (row >= tokens) {
                continue;
            }
            float2 out = {};
#pragma unroll
            for (int s = 0; s < DSV4_HC; ++s) {
                const int i = (row * DSV4_HC + s) * width + col;
                // Recover the normalized stream from the stream and the factor of the down product.
                const float2 z = compact ? __bfloat1622float2(((const nv_bfloat162 *) streams)[i / 2]) : __ldcs(streams + i / 2);
                const float2 w = gamma[(s * width + col) / 2];
                const float r = inv_rms[row * DSV4_HC + s];
                const float2 x = make_float2(r * z.x * w.x, r * z.y * w.y);
                const float * v = acc[m][s].x + 2 * h;
                out.x = fmaf(x.x, dsv4_hc_sigmoid(v[0]), out.x);
                out.y = fmaf(x.y, dsv4_hc_sigmoid(v[1]), out.y);
            }
            __stcs((float2 *) (mixed + row * width + col), make_float2(scale * out.x, scale * out.y));
        }
    }
#else
    GGML_UNUSED_VARS(up, lo, streams, gamma, inv_rms, mixed, tokens, width, rank, scale, compact);
    NO_DEVICE_CODE;
#endif
}

void ggml_cuda_op_dsv4_hc_mix(ggml_backend_cuda_context & ctx, const ggml_tensor * rms, const ggml_tensor * gamma,
        const ggml_tensor * down_mm, ggml_tensor * scaled, const ggml_tensor * up_mm, ggml_tensor * mixed,
        const ggml_tensor * gains, float gain_scale, const ggml_cuda_dsv4_hc_moe * moe, bool expert, bool input, bool output) {
    const ggml_tensor * streams = rms->src[0];
    const ggml_tensor * down    = down_mm->src[0];
    const ggml_tensor * up      = up_mm->src[0];
    const int width  = streams->ne[0];
    const int hw     = width * DSV4_HC;
    const int tokens = streams->ne[2];
    const int rank   = up->ne[0];
    const auto & dev = ggml_cuda_info().devices[ctx.device];

    cudaStream_t stream = ctx.stream();
    const bool mmq = down->type == GGML_TYPE_Q8_0;
    // Write the Q8_1 input of the down product directly if no 128-value block crosses two streams.
    const bool d4 = mmq && width % QK8_1_MMQ == 0 && mmq_get_q8_1_ds_layout(down->type) == MMQ_Q8_1_DS_LAYOUT_D4;

    // The down product takes all tokens in one call, so that MMQ and cuBLAS split K as for the MUL_MAT of the graph.
    // Only the Q8_0 up product and its fold run in token waves, which keeps the F32 up result in L2.
    static thread_local int l2_bytes[GGML_CUDA_MAX_DEVICES] = {};
    if (l2_bytes[ctx.device] == 0) {
        CUDA_CHECK(cudaDeviceGetAttribute(&l2_bytes[ctx.device], cudaDevAttrL2CacheSize, dev.physical_device));
    }
    const int l2 = l2_bytes[ctx.device];
    const int64_t bytes_per_row = hw * sizeof(nv_bfloat16);
    const int64_t rows = int64_t(l2) * 2 / 3 / bytes_per_row - 2 * rank;
    const bool resident = rows >= tokens;
    const bool waves = mmq && ggml_cuda_mul_mat_q_cols_independent(up);
    const int wave = std::max(32, std::min(256, l2 / 16384));
    const int batch = waves ? std::min(tokens, wave) : tokens;

    const size_t elem_size = mmq ? sizeof(float) : sizeof(nv_bfloat16);
    const size_t normed_size = d4 ? ggml_cuda_mul_mat_q_q8_1_size(down, tokens) : size_t(hw) * tokens * elem_size;
    // The Q8_0 up product reuses the buffer of the normalized streams.
    ggml_cuda_pool_alloc<char> xn(ctx.pool(), std::max(normed_size, size_t(hw) * batch * elem_size));
    ggml_cuda_pool_alloc<char> act(ctx.pool(), size_t(rank) * batch * elem_size);
    ggml_cuda_pool_alloc<float> inv_rms(ctx.pool(), size_t(DSV4_HC) * tokens);

    dsv4_hc_mix_input in = {};
    in.expert = expert;
    in.input = input;
    in.output = output;
    in.inv_rms  = inv_rms.get();
    in.residual = (const float4 *) (gains ? streams->src[1] : streams)->data;
    in.gamma    = (const float4 *) gamma->data;
    if (gains) {
        in.block       = (const float4 *) streams->src[0]->data;
        in.gains       = (const float *) gains->data;
        in.gain_stride = gains->nb[1] / sizeof(float);
        in.gain_scale  = gain_scale;
    }
    if (moe) {
        GGML_ASSERT(gains && moe->experts->ne[1] <= WARP_SIZE);
        in.block   = (const float4 *) moe->shared->data;
        in.gate    = (const float *) moe->gate->data;
        in.experts = (const float4 *) moe->experts->data;
        in.weights = (const float *) moe->weights->data;
        in.slots   = moe->experts->ne[1];
    }
    float4 * bank = gains ? (float4 *) streams->data : nullptr;
    const float eps         = ggml_get_op_params_f32(rms, 0);
    const float down_scale  = ggml_get_op_params_f32(scaled, 0);
    const float mix_scale   = ggml_get_op_params_f32(mixed, 0);
    const int   threads     = GGML_PAD(width / 4, WARP_SIZE);
    const int   projection  = rank + DSV4_HC;
    const float alpha       = 1.0f;
    const float beta        = 0.0f;
    const dim3 prep_blocks(1, tokens);
    if (d4) {
        dsv4_hc_mix_prepare<<<prep_blocks, threads, 0, stream>>>(in, bank, (block_q8_1_mmq *) xn.get(), width, 0, eps, resident);
        CUDA_CHECK(cudaGetLastError());
        ggml_cuda_mul_mat_q_q8_1(ctx, down, xn.get(), tokens, (float *) scaled->data);
    } else if (mmq) {
        dsv4_hc_mix_prepare<<<prep_blocks, threads, 0, stream>>>(in, bank, (float *) xn.get(), width, 0, eps, resident);
        CUDA_CHECK(cudaGetLastError());
        dsv4_hc_mmq(ctx, down_mm, xn.get(), (float *) scaled->data, tokens);
    } else {
        dsv4_hc_mix_prepare<<<prep_blocks, threads, 0, stream>>>(in, bank, (nv_bfloat16 *) xn.get(), width, 0, eps, resident);
        CUDA_CHECK(cudaGetLastError());
        CUBLAS_CHECK(cublasGemmEx(ctx.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N,
                    projection, tokens, hw, &alpha, down->data, CUDA_R_16BF, hw, xn.get(), CUDA_R_16BF, hw,
                    &beta, scaled->data, CUDA_R_32F, projection, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    for (int t = 0; t < tokens; t += batch) {
        const int count = std::min(batch, tokens - t);
        const dim3 low_blocks((rank + 255) / 256, count);
        float * result = (float *) scaled->data + int64_t(t) * projection;
        const float * r = inv_rms.get() + int64_t(t) * DSV4_HC;
        if (mmq) {
            dsv4_hc_silu<<<low_blocks, 256, 0, stream>>>(result, (float *) act.get(), rank, down_scale);
            CUDA_CHECK(cudaGetLastError());
            dsv4_hc_mmq(ctx, up_mm, act.get(), (float *) xn.get(), count);
            const int n = count * width / 4;
            dsv4_hc_fold_q8<<<(n + 255) / 256, 256, 0, stream>>>((const float4 *) xn.get(),
                    (const float4 *) streams->data + int64_t(t) * hw / (output ? 8 : 4), in.gamma, r,
                    (float4 *) mixed->data + int64_t(t) * width / 4, width / 4, n, mix_scale, output);
        } else {
            dsv4_hc_silu<<<low_blocks, 256, 0, stream>>>(result, (nv_bfloat16 *) act.get(), rank, down_scale);
            CUDA_CHECK(cudaGetLastError());
            const dim3 blocks(width / 32, (count + 127) / 128);
            dsv4_hc_fold<<<blocks, dim3(WARP_SIZE, 8), 0, stream>>>((const nv_bfloat16 *) up->data, (const nv_bfloat16 *) act.get(),
                    (const float2 *) streams->data + int64_t(t) * hw / (output ? 4 : 2), (const float2 *) gamma->data,
                    r, (float *) mixed->data + int64_t(t) * width, count, width, rank, mix_scale, output);
        }
        CUDA_CHECK(cudaGetLastError());
    }
}
#endif
