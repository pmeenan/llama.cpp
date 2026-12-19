#include "common.cuh"
#include "ssm-conv.cuh"
#include "unary.cuh"

template <bool apply_silu, size_t split_d_inner, size_t d_conv>
static __global__ void ssm_conv_f32(const float * src0_ptr, const float * src1_ptr,
                                    const float * bias_ptr,
                                    const int src0_nb0, const int src0_nb1, const int src0_nb2, const int src1_nb1,
                                    float * dst_ptr, const int dst_nb0, const int dst_nb1, const int dst_nb2,
                                    const int64_t n_t) {
    ggml_cuda_pdl_lc();
    const float * GGML_CUDA_RESTRICT src0 = src0_ptr;
    const float * GGML_CUDA_RESTRICT src1 = src1_ptr;
    const float * GGML_CUDA_RESTRICT bias = bias_ptr;
    float       * GGML_CUDA_RESTRICT dst  = dst_ptr;
    GGML_UNUSED(src0_nb0);
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;

    const float * x_block = (const float *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    float *       y_block = (float *) ((char *) dst + bidx * dst_nb2 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(float);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    float x[d_conv] = { 0.0f };
    float w[d_conv] = { 0.0f };

    ggml_cuda_pdl_sync();
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    for (int64_t i = 0; i < n_t; i++) {
        float sumf = 0.0f;

        if (i == 0) {
            for (size_t j = 0; j < d_conv; j++) {
                x[j] = x_block[tid * stride_x + j];
            }
        } else {
            x[(i - 1) % d_conv] = x_block[tid * stride_x + i + d_conv - 1];
        }

#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += x[(i + j) % d_conv] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
    }
}

template <bool apply_silu, size_t split_d_inner, size_t d_conv, int64_t split_n_t>
static __global__ void ssm_conv_long_token_f32(const float * __restrict__ src0, const float * __restrict__ src1,
                                               const float * __restrict__ bias,
                                               const int src0_nb0, const int src0_nb1, const int src0_nb2,
                                               const int src1_nb1, float * __restrict__ dst, const int dst_nb0,
                                               const int dst_nb1, const int dst_nb2, const int64_t n_t) {
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;
    const int bidz = blockIdx.z;

    const float * x_block = (const float *) ((const char *) src0 + bidx * src0_nb2 + bidy * split_d_inner * src0_nb1 +
                                             bidz * split_n_t * src0_nb0);
    const float * w_block = (const float *) ((const char *) src1 + bidy * split_d_inner * src1_nb1);
    float *       y_block =
        (float *) ((char *) dst + bidx * dst_nb2 + bidz * split_n_t * dst_nb1 + bidy * split_d_inner * dst_nb0);

    const int stride_x = src0_nb1 / sizeof(float);
    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    const int64_t local_n_t = min(split_n_t, n_t - bidz * split_n_t);
    const int     n_cols    = d_conv - 1 + split_n_t;

    extern __shared__ float smem[];

    constexpr int load_cols   = d_conv - 1 + split_n_t;
    constexpr int total_elems = split_d_inner * load_cols;
    int row = tid / load_cols;
    int col = tid % load_cols;
#pragma unroll
    for (int idx = 0; idx < total_elems; idx += split_d_inner) {
        if (row < (int)split_d_inner) {
            smem[row * n_cols + col] = x_block[row * stride_x + col];
        }

        col += split_d_inner;
        row += col / load_cols;
        col  = col % load_cols;
        if (idx >= total_elems - tid - split_d_inner) {
            break;
        }
    }
    __syncthreads();

    // Load weights into registers (done once, small)
    float w[d_conv] = { 0.0f };
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    float b = bias != nullptr ? bias[bidy * split_d_inner + tid] : 0.0f;

    // Compute from shared memory
    for (int64_t i = 0; i < local_n_t; i++) {
        float sumf = 0.0f;
#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += smem[tid * n_cols + i + j] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = apply_silu ? ggml_cuda_op_silu_single(sumf) : sumf;
    }
}

// the arithmetic of ssm_conv_f32<true, ...>, column k of [window | x] is read from where it is stored
template <size_t split_d_inner, size_t d_conv>
static __global__ void ssm_conv_state_f32(const ggml_cuda_ssm_conv_state args, const float * w_ptr, const int src1_nb1,
                                          float * dst, const int dst_nb1, const int dst_nb2, const int64_t n_t) {
    ggml_cuda_pdl_lc();
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;

    const int64_t c = (int64_t) bidy * split_d_inner + tid;

    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    const float * w_block = w_ptr + bidy * split_d_inner * stride_w;
    float *       y_block = (float *) ((char *) dst + bidx * dst_nb2) + bidy * split_d_inner;
    const float * s_seq   = args.state + bidx * args.state_ss + c * args.state_sc;
    const float * x_seq   = args.x + bidx * args.x_ss + c;

    float x[d_conv] = { 0.0f };
    float w[d_conv] = { 0.0f };

    ggml_cuda_pdl_sync();
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    // the store can write the columns of the window, read them first
    float win[d_conv - 1];
#pragma unroll
    for (size_t j = 0; j < d_conv - 1; j++) {
        const int64_t jc = args.cols ? args.cols[bidx * args.cols_ss + j] : j;
        win[j] = s_seq[jc * args.state_sj];
    }

    const auto col = [&](const int64_t k) -> float {
        return k < (int64_t) d_conv - 1 ? win[k] : x_seq[(k - ((int64_t) d_conv - 1)) * args.x_st];
    };

    const float b = args.bias != nullptr ? args.bias[c] : 0.0f;

    for (int64_t i = 0; i < n_t; i++) {
        float sumf = 0.0f;

        if (i == 0) {
            for (size_t j = 0; j < d_conv; j++) {
                x[j] = col(j);
            }
        } else {
            x[(i - 1) % d_conv] = col(i + d_conv - 1);
        }

#pragma unroll
        for (size_t j = 0; j < d_conv; j++) {
            sumf += x[(i + j) % d_conv] * w[j];
        }
        sumf += b;
        y_block[i * stride_y + tid] = ggml_cuda_op_silu_single(sumf);
    }

    float *       store = args.store + bidx * args.store_ss + c * args.store_sc;
    const int64_t first = (int64_t) d_conv - 1 + n_t - args.n_dst;
    for (int64_t k = 0; k < args.n_dst; k++) {
        store[k * args.store_sj] = col(first + k);
    }
}

// Tiled prefill variant for n_t > 32: reads state read-only so tiles run concurrently across SMs.
template <size_t split_d_inner, size_t d_conv>
static __global__ void __launch_bounds__(split_d_inner)
ssm_conv_state_prefill_f32(const ggml_cuda_ssm_conv_state args, const float * GGML_CUDA_RESTRICT w_ptr, const int src1_nb1,
                           float * GGML_CUDA_RESTRICT dst, const int dst_nb1, const int dst_nb2,
                           const int64_t n_t, const int64_t tile_t) {
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;
    const int bidz = blockIdx.z;

    const int64_t t0 = (int64_t) bidz * tile_t;
    const int64_t t1 = min(t0 + tile_t, n_t);
    const int64_t c  = (int64_t) bidy * split_d_inner + tid;

    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    const float * w_block = w_ptr + bidy * split_d_inner * stride_w;
    float *       y_block = (float *) ((char *) dst + bidx * dst_nb2) + bidy * split_d_inner;
    const float * s_seq   = args.state + bidx * args.state_ss + c * args.state_sc;
    const float * x_seq   = args.x + bidx * args.x_ss + c;

    ggml_cuda_pdl_sync();
    float w[d_conv];
#pragma unroll
    for (size_t j = 0; j < d_conv; j++) {
        w[j] = w_block[tid * stride_w + j];
    }

    const float b = args.bias != nullptr ? args.bias[c] : 0.0f;

    float win[d_conv - 1];
#pragma unroll
    for (size_t j = 0; j < d_conv - 1; j++) {
        const int64_t src_t = t0 - (int64_t) (d_conv - 1) + (int64_t) j;
        if (src_t < 0) {
            const int64_t jc = args.cols ? args.cols[bidx * args.cols_ss + (src_t + (int64_t) (d_conv - 1))] : (src_t + (int64_t) (d_conv - 1));
            win[j] = s_seq[jc * args.state_sj];
        } else {
            win[j] = x_seq[src_t * args.x_st];
        }
    }

    for (int64_t t = t0; t < t1; t++) {
        const float xv = x_seq[t * args.x_st];
        float sumf = 0.0f;
#pragma unroll
        for (size_t j = 0; j < d_conv - 1; j++) {
            sumf += win[j] * w[j];
        }
        sumf += xv * w[d_conv - 1];
        sumf += b;
        y_block[t * stride_y + tid] = ggml_cuda_op_silu_single(sumf);
#pragma unroll
        for (size_t j = 0; j < d_conv - 2; j++) {
            win[j] = win[j + 1];
        }
        win[d_conv - 2] = xv;
    }
}

template <size_t split_d_inner>
static __global__ void __launch_bounds__(split_d_inner)
ssm_conv_state_tail_f32(const ggml_cuda_ssm_conv_state args, const int64_t n_t) {
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;
    const int64_t c = (int64_t) bidy * split_d_inner + tid;

    const float * x_seq = args.x + bidx * args.x_ss + c;
    float *       store = args.store + bidx * args.store_ss + c * args.store_sc;
    const int64_t first = n_t - args.n_dst;
    ggml_cuda_pdl_sync();
    for (int64_t k = 0; k < args.n_dst; k++) {
        store[k * args.store_sj] = x_seq[(first + k) * args.x_st];
    }
}

void ggml_cuda_op_ssm_conv_state(ggml_backend_cuda_context & ctx, const ggml_cuda_ssm_conv_state & args, const ggml_tensor * conv_w, ggml_tensor * silu_dst) {
    const int64_t nc  = conv_w->ne[0];
    const int64_t nr  = silu_dst->ne[0];
    const int64_t n_t = silu_dst->ne[1];
    const int64_t n_s = silu_dst->ne[2];

    const int threads = 128;

    GGML_ASSERT(nc == 4 && nr % threads == 0);
    GGML_ASSERT(args.n_dst >= 1 && args.n_dst <= nc - 1 + n_t);
    GGML_ASSERT(conv_w->type == GGML_TYPE_F32 && conv_w->nb[0] == sizeof(float));
    GGML_ASSERT(silu_dst->type == GGML_TYPE_F32 && silu_dst->nb[0] == sizeof(float));

    if (n_t <= 32) {
        const dim3 blocks(n_s, nr / threads, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, threads, 0, ctx.stream());
        ggml_cuda_kernel_launch(ssm_conv_state_f32<threads, 4>, launch_params, args, (const float *) conv_w->data, (int) conv_w->nb[1],
                                (float *) silu_dst->data, (int) silu_dst->nb[1], (int) silu_dst->nb[2], n_t);
    } else {
        GGML_ASSERT(args.n_dst <= n_t);
        const int64_t tile_t = n_t >= 512 ? 64 : (n_t >= 128 ? 32 : 16);
        const dim3 blocks(n_s, nr / threads, (n_t + tile_t - 1) / tile_t);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, threads, 0, ctx.stream());
        ggml_cuda_kernel_launch(ssm_conv_state_prefill_f32<threads, 4>, launch_params, args, (const float *) conv_w->data, (int) conv_w->nb[1],
                                (float *) silu_dst->data, (int) silu_dst->nb[1], (int) silu_dst->nb[2], n_t, tile_t);
        const dim3 tail_blocks(n_s, nr / threads, 1);
        const ggml_cuda_kernel_launch_params tail_params = ggml_cuda_kernel_launch_params(tail_blocks, threads, 0, ctx.stream());
        ggml_cuda_kernel_launch(ssm_conv_state_tail_f32<threads>, tail_params, args, n_t);
    }
}

// LFM2 gated short-conv (kernel size 3): y = c * conv1d([window | b*x], w) with exact F32 arithmetic.
template <size_t split_d_inner>
static __global__ void __launch_bounds__(split_d_inner)
ssm_conv_gated_state_decode_f32(const ggml_cuda_ssm_conv_gated_state args, const float * GGML_CUDA_RESTRICT w_ptr, const int src1_nb1,
                                float * GGML_CUDA_RESTRICT dst, const int dst_nb1, const int dst_nb2, const int64_t n_t) {
    ggml_cuda_pdl_lc();
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;
    const int64_t c = (int64_t) bidy * split_d_inner + tid;

    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    const float * w_row = w_ptr + c * stride_w;
    float *       y_seq = (float *) ((char *) dst + bidx * dst_nb2) + bidy * split_d_inner;
    const float * s_seq = args.state + bidx * args.state_ss + c * args.state_sc;
    const float * b_seq = args.b + bidx * args.b_ss + c;
    const float * c_seq = args.c + bidx * args.c_ss + c;
    const float * x_seq = args.x + bidx * args.x_ss + c;

    ggml_cuda_pdl_sync();
    const float w0 = w_row[0];
    const float w1 = w_row[1];
    const float w2 = w_row[2];
    float h0 = s_seq[0];
    float h1 = s_seq[args.state_sj];

    for (int64_t t = 0; t < n_t; t++) {
        const float bx = __fmul_rn(b_seq[t * args.b_st], x_seq[t * args.x_st]);
        float sumf = __fmul_rn(h0, w0);
        sumf = __fadd_rn(sumf, __fmul_rn(h1, w1));
        sumf = __fadd_rn(sumf, __fmul_rn(bx, w2));
        y_seq[t * stride_y + tid] = __fmul_rn(c_seq[t * args.c_st], sumf);
        h0 = h1;
        h1 = bx;
    }

    float * store = args.store + bidx * args.store_ss + c * args.store_sc;
    store[0]             = h0;
    store[args.store_sj] = h1;
}

template <size_t split_d_inner>
static __global__ void __launch_bounds__(split_d_inner)
ssm_conv_gated_state_prefill_f32(const ggml_cuda_ssm_conv_gated_state args, const float * GGML_CUDA_RESTRICT w_ptr, const int src1_nb1,
                                 float * GGML_CUDA_RESTRICT dst, const int dst_nb1, const int dst_nb2,
                                 const int64_t n_t, const int64_t tile_t) {
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;
    const int bidz = blockIdx.z;

    const int64_t t0 = (int64_t) bidz * tile_t;
    const int64_t t1 = min(t0 + tile_t, n_t);
    const int64_t c  = (int64_t) bidy * split_d_inner + tid;

    const int stride_w = src1_nb1 / sizeof(float);
    const int stride_y = dst_nb1 / sizeof(float);

    const float * w_row = w_ptr + c * stride_w;
    float *       y_seq = (float *) ((char *) dst + bidx * dst_nb2) + bidy * split_d_inner;
    const float * s_seq = args.state + bidx * args.state_ss + c * args.state_sc;
    const float * b_seq = args.b + bidx * args.b_ss + c;
    const float * c_seq = args.c + bidx * args.c_ss + c;
    const float * x_seq = args.x + bidx * args.x_ss + c;

    ggml_cuda_pdl_sync();
    const float w0 = w_row[0];
    const float w1 = w_row[1];
    const float w2 = w_row[2];

    const auto load_bx = [&](int64_t t_idx) -> float {
        if (t_idx < 0) {
            return s_seq[(t_idx + 2) * args.state_sj];
        }
        return __fmul_rn(b_seq[t_idx * args.b_st], x_seq[t_idx * args.x_st]);
    };

    float h0 = load_bx(t0 - 2);
    float h1 = load_bx(t0 - 1);

    for (int64_t t = t0; t < t1; t++) {
        const float bx = __fmul_rn(b_seq[t * args.b_st], x_seq[t * args.x_st]);
        float sumf = __fmul_rn(h0, w0);
        sumf = __fadd_rn(sumf, __fmul_rn(h1, w1));
        sumf = __fadd_rn(sumf, __fmul_rn(bx, w2));
        y_seq[t * stride_y + tid] = __fmul_rn(c_seq[t * args.c_st], sumf);
        h0 = h1;
        h1 = bx;
    }
}

template <size_t split_d_inner>
static __global__ void __launch_bounds__(split_d_inner)
ssm_conv_gated_state_tail_f32(const ggml_cuda_ssm_conv_gated_state args, const int64_t n_t) {
    const int tid  = threadIdx.x;
    const int bidx = blockIdx.x;
    const int bidy = blockIdx.y;
    const int64_t c = (int64_t) bidy * split_d_inner + tid;

    const float * b_seq = args.b + bidx * args.b_ss + c;
    const float * x_seq = args.x + bidx * args.x_ss + c;
    float *       store = args.store + bidx * args.store_ss + c * args.store_sc;
    ggml_cuda_pdl_sync();
    store[0]             = __fmul_rn(b_seq[(n_t - 2) * args.b_st], x_seq[(n_t - 2) * args.x_st]);
    store[args.store_sj] = __fmul_rn(b_seq[(n_t - 1) * args.b_st], x_seq[(n_t - 1) * args.x_st]);
}

void ggml_cuda_op_ssm_conv_gated_state(ggml_backend_cuda_context & ctx, const ggml_cuda_ssm_conv_gated_state & args, const ggml_tensor * conv_w, ggml_tensor * dst) {
    const int64_t nc  = conv_w->ne[0];
    const int64_t nr  = dst->ne[0];
    const int64_t n_t = dst->ne[1];
    const int64_t n_s = dst->ne[2];

    const int threads = 128;

    GGML_ASSERT(nc == 3 && nr % threads == 0);
    GGML_ASSERT(conv_w->type == GGML_TYPE_F32 && conv_w->nb[0] == sizeof(float));
    GGML_ASSERT(dst->type == GGML_TYPE_F32 && dst->nb[0] == sizeof(float));

    if (n_t <= 32) {
        const dim3 blocks(n_s, nr / threads, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, threads, 0, ctx.stream());
        ggml_cuda_kernel_launch(ssm_conv_gated_state_decode_f32<threads>, launch_params, args, (const float *) conv_w->data, (int) conv_w->nb[1],
                                (float *) dst->data, (int) dst->nb[1], (int) dst->nb[2], n_t);
    } else {
        const int64_t tile_t = n_t >= 512 ? 64 : (n_t >= 128 ? 32 : 16);
        const dim3 blocks(n_s, nr / threads, (n_t + tile_t - 1) / tile_t);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, threads, 0, ctx.stream());
        ggml_cuda_kernel_launch(ssm_conv_gated_state_prefill_f32<threads>, launch_params, args, (const float *) conv_w->data, (int) conv_w->nb[1],
                                (float *) dst->data, (int) dst->nb[1], (int) dst->nb[2], n_t, tile_t);
        const dim3 tail_blocks(n_s, nr / threads, 1);
        const ggml_cuda_kernel_launch_params tail_params = ggml_cuda_kernel_launch_params(tail_blocks, threads, 0, ctx.stream());
        ggml_cuda_kernel_launch(ssm_conv_gated_state_tail_f32<threads>, tail_params, args, n_t);
    }
}

template <bool apply_silu>
static void ssm_conv_f32_cuda(const float * src0, const float * src1, const float * bias, const int src0_nb0, const int src0_nb1,
                              const int src0_nb2, const int src1_nb1, float * dst, const int dst_nb0, const int dst_nb1,
                              const int dst_nb2, const int64_t nc, const int64_t nr, const int64_t n_t,
                              const int64_t n_s, cudaStream_t stream) {
    const int threads = 128;
    GGML_ASSERT(nr % threads == 0);

    auto launch_kernel = [&](auto NC) {
        constexpr int kNC = decltype(NC)::value;
        if (n_t <= 32) {
            const dim3 blocks(n_s, (nr + threads - 1) / threads, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, threads, 0, stream);
            ggml_cuda_kernel_launch(ssm_conv_f32<apply_silu, threads, kNC>, launch_params, src0, src1, bias, src0_nb0, src0_nb1,
                                                                        src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
        } else {
            const int64_t split_n_t = 32;
            dim3          blocks(n_s, (nr + threads - 1) / threads, (n_t + split_n_t - 1) / split_n_t);
            const size_t  smem_size = threads * (kNC - 1 + split_n_t) * sizeof(float);
            ssm_conv_long_token_f32<apply_silu, threads, kNC, split_n_t><<<blocks, threads, smem_size, stream>>>(
                src0, src1, bias, src0_nb0, src0_nb1, src0_nb2, src1_nb1, dst, dst_nb0, dst_nb1, dst_nb2, n_t);
        }
    };

    switch (nc) {
        case 2:  launch_kernel(std::integral_constant<int, 2 >{}); break;
        case 3:  launch_kernel(std::integral_constant<int, 3 >{}); break;
        case 4:  launch_kernel(std::integral_constant<int, 4 >{}); break;
        case 5:  launch_kernel(std::integral_constant<int, 5 >{}); break;
        case 7:  launch_kernel(std::integral_constant<int, 7 >{}); break;
        case 9:  launch_kernel(std::integral_constant<int, 9 >{}); break;
        case 15: launch_kernel(std::integral_constant<int, 15>{}); break;
        default: GGML_ABORT("Only support kernel sizes 2, 3, 4, 5, 7, 9, 15 right now.");
    }
}

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node, ggml_tensor * silu_dst) {
    const struct ggml_tensor * src0 = dst->src[0];  // conv_x
    const struct ggml_tensor * src1 = dst->src[1];  // conv1d.weight
    const bool fuse_bias = bias_add_node != nullptr;
    const bool fuse_silu = silu_dst != nullptr;

    // bias always comes with silu.
    GGML_ASSERT(!fuse_bias || fuse_silu);

    // The bias (when fused) is the non-conv operand of the ADD node.
    const struct ggml_tensor * bias = fuse_bias ? (bias_add_node->src[0] == dst ? bias_add_node->src[1] : bias_add_node->src[0]) : nullptr;

    // When fusing, write to silu_dst (the node downstream references).
    const struct ggml_tensor * out = fuse_silu ? silu_dst : dst;

    const int64_t nc  = src1->ne[0];                // d_conv
    const int64_t nr  = src0->ne[1];                // d_inner
    const int64_t n_t = out->ne[1];                 // tokens per sequence
    const int64_t n_s = out->ne[2];                 // number of sequences in the batch

    GGML_ASSERT(out->ne[0] == nr);
    GGML_ASSERT(src0->nb[0] == sizeof(float));
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(src0->nb[1] == src0->ne[0] * sizeof(float));

    const float * src0_d = (const float *) src0->data;
    const float * src1_d = (const float *) src1->data;
    const float * bias_d = fuse_bias ? (const float *) bias->data : nullptr;
    float *       dst_d  = (float *) out->data;
    cudaStream_t  stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(out->type == GGML_TYPE_F32);
    if (fuse_bias) {
        GGML_ASSERT(bias->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_is_contiguous(bias));
        GGML_ASSERT(ggml_nelements(bias) == nr);
    }

    if (fuse_silu) {
        ssm_conv_f32_cuda<true>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                          out->nb[2], nc, nr, n_t, n_s, stream);
    } else {
        ssm_conv_f32_cuda<false>(src0_d, src1_d, bias_d, src0->nb[0], src0->nb[1], src0->nb[2], src1->nb[1], dst_d, out->nb[0], out->nb[1],
                          out->nb[2], nc, nr, n_t, n_s, stream);
    }
}
