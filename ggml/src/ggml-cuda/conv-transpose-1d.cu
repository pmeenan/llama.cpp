#include "conv-transpose-1d.cuh"

#include <algorithm>
#include <climits>

// Polyphase implicit-GEMM 1-D transposed convolution grouping outputs by phase f = (t + p) % s.
// Stages F32 64x128 input/weight slices in double-buffered shared memory and accumulates in registers.
static constexpr int kConvT1dGemmM       = 64;
static constexpr int kConvT1dGemmN       = 128;
static constexpr int kConvT1dGemmK       = 8;
static constexpr int kConvT1dGemmThreads = 128;
static constexpr int kConvT1dMaxStride   = 32;
static constexpr int kConvT1dMaxTaps     = 64;

struct conv_t1d_gemm_taps {
    int begin[kConvT1dMaxStride + 1];
    int tap[kConvT1dMaxTaps];
    int delta[kConvT1dMaxTaps];
};

static __device__ __forceinline__ int conv_t1d_phase_low(int padding, int phase, int stride) {
    return padding >= phase ? (padding - phase + stride - 1) / stride : 0;
}

static __global__ void __launch_bounds__(kConvT1dGemmThreads, 2)
conv_transpose_1d_gemm_kernel(
        const int s0, const int p0,
        const int t_in, const int ic, const int oc, const int t_out, const int k,
        const float * __restrict__ w, const float * __restrict__ x, float * __restrict__ dst,
        const conv_t1d_gemm_taps taps) {
    constexpr int kAO_Stride = kConvT1dGemmM / 4;
    constexpr int kB_Rows    = 8;
    constexpr int kA1_Off    = kConvT1dGemmM / 2;

    __shared__ __align__(16) float as[2][kConvT1dGemmK][kConvT1dGemmM + 4];
    __shared__ __align__(16) float bs[2][kConvT1dGemmK][kConvT1dGemmN];

    const int z     = static_cast<int>(blockIdx.z);
    const int phase = z % s0;
    const int n     = z / s0;
    const int o0    = static_cast<int>(blockIdx.y) * kConvT1dGemmM;
    const int col0  = static_cast<int>(blockIdx.x) * kConvT1dGemmN;

    const int tap0      = taps.begin[phase];
    const int ntaps     = taps.begin[phase + 1] - tap0;
    const int reduction = ic * ntaps;
    const int q_low     = conv_t1d_phase_low(p0, phase, s0);
    const int q_high    = (t_out + p0 - phase + s0 - 1) / s0;
    const int cols      = q_high - q_low;
    if (col0 >= cols) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const float * xg = x + static_cast<int64_t>(n) * ic * t_in;
    const int a_r = tid % kConvT1dGemmK;
    const int a_o = tid / kConvT1dGemmK;
    const int b_c = tid % kConvT1dGemmN;
    const int b_k0 = (tid / kConvT1dGemmN) * kB_Rows;
    const int col = col0 + b_c;
    const bool col_valid = col < cols;

    const int step_mod = max(ntaps, 1);
    const int step_c   = kConvT1dGemmK / step_mod;
    const int step_k   = kConvT1dGemmK % step_mod;

    const int64_t w_nb1 = k;
    const int64_t w_nb2 = static_cast<int64_t>(k) * oc;

    int a_cur_c = a_r / step_mod;
    int a_cur_k = a_r % step_mod;
    int b_cur_c = b_k0 / step_mod;
    int b_cur_k = b_k0 % step_mod;
    float a_next[4];
    float b_next[kB_Rows];

    const auto load = [&](int r0) {
        const int ar = r0 + a_r;
        const int ac = a_cur_c;
        const int ak = ar < reduction ? taps.tap[tap0 + a_cur_k] : 0;
        if (ar < reduction) {
            const int64_t base_off = ak + ac * w_nb2;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int o = o0 + a_o + kAO_Stride * i;
                a_next[i] = o < oc ? w[base_off + o * w_nb1] : 0.0f;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                a_next[i] = 0.0f;
            }
        }
        a_cur_c += step_c;
        a_cur_k += step_k;
        if (a_cur_k >= step_mod) {
            a_cur_k -= step_mod;
            ++a_cur_c;
        }

        int bc = b_cur_c;
        int bk = b_cur_k;
#pragma unroll
        for (int i = 0; i < kB_Rows; ++i) {
            const int r = r0 + b_k0 + i;
            float v = 0.0f;
            if (r < reduction && col_valid) {
                const int at = q_low + col - taps.delta[tap0 + bk];
                if (at >= 0 && at < t_in) {
                    v = xg[static_cast<int64_t>(bc) * t_in + at];
                }
            }
            b_next[i] = v;
            if (++bk == step_mod) {
                bk = 0;
                ++bc;
            }
        }
        b_cur_c += step_c;
        b_cur_k += step_k;
        if (b_cur_k >= step_mod) {
            b_cur_k -= step_mod;
            ++b_cur_c;
        }
    };

    const auto store = [&](int buffer) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            as[buffer][a_r][a_o + kAO_Stride * i] = a_next[i];
        }
#pragma unroll
        for (int i = 0; i < kB_Rows; ++i) {
            bs[buffer][b_k0 + i][b_c] = b_next[i];
        }
    };

    const int ty = tid / 16;
    const int tx = tid % 16;
    float acc[8][8] = {};
    if (reduction > 0) {
        load(0);
        store(0);
        __syncthreads();
    }
    int buffer = 0;
    for (int r0 = 0; r0 < reduction; r0 += kConvT1dGemmK) {
        const bool more = r0 + kConvT1dGemmK < reduction;
        if (more) {
            load(r0 + kConvT1dGemmK);
        }
#pragma unroll
        for (int kk = 0; kk < kConvT1dGemmK; ++kk) {
            const float4 a0 = *reinterpret_cast<const float4 *>(&as[buffer][kk][ty * 4]);
            const float4 a1 = *reinterpret_cast<const float4 *>(&as[buffer][kk][kA1_Off + ty * 4]);
            const float4 b0 = *reinterpret_cast<const float4 *>(&bs[buffer][kk][tx * 4]);
            const float4 b1 = *reinterpret_cast<const float4 *>(&bs[buffer][kk][64 + tx * 4]);
            const float av[8] = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w };
            const float bv[8] = { b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w };
#pragma unroll
            for (int i = 0; i < 8; ++i) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[i][j] = fmaf(av[i], bv[j], acc[i][j]);
                }
            }
        }
        if (more) {
            store(buffer ^ 1);
            __syncthreads();
            buffer ^= 1;
        }
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int o = o0 + ty * 4 + (i / 4) * kA1_Off + (i % 4);
        if (o >= oc) {
            continue;
        }
        float * row = dst + (static_cast<int64_t>(n) * oc + o) * t_out;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int c_out = col0 + tx * 4 + (j / 4) * 64 + (j % 4);
            if (c_out >= cols) {
                continue;
            }
            const int t = (q_low + c_out) * s0 + phase - p0;
            if (t >= 0 && t < t_out) {
                row[t] = acc[i][j];
            }
        }
    }
}

static bool try_conv_transpose_1d_gemm_cuda(
        const int s0, const int p0, const int d0,
        const int64_t src0_ne0, const int64_t src0_ne1, const int64_t src0_ne2,
        const int64_t src1_ne0, const int64_t src1_ne1, const int64_t src1_ne2, const int64_t src1_ne3,
        const int64_t dst_ne0,  const int64_t dst_ne1,  const int64_t dst_ne2,  const int64_t dst_ne3,
        const float * src0, const float * src1, float * dst,
        cudaStream_t stream) {
    const int64_t n = dst_ne2 * dst_ne3;
    if (s0 <= 0 || s0 > kConvT1dMaxStride || d0 <= 0 || p0 < 0 ||
            src0_ne0 <= 0 || src0_ne0 > kConvT1dMaxTaps ||
            src0_ne1 < 16 || src0_ne2 < 16 || src1_ne0 <= 0 || dst_ne0 <= 0 || n <= 0 ||
            src1_ne1 != src0_ne2 || dst_ne1 != src0_ne1 || src1_ne2 * src1_ne3 != n ||
            src1_ne0 > INT_MAX || src0_ne1 > INT_MAX || src0_ne2 > INT_MAX / kConvT1dMaxTaps ||
            dst_ne0 > INT_MAX - p0 - s0) {
        return false;
    }
    if (n > 65535 / s0) {
        return false;
    }

    conv_t1d_gemm_taps taps{};
    int next   = 0;
    int widest = 0;
    for (int f = 0; f < s0; ++f) {
        taps.begin[f] = next;
        for (int k = 0; k < src0_ne0; ++k) {
            const int64_t reach = static_cast<int64_t>(k) * d0;
            if (reach % s0 != f) {
                continue;
            }
            taps.tap[next]   = k;
            taps.delta[next] = static_cast<int>((reach - f) / s0);
            ++next;
        }
        const int low  = p0 >= f ? (p0 - f + s0 - 1) / s0 : 0;
        const int high = static_cast<int>((dst_ne0 + p0 - f + s0 - 1) / s0);
        widest = std::max(widest, high - low);
    }
    taps.begin[s0] = next;

    const int64_t gx = (static_cast<int64_t>(std::max(widest, 1)) + kConvT1dGemmN - 1) / kConvT1dGemmN;
    const int64_t gy = (src0_ne1 + kConvT1dGemmM - 1) / kConvT1dGemmM;
    if (gx <= 0 || gy <= 0 || gx > 65535 || gy > 65535) {
        return false;
    }

    const dim3 grid(static_cast<unsigned>(gx), static_cast<unsigned>(gy), static_cast<unsigned>(n * s0));
    conv_transpose_1d_gemm_kernel<<<grid, kConvT1dGemmThreads, 0, stream>>>(
        s0, p0,
        static_cast<int>(src1_ne0), static_cast<int>(src0_ne2), static_cast<int>(src0_ne1),
        static_cast<int>(dst_ne0), static_cast<int>(src0_ne0),
        src0, src1, dst, taps);
    return true;
}

static  __global__ void conv_transpose_1d_kernel(
        const int s0, const int p0, const int d0, const int output_size,
        const int src0_ne0, const int src0_ne1, const int src0_ne2, const int src0_ne3,
        const int src1_ne0, const int src1_ne1, const int src1_ne2, const int src1_ne3,
        const int dst_ne0, const int dst_ne1, const int dst_ne2, const int dst_ne3,
        const float * src0, const float * src1,  float * dst) {
    int global_index = threadIdx.x + blockIdx.x * blockDim.x;
    if (global_index >= output_size) {
        return;
    }

    int out_t = global_index % dst_ne0;
    int out_ch = (global_index / dst_ne0) % dst_ne1;
    int plane = global_index / (dst_ne0 * dst_ne1);

    float accumulator = 0;

    for (int c = 0; c < src0_ne2; c++) {
        int kernel_offset = src0_ne0 * (out_ch + src0_ne1 * c);
        int input_offset = src1_ne0 * (c + src1_ne1 * plane);

        for (int k = 0; k < src0_ne0; k++) {
            int input_numer = out_t + p0 - k*d0;
            if (input_numer < 0 || input_numer % s0 != 0) {
                continue;
            }

            int input_t = input_numer / s0;
            if (input_t >= src1_ne0) {
                continue;
            }

            accumulator += src0[kernel_offset + k] * src1[input_offset + input_t];
        }
    }
    dst[global_index] = accumulator;
    GGML_UNUSED_VARS(src0_ne3, src1_ne2, src1_ne3, dst_ne2, dst_ne3);
}

static void conv_transpose_1d_f32_f32_cuda(
        const int s0, const int p0, const int d0, const int output_size,
        const int src0_ne0, const int src0_ne1, const int src0_ne2, const int src0_ne3,
        const int src1_ne0, const int src1_ne1, const int src1_ne2, const int src1_ne3,
        const int dst_ne0, const int dst_ne1, const int dst_ne2, const int dst_ne3,
        const float * src0, const float * src1,  float * dst,
        cudaStream_t stream) {

    const int num_blocks = (output_size + CUDA_CONV_TRANPOSE_1D_BLOCK_SIZE - 1) / CUDA_CONV_TRANPOSE_1D_BLOCK_SIZE;
    conv_transpose_1d_kernel<<<num_blocks,CUDA_CONV_TRANPOSE_1D_BLOCK_SIZE, 0, stream>>>(
        s0,p0,d0,output_size,
        src0_ne0, src0_ne1,  src0_ne2, src0_ne3,
        src1_ne0, src1_ne1,  src1_ne2, src1_ne3,
        dst_ne0,  dst_ne1,   dst_ne2,  dst_ne3,
        src0,src1, dst);
}

void ggml_cuda_op_conv_transpose_1d(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *)src0->data;

    const ggml_tensor * src1 = dst->src[1];
    const float * src1_d = (const float *)src1->data;

    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_ASSERT(ggml_is_contiguous(src0));
    GGML_ASSERT(ggml_is_contiguous(src1));

    const int32_t * opts = (const int32_t *)dst->op_params;

    const int s0 = opts[0];
    const int p0 = 0;//opts[3];
    const int d0 = 1;//opts[4];

    const int64_t output_size = ggml_nelements(dst);

    if (src1->type == GGML_TYPE_F32 &&
            try_conv_transpose_1d_gemm_cuda(s0, p0, d0,
                src0->ne[0], src0->ne[1], src0->ne[2],
                src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3],
                dst->ne[0],  dst->ne[1],  dst->ne[2],  dst->ne[3],
                src0_d, src1_d, dst_d, stream)) {
        return;
    }

    conv_transpose_1d_f32_f32_cuda(s0, p0, d0, output_size,
        src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3],
        src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3],
        dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3],
        src0_d, src1_d, dst_d, stream);
}
