#include "set-rows.cuh"
#include "cpy-utils.cuh"

typedef void (*set_rows_kernel_t)(const char * src, char * dst);

// Generic quantized set_rows kernel template
template <typename src_t, typename idx_t, typename block_type, int qk, void (*quantize_func)(const float *, block_type *)>
static __global__ void k_set_rows_quant(const src_t * __restrict__ src0,
                                        const idx_t * __restrict__ src1,
                                        block_type * __restrict__ dst,
                                        const int64_t ne_total,
                                        const int64_t ne10,
                                        const int64_t ne11,
                                        const int64_t ne12,
                                        const int64_t ne13,
                                        const int64_t s01,
                                        const int64_t s02,
                                        const int64_t s03,
                                        const int64_t s10,
                                        const int64_t s11,
                                        const int64_t s12,
                                        const int64_t s1,
                                        const int64_t s2,
                                        const int64_t s3,
                                        const uint3   ne00,
                                        const uint3   ne01,
                                        const uint3   ne02,
                                        const uint3   ne11_fd,
                                        const uint3   ne12_fd) {
    const int64_t i = int64_t(blockDim.x) * blockIdx.x + threadIdx.x;

    if (i >= ne_total) {
        return;
    }

    const int64_t i_base = i * qk;
    uint32_t      tmp    = (uint32_t) i_base;
    uint2         div_mod;

    div_mod           = fast_div_modulo(tmp, ne00);
    const int64_t i00 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, ne01);
    const int64_t i01 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, ne02);
    const int64_t i02 = div_mod.y;
    const int64_t i03 = div_mod.x;

    const int64_t i12 = fastmodulo((uint32_t) i03, ne12_fd);
    const int64_t i11 = fastmodulo((uint32_t) i02, ne11_fd);
    const int64_t i10 = i01;

    ggml_cuda_pdl_sync();
    const int64_t dst_row = *(src1 + i10*s10 + i11*s11 + i12*s12);

    const src_t * src0_row = src0 + i01*s01 + i02*s02 + i03*s03;
    block_type * dst_row_ptr = dst + (dst_row*s1 + i02*s2 + i03*s3) / sizeof(block_type);

    const src_t * src_block = src0_row + i00;
    block_type * dst_block = dst_row_ptr + i00 / qk;

    if constexpr (std::is_same_v<src_t, float>) {
        quantize_func(src_block, dst_block);
    } else {
        // the quantize functions take F32 input: widen the block first
        float src_block_f32[qk];
#pragma unroll
        for (int j = 0; j < qk; ++j) {
            src_block_f32[j] = ggml_cuda_cast<float>(src_block[j]);
        }
        quantize_func(src_block_f32, dst_block);
    }

    GGML_UNUSED(ne10);
    GGML_UNUSED(ne11);
    GGML_UNUSED(ne12);
    GGML_UNUSED(ne13);
}

template <typename block_t>
struct set_rows_quant_warp_args {
    const float   * src;
    const int64_t * ids;
    block_t       * dst;
    int64_t         ncols;
    int64_t         nrows;
};

// One warp quantizes a block of 32 consecutive values. With pair, blockIdx.z selects one of two independent stores.
template <typename block_t, bool pair>
static __global__ void k_set_rows_quant_warp(const set_rows_quant_warp_args<block_t> a0, const set_rows_quant_warp_args<block_t> a1) {
    static_assert(QK8_0 == WARP_SIZE && QK4_0 == WARP_SIZE);
    const set_rows_quant_warp_args<block_t> a = pair && blockIdx.z != 0 ? a1 : a0;
    const int64_t col = int64_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (col >= a.ncols || blockIdx.y >= a.nrows) {
        return;
    }

    ggml_cuda_pdl_sync();
    const int lane = threadIdx.x % WARP_SIZE;
    const float x = a.src[blockIdx.y*a.ncols + col];
    const float amax = warp_reduce_max<WARP_SIZE>(fmaxf(0.0f, fabsf(x)));
    block_t * block = a.dst + a.ids[blockIdx.y]*(a.ncols/WARP_SIZE) + col/WARP_SIZE;

    if constexpr (std::is_same_v<block_t, block_q8_0>) {
        const float d  = amax / 127.0f;
        const float id = d ? 1.0f/d : 0.0f;
        if (lane == 0) {
            block->d = d;
        }
        block->qs[lane] = roundf(x*id);
    } else {
        // Match the serial loop when the largest magnitude occurs with both signs.
        const int first = __ffs((unsigned int) ggml_cuda_ballot(fabsf(x) == amax)) - 1;
        const float vmax = amax ? ggml_cuda_shfl(x, first) : 0.0f;
        const float d  = vmax / -8.0f;
        const float id = d ? 1.0f/d : 0.0f;
        if (lane == 0) {
            block->d = d;
        }
        const int q = min(15, (int8_t) (x*id + 8.5f));
        const int hi = ggml_cuda_shfl_xor(q, QK4_0/2);
        if (lane < QK4_0/2) {
            block->qs[lane] = q | (hi << 4);
        }
    }
}

// F32 rows of whole blocks into packed Q8_0 or Q4_0 rows at contiguous I64 indices, on 32-lane warps
static bool set_rows_quant_warp_supported(const ggml_tensor * dst, int device) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];

    return (dst->type == GGML_TYPE_Q8_0 || dst->type == GGML_TYPE_Q4_0) && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_I64 &&
        src0->ne[2] == 1 && src0->ne[3] == 1 && ne00 > 0 && ne00 % WARP_SIZE == 0 && ne00 <= UINT32_MAX && ne01 > 0 && ne01 <= UINT16_MAX &&
        src0->nb[1] == ne00*sizeof(float) && src1->nb[0] == sizeof(int64_t) && dst->nb[1] == ggml_row_size(dst->type, ne00) &&
        ggml_cuda_info().devices[device].warp_size == WARP_SIZE;
}

template <typename block_t>
static set_rows_quant_warp_args<block_t> set_rows_quant_warp_args_of(const ggml_tensor * dst) {
    return { (const float *) dst->src[0]->data, (const int64_t *) dst->src[1]->data, (block_t *) dst->data, dst->src[0]->ne[0], dst->src[0]->ne[1] };
}

// b is a second store of the same type or nullptr
template <typename block_t>
static void set_rows_quant_warp_cuda(const ggml_tensor * a, const ggml_tensor * b, cudaStream_t stream) {
    static_assert(CUDA_SET_ROWS_BLOCK_SIZE % WARP_SIZE == 0);
    const set_rows_quant_warp_args<block_t> a0 = set_rows_quant_warp_args_of<block_t>(a);
    const set_rows_quant_warp_args<block_t> a1 = b ? set_rows_quant_warp_args_of<block_t>(b) : a0;
    const int64_t ncols = std::max(a0.ncols, a1.ncols);
    const int64_t nrows = std::max(a0.nrows, a1.nrows);
    const dim3 grid((ncols + CUDA_SET_ROWS_BLOCK_SIZE - 1)/CUDA_SET_ROWS_BLOCK_SIZE, nrows, b ? 2 : 1);
    if (b) {
        k_set_rows_quant_warp<block_t, true><<<grid, CUDA_SET_ROWS_BLOCK_SIZE, 0, stream>>>(a0, a1);
    } else {
        k_set_rows_quant_warp<block_t, false><<<grid, CUDA_SET_ROWS_BLOCK_SIZE, 0, stream>>>(a0, a1);
    }
}

static void set_rows_quant_warp_cuda(const ggml_tensor * a, const ggml_tensor * b, cudaStream_t stream) {
    if (a->type == GGML_TYPE_Q8_0) {
        set_rows_quant_warp_cuda<block_q8_0>(a, b, stream);
    } else {
        set_rows_quant_warp_cuda<block_q4_0>(a, b, stream);
    }
}

// Template dispatch function for quantized set_rows
template<typename src_t, typename idx_t, typename block_type, int qk, void (*quantize_func)(const float*, block_type*)>
static void set_rows_cuda_quant(
        const src_t * src0_d, const idx_t * src1_d, block_type * dst_d,
        const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
        const int64_t ne10, const int64_t ne11, const int64_t ne12, const int64_t ne13,
        const size_t nb01, const size_t nb02, const size_t nb03,
        const size_t nb10, const size_t nb11, const size_t nb12,
        const size_t nb1, const size_t nb2, const size_t nb3,
        cudaStream_t stream) {

    GGML_ASSERT(ne00 % qk == 0);
    const int64_t ne_total = (ne00 * ne01 * ne02 * ne03) / qk;
    const int num_blocks = (ne_total + CUDA_SET_ROWS_BLOCK_SIZE - 1) / CUDA_SET_ROWS_BLOCK_SIZE;
    const dim3 block_size(CUDA_SET_ROWS_BLOCK_SIZE);
    const dim3 grid_size(num_blocks);

    const int64_t s01 = nb01/sizeof(src_t);
    const int64_t s02 = nb02/sizeof(src_t);
    const int64_t s03 = nb03/sizeof(src_t);
    const int64_t s10 = nb10/sizeof(idx_t);
    const int64_t s11 = nb11/sizeof(idx_t);
    const int64_t s12 = nb12/sizeof(idx_t);
    const int64_t s1  = nb1;
    const int64_t s2  = nb2;
    const int64_t s3  = nb3;

    if (ne_total > 0 && ne00 > 0 && ne01 > 0 && ne02 > 0 && ne11 > 0 && ne12 > 0) {
        const uint3 ne00_fd = init_fastdiv_values((uint32_t) ne00);
        const uint3 ne01_fd = init_fastdiv_values((uint32_t) ne01);
        const uint3 ne02_fd = init_fastdiv_values((uint32_t) ne02);
        const uint3 ne11_fd = init_fastdiv_values((uint32_t) ne11);
        const uint3 ne12_fd = init_fastdiv_values((uint32_t) ne12);

        k_set_rows_quant<src_t, idx_t, block_type, qk, quantize_func><<<grid_size, block_size, 0, stream>>>(
            src0_d, src1_d, dst_d, ne_total, ne10, ne11, ne12, ne13, s01, s02, s03, s10, s11, s12, s1, s2, s3, ne00_fd,
            ne01_fd, ne02_fd, ne11_fd, ne12_fd);
    }
}

template <typename src_t, typename idx_t, typename dst_t>
struct set_rows_args {
    const src_t * src0;
    const idx_t * src1;
    dst_t       * dst;
    int64_t       ne_total;
    int64_t       s01, s02, s03;
    int64_t       s10, s11, s12;
    int64_t       s1, s2, s3;
    uint3         ne00, ne01, ne02;
    uint3         ne11, ne12;
};

// With pair, blockIdx.z selects one of two independent stores.
template <typename src_t, typename idx_t, typename dst_t, bool pair>
static __global__ void k_set_rows(const set_rows_args<src_t, idx_t, dst_t> a0, const set_rows_args<src_t, idx_t, dst_t> a1) {
    const set_rows_args<src_t, idx_t, dst_t> a = pair && blockIdx.z != 0 ? a1 : a0;
    const src_t * GGML_CUDA_RESTRICT src0 = a.src0;
    const idx_t * GGML_CUDA_RESTRICT src1 = a.src1;
    dst_t       * GGML_CUDA_RESTRICT dst  = a.dst;
    const int64_t i = int64_t(blockDim.x) * blockIdx.x + threadIdx.x;

    if (i >= a.ne_total) {
        return;
    }

    uint32_t tmp = (uint32_t) i;
    uint2    div_mod;

    div_mod           = fast_div_modulo(tmp, a.ne00);
    const int64_t i00 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, a.ne01);
    const int64_t i01 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, a.ne02);
    const int64_t i02 = div_mod.y;
    const int64_t i03 = div_mod.x;

    const int64_t i12 = fastmodulo((uint32_t) i03, a.ne12);
    const int64_t i11 = fastmodulo((uint32_t) i02, a.ne11);
    const int64_t i10 = i01;

    ggml_cuda_pdl_sync();
    const int64_t dst_row = *(src1 + i10*a.s10 + i11*a.s11 + i12*a.s12);
    ggml_cuda_pdl_lc();

    const src_t * src0_row = src0 + i01*a.s01 + i02*a.s02 + i03*a.s03;
    dst_t * dst_row_ptr    = dst + dst_row*a.s1 + i02*a.s2 + i03*a.s3;

    dst_row_ptr[i00] = ggml_cuda_cast<dst_t>(src0_row[i00]);
}

// false if dst sets no values
template <typename src_t, typename idx_t, typename dst_t>
static bool set_rows_args_of(const ggml_tensor * dst, set_rows_args<src_t, idx_t, dst_t> & args) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t ne_total = ne00 * ne01 * ne02 * ne03;
    if (ne_total <= 0 || ne00 <= 0 || ne01 <= 0 || ne02 <= 0 || ne11 <= 0 || ne12 <= 0) {
        return false;
    }

    args = {
        (const src_t *) src0->data, (const idx_t *) src1->data, (dst_t *) dst->data, ne_total,
        int64_t(nb01/sizeof(src_t)), int64_t(nb02/sizeof(src_t)), int64_t(nb03/sizeof(src_t)),
        int64_t(nb10/sizeof(idx_t)), int64_t(nb11/sizeof(idx_t)), int64_t(nb12/sizeof(idx_t)),
        int64_t(nb1/sizeof(dst_t)), int64_t(nb2/sizeof(dst_t)), int64_t(nb3/sizeof(dst_t)),
        init_fastdiv_values((uint32_t) ne00), init_fastdiv_values((uint32_t) ne01), init_fastdiv_values((uint32_t) ne02),
        init_fastdiv_values((uint32_t) ne11), init_fastdiv_values((uint32_t) ne12),
    };
    return true;
}

// b is a second store of the same types or nullptr, false if a store sets no values
template<typename src_t, typename idx_t, typename dst_t>
static bool set_rows_cuda(const ggml_tensor * a, const ggml_tensor * b, cudaStream_t stream) {
    set_rows_args<src_t, idx_t, dst_t> a0;
    set_rows_args<src_t, idx_t, dst_t> a1;
    if (!set_rows_args_of(a, a0) || (b && !set_rows_args_of(b, a1))) {
        return false;
    }

    const int64_t ne_total = b ? std::max(a0.ne_total, a1.ne_total) : a0.ne_total;
    const int num_blocks = (ne_total + CUDA_SET_ROWS_BLOCK_SIZE - 1) / CUDA_SET_ROWS_BLOCK_SIZE;
    const ggml_cuda_kernel_launch_params launch_params(dim3(num_blocks, 1, b ? 2 : 1), dim3(CUDA_SET_ROWS_BLOCK_SIZE), 0, stream);
    if (b) {
        ggml_cuda_kernel_launch(k_set_rows<src_t, idx_t, dst_t, true>, launch_params, a0, a1);
    } else {
        ggml_cuda_kernel_launch(k_set_rows<src_t, idx_t, dst_t, false>, launch_params, a0, a0);
    }
    return true;
}

template<typename src_t, typename idx_t>
static void set_rows_cuda(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const src_t * src0_d = (const src_t *)src0->data;
    const idx_t * src1_d = (const idx_t *)src1->data;

    GGML_TENSOR_BINARY_OP_LOCALS

    cudaStream_t stream = ctx.stream();

    if (dst->type == GGML_TYPE_F32) {
        set_rows_cuda<src_t, idx_t, float>(dst, nullptr, stream);
    } else if (dst->type == GGML_TYPE_F16) {
        set_rows_cuda<src_t, idx_t, half>(dst, nullptr, stream);
    } else if (dst->type == GGML_TYPE_BF16) {
        set_rows_cuda<src_t, idx_t, nv_bfloat16>(dst, nullptr, stream);
    } else if (dst->type == GGML_TYPE_F8_E4M3) {
        set_rows_cuda<src_t, idx_t, ggml_fp8_e4m3_t>(dst, nullptr, stream);
    } else if (dst->type == GGML_TYPE_Q4_0) {
        set_rows_cuda_quant<src_t, idx_t, block_q4_0, QK4_0, quantize_f32_q4_0_block>(
            src0_d, src1_d, (block_q4_0*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_Q4_1) {
        set_rows_cuda_quant<src_t, idx_t, block_q4_1, QK4_1, quantize_f32_q4_1_block>(
            src0_d, src1_d, (block_q4_1*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_Q5_0) {
        set_rows_cuda_quant<src_t, idx_t, block_q5_0, QK5_0, quantize_f32_q5_0_block>(
            src0_d, src1_d, (block_q5_0*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_Q5_1) {
        set_rows_cuda_quant<src_t, idx_t, block_q5_1, QK5_1, quantize_f32_q5_1_block>(
            src0_d, src1_d, (block_q5_1*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_Q8_0) {
        set_rows_cuda_quant<src_t, idx_t, block_q8_0, QK8_0, quantize_f32_q8_0_block>(
            src0_d, src1_d, (block_q8_0*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else if (dst->type == GGML_TYPE_IQ4_NL) {
        set_rows_cuda_quant<src_t, idx_t, block_iq4_nl, QK4_NL, quantize_f32_iq4_nl_block>(
            src0_d, src1_d, (block_iq4_nl*)dst->data,
            ne00, ne01, ne02, ne03,
            ne10, ne11, ne12, ne13,
            nb01, nb02, nb03,
            nb10, nb11, nb12,
            nb1, nb2, nb3,
            stream
        );
    } else {
        GGML_ABORT("unsupported type %s", ggml_type_name(dst->type));
    }
}

template<>
void set_rows_cuda<half, int32_t>(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_UNUSED_VARS(src0, src1);

    if (dst->type == GGML_TYPE_F16) {
        set_rows_cuda<half, int32_t, half>(dst, nullptr, ctx.stream());
    } else {
        GGML_ABORT("unsupported type %s", ggml_type_name(dst->type));
    }
}

template<>
void set_rows_cuda<half, int64_t>(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_UNUSED_VARS(src0, src1);

    if (dst->type == GGML_TYPE_F16) {
        set_rows_cuda<half, int64_t, half>(dst, nullptr, ctx.stream());
    } else {
        GGML_ABORT("unsupported type %s", ggml_type_name(dst->type));
    }
}

void ggml_cuda_op_set_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    if (set_rows_quant_warp_supported(dst, ctx.device)) {
        set_rows_quant_warp_cuda(dst, nullptr, ctx.stream());
        return;
    }

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_BF16 || (src0->type == GGML_TYPE_F16 && dst->type == GGML_TYPE_F16));
    GGML_ASSERT(src1->type == GGML_TYPE_I64 || src1->type == GGML_TYPE_I32);

    if (src0->type == GGML_TYPE_F32) {
        if (src1->type == GGML_TYPE_I64) {
            set_rows_cuda<float, int64_t>(ctx, src0, src1, dst);
        } else {
            set_rows_cuda<float, int32_t>(ctx, src0, src1, dst);
        }
    } else if (src0->type == GGML_TYPE_F16) {
        if (src1->type == GGML_TYPE_I64) {
            set_rows_cuda<half, int64_t>(ctx, src0, src1, dst);
        } else {
            set_rows_cuda<half, int32_t>(ctx, src0, src1, dst);
        }
    } else if (src0->type == GGML_TYPE_BF16) {
        if (src1->type == GGML_TYPE_I64) {
            set_rows_cuda<nv_bfloat16, int64_t>(ctx, src0, src1, dst);
        } else {
            set_rows_cuda<nv_bfloat16, int32_t>(ctx, src0, src1, dst);
        }
    } else {
        GGML_ABORT("unsupported type %s", ggml_type_name(src0->type));
    }
}

bool ggml_cuda_set_rows_pair(ggml_backend_cuda_context & ctx, const ggml_tensor * a, const ggml_tensor * b) {
    if (a->type != b->type) {
        return false;
    }
    if (set_rows_quant_warp_supported(a, ctx.device) && set_rows_quant_warp_supported(b, ctx.device)) {
        set_rows_quant_warp_cuda(a, b, ctx.stream());
        return true;
    }
    if (a->src[0]->type != GGML_TYPE_F32 || b->src[0]->type != GGML_TYPE_F32 ||
            a->src[1]->type != GGML_TYPE_I64 || b->src[1]->type != GGML_TYPE_I64) {
        return false;
    }
    switch (a->type) {
        case GGML_TYPE_F32:
            return set_rows_cuda<float, int64_t, float>(a, b, ctx.stream());
        case GGML_TYPE_F16:
            return set_rows_cuda<float, int64_t, half>(a, b, ctx.stream());
        case GGML_TYPE_BF16:
            return set_rows_cuda<float, int64_t, nv_bfloat16>(a, b, ctx.stream());
        default:
            return false;
    }
}
