// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cp-async.cuh"
#include "mma.cuh"

namespace ggml_cuda_mxfp4 {

constexpr int rows = 128;
constexpr int threads = 256;
constexpr int stride = sizeof(block_fp4_mmq);
static_assert(stride == 144 && sizeof(block_mxfp4) == 17 && QK_FP4_MMQ == 8*QK_MXFP4);

// What a block writes for its 128 weight rows: 128 products, or GEGLU of 64 gate rows and the matching 64 up rows.
// geglu_q8 writes the GEGLU result as the Q8_1 src1 of a DS4 MMQ, with the columns in the compact order of the expert map.
enum class output { product, geglu, geglu_q8 };

// Eight MXFP4 blocks occupy 136 bytes. For whole groups the offset in a 16-byte vector is 0 or 8.
template<int cols, output mode>
static __global__ __launch_bounds__(threads, cols == 32 ? 2 : 1)
void mxfp4_experts(const char * __restrict__ x, const block_fp4_mmq * __restrict__ y, const int32_t * __restrict__ src,
                   const int32_t * __restrict__ dst, const ggml_cuda_mm_id_tile_spec * __restrict__ tiles,
                   void * __restrict__ out, int nr, int inputs, int pairs, int experts, int stages) {
#if defined(BLACKWELL_MMA_AVAILABLE)
    using namespace ggml_cuda_mma;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int vecs = stride / 16;
    constexpr int loads = (cols*vecs + threads - 1)/threads;
    constexpr int nt = cols / 16;
    constexpr bool geglu = mode != output::product;
    const auto route = tiles[blockIdx.y];
    const int first = route.col_low;
    if (first < 0 || route.col_high <= first || route.col_high > pairs ||
            route.col_high - first > cols || unsigned(route.expert) >= unsigned(experts)) {
        return;
    }

    const int count = route.col_high - first;
    const int tid   = threadIdx.x;
    const int lane  = tid % warp_size;
    const int warp  = tid / warp_size;
    const int row   = blockIdx.x*(geglu ? rows/2 : rows);
    const int g     = lane / 4;
    const int l     = lane % 4;
    const int r0    = (warp / 2)*32 + g;
    const int c0    = (warp % 2)*(cols / 2);
    const int64_t base = ((int64_t) route.expert*nr + row)*stages;
    extern __shared__ __align__(16) uint8_t smem[];
    auto * ids = (int32_t *) (smem + 2*(rows + cols)*stride);
    if constexpr (mode != output::geglu_q8) {
        if (tid < count) {
            ids[tid] = dst[first + tid];
        }
    }

    int token[loads];
#pragma unroll
    for (int v = 0; v < loads; ++v) {
        const int c = (tid + v*threads)/vecs;
        const int id = src[first + min(c, count - 1)];
        token[v] = unsigned(id) < unsigned(inputs) ? id : 0;
    }

    const auto issue = [&](int stage) {
        uint8_t * sx = smem + (stage % 2)*rows*stride;
        uint8_t * sy = smem + (2*rows + (stage % 2)*cols)*stride;
#pragma unroll
        for (int i = tid; i < rows*vecs; i += threads) {
            // With GEGLU each group of 32 rows holds 16 gate rows, then the 16 up rows of the same outputs.
            const int r = i / vecs;
            const int64_t src_row = geglu ? r/32*16 + r%16 + r/16%2*(nr/2) : r;
            const int64_t off = (base + src_row*stages + stage)*(8*sizeof(block_mxfp4));
            // The tensor ends on a 16-byte boundary, so the last vector is always in bounds.
            cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared(sx + i*16), x + (off & ~15LL) + i % vecs*16);
        }
        const uint4 * from = (const uint4 *) (y + (int64_t) stage*inputs);
#pragma unroll
        for (int v = 0; v < loads; ++v) {
            const int i = tid + v*threads;
            if (i < cols*vecs) {
                cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared(sy + i*16), from + token[v]*vecs + i % vecs);
            }
        }
        cp_async_commit_group();
    };

    tile<16, 8, float> acc[2][nt];
    issue(0);
    for (int s = 0; s < stages; ++s) {
        if (s + 1 < stages) {
            issue(s + 1);
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();

        const uint8_t * sx = smem + (s % 2)*rows*stride;
        const block_fp4_mmq * sy = (const block_fp4_mmq *) (smem + (2*rows + (s % 2)*cols)*stride);
        const int shift = ((g*stages + s) % 2)*8;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            tile<16, 8, int> a[2];
            int scale[2];
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const uint8_t * p = sx + (r0 + 16*m)*stride + shift;
                const auto load = [&](int r, int block) {
                    const int off = block*sizeof(block_mxfp4) + 1;
                    const uint32_t * q = (const uint32_t *) (p + r*stride) + off/4 + l;
                    return off % 4 == 0 ? q[0] : __funnelshift_r(q[0], q[1], 8*(off % 4));
                };
                a[m].x[0] = load(0, 2*b);
                a[m].x[1] = load(8, 2*b);
                a[m].x[2] = load(0, 2*b + 1);
                a[m].x[3] = load(8, 2*b + 1);
                const uint8_t * sc = p + (lane % 2)*8*stride + 2*b*sizeof(block_mxfp4);
                scale[m] = sc[0] | (sc[sizeof(block_mxfp4)] << 8);
            }
#pragma unroll
            for (int n = 0; n < nt; ++n) {
                const block_fp4_mmq & yb = sy[c0 + n*8 + g];
                const int * q = (const int *) yb.qs + b*8 + l;
                tile<8, 8, int> bt;
                bt.x[0] = q[0];
                bt.x[1] = q[4];
#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    mma_block_scaled_fp4<GGML_TYPE_MXFP4>(acc[m][n], a[m], bt, scale[m], yb.d4[b]);
                }
            }
        }
        __syncthreads();
    }

    if constexpr (mode != output::geglu_q8) {
#pragma unroll
        for (int n = 0; n < nt; ++n) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = c0 + n*8 + 2*l + j % 2;
                if (c < count && unsigned(ids[c]) < unsigned(pairs)) {
                    if constexpr (mode == output::geglu) {
                        const int offset = ids[c]*(nr/2) + row + (warp / 2)*16 + g + 8*(j/2);
                        ((float *) out)[offset] = ggml_cuda_op_glu_single(GGML_GLU_OP_GEGLU, acc[0][n].x[j], acc[1][n].x[j], 0.0f);
                    } else if constexpr (mode == output::product) {
                        const int offset = ids[c]*nr + row + r0 + 8*(j/2);
                        ((float *) out)[offset]      = acc[0][n].x[j];
                        ((float *) out)[offset + 16] = acc[1][n].x[j];
                    }
                }
            }
        }
    }

    if constexpr (mode == output::geglu_q8) {
        // Stage the 64 activated rows of each column, then quantize them as quantize_mmq_q8_1 does.
        constexpr int width = rows/2;
        constexpr int pitch = width + 4;
        static_assert(cols*pitch*sizeof(float) <= 2*(rows + cols)*stride, "the activations do not fit");
        float * act = (float *) smem;
#pragma unroll
        for (int n = 0; n < nt; ++n) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = c0 + n*8 + 2*l + j % 2;
                act[c*pitch + (warp / 2)*16 + g + 8*(j/2)] = ggml_cuda_op_glu_single(GGML_GLU_OP_GEGLU, acc[0][n].x[j], acc[1][n].x[j], 0.0f);
            }
        }
        __syncthreads();

        // 16 threads per column, 8 threads per block of 32 values
        block_q8_1_mmq * q8 = (block_q8_1_mmq *) out;
        const int r = tid % (width/4) * 4;
        for (int c = tid / (width/4); c < cols; c += threads/(width/4)) {
            const float4 v = *(const float4 *) (act + c*pitch + r);
            mmq_glu_i8x4 q;
            float d, sum;
            mmq_quantize_glu_q8_1(v, MMQ_Q8_1_DS_LAYOUT_DS4, q, d, sum);

            if (c >= count) {
                continue;
            }
            const int col = first + c;
            const int iqs = (row + r) % QK8_1_MMQ;
            block_q8_1_mmq & b = q8[(int64_t) (row / QK8_1_MMQ)*pairs + col];
            mmq_store_glu_q8_1(b, iqs, MMQ_Q8_1_DS_LAYOUT_DS4, q, d, sum);

            // The MMQ reads whole MMQ_ITER_K steps, the values past the end must be zero.
            if (row + width == nr/2) {
                for (int k = nr/2 + r; k < GGML_PAD(nr/2, MMQ_ITER_K); k += width) {
                    block_q8_1_mmq & z = q8[(int64_t) (k / QK8_1_MMQ)*pairs + col];
                    mmq_store_glu_q8_1(z, k % QK8_1_MMQ, MMQ_Q8_1_DS_LAYOUT_DS4, {}, 0.0f, 0.0f);
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(x, y, src, dst, tiles, out, nr, inputs, pairs, experts, stages);
    NO_DEVICE_CODE;
#endif
}

template<int cols, output mode>
static bool prepare(int device, int smem) {
    static thread_local int state[GGML_CUDA_MAX_DEVICES] = {};
    if (state[device] != 0) {
        return state[device] > 0;
    }

    cudaFuncAttributes attr = {};
    if (cudaFuncGetAttributes(&attr, mxfp4_experts<cols, mode>) != cudaSuccess) {
        (void) cudaGetLastError();
        state[device] = -1;
        return false;
    }

    // A newer GPU can run a JIT image built from older PTX without the FP4 instructions.
    const int arch = attr.ptxVersion > 0 ? attr.ptxVersion : attr.binaryVersion;
    const auto & dev = ggml_cuda_info().devices[device];
    if (arch < GGML_CUDA_CC_BLACKWELL/10 || arch >= GGML_CUDA_CC_RUBIN/10 ||
            attr.maxThreadsPerBlock < threads || smem + attr.sharedSizeBytes > dev.smpbo) {
        state[device] = -1;
        return false;
    }
    if (smem + attr.sharedSizeBytes > dev.smpb &&
            cudaFuncSetAttribute(mxfp4_experts<cols, mode>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) {
        (void) cudaGetLastError();
        state[device] = -1;
        return false;
    }

    state[device] = 1;
    return true;
}

// With output::geglu, w holds the gate rows, then the up rows, and dst gets GEGLU of the gate and up products.
// With output::geglu_q8 the GEGLU result goes to q8, and dst is the down product whose skipped slots are zeroed.
template<output mode = output::product>
static bool try_experts(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * x, const ggml_tensor * ids,
                        const ggml_tensor * dst, int cols, int ntiles, int32_t * src, int32_t * out, ggml_cuda_mm_id_tile_spec * tiles,
                        void * q8 = nullptr) {
    const auto & dev = ggml_cuda_info().devices[ctx.device];
    const int64_t k = w->ne[0];
    const int64_t nr = w->ne[1];
    const int64_t tokens = x->ne[2];
    const int64_t channels = x->ne[1];
    const int64_t slots = ids->ne[0];
    const int64_t experts = w->ne[2];
    const int smem = 2*(rows + cols)*stride + cols*sizeof(int32_t);
    if ((cols != 32 && cols != 64 && cols != 128) || ntiles <= 0 || ntiles > UINT16_MAX ||
            !blackwell_mma_available(dev.cc) || x->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || ggml_get_src_scale(dst, 1) ||
            k <= 0 || k % QK_FP4_MMQ || k > UINT16_MAX*512 || k != x->ne[0] || nr <= 0 || nr % rows ||
            tokens <= 0 || tokens >= (1 << 22) || slots < 2 || slots >= (1 << 10) || nr > INT_MAX/tokens/slots ||
            experts <= 0 || experts > UINT16_MAX || nr > INT64_MAX/experts/(k/QK_MXFP4)/int64_t(sizeof(block_mxfp4)) ||
            w->ne[3] != 1 || !ggml_is_contiguous(w) || uintptr_t(w->data) % alignof(uint4) ||
            (channels != 1 && (mode != output::product || channels != slots)) || x->ne[3] != 1 || dst->ne[1] != slots ||
            ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) || ids->nb[1] % sizeof(int32_t) ||
            !ggml_is_contiguous(x) || !ggml_cuda_is_aligned(x, alignof(float)) ||
            !ggml_is_matrix(ids) || ids->ne[1] != tokens || !ggml_cuda_is_aligned(ids, alignof(int32_t)) ||
            ids->nb[1]/sizeof(int32_t) < size_t(slots) || ids->nb[1]/sizeof(int32_t) > size_t(INT_MAX/tokens) ||
            !ggml_is_contiguous(dst) || !ggml_cuda_is_aligned(dst, alignof(float)) || (mode != output::geglu_q8 && dst->ne[0] != (mode == output::geglu ? nr/2 : nr)) || dst->ne[2] != tokens || dst->ne[3] != 1) {
        return false;
    }

    // Match the MMQ path that assigns each output tile to one block, with no split-K reduction.
    const int64_t nblocks = ntiles*(nr/rows);
    const int64_t waves = (nblocks + dev.nsm - 1)/dev.nsm;
    if (100*nblocks < 90*waves*dev.nsm) {
        return false;
    }

    auto kernel = cols == 32 ? mxfp4_experts<32, mode> : cols == 64 ? mxfp4_experts<64, mode> : mxfp4_experts<128, mode>;
    if (!(cols == 32 ? prepare<32, mode>(ctx.device, smem) : cols == 64 ? prepare<64, mode>(ctx.device, smem) : prepare<128, mode>(ctx.device, smem))) {
        return false;
    }
    cudaStream_t stream = ctx.stream();
    const int64_t inputs = tokens*channels;
    ggml_cuda_pool_alloc<block_fp4_mmq> packed(ctx.pool(), inputs*(k/QK_FP4_MMQ));
    quantize_mmq_fp4_cuda(x->data, x->type, nullptr, packed.get(), nullptr, GGML_TYPE_MXFP4, false,
                          k, k, 0, 0, k, inputs, 1, 1, stream);
    CUDA_CHECK(cudaGetLastError());

    ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, src, out, tiles, experts, tokens, slots, channels, cols,
        ids->nb[1]/sizeof(int32_t), channels, false, dst->data, dst->ne[0], dst->ne[0], dst->ne[0]*slots, dst->type, stream);
    CUDA_CHECK(cudaGetLastError());
    const dim3 grid(nr/rows, ntiles);
    kernel<<<grid, threads, smem, stream>>>((const char *) w->data, packed.get(), src, out, tiles, mode == output::geglu_q8 ? q8 : dst->data,
                                           nr, inputs, slots*tokens, experts, k/QK_FP4_MMQ);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

} // namespace ggml_cuda_mxfp4
