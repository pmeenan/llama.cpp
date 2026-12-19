// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cp-async.cuh"
#include "mma.cuh"

// Capability-gated native Blackwell NVFP4 grouped MoE MMA kernel (follows mmq-mxfp4-experts.cuh).

namespace ggml_cuda_nvfp4_experts {

constexpr int rows    = 128;
constexpr int threads = 256;
constexpr int stride  = sizeof(block_fp4_mmq);
static_assert(stride == 144 && sizeof(block_nvfp4) == 36 && QK_FP4_MMQ == 4 * QK_NVFP4);

template <int cols>
static __global__ __launch_bounds__(threads, cols == 32 ? 2 : 1)
void nvfp4_experts(
        const char * __restrict__ x,
        const block_fp4_mmq * __restrict__ y,
        const float * __restrict__ y_scale,
        const float * __restrict__ x_scale,
        const int32_t * __restrict__ src,
        const int32_t * __restrict__ dst,
        const ggml_cuda_mm_id_tile_spec * __restrict__ tiles,
        float * __restrict__ out,
        int nr, int inputs, int pairs, int experts, int stages) {
#if defined(BLACKWELL_MMA_AVAILABLE)
    using namespace ggml_cuda_mma;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int vecs      = stride / 16;
    constexpr int loads     = (cols * vecs + threads - 1) / threads;
    constexpr int nt        = cols / 16;
    const auto route = tiles[blockIdx.y];
    const int first  = route.col_low;
    if (first < 0 || route.col_high <= first || route.col_high > pairs ||
            route.col_high - first > cols || unsigned(route.expert) >= unsigned(experts)) {
        return;
    }

    const int count = route.col_high - first;
    const int tid   = threadIdx.x;
    const int lane  = tid % warp_size;
    const int warp  = tid / warp_size;
    const int row   = blockIdx.x * rows;
    const int g     = lane / 4;
    const int l     = lane % 4;
    const int r0    = (warp / 2) * 32 + g;
    const int c0    = (warp % 2) * (cols / 2);
    const int64_t base = (int64_t(route.expert) * nr + row) * stages;

    extern __shared__ __align__(16) uint8_t smem[];
    int32_t * ids = (int32_t *) (smem + 2 * (rows + cols) * stride);
    float * y_sc  = (float *) (ids + cols);
    if (tid < count) {
        ids[tid] = dst[first + tid];
        const int id = src[first + tid];
        y_sc[tid] = unsigned(id) < unsigned(inputs) ? y_scale[id] : 0.0f;
    }

    int token[loads];
#pragma unroll
    for (int v = 0; v < loads; ++v) {
        const int c  = (tid + v * threads) / vecs;
        const int id = src[first + min(c, count - 1)];
        token[v] = unsigned(id) < unsigned(inputs) ? id : 0;
    }

    const auto issue = [&](int stage) {
        uint8_t * sx = smem + (stage % 2) * rows * stride;
        uint8_t * sy = smem + (2 * rows + (stage % 2) * cols) * stride;
#pragma unroll
        for (int i = tid; i < rows * vecs; i += threads) {
            const int r = i / vecs;
            const int64_t off = (base + int64_t(r) * stages + stage) * stride;
            cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared(sx + i * 16), x + off + (i % vecs) * 16);
        }
        const uint4 * from = (const uint4 *) (y + int64_t(stage) * inputs);
#pragma unroll
        for (int v = 0; v < loads; ++v) {
            const int i = tid + v * threads;
            if (i < cols * vecs) {
                cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared(sy + i * 16), from + int64_t(token[v]) * vecs + i % vecs);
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

        const uint8_t * sx       = smem + (s % 2) * rows * stride;
        const block_fp4_mmq * sy = (const block_fp4_mmq *) (smem + (2 * rows + (s % 2) * cols) * stride);
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            tile<16, 8, int> a[2];
            uint32_t scale[2];
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const block_nvfp4 * bx0 = (const block_nvfp4 *) (sx + (r0 + 16 * m) * stride) + b;
                const block_nvfp4 * bx1 = (const block_nvfp4 *) (sx + (r0 + 16 * m + 8) * stride) + b;
                const int * q0 = (const int *) bx0->qs;
                const int * q1 = (const int *) bx1->qs;
                a[m].x[0] = q0[l];
                a[m].x[1] = q1[l];
                a[m].x[2] = q0[l + 4];
                a[m].x[3] = q1[l + 4];
                const block_nvfp4 * bx_sc = (const block_nvfp4 *) (sx + (r0 + 16 * m + (lane % 2) * 8) * stride) + b;
                scale[m] = *(const uint32_t *) bx_sc->d;
            }
#pragma unroll
            for (int n = 0; n < nt; ++n) {
                const block_fp4_mmq & yb = sy[c0 + n * 8 + g];
                const int * q = (const int *) yb.qs + b * 8 + l;
                tile<8, 8, int> bt;
                bt.x[0] = q[0];
                bt.x[1] = q[4];
#pragma unroll
                for (int m = 0; m < 2; ++m) {
                    mma_block_scaled_fp4<GGML_TYPE_NVFP4>(acc[m][n], a[m], bt, scale[m], yb.d4[b]);
                }
            }
        }
        __syncthreads();
    }

    const float expert_scale = x_scale ? x_scale[route.expert] : 1.0f;
#pragma unroll
    for (int n = 0; n < nt; ++n) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = c0 + n * 8 + 2 * l + j % 2;
            if (c < count && unsigned(ids[c]) < unsigned(pairs)) {
                const float s = y_sc[c] * expert_scale;
                const int64_t offset = int64_t(ids[c]) * nr + row + r0 + 8 * (j / 2);
                out[offset]      = acc[0][n].x[j] * s;
                out[offset + 16] = acc[1][n].x[j] * s;
            }
        }
    }
#else
    GGML_UNUSED_VARS(x, y, y_scale, x_scale, src, dst, tiles, out, nr, inputs, pairs, experts, stages);
    NO_DEVICE_CODE;
#endif // defined(BLACKWELL_MMA_AVAILABLE)
}

template <int cols>
static bool prepare(int device, int smem) {
    static thread_local int state[GGML_CUDA_MAX_DEVICES] = {};
    if (state[device] != 0) {
        return state[device] > 0;
    }
    cudaFuncAttributes attr = {};
    if (cudaFuncGetAttributes(&attr, nvfp4_experts<cols>) != cudaSuccess) {
        (void) cudaGetLastError();
        state[device] = -1;
        return false;
    }
    // Check compiled PTX/binary architecture, not GPU model name (matches mmq-mxfp4-experts.cuh).
    const int arch = attr.ptxVersion > 0 ? attr.ptxVersion : attr.binaryVersion;
    const auto & dev = ggml_cuda_info().devices[device];
    if (arch < GGML_CUDA_CC_BLACKWELL / 10 || arch >= GGML_CUDA_CC_RUBIN / 10 ||
            attr.maxThreadsPerBlock < threads || smem + attr.sharedSizeBytes > dev.smpbo) {
        state[device] = -1;
        return false;
    }
    if (smem + attr.sharedSizeBytes > dev.smpb &&
            cudaFuncSetAttribute(nvfp4_experts<cols>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) {
        (void) cudaGetLastError();
        state[device] = -1;
        return false;
    }
    state[device] = 1;
    return true;
}

static bool try_experts(
        ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * x, const ggml_tensor * ids,
        const ggml_tensor * dst, const ggml_tensor * x_scale, int cols, int ntiles,
        int32_t * src, int32_t * out, ggml_cuda_mm_id_tile_spec * tiles) {
    const auto & dev      = ggml_cuda_info().devices[ctx.device];
    const int64_t k       = w->ne[0];
    const int64_t nr      = w->ne[1];
    const int64_t tokens  = x->ne[2];
    const int64_t channels = x->ne[1];
    const int64_t slots   = ids->ne[0];
    const int64_t experts = w->ne[2];
    const int smem        = 2 * (rows + cols) * stride + cols * int(sizeof(int32_t) + sizeof(float));
    if ((cols != 32 && cols != 64 && cols != 128) || ntiles <= 0 || ntiles > UINT16_MAX ||
            !blackwell_mma_available(dev.cc) ||
            (x->type != GGML_TYPE_F32 && x->type != GGML_TYPE_BF16) ||
            dst->type != GGML_TYPE_F32 || ggml_get_src_scale(dst, 1) ||
            k <= 0 || k % QK_FP4_MMQ || k > UINT16_MAX * 512 || k != x->ne[0] || nr <= 0 || nr % rows ||
            tokens <= 0 || tokens >= (1 << 22) || slots < 2 || slots >= (1 << 10) || nr > INT_MAX / tokens / slots ||
            experts <= 0 || experts > UINT16_MAX || nr > INT64_MAX / experts / (k / QK_NVFP4) / int64_t(sizeof(block_nvfp4)) ||
            w->ne[3] != 1 || !ggml_is_contiguous(w) || uintptr_t(w->data) % alignof(uint4) ||
            (channels != 1 && channels != slots) || x->ne[3] != 1 || dst->ne[1] != slots ||
            ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) || ids->nb[1] % sizeof(int32_t) ||
            !ggml_is_contiguous(x) || !ggml_cuda_is_aligned(x, ggml_type_size(x->type)) ||
            !ggml_is_matrix(ids) || ids->ne[1] != tokens || !ggml_cuda_is_aligned(ids, alignof(int32_t)) ||
            ids->nb[1] / sizeof(int32_t) < size_t(slots) || ids->nb[1] / sizeof(int32_t) > size_t(INT_MAX / tokens) ||
            !ggml_is_contiguous(dst) || !ggml_cuda_is_aligned(dst, alignof(float)) ||
            dst->ne[0] != nr || dst->ne[2] != tokens || dst->ne[3] != 1) {
        return false;
    }
    const float * x_scale_ptr = nullptr;
    if (x_scale != nullptr) {
        if (x_scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(x_scale) ||
                ggml_nelements(x_scale) != experts || !ggml_cuda_is_aligned(x_scale, alignof(float))) {
            return false;
        }
        x_scale_ptr = static_cast<const float *>(x_scale->data);
    }

    const int64_t nblocks = int64_t(ntiles) * (nr / rows);
    const int64_t waves   = (nblocks + dev.nsm - 1) / dev.nsm;
    if (100 * nblocks < 90 * waves * dev.nsm) {
        return false;
    }

    auto kernel = cols == 32 ? nvfp4_experts<32> : cols == 64 ? nvfp4_experts<64> : nvfp4_experts<128>;
    if (!(cols == 32 ? prepare<32>(ctx.device, smem) : cols == 64 ? prepare<64>(ctx.device, smem) : prepare<128>(ctx.device, smem))) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    const int64_t inputs = tokens * channels;
    ggml_cuda_pool_alloc<block_fp4_mmq> packed(ctx.pool(), inputs * (k / QK_FP4_MMQ));
    ggml_cuda_pool_alloc<float> y_scale(ctx.pool(), inputs);
    const bool use_aligned_float8 = ggml_cuda_is_aligned(x, 32);
    quantize_mmq_fp4_cuda(x->data, x->type, nullptr, packed.get(), y_scale.ptr, GGML_TYPE_NVFP4,
                          use_aligned_float8, k, k, 0, 0, k, inputs, 1, 1, stream);
    CUDA_CHECK(cudaGetLastError());

    ggml_cuda_launch_mm_ids_helper(
        (const int32_t *) ids->data, src, out, tiles, experts, tokens, slots, channels, cols,
        ids->nb[1] / sizeof(int32_t), channels, false, dst->data, dst->ne[0], dst->ne[0], dst->ne[0] * slots, dst->type, stream);
    CUDA_CHECK(cudaGetLastError());

    const dim3 grid(nr / rows, ntiles);
    kernel<<<grid, threads, smem, stream>>>(
        (const char *) w->data, packed.get(), y_scale.ptr, x_scale_ptr, src, out, tiles,
        (float *) dst->data, int(nr), int(inputs), int(slots * tokens), int(experts), int(k / QK_FP4_MMQ));
    CUDA_CHECK(cudaGetLastError());
    return true;
}

} // namespace ggml_cuda_nvfp4_experts
