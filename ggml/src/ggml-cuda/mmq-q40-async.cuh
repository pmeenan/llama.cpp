#pragma once

// Dense async cp.async INT8 MMA kernel for Q4_0 and Q4_1 (BK_X = 256, 3 Y stages).
// Adapted from llmpalooza/llmp commit 25810e61a:
//   src/kernels/ggml/q4k_q80_int8_mma.cu
//   src/kernels/ggml/q4k_q80_int8_mma_common.cuh
// Copyright (c) 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT

#include "common.cuh"
#include "cp-async.cuh"
#include "mmq.cuh"
#include "mmq-k-async.cuh"

#include <climits>
#include <cstdint>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

namespace mmq_q40_async {

#if defined(AMPERE_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE)
static __device__ __forceinline__ void cp_async_16_zero(void * smem_ptr, const void * gmem_ptr) {
    const uint32_t addr = ggml_cuda_cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" :: "r"(addr), "l"(gmem_ptr) : "memory");
}

static __device__ __forceinline__ void mma_s8_s8_s32(int32_t (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0), "r"(0), "r"(0), "r"(0));
}
#endif

template <ggml_type kType, int kBM, int kBN, int kNumThreads, int kWarpsM, int kWarpsN>
static __global__ __launch_bounds__(kNumThreads, 1) void mul_mat_q4_legacy_async(
        const char * GGML_CUDA_RESTRICT x,
        const int * GGML_CUDA_RESTRICT y,
        float * GGML_CUDA_RESTRICT dst,
        const int nrows_x,
        const int ncols_dst,
        const int x_stages_per_row,
        const int64_t stride_row_x,
        const int64_t stride_channel_x,
        const int64_t stride_sample_x,
        const int64_t ncols_y,
        const int64_t stride_channel_y,
        const int64_t stride_sample_y,
        const int64_t stride_col_dst,
        const int64_t stride_channel_dst,
        const int64_t stride_sample_dst,
        const int nchannels_y,
        const int channel_ratio,
        const int sample_ratio,
        const int m_tiles,
        const int n_tiles) {
#if defined(AMPERE_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE)
    static_assert(kType == GGML_TYPE_Q4_0 || kType == GGML_TYPE_Q4_1);
    constexpr int kBlockBytes = kType == GGML_TYPE_Q4_0 ? sizeof(block_q4_0) : sizeof(block_q4_1);
    constexpr int kRowXBytes = 8 * kBlockBytes;
    constexpr int kRowXU4 = kRowXBytes / 16;
    constexpr int kRowXU32 = kRowXBytes / 4;
    constexpr int kColYBytes = sizeof(block_q8_1_mmq);
    constexpr int kColYU4 = kColYBytes / 16;
    constexpr int kColYU32 = kColYBytes / 4;
    constexpr bool kHasMinTerm = kType == GGML_TYPE_Q4_1;
    constexpr int kStagesX = 2;
    constexpr int kWarpM = kBM / kWarpsM;
    constexpr int kWarpN = kBN / kWarpsN;
    constexpr int kMTiles = kWarpM / 16;
    constexpr int kNTiles = kWarpN / 8;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    constexpr size_t kStageXBytes = size_t(kBM) * kRowXBytes;
    constexpr size_t kStageYBytes = size_t(kBN) * kColYBytes;
    uint8_t * const smem_x_base = smem_raw;
    uint8_t * const smem_y_base = smem_x_base + kStagesX * kStageXBytes;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id / kWarpsN;
    const int warp_n = warp_id % kWarpsN;

    constexpr int kGroupN = 8;
    const int linear = blockIdx.x;
    const int group_size = m_tiles * kGroupN;
    const int group_idx = linear / group_size;
    const int first_n = group_idx * kGroupN;
    const int width_n = min(kGroupN, n_tiles - first_n);
    const int in_group = linear - group_idx * group_size;
    const int nt = first_n + (in_group % width_n);
    const int it = in_group / width_n;

    const int col_low = nt * kBN;
    const int col_diff = min(kBN, ncols_dst - col_low);
    if (col_diff <= 0) {
        return;
    }
    const int plane = blockIdx.y;
    const int ch_y = plane % nchannels_y;
    const int sp_y = plane / nchannels_y;
    const int ch_x = ch_y / channel_ratio;
    const int sp_x = sp_y / sample_ratio;

    const int64_t base_block_x = int64_t(sp_x) * stride_sample_x + int64_t(ch_x) * stride_channel_x + int64_t(it) * kBM * stride_row_x;
    const int * const y_plane = y + int64_t(sp_y) * stride_sample_y + int64_t(ch_y) * stride_channel_y;
    float * const dst_plane = dst + int64_t(sp_y) * stride_sample_dst + int64_t(ch_y) * stride_channel_dst;

    const int row_base_global = it * kBM;
    const int valid_rows = min(kBM, nrows_x - row_base_global);

    constexpr int kTotalXU4 = kBM * kRowXU4;
    auto issue_x = [&](int x_stage, int x_buf) {
        uint4 * const sx_u4 = reinterpret_cast<uint4 *>(smem_x_base + size_t(x_buf) * kStageXBytes);
#pragma unroll
        for (int idx = tid; idx < kTotalXU4; idx += kNumThreads) {
            const int r = idx / kRowXU4;
            const int v = idx % kRowXU4;
            if (r < valid_rows) {
                const int64_t blk = base_block_x + int64_t(r) * stride_row_x + int64_t(x_stage) * 8;
                const uint4 * gx_u4 = reinterpret_cast<const uint4 *>(x + blk * kBlockBytes);
                cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared(&sx_u4[idx]), &gx_u4[v]);
            } else {
                cp_async_16_zero(&sx_u4[idx], x);
            }
        }
    };

    auto issue_y = [&](int y_stage, int y_buf) {
        uint4 * const sy_u4 = reinterpret_cast<uint4 *>(smem_y_base + size_t(y_buf) * kStageYBytes);
        const uint4 * const gy_u4 = reinterpret_cast<const uint4 *>(y_plane) + (int64_t(y_stage) * ncols_y + col_low) * kColYU4;
        constexpr int kTotalYU4 = kBN * kColYU4;
#pragma unroll
        for (int idx = tid; idx < kTotalYU4; idx += kNumThreads) {
            const int c = idx / kColYU4;
            if (c < col_diff) {
                cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared(&sy_u4[idx]), &gy_u4[idx]);
            } else {
                cp_async_16_zero(&sy_u4[idx], gy_u4);
            }
        }
    };

    float acc[kMTiles][kNTiles][4] = {};
    const int g = lane >> 2;
    const int l = lane & 3;
    const int warp_row0 = warp_m * kWarpM;
    const int warp_col0 = warp_n * kWarpN;

    auto compute_half = [&](const uint32_t * sx_u32, const uint32_t * sy_u32, int half_idx) {
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            const int b = half_idx * 4 + kb;
            uint32_t a0[kMTiles], a1[kMTiles], a2[kMTiles], a3[kMTiles];
            float2 dm0_f[kMTiles], dm8_f[kMTiles];
#pragma unroll
            for (int m = 0; m < kMTiles; ++m) {
                const int r0 = warp_row0 + m * 16 + g;
                const int r8 = r0 + 8;
                const uint32_t * row0 = sx_u32 + size_t(r0) * kRowXU32;
                const uint32_t * row8 = sx_u32 + size_t(r8) * kRowXU32;
                if constexpr (kType == GGML_TYPE_Q4_0) {
                    const uint32_t off = uint32_t(b * sizeof(block_q4_0));
                    const uint8_t * row0_b = reinterpret_cast<const uint8_t *>(row0);
                    const uint8_t * row8_b = reinterpret_cast<const uint8_t *>(row8);
                    dm0_f[m] = make_float2(__half2float(*reinterpret_cast<const half *>(row0_b + off)), 0.0f);
                    dm8_f[m] = make_float2(__half2float(*reinterpret_cast<const half *>(row8_b + off)), 0.0f);
                    const uint32_t qs_off = off + 2u + uint32_t(l * 4);
                    const uint32_t w = qs_off >> 2;
                    const uint32_t q0 = (kb & 1) == 0 ? __funnelshift_r(row0[w], row0[w + 1], 16u) : row0[w];
                    const uint32_t q8 = (kb & 1) == 0 ? __funnelshift_r(row8[w], row8[w + 1], 16u) : row8[w];
                    a0[m] = __vsub4(q0 & 0x0f0f0f0fu, 0x08080808u);
                    a1[m] = __vsub4(q8 & 0x0f0f0f0fu, 0x08080808u);
                    a2[m] = __vsub4((q0 >> 4) & 0x0f0f0f0fu, 0x08080808u);
                    a3[m] = __vsub4((q8 >> 4) & 0x0f0f0f0fu, 0x08080808u);
                } else {
                    const uint32_t u = uint32_t(b * 5);
                    dm0_f[m] = __half22float2(*reinterpret_cast<const half2 *>(&row0[u]));
                    dm8_f[m] = __half22float2(*reinterpret_cast<const half2 *>(&row8[u]));
                    const uint32_t q0 = row0[u + 1u + uint32_t(l)];
                    const uint32_t q8 = row8[u + 1u + uint32_t(l)];
                    a0[m] = q0 & 0x0f0f0f0fu;
                    a1[m] = q8 & 0x0f0f0f0fu;
                    a2[m] = (q0 >> 4) & 0x0f0f0f0fu;
                    a3[m] = (q8 >> 4) & 0x0f0f0f0fu;
                }
            }
            const uint32_t y_qs_off = 4u + uint32_t(kb * 8 + l);
#pragma unroll
            for (int n = 0; n < kNTiles; ++n) {
                const int col_b = warp_col0 + n * 8 + g;
                const uint32_t * col_b_u32 = sy_u32 + size_t(col_b) * kColYU32;
                const uint32_t b0 = col_b_u32[y_qs_off];
                const uint32_t b1 = col_b_u32[y_qs_off + 4u];
                const int c0 = warp_col0 + n * 8 + l * 2;
                int32_t c[kMTiles][4];
#pragma unroll
                for (int m = 0; m < kMTiles; ++m) {
                    mma_s8_s8_s32(c[m], a0[m], a1[m], a2[m], a3[m], b0, b1);
                }
                if constexpr (kHasMinTerm) {
                    const float2 y_ds0 = __half22float2(*reinterpret_cast<const half2 *>(&sy_u32[c0 * kColYU32 + kb]));
                    const float2 y_ds1 = __half22float2(*reinterpret_cast<const half2 *>(&sy_u32[(c0 + 1) * kColYU32 + kb]));
#pragma unroll
                    for (int m = 0; m < kMTiles; ++m) {
                        acc[m][n][0] = fmaf(float(c[m][0]), dm0_f[m].x * y_ds0.x, fmaf(dm0_f[m].y, y_ds0.y, acc[m][n][0]));
                        acc[m][n][1] = fmaf(float(c[m][1]), dm0_f[m].x * y_ds1.x, fmaf(dm0_f[m].y, y_ds1.y, acc[m][n][1]));
                        acc[m][n][2] = fmaf(float(c[m][2]), dm8_f[m].x * y_ds0.x, fmaf(dm8_f[m].y, y_ds0.y, acc[m][n][2]));
                        acc[m][n][3] = fmaf(float(c[m][3]), dm8_f[m].x * y_ds1.x, fmaf(dm8_f[m].y, y_ds1.y, acc[m][n][3]));
                    }
                } else {
                    const float dB0 = __half2float(*reinterpret_cast<const __half *>(&sy_u32[c0 * kColYU32 + kb]));
                    const float dB1 = __half2float(*reinterpret_cast<const __half *>(&sy_u32[(c0 + 1) * kColYU32 + kb]));
#pragma unroll
                    for (int m = 0; m < kMTiles; ++m) {
                        acc[m][n][0] = fmaf(float(c[m][0]), dm0_f[m].x * dB0, acc[m][n][0]);
                        acc[m][n][1] = fmaf(float(c[m][1]), dm0_f[m].x * dB1, acc[m][n][1]);
                        acc[m][n][2] = fmaf(float(c[m][2]), dm8_f[m].x * dB0, acc[m][n][2]);
                        acc[m][n][3] = fmaf(float(c[m][3]), dm8_f[m].x * dB1, acc[m][n][3]);
                    }
                }
            }
        }
    };

    issue_x(0, 0);
    issue_y(0, 0);
    cp_async_commit_group();
    issue_y(1, 1);
    cp_async_commit_group();

    int y_buf0 = 0, y_buf1 = 1, y_buf2 = 2;
    for (int x_stage = 0; x_stage < x_stages_per_row; ++x_stage) {
        const int x_buf = x_stage & 1;
        const bool has_next_x = (x_stage + 1) < x_stages_per_row;
        cp_async_wait_group<1>();
        __syncthreads();
        const uint32_t * const sx = reinterpret_cast<const uint32_t *>(smem_x_base + size_t(x_buf) * kStageXBytes);
        const uint32_t * const sy0 = reinterpret_cast<const uint32_t *>(smem_y_base + size_t(y_buf0) * kStageYBytes);
        compute_half(sx, sy0, 0);
        if (has_next_x) {
            issue_x(x_stage + 1, x_buf ^ 1);
            issue_y((x_stage + 1) * 2, y_buf2);
            cp_async_commit_group();
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();
        const uint32_t * const sy1 = reinterpret_cast<const uint32_t *>(smem_y_base + size_t(y_buf1) * kStageYBytes);
        compute_half(sx, sy1, 1);
        if (has_next_x) {
            issue_y((x_stage + 1) * 2 + 1, y_buf0);
            cp_async_commit_group();
        }
        const int old0 = y_buf0;
        y_buf0 = y_buf2;
        y_buf2 = y_buf1;
        y_buf1 = old0;
    }

#pragma unroll
    for (int n = 0; n < kNTiles; ++n) {
        const int c0 = warp_col0 + n * 8 + l * 2;
        const int c1 = c0 + 1;
        const bool ok0 = c0 < col_diff;
        const bool ok1 = c1 < col_diff;
        float * const col0_dst = dst_plane + int64_t(col_low + c0) * stride_col_dst;
        float * const col1_dst = dst_plane + int64_t(col_low + c1) * stride_col_dst;
#pragma unroll
        for (int m = 0; m < kMTiles; ++m) {
            const int r0 = warp_row0 + m * 16 + g;
            const int r8 = r0 + 8;
            const bool vr0 = r0 < valid_rows;
            const bool vr8 = r8 < valid_rows;
            if (ok0 && vr0) col0_dst[row_base_global + r0] = acc[m][n][0];
            if (ok1 && vr0) col1_dst[row_base_global + r0] = acc[m][n][1];
            if (ok0 && vr8) col0_dst[row_base_global + r8] = acc[m][n][2];
            if (ok1 && vr8) col1_dst[row_base_global + r8] = acc[m][n][3];
        }
    }
#else
    GGML_UNUSED_VARS(x, y, dst, nrows_x, ncols_dst, x_stages_per_row, stride_row_x, stride_channel_x, stride_sample_x,
        ncols_y, stride_channel_y, stride_sample_y, stride_col_dst, stride_channel_dst, stride_sample_dst,
        nchannels_y, channel_ratio, sample_ratio, m_tiles, n_tiles);
    NO_DEVICE_CODE;
#endif
}

template <ggml_type kType>
static bool try_launch(const mmq_args & args, cudaStream_t stream) {
    static_assert(kType == GGML_TYPE_Q4_0 || kType == GGML_TYPE_Q4_1);
    static_assert(QK4_0 == QK4_1);
    constexpr int kBM = 128;
    constexpr int kBN = 128;
    constexpr int kRowXBytes = 8 * (kType == GGML_TYPE_Q4_0 ? sizeof(block_q4_0) : sizeof(block_q4_1));
    constexpr size_t kSmem = 2 * size_t(kBM) * kRowXBytes + 3 * size_t(kBN) * sizeof(block_q8_1_mmq);

    const int dev = ggml_cuda_get_device();
    const auto & info = ggml_cuda_info().devices[dev];
    // Discrete GPUs regress with 1 block/SM here; keep this path on IGPU.
    if (info.type != GGML_BACKEND_DEVICE_TYPE_IGPU || !ampere_mma_available(info.cc) || !cp_async_available(info.cc) || info.smpbo < kSmem) {
        return false;
    }
    // Gate at >= 512 cols to avoid wave-efficiency loss on smaller batches.
    if (args.ncols_dst < 512 || !mmq_k_async::common_async_ok(args, /*allow_ids=*/false, /*allow_glu=*/false, QK4_0)) {
        return false;
    }
    const int64_t bbytes = kType == GGML_TYPE_Q4_0 ? int64_t(sizeof(block_q4_0)) : int64_t(sizeof(block_q4_1));
    if (((args.stride_row_x * bbytes) & 15ll) != 0 ||
            (args.nchannels_x > 1 && ((args.stride_channel_x * bbytes) & 15ll) != 0) ||
            (args.nsamples_x > 1 && ((args.stride_sample_x * bbytes) & 15ll) != 0) ||
            (args.stride_channel_y & 3) != 0 || (args.stride_sample_y & 3) != 0) {
        return false;
    }
    const int m_tiles = int((args.nrows_x + kBM - 1) / kBM);
    const int n_tiles = int((args.ncols_dst + kBN - 1) / kBN);
    const int64_t gx = int64_t(m_tiles) * n_tiles;
    if (gx <= 0 || gx > INT_MAX) {
        return false;
    }
    const int64_t planes = args.nchannels_y * args.nsamples_y;

    auto kernel = mul_mat_q4_legacy_async<kType, kBM, kBN, 256, 2, 4>;
    CUDA_SET_SHARED_MEMORY_LIMIT(kernel, kSmem);

    const dim3 grid(unsigned(gx), unsigned(planes), 1);
    kernel<<<grid, 256, kSmem, stream>>>(
        args.x, args.y, (float *) args.dst, int(args.nrows_x), int(args.ncols_dst), int(args.ncols_x / QK_K),
        args.stride_row_x, args.stride_channel_x, args.stride_sample_x,
        args.ncols_y, args.stride_channel_y, args.stride_sample_y,
        args.nrows_dst, args.stride_channel_dst, args.stride_sample_dst,
        int(args.nchannels_y), int(args.nchannels_y / args.nchannels_x), int(args.nsamples_y / args.nsamples_x),
        m_tiles, n_tiles);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

} // namespace mmq_q40_async
#endif
