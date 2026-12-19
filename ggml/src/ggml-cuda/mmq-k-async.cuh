#pragma once

// Async cp.async INT8 MMA kernels for Q4_K (routed), Q5_K, and Q6_K.
// Adapted from llmpalooza/llmp commit 25810e61a:
//   src/kernels/ggml/q4k_q80_int8_mma_common.cuh
//   src/kernels/ggml/q4k_q80_int8_mma.cu
//   src/kernels/ggml/q5k_q6k_int8_mma.cu
// Copyright (c) 2026 llmpalooza contributors
// Copyright (c) 2023-2026 The ggml authors (unpack_q4k_scales layout)
// SPDX-License-Identifier: MIT

#include "common.cuh"
#include "cp-async.cuh"
#include "mmq.cuh"
#include "unary.cuh"

#include <cstddef>
#include <cstdint>
#include <climits>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

namespace mmq_k_async {

static constexpr int kQ4KBlockBytes = sizeof(block_q4_K);
static constexpr int kQ5KBlockBytes = sizeof(block_q5_K);
static constexpr int kQ6KBlockBytes = sizeof(block_q6_K);
static constexpr int kColYBytes     = sizeof(block_q8_1_mmq);

static_assert(kQ4KBlockBytes == 144);
static_assert(kQ5KBlockBytes == 176);
static_assert(kQ6KBlockBytes == 210);
static_assert(kColYBytes     == 144);

static constexpr int kColYU4  = kColYBytes / 16;
static constexpr int kColYU32 = kColYBytes / 4;
static constexpr int kQ4KU4   = kQ4KBlockBytes / 16;
static constexpr int kQ4KU32  = kQ4KBlockBytes / 4;
static constexpr int kQ5KU4   = kQ5KBlockBytes / 16;
static constexpr int kQ5KU32  = kQ5KBlockBytes / 4;

template <int kBM, int kBN, bool kIds, bool kGlu>
static __host__ __device__ constexpr size_t ids_offset_of(size_t main_smem_no_ids) {
    constexpr int kOutRows = kGlu ? (kBM / 2) : kBM;
    constexpr size_t kEpilogueSmem = kGlu
        ? (2 * static_cast<size_t>(kBN) * (kOutRows + 4) * sizeof(float))
        : 0;
    const size_t base = main_smem_no_ids > kEpilogueSmem ? main_smem_no_ids : kEpilogueSmem;
    return (base + 15U) & ~size_t{15U};
}

template <int kBM, int kBN, bool kIds, bool kGlu>
static __host__ __device__ constexpr size_t total_smem_of(size_t main_smem_no_ids) {
    return ids_offset_of<kBM, kBN, kIds, kGlu>(main_smem_no_ids) +
           (kIds ? static_cast<size_t>(kBN) * sizeof(int32_t) : 0);
}

#if defined(AMPERE_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE)

static __device__ __forceinline__ void cp_async_16_zero(void * smem_ptr, const void * gmem_ptr, int src_bytes) {
    const uint32_t smem_addr = ggml_cuda_cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" : : "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes) : "memory");
}

static __device__ __forceinline__ void mma_s8_k32_zero(
        int32_t d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    const int32_t zero = 0;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(zero));
}

static __device__ __forceinline__ void mma_s8_k16_zero(
        int32_t d[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    const int32_t zero = 0;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %7, %7, %7};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0), "r"(zero));
}

static __device__ __forceinline__ uint32_t load_unaligned_u32(const uint32_t * row_u32, uint32_t byte_off) {
    const uint32_t w = byte_off >> 2;
    const uint32_t bit_shift = (byte_off & 3U) << 3;
    const uint32_t lo = row_u32[w];
    const uint32_t hi = row_u32[w + 1];
    return __funnelshift_r(lo, hi, bit_shift);
}

static __device__ __forceinline__ uint32_t unpack_q4k_scales(uint32_t s0, uint32_t s1, uint32_t s2, int ksc) {
    if (ksc == 0) {
        return s0 & 0x3F3F3F3FU;
    }
    if (ksc == 1) {
        return (s2 & 0x0F0F0F0FU) | ((s0 >> 2) & 0x30303030U);
    }
    if (ksc == 2) {
        return s1 & 0x3F3F3F3FU;
    }
    return ((s2 >> 4) & 0x0F0F0F0FU) | ((s1 >> 2) & 0x30303030U);
}

// Pack two 6-bit values into FP16 mantissas around 1024.0h (spacing 1.0).
static __device__ __forceinline__ half2 unpack_scale_min_half2(uint32_t sc, uint32_t mn, int kb) {
    const half2 k_magic = __float2half2_rn(1024.0f);
    const uint32_t magic_bits = *reinterpret_cast<const uint32_t *>(&k_magic);
    const uint32_t shift = static_cast<uint32_t>(kb * 8);
    const uint32_t lo = (sc >> shift) & 0xFFU;
    const uint32_t hi = (mn >> shift) & 0xFFU;
    const uint32_t packed = magic_bits | lo | (hi << 16);
    return __hsub2(*reinterpret_cast<const half2 *>(&packed), k_magic);
}

template <int kBM, int kBN, int kNumThreads, int kWarpsM, int kWarpsN, int kMTiles, int kNTiles,
          bool kIds, bool kGlu>
static __device__ __forceinline__ void write_epilogue(
        const float acc[kMTiles][kNTiles][4], uint8_t * smem_raw, const int32_t * ids_dst_s,
        float * GGML_CUDA_RESTRICT dst_plane, ggml_glu_op glu_op, float glu_limit,
        int row_base_global, int valid_rows, int col_low, int col_diff,
        int64_t stride_col_dst, int tid, int lane, int warp_m, int warp_n) {
    constexpr int kWarpM = kBM / kWarpsM;
    constexpr int kWarpN = kBN / kWarpsN;
    const int g = lane >> 2;
    const int l = lane & 3;
    const int warp_row0 = warp_m * kWarpM;
    const int warp_col0 = warp_n * kWarpN;

    if constexpr (!kGlu) {
#pragma unroll
        for (int n = 0; n < kNTiles; ++n) {
            const int j0 = warp_col0 + n * 8 + l * 2;
            const int j1 = j0 + 1;
            const int64_t out_col0 = kIds ? (j0 < col_diff ? ids_dst_s[j0] : 0) : (col_low + j0);
            const int64_t out_col1 = kIds ? (j1 < col_diff ? ids_dst_s[j1] : 0) : (col_low + j1);
#pragma unroll
            for (int m = 0; m < kMTiles; ++m) {
                const int r0 = warp_row0 + m * 16 + g;
                const int r8 = r0 + 8;
                const int gr0 = row_base_global + r0;
                const int gr8 = row_base_global + r8;
                if (j0 < col_diff) {
                    if (r0 < valid_rows) {
                        dst_plane[out_col0 * stride_col_dst + gr0] = acc[m][n][0];
                    }
                    if (r8 < valid_rows) {
                        dst_plane[out_col0 * stride_col_dst + gr8] = acc[m][n][2];
                    }
                }
                if (j1 < col_diff) {
                    if (r0 < valid_rows) {
                        dst_plane[out_col1 * stride_col_dst + gr0] = acc[m][n][1];
                    }
                    if (r8 < valid_rows) {
                        dst_plane[out_col1 * stride_col_dst + gr8] = acc[m][n][3];
                    }
                }
            }
        }
    } else {
        constexpr int kOutRows = kBM / 2;
        constexpr int kStageLd = kOutRows + 4;
        float * const stage_up   = reinterpret_cast<float *>(smem_raw);
        float * const stage_gate = stage_up + static_cast<size_t>(kBN) * kStageLd;

        __syncthreads();
#pragma unroll
        for (int n = 0; n < kNTiles; ++n) {
            const int j0 = warp_col0 + n * 8 + l * 2;
            const int j1 = j0 + 1;
#pragma unroll
            for (int m = 0; m < kMTiles; ++m) {
                const int r0 = warp_row0 + m * 16 + g;
                const int r8 = r0 + 8;
                float * const dst_buf0 = (r0 < kOutRows) ? stage_up : stage_gate;
                const int lr0 = r0 & (kOutRows - 1);
                float * const dst_buf8 = (r8 < kOutRows) ? stage_up : stage_gate;
                const int lr8 = r8 & (kOutRows - 1);
                if (j0 < col_diff) {
                    dst_buf0[j0 * kStageLd + lr0] = acc[m][n][0];
                    dst_buf8[j0 * kStageLd + lr8] = acc[m][n][2];
                }
                if (j1 < col_diff) {
                    dst_buf0[j1 * kStageLd + lr0] = acc[m][n][1];
                    dst_buf8[j1 * kStageLd + lr8] = acc[m][n][3];
                }
            }
        }
        __syncthreads();

        constexpr int kTotalOut = kBN * kOutRows;
#pragma unroll
        for (int idx = tid; idx < kTotalOut; idx += kNumThreads) {
            const int j = idx / kOutRows;
            const int r = idx % kOutRows;
            if (j < col_diff && r < valid_rows) {
                const float up_v = stage_up[j * kStageLd + r];
                const float gt_v = stage_gate[j * kStageLd + r];
                const int64_t out_col = kIds ? ids_dst_s[j] : (col_low + j);
                dst_plane[out_col * stride_col_dst + row_base_global + r] =
                    ggml_cuda_op_glu_single(glu_op, gt_v, up_v, glu_limit);
            }
        }
    }
}

#endif // defined(AMPERE_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE)

// ---------------------------------------------------------------------------
// Q4_K async INT8 MMA kernel (used for routed MoE kIds = true).
// ---------------------------------------------------------------------------
template <int kBM, int kBN, int kNumThreads, int kWarpsM, int kWarpsN, int kStagesY,
          int kMinBlocks, bool kIds, bool kGlu>
static __launch_bounds__(kNumThreads, kMinBlocks) __global__
void q4_K_int8_mma_kernel(const mmq_args args, int m_tiles, int n_tiles) {
#if defined(AMPERE_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE)
    constexpr int kOutRows = kGlu ? (kBM / 2) : kBM;
    constexpr int kStagesX = 2;
    static_assert(kWarpsM * kWarpsN == kNumThreads / 32);
    constexpr int kWarpM  = kBM / kWarpsM;
    constexpr int kWarpN  = kBN / kWarpsN;
    constexpr int kMTiles = kWarpM / 16;
    constexpr int kNTiles = kWarpN / 8;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    constexpr size_t kStageXBytes = static_cast<size_t>(kBM) * kQ4KBlockBytes;
    constexpr size_t kStageYBytes = static_cast<size_t>(kBN) * kColYBytes;
    constexpr size_t kIdsOff = ids_offset_of<kBM, kBN, kIds, kGlu>(kStagesX * kStageXBytes + kStagesY * kStageYBytes);
    uint8_t * const smem_x_base = smem_raw;
    uint8_t * const smem_y_base = smem_x_base + kStagesX * kStageXBytes;
    int32_t * const ids_dst_s   = kIds ? reinterpret_cast<int32_t *>(smem_raw + kIdsOff) : nullptr;

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane   = tid & 31;
    const int warp_m = warp_id / kWarpsN;
    const int warp_n = warp_id % kWarpsN;

    int it = 0;
    int col_low = 0;
    int col_diff = 0;
    int64_t base_block_x = 0;
    const int * y_plane = args.y;
    float * dst_plane   = reinterpret_cast<float *>(args.dst);
    const char * x_gate = static_cast<const char *>(args.fusion.gate);

    if constexpr (kIds) {
        const ggml_cuda_mm_id_tile_spec tile = args.tile_spec[blockIdx.y];
        if (tile.expert < 0 || tile.expert >= args.nchannels_x ||
                tile.col_low < 0 || tile.col_low >= tile.col_high ||
                tile.col_high > args.ncols_y || tile.col_high - tile.col_low > kBN) {
            return;
        }
        col_low  = tile.col_low;
        col_diff = tile.col_high - tile.col_low;
        if (tid < kBN) {
            ids_dst_s[tid] = tid < col_diff ? args.ids_dst[col_low + tid] : 0;
        }
        it = static_cast<int>(blockIdx.x);
        base_block_x = static_cast<int64_t>(tile.expert) * args.stride_channel_x +
                       static_cast<int64_t>(it * kOutRows) * args.stride_row_x;
    } else {
        constexpr int kGroupN = 8;
        const int linear     = static_cast<int>(blockIdx.x);
        const int group_size = m_tiles * kGroupN;
        const int group_idx  = linear / group_size;
        const int first_n    = group_idx * kGroupN;
        const int width_n    = min(kGroupN, n_tiles - first_n);
        const int in_group   = linear - group_idx * group_size;
        const int nt         = first_n + (in_group % width_n);
        it = in_group / width_n;

        col_low  = nt * kBN;
        col_diff = min(kBN, static_cast<int>(args.ncols_dst) - col_low);
        if (col_diff <= 0) {
            return;
        }
        const int channel_ratio = static_cast<int>(args.nchannels_y / args.nchannels_x);
        const int sample_ratio  = static_cast<int>(args.nsamples_y / args.nsamples_x);
        const int plane = static_cast<int>(blockIdx.y);
        const int ch_y  = plane % static_cast<int>(args.nchannels_y);
        const int sp_y  = plane / static_cast<int>(args.nchannels_y);
        base_block_x = static_cast<int64_t>(sp_y / sample_ratio) * args.stride_sample_x +
                       static_cast<int64_t>(ch_y / channel_ratio) * args.stride_channel_x +
                       static_cast<int64_t>(it * kOutRows) * args.stride_row_x;
        y_plane   = args.y + static_cast<int64_t>(sp_y) * args.stride_sample_y +
                    static_cast<int64_t>(ch_y) * args.stride_channel_y;
        dst_plane = reinterpret_cast<float *>(args.dst) +
                    static_cast<int64_t>(sp_y) * args.stride_sample_dst +
                    static_cast<int64_t>(ch_y) * args.stride_channel_dst;
    }

    const int blocks_per_row  = static_cast<int>(args.ncols_x / QK_K);
    const int row_base_global = it * kOutRows;
    const int valid_rows      = min(kOutRows, static_cast<int>(args.nrows_x) - row_base_global);

    constexpr int kTotalXU4 = kBM * kQ4KU4;
    auto issue_x = [&](int x_stage, int x_buf) {
        uint4 * const sx_u4 = reinterpret_cast<uint4 *>(smem_x_base + static_cast<size_t>(x_buf) * kStageXBytes);
#pragma unroll
        for (int idx = tid; idx < kTotalXU4; idx += kNumThreads) {
            const int r = idx / kQ4KU4;
            const int v = idx % kQ4KU4;
            const int local_r = kGlu ? (r & (kOutRows - 1)) : r;
            if (local_r < valid_rows) {
                const char * src_ptr = (kGlu && r >= kOutRows) ? x_gate : args.x;
                const int64_t blk = base_block_x + static_cast<int64_t>(local_r) * args.stride_row_x + x_stage;
                const uint4 * gx_u4 = reinterpret_cast<const uint4 *>(src_ptr + blk * kQ4KBlockBytes);
                cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared(&sx_u4[idx]), &gx_u4[v]);
            } else {
                cp_async_16_zero(&sx_u4[idx], args.x, 0);
            }
        }
    };

    constexpr int kTotalYU4 = kBN * kColYU4;
    auto issue_y = [&](int y_stage, int y_buf) {
        uint4 * const sy_u4 = reinterpret_cast<uint4 *>(smem_y_base + static_cast<size_t>(y_buf) * kStageYBytes);
        const uint4 * const gy_u4 = reinterpret_cast<const uint4 *>(y_plane) +
            (static_cast<int64_t>(y_stage) * args.ncols_y + col_low) * kColYU4;
#pragma unroll
        for (int idx = tid; idx < kTotalYU4; idx += kNumThreads) {
            const int c = idx / kColYU4;
            if (c < col_diff) {
                cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared(&sy_u4[idx]), &gy_u4[idx]);
            } else {
                cp_async_16_zero(&sy_u4[idx], gy_u4, 0);
            }
        }
    };

    float acc[kMTiles][kNTiles][4] = {};
    const int g = lane >> 2;
    const int l = lane & 3;
    const int warp_row0 = warp_m * kWarpM;
    const int warp_col0 = warp_n * kWarpN;

    auto compute_half = [&](const uint32_t * sx_u32, const uint32_t * sy_u32, int half) {
        half2 dm0_h[kMTiles], dm8_h[kMTiles];
        uint32_t sc0[kMTiles], mn0[kMTiles], sc8[kMTiles], mn8[kMTiles];
#pragma unroll
        for (int m = 0; m < kMTiles; ++m) {
            const int r0 = warp_row0 + m * 16 + g;
            const int r8 = r0 + 8;
            const uint32_t * row0 = sx_u32 + static_cast<size_t>(r0) * kQ4KU32;
            const uint32_t * row8 = sx_u32 + static_cast<size_t>(r8) * kQ4KU32;
            dm0_h[m] = __hmul2(*reinterpret_cast<const half2 *>(&row0[0]), make_half2(1.0f, -1.0f));
            dm8_h[m] = __hmul2(*reinterpret_cast<const half2 *>(&row8[0]), make_half2(1.0f, -1.0f));
            sc0[m] = unpack_q4k_scales(row0[1], row0[2], row0[3], half);
            mn0[m] = unpack_q4k_scales(row0[1], row0[2], row0[3], half + 2);
            sc8[m] = unpack_q4k_scales(row8[1], row8[2], row8[3], half);
            mn8[m] = unpack_q4k_scales(row8[1], row8[2], row8[3], half + 2);
        }

#pragma unroll
        for (int p_local = 0; p_local < 2; ++p_local) {
            const int p = half * 2 + p_local;
            const uint32_t qs_off = 4U + static_cast<uint32_t>(p * 8 + l);
            uint32_t q0_lo[kMTiles], q0_hi[kMTiles], q8_lo[kMTiles], q8_hi[kMTiles];
#pragma unroll
            for (int m = 0; m < kMTiles; ++m) {
                const int r0 = warp_row0 + m * 16 + g;
                const int r8 = r0 + 8;
                const uint32_t * row0 = sx_u32 + static_cast<size_t>(r0) * kQ4KU32;
                const uint32_t * row8 = sx_u32 + static_cast<size_t>(r8) * kQ4KU32;
                q0_lo[m] = row0[qs_off];
                q0_hi[m] = row0[qs_off + 4U];
                q8_lo[m] = row8[qs_off];
                q8_hi[m] = row8[qs_off + 4U];
            }

#pragma unroll
            for (int nib = 0; nib < 2; ++nib) {
                const int kb = p_local * 2 + nib;
                uint32_t a0[kMTiles], a1[kMTiles], a2[kMTiles], a3[kMTiles];
                float2 dm0_f[kMTiles], dm8_f[kMTiles];
#pragma unroll
                for (int m = 0; m < kMTiles; ++m) {
                    if (nib == 0) {
                        a0[m] = q0_lo[m] & 0x0F0F0F0FU;
                        a1[m] = q8_lo[m] & 0x0F0F0F0FU;
                        a2[m] = q0_hi[m] & 0x0F0F0F0FU;
                        a3[m] = q8_hi[m] & 0x0F0F0F0FU;
                    } else {
                        a0[m] = (q0_lo[m] >> 4) & 0x0F0F0F0FU;
                        a1[m] = (q8_lo[m] >> 4) & 0x0F0F0F0FU;
                        a2[m] = (q0_hi[m] >> 4) & 0x0F0F0F0FU;
                        a3[m] = (q8_hi[m] >> 4) & 0x0F0F0F0FU;
                    }
                    dm0_f[m] = __half22float2(__hmul2(dm0_h[m], unpack_scale_min_half2(sc0[m], mn0[m], kb)));
                    dm8_f[m] = __half22float2(__hmul2(dm8_h[m], unpack_scale_min_half2(sc8[m], mn8[m], kb)));
                }

                const uint32_t y_qs_off = 4U + static_cast<uint32_t>(kb * 8 + l);
#pragma unroll
                for (int n = 0; n < kNTiles; ++n) {
                    const int col_b = warp_col0 + n * 8 + g;
                    const uint32_t * col_b_u32 = sy_u32 + static_cast<size_t>(col_b) * kColYU32;
                    const uint32_t b0 = col_b_u32[y_qs_off];
                    const uint32_t b1 = col_b_u32[y_qs_off + 4U];
                    const int c0 = warp_col0 + n * 8 + l * 2;
                    const float2 y_ds0 = __half22float2(*reinterpret_cast<const half2 *>(&sy_u32[c0 * kColYU32 + kb]));
                    const float2 y_ds1 = __half22float2(*reinterpret_cast<const half2 *>(&sy_u32[(c0 + 1) * kColYU32 + kb]));

                    int32_t c[kMTiles][4];
#pragma unroll
                    for (int m = 0; m < kMTiles; ++m) {
                        mma_s8_k32_zero(c[m], a0[m], a1[m], a2[m], a3[m], b0, b1);
                    }
#pragma unroll
                    for (int m = 0; m < kMTiles; ++m) {
                        acc[m][n][0] = fmaf(static_cast<float>(c[m][0]), dm0_f[m].x * y_ds0.x, fmaf(dm0_f[m].y, y_ds0.y, acc[m][n][0]));
                        acc[m][n][1] = fmaf(static_cast<float>(c[m][1]), dm0_f[m].x * y_ds1.x, fmaf(dm0_f[m].y, y_ds1.y, acc[m][n][1]));
                        acc[m][n][2] = fmaf(static_cast<float>(c[m][2]), dm8_f[m].x * y_ds0.x, fmaf(dm8_f[m].y, y_ds0.y, acc[m][n][2]));
                        acc[m][n][3] = fmaf(static_cast<float>(c[m][3]), dm8_f[m].x * y_ds1.x, fmaf(dm8_f[m].y, y_ds1.y, acc[m][n][3]));
                    }
                }
            }
        }
    };

    if constexpr (kStagesY == 3) {
        issue_x(0, 0);
        issue_y(0, 0);
        cp_async_commit_group();
        issue_y(1, 1);
        cp_async_commit_group();

        int y_buf0 = 0, y_buf1 = 1, y_buf2 = 2;
        for (int x_stage = 0; x_stage < blocks_per_row; ++x_stage) {
            const int x_buf = x_stage & 1;
            const bool has_next_x = (x_stage + 1) < blocks_per_row;

            cp_async_wait_group<1>();
            __syncthreads();

            const uint32_t * const sx  = reinterpret_cast<const uint32_t *>(smem_x_base + static_cast<size_t>(x_buf) * kStageXBytes);
            const uint32_t * const sy0 = reinterpret_cast<const uint32_t *>(smem_y_base + static_cast<size_t>(y_buf0) * kStageYBytes);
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

            const uint32_t * const sy1 = reinterpret_cast<const uint32_t *>(smem_y_base + static_cast<size_t>(y_buf1) * kStageYBytes);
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
    } else {
        issue_x(0, 0);
        issue_y(0, 0);
        cp_async_commit_group();

        for (int x_stage = 0; x_stage < blocks_per_row; ++x_stage) {
            const int x_buf = x_stage & 1;
            const bool has_next_x = (x_stage + 1) < blocks_per_row;

            issue_y(x_stage * 2 + 1, 1);
            cp_async_commit_group();
            cp_async_wait_group<1>();
            __syncthreads();

            const uint32_t * const sx  = reinterpret_cast<const uint32_t *>(smem_x_base + static_cast<size_t>(x_buf) * kStageXBytes);
            const uint32_t * const sy0 = reinterpret_cast<const uint32_t *>(smem_y_base);
            compute_half(sx, sy0, 0);

            __syncthreads();
            if (has_next_x) {
                issue_x(x_stage + 1, x_buf ^ 1);
                issue_y((x_stage + 1) * 2, 0);
                cp_async_commit_group();
                cp_async_wait_group<1>();
            } else {
                cp_async_wait_group<0>();
            }
            __syncthreads();

            const uint32_t * const sy1 = reinterpret_cast<const uint32_t *>(smem_y_base + kStageYBytes);
            compute_half(sx, sy1, 1);
            __syncthreads();
        }
    }

    write_epilogue<kBM, kBN, kNumThreads, kWarpsM, kWarpsN, kMTiles, kNTiles, kIds, kGlu>(
        acc, smem_raw, ids_dst_s, dst_plane, args.fusion.glu_op, args.fusion.glu_limit,
        row_base_global, valid_rows, col_low, col_diff, args.nrows_dst, tid, lane, warp_m, warp_n);
#else
    GGML_UNUSED_VARS(args, m_tiles, n_tiles);
    NO_DEVICE_CODE;
#endif
}

// ---------------------------------------------------------------------------
// Q5_K async INT8 MMA kernel (dense and routed).
// ---------------------------------------------------------------------------
template <int kBM, int kBN, int kNumThreads, int kWarpsM, int kWarpsN, int kStagesY,
          int kMinBlocks, bool kIds, bool kGlu>
static __launch_bounds__(kNumThreads, kMinBlocks) __global__
void q5_K_int8_mma_kernel(const mmq_args args, int m_tiles, int n_tiles) {
#if defined(AMPERE_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE)
    constexpr int kOutRows = kGlu ? (kBM / 2) : kBM;
    constexpr int kStagesX = 2;
    static_assert(kWarpsM * kWarpsN == kNumThreads / 32);
    constexpr int kWarpM  = kBM / kWarpsM;
    constexpr int kWarpN  = kBN / kWarpsN;
    constexpr int kMTiles = kWarpM / 16;
    constexpr int kNTiles = kWarpN / 8;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    constexpr size_t kStageXBytes = static_cast<size_t>(kBM) * kQ5KBlockBytes;
    constexpr size_t kStageYBytes = static_cast<size_t>(kBN) * kColYBytes;
    constexpr size_t kIdsOff = ids_offset_of<kBM, kBN, kIds, kGlu>(kStagesX * kStageXBytes + kStagesY * kStageYBytes);
    uint8_t * const smem_x_base = smem_raw;
    uint8_t * const smem_y_base = smem_x_base + kStagesX * kStageXBytes;
    int32_t * const ids_dst_s   = kIds ? reinterpret_cast<int32_t *>(smem_raw + kIdsOff) : nullptr;

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane   = tid & 31;
    const int warp_m = warp_id / kWarpsN;
    const int warp_n = warp_id % kWarpsN;

    int it = 0;
    int col_low = 0;
    int col_diff = 0;
    int64_t base_block_x = 0;
    const int * y_plane = args.y;
    float * dst_plane   = reinterpret_cast<float *>(args.dst);
    const char * x_gate = static_cast<const char *>(args.fusion.gate);

    if constexpr (kIds) {
        const ggml_cuda_mm_id_tile_spec tile = args.tile_spec[blockIdx.y];
        if (tile.expert < 0 || tile.expert >= args.nchannels_x ||
                tile.col_low < 0 || tile.col_low >= tile.col_high ||
                tile.col_high > args.ncols_y || tile.col_high - tile.col_low > kBN) {
            return;
        }
        col_low  = tile.col_low;
        col_diff = tile.col_high - tile.col_low;
        if (tid < kBN) {
            ids_dst_s[tid] = tid < col_diff ? args.ids_dst[col_low + tid] : 0;
        }
        it = static_cast<int>(blockIdx.x);
        base_block_x = static_cast<int64_t>(tile.expert) * args.stride_channel_x +
                       static_cast<int64_t>(it * kOutRows) * args.stride_row_x;
    } else {
        constexpr int kGroupN = 8;
        const int linear     = static_cast<int>(blockIdx.x);
        const int group_size = m_tiles * kGroupN;
        const int group_idx  = linear / group_size;
        const int first_n    = group_idx * kGroupN;
        const int width_n    = min(kGroupN, n_tiles - first_n);
        const int in_group   = linear - group_idx * group_size;
        const int nt         = first_n + (in_group % width_n);
        it = in_group / width_n;

        col_low  = nt * kBN;
        col_diff = min(kBN, static_cast<int>(args.ncols_dst) - col_low);
        if (col_diff <= 0) {
            return;
        }
        const int channel_ratio = static_cast<int>(args.nchannels_y / args.nchannels_x);
        const int sample_ratio  = static_cast<int>(args.nsamples_y / args.nsamples_x);
        const int plane = static_cast<int>(blockIdx.y);
        const int ch_y  = plane % static_cast<int>(args.nchannels_y);
        const int sp_y  = plane / static_cast<int>(args.nchannels_y);
        base_block_x = static_cast<int64_t>(sp_y / sample_ratio) * args.stride_sample_x +
                       static_cast<int64_t>(ch_y / channel_ratio) * args.stride_channel_x +
                       static_cast<int64_t>(it * kOutRows) * args.stride_row_x;
        y_plane   = args.y + static_cast<int64_t>(sp_y) * args.stride_sample_y +
                    static_cast<int64_t>(ch_y) * args.stride_channel_y;
        dst_plane = reinterpret_cast<float *>(args.dst) +
                    static_cast<int64_t>(sp_y) * args.stride_sample_dst +
                    static_cast<int64_t>(ch_y) * args.stride_channel_dst;
    }

    const int blocks_per_row  = static_cast<int>(args.ncols_x / QK_K);
    const int row_base_global = it * kOutRows;
    const int valid_rows      = min(kOutRows, static_cast<int>(args.nrows_x) - row_base_global);

    constexpr int kTotalXU4 = kBM * kQ5KU4;
    auto issue_x = [&](int x_stage, int x_buf) {
        uint4 * const sx_u4 = reinterpret_cast<uint4 *>(smem_x_base + static_cast<size_t>(x_buf) * kStageXBytes);
#pragma unroll
        for (int idx = tid; idx < kTotalXU4; idx += kNumThreads) {
            const int r = idx / kQ5KU4;
            const int v = idx % kQ5KU4;
            const int local_r = kGlu ? (r & (kOutRows - 1)) : r;
            if (local_r < valid_rows) {
                const char * src_ptr = (kGlu && r >= kOutRows) ? x_gate : args.x;
                const int64_t blk = base_block_x + static_cast<int64_t>(local_r) * args.stride_row_x + x_stage;
                const uint4 * gx_u4 = reinterpret_cast<const uint4 *>(src_ptr + blk * kQ5KBlockBytes);
                cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared(&sx_u4[idx]), &gx_u4[v]);
            } else {
                cp_async_16_zero(&sx_u4[idx], args.x, 0);
            }
        }
    };

    constexpr int kTotalYU4 = kBN * kColYU4;
    auto issue_y = [&](int y_stage, int y_buf) {
        uint4 * const sy_u4 = reinterpret_cast<uint4 *>(smem_y_base + static_cast<size_t>(y_buf) * kStageYBytes);
        const uint4 * const gy_u4 = reinterpret_cast<const uint4 *>(y_plane) +
            (static_cast<int64_t>(y_stage) * args.ncols_y + col_low) * kColYU4;
#pragma unroll
        for (int idx = tid; idx < kTotalYU4; idx += kNumThreads) {
            const int c = idx / kColYU4;
            if (c < col_diff) {
                cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared(&sy_u4[idx]), &gy_u4[idx]);
            } else {
                cp_async_16_zero(&sy_u4[idx], gy_u4, 0);
            }
        }
    };

    float acc[kMTiles][kNTiles][4] = {};
    const int g = lane >> 2;
    const int l = lane & 3;
    const int warp_row0 = warp_m * kWarpM;
    const int warp_col0 = warp_n * kWarpN;

    auto compute_half = [&](const uint32_t * sx_u32, const uint32_t * sy_u32, int half) {
        half2 dm0_h[kMTiles], dm8_h[kMTiles];
        uint32_t sc0[kMTiles], mn0[kMTiles], sc8[kMTiles], mn8[kMTiles];
        uint32_t qh0_lo[kMTiles], qh0_hi[kMTiles], qh8_lo[kMTiles], qh8_hi[kMTiles];
#pragma unroll
        for (int m = 0; m < kMTiles; ++m) {
            const int r0 = warp_row0 + m * 16 + g;
            const int r8 = r0 + 8;
            const uint32_t * row0 = sx_u32 + static_cast<size_t>(r0) * kQ5KU32;
            const uint32_t * row8 = sx_u32 + static_cast<size_t>(r8) * kQ5KU32;
            dm0_h[m] = __hmul2(*reinterpret_cast<const half2 *>(&row0[0]), make_half2(1.0f, -1.0f));
            dm8_h[m] = __hmul2(*reinterpret_cast<const half2 *>(&row8[0]), make_half2(1.0f, -1.0f));
            sc0[m] = unpack_q4k_scales(row0[1], row0[2], row0[3], half);
            mn0[m] = unpack_q4k_scales(row0[1], row0[2], row0[3], half + 2);
            sc8[m] = unpack_q4k_scales(row8[1], row8[2], row8[3], half);
            mn8[m] = unpack_q4k_scales(row8[1], row8[2], row8[3], half + 2);
            qh0_lo[m] = row0[4U + static_cast<uint32_t>(l)];
            qh0_hi[m] = row0[8U + static_cast<uint32_t>(l)];
            qh8_lo[m] = row8[4U + static_cast<uint32_t>(l)];
            qh8_hi[m] = row8[8U + static_cast<uint32_t>(l)];
        }

#pragma unroll
        for (int p_local = 0; p_local < 2; ++p_local) {
            const int p = half * 2 + p_local;
            const uint32_t qs_off = 12U + static_cast<uint32_t>(p * 8 + l);
            uint32_t q0_lo[kMTiles], q0_hi[kMTiles], q8_lo[kMTiles], q8_hi[kMTiles];
#pragma unroll
            for (int m = 0; m < kMTiles; ++m) {
                const int r0 = warp_row0 + m * 16 + g;
                const int r8 = r0 + 8;
                const uint32_t * row0 = sx_u32 + static_cast<size_t>(r0) * kQ5KU32;
                const uint32_t * row8 = sx_u32 + static_cast<size_t>(r8) * kQ5KU32;
                q0_lo[m] = row0[qs_off];
                q0_hi[m] = row0[qs_off + 4U];
                q8_lo[m] = row8[qs_off];
                q8_hi[m] = row8[qs_off + 4U];
            }

#pragma unroll
            for (int nib = 0; nib < 2; ++nib) {
                const int kb = p_local * 2 + nib;
                const int qh_shift = p * 2 + nib;
                uint32_t a0[kMTiles], a1[kMTiles], a2[kMTiles], a3[kMTiles];
                float2 dm0_f[kMTiles], dm8_f[kMTiles];
#pragma unroll
                for (int m = 0; m < kMTiles; ++m) {
                    const uint32_t h0_lo = ((qh0_lo[m] >> qh_shift) << 4) & 0x10101010U;
                    const uint32_t h8_lo = ((qh8_lo[m] >> qh_shift) << 4) & 0x10101010U;
                    const uint32_t h0_hi = ((qh0_hi[m] >> qh_shift) << 4) & 0x10101010U;
                    const uint32_t h8_hi = ((qh8_hi[m] >> qh_shift) << 4) & 0x10101010U;
                    if (nib == 0) {
                        a0[m] = (q0_lo[m] & 0x0F0F0F0FU) | h0_lo;
                        a1[m] = (q8_lo[m] & 0x0F0F0F0FU) | h8_lo;
                        a2[m] = (q0_hi[m] & 0x0F0F0F0FU) | h0_hi;
                        a3[m] = (q8_hi[m] & 0x0F0F0F0FU) | h8_hi;
                    } else {
                        a0[m] = ((q0_lo[m] >> 4) & 0x0F0F0F0FU) | h0_lo;
                        a1[m] = ((q8_lo[m] >> 4) & 0x0F0F0F0FU) | h8_lo;
                        a2[m] = ((q0_hi[m] >> 4) & 0x0F0F0F0FU) | h0_hi;
                        a3[m] = ((q8_hi[m] >> 4) & 0x0F0F0F0FU) | h8_hi;
                    }
                    dm0_f[m] = __half22float2(__hmul2(dm0_h[m], unpack_scale_min_half2(sc0[m], mn0[m], kb)));
                    dm8_f[m] = __half22float2(__hmul2(dm8_h[m], unpack_scale_min_half2(sc8[m], mn8[m], kb)));
                }

                const uint32_t y_qs_off = 4U + static_cast<uint32_t>(kb * 8 + l);
#pragma unroll
                for (int n = 0; n < kNTiles; ++n) {
                    const int col_b = warp_col0 + n * 8 + g;
                    const uint32_t * col_b_u32 = sy_u32 + static_cast<size_t>(col_b) * kColYU32;
                    const uint32_t b0 = col_b_u32[y_qs_off];
                    const uint32_t b1 = col_b_u32[y_qs_off + 4U];
                    const int c0 = warp_col0 + n * 8 + l * 2;
                    const float2 y_ds0 = __half22float2(*reinterpret_cast<const half2 *>(&sy_u32[c0 * kColYU32 + kb]));
                    const float2 y_ds1 = __half22float2(*reinterpret_cast<const half2 *>(&sy_u32[(c0 + 1) * kColYU32 + kb]));

                    int32_t c[kMTiles][4];
#pragma unroll
                    for (int m = 0; m < kMTiles; ++m) {
                        mma_s8_k32_zero(c[m], a0[m], a1[m], a2[m], a3[m], b0, b1);
                    }
#pragma unroll
                    for (int m = 0; m < kMTiles; ++m) {
                        acc[m][n][0] = fmaf(static_cast<float>(c[m][0]), dm0_f[m].x * y_ds0.x, fmaf(dm0_f[m].y, y_ds0.y, acc[m][n][0]));
                        acc[m][n][1] = fmaf(static_cast<float>(c[m][1]), dm0_f[m].x * y_ds1.x, fmaf(dm0_f[m].y, y_ds1.y, acc[m][n][1]));
                        acc[m][n][2] = fmaf(static_cast<float>(c[m][2]), dm8_f[m].x * y_ds0.x, fmaf(dm8_f[m].y, y_ds0.y, acc[m][n][2]));
                        acc[m][n][3] = fmaf(static_cast<float>(c[m][3]), dm8_f[m].x * y_ds1.x, fmaf(dm8_f[m].y, y_ds1.y, acc[m][n][3]));
                    }
                }
            }
        }
    };

    if constexpr (kStagesY == 3) {
        issue_x(0, 0);
        issue_y(0, 0);
        cp_async_commit_group();
        issue_y(1, 1);
        cp_async_commit_group();

        int y_buf0 = 0, y_buf1 = 1, y_buf2 = 2;
        for (int x_stage = 0; x_stage < blocks_per_row; ++x_stage) {
            const int x_buf = x_stage & 1;
            const bool has_next_x = (x_stage + 1) < blocks_per_row;

            cp_async_wait_group<1>();
            __syncthreads();

            const uint32_t * const sx  = reinterpret_cast<const uint32_t *>(smem_x_base + static_cast<size_t>(x_buf) * kStageXBytes);
            const uint32_t * const sy0 = reinterpret_cast<const uint32_t *>(smem_y_base + static_cast<size_t>(y_buf0) * kStageYBytes);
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

            const uint32_t * const sy1 = reinterpret_cast<const uint32_t *>(smem_y_base + static_cast<size_t>(y_buf1) * kStageYBytes);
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
    } else {
        issue_x(0, 0);
        issue_y(0, 0);
        cp_async_commit_group();

        for (int x_stage = 0; x_stage < blocks_per_row; ++x_stage) {
            const int x_buf = x_stage & 1;
            const bool has_next_x = (x_stage + 1) < blocks_per_row;

            issue_y(x_stage * 2 + 1, 1);
            cp_async_commit_group();
            cp_async_wait_group<1>();
            __syncthreads();

            const uint32_t * const sx  = reinterpret_cast<const uint32_t *>(smem_x_base + static_cast<size_t>(x_buf) * kStageXBytes);
            const uint32_t * const sy0 = reinterpret_cast<const uint32_t *>(smem_y_base);
            compute_half(sx, sy0, 0);

            __syncthreads();
            if (has_next_x) {
                issue_x(x_stage + 1, x_buf ^ 1);
                issue_y((x_stage + 1) * 2, 0);
                cp_async_commit_group();
                cp_async_wait_group<1>();
            } else {
                cp_async_wait_group<0>();
            }
            __syncthreads();

            const uint32_t * const sy1 = reinterpret_cast<const uint32_t *>(smem_y_base + kStageYBytes);
            compute_half(sx, sy1, 1);
            __syncthreads();
        }
    }

    write_epilogue<kBM, kBN, kNumThreads, kWarpsM, kWarpsN, kMTiles, kNTiles, kIds, kGlu>(
        acc, smem_raw, ids_dst_s, dst_plane, args.fusion.glu_op, args.fusion.glu_limit,
        row_base_global, valid_rows, col_low, col_diff, args.nrows_dst, tid, lane, warp_m, warp_n);
#else
    GGML_UNUSED_VARS(args, m_tiles, n_tiles);
    NO_DEVICE_CODE;
#endif
}

// ---------------------------------------------------------------------------
// Q6_K async INT8 MMA kernel (dense and routed).
// Hoists d, scales, qh, ql, and dB; uses funnel-shifted 32-bit SMEM loads.
// ---------------------------------------------------------------------------
template <int kBM, int kBN, int kNumThreads, int kWarpsM, int kWarpsN, int kStagesY,
          int kRowXBytes, int kMinBlocks, bool kIds, bool kGlu>
static __launch_bounds__(kNumThreads, kMinBlocks) __global__
void q6_K_int8_mma_kernel(const mmq_args args, int64_t total_x_bytes, int m_tiles, int n_tiles) {
#if defined(AMPERE_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE)
    constexpr int kOutRows = kGlu ? (kBM / 2) : kBM;
    constexpr int kStagesX = 2;
    constexpr int kActiveXU4 = 14; // shift (0..14) + 210 <= 224 = 14 x 16 B
    static_assert(kWarpsM * kWarpsN == kNumThreads / 32);
    static_assert(kRowXBytes >= 224 && (kRowXBytes & 15) == 0);
    constexpr int kWarpM  = kBM / kWarpsM;
    constexpr int kWarpN  = kBN / kWarpsN;
    constexpr int kMTiles = kWarpM / 16;
    constexpr int kNTiles = kWarpN / 8;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    constexpr size_t kStageXBytes = static_cast<size_t>(kBM) * kRowXBytes;
    constexpr size_t kStageYBytes = static_cast<size_t>(kBN) * kColYBytes;
    constexpr size_t kIdsOff = ids_offset_of<kBM, kBN, kIds, kGlu>(kStagesX * kStageXBytes + kStagesY * kStageYBytes);
    uint8_t * const smem_x_base = smem_raw;
    uint8_t * const smem_y_base = smem_x_base + kStagesX * kStageXBytes;
    int32_t * const ids_dst_s   = kIds ? reinterpret_cast<int32_t *>(smem_raw + kIdsOff) : nullptr;

    const int tid    = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane   = tid & 31;
    const int warp_m = warp_id / kWarpsN;
    const int warp_n = warp_id % kWarpsN;

    int it = 0;
    int col_low = 0;
    int col_diff = 0;
    int64_t base_block_x = 0;
    const int * y_plane = args.y;
    float * dst_plane   = reinterpret_cast<float *>(args.dst);
    const char * x_gate = static_cast<const char *>(args.fusion.gate);

    if constexpr (kIds) {
        const ggml_cuda_mm_id_tile_spec tile = args.tile_spec[blockIdx.y];
        if (tile.expert < 0 || tile.expert >= args.nchannels_x ||
                tile.col_low < 0 || tile.col_low >= tile.col_high ||
                tile.col_high > args.ncols_y || tile.col_high - tile.col_low > kBN) {
            return;
        }
        col_low  = tile.col_low;
        col_diff = tile.col_high - tile.col_low;
        if (tid < kBN) {
            ids_dst_s[tid] = tid < col_diff ? args.ids_dst[col_low + tid] : 0;
        }
        it = static_cast<int>(blockIdx.x);
        base_block_x = static_cast<int64_t>(tile.expert) * args.stride_channel_x +
                       static_cast<int64_t>(it * kOutRows) * args.stride_row_x;
    } else {
        constexpr int kGroupN = 8;
        const int linear     = static_cast<int>(blockIdx.x);
        const int group_size = m_tiles * kGroupN;
        const int group_idx  = linear / group_size;
        const int first_n    = group_idx * kGroupN;
        const int width_n    = min(kGroupN, n_tiles - first_n);
        const int in_group   = linear - group_idx * group_size;
        const int nt         = first_n + (in_group % width_n);
        it = in_group / width_n;

        col_low  = nt * kBN;
        col_diff = min(kBN, static_cast<int>(args.ncols_dst) - col_low);
        if (col_diff <= 0) {
            return;
        }
        const int channel_ratio = static_cast<int>(args.nchannels_y / args.nchannels_x);
        const int sample_ratio  = static_cast<int>(args.nsamples_y / args.nsamples_x);
        const int plane = static_cast<int>(blockIdx.y);
        const int ch_y  = plane % static_cast<int>(args.nchannels_y);
        const int sp_y  = plane / static_cast<int>(args.nchannels_y);
        base_block_x = static_cast<int64_t>(sp_y / sample_ratio) * args.stride_sample_x +
                       static_cast<int64_t>(ch_y / channel_ratio) * args.stride_channel_x +
                       static_cast<int64_t>(it * kOutRows) * args.stride_row_x;
        y_plane   = args.y + static_cast<int64_t>(sp_y) * args.stride_sample_y +
                    static_cast<int64_t>(ch_y) * args.stride_channel_y;
        dst_plane = reinterpret_cast<float *>(args.dst) +
                    static_cast<int64_t>(sp_y) * args.stride_sample_dst +
                    static_cast<int64_t>(ch_y) * args.stride_channel_dst;
    }

    const int blocks_per_row  = static_cast<int>(args.ncols_x / QK_K);
    const int row_base_global = it * kOutRows;
    const int valid_rows      = min(kOutRows, static_cast<int>(args.nrows_x) - row_base_global);

    constexpr int kTotalXU4 = kBM * kActiveXU4;
    auto issue_x = [&](int x_stage, int x_buf) {
        uint8_t * const sx = smem_x_base + static_cast<size_t>(x_buf) * kStageXBytes;
#pragma unroll
        for (int idx = tid; idx < kTotalXU4; idx += kNumThreads) {
            const int r = idx / kActiveXU4;
            const int v = idx % kActiveXU4;
            const int local_r = kGlu ? (r & (kOutRows - 1)) : r;
            uint8_t * dst_s = sx + static_cast<size_t>(r) * kRowXBytes + static_cast<size_t>(v) * 16;
            if (local_r < valid_rows) {
                const char * src_ptr = (kGlu && r >= kOutRows) ? x_gate : args.x;
                const int64_t g_off  = (base_block_x + static_cast<int64_t>(local_r) * args.stride_row_x + x_stage) * kQ6KBlockBytes;
                const int64_t g_addr = (g_off & ~15LL) + static_cast<int64_t>(v) * 16LL;
                if (g_addr + 16LL <= total_x_bytes) {
                    cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared(dst_s), src_ptr + g_addr);
                } else if (g_addr < total_x_bytes) {
                    cp_async_16_zero(dst_s, src_ptr + g_addr, static_cast<int>(total_x_bytes - g_addr));
                } else {
                    cp_async_16_zero(dst_s, src_ptr, 0);
                }
            } else {
                cp_async_16_zero(dst_s, args.x, 0);
            }
        }
    };

    constexpr int kTotalYU4 = kBN * kColYU4;
    auto issue_y = [&](int y_stage, int y_buf) {
        uint4 * const sy_u4 = reinterpret_cast<uint4 *>(smem_y_base + static_cast<size_t>(y_buf) * kStageYBytes);
        const uint4 * const gy_u4 = reinterpret_cast<const uint4 *>(y_plane) +
            (static_cast<int64_t>(y_stage) * args.ncols_y + col_low) * kColYU4;
#pragma unroll
        for (int idx = tid; idx < kTotalYU4; idx += kNumThreads) {
            const int c = idx / kColYU4;
            if (c < col_diff) {
                cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared(&sy_u4[idx]), &gy_u4[idx]);
            } else {
                cp_async_16_zero(&sy_u4[idx], gy_u4, 0);
            }
        }
    };

    float acc[kMTiles][kNTiles][4] = {};
    const int g = lane >> 2;
    const int l = lane & 3;
    const int warp_row0 = warp_m * kWarpM;
    const int warp_col0 = warp_n * kWarpN;

    uint32_t row_off_mod16_0[kMTiles];
    uint32_t row_off_mod16_8[kMTiles];
#pragma unroll
    for (int m = 0; m < kMTiles; ++m) {
        const int r0  = warp_row0 + m * 16 + g;
        const int r8  = r0 + 8;
        const int lr0 = kGlu ? (r0 & (kOutRows - 1)) : r0;
        const int lr8 = kGlu ? (r8 & (kOutRows - 1)) : r8;
        row_off_mod16_0[m] = static_cast<uint32_t>(((base_block_x + static_cast<int64_t>(lr0) * args.stride_row_x) * kQ6KBlockBytes) & 15LL);
        row_off_mod16_8[m] = static_cast<uint32_t>(((base_block_x + static_cast<int64_t>(lr8) * args.stride_row_x) * kQ6KBlockBytes) & 15LL);
    }

    auto compute_half = [&](const uint8_t * sx, const uint32_t * sy_u32, int half, uint32_t stage_mod16) {
        float dA0[kMTiles], dA8[kMTiles];
        uint32_t sc0_lo4[kMTiles], sc0_hi4[kMTiles], sc8_lo4[kMTiles], sc8_hi4[kMTiles];
        uint32_t qh0_lo[kMTiles], qh0_hi[kMTiles], qh8_lo[kMTiles], qh8_hi[kMTiles];
        uint32_t sh0_arr[kMTiles], sh8_arr[kMTiles];
#pragma unroll
        for (int m = 0; m < kMTiles; ++m) {
            const int r0 = warp_row0 + m * 16 + g;
            const int r8 = r0 + 8;
            const uint32_t sh0 = (row_off_mod16_0[m] + stage_mod16) & 15U;
            const uint32_t sh8 = (row_off_mod16_8[m] + stage_mod16) & 15U;
            sh0_arr[m] = sh0;
            sh8_arr[m] = sh8;
            const uint8_t * row0_b = sx + static_cast<size_t>(r0) * kRowXBytes;
            const uint8_t * row8_b = sx + static_cast<size_t>(r8) * kRowXBytes;
            const uint32_t * row0_u32 = reinterpret_cast<const uint32_t *>(row0_b);
            const uint32_t * row8_u32 = reinterpret_cast<const uint32_t *>(row8_b);
            dA0[m] = __half2float(*reinterpret_cast<const __half *>(row0_b + sh0 + 208U));
            dA8[m] = __half2float(*reinterpret_cast<const __half *>(row8_b + sh8 + 208U));
            const uint32_t sc_base = 192U + static_cast<uint32_t>(half * 8);
            sc0_lo4[m] = load_unaligned_u32(row0_u32, sh0 + sc_base);
            sc0_hi4[m] = load_unaligned_u32(row0_u32, sh0 + sc_base + 4U);
            sc8_lo4[m] = load_unaligned_u32(row8_u32, sh8 + sc_base);
            sc8_hi4[m] = load_unaligned_u32(row8_u32, sh8 + sc_base + 4U);
            const uint32_t qh_base = 128U + static_cast<uint32_t>(half * 32 + l * 4);
            qh0_lo[m] = load_unaligned_u32(row0_u32, sh0 + qh_base);
            qh0_hi[m] = load_unaligned_u32(row0_u32, sh0 + qh_base + 16U);
            qh8_lo[m] = load_unaligned_u32(row8_u32, sh8 + qh_base);
            qh8_hi[m] = load_unaligned_u32(row8_u32, sh8 + qh_base + 16U);
        }

#pragma unroll
        for (int qchunk = 0; qchunk < 2; ++qchunk) {
            const uint32_t ql_base = static_cast<uint32_t>(half * 64 + qchunk * 32 + l * 4);
            uint32_t ql0_lo[kMTiles], ql0_hi[kMTiles], ql8_lo[kMTiles], ql8_hi[kMTiles];
#pragma unroll
            for (int m = 0; m < kMTiles; ++m) {
                const int r0 = warp_row0 + m * 16 + g;
                const int r8 = r0 + 8;
                const uint32_t * row0_u32 = reinterpret_cast<const uint32_t *>(sx + static_cast<size_t>(r0) * kRowXBytes);
                const uint32_t * row8_u32 = reinterpret_cast<const uint32_t *>(sx + static_cast<size_t>(r8) * kRowXBytes);
                ql0_lo[m] = load_unaligned_u32(row0_u32, sh0_arr[m] + ql_base);
                ql0_hi[m] = load_unaligned_u32(row0_u32, sh0_arr[m] + ql_base + 16U);
                ql8_lo[m] = load_unaligned_u32(row8_u32, sh8_arr[m] + ql_base);
                ql8_hi[m] = load_unaligned_u32(row8_u32, sh8_arr[m] + ql_base + 16U);
            }

#pragma unroll
            for (int nib = 0; nib < 2; ++nib) {
                const int kb = nib * 2 + qchunk;
                uint32_t a0_lo[kMTiles], a1_lo[kMTiles], a0_hi[kMTiles], a1_hi[kMTiles];
                int32_t s0_a[kMTiles], s0_b[kMTiles], s8_a[kMTiles], s8_b[kMTiles];
#pragma unroll
                for (int m = 0; m < kMTiles; ++m) {
                    uint32_t l0_lo, l8_lo, l0_hi, l8_hi;
                    uint32_t h0_lo, h8_lo, h0_hi, h8_hi;
                    if (nib == 0) {
                        l0_lo = ql0_lo[m] & 0x0F0F0F0FU;
                        l8_lo = ql8_lo[m] & 0x0F0F0F0FU;
                        l0_hi = ql0_hi[m] & 0x0F0F0F0FU;
                        l8_hi = ql8_hi[m] & 0x0F0F0F0FU;
                        if (qchunk == 0) {
                            h0_lo = (qh0_lo[m] << 4) & 0x30303030U;
                            h8_lo = (qh8_lo[m] << 4) & 0x30303030U;
                            h0_hi = (qh0_hi[m] << 4) & 0x30303030U;
                            h8_hi = (qh8_hi[m] << 4) & 0x30303030U;
                        } else {
                            h0_lo = ((qh0_lo[m] >> 2) << 4) & 0x30303030U;
                            h8_lo = ((qh8_lo[m] >> 2) << 4) & 0x30303030U;
                            h0_hi = ((qh0_hi[m] >> 2) << 4) & 0x30303030U;
                            h8_hi = ((qh8_hi[m] >> 2) << 4) & 0x30303030U;
                        }
                    } else {
                        l0_lo = (ql0_lo[m] >> 4) & 0x0F0F0F0FU;
                        l8_lo = (ql8_lo[m] >> 4) & 0x0F0F0F0FU;
                        l0_hi = (ql0_hi[m] >> 4) & 0x0F0F0F0FU;
                        l8_hi = (ql8_hi[m] >> 4) & 0x0F0F0F0FU;
                        if (qchunk == 0) {
                            h0_lo = qh0_lo[m] & 0x30303030U;
                            h8_lo = qh8_lo[m] & 0x30303030U;
                            h0_hi = qh0_hi[m] & 0x30303030U;
                            h8_hi = qh8_hi[m] & 0x30303030U;
                        } else {
                            h0_lo = (qh0_lo[m] >> 2) & 0x30303030U;
                            h8_lo = (qh8_lo[m] >> 2) & 0x30303030U;
                            h0_hi = (qh0_hi[m] >> 2) & 0x30303030U;
                            h8_hi = (qh8_hi[m] >> 2) & 0x30303030U;
                        }
                    }
                    a0_lo[m] = __vsub4(l0_lo | h0_lo, 0x20202020U);
                    a1_lo[m] = __vsub4(l8_lo | h8_lo, 0x20202020U);
                    a0_hi[m] = __vsub4(l0_hi | h0_hi, 0x20202020U);
                    a1_hi[m] = __vsub4(l8_hi | h8_hi, 0x20202020U);

                    const uint32_t sw0 = (nib == 0) ? sc0_lo4[m] : sc0_hi4[m];
                    const uint32_t sw8 = (nib == 0) ? sc8_lo4[m] : sc8_hi4[m];
                    const int sh_sc = qchunk * 16;
                    s0_a[m] = static_cast<int32_t>(static_cast<int8_t>((sw0 >> sh_sc) & 0xFFU));
                    s0_b[m] = static_cast<int32_t>(static_cast<int8_t>((sw0 >> (sh_sc + 8)) & 0xFFU));
                    s8_a[m] = static_cast<int32_t>(static_cast<int8_t>((sw8 >> sh_sc) & 0xFFU));
                    s8_b[m] = static_cast<int32_t>(static_cast<int8_t>((sw8 >> (sh_sc + 8)) & 0xFFU));
                }

                const uint32_t y_qs_off = 4U + static_cast<uint32_t>(kb * 8 + l);
#pragma unroll
                for (int n = 0; n < kNTiles; ++n) {
                    const int col_b = warp_col0 + n * 8 + g;
                    const uint32_t * col_b_u32 = sy_u32 + static_cast<size_t>(col_b) * kColYU32;
                    const uint32_t b0 = col_b_u32[y_qs_off];
                    const uint32_t b1 = col_b_u32[y_qs_off + 4U];

                    const int c0 = warp_col0 + n * 8 + l * 2;
                    const float dB0 = *reinterpret_cast<const float *>(&sy_u32[c0 * kColYU32 + kb]);
                    const float dB1 = *reinterpret_cast<const float *>(&sy_u32[(c0 + 1) * kColYU32 + kb]);

                    int32_t c_lo[kMTiles][4];
                    int32_t c_hi[kMTiles][4];
#pragma unroll
                    for (int m = 0; m < kMTiles; ++m) {
                        mma_s8_k16_zero(c_lo[m], a0_lo[m], a1_lo[m], b0);
                        mma_s8_k16_zero(c_hi[m], a0_hi[m], a1_hi[m], b1);
                    }
#pragma unroll
                    for (int m = 0; m < kMTiles; ++m) {
                        const int32_t sum0 = s0_a[m] * c_lo[m][0] + s0_b[m] * c_hi[m][0];
                        const int32_t sum1 = s0_a[m] * c_lo[m][1] + s0_b[m] * c_hi[m][1];
                        const int32_t sum2 = s8_a[m] * c_lo[m][2] + s8_b[m] * c_hi[m][2];
                        const int32_t sum3 = s8_a[m] * c_lo[m][3] + s8_b[m] * c_hi[m][3];
                        acc[m][n][0] = fmaf(static_cast<float>(sum0), dA0[m] * dB0, acc[m][n][0]);
                        acc[m][n][1] = fmaf(static_cast<float>(sum1), dA0[m] * dB1, acc[m][n][1]);
                        acc[m][n][2] = fmaf(static_cast<float>(sum2), dA8[m] * dB0, acc[m][n][2]);
                        acc[m][n][3] = fmaf(static_cast<float>(sum3), dA8[m] * dB1, acc[m][n][3]);
                    }
                }
            }
        }
    };

    if constexpr (kStagesY == 3) {
        issue_x(0, 0);
        issue_y(0, 0);
        cp_async_commit_group();
        issue_y(1, 1);
        cp_async_commit_group();

        int y_buf0 = 0, y_buf1 = 1, y_buf2 = 2;
        for (int x_stage = 0; x_stage < blocks_per_row; ++x_stage) {
            const int x_buf = x_stage & 1;
            const bool has_next_x = (x_stage + 1) < blocks_per_row;
            const uint32_t stage_mod16 = static_cast<uint32_t>((x_stage * kQ6KBlockBytes) & 15);

            cp_async_wait_group<1>();
            __syncthreads();

            const uint8_t * const sx  = smem_x_base + static_cast<size_t>(x_buf) * kStageXBytes;
            const uint32_t * const sy0 = reinterpret_cast<const uint32_t *>(smem_y_base + static_cast<size_t>(y_buf0) * kStageYBytes);
            compute_half(sx, sy0, 0, stage_mod16);

            if (has_next_x) {
                issue_x(x_stage + 1, x_buf ^ 1);
                issue_y((x_stage + 1) * 2, y_buf2);
                cp_async_commit_group();
                cp_async_wait_group<1>();
            } else {
                cp_async_wait_group<0>();
            }
            __syncthreads();

            const uint32_t * const sy1 = reinterpret_cast<const uint32_t *>(smem_y_base + static_cast<size_t>(y_buf1) * kStageYBytes);
            compute_half(sx, sy1, 1, stage_mod16);

            if (has_next_x) {
                issue_y((x_stage + 1) * 2 + 1, y_buf0);
                cp_async_commit_group();
            }

            const int old0 = y_buf0;
            y_buf0 = y_buf2;
            y_buf2 = y_buf1;
            y_buf1 = old0;
        }
    } else {
        issue_x(0, 0);
        issue_y(0, 0);
        cp_async_commit_group();

        for (int x_stage = 0; x_stage < blocks_per_row; ++x_stage) {
            const int x_buf = x_stage & 1;
            const bool has_next_x = (x_stage + 1) < blocks_per_row;
            const uint32_t stage_mod16 = static_cast<uint32_t>((x_stage * kQ6KBlockBytes) & 15);

            issue_y(x_stage * 2 + 1, 1);
            cp_async_commit_group();
            cp_async_wait_group<1>();
            __syncthreads();

            const uint8_t * const sx  = smem_x_base + static_cast<size_t>(x_buf) * kStageXBytes;
            const uint32_t * const sy0 = reinterpret_cast<const uint32_t *>(smem_y_base);
            compute_half(sx, sy0, 0, stage_mod16);

            __syncthreads();
            if (has_next_x) {
                issue_x(x_stage + 1, x_buf ^ 1);
                issue_y((x_stage + 1) * 2, 0);
                cp_async_commit_group();
                cp_async_wait_group<1>();
            } else {
                cp_async_wait_group<0>();
            }
            __syncthreads();

            const uint32_t * const sy1 = reinterpret_cast<const uint32_t *>(smem_y_base + kStageYBytes);
            compute_half(sx, sy1, 1, stage_mod16);
            __syncthreads();
        }
    }

    write_epilogue<kBM, kBN, kNumThreads, kWarpsM, kWarpsN, kMTiles, kNTiles, kIds, kGlu>(
        acc, smem_raw, ids_dst_s, dst_plane, args.fusion.glu_op, args.fusion.glu_limit,
        row_base_global, valid_rows, col_low, col_diff, args.nrows_dst, tid, lane, warp_m, warp_n);
#else
    GGML_UNUSED_VARS(args, total_x_bytes, m_tiles, n_tiles);
    NO_DEVICE_CODE;
#endif
}

static inline bool common_async_ok(const mmq_args & args, bool allow_ids, bool allow_glu, int row_qk = QK_K) {
    if (args.type_dst != GGML_TYPE_F32 || args.y_scale || args.q8_layout >= 0 ||
            args.fusion.x_bias || args.fusion.gate_bias || args.fusion.x_scale || args.fusion.gate_scale ||
            args.fusion.shared_up || args.fusion.shared_gate || args.fusion.shared_dst ||
            args.ncols_x <= 0 || args.ncols_x > INT_MAX || args.ncols_x % QK_K != 0 ||
            args.nrows_x <= 0 || args.nrows_x > INT_MAX || args.nrows_dst != args.nrows_x ||
            args.ncols_dst <= 0 || args.ncols_dst > INT_MAX || args.ncols_y != args.ncols_dst ||
            args.stride_row_x != args.ncols_x / row_qk ||
            args.nchannels_x <= 0 || args.nchannels_y <= 0 || args.nsamples_x <= 0 || args.nsamples_y <= 0 ||
            (uintptr_t(args.x) | uintptr_t(args.y) | uintptr_t(args.fusion.gate)) % sizeof(uint4) != 0 ||
            uintptr_t(args.dst) % alignof(float) != 0) {
        return false;
    }
    const bool has_ids  = args.ids_dst != nullptr;
    const bool has_tile = args.tile_spec != nullptr;
    if (has_ids != has_tile) {
        return false;
    }
    if (has_ids) {
        if (!allow_ids || args.nchannels_y != 1 || args.nsamples_x != 1 || args.nsamples_y != 1 ||
                args.ntj <= 0 || args.ntj > 65535) {
            return false;
        }
    } else {
        if (args.nchannels_y % args.nchannels_x != 0 || args.nsamples_y % args.nsamples_x != 0 ||
                args.nchannels_y > 65535 || args.nsamples_y > 65535 ||
                args.nchannels_y * args.nsamples_y > 65535) {
            return false;
        }
    }
    if (args.fusion.gate != nullptr && !allow_glu) {
        return false;
    }
    return true;
}

template <int kBM, int kBN, int kNumThreads, int kWarpsM, int kWarpsN, int kStagesY,
          int kMinBlocks, bool kIds, bool kGlu>
static bool launch_q4k(const mmq_args & args, cudaStream_t stream) {
    constexpr int kOutRows = kGlu ? (kBM / 2) : kBM;
    constexpr size_t kSmem = total_smem_of<kBM, kBN, kIds, kGlu>(
        2 * static_cast<size_t>(kBM) * kQ4KBlockBytes + kStagesY * static_cast<size_t>(kBN) * kColYBytes);
    const auto & dev = ggml_cuda_info().devices[ggml_cuda_get_device()];
    // Discrete GPUs regress with 1 block/SM here; keep this path on IGPU.
    if (dev.type != GGML_BACKEND_DEVICE_TYPE_IGPU || !ampere_mma_available(dev.cc) || !cp_async_available(dev.cc) || dev.smpbo < kSmem) {
        return false;
    }
    const int m_tiles = static_cast<int>((args.nrows_x + kOutRows - 1) / kOutRows);
    const int n_tiles = static_cast<int>((args.ncols_dst + kBN - 1) / kBN);
    const int64_t gx = kIds ? int64_t(m_tiles) : int64_t(m_tiles) * n_tiles;
    const int64_t gy = kIds ? args.ntj : args.nchannels_y * args.nsamples_y;
    if (gx <= 0 || gx > INT_MAX || gy <= 0 || gy > 65535) {
        return false;
    }
    auto kernel = q4_K_int8_mma_kernel<kBM, kBN, kNumThreads, kWarpsM, kWarpsN, kStagesY, kMinBlocks, kIds, kGlu>;
    if constexpr (kSmem > 48 * 1024) {
        CUDA_SET_SHARED_MEMORY_LIMIT(kernel, kSmem);
    }
    kernel<<<dim3(static_cast<unsigned>(gx), static_cast<unsigned>(gy)), kNumThreads, kSmem, stream>>>(args, m_tiles, n_tiles);
    return true;
}

template <bool kGlu>
static bool try_mmq_q4_K_routed_async(const mmq_args & args, cudaStream_t stream) {
    // J_best <= 64 regresses against generic MMQ; use only the 128x128 tile.
    if (!args.ids_dst || args.J_best <= 64 || args.J_best > 128 ||
            !common_async_ok(args, /*allow_ids=*/true, /*allow_glu=*/true)) {
        return false;
    }
    return launch_q4k<128, 128, 256, 2, 4, 3, 1, true, kGlu>(args, stream);
}

template <int kBM, int kBN, int kNumThreads, int kWarpsM, int kWarpsN, int kStagesY,
          int kMinBlocks, bool kIds, bool kGlu>
static bool launch_q5k(const mmq_args & args, cudaStream_t stream) {
    constexpr int kOutRows = kGlu ? (kBM / 2) : kBM;
    constexpr size_t kSmem = total_smem_of<kBM, kBN, kIds, kGlu>(
        2 * static_cast<size_t>(kBM) * kQ5KBlockBytes + kStagesY * static_cast<size_t>(kBN) * kColYBytes);
    const auto & dev = ggml_cuda_info().devices[ggml_cuda_get_device()];
    // Discrete GPUs regress with 1 block/SM here; keep this path on IGPU.
    if (dev.type != GGML_BACKEND_DEVICE_TYPE_IGPU || !ampere_mma_available(dev.cc) || !cp_async_available(dev.cc) || dev.smpbo < kSmem) {
        return false;
    }
    const int m_tiles = static_cast<int>((args.nrows_x + kOutRows - 1) / kOutRows);
    const int n_tiles = static_cast<int>((args.ncols_dst + kBN - 1) / kBN);
    const int64_t gx = kIds ? int64_t(m_tiles) : int64_t(m_tiles) * n_tiles;
    const int64_t gy = kIds ? args.ntj : args.nchannels_y * args.nsamples_y;
    if (gx <= 0 || gx > INT_MAX || gy <= 0 || gy > 65535) {
        return false;
    }
    auto kernel = q5_K_int8_mma_kernel<kBM, kBN, kNumThreads, kWarpsM, kWarpsN, kStagesY, kMinBlocks, kIds, kGlu>;
    if constexpr (kSmem > 48 * 1024) {
        CUDA_SET_SHARED_MEMORY_LIMIT(kernel, kSmem);
    }
    kernel<<<dim3(static_cast<unsigned>(gx), static_cast<unsigned>(gy)), kNumThreads, kSmem, stream>>>(args, m_tiles, n_tiles);
    return true;
}

template <bool kGlu>
static bool try_mmq_q5_K_async(const mmq_args & args, cudaStream_t stream) {
    if (!common_async_ok(args, /*allow_ids=*/true, /*allow_glu=*/true)) {
        return false;
    }
    if (!args.ids_dst) {
        if (args.J_best != 128) {
            return false;
        }
        return launch_q5k<128, 128, 256, 2, 4, 2, 1, false, kGlu>(args, stream);
    }
    if (args.J_best <= 64 || args.J_best > 128) {
        return false;
    }
    return launch_q5k<128, 128, 256, 2, 4, 2, 1, true, kGlu>(args, stream);
}

template <int kBM, int kBN, int kNumThreads, int kWarpsM, int kWarpsN, int kStagesY,
          int kRowXBytes, int kMinBlocks, bool kIds, bool kGlu>
static bool launch_q6k(const mmq_args & args, cudaStream_t stream) {
    constexpr int kOutRows = kGlu ? (kBM / 2) : kBM;
    constexpr size_t kSmem = total_smem_of<kBM, kBN, kIds, kGlu>(
        2 * static_cast<size_t>(kBM) * kRowXBytes + kStagesY * static_cast<size_t>(kBN) * kColYBytes);
    const auto & dev = ggml_cuda_info().devices[ggml_cuda_get_device()];
    // Discrete GPUs regress with 1 block/SM here; keep this path on IGPU.
    if (dev.type != GGML_BACKEND_DEVICE_TYPE_IGPU || !ampere_mma_available(dev.cc) || !cp_async_available(dev.cc) || dev.smpbo < kSmem) {
        return false;
    }
    const int64_t blocks_per_row = args.ncols_x / QK_K;
    const int64_t row_span  = (args.nrows_x - 1) * args.stride_row_x + blocks_per_row;
    const int64_t chan_span = args.nchannels_x > 1 ? (args.nchannels_x - 1) * args.stride_channel_x : 0;
    const int64_t samp_span = args.nsamples_x > 1 ? (args.nsamples_x - 1) * args.stride_sample_x : 0;
    const int64_t total_x_bytes = (samp_span + chan_span + row_span) * kQ6KBlockBytes;

    const int m_tiles = static_cast<int>((args.nrows_x + kOutRows - 1) / kOutRows);
    const int n_tiles = static_cast<int>((args.ncols_dst + kBN - 1) / kBN);
    const int64_t gx = kIds ? int64_t(m_tiles) : int64_t(m_tiles) * n_tiles;
    const int64_t gy = kIds ? args.ntj : args.nchannels_y * args.nsamples_y;
    if (gx <= 0 || gx > INT_MAX || gy <= 0 || gy > 65535) {
        return false;
    }
    auto kernel = q6_K_int8_mma_kernel<kBM, kBN, kNumThreads, kWarpsM, kWarpsN, kStagesY, kRowXBytes, kMinBlocks, kIds, kGlu>;
    if constexpr (kSmem > 48 * 1024) {
        CUDA_SET_SHARED_MEMORY_LIMIT(kernel, kSmem);
    }
    kernel<<<dim3(static_cast<unsigned>(gx), static_cast<unsigned>(gy)), kNumThreads, kSmem, stream>>>(args, total_x_bytes, m_tiles, n_tiles);
    return true;
}

template <bool kGlu>
static bool try_mmq_q6_K_async(const mmq_args & args, cudaStream_t stream) {
    if (!common_async_ok(args, /*allow_ids=*/true, /*allow_glu=*/true)) {
        return false;
    }
    if (!args.ids_dst) {
        if (args.J_best != 128) {
            return false;
        }
        return launch_q6k<128, 128, 256, 2, 4, 2, 240, 1, false, kGlu>(args, stream);
    }
    if (args.J_best <= 64 || args.J_best > 128) {
        return false;
    }
    return launch_q6k<128, 128, 256, 2, 4, 2, 240, 1, true, kGlu>(args, stream);
}

} // namespace mmq_k_async

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
