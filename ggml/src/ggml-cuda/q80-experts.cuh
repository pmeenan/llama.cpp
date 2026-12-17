// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "cp-async.cuh"
#include "mma.cuh"
#include "mmid.cuh"
#include "quantize.cuh"
#include "unary.cuh"

namespace ggml_cuda_q80 {

constexpr int nthreads = 256;
constexpr int x_stride = 176; // 4 Q8_0 blocks, room for the alignment shift and one bank pad
constexpr int y_stride = sizeof(block_q8_1_mmq);
static_assert(sizeof(block_q8_0) == 34 && y_stride == 144);

template<int cols, bool glu>
struct config {
    static constexpr int rows = cols == 128 || (glu && cols == 64) ? 128 : 64;
    static constexpr int out_rows = glu ? rows/2 : rows;
    static constexpr int stages = cols == 32 ? 3 : 2;
    static constexpr int bytes = stages*(rows*x_stride + cols*y_stride);
    static constexpr int smem = bytes + (glu ? 0 : cols*sizeof(int32_t));
    static_assert(!glu || 2*cols*(out_rows + 4)*sizeof(float) <= bytes);
};

#if defined(AMPERE_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE)
static __device__ __forceinline__ void copy_partial(void * dst, const void * src, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 : : "r"(ggml_cuda_cvta_generic_to_shared(dst)), "l"(src), "r"(bytes) : "memory");
}

static __device__ __forceinline__ int load_qs(const uint8_t * row, int offset) {
    const uint32_t * q = (const uint32_t *) row + offset/4;
    return __funnelshift_r(q[0], q[1], 8*(offset % 4));
}

// Eight lanes write one F32 scale and 32 signed values in the D4 layout.
static __device__ __forceinline__ void quantize_d4(const float4 v, block_q8_1_mmq * block, int offset) {
    const float amax = warp_reduce_max<8>(fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    const char4 q = make_char4(roundf(v.x*inv), roundf(v.y*inv), roundf(v.z*inv), roundf(v.w*inv));
    if (block) {
        ggml_cuda_memcpy_1<4>(block->qs + offset, &q);
        if (offset % QK8_1 == 0) {
            block->d4[offset / QK8_1] = amax > 0.0f ? 1.0f / inv : 0.0f;
        }
    }
}
#endif

// The routed GLU gathers by token and writes compact rows. The down product scatters them by slot.
template<int cols, bool routed, bool glu>
static __global__ __launch_bounds__(nthreads, (config<cols, glu>::rows == 64 ? 2 : 1))
void q80_experts(const char * __restrict__ x, const char * __restrict__ gate,
                 const block_q8_1_mmq * __restrict__ y, const int32_t * __restrict__ ids,
                 const ggml_cuda_mm_id_tile_spec * __restrict__ tiles, void * __restrict__ dst,
                 int nrows, int ncols, int y_cols, int blocks, int experts, int64_t x_bytes, ggml_glu_op op, float limit, bool compact) {
#if defined(AMPERE_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE)
    using cfg = config<cols, glu>;
    constexpr int rows = cfg::rows;
    constexpr int out_rows = cfg::out_rows;
    constexpr int stages = cfg::stages;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int warps_m = 4;
    constexpr int warps_n = 2;
    static_assert(warps_m*warps_n*warp_size == nthreads);
    constexpr int mt = rows/(16*warps_m);
    constexpr int nt = cols/(8*warps_n);
    const int tid = threadIdx.x;
    const int warp = tid / warp_size;
    const int lane = tid % warp_size;
    const int warp_row = (warp / warps_n)*(rows / warps_m);
    const int warp_col = (warp % warps_n)*(cols / warps_n);
    const int g = lane / 4;
    const int l = lane % 4;
    extern __shared__ __align__(16) uint8_t smem[];
    int32_t * out_ids = (int32_t *) (smem + cfg::bytes);
    int row, first, count;
    int expert = 0;
    if constexpr (routed) {
        const ggml_cuda_mm_id_tile_spec tile = tiles[blockIdx.y];
        if (tile.col_low < 0 || tile.col_high > ncols || tile.col_high <= tile.col_low ||
                tile.col_high - tile.col_low > cols || unsigned(tile.expert) >= unsigned(experts)) {
            return;
        }
        first = tile.col_low;
        count = tile.col_high - first;
        expert = tile.expert;
        row = blockIdx.x * out_rows;
        if (!glu && tid < count) {
            const int id = ids[first + tid];
            out_ids[tid] = unsigned(id) < unsigned(ncols) ? id : -1;
        }
    } else {
        // Group eight column tiles to reuse the same weights.
        const int nr = nrows / out_rows;
        const int nc = (ncols + cols - 1) / cols;
        const int start = (blockIdx.x / (8*nr))*8;
        const int width = min(8, nc - start);
        const int index = blockIdx.x - start*nr;
        row = (index / width)*out_rows;
        first = (start + index % width)*cols;
        count = min(cols, ncols - first);
    }
    const int valid = min(out_rows, nrows - row);
    const int64_t base = ((int64_t) expert*nrows + row)*blocks;
    constexpr int y_vec = y_stride/16;
    constexpr int loads = (cols*y_vec + nthreads - 1)/nthreads;
    int src[loads];
    if constexpr (routed && glu) {
#pragma unroll
        for (int v = 0; v < loads; ++v) {
            const int id = ids[first + min((tid + v*nthreads)/y_vec, count - 1)];
            src[v] = unsigned(id) < unsigned(y_cols) ? id : 0;
        }
    }

    const auto issue = [&](int stage) {
        uint8_t * sx = smem + (stage % stages)*rows*x_stride;
        uint4 * sy = (uint4 *) (smem + stages*rows*x_stride + (stage % stages)*cols*y_stride);
#pragma unroll
        for (int i = tid; i < rows*10; i += nthreads) {
            const int r = i / 10;
            const int v = i % 10;
            const int local = r % out_rows;
            const char * w = glu && r >= out_rows ? gate : x;
            uint8_t * to = sx + r*x_stride + v*16;
            const int64_t off = (base + (int64_t) local*blocks + 4*stage)*sizeof(block_q8_0);
            const int64_t addr = (off & ~15LL) + v*16;
            if (local >= valid || (v == 9 && (off & 15) <= 8) || addr >= x_bytes) {
                copy_partial(to, w, 0);
            } else if (x_bytes - addr < 16) {
                copy_partial(to, w + addr, x_bytes - addr);
            } else {
                cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared(to), w + addr);
            }
        }
        const uint4 * from = (const uint4 *) (y + (int64_t) stage*y_cols);
#pragma unroll
        for (int v = 0; v < loads; ++v) {
            const int i = tid + v*nthreads;
            if (i < cols*y_vec) {
                if constexpr (routed && glu) {
                    cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared(sy + i), from + src[v]*y_vec + i % y_vec);
                } else if (i/y_vec < count) {
                    cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared(sy + i), from + first*y_vec + i);
                } else {
                    copy_partial(sy + i, from, 0);
                }
            }
        }
        cp_async_commit_group();
    };

    const int nstages = (blocks + 3)/4;
    for (int s = 0; s < min(stages - 1, nstages); ++s) {
        issue(s);
    }
    float acc[mt][nt][4] = {};
    int shift[mt];
#pragma unroll
    for (int m = 0; m < mt; ++m) {
        const int r = (warp_row + 16*m + g) % out_rows;
        shift[m] = ((base + (int64_t) r*blocks)*sizeof(block_q8_0)) % 16;
    }
    for (int s = 0; s < nstages; ++s) {
        if (s + stages - 1 < nstages) {
            issue(s + stages - 1);
            cp_async_wait_group<stages - 1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();
        const uint8_t * sx = smem + (s % stages)*rows*x_stride;
        const block_q8_1_mmq * sy = (const block_q8_1_mmq *) (smem + stages*rows*x_stride + (s % stages)*cols*y_stride);
        const auto run_block = [&](int b) {
            ggml_cuda_mma::tile<16, 8, int> a[mt];
            float d0[mt], d8[mt];
#pragma unroll
            for (int m = 0; m < mt; ++m) {
                const uint8_t * r0 = sx + (warp_row + 16*m + g)*x_stride;
                const uint8_t * r8 = r0 + 8*x_stride;
                // Eight rows advance by a multiple of 16 bytes for any Q8_0 stride.
                const int off = (shift[m] + 8*s) % 16 + b*sizeof(block_q8_0);
                d0[m] = __half2float(*(const half *) (r0 + off));
                d8[m] = __half2float(*(const half *) (r8 + off));
                const int q = off + 2 + 4*l;
                a[m].x[0] = load_qs(r0, q);
                a[m].x[1] = load_qs(r8, q);
                a[m].x[2] = load_qs(r0, q + 16);
                a[m].x[3] = load_qs(r8, q + 16);
            }
#pragma unroll
            for (int n = 0; n < nt; ++n) {
                const int col = warp_col + 8*n;
                const int * q = (const int *) sy[col + g].qs + 8*b + l;
                ggml_cuda_mma::tile<8, 8, int> y_tile;
                y_tile.x[0] = q[0];
                y_tile.x[1] = q[4];
                const float d1 = sy[col + 2*l    ].d4[b];
                const float d2 = sy[col + 2*l + 1].d4[b];
                ggml_cuda_mma::tile<16, 8, int> c[mt];
#pragma unroll
                for (int m = 0; m < mt; ++m) {
                    ggml_cuda_mma::mma(c[m], a[m], y_tile);
                }
                // same rounding as the Q8_0 MMQ dot product: (int*dA)*dB + sum
#pragma unroll
                for (int m = 0; m < mt; ++m) {
                    acc[m][n][0] = __fmaf_rn(__fmul_rn(float(c[m].x[0]), d0[m]), d1, acc[m][n][0]);
                    acc[m][n][1] = __fmaf_rn(__fmul_rn(float(c[m].x[1]), d0[m]), d2, acc[m][n][1]);
                    acc[m][n][2] = __fmaf_rn(__fmul_rn(float(c[m].x[2]), d8[m]), d1, acc[m][n][2]);
                    acc[m][n][3] = __fmaf_rn(__fmul_rn(float(c[m].x[3]), d8[m]), d2, acc[m][n][3]);
                }
            }
        };
        if (4*s + 4 <= blocks) {
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                run_block(b);
            }
        } else {
            for (int b = 0; b < blocks - 4*s; ++b) {
                run_block(b);
            }
        }
        __syncthreads();
    }

    constexpr int ld = out_rows + 4;
    float * up = (float *) smem;
    float * gt = up + cols*ld;
#pragma unroll
    for (int n = 0; n < nt; ++n) {
#pragma unroll
        for (int m = 0; m < mt; ++m) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = warp_col + n*8 + 2*l + j % 2;
                const int r = warp_row + m*16 + g + 8*(j/2);
                if constexpr (glu) {
                    (r < out_rows ? up : gt)[c*ld + r % out_rows] = acc[m][n][j];
                } else if (c < count && r < valid && out_ids[c] >= 0) {
                    const int index = out_ids[c]*nrows + row + r;
                    if (compact) {
                        ((nv_bfloat16 *) dst)[index] = __float2bfloat16_rn(acc[m][n][j]);
                    } else {
                        ((float *) dst)[index] = acc[m][n][j];
                    }
                }
            }
        }
    }
    if constexpr (glu) {
        __syncthreads();
#pragma unroll
        for (int i = tid; i < cols*out_rows; i += nthreads) {
            const int c = i / out_rows;
            const int r = i % out_rows;
            if (c < count) {
                const float act = ggml_cuda_op_glu_single(op, gt[c*ld + r], up[c*ld + r], limit);
                if constexpr (routed) {
                    up[c*ld + r] = act;
                } else {
                    ((float *) dst)[(first + c)*nrows + row + r] = act;
                }
            }
        }
        if constexpr (routed) {
            __syncthreads();
#pragma unroll
            for (int i = 4*tid; i < cols*out_rows; i += 4*nthreads) {
                const int c = i / out_rows;
                const int r = i % out_rows;
                const float4 v = *(const float4 *) (up + c*ld + r);
                const int block = (row / QK8_1_MMQ)*ncols + first + c;
                quantize_d4(v, c < count ? (block_q8_1_mmq *) dst + block : nullptr, (row + r) % QK8_1_MMQ);
            }
        }
    }
#else
    GGML_UNUSED_VARS(x, gate, y, ids, tiles, dst, nrows, ncols, y_cols, blocks, experts, x_bytes, op, limit, compact);
    NO_DEVICE_CODE;
#endif
}

template<int cols, bool routed, bool glu>
static void launch(const ggml_tensor * w, const ggml_tensor * act, const block_q8_1_mmq * y, int y_cols,
                   const int32_t * ids, const ggml_cuda_mm_id_tile_spec * tiles, int ntiles, const ggml_tensor * dst,
                   cudaStream_t stream, bool compact = false) {
    using cfg = config<cols, glu>;
    auto kernel = q80_experts<cols, routed, glu>;
    if constexpr (cfg::smem > 48*1024) {
        CUDA_SET_SHARED_MEMORY_LIMIT(kernel, cfg::smem);
    }
    const int nr = (w->ne[1] + cfg::out_rows - 1) / cfg::out_rows;
    const int nc = dst->ne[1]*dst->ne[2];
    const dim3 grid = routed ? dim3(nr, ntiles) : dim3(nr*((nc + cols - 1)/cols));
    kernel<<<grid, nthreads, cfg::smem, stream>>>(
        (const char *) w->data, glu ? (const char *) act->src[0]->src[0]->data : nullptr, y, ids, tiles, dst->data,
        w->ne[1], nc, y_cols, w->ne[0]/QK8_0, w->ne[2], ggml_nbytes(w), glu ? ggml_get_glu_op(act) : GGML_GLU_OP_SWIGLU,
        glu ? ggml_get_op_params_f32(act, 3) : 0.0f, compact);
    CUDA_CHECK(cudaGetLastError());
}

template<int cols>
static void run(ggml_backend_cuda_context & ctx, const ggml_tensor * glu, const ggml_tensor * shared, const ggml_tensor * down, bool compact) {
    const ggml_tensor * up    = glu->src[1];
    const ggml_tensor * input = up->src[1];
    const ggml_tensor * ids   = up->src[2];
    const int experts = up->src[0]->ne[2];
    const int slots   = ids->ne[0];
    const int tokens  = ids->ne[1];
    const int rows    = slots*tokens;
    const int ntiles  = (rows + cols - 1)/cols + experts;
    const int64_t k = input->ne[0];
    const int64_t padded = GGML_PAD(k, MATRIX_ROW_PADDING);
    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<int32_t> ids_src(ctx.pool(), rows);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), rows);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tiles(ctx.pool(), ntiles);
    ggml_cuda_pool_alloc<block_q8_1_mmq> packed(ctx.pool(), tokens*(padded/QK8_1_MMQ));
    quantize_mmq_q8_1_cuda(input->data, input->type, nullptr, packed.get(), GGML_TYPE_Q8_0, k, k, k*tokens, k*tokens,
                           padded, tokens, 1, 1, stream);
    CUDA_CHECK(cudaGetLastError());
    ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src.get(), ids_dst.get(), tiles.get(),
        experts, tokens, slots, 1, cols, ids->nb[1]/sizeof(int32_t), 1, false, down->data, down->ne[0], down->ne[0],
        down->ne[0]*slots, compact ? GGML_TYPE_BF16 : down->type, stream);
    CUDA_CHECK(cudaGetLastError());

    // Only down reads this GLU, so its F32 allocation can hold the smaller packed blocks.
    launch<cols, true, true>(up->src[0], glu, packed.get(), tokens, ids_src.get(), tiles.get(), ntiles, glu, stream);
    if (shared) {
        launch<128, false, true>(shared->src[1]->src[0], shared, packed.get(), tokens, nullptr, nullptr, 0, shared, stream);
    }
    launch<cols, true, false>(down->src[0], nullptr, (const block_q8_1_mmq *) glu->data, rows, ids_dst.get(), tiles.get(), ntiles, down, stream, compact);
}

} // namespace ggml_cuda_q80
