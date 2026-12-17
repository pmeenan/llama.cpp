#pragma once

#include <cstdint>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
namespace ggml_cuda_vkm {

struct mmvq_desc {
    const void * w;
    const void * g;
    const void * y;
    float *      dst;
    int          ncols_x;
    int          stride_row;
    int          y_token;
    int          tokens;
    int          dst_token;
    ggml_glu_op  glu;
    int          prefetch;
};

// Hint the first 128 KiB of the 16-row weight slab of this block into L2 before the PDL wait.
static __device__ __forceinline__ void prefetch_slab(const char * slab, std::size_t slab_bytes, int tid) {
#if defined(GGML_CUDA_USE_PDL) && __CUDA_ARCH__ >= GGML_CUDA_CC_HOPPER
    const std::size_t limit = slab_bytes < 128 * 1024 ? slab_bytes : 128 * 1024;
    for (std::size_t off = std::size_t(tid) * 128; off < limit; off += 128 * 128) {
        ggml_cuda_prefetch_l2(slab + off);
    }
#else
    GGML_UNUSED_VARS(slab, slab_bytes, tid);
#endif
}

template <ggml_type type, bool glu> __launch_bounds__(128, 2) __global__ void mul_mat_vec_q_mma(const mmvq_desc a) {
#if defined(AMPERE_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE)
    static_assert(type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K);
    constexpr int block_bytes     = ggml_cuda_type_traits<type>::bs;
    constexpr int block_vecs      = block_bytes / 16;          // 9 (Q4_K) or 11 (Q5_K)
    constexpr int warp_blocks     = 2;                         // 2 contiguous K-blocks/warp/iter
    constexpr int row_vecs        = warp_blocks * block_vecs;  // 18 (Q4_K) or 22 (Q5_K)
    // Pad each row so the eight groups of lanes read distinct shared memory banks.
    constexpr int row_stride_vecs = row_vecs + 1;
    constexpr int vecs_per_lane   = block_vecs;                       // (16 * row_vecs) / 32 == block_vecs
    constexpr int qk              = ggml_cuda_type_traits<type>::qk;  // 256

    union smem_union {
        alignas(16) uint4 w[4][2][16][row_stride_vecs];
        float red[4][glu ? 2 : 1][16][8];
    };

    __shared__ smem_union smem;

    const int    lane           = static_cast<int>(threadIdx.x);
    const int    warp           = static_cast<int>(threadIdx.y);
    const int    tid            = (warp * 32) + lane;
    const int    row0           = 16 * static_cast<int>(blockIdx.x);
    const int    blocks_per_row = a.ncols_x / qk;
    const int    tokens         = a.tokens;
    const auto * wbase          = static_cast<const char *>(a.w);
    const auto * gbase          = static_cast<const char *>(a.g);
    const auto * ybase          = static_cast<const block_q8_1 *>(a.y);

    const int group = lane >> 2;  // 0..7
    const int t     = lane & 3;   // 0..3

    const std::size_t row_bytes = static_cast<std::size_t>(a.stride_row) * block_bytes;
    if (a.prefetch) {
        prefetch_slab(wbase + row0 * row_bytes, 16 * row_bytes, tid);
        if constexpr (glu) {
            prefetch_slab(gbase + row0 * row_bytes, 16 * row_bytes, tid);
        }
    }

    // Wait for upstream producer (PDL) before issuing global loads.
    ggml_cuda_pdl_sync();

    std::size_t   lane_off_bytes[vecs_per_lane];
    std::uint32_t saddr_b0[vecs_per_lane];
    std::uint32_t saddr_b1[vecs_per_lane];
    int           lane_v[vecs_per_lane];
#pragma unroll
    for (int i = 0; i < vecs_per_lane; ++i) {
        const int idx     = (i * 32) + lane;
        const int r       = idx / row_vecs;
        const int v       = idx - (r * row_vecs);
        lane_v[i]         = v;
        lane_off_bytes[i] = (static_cast<std::size_t>(row0 + r) * row_bytes) + (static_cast<std::size_t>(v) * 16U);
        saddr_b0[i]       = static_cast<std::uint32_t>(__cvta_generic_to_shared(&smem.w[warp][0][r][v]));
        saddr_b1[i]       = static_cast<std::uint32_t>(__cvta_generic_to_shared(&smem.w[warp][1][r][v]));
    }

    auto issue_warp_load = [&](int buf, const char * mat_base, int kbx) {
        const char *          k_base = mat_base + (static_cast<std::size_t>(kbx) * block_bytes);
        const std::uint32_t * saddr  = (buf == 0) ? saddr_b0 : saddr_b1;
        const bool            full   = (kbx + 1) < blocks_per_row;
        if (full) {
#pragma unroll
            for (int i = 0; i < vecs_per_lane; ++i) {
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                             :
                             : "r"(saddr[i]), "l"(k_base + lane_off_bytes[i])
                             : "memory");
            }
        } else if (kbx < blocks_per_row) {
#pragma unroll
            for (int i = 0; i < vecs_per_lane; ++i) {
                if (lane_v[i] < block_vecs) {
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                                 :
                                 : "r"(saddr[i]), "l"(k_base + lane_off_bytes[i])
                                 : "memory");
                }
            }
        }
        asm volatile("cp.async.commit_group;\n" : : : "memory");
    };

    auto unpack_scales = [](const std::uint8_t * sc_ptr, float (&sc)[8], float (&mn)[8]) {
        const auto *        s32 = reinterpret_cast<const std::uint32_t *>(sc_ptr);
        const std::uint32_t w0  = s32[0];
        const std::uint32_t w1  = s32[1];
        const std::uint32_t w2  = s32[2];
        sc[0]                   = static_cast<float>(w0 & 63U);
        sc[1]                   = static_cast<float>((w0 >> 8U) & 63U);
        sc[2]                   = static_cast<float>((w0 >> 16U) & 63U);
        sc[3]                   = static_cast<float>((w0 >> 24U) & 63U);
        mn[0]                   = static_cast<float>(w1 & 63U);
        mn[1]                   = static_cast<float>((w1 >> 8U) & 63U);
        mn[2]                   = static_cast<float>((w1 >> 16U) & 63U);
        mn[3]                   = static_cast<float>((w1 >> 24U) & 63U);
        sc[4]                   = static_cast<float>((w2 & 0x0FU) | (((w0 >> 6U) & 0x03U) << 4U));
        sc[5]                   = static_cast<float>(((w2 >> 8U) & 0x0FU) | (((w0 >> 14U) & 0x03U) << 4U));
        sc[6]                   = static_cast<float>(((w2 >> 16U) & 0x0FU) | (((w0 >> 22U) & 0x03U) << 4U));
        sc[7]                   = static_cast<float>(((w2 >> 24U) & 0x0FU) | (((w0 >> 30U) & 0x03U) << 4U));
        mn[4]                   = static_cast<float>(((w2 >> 4U) & 0x0FU) | (((w1 >> 6U) & 0x03U) << 4U));
        mn[5]                   = static_cast<float>(((w2 >> 12U) & 0x0FU) | (((w1 >> 14U) & 0x03U) << 4U));
        mn[6]                   = static_cast<float>(((w2 >> 20U) & 0x0FU) | (((w1 >> 22U) & 0x03U) << 4U));
        mn[7]                   = static_cast<float>(((w2 >> 28U) & 0x0FU) | (((w1 >> 30U) & 0x03U) << 4U));
    };

    auto compute_warp_tile = [&](int buf, int kbx0, float * acc) {
#pragma unroll
        for (int sub = 0; sub < warp_blocks; ++sub) {
            const int kbx = kbx0 + sub;
            if (kbx >= blocks_per_row) {
                continue;
            }
            const auto * ptr_a = reinterpret_cast<const std::uint8_t *>(smem.w[warp][buf][group]) + (sub * block_bytes);
            const auto * ptr_b =
                reinterpret_cast<const std::uint8_t *>(smem.w[warp][buf][group + 8]) + (sub * block_bytes);

            const half2 dm_a   = *reinterpret_cast<const half2 *>(ptr_a);
            const half2 dm_b   = *reinterpret_cast<const half2 *>(ptr_b);
            const float d_a    = __low2float(dm_a);
            const float dmin_a = __high2float(dm_a);
            const float d_b    = __low2float(dm_b);
            const float dmin_b = __high2float(dm_b);

            float sc_a[8], mn_a[8], sc_b[8], mn_b[8];
            unpack_scales(ptr_a + 4, sc_a, mn_a);
            unpack_scales(ptr_b + 4, sc_b, mn_b);

            std::uint32_t         qh_a0 = 0, qh_a1 = 0, qh_b0 = 0, qh_b1 = 0;
            const std::uint32_t * qs_a = nullptr;
            const std::uint32_t * qs_b = nullptr;
            if constexpr (type == GGML_TYPE_Q5_K) {
                const auto * qh_a = reinterpret_cast<const std::uint32_t *>(ptr_a + 16);
                const auto * qh_b = reinterpret_cast<const std::uint32_t *>(ptr_b + 16);
                qh_a0             = qh_a[t];
                qh_a1             = qh_a[t + 4];
                qh_b0             = qh_b[t];
                qh_b1             = qh_b[t + 4];
                qs_a              = reinterpret_cast<const std::uint32_t *>(ptr_a + 48);
                qs_b              = reinterpret_cast<const std::uint32_t *>(ptr_b + 48);
            } else {
                qs_a = reinterpret_cast<const std::uint32_t *>(ptr_a + 16);
                qs_b = reinterpret_cast<const std::uint32_t *>(ptr_b + 16);
            }

            const int kby = kbx * (qk / QK8_1);
            float     sd0 = 0.0f, sd1 = 0.0f, sd2 = 0.0f, sd3 = 0.0f;
            float     sm0 = 0.0f, sm1 = 0.0f, sm2 = 0.0f, sm3 = 0.0f;
#pragma unroll
            for (int chunk = 0; chunk < 4; ++chunk) {
                const std::uint32_t q_a0 = qs_a[(8 * chunk) + t];
                const std::uint32_t q_a1 = qs_a[(8 * chunk) + t + 4];
                const std::uint32_t q_b0 = qs_b[(8 * chunk) + t];
                const std::uint32_t q_b1 = qs_b[(8 * chunk) + t + 4];

#pragma unroll
                for (int half_idx = 0; half_idx < 2; ++half_idx) {
                    const int     sb = (2 * chunk) + half_idx;
                    std::uint32_t a0 = (half_idx == 0 ? q_a0 : (q_a0 >> 4U)) & 0x0F0F0F0FU;
                    std::uint32_t a1 = (half_idx == 0 ? q_b0 : (q_b0 >> 4U)) & 0x0F0F0F0FU;
                    std::uint32_t a2 = (half_idx == 0 ? q_a1 : (q_a1 >> 4U)) & 0x0F0F0F0FU;
                    std::uint32_t a3 = (half_idx == 0 ? q_b1 : (q_b1 >> 4U)) & 0x0F0F0F0FU;
                    if constexpr (type == GGML_TYPE_Q5_K) {
                        a0 |= ((qh_a0 >> sb) & 0x01010101U) << 4U;
                        a1 |= ((qh_b0 >> sb) & 0x01010101U) << 4U;
                        a2 |= ((qh_a1 >> sb) & 0x01010101U) << 4U;
                        a3 |= ((qh_b1 >> sb) & 0x01010101U) << 4U;
                    }
                    {
                        int      b0 = 0, b1 = 0;
                        unsigned ds_bits = 0;
                        if (group < tokens) {
                            const block_q8_1 * b8 = ybase + (group * a.y_token) + kby + sb;
                            const int *        q8 = reinterpret_cast<const int *>(b8->qs);
                            b0                    = q8[t];
                            b1                    = q8[t + 4];
                            const half2 ds        = b8->ds;
                            ds_bits               = *reinterpret_cast<const unsigned *>(&ds);
                        }
                        const unsigned u0   = __shfl_sync(0xFFFFFFFFU, ds_bits, (2 * t) * 4);
                        const unsigned u1   = __shfl_sync(0xFFFFFFFFU, ds_bits, ((2 * t) + 1) * 4);
                        const half2    h0   = *reinterpret_cast<const half2 *>(&u0);
                        const half2    h1   = *reinterpret_cast<const half2 *>(&u1);
                        const float    d8_0 = __low2float(h0);
                        const float    s8_0 = __high2float(h0);
                        const float    d8_1 = __low2float(h1);
                        const float    s8_1 = __high2float(h1);
                        int            d0, d1, d2, d3;
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                            : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0), "r"(0), "r"(0), "r"(0));
                        sd0 = fmaf(sc_a[sb], d8_0 * static_cast<float>(d0), sd0);
                        sd1 = fmaf(sc_a[sb], d8_1 * static_cast<float>(d1), sd1);
                        sd2 = fmaf(sc_b[sb], d8_0 * static_cast<float>(d2), sd2);
                        sd3 = fmaf(sc_b[sb], d8_1 * static_cast<float>(d3), sd3);
                        sm0 = fmaf(mn_a[sb], s8_0, sm0);
                        sm1 = fmaf(mn_a[sb], s8_1, sm1);
                        sm2 = fmaf(mn_b[sb], s8_0, sm2);
                        sm3 = fmaf(mn_b[sb], s8_1, sm3);
                    }
                }
            }
            acc[0] = fmaf(-dmin_a, sm0, fmaf(d_a, sd0, acc[0]));
            acc[1] = fmaf(-dmin_a, sm1, fmaf(d_a, sd1, acc[1]));
            acc[2] = fmaf(-dmin_b, sm2, fmaf(d_b, sd2, acc[2]));
            acc[3] = fmaf(-dmin_b, sm3, fmaf(d_b, sd3, acc[3]));
        }
    };

    float acc_w[4]             = {};
    float acc_g[glu ? (4) : 1] = {};

    const int kbx_init = warp * warp_blocks;
    if constexpr (!glu) {
        if (kbx_init < blocks_per_row) {
            issue_warp_load(0, wbase, kbx_init);
        }
        int cur = 0;
        for (int kbx = kbx_init; kbx < blocks_per_row; kbx += 4 * warp_blocks) {
            const int next_kbx = kbx + (4 * warp_blocks);
            const int next_buf = cur ^ 1;
            if (next_kbx < blocks_per_row) {
                issue_warp_load(next_buf, wbase, next_kbx);
                asm volatile("cp.async.wait_group 1;\n" : : : "memory");
            } else {
                asm volatile("cp.async.wait_group 0;\n" : : : "memory");
            }
            __syncwarp();
            compute_warp_tile(cur, kbx, acc_w);
            __syncwarp();
            cur = next_buf;
        }
    } else {
        if (kbx_init < blocks_per_row) {
            issue_warp_load(0, wbase, kbx_init);
            issue_warp_load(1, gbase, kbx_init);
        }
        for (int kbx = kbx_init; kbx < blocks_per_row; kbx += 4 * warp_blocks) {
            const int next_kbx = kbx + (4 * warp_blocks);
            asm volatile("cp.async.wait_group 1;\n" : : : "memory");
            __syncwarp();
            compute_warp_tile(0, kbx, acc_w);
            __syncwarp();
            if (next_kbx < blocks_per_row) {
                issue_warp_load(0, wbase, next_kbx);
                asm volatile("cp.async.wait_group 1;\n" : : : "memory");
            } else {
                asm volatile("cp.async.wait_group 0;\n" : : : "memory");
            }
            __syncwarp();
            compute_warp_tile(1, kbx, acc_g);
            if (next_kbx < blocks_per_row) {
                __syncwarp();
                issue_warp_load(1, gbase, next_kbx);
            }
        }
    }

    ggml_cuda_pdl_lc();

    // Reuse shared memory for the final 4-warp reduction after the K-loop.
    __syncthreads();
    smem.red[warp][0][group][2 * t]           = acc_w[0];
    smem.red[warp][0][group][(2 * t) + 1]     = acc_w[1];
    smem.red[warp][0][group + 8][2 * t]       = acc_w[2];
    smem.red[warp][0][group + 8][(2 * t) + 1] = acc_w[3];
    if constexpr (glu) {
        smem.red[warp][1][group][2 * t]           = acc_g[0];
        smem.red[warp][1][group][(2 * t) + 1]     = acc_g[1];
        smem.red[warp][1][group + 8][2 * t]       = acc_g[2];
        smem.red[warp][1][group + 8][(2 * t) + 1] = acc_g[3];
    }
    __syncthreads();

    const int out_row = tid >> 3;
    const int out_tok = tid & 7;
    if (out_tok < tokens) {
        const float up = smem.red[0][0][out_row][out_tok] + smem.red[1][0][out_row][out_tok] +
                         smem.red[2][0][out_row][out_tok] + smem.red[3][0][out_row][out_tok];
        float val = up;
        if constexpr (glu) {
            const float gate = smem.red[0][1][out_row][out_tok] + smem.red[1][1][out_row][out_tok] +
                               smem.red[2][1][out_row][out_tok] + smem.red[3][1][out_row][out_tok];
            val = (a.glu == GGML_GLU_OP_GEGLU ? ggml_cuda_op_gelu_single(gate) : ggml_cuda_op_silu_single(gate)) * up;
        }
        a.dst[(out_tok * a.dst_token) + row0 + out_row] = val;
    }
#else
    NO_DEVICE_CODE;
    GGML_UNUSED(a);
#endif
}

template <ggml_type type, bool glu>
static void launch(mmvq_desc d, const ggml_cuda_kernel_launch_params & params) {
    const auto kernel = mul_mat_vec_q_mma<type, glu>;
#if defined(GGML_CUDA_USE_PDL)
    d.prefetch = d.prefetch && ggml_cuda_kernel_can_use_pdl(reinterpret_cast<const void *>(kernel));
#else
    d.prefetch = 0;
#endif
    ggml_cuda_kernel_launch(kernel, params, d);
}

template <ggml_type type>
static void launch(const mmvq_desc & d, const ggml_cuda_kernel_launch_params & params) {
    if (d.g) {
        launch<type, true>(d, params);
    } else {
        launch<type, false>(d, params);
    }
}

}  // namespace ggml_cuda_vkm
#endif
