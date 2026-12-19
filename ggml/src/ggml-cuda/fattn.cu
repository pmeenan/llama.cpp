#include "common.cuh"
#include "fattn-common.cuh"
#include "fattn-mma-f16.cuh"
#include "fattn-tile.cuh"
#include "fattn-vec.cuh"
#include "fattn.cuh"

#if defined(FLASH_ATTN_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "fattn-prefill.cuh"
#endif

#if !defined(GGML_USE_MUSA)

// one list per group of ncols1 queries: a column is selected if any query of the group can see it
template <int ncols1, bool oob>
__launch_bounds__(256, 1)
static __global__ void flash_attn_mask_to_sparse_indices(
        const half * mask_ptr, int32_t * indices_ptr, int32_t * counts_ptr, const int ne30, const int n_queries,
        const int n_kv_max, const int64_t s31, const int64_t s33) {
    ggml_cuda_pdl_sync();

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int values_per_lane = 8;
    const int tid      = threadIdx.x;
    const int warp     = tid / warp_size;
    const int lane     = tid % warp_size;
    const int sequence = blockIdx.y;
    const int group    = blockIdx.x;

    const int q0 = group*ncols1;
    const int q1 = min(q0 + ncols1, n_queries);

    const half * mask = mask_ptr + sequence*s33 + q0*s31;
    int32_t * indices = indices_ptr + (int64_t(sequence)*gridDim.x + group)*n_kv_max;

    __shared__ int warp_offsets[256/warp_size];
    __shared__ int row_count;
    __shared__ int chunk_count;

    if (tid == 0) {
        row_count = 0;
    }
    __syncthreads();

    for (int i0 = 0; i0 < ne30; i0 += blockDim.x*values_per_lane) {
        ggml_cuda_thread_mask_t selected_warp[values_per_lane];
        int warp_count = 0;
#pragma unroll
        for (int item = 0; item < values_per_lane; ++item) {
            const int i = i0 + (warp*values_per_lane + item)*warp_size + lane;
            bool selected = false;
            if (i < ne30) {
#pragma unroll
                for (int q = 0; q < ncols1; ++q) {
                    selected |= (!oob || q < q1 - q0) && isfinite(__half2float(mask[q*s31 + i]));
                }
            }
            selected_warp[item] = ggml_cuda_ballot((int) selected);
            warp_count += ggml_cuda_popc(selected_warp[item]);
        }

        if (lane == 0) {
            warp_offsets[warp] = warp_count;
        }
        __syncthreads();

        if (tid == 0) {
            int offset = 0;
#pragma unroll
            for (int iw = 0; iw < 256/warp_size; ++iw) {
                const int count = warp_offsets[iw];
                warp_offsets[iw] = offset;
                offset += count;
            }
            chunk_count = offset;
        }
        __syncthreads();

        const ggml_cuda_thread_mask_t lane_mask = lane == 0 ? 0 : ((ggml_cuda_thread_mask_t)1 << lane) - 1;
        int warp_item_offset = 0;
#pragma unroll
        for (int item = 0; item < values_per_lane; ++item) {
            const int i = i0 + (warp*values_per_lane + item)*warp_size + lane;
            const int dst = row_count + warp_offsets[warp] + warp_item_offset + ggml_cuda_popc(selected_warp[item] & lane_mask);
            if ((selected_warp[item] & ((ggml_cuda_thread_mask_t)1 << lane)) && dst < n_kv_max) {
                indices[dst] = i;
            }
            warp_item_offset += ggml_cuda_popc(selected_warp[item]);
        }
        __syncthreads();

        if (tid == 0) {
            row_count += chunk_count;
        }
        __syncthreads();
    }

    const int count = min(row_count, n_kv_max);
    for (int i = count + tid; i < n_kv_max; i += blockDim.x) {
        indices[i] = -1;
    }
    if (tid == 0) {
        counts_ptr[int64_t(sequence)*gridDim.x + group] = count;
    }
    __syncthreads();

    // the dependent grid reads indices, signal once the row is complete
    ggml_cuda_pdl_lc();
}
#endif // !defined(GGML_USE_MUSA)

void ggml_cuda_flash_attn_ext_compact_mask(
        const ggml_tensor * mask, int32_t * indices, int32_t * counts, int32_t n_queries, int32_t ncols1, int32_t n_kv_max, cudaStream_t stream) {
#ifdef GGML_USE_MUSA
    GGML_UNUSED_VARS(mask, indices, counts, n_queries, ncols1, n_kv_max, stream);
    GGML_ABORT("sparse flash attention is not supported on MUSA");
#else
    const int64_t s31 = mask->nb[1] / sizeof(half);
    const int64_t s33 = mask->nb[3] / sizeof(half);
    const dim3 blocks_num((n_queries + ncols1 - 1)/ncols1, mask->ne[3], 1);
    const dim3 block_dim(256, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params(blocks_num, block_dim, 0, stream);
    // the last group of queries is partial only if ncols1 does not divide n_queries
    GGML_ASSERT(ncols1 == 1 || ncols1 == 8);
    const auto kernel = ncols1 == 1       ? flash_attn_mask_to_sparse_indices<1, false> :
                        n_queries % 8 != 0 ? flash_attn_mask_to_sparse_indices<8, true>  :
                                             flash_attn_mask_to_sparse_indices<8, false>;
    ggml_cuda_kernel_launch(kernel, launch_params,
        (const half *) mask->data, indices, counts, int(mask->ne[0]), n_queries, n_kv_max, s31, s33);
    CUDA_CHECK(cudaGetLastError());
#endif // !defined(GGML_USE_MUSA)
}

#ifdef GGML_USE_HIP
bool ggml_cuda_flash_attn_ext_tile_shall_use_sparse(const int cc, const ggml_tensor * dst, const int DKQ, const int DV) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * mask = dst->src[3];

    const int n_kv_max = ggml_get_op_params_i32(dst, 4);
    const int64_t n_kv = K->ne[1];

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));

    if (!mask || mask->ne[0] != n_kv || mask->ne[1] < Q->ne[1] ||
        mask->ne[2] != 1 || dst->src[5] || n_kv_max <= 0 || max_bias != 0.0f) {
        return false;
    }

    if (GGML_CUDA_CC_IS_GCN(cc)) {
        // Sparse compaction is not beneficial when the selected positions exceed 25% of the KV cache.
        if (n_kv_max > n_kv/4) {
            return false;
        }

        const int gqa_ratio = Q->ne[2] / K->ne[2];

        if (DKQ == 72 && DV == 72) {
            return n_kv >= 8192;
        }
        if (DKQ == 80 && DV == 80) {
            return n_kv >= 16384;
        }
        if (DKQ == 96 && DV == 96) {
            return n_kv >= 16384;
        }
        if (DKQ == 112 && DV == 112) {
            return n_kv >= 16384;
        }
        if (DKQ == 128 && DV == 128) {
            return n_kv >= 8192;
        }
        if (DKQ == 192 && DV == 128) {
            return n_kv >= 16384;
        }
        if (DKQ == 256 && DV == 256) {
            if (gqa_ratio == 2) {
                return (n_kv_max <= DKQ && n_kv >= 16384) ||
                       (n_kv >= 32768 && (Q->ne[1] == 1 || n_kv_max <= 2*DKQ));
            }
            return n_kv >= 4096 && (Q->ne[1] == 1 || n_kv_max < n_kv/8);
        }
        if (DKQ == 320 && DV == 256) {
            return n_kv >= 65536 && gqa_ratio >= 64;
        }
        if (DKQ == 512 && DV == 512) {
            return n_kv >= 16384 && gqa_ratio >= 16;
        }
        if (DKQ == 576 && DV == 512) {
            return n_kv >= 32768 && gqa_ratio >= 32;
        }
    }

    return false;
}
#endif // GGML_USE_HIP

bool ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(const int cc, const ggml_tensor * dst, const int ncols1, const int ncols2) {
#ifdef GGML_USE_MUSA
    GGML_UNUSED_VARS(cc, dst, ncols1, ncols2);
    return false;
#else
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    // On CDNA only the DKQ=576 kernel variant with ncols2=16 is compiled with sparse support.
    if (amd_mfma_available(cc) && !ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(int(Q->ne[0]), int(V->ne[0]), 1, 16)) {
        return false;
    }

    const int32_t n_kv_max = ggml_get_op_params_i32(dst, 4);

    // the dense kernel handles up to 64/ncols2 queries per K/V pass, the single-query gather has to beat that
    const int64_t n_gather = (ncols1 == 1 ? std::min<int64_t>(Q->ne[1], 64/ncols2) : ncols1) * (int64_t) n_kv_max;

    return ((GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc)) || amd_mfma_available(cc)) && dst->src[5] == nullptr &&
        mask != nullptr && n_kv_max > 0 && max_bias == 0.0f && logit_softcap == 0.0f &&
        mask->ne[0] == K->ne[1] && mask->ne[1] >= Q->ne[1] && mask->ne[2] == 1 &&
        ((Q->ne[0] == 512 && ncols1 == 8 && ncols2 == 8 && Q->ne[1] >= 8 &&
            GGML_CUDA_CC_IS_NVIDIA(cc) && ampere_mma_available(cc) && K->ne[1] >= 2LL*n_kv_max) ||
          K->ne[1] >= std::max<int64_t>(4096, GGML_CUDA_CC_IS_NVIDIA(cc) ? 2*n_gather : 2LL*n_kv_max));
#endif // !defined(GGML_USE_MUSA)
}

template <int DKQ, int DV, int ncols2, ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * Q = dst->src[0];

#if !defined(GGML_USE_MUSA)
    if constexpr (ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, 1, ncols2)) {
        // a sparse variant at the full tile width gathers the union of its queries once, prefer it for large batches
        constexpr bool has_wide_sparse = ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, 64/ncols2, ncols2);
        // Keep the single-query gather when the wide tile is unavailable or its union is too large.
        const bool prefer_wide = has_wide_sparse && Q->ne[1] > 32/ncols2 &&
            (DKQ != 512 || (ampere_mma_available(cc) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 64/ncols2, ncols2)));
        if (!prefer_wide && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, ncols2)) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 1, ncols2, type_K, type_V>(ctx, dst);
            return;
        }
    }
#endif // !defined(GGML_USE_MUSA)

    if constexpr (ncols2 <= 8) {
        if (turing_mma_available(cc) && Q->ne[1] <= 8/ncols2) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 8/ncols2, ncols2, type_K, type_V>(ctx, dst);
            return;
        }
    }

    if constexpr (ncols2 <= 16) {
        if (Q->ne[1] <= 16/ncols2) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 16/ncols2, ncols2, type_K, type_V>(ctx, dst);
            return;
        }
    }

    if (Q->ne[1] <= 32/ncols2 || (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_TURING) ||
            (GGML_CUDA_CC_IS_AMD(cc) && DKQ > 256)) {
        ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 32/ncols2, ncols2, type_K, type_V>(ctx, dst);
        return;
    }

    ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 64/ncols2, ncols2, type_K, type_V>(ctx, dst);
}

static int ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(const int cc, const ggml_tensor * dst) {
    const ggml_tensor * KQV     = dst;
    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * kv_rows = dst->src[5];

    // with kv_rows the kernel iterates over the mask columns
    const int64_t n_kv = kv_rows ? kv_rows->ne[0] : K->ne[1];

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    // Edge cases like no mask, ALiBi, unpadded K/V, or misaligned addresses for large data transfers
    //     are put into the template specialization without GQA optimizations.
    // a mask with a head dimension is not shared by the Q heads of a K/V head
    bool use_gqa_opt = mask && mask->ne[2] == 1 && max_bias == 0.0f && n_kv % FATTN_KQ_STRIDE == 0;
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                use_gqa_opt = false;
                break;
            }
        }
    }

    if (!use_gqa_opt) {
        return 1;
    }

    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
    const int gqa_ratio = Q->ne[2] / K->ne[2];

    const int ncols2_max = Q->ne[0] == 320 ? 32 : ((Q->ne[0] == 576 || Q->ne[0] == 192) ? 16 : 8);

    // On Volta and RDNA it is preferable to minimize wasted compute vs. duplicate I/O for the mask:
    if (cc == GGML_CUDA_CC_VOLTA || (amd_wmma_available(cc) && gqa_ratio % 2 == 0)) {
        int ncols2 = 1;
        while (gqa_ratio % (2*ncols2) == 0 && ncols2 < ncols2_max) {
            ncols2 *= 2;
        }
        return ncols2;
    }

    int ncols2 = 1;
    while (gqa_ratio > ncols2 && ncols2 < ncols2_max) {
        ncols2 *= 2;
    }
    return ncols2;
}

template <int DKQ, int DV, ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;

    const int ncols2 = std::max(DKQ == 512 ? 2 : 1, ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(cc, dst));

    switch (ncols2) {
        case 8:
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 8, type_K, type_V>(ctx, dst);
            break;
        case 4:
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 4, type_K, type_V>(ctx, dst);
            break;
        case 2:
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 2, type_K, type_V>(ctx, dst);
            break;
        case 1:
            if constexpr (DKQ <= 256) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 1, type_K, type_V>(ctx, dst);
                break;
            } else {
                GGML_ABORT("fatal error");
            }
        default:
            GGML_ABORT("fatal error");
    }
}

#if defined(FLASH_ATTN_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// Minimum query rows for each measured mask band. Zero keeps the regular attention path.
static int fattn_band_min_rows(const int cc, const int64_t head, const int64_t gqa) {
    if (!ampere_mma_available(cc)) {
        return 0;
    }
    static constexpr struct {
        int head, gqa, tma, base;
    } bands[] = {
        {64, 1, 128, 1024},  {64, 2, 128, 0},     {64, 3, 128, 0},    {64, 4, 128, 0},
        {64, 5, 128, 0},     {64, 6, 128, 0},     {64, 7, 128, 0},    {64, 8, 128, 4096},
        {64, 16, 128, 0},    {96, 1, 256, 1024},  {96, 4, 128, 128},  {128, 1, 128, 1024},
        {128, 2, 128, 256},  {128, 3, 128, 1024}, {128, 4, 512, 512}, {128, 5, 128, 128},
        {128, 6, 128, 128},  {128, 7, 128, 128},  {128, 8, 512, 512}, {128, 16, 512, 512},
        {256, 1, 128, 1024}, {256, 2, 256, 256},  {256, 3, 256, 256}, {256, 4, 256, 256},
        {256, 6, 256, 256},  {256, 8, 256, 256},  {512, 1, 128, 128}, {512, 2, 128, 128},
        {512, 4, 128, 128},  {512, 8, 128, 128},
    };
    for (const auto & band : bands) {
        if (band.head == head && band.gqa == gqa) {
            return cc >= GGML_CUDA_CC_HOPPER ? band.tma : band.base;
        }
    }
    return 0;
}

static constexpr int MLA_MAX_SPLITS = 48;

struct mla_shared {
    alignas(16) float4 kv[2][16][576/8 + 1];
    float mask[2][16];
    float scores[8][8][WARP_SIZE];
};

// Two groups of 16 heads share the same latent KV tile. Four warps per group split both the dot product and the output channels.
__launch_bounds__(8*WARP_SIZE, 1)
static __global__ void flash_attn_mla_split(
        const float2 * Q, const char * K, const half * mask, float2 * parts, float2 * meta,
        size_t sq2, size_t sq3, size_t nbk1, size_t nbk3, size_t sm3,
        int heads, int ntiles, int tiles_per_split, float scale) {
#if defined(AMPERE_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE)
    ggml_cuda_pdl_sync();
    using namespace ggml_cuda_mma;
    using fragment = tile<16, 8, half2>;
    using accum = tile<16, 16, float>;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int stride = 576/2 + 4;
    constexpr float log2e = 1.4426950408889634f;
    const int lane  = threadIdx.x;
    const int warp  = threadIdx.y;
    const int tid   = warp*warp_size + lane;
    const int group = warp/4;
    const int slice = warp%4;
    const int seq   = blockIdx.y;
    const int start = blockIdx.x*tiles_per_split;
    const int end   = min(start + tiles_per_split, ntiles);

    Q    += seq*sq3;
    K    += seq*nbk3;
    mask += seq*sm3;

    __shared__ mla_shared sm;
    const auto load_next = [&](int stage, int first) {
        for (int t = first; t < end; ++t) {
            const float bias = lane < 16 ? __half2float(mask[16*t + lane]) : -INFINITY;
            const unsigned valid = ggml_cuda_ballot(bias != -INFINITY);
            if (valid == 0) {
                continue;
            }
            if (tid < 16) {
                sm.mask[stage][tid] = bias*log2e;
            }
            // Zero masked rows before reusing K as V, even if an unused cache cell contains a NaN.
#pragma unroll
            for (int i = tid; i < 16*72; i += 8*warp_size) {
                const int row = i/72;
                const int col = i%72;
                const int bytes = (valid & (1u << row)) ? 16 : 0;
                const unsigned dst = ggml_cuda_cvta_generic_to_shared(&sm.kv[stage][row][col]);
                const char * src = K + (16*t + row)*nbk1 + col*16;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" : : "r"(dst), "l"(src), "r"(bytes) : "memory");
            }
            cp_async_commit_group();
            return t;
        }
        return end;
    };

    int stage = 0;
    int t = load_next(stage, start);
    fragment q[9];
#pragma unroll
    for (int j = 0; j < 9; ++j) {
#pragma unroll
        for (int i = 0; i < fragment::ne; ++i) {
            const int h = group*16 + fragment::get_i(i);
            if (h < heads) {
                const float2 x = Q[h*sq2 + slice*72 + j*8 + fragment::get_j(i)];
                q[j].x[i] = __floats2half2_rn(x.x*(scale*log2e), x.y*(scale*log2e));
            } else {
                q[j].x[i] = __float2half2_rn(0.0f);
            }
        }
    }

    accum out[8];
    float mx[2] = { -INFINITY, -INFINITY };
    float sum[2] = {};
    while (t < end) {
        const int next = load_next(stage ^ 1, t + 1);
        if (next < end) {
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();

        const half2 * kv = reinterpret_cast<const half2 *>(sm.kv[stage]);
        accum score;
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            fragment k;
            load_ldmatrix(k, kv + slice*72 + j*8, stride);
            mma(score, q[j], k);
        }
#pragma unroll
        for (int i = 0; i < accum::ne; ++i) {
            sm.scores[warp][i][lane] = score.x[i];
        }
        __syncthreads();

        fragment p;
        float alpha[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float s[4];
            float top = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int i = 2*r + 4*(j/2) + j%2;
                float x = 0.0f;
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    x += sm.scores[group*4 + w][i][lane];
                }
                s[j] = x + sm.mask[stage][accum::get_j(i)];
                top = fmaxf(top, s[j]);
            }
            top = fmaxf(mx[r], warp_reduce_max<4>(top));
            alpha[r] = exp2f(mx[r] - top);
            mx[r] = top;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                s[j] = exp2f(s[j] - top);
            }
            sum[r] = sum[r]*alpha[r] + warp_reduce_sum<4>((s[0] + s[1]) + (s[2] + s[3]));
            p.x[r]     = __floats2half2_rn(s[0], s[1]);
            p.x[r + 2] = __floats2half2_rn(s[2], s[3]);
        }

#pragma unroll
        for (int j = 0; j < 8; ++j) {
            fragment v;
            load_ldmatrix_trans(v, kv + slice*64 + j*8, stride);
#pragma unroll
            for (int i = 0; i < accum::ne; ++i) {
                out[j].x[i] *= alpha[(i/2)%2];
            }
            mma(out[j], p, v);
        }
        __syncthreads();
        stage ^= 1;
        t = next;
    }

#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int h = group*16 + accum::get_i(2*r);
        if (h < heads) {
            const size_t slot = (size_t(seq)*heads + h)*gridDim.x + blockIdx.x;
            const float norm = sum[r] > 0.0f ? 1.0f/sum[r] : 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const int i = 2*r + 4*c;
                    const int d = slice*64 + j*8 + accum::get_j(i)/2;
                    parts[slot*256 + d] = make_float2(out[j].x[i]*norm, out[j].x[i + 1]*norm);
                }
            }
            if (slice == 0 && lane%4 == 0) {
                meta[slot] = make_float2(mx[r], sum[r]);
            }
        }
    }
    ggml_cuda_pdl_lc();
#else
    GGML_UNUSED_VARS(Q, K, mask, parts, meta, sq2, sq3, nbk1, nbk3, sm3, heads, ntiles, tiles_per_split, scale);
    NO_DEVICE_CODE;
#endif // defined(AMPERE_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE)
}

__launch_bounds__(256, 1)
static __global__ void flash_attn_mla_combine(const float2 * parts, const float2 * meta, float2 * dst, int splits) {
    ggml_cuda_pdl_sync();
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int tid = threadIdx.x;
    static_assert(warp_size <= MLA_MAX_SPLITS && MLA_MAX_SPLITS <= 2*warp_size, "bad split count");
    const size_t base = size_t(blockIdx.x)*splits;
    __shared__ float weights[MLA_MAX_SPLITS];

    if (tid < warp_size) {
        const float2 empty = make_float2(-INFINITY, 0.0f);
        const float2 a = tid < splits ? meta[base + tid] : empty;
        const float2 b = tid + warp_size < splits ? meta[base + tid + warp_size] : empty;
        const float top = warp_reduce_max(fmaxf(a.x, b.x));
        const float wa = a.y > 0.0f ? a.y*exp2f(a.x - top) : 0.0f;
        const float wb = b.y > 0.0f ? b.y*exp2f(b.x - top) : 0.0f;
        const float sum = warp_reduce_sum(wa + wb);
        weights[tid] = fattn_normalize(wa, sum);
        if (tid + warp_size < splits) {
            weights[tid + warp_size] = fattn_normalize(wb, sum);
        }
    }
    __syncthreads();

    float2 acc = make_float2(0.0f, 0.0f);
    for (int s = 0; s < splits; ++s) {
        const float2 v = parts[(base + s)*256 + tid];
        acc.x += weights[s]*v.x;
        acc.y += weights[s]*v.y;
    }
    dst[size_t(blockIdx.x)*256 + tid] = acc;
    ggml_cuda_pdl_lc();
}

static bool ggml_cuda_flash_attn_mla_decode(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const auto & dev = ggml_cuda_info().devices[ctx.device];
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    if (!ampere_mma_available(dev.cc) || !cp_async_available(dev.cc) || dev.smpb < sizeof(mla_shared) ||
            Q->ne[1] != 1 || Q->ne[2] <= 16 || Q->ne[2] > 32 || Q->ne[3] < 1 || Q->ne[3] > 65535 ||
            K->ne[2] != 1 || K->ne[1] <= 0 || K->ne[1] > INT32_MAX || K->ne[1]%16 != 0 ||
            K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16 || K->data != V->data || !ggml_are_same_stride(K, V) ||
            Q->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) ||
            Q->nb[0] != sizeof(float) || K->nb[0] != sizeof(half) || !ggml_cuda_is_aligned(Q, 8) ||
            !ggml_cuda_is_aligned(K, 16) || K->nb[1] % 16 != 0 || K->nb[3] % 16 != 0 || !ggml_cuda_is_aligned(dst, 8) ||
            !mask || mask->type != GGML_TYPE_F16 || mask->nb[0] != sizeof(half) || !ggml_cuda_is_aligned(mask, 2) ||
            mask->ne[0] < K->ne[1] || mask->ne[1] < 1 || mask->ne[2] != 1 || (mask->ne[3] != 1 && mask->ne[3] != Q->ne[3]) ||
            dst->src[4] || dst->src[5] || ggml_flash_attn_ext_has_bias(dst) ||
            ggml_get_op_params_f32(dst, 1) != 0.0f || ggml_get_op_params_f32(dst, 2) != 0.0f || ggml_get_op_params_i32(dst, 4) != 0) {
        return false;
    }

    const int heads = Q->ne[2];
    const int nseq = Q->ne[3];
    const int ntiles = K->ne[1]/16;
    static thread_local int l2_bytes[GGML_CUDA_MAX_DEVICES] = {};
    if (l2_bytes[ctx.device] == 0) {
        CUDA_CHECK(cudaDeviceGetAttribute(&l2_bytes[ctx.device], cudaDevAttrL2CacheSize, dev.physical_device));
    }

    // Target one block per SM and reserve at most half the L2 for partial outputs.
    const size_t bytes_per_split = size_t(nseq)*heads*512*sizeof(float);
    const int l2_limit = l2_bytes[ctx.device]/2/bytes_per_split;
    const int limit = std::min({ MLA_MAX_SPLITS, (ntiles + 3)/4, (dev.nsm + nseq - 1)/nseq, l2_limit });
    if (limit < 2) {
        return false;
    }
    const int tiles_per_split = (ntiles + limit - 1)/limit;
    const int splits = (ntiles + tiles_per_split - 1)/tiles_per_split;
    const size_t slots = size_t(nseq)*heads*splits;
    ggml_cuda_pool_alloc<float2> parts(ctx.pool(), slots*256);
    ggml_cuda_pool_alloc<float2> meta(ctx.pool(), slots);

    const ggml_cuda_kernel_launch_params split_params(dim3(splits, nseq), dim3(dev.warp_size, 8), 0, ctx.stream());
    ggml_cuda_kernel_launch(flash_attn_mla_split, split_params,
        (const float2 *) Q->data, (const char *) K->data, (const half *) mask->data, parts.get(), meta.get(),
        Q->nb[2]/sizeof(float2), Q->nb[3]/sizeof(float2), K->nb[1], K->nb[3], mask->ne[3] == 1 ? 0 : mask->nb[3]/sizeof(half),
        heads, ntiles, tiles_per_split, ggml_get_op_params_f32(dst, 0));
    CUDA_CHECK(cudaGetLastError());

    const ggml_cuda_kernel_launch_params combine_params(dim3(heads*nseq), dim3(256), 0, ctx.stream());
    ggml_cuda_kernel_launch(flash_attn_mla_combine, combine_params, parts.get(), meta.get(), (float2 *) dst->data, splits);
    CUDA_CHECK(cudaGetLastError());
    return true;
}
#endif // defined(FLASH_ATTN_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

template <ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_head_size(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * KQV  = dst;
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    switch (Q->ne[0]) {
        case 40:
            GGML_ASSERT(V->ne[0] == 40);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 40,  40, type_K, type_V>(ctx, dst);
            break;
        case 64:
            GGML_ASSERT(V->ne[0] == 64);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 64,  64, type_K, type_V>(ctx, dst);
            break;
        case 72:
            GGML_ASSERT(V->ne[0] == 72);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 72,  72, type_K, type_V>(ctx, dst);
            break;
        case 80:
            GGML_ASSERT(V->ne[0] == 80);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 80,  80, type_K, type_V>(ctx, dst);
            break;
        case 96:
            GGML_ASSERT(V->ne[0] == 96);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 96,  96, type_K, type_V>(ctx, dst);
            break;
        case 112:
            GGML_ASSERT(V->ne[0] == 112);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<112, 112, type_K, type_V>(ctx, dst);
            break;
        case 128:
            GGML_ASSERT(V->ne[0] == 128);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<128, 128, type_K, type_V>(ctx, dst);
            break;
        case 192: {
            // MiMo-V2.5 / V2.5-Pro / V2-Flash: gqa_ratio is 8 (SWA) or 16 (full attn)
            GGML_ASSERT(V->ne[0] == 128);
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));
            const bool use_gqa_opt = mask && max_bias == 0.0f;
            GGML_ASSERT(use_gqa_opt);
            GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
            const int gqa_ratio = Q->ne[2] / K->ne[2];
            if (gqa_ratio % 16 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<192, 128, 16, type_K, type_V>(ctx, dst);
            } else {
                GGML_ASSERT(gqa_ratio % 8 == 0);
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<192, 128,  8, type_K, type_V>(ctx, dst);
            }
        } break;
        case 256:
            GGML_ASSERT(V->ne[0] == 256);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<256, 256, type_K, type_V>(ctx, dst);
            break;
        case 320:
            // For Mistral Small 4, go straight to the ncols1 switch (ncols2=32-only build).
            GGML_ASSERT(V->ne[0] == 256);
            {
                float max_bias = 0.0f;
                memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

                const bool use_gqa_opt = mask && max_bias == 0.0f;
                GGML_ASSERT(use_gqa_opt);
                GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
                const int gqa_ratio = Q->ne[2] / K->ne[2];
                GGML_ASSERT(gqa_ratio % 32 == 0);

                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<320, 256, 32, type_K, type_V>(ctx, dst);
            }
            break;
        case 512:
            GGML_ASSERT(V->ne[0] == 512);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<512, 512, type_K, type_V>(ctx, dst);
            break;
        case 576: {
            // For Deepseek, go straight to the ncols1 switch to avoid compiling unnecessary kernels.
            GGML_ASSERT(V->ne[0] == 512);
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

            const bool use_gqa_opt = mask && max_bias == 0.0f;
            GGML_ASSERT(use_gqa_opt);

            GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
            const int gqa_ratio = Q->ne[2] / K->ne[2];
#if defined(FLASH_ATTN_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            if (ggml_cuda_flash_attn_mla_decode(ctx, dst)) {
                break;
            }
#endif // defined(FLASH_ATTN_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            if (amd_mfma_available(cc) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 16)) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
            } else if (gqa_ratio == 20 && GGML_CUDA_CC_IS_NVIDIA(cc)) { // GLM 4.7 Flash
                if (cc >= GGML_CUDA_CC_GB10) {
                    if (Q->ne[1] <= 8) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_BLACKWELL) {
                    if (Q->ne[1] <= 4 && K->ne[1] >= 65536) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    if (Q->ne[1] <= 4) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_TURING) {
                    if (Q->ne[1] <= 4) {
                        if (K->ne[1] <= 16384) {
                            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
                            break;
                        }
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 32, type_K, type_V>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
                    break;
                }
                // Volta:
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4, type_K, type_V>(ctx, dst);
            } else if (gqa_ratio % 16 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16, type_K, type_V>(ctx, dst);
            } else {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512,  4, type_K, type_V>(ctx, dst);
            }
        } break;
        default:
            GGML_ABORT("fatal error");
    }
}

static void ggml_cuda_flash_attn_ext_mma_f16(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    if constexpr (GGML_CUDA_FA_F16_F16) {
        if (K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16) {
#if defined(FLASH_ATTN_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            const ggml_tensor * Q = dst->src[0];
            if (Q->ne[1] >= 128) {
                const auto & dev = ggml_cuda_info().devices[ctx.device];
                const int64_t gqa = Q->ne[2] / K->ne[2];
                // The MMA path groups GQA heads without padding when gqa is a power of 2; prefill does not group, so it loses there on discrete GPUs.
                const bool skip_prefill = dev.type != GGML_BACKEND_DEVICE_TYPE_IGPU && gqa > 1 && (gqa & (gqa - 1)) == 0;
                const int min_rows = skip_prefill ? 0 : fattn_band_min_rows(dev.cc, Q->ne[0], gqa);
                if (min_rows && Q->ne[1] >= min_rows && ggml_cuda_flash_attn_prefill(ctx, dst)) {
                    return;
                }
            }
#endif
            ggml_cuda_flash_attn_ext_mma_f16_switch_head_size<GGML_TYPE_F16, GGML_TYPE_F16>(ctx, dst);
            return;
        }
    }

    // Fallback: convert K and V to F16.
    ggml_cuda_flash_attn_ext_mma_f16_switch_head_size<GGML_TYPE_F16, GGML_TYPE_F16>(ctx, dst);
}

#define FATTN_VEC_CASE(D, type_K_case, type_V_case)                                                                                \
    if constexpr (GGML_CUDA_FA_##type_K_case##_##type_V_case) {                                                                    \
        if (head_size == (D) && type_K == GGML_TYPE_##type_K_case && type_V == GGML_TYPE_##type_V_case) {                          \
            return ggml_cuda_flash_attn_ext_vec_case<D, GGML_TYPE_##type_K_case, GGML_TYPE_##type_V_case>;                         \
        }                                                                                                                          \
    }                                                                                                                              \

#define FATTN_VEC_CASES_ALL_D(type_K_case, type_V_case) \
    FATTN_VEC_CASE( 64, type_K_case, type_V_case)       \
    FATTN_VEC_CASE(128, type_K_case, type_V_case)       \
    FATTN_VEC_CASE(256, type_K_case, type_V_case)       \

typedef void (* fattn_vec_case_t)(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Vector kernel for the given head size and K/V types, nullptr if its template instance was not compiled:
static fattn_vec_case_t ggml_cuda_get_fattn_vec_case(const int64_t head_size, const ggml_type type_K_in, const ggml_type type_V_in) {
    const ggml_type type_K = type_K_in == GGML_TYPE_F32 ? GGML_TYPE_F16 : type_K_in;
    const ggml_type type_V = type_V_in == GGML_TYPE_F32 ? GGML_TYPE_F16 : type_V_in;
    FATTN_VEC_CASES_ALL_D(F16,  F16)
    FATTN_VEC_CASES_ALL_D(Q4_0, F16)
    FATTN_VEC_CASES_ALL_D(Q4_1, F16)
    FATTN_VEC_CASES_ALL_D(Q5_0, F16)
    FATTN_VEC_CASES_ALL_D(Q5_1, F16)
    FATTN_VEC_CASES_ALL_D(Q8_0, F16)
    FATTN_VEC_CASES_ALL_D(BF16, F16)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, F16)

    FATTN_VEC_CASES_ALL_D(F16,  Q4_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q4_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q4_0)

    FATTN_VEC_CASES_ALL_D(F16,  Q4_1)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(BF16, Q4_1)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q4_1)

    FATTN_VEC_CASES_ALL_D(F16,  Q5_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q5_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q5_0)

    FATTN_VEC_CASES_ALL_D(F16,  Q5_1)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(BF16, Q5_1)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q5_1)

    FATTN_VEC_CASES_ALL_D(F16,  Q8_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q8_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q8_0)

    FATTN_VEC_CASES_ALL_D(F16,  BF16)
    FATTN_VEC_CASES_ALL_D(Q4_0, BF16)
    FATTN_VEC_CASES_ALL_D(Q4_1, BF16)
    FATTN_VEC_CASES_ALL_D(Q5_0, BF16)
    FATTN_VEC_CASES_ALL_D(Q5_1, BF16)
    FATTN_VEC_CASES_ALL_D(Q8_0, BF16)
    FATTN_VEC_CASES_ALL_D(BF16, BF16)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, BF16)

    FATTN_VEC_CASES_ALL_D(F16, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q4_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q4_1, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q5_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q5_1, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q8_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(BF16, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, F8_E4M3)

    return nullptr;
}

static void ggml_cuda_flash_attn_ext_vec(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    fattn_vec_case_t vec_case = ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type);
    if (vec_case == nullptr) {
        static bool warned = false;
        if (!warned) {
            GGML_LOG_WARN("%s: no FlashAttention vector kernel compiled for K/V types %s-%s, converting K and V to f16 instead (slow). "
                "Add \"%s-%s\" to GGML_CUDA_FA_QUANTS to compile it.\n",
                __func__, ggml_type_name(K->type), ggml_type_name(V->type), ggml_type_name(K->type), ggml_type_name(V->type));
            warned = true;
        }
        vec_case = ggml_cuda_get_fattn_vec_case(Q->ne[0], GGML_TYPE_F16, GGML_TYPE_F16);
    }
    GGML_ASSERT(vec_case != nullptr);
    vec_case(ctx, dst);
}

// Best FlashAttention kernel for a specific GPU:
enum best_fattn_kernel {
    BEST_FATTN_KERNEL_NONE    =   0,
    BEST_FATTN_KERNEL_TILE    = 200,
    BEST_FATTN_KERNEL_VEC     = 100,
    BEST_FATTN_KERNEL_MMA_F16 = 400,
};

// K/V types for which there is a vector kernel template instance, other kernels convert these to f16:
static bool ggml_cuda_fattn_kv_type_supported(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_F8_E4M3:
            return true;
        default:
            return false;
    }
}

static best_fattn_kernel ggml_cuda_get_best_fattn_kernel(const int device, const ggml_tensor * dst) {
#ifndef FLASH_ATTN_AVAILABLE
    GGML_UNUSED(device); GGML_UNUSED(dst);
    return BEST_FATTN_KERNEL_NONE;
#endif// FLASH_ATTN_AVAILABLE

    const ggml_tensor * KQV   = dst;
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * kv_rows = dst->src[5];

    if (ggml_flash_attn_ext_has_bias(dst) && !ggml_flash_attn_ext_bias_is_indexed(dst)) {
        return BEST_FATTN_KERNEL_NONE;
    }

    // with kv_rows the kernel iterates over the mask columns
    const int64_t n_kv = kv_rows ? kv_rows->ne[0] : K->ne[1];

    const int gqa_ratio = Q->ne[2] / K->ne[2];
    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    // The effective batch size for the kernel can be increased by gqa_ratio.
    // The kernel versions without this optimization are also used for ALiBi, if there is no mask, if the mask has a head dimension,
    //     or if the KV cache is not padded,
    // D512 has no single-column MMA kernel. A partial two-head group can handle the prefill fallback.
    const bool single_head_prefill = K->ne[0] == 512 && gqa_ratio == 1 && Q->ne[1] >= 128 &&
            K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16 && ampere_mma_available(ggml_cuda_info().devices[device].cc);
    bool gqa_opt_applies = (gqa_ratio >= 2 || single_head_prefill) && mask && mask->ne[2] == 1 && max_bias == 0.0f && n_kv % FATTN_KQ_STRIDE == 0;
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                gqa_opt_applies = false;
                break;
            }
        }
    }

    const int cc = ggml_cuda_info().devices[device].cc;

    switch (K->ne[0]) {
        case  40:
        case  64:
        case  72:
        case  80:
        case  96:
        case 128:
        case 112:
        case 256:
            if (V->ne[0] != K->ne[0]) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 192:
            if (V->ne[0] != 128 || !gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (gqa_ratio % 8 != 0) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 320:
            if (V->ne[0] != 256 || !gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (gqa_ratio % 32 != 0) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 512:
            if (V->ne[0] != K->ne[0]) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (!gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 576:
            if (V->ne[0] != 512) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (!gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        default:
            return BEST_FATTN_KERNEL_NONE;
    }

    if (!ggml_cuda_fattn_kv_type_supported(K->type) || !ggml_cuda_fattn_kv_type_supported(V->type)) {
        return BEST_FATTN_KERNEL_NONE;
    }

    // the tile and vec kernels implement the indexed bias, the mma kernel does not
    if (ggml_flash_attn_ext_bias_is_indexed(dst)) {
        float logit_softcap;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));
        if (Q->ne[0] != 128 && !(Q->ne[0] == 64 && logit_softcap == 0.0f)) {
            return BEST_FATTN_KERNEL_NONE;
        }
        if (logit_softcap == 0.0f && Q->ne[1] == 1 && n_kv % FATTN_KQ_STRIDE == 0 &&
                ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type)) {
            return BEST_FATTN_KERNEL_VEC;
        }
        return BEST_FATTN_KERNEL_TILE;
    }

    if (mask && mask->ne[2] != 1) {
        // the kv_rows mask is compacted per sequence, it has no head dimension
        if (kv_rows) {
            return BEST_FATTN_KERNEL_NONE;
        }
        // the logit softcap kernels are compiled for these head sizes only
        float logit_softcap;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));
        if (logit_softcap != 0.0f && Q->ne[0] != 128 && Q->ne[0] != 256) {
            return BEST_FATTN_KERNEL_NONE;
        }
    }

    // without a bias only the MMA and vec kernels read K/V through kv_rows
    if (kv_rows) {
        if (!(GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc) && mask)) {
            return BEST_FATTN_KERNEL_NONE;
        }
        float logit_softcap = 0.0f;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));

        // the vec kernel reads quantized/bf16/f8 K/V in place, the MMA kernel would convert the whole cache to f16
        // only for K/V pairs with a compiled vec kernel, the f16 fallback of the vec kernel also converts the whole cache
        const bool vec_rows = n_kv % FATTN_KQ_STRIDE == 0 &&
            (K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16) && K->type != GGML_TYPE_F32 && V->type != GGML_TYPE_F32 &&
            Q->ne[1] == 1 && logit_softcap == 0.0f && ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type) != nullptr;
        if (vec_rows) {
            return BEST_FATTN_KERNEL_VEC;
        }
        return Q->ne[0] != 40 && Q->ne[0] != 72 ? BEST_FATTN_KERNEL_MMA_F16 : BEST_FATTN_KERNEL_NONE;
    }

    // On RDNA4 and RDNA3 the tile kernel is used for q4_0 and q8_0 K/V with GQA and few Q columns, its configs were tuned on RDNA4.
    if ((GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_RDNA3(cc)) && ggml_cuda_flash_attn_ext_tile_shall_use_quant(cc, dst)) {
        return BEST_FATTN_KERNEL_TILE;
    }

    // For small batch sizes the vector kernel may be preferable over the kernels optimized for large batch sizes:
    // 192 satisfies % 64 == 0 but has no vec instance (DKQ != DV); force it onto the MMA path.
    const bool can_use_vector_kernel = Q->ne[0] <= 256 && Q->ne[0] % 64 == 0 && Q->ne[0] != 192 && K->ne[1] % FATTN_KQ_STRIDE == 0;

    // If Turing tensor cores are available, use them:
    if (turing_mma_available(cc)) {
        if (can_use_vector_kernel) {
            const bool quantized = ggml_is_quantized(K->type) || ggml_is_quantized(V->type);

            // the sparse gather exists only in the MMA kernel: (DKQ, DV, 1, 8) with GQA > 4, a quantized K/V needs a row converter
            const bool sparse_decode = gqa_opt_applies && gqa_ratio > 4 &&
                (!quantized || (ggml_get_to_fp16_rows_cuda(K->type) && ggml_get_to_fp16_rows_cuda(V->type))) &&
                ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(K->ne[0], V->ne[0], 1, 8) &&
                ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 8);
            if (!quantized) {
                if (!sparse_decode && cc >= GGML_CUDA_CC_ADA_LOVELACE && Q->ne[1] == 1 && Q->ne[3] == 1 &&
                        !(gqa_ratio > 4 && (Q->ne[0] >= 256 || K->ne[1] >= 8192))) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            } else if (!sparse_decode) {
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    if (Q->ne[1] <= 2) {
                        return BEST_FATTN_KERNEL_VEC;
                    }
                } else {
                    if (Q->ne[1] == 1) {
                        return BEST_FATTN_KERNEL_VEC;
                    }
                }
            }
            if (!gqa_opt_applies && Q->ne[1] == 1) {
                return BEST_FATTN_KERNEL_VEC;
            }
        }
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    const int ncols2 = ggml_cuda_flash_attn_ext_mma_f16_get_ncols2(cc, dst);

    // the tile kernel for DKQ=576 only has the ncols2 = 4 and 16 variants
    const best_fattn_kernel tile_kernel = Q->ne[0] == 576 && gqa_ratio % 4 != 0 ? BEST_FATTN_KERNEL_NONE : BEST_FATTN_KERNEL_TILE;

    if (volta_mma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
        if (can_use_vector_kernel && Q->ne[1] * ncols2 <= 2) {
            return BEST_FATTN_KERNEL_VEC;
        }
        if (Q->ne[1] * ncols2 <= 16) {
            return tile_kernel; // On Volta tensor cores are only faster for sufficiently large matrices.
        }
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // On CDNA, the sparse MMA kernel is used for DKQ=576 regardless of the head size heuristics.
    if (amd_mfma_available(cc) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 16)) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // AMD MFMA needs a certain minimum batch size to outscale the tile kernel for large head sizes.
    if (amd_mfma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
        if ((Q->ne[0] <= 64 && Q->ne[1] * ncols2 > 8)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if ((Q->ne[0] <= 128 && Q->ne[1] * ncols2 > 16)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if ((Q->ne[0] <= 256 && Q->ne[1] * ncols2 > 64)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if (Q->ne[0] > 256 && gqa_opt_applies && Q->ne[1] * ncols2 > 128) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
    }

    // AMD WMMA is faster than the tile kernel if the wide tiles with high arithmetic intensity can be utilized.
    if ((amd_wmma_available(cc) && gqa_opt_applies && Q->ne[0] <= 256) && Q->ne[0] != 40 && Q->ne[0] != 72 &&
            Q->ne[1] * ncols2 > (Q->ne[0] <= 128 ? 8 : 16)) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // Mask-less attention with many queries (e.g. vision encoders) cannot use the GQA tiles above.
    // The WMMA kernel is still much faster than the tile kernel for this case:
    if (amd_wmma_available(cc) && !mask && Q->ne[0] <= 256 && Q->ne[1] >= 128) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // If there are no tensor cores available, use the generic tile kernel:
    if (can_use_vector_kernel) {
        if (!ggml_is_quantized(K->type) && !ggml_is_quantized(V->type)) {
            if (Q->ne[1] == 1) {
                if (!gqa_opt_applies) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            }
        } else {
            if (Q->ne[1] <= 2) {
                return BEST_FATTN_KERNEL_VEC;
            }
        }
    }
    return tile_kernel;
}

size_t ggml_cuda_flash_attn_ext_get_alloc_size(int device, const ggml_tensor * dst) {
    GGML_ASSERT(dst->op == GGML_OP_FLASH_ATTN_EXT);

    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    GGML_ASSERT(K != nullptr);
    GGML_ASSERT(V != nullptr);

    const best_fattn_kernel kernel = ggml_cuda_get_best_fattn_kernel(device, dst);

    bool need_f16_K = false;
    bool need_f16_V = false;

    switch (kernel) {
        case BEST_FATTN_KERNEL_TILE:
            need_f16_K = !ggml_cuda_flash_attn_ext_tile_can_use_quant(ggml_cuda_info().devices[device].cc, dst);
            need_f16_V = need_f16_K;
            break;
        case BEST_FATTN_KERNEL_MMA_F16:
            need_f16_K = true;
            need_f16_V = true;
            break;
        case BEST_FATTN_KERNEL_VEC: {
            const bool f16_fallback = ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type) == nullptr;
            need_f16_K = K->type == GGML_TYPE_F32 || f16_fallback;
            need_f16_V = V->type == GGML_TYPE_F32 || f16_fallback;
        } break;
        case BEST_FATTN_KERNEL_NONE:
            break;
    }

    const ggml_cuda_flash_attn_ext_f16_extra_data f16_extra =
        ggml_cuda_flash_attn_ext_get_f16_extra_data(dst, need_f16_K, need_f16_V);

    return f16_extra.end - (uintptr_t) dst->data;
}

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_set_device(ctx.device);
    switch (ggml_cuda_get_best_fattn_kernel(ggml_cuda_get_device(), dst)) {
        case BEST_FATTN_KERNEL_NONE:
            GGML_ABORT("fatal error");
        case BEST_FATTN_KERNEL_TILE:
            ggml_cuda_flash_attn_ext_tile(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_VEC:
            ggml_cuda_flash_attn_ext_vec(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_MMA_F16:
            ggml_cuda_flash_attn_ext_mma_f16(ctx, dst);
            break;
    }
}

bool ggml_cuda_flash_attn_ext_supported(int device, const ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    if (Q->type == GGML_TYPE_F16) {
        // The D512 MMA reader uses a negative token stride to mark half queries.
        return Q->ne[0] == 512 && Q->nb[1] > 0 && ggml_cuda_is_aligned(Q, sizeof(float2)) &&
            Q->nb[1]/sizeof(float2) <= INT32_MAX && Q->nb[2]/sizeof(float2) <= INT32_MAX && Q->nb[3]/sizeof(float2) <= INT32_MAX &&
            ggml_nbytes(Q)/sizeof(float2) <= INT32_MAX && ggml_cuda_get_best_fattn_kernel(device, dst) == BEST_FATTN_KERNEL_MMA_F16;
    }
    return ggml_cuda_get_best_fattn_kernel(device, dst) != BEST_FATTN_KERNEL_NONE;
}
