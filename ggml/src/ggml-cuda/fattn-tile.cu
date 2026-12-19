#include "common.cuh"
#include "fattn.cuh"
#include "fattn-tile.cuh"

#if defined(FLASH_ATTN_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
struct fattn_bias_factored {
    const float4  * w;
    const float4  * r;
    const float   * s;
    const int32_t * idx;
    int64_t extent;
    int64_t n_heads;
    int64_t n_keys;

    static fattn_bias_factored make(const ggml_tensor * bias, const ggml_tensor * idx) {
        const ggml_tensor * mm = bias->src[0];
        return { (const float4 *) mm->src[0]->src[0]->data, (const float4 *) mm->src[1]->data,
                 (const float *) bias->src[1]->data, (const int32_t *) idx->data,
                 bias->ne[0] - 1, bias->ne[1], idx->ne[0] };
    }

    __device__ fattn_bias_factored for_head(int64_t first_query, int head) const {
        const int64_t col = first_query*n_heads + head;
        return { w, r + 4*col, s + col, idx + first_query*n_keys, extent, n_heads, n_keys };
    }

    __device__ float add(float mask, int query, int key) const {
        const int64_t bin = idx[query*n_keys + key];
        if (bin < 0 || bin > extent) {
            return mask;
        }
        const int64_t col = query*n_heads;
        float acc = 0.0f;
        // the last bin is the zero row of PAD; it still subtracts the query sink
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float4 wk = bin < extent ? w[4*bin + k] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const float4 rk = r[4*col + k];
            acc += wk.x*rk.x;
            acc += wk.y*rk.y;
            acc += wk.z*rk.z;
            acc += wk.w*rk.w;
        }
        return mask + __fsub_rn(acc, s[col]);
    }
};

void ggml_cuda_flash_attn_ext_factored(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const auto & info = ggml_cuda_info().devices[ctx.device];
    constexpr int cols = 32;
    constexpr ggml_type f16 = GGML_TYPE_F16;
    const int nwarps = ggml_cuda_fattn_tile_get_nthreads(f16, f16, 128, 128, cols, info.cc) / info.warp_size;
    const int nbatch = ggml_cuda_fattn_tile_get_nbatch_fa(f16, f16, 128, 128, cols, info.cc);
    fattn_kernel_bias_t<fattn_bias_factored> kernel = flash_attn_tile<128, 128, cols, 1, false, true, f16, f16, false, false, fattn_bias_factored>;
    launch_fattn<128, cols, 1, half2, half2>(ctx, dst, kernel, nwarps, 0, nbatch, true, true, false, false, info.warp_size);
}
#endif

template <ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_tile_switch_head_size(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    switch (K->ne[0]) {
        case  40: {
            if constexpr (type_K == GGML_TYPE_F16 && type_V == GGML_TYPE_F16) {
                GGML_ASSERT(V->ne[0] == K->ne[0]);
                ggml_cuda_flash_attn_ext_tile_case< 40,  40, type_K, type_V>(ctx, dst);
            } else {
                GGML_ABORT("Unsupported head size");
            }
        } break;
        case  64: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case< 64,  64, type_K, type_V>(ctx, dst);
        } break;
        case  72: {
            if constexpr (type_K == GGML_TYPE_F16 && type_V == GGML_TYPE_F16) {
                GGML_ASSERT(V->ne[0] == K->ne[0]);
                ggml_cuda_flash_attn_ext_tile_case< 72,  72, type_K, type_V>(ctx, dst);
            } else {
                GGML_ABORT("Unsupported head size");
            }
        } break;
        case  80: {
            if constexpr (type_K == GGML_TYPE_F16 && type_V == GGML_TYPE_F16) {
                GGML_ASSERT(V->ne[0] == K->ne[0]);
                ggml_cuda_flash_attn_ext_tile_case< 80,  80, type_K, type_V>(ctx, dst);
            } else {
                GGML_ABORT("Unsupported head size");
            }
        } break;
        case  96: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case< 96,  96, type_K, type_V>(ctx, dst);
        } break;
        case 112: {
            if constexpr (type_K == GGML_TYPE_F16 && type_V == GGML_TYPE_F16) {
                GGML_ASSERT(V->ne[0] == K->ne[0]);
                ggml_cuda_flash_attn_ext_tile_case<112, 112, type_K, type_V>(ctx, dst);
            } else {
                GGML_ABORT("Unsupported head size");
            }
        } break;
        case 128: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case<128, 128, type_K, type_V>(ctx, dst);
        } break;
        case 192: {
            GGML_ASSERT(V->ne[0] == 128);
            ggml_cuda_flash_attn_ext_tile_case<192, 128, type_K, type_V>(ctx, dst);
        } break;
        case 256: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case<256, 256, type_K, type_V>(ctx, dst);
        } break;
        case 320: {
            GGML_ASSERT(V->ne[0] == 256);
            ggml_cuda_flash_attn_ext_tile_case<320, 256, type_K, type_V>(ctx, dst);
        } break;
        case 512: {
            GGML_ASSERT(V->ne[0] == K->ne[0]);
            ggml_cuda_flash_attn_ext_tile_case<512, 512, type_K, type_V>(ctx, dst);
        } break;
        case 576: {
            GGML_ASSERT(V->ne[0] == 512);
            ggml_cuda_flash_attn_ext_tile_case<576, 512, type_K, type_V>(ctx, dst);
        } break;
        default:
            GGML_ABORT("Unsupported head size");
    }
}

// The kernel reads K and V as they are if it is compiled for their types and Q has few columns per KV head,
// otherwise they are converted to FP16 on the host.
// Quantized data is read in whole blocks. Sparse attention is only implemented for FP16 data.
bool ggml_cuda_flash_attn_ext_tile_can_use_quant(const int cc, const ggml_tensor * dst) {
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    const bool compiled = (GGML_CUDA_FA_Q4_0_Q4_0 && K->type == GGML_TYPE_Q4_0 && V->type == GGML_TYPE_Q4_0) ||
                          (GGML_CUDA_FA_Q8_0_Q8_0 && K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q8_0);
    if (!compiled || K->ne[0] % ggml_blck_size(K->type) != 0 || V->ne[0] % ggml_blck_size(V->type) != 0) {
        return false;
    }

#ifdef GGML_USE_HIP
    return !ggml_cuda_flash_attn_ext_tile_shall_use_sparse(cc, dst, K->ne[0], V->ne[0]);
#else
    GGML_UNUSED(cc);
    return true;
#endif // GGML_USE_HIP
}

// Whether the tile kernel is preferred over the vector and WMMA kernels for quantized K/V data, the caller checks the GPU.
bool ggml_cuda_flash_attn_ext_tile_shall_use_quant(const int cc, const ggml_tensor * dst) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * mask = dst->src[3];

    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    if (!ggml_cuda_flash_attn_ext_tile_can_use_quant(cc, dst) || logit_softcap != 0.0f) {
        return false;
    }

    // With many Q columns per KV head, dequantizing K/V in each tile can be slower than converting them to FP16 once.
    if (Q->ne[1]*(Q->ne[2]/K->ne[2]) > 64) {
        return false;
    }

    // Q columns per block as in launch_fattn_tile_switch_ncols2 and launch_fattn_tile_switch_ncols1.
    const int  gqa_ratio   = Q->ne[2] / K->ne[2];
    const bool use_gqa_opt = mask && mask->ne[2] == 1 && max_bias == 0.0f && K->ne[1] % FATTN_KQ_STRIDE == 0;
    const int  ncols2      = !use_gqa_opt ? 1 : gqa_ratio % 8 == 0 ? 8 : gqa_ratio % 4 == 0 ? 4 : gqa_ratio % 2 == 0 ? 2 : 1;
    int ncols = std::max(ncols2, 2);
    while (ncols < 64 && ncols < Q->ne[1]*ncols2) {
        ncols *= 2;
    }

    // Not without GQA optimizations, for 32 Q columns with ncols2 < 8 or for 4 Q columns with ncols2 == 2.
    if (ncols2 < 2 || (ncols == 32 && ncols2 < 8) || (ncols == 4 && ncols2 == 2)) {
        return false;
    }

    // Head size 64 with 4 Q columns, head sizes 128 and 256 with 4 to 32 Q columns.
    return (K->ne[0] == 64 && ncols == 4) || ((K->ne[0] == 128 || K->ne[0] == 256) && ncols >= 4 && ncols <= 32);
}

void ggml_cuda_flash_attn_ext_tile(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    if (ggml_cuda_flash_attn_ext_tile_can_use_quant(ggml_cuda_info().devices[ctx.device].cc, dst)) {
        if constexpr (GGML_CUDA_FA_Q4_0_Q4_0) {
            if (K->type == GGML_TYPE_Q4_0 && V->type == GGML_TYPE_Q4_0) {
                ggml_cuda_flash_attn_ext_tile_switch_head_size<GGML_TYPE_Q4_0, GGML_TYPE_Q4_0>(ctx, dst);
                return;
            }
        }
        if constexpr (GGML_CUDA_FA_Q8_0_Q8_0) {
            if (K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q8_0) {
                ggml_cuda_flash_attn_ext_tile_switch_head_size<GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>(ctx, dst);
                return;
            }
        }
    }

    if constexpr (GGML_CUDA_FA_F16_F16) {
        if (K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16) {
            ggml_cuda_flash_attn_ext_tile_switch_head_size<GGML_TYPE_F16, GGML_TYPE_F16>(ctx, dst);
            return;
        }
    }

    // Fallback: convert K and V to F16.
    ggml_cuda_flash_attn_ext_tile_switch_head_size<GGML_TYPE_F16, GGML_TYPE_F16>(ctx, dst);
}
