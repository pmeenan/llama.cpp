// Copyright (c) 2022, the respective contributors, as shown by the AUTHORS file (Tri Dao).
// Copyright (c) 2023-2024 Tri Dao.
// Copyright (c) 2026 llmpalooza contributors
// Adapted from FlashAttention-2 via llmp. See licenses/LICENSE-flash-attention.
#pragma once

#include "fattn-common.cuh"
#include "mma.cuh"

enum fattn_mask_class : uint8_t {
    FATTN_HIDDEN,
    FATTN_OPEN,
    FATTN_MIXED,
};

struct fattn_prefill_args {
    const float4 * q;
    const half2  * k;
    const half2  * v;
    const half2  * mask;
    const float  * sinks;
    float2       * dst;
    uint8_t      * classes;
    int rows, cells, heads, gqa, planes;
    int64_t sq1, sq2, sq3, sk2, sk3, sv2, sv3, sm3;
    int sk1, sv1;
    float scale;
};

// All heads sharing a mask plane reuse the same map of 64-row query tiles.
template<int N>
static __global__ void flash_attn_prefill_classify(fattn_prefill_args p) {
    ggml_cuda_pdl_sync();
    const int row0 = blockIdx.y*64;
    const int col0 = blockIdx.x*N;
    const half2 * mask = p.mask + int64_t(blockIdx.z)*p.sm3;
    bool hidden = true;
    bool open   = true;
#pragma unroll
    for (int i = 0; i < 64*N/8; i += 256) {
        const int j   = i + threadIdx.x;
        const int row = row0 + j/(N/8);
        const int col = col0 + 8*(j%(N/8));
        if (row < p.rows) {
            const uint4 x = *(const uint4 *) (mask + (int64_t(row)*p.cells + col)/2);
            // The only skippable half is negative infinity (0xfc00).
            hidden &= (x.x & x.y & x.z & x.w) == 0xfc00fc00u && (x.x | x.y | x.z | x.w) == 0xfc00fc00u;
            open   &= (x.x | x.y | x.z | x.w) == 0;
        }
    }
    const bool all_hidden = __syncthreads_and(hidden);
    const bool all_open   = __syncthreads_and(open);
    if (threadIdx.x == 0) {
        p.classes[(int64_t(blockIdx.z)*gridDim.y + blockIdx.y)*gridDim.x + blockIdx.x] =
            all_hidden ? FATTN_HIDDEN : all_open ? FATTN_OPEN : FATTN_MIXED;
    }
}

// Visit only live tiles, starting at the right edge of the causal window.
static __device__ __forceinline__ int fattn_prev_tile(const uint8_t * classes, int & base, uint32_t & live) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    while (!live && base > 0) {
        base -= warp_size;
        const int i = base + int(threadIdx.x);
        live = ggml_cuda_ballot(i >= 0 && classes[i] != FATTN_HIDDEN);
    }
    if (!live) {
        return -1;
    }
    const int i = warp_size - 1 - __clz(live);
    live ^= 1u << i;
    return base + i;
}

template<int D, int N>
__launch_bounds__(D == 512 ? 256 : 128, 1)
static __global__ void flash_attn_prefill(fattn_prefill_args p) {
#if defined(AMPERE_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE)
    using namespace ggml_cuda_mma;
    using frag = tile<16,  8, half2>;
    using acc  = tile<16, 16, float>;

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int parts     = D == 512 ? 2 : 1;
    constexpr int nwarps    = 4*parts;
    constexpr int nt        = nwarps*warp_size;
    constexpr int width     = D/parts;
    constexpr int stride    = D/2;

    const int tid    = threadIdx.y*warp_size + threadIdx.x;
    const int warp   = threadIdx.y%4;
    const int part   = threadIdx.y/4;
    const int row0   = (gridDim.x - 1 - blockIdx.x)*64;
    const int head   = blockIdx.y;
    const int seq    = blockIdx.z;
    const int plane  = seq%p.planes;
    const int kvhead = head/p.gqa;
    const int ntk    = p.cells/N;

    const float4 * q    = p.q + seq*p.sq3 + head*p.sq2;
    const half2  * k    = p.k + seq*p.sk3 + kvhead*p.sk2;
    const half2  * v    = p.v + seq*p.sv3 + kvhead*p.sv2;
    const half2  * mask = p.mask + plane*p.sm3;
    const uint8_t * cls = p.classes + (int64_t(plane)*gridDim.x + row0/64)*ntk;

    extern __shared__ __align__(16) half2 prefill_smem[];
    half2 * sk = prefill_smem;
    half2 * sv = sk + N*stride;

    ggml_cuda_pdl_sync();
    int base = ntk;
    uint32_t live = 0;
    int n = fattn_prev_tile(cls, base, live);

    // Stage Q through the memory used by K and V, then keep it in registers.
#pragma unroll
    for (int i = 0; i < 64*D/4; i += nt) {
        const int r = (i + tid)/(D/4);
        const int c = (i + tid)%(D/4);
        const float4 x = row0 + r < p.rows ? q[(row0 + r)*p.sq1 + c] : make_float4(0, 0, 0, 0);
        half2 * dst = swizzle<stride>(sk, r*stride + 2*c, r);
        dst[0] = make_half2(x.x, x.y);
        dst[1] = make_half2(x.z, x.w);
    }
    __syncthreads();

    frag qreg[width/16];
#pragma unroll
    for (int d = 0; d < width/16; ++d) {
        load_ldmatrix_swizzled<stride>(qreg[d], sk, warp*16*stride + part*(width/2) + d*8);
    }
    __syncthreads();

    auto load_kv = [&](const half2 * src, half2 * dst, int step, int block) {
        flash_attn_load_tile<warp_size, nwarps, N, D, stride, true, false, false, false, true, half2, half2>
            (src, dst, D/2, step, block*N, N, nullptr);
    };
    if (n >= 0) {
        load_kv(k, sk, p.sk1, n);
    }

    acc out[width/16];
    float high[2] = {-FLT_MAX, -FLT_MAX};
    float sum[2] = {};

    while (n >= 0) {
        cp_async_wait_all();
        __syncthreads();
        load_kv(v, sv, p.sv1, n);
        const int next = fattn_prev_tile(cls, base, live);
        acc scores[N/16];
#pragma unroll
        for (int d = 0; d < width/16; ++d) {
#pragma unroll
            for (int b = 0; b < N/16; ++b) {
                frag key;
                load_ldmatrix_swizzled<stride>(key, sk, b*16*stride + part*(width/2) + d*8);
                mma(scores[b], qreg[d], key);
            }
        }

        // The two D512 halves exchange their partial scores at one barrier.
        if constexpr (parts == 2) {
            float * partial = (float *) (sv + N*stride);
#pragma unroll
            for (int b = 0; b < N/16; ++b) {
#pragma unroll
                for (int l = 0; l < acc::ne; ++l) {
                    partial[(b*acc::ne + l)*nt + tid] = scores[b].x[l];
                }
            }
            __syncthreads();
#pragma unroll
            for (int b = 0; b < N/16; ++b) {
#pragma unroll
                for (int l = 0; l < acc::ne; ++l) {
                    scores[b].x[l] += partial[(b*acc::ne + l)*nt + (tid ^ (nt/2))];
                }
            }
        }

        const bool mixed = cls[n] == FATTN_MIXED;
        float peak[2] = {high[0], high[1]};
#pragma unroll
        for (int b = 0; b < N/16; ++b) {
#pragma unroll
            for (int l = 0; l < acc::ne; l += 2) {
                const int r = row0 + warp*16 + acc::get_i(l);
                const int c = n*N + b*16 + acc::get_j(l);
                float2 m = make_float2(0, 0);
                if (mixed && r < p.rows) {
                    m = __half22float2(mask[(int64_t(r)*p.cells + c)/2]);
                }
                const int u = (l/2)%2;
                scores[b].x[l + 0] = scores[b].x[l + 0]*p.scale + m.x;
                scores[b].x[l + 1] = scores[b].x[l + 1]*p.scale + m.y;
                peak[u] = fmaxf(peak[u], fmaxf(scores[b].x[l + 0], scores[b].x[l + 1]));
            }
        }

        cp_async_wait_all();
        __syncthreads();
        if (next >= 0) {
            load_kv(k, sk, p.sk1, next);
        }

        float rescale[2];
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            peak[u] = warp_reduce_max<4>(peak[u]);
            rescale[u] = __expf(high[u] - peak[u]);
            high[u] = peak[u];
            sum[u] *= rescale[u];
        }
        frag prob[N/16];
#pragma unroll
        for (int b = 0; b < N/16; ++b) {
#pragma unroll
            for (int l = 0; l < acc::ne; ++l) {
                const int u = (l/2)%2;
                scores[b].x[l] = __expf(scores[b].x[l] - high[u]);
                sum[u] += scores[b].x[l];
            }
            prob[b] = get_half2(scores[b]);
        }

#pragma unroll
        for (int d = 0; d < width/16; ++d) {
#pragma unroll
            for (int l = 0; l < acc::ne; ++l) {
                out[d].x[l] *= rescale[(l/2)%2];
            }
#pragma unroll
            for (int b = 0; b < N/16; ++b) {
                frag value;
                load_ldmatrix_trans_swizzled<stride>(value, sv, b*16*stride + part*(width/2) + d*8);
                mma(out[d], prob[b], value);
            }
        }
        n = next;
    }

    float norm[2];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        float den = warp_reduce_sum<4>(sum[u]);
        float scale = 1.0f;
        if (p.sinks) {
            const float sink = p.sinks[head];
            const float peak = fmaxf(high[u], sink);
            scale = __expf(high[u] - peak);
            den = den*scale + __expf(sink - peak);
        }
        norm[u] = den == 0.0f ? 0.0f : scale/den;
    }
#pragma unroll
    for (int d = 0; d < width/16; ++d) {
#pragma unroll
        for (int l = 0; l < acc::ne; l += 2) {
            const int r = row0 + warp*16 + acc::get_i(l);
            const int c = part*width + d*16 + acc::get_j(l);
            if (r < p.rows) {
                const int64_t i = (int64_t(seq)*p.rows + r)*p.heads + head;
                const float a = norm[(l/2)%2];
                p.dst[i*(D/2) + c/2] = make_float2(out[d].x[l]*a, out[d].x[l + 1]*a);
            }
        }
    }
#else
    GGML_UNUSED(p);
    NO_DEVICE_CODE;
#endif // defined(AMPERE_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE)
}

template<int D, int N>
static bool launch_fattn_prefill(ggml_backend_cuda_context & ctx, fattn_prefill_args p, int images) {
    constexpr int nwarps = D == 512 ? 8 : 4;
    constexpr size_t shared = 2*N*D*sizeof(half) + (D == 512 ? 2*64*N*sizeof(float) : 0);
    static_assert(2*N >= 64 && N%32 == 0 && D%16 == 0, "bad prefill tile");

    const auto & device = ggml_cuda_info().devices[ctx.device];
    if (device.smpbo < shared || p.cells%N != 0) {
        return false;
    }

    const int nq = (p.rows + 63)/64;
    const int nk = p.cells/N;
    if (size_t(nq)*p.planes > (SIZE_MAX - 127)/size_t(nk)) {
        return false;
    }

    CUDA_SET_SHARED_MEMORY_LIMIT((flash_attn_prefill<D, N>), shared);

    ggml_cuda_pool_alloc<uint8_t> classes(ctx.pool(), size_t(nq)*p.planes*nk);
    p.classes = classes.ptr;
    ggml_cuda_kernel_launch_params scan(dim3(nk, nq, p.planes), dim3(256), 0, ctx.stream());
    ggml_cuda_kernel_launch(flash_attn_prefill_classify<N>, scan, p);
    CUDA_CHECK(cudaGetLastError());

    ggml_cuda_kernel_launch_params launch(dim3(nq, p.heads, images), dim3(device.warp_size, nwarps), shared, ctx.stream());
    ggml_cuda_kernel_launch(flash_attn_prefill<D, N>, launch, p);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

static bool ggml_cuda_flash_attn_prefill(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];
    const int cc = ggml_cuda_info().devices[ctx.device].cc;

    if (q->ne[1] < 128 || !ampere_mma_available(cc) || !cp_async_available(cc) ||
            !mask || dst->src[5] || ggml_get_op_params_i32(dst, 4) || ggml_flash_attn_ext_has_bias(dst) ||
            ggml_get_op_params_f32(dst, 1) != 0.0f || ggml_get_op_params_f32(dst, 2) != 0.0f) {
        return false;
    }

    const float scale = ggml_get_op_params_f32(dst, 0);
    if (!(scale > 0.0f && scale <= FLT_MAX) || dst->ne[0] != q->ne[0] || dst->ne[1] != q->ne[2] ||
            dst->ne[2] != q->ne[1] || dst->ne[3] != q->ne[3] || !ggml_cuda_is_aligned(dst, sizeof(float2))) {
        return false;
    }
    if (q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16 ||
            mask->type != GGML_TYPE_F16 || dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) ||
            !ggml_is_contiguous(mask) || mask->ne[0] != k->ne[1] || mask->ne[1] < q->ne[1] ||
            mask->ne[2] != 1 || mask->ne[3] < 1 || q->ne[3]%mask->ne[3] ||
            (sinks && (sinks->type != GGML_TYPE_F32 || sinks->ne[0] != q->ne[2] || !ggml_is_contiguous(sinks)))) {
        return false;
    }
    if (q->ne[0] != k->ne[0] || !ggml_are_same_shape(k, v) || k->ne[3] != q->ne[3] ||
            k->ne[2] < 1 || q->ne[2]%k->ne[2] || k->ne[1] < 1 || k->ne[1] > INT32_MAX ||
            q->ne[1] > 64*65535 || q->ne[2] < 1 || q->ne[2] > 65535 || q->ne[3] < 1 || q->ne[3] > 65535 ||
            k->nb[1]/sizeof(half2) > INT32_MAX || v->nb[1]/sizeof(half2) > INT32_MAX) {
        return false;
    }
    for (const ggml_tensor * t : {q, k, v, mask}) {
        if (!ggml_cuda_is_aligned(t, 16) || t->nb[0] != ggml_element_size(t) ||
                t->nb[1] % 16 != 0 || t->nb[2] % 16 != 0 || t->nb[3] % 16 != 0) {
            return false;
        }
    }

    fattn_prefill_args p = {
        (const float4 *) q->data, (const half2 *) k->data, (const half2 *) v->data, (const half2 *) mask->data,
        sinks ? (const float *) sinks->data : nullptr, (float2 *) dst->data, nullptr,
        int(q->ne[1]), int(k->ne[1]), int(q->ne[2]), int(q->ne[2]/k->ne[2]), int(mask->ne[3]),
        int64_t(q->nb[1]/sizeof(float4)), int64_t(q->nb[2]/sizeof(float4)), int64_t(q->nb[3]/sizeof(float4)),
        int64_t(k->nb[2]/sizeof(half2)), int64_t(k->nb[3]/sizeof(half2)),
        int64_t(v->nb[2]/sizeof(half2)), int64_t(v->nb[3]/sizeof(half2)), int64_t(mask->nb[3]/sizeof(half2)),
        int(k->nb[1]/sizeof(half2)), int(v->nb[1]/sizeof(half2)), scale
    };

    const int images = q->ne[3];
    switch (q->ne[0]) {
        case  64: return launch_fattn_prefill< 64, 64>(ctx, p, images);
        case  96: return launch_fattn_prefill< 96, 64>(ctx, p, images);
        case 128: return launch_fattn_prefill<128, 64>(ctx, p, images);
        case 256: return launch_fattn_prefill<256, 32>(ctx, p, images);
        case 512: return launch_fattn_prefill<512, 32>(ctx, p, images);
        default: return false;
    }
}
