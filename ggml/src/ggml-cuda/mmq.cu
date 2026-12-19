#include "common.cuh"
#include "cp-async.cuh"
#include "mmq.cuh"
#include "quantize.cuh"
#include "mmid.cuh"
#include "internal-ops.cuh"

#include "mma.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 12080
#include "mmq-mxfp4-experts.cuh"
#include "mmq-nvfp4-experts.cuh"
#endif

#include <cstdint>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// Q6_K and IQ4_NL blocks are only half-aligned. Copy aligned vectors and restore the byte offset in shared memory.
template <int bytes, int pitch>
static __device__ __forceinline__ void mmq_load_async_x(uint4 * buf, const char * x, int64_t size, int row0, int rows, int steps, int step) {
#if defined(CP_ASYNC_AVAILABLE)
    // A 72-byte IQ4_NL group starts at byte 0 or 8. A 210-byte Q6_K block can start at any even byte.
    constexpr int vectors = (bytes + (bytes%8 == 0 ? 8 : 14) + 15)/16;
    static_assert(pitch >= vectors);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int tid = threadIdx.y*warp_size + threadIdx.x;
#pragma unroll
    for (int p = tid; p < 128*vectors; p += warp_size*MMQ_NWARPS) {
        const int row = min(row0 + p/vectors, rows - 1);
        const int64_t offset = (int64_t(row)*steps + step)*bytes;
        const int64_t addr = (offset & ~int64_t(15)) + (p%vectors)*16;
        const unsigned int dst = ggml_cuda_cvta_generic_to_shared(buf + (p/vectors)*pitch + p%vectors);
        if (addr + 16 <= size) {
            cp_async_cg_16<0>(dst, x + addr);
        } else {
            const int valid = addr < size ? int(size - addr) : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" : : "r"(dst), "l"(valid ? x + addr : x), "r"(valid));
        }
    }
#else
    GGML_UNUSED_VARS(buf, x, size, row0, rows, steps, step);
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ void mmq_load_async_y(uint4 * buf, const mmq_args & args, int step, int col0, int nc) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nvec = sizeof(block_q8_1_mmq)/sizeof(uint4);
    const uint4 * src = (const uint4 *) args.y + (step*args.ncols_y + col0)*nvec;
#pragma unroll
    for (int p = threadIdx.y*warp_size + threadIdx.x; p < 128*nvec; p += warp_size*MMQ_NWARPS) {
        cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared(buf + p), src + min(p/nvec, nc - 1)*nvec + p%nvec);
    }
}

static constexpr int mmq_q6_K_pitch = 15;

static __global__ __launch_bounds__(WARP_SIZE*MMQ_NWARPS, 1) void mul_mat_q6_K_async(const mmq_args args) {
#if defined(AMPERE_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE)
    using tile_A = ggml_cuda_mma::tile<16, 4, int>;
    using tile_B = ggml_cuda_mma::tile< 8, 4, int>;
    using tile_C = ggml_cuda_mma::tile<16, 8, int>;
    constexpr int T = 128;
    constexpr int pitch = mmq_q6_K_pitch;
    constexpr int nvec = sizeof(block_q8_1_mmq)/sizeof(uint4);
    extern __shared__ uint4 data_mmq_q6_K[];
    uint4 * sx = data_mmq_q6_K;
    uint4 * sy = sx + 2*T*pitch;

    const int group_size = 8*int((args.nrows_x + T - 1)/T);
    const int first_j = (int(blockIdx.x) / group_size)*8;
    const int width = min(8, int((args.ncols_dst + T - 1)/T) - first_j);
    const int index = int(blockIdx.x) % group_size;
    const int row0 = (index / width)*T;
    const int col0 = (first_j + index % width)*T;
    const int nc = min(T, int(args.ncols_dst) - col0);
    const int steps = args.ncols_x/QK_K;
    const int64_t size = args.nrows_x*steps*sizeof(block_q6_K);
    const int i0 = (threadIdx.y / 4)*64;
    const int j0 = (threadIdx.y % 4)*32;
    float sum[4][4][tile_C::ne] = {};

    auto load = [&](int step) {
        mmq_load_async_x<sizeof(block_q6_K), pitch>(sx + (step%2)*T*pitch, args.x, size, row0, args.nrows_x, steps, step);
        mmq_load_async_y(sy, args, 2*step, col0, nc);
        cp_async_commit_group();
    };

    auto compute = [&](int step, int h) {
        const block_q8_1_mmq * y = (const block_q8_1_mmq *) (sy + h*T*nvec);
#pragma unroll 2
        for (int b = 0; b < 4; ++b) {
            // Each low byte supplies nibbles for groups 0 and 2 or 1 and 3.
            const int k = (b%2)*2 + b/2;
            tile_A a[4][2];
            float dx[4][2];
            int sc[4][2][2];
#pragma unroll
            for (int m = 0; m < 4; ++m) {
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const int i = i0 + m*tile_C::I + tile_C::get_i(2*r);
                    const int shift = ((uint32_t(row0 + i)*steps + step)*sizeof(block_q6_K)) & 15;
                    const block_q6_K * x = (const block_q6_K *) ((const char *) (sx + ((step%2)*T + i)*pitch) + shift);
                    dx[m][r] = __half2float(x->d);
#pragma unroll
                    for (int t = 0; t < 2; ++t) {
                        const int l = threadIdx.x%4 + 4*t;
                        const uint32_t lo = get_int_b2(x->ql, h*16 + (k%2)*8 + l);
                        const uint32_t hi = get_int_b2(x->qh, h*8 + l);
                        const uint32_t q = ((lo >> (4*(k/2))) & 0x0f0f0f0f) | (((hi >> (2*k)) & 0x03030303) << 4);
                        a[m][t].x[r] = __vsub4(q, 0x20202020);
                        sc[m][r][t] = x->scales[h*8 + 2*k + t];
                    }
                }
            }
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int j = j0 + n*tile_C::J;
                const int * qs = (const int *) y[j + threadIdx.x/4].qs + k*QI8_1 + threadIdx.x%4;
                tile_B lo, hi;
                lo.x[0] = qs[0];
                hi.x[0] = qs[4];
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    tile_C c0, c1;
                    ggml_cuda_mma::mma(c0, a[m][0], lo);
                    ggml_cuda_mma::mma(c1, a[m][1], hi);
#pragma unroll
                    for (int l = 0; l < tile_C::ne; ++l) {
                        const int v = sc[m][l/2][0]*c0.x[l] + sc[m][l/2][1]*c1.x[l];
                        const float dy = y[j + tile_C::get_j(l)].d4[k];
                        sum[m][n][l] = fmaf(float(v), dx[m][l/2]*dy, sum[m][n][l]);
                    }
                }
            }
        }
    };

    load(0);
    for (int step = 0; step < steps; ++step) {
        mmq_load_async_y(sy + T*nvec, args, 2*step + 1, col0, nc);
        cp_async_commit_group();
        cp_async_wait_group<1>();
        __syncthreads();
        compute(step, 0);
        __syncthreads();
        if (step + 1 < steps) {
            load(step + 1);
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();
        compute(step, 1);
        __syncthreads();
    }
#pragma unroll
    for (int n = 0; n < 4; ++n) {
#pragma unroll
        for (int l = 0; l < tile_C::ne; ++l) {
            const int j = j0 + n*tile_C::J + tile_C::get_j(l);
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int i = row0 + i0 + m*tile_C::I + tile_C::get_i(l);
                if (j < nc && i < args.nrows_x) {
                    ((float *) args.dst)[(col0 + j)*args.nrows_dst + i] = sum[m][n][l];
                }
            }
        }
    }
#else
    GGML_UNUSED(args);
    NO_DEVICE_CODE;
#endif
}

static bool try_mmq_q6_K_async(const mmq_args & args, cudaStream_t stream) {
    constexpr size_t smem = 2*128*(mmq_q6_K_pitch*sizeof(uint4) + sizeof(block_q8_1_mmq));
    if (args.J_best != 128 || args.type_dst != GGML_TYPE_F32 || args.ids_dst || args.tile_spec || args.y_scale ||
            args.fusion.gate || args.fusion.x_bias || args.fusion.gate_bias || args.fusion.x_scale || args.fusion.gate_scale ||
            args.fusion.shared_up || args.fusion.shared_gate || args.fusion.shared_dst || args.q8_layout >= 0 ||
            args.nchannels_x != 1 || args.nchannels_y != 1 || args.nsamples_x != 1 || args.nsamples_y != 1 ||
            args.ncols_x <= 0 || args.ncols_x > INT_MAX || args.ncols_x % QK_K || args.stride_row_x != args.ncols_x/QK_K ||
            args.nrows_x <= 0 || args.nrows_x > INT_MAX || args.nrows_dst != args.nrows_x ||
            args.ncols_dst <= 0 || args.ncols_dst > INT_MAX || args.ncols_y != args.ncols_dst ||
            (uintptr_t(args.x) | uintptr_t(args.y)) % sizeof(uint4) || uintptr_t(args.dst) % alignof(float)) {
        return false;
    }
    const auto & dev = ggml_cuda_info().devices[ggml_cuda_get_device()];
    const int64_t tiles = ((args.nrows_x + 127)/128)*((args.ncols_dst + 127)/128);
    if (dev.type != GGML_BACKEND_DEVICE_TYPE_IGPU || !ampere_mma_available(dev.cc) || !cp_async_available(dev.cc) || dev.smpbo < smem || tiles > INT_MAX) {
        return false;
    }
    CUDA_SET_SHARED_MEMORY_LIMIT(mul_mat_q6_K_async, smem);
    mul_mat_q6_K_async<<<int(tiles), dim3(WARP_SIZE, MMQ_NWARPS), smem, stream>>>(args);
    return true;
}

#include "mmq-lowbit-experts.cuh"
#include "mmq-k-async.cuh"
#include "mmq-q40-async.cuh"

static constexpr int mmq_q4_K_tile = 128;

template <bool glu>
static __global__ __launch_bounds__(WARP_SIZE*MMQ_NWARPS, 1) void mul_mat_q4_K_async(const mmq_args args) {
#if defined(AMPERE_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE)
    using tile_A = ggml_cuda_mma::tile<16, 8, int>;
    using tile_B = ggml_cuda_mma::tile< 8, 8, int>;
    using tile_C = ggml_cuda_mma::tile<16, 8, int>;
    constexpr int I = mmq_q4_K_tile;
    constexpr int J = mmq_q4_K_tile;
    constexpr int rows = glu ? I/2 : I;
    constexpr int nthreads = ggml_cuda_get_physical_warp_size()*MMQ_NWARPS;
    constexpr int warps_j = 4;
    constexpr int ntx = I / (MMQ_NWARPS/warps_j) / tile_C::I;
    constexpr int nty = J / warps_j / tile_C::J;
    constexpr int nvec = sizeof(block_q4_K) / sizeof(uint4);
    static_assert(sizeof(block_q4_K) == sizeof(block_q8_1_mmq) && sizeof(block_q4_K) == 9*sizeof(uint4));
    static_assert(QK_K == 2*QK8_1_MMQ && GGML_CUDA_MMQ_FUSION_ROWS == tile_C::I/2);
    extern __shared__ uint4 data_mmq_q4_K[];
    uint4 * sx = data_mmq_q4_K;
    uint4 * sy = sx + 2*I*nvec;

    // Group up to eight column tiles to reuse weights in L2.
    const int group_size = 8*int(args.nrows_x/rows);
    const int first_j = (int(blockIdx.x) / group_size)*8;
    const int width = min(8, int((args.ncols_dst + J - 1)/J) - first_j);
    const int index = int(blockIdx.x) % group_size;
    const int row0 = (index / width)*rows;
    const int col0 = (first_j + index % width)*J;
    const int nc = min(J, int(args.ncols_dst) - col0);
    const int tid = threadIdx.y*ggml_cuda_get_physical_warp_size() + threadIdx.x;
    const int nsteps = int(args.ncols_x/QK_K);
    const int64_t offset_x = int64_t(row0)*nsteps*sizeof(block_q4_K);
    const char * x = args.x + offset_x;
    const char * gate = glu ? (const char *) args.fusion.gate + offset_x : nullptr;

    auto load_x = [&](int step) {
        uint4 * buf = sx + (step % 2)*I*nvec;
#pragma unroll
        for (int p = tid; p < I*nvec; p += nthreads) {
            const block_q4_K * src = ggml_cuda_mmq_x_row<block_q4_K, glu>(x, gate, step, p/nvec, nsteps);
            cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared(buf + p), (const uint4 *) src + p%nvec);
        }
    };

    auto load_y = [&](int step, int slot) {
        uint4 * buf = sy + slot*J*nvec;
        const uint4 * src = (const uint4 *) args.y + (step*args.ncols_y + col0)*nvec;
#pragma unroll
        for (int p = tid; p < J*nvec; p += nthreads) {
            cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared(buf + p), src + min(p/nvec, nc - 1)*nvec + p%nvec);
        }
    };

    const int i0 = (threadIdx.y / warps_j)*ntx*tile_C::I;
    const int j0 = (threadIdx.y % warps_j)*nty*tile_C::J;
    float sum[ntx][nty][tile_C::ne] = {};

    auto compute = [&](int step, int slot, int k_half) {
        const block_q4_K * x_buf = (const block_q4_K *) (sx + (step % 2)*I*nvec);
        const block_q8_1_mmq * y_buf = (const block_q8_1_mmq *) (sy + slot*J*nvec);
        half2 dm[ntx][2];
        uint32_t sc[ntx][2], mn[ntx][2];
#pragma unroll
        for (int m = 0; m < ntx; ++m) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const block_q4_K & a = x_buf[i0 + m*tile_C::I + tile_C::get_i(2*r)];
                dm[m][r] = __hmul2(a.dm, make_half2(1.0f, -1.0f));
                sc[m][r] = unpack_scales_q45_K((const int *) a.scales, k_half);
                mn[m][r] = unpack_scales_q45_K((const int *) a.scales, k_half + 2);
            }
        }

#pragma unroll
        for (int k = 0; k < QK8_1_MMQ/QK8_1; ++k) {
            tile_A A[ntx];
            float2 dx[ntx][2];
#pragma unroll
            for (int m = 0; m < ntx; ++m) {
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const block_q4_K & a = x_buf[i0 + m*tile_C::I + tile_C::get_i(2*r)];
                    const int offset = (2*k_half + k/2)*QI8_1;
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const uint32_t q = get_int_b4(a.qs, offset + tile_B::get_j(h));
                        A[m].x[2*h + r] = (q >> (4*(k%2))) & 0x0F0F0F0F;
                    }
                    // At 1024 the FP16 spacing is one. Pack the two six-bit values into the mantissas.
                    const uint32_t bits = 0x64006400u | ((sc[m][r] >> (8*k)) & 63u) | (((mn[m][r] >> (8*k)) & 63u) << 16);
                    const half2 sm = __hsub2(*(const half2 *) &bits, __float2half2_rn(1024.0f));
                    dx[m][r] = __half22float2(__hmul2(dm[m][r], sm));
                }
            }

#pragma unroll
            for (int n = 0; n < nty; ++n) {
                const int j = j0 + n*tile_C::J;
                tile_B B;
                ggml_cuda_mma::load_generic(B, (const int *) y_buf[j].qs + k*QI8_1, MMQ_TILE_Y_K);
                float2 ds[2];
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    ds[c] = __half22float2(y_buf[j + tile_C::get_j(c)].ds4[k]);
                }
#pragma unroll
                for (int m = 0; m < ntx; ++m) {
                    tile_C C;
                    ggml_cuda_mma::mma(C, A[m], B);
#pragma unroll
                    for (int l = 0; l < tile_C::ne; ++l) {
                        float & s = sum[m][n][l];
                        s = fmaf(dx[m][l/2].y, ds[l%2].y, s);
                        s = fmaf(float(C.x[l]), dx[m][l/2].x*ds[l%2].x, s);
                    }
                }
            }
        }
    };

    // Two X buffers cover 256 values each. Rotate three Y buffers by two positions per step.
    int y0 = 0, y1 = 1, y2 = 2;
    load_x(0);
    load_y(0, y0);
    cp_async_commit_group();
    load_y(1, y1);
    cp_async_commit_group();
    for (int step = 0; step < nsteps; ++step) {
        const bool next = step + 1 < nsteps;
        cp_async_wait_group<1>();
        __syncthreads();
        compute(step, y0, 0);

        if (next) {
            load_x(step + 1);
            load_y(2*step + 2, y2);
            cp_async_commit_group();
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();
        compute(step, y1, 1);

        if (next) {
            load_y(2*step + 3, y0);
            cp_async_commit_group();
        }
        const int old = y0;
        y0 = y2;
        y2 = y1;
        y1 = old;
    }

    constexpr int stride = rows + 4;
    float * stage = (float *) data_mmq_q4_K;
    const bool pack = glu && args.q8_layout >= 0;
    if (pack) {
        __syncthreads();
    }
#pragma unroll
    for (int n = 0; n < nty; ++n) {
#pragma unroll
        for (int l = 0; l < (glu ? tile_C::ne/2 : tile_C::ne); ++l) {
            const int j = j0 + n*tile_C::J + tile_C::get_j(l);
            if (j >= nc) {
                continue;
            }
#pragma unroll
            for (int m = 0; m < ntx; ++m) {
                const int i = row0 + (i0 + m*tile_C::I)/(glu ? 2 : 1) + tile_C::get_i(l);
                float v = sum[m][n][l];
                if constexpr (glu) {
                    v = ggml_cuda_op_glu_single(args.fusion.glu_op, sum[m][n][l + 2], v, args.fusion.glu_limit);
                }
                if (pack) {
                    stage[j*stride + i - row0] = v;
                } else {
                    ((float *) args.dst)[(col0 + j)*args.nrows_dst + i] = v;
                }
            }
        }
    }
    if constexpr (glu) {
        if (pack) {
            __syncthreads();
            constexpr int lanes = rows/4;
            constexpr int cols  = nthreads/lanes;
            const int i = tid % lanes*4;
            const int feature = row0 + i;
            const auto layout = (mmq_q8_1_ds_layout) args.q8_layout;
            block_q8_1_mmq * blocks = (block_q8_1_mmq *) args.dst;
            for (int base = 0; base < J; base += cols) {
                const int j = base + tid/lanes;
                const float4 xi = j < nc ? *(const float4 *) (stage + j*stride + i) : make_float4(0, 0, 0, 0);
                mmq_glu_i8x4 q;
                float d, s;
                mmq_quantize_glu_q8_1(xi, layout, q, d, s);
                if (j < nc) {
                    const int64_t ib = (int64_t) (feature/QK8_1_MMQ)*args.ncols_dst + col0 + j;
                    mmq_store_glu_q8_1(blocks[ib], feature % QK8_1_MMQ, layout, q, d, s);
                }
            }
        }
    }
#else
    GGML_UNUSED(args);
    NO_DEVICE_CODE;
#endif
}

template <bool glu>
static bool try_mmq_q4_K_async(const mmq_args & args, cudaStream_t stream) {
    constexpr int rows = glu ? mmq_q4_K_tile/2 : mmq_q4_K_tile;
    constexpr size_t smem = mmq_q4_K_tile*(2*sizeof(block_q4_K) + 3*sizeof(block_q8_1_mmq));
    if ((!glu && args.q8_layout >= 0) || args.type_dst != GGML_TYPE_F32 || args.ids_dst || args.tile_spec || args.y_scale ||
            args.fusion.x_bias || args.fusion.gate_bias || args.fusion.x_scale || args.fusion.gate_scale ||
            args.fusion.shared_up || args.fusion.shared_gate || args.fusion.shared_dst ||
            args.nchannels_x != 1 || args.nchannels_y != 1 || args.nsamples_x != 1 || args.nsamples_y != 1 ||
            args.ncols_x <= 0 || args.ncols_x > INT_MAX || args.ncols_x % QK_K != 0 ||
            args.nrows_x <= 0 || args.nrows_x > INT_MAX || args.nrows_x % rows != 0 ||
            args.ncols_dst < mmq_q4_K_tile || args.ncols_dst > INT_MAX || args.ncols_dst != args.ncols_y ||
            args.nrows_dst != args.nrows_x || args.stride_row_x != args.ncols_x/QK_K ||
            (uintptr_t(args.x) | uintptr_t(args.y) | uintptr_t(args.fusion.gate)) % sizeof(uint4) != 0 ||
            uintptr_t(args.dst) % alignof(float) != 0) {
        return false;
    }
    const auto & device = ggml_cuda_info().devices[ggml_cuda_get_device()];
    const int64_t ntiles = (args.nrows_x/rows)*((args.ncols_dst + mmq_q4_K_tile - 1)/mmq_q4_K_tile);
    if (device.type != GGML_BACKEND_DEVICE_TYPE_IGPU || !ampere_mma_available(device.cc) || !cp_async_available(device.cc) || device.smpbo < smem || ntiles > INT_MAX) {
        return false;
    }

    CUDA_SET_SHARED_MEMORY_LIMIT(mul_mat_q4_K_async<glu>, smem);
    mul_mat_q4_K_async<glu><<<int(ntiles), dim3(WARP_SIZE, MMQ_NWARPS), smem, stream>>>(args);
    return true;
}
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static void ggml_cuda_mul_mat_q_switch_type(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream, const ggml_prec prec_src1) {
    switch (args.type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_q_case<GGML_TYPE_Q1_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_q_case<GGML_TYPE_Q2_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_0:
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            if (prec_src1 == GGML_PREC_Q8 && mmq_q40_async::try_launch<GGML_TYPE_Q4_0>(args, stream)) {
                return;
            }
#endif
            mul_mat_q_case<GGML_TYPE_Q4_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_1:
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            if (prec_src1 == GGML_PREC_Q8 && mmq_q40_async::try_launch<GGML_TYPE_Q4_1>(args, stream)) {
                return;
            }
#endif
            mul_mat_q_case<GGML_TYPE_Q4_1, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_q_case<GGML_TYPE_Q5_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_q_case<GGML_TYPE_Q5_1, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_q_case<GGML_TYPE_Q8_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_Q2_K:
            mul_mat_q_case<GGML_TYPE_Q2_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_q_case<GGML_TYPE_Q3_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_K:
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            if (prec_src1 == GGML_PREC_Q8 &&
                    (args.fusion.gate ? mmq_k_async::try_mmq_q4_K_routed_async<true>(args, stream)
                                      : mmq_k_async::try_mmq_q4_K_routed_async<false>(args, stream))) {
                return;
            }
            if (args.fusion.gate ? try_mmq_q4_K_async<true>(args, stream) : try_mmq_q4_K_async<false>(args, stream)) {
                return;
            }
#endif
            mul_mat_q_case<GGML_TYPE_Q4_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_K:
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            if (prec_src1 == GGML_PREC_Q8 &&
                    (args.fusion.gate ? mmq_k_async::try_mmq_q5_K_async<true>(args, stream)
                                      : mmq_k_async::try_mmq_q5_K_async<false>(args, stream))) {
                return;
            }
#endif
            mul_mat_q_case<GGML_TYPE_Q5_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q6_K:
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            if (prec_src1 == GGML_PREC_Q8) {
                if (args.fusion.gate ? mmq_k_async::try_mmq_q6_K_async<true>(args, stream)
                                     : mmq_k_async::try_mmq_q6_K_async<false>(args, stream)) {
                    return;
                }
                if (try_mmq_q6_K_async(args, stream)) {
                    return;
                }
            }
#endif
            mul_mat_q_case<GGML_TYPE_Q6_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_IQ1_S:
            mul_mat_q_case<GGML_TYPE_IQ1_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_q_case<GGML_TYPE_IQ2_XXS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_q_case<GGML_TYPE_IQ2_XS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_q_case<GGML_TYPE_IQ2_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_q_case<GGML_TYPE_IQ3_XXS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_q_case<GGML_TYPE_IQ3_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_q_case<GGML_TYPE_IQ4_XS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_NL:
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            if (prec_src1 == GGML_PREC_Q8 && try_mmq_iq4_nl_async(args, stream)) {
                return;
            }
#endif
            mul_mat_q_case<GGML_TYPE_IQ4_NL, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_MXFP4:
            // src1 at Q4 uses the native FP4 instructions, which are Blackwell-only
            if (prec_src1 == GGML_PREC_Q4) {
                mul_mat_q_case<GGML_TYPE_MXFP4, GGML_PREC_Q4>(ctx, args, stream);
                break;
            }
            mul_mat_q_case<GGML_TYPE_MXFP4, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_NVFP4:
            if (prec_src1 == GGML_PREC_Q4) {
                mul_mat_q_case<GGML_TYPE_NVFP4, GGML_PREC_Q4>(ctx, args, stream);
                break;
            }
            mul_mat_q_case<GGML_TYPE_NVFP4, GGML_PREC_Q8>(ctx, args, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// overrides the src1 precision requested by the graph, "auto" keeps the requested one
static ggml_prec ggml_cuda_mmq_get_prec_env() {
    const char * env_c = getenv("GGML_CUDA_MMQ_PREC");
    if (env_c == nullptr) {
        return GGML_PREC_UNDEFINED;
    }
    std::string env_cpp = env_c;
    for (char & c : env_cpp) {
        c = std::tolower(c);
    }
    if (env_cpp == "q4") {
        return GGML_PREC_Q4;
    }
    if (env_cpp == "q8") {
        return GGML_PREC_Q8;
    }
    if (env_cpp != "auto") {
        GGML_LOG_WARN("%s: Unknown value for GGML_CUDA_MMQ_PREC: '%s'. Available: 'q4', 'q8', 'auto'.\n", __func__, env_cpp.c_str());
    }
    return GGML_PREC_UNDEFINED;
}

// GGML_CUDA_MMQ_PREC if set, else the src1 precision requested by the graph
static ggml_prec ggml_cuda_mmq_get_prec(const ggml_prec prec_requested) {
    static const ggml_prec prec_env = ggml_cuda_mmq_get_prec_env();
    return prec_env != GGML_PREC_UNDEFINED ? prec_env : prec_requested;
}

bool ggml_cuda_mmq_prec_src1_supported(const ggml_prec prec_requested) {
    const ggml_prec prec = ggml_cuda_mmq_get_prec(prec_requested);
    return prec == GGML_PREC_UNDEFINED || prec == GGML_PREC_Q8 || prec == GGML_PREC_Q4;
}

// src1 is quantized to Q8_1 unless the FP4 types can use 4-bit activations, in which case they
// default to the native W4A4 instructions on Blackwell.
ggml_prec ggml_cuda_mmq_get_prec_src1(const ggml_type type, const ggml_prec prec_requested, const int cc) {
    GGML_ASSERT(ggml_cuda_mmq_prec_src1_supported(prec_requested));
    const ggml_prec prec = ggml_cuda_mmq_get_prec(prec_requested);

    // Q4 only for the FP4 types on Blackwell
    const bool can_use_q4 = (type == GGML_TYPE_NVFP4 || type == GGML_TYPE_MXFP4) && blackwell_mma_available(cc);
    if (prec == GGML_PREC_Q8 || !can_use_q4) {
        return GGML_PREC_Q8;
    }
    return GGML_PREC_Q4;
}

// Tile width in ne11 (dense) / ne12 (MoE) direction with the fewest tiles that fits into shared memory, 0 if there is none.
static int ggml_cuda_mmq_get_J_best(
        const ggml_type type, const int64_t ncols, const bool fallback, const int cc, const size_t smpbo, const ggml_prec prec_src1,
        int * nthreads_best = nullptr) {
    int J_best        = 0;
    int ntiles_J_best = INT_MAX;

    for (int J = 8; J <= 128 && ntiles_J_best > 1; J += 8) {
        const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(type, J, fallback, cc, prec_src1);
        if (config.type == GGML_TYPE_COUNT) {
            continue;
        }

        if (mmq_get_nbytes_shared(config, cc) > smpbo) {
            continue;
        }

        const int ntiles_x = (ncols + config.J - 1) / config.J;

        if (ntiles_x < ntiles_J_best) {
            J_best = J;
            if (nthreads_best) {
                *nthreads_best = config.nthreads;
            }
            ntiles_J_best = ntiles_x;
        }
    }
    return J_best;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#ifdef TURING_MMA_AVAILABLE
// Each block stages half a Q8_1 block per column in the completed matrix tiles.
static constexpr int MMQ_GLU_STRIDE = QK8_1_MMQ/2 + 4;

static __device__ __forceinline__ void mmq_pack_glu_q8_1(
        const float * stage, void * dst, const int q8_layout, const int row, const int col, const int nc, const int ncols) {
    __syncthreads();
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int lanes = QK8_1_MMQ/8;
    static_assert(warp_size % lanes == 0);
    const int tid = threadIdx.y*warp_size + threadIdx.x;
    const int i = tid % lanes*4;
    const int feature = row + i;
    const auto layout = (mmq_q8_1_ds_layout) q8_layout;
    block_q8_1_mmq * blocks = (block_q8_1_mmq *) dst;
    for (int j0 = 0; j0 < nc; j0 += blockDim.y*warp_size/lanes) {
        const int j = j0 + tid/lanes;
        // All lanes must execute the shuffles, including the tail of the last tile.
        const float4 xi = *(const float4 *) (stage + min(j, nc - 1)*MMQ_GLU_STRIDE + i);
        mmq_glu_i8x4 q;
        float d, sum;
        mmq_quantize_glu_q8_1(xi, layout, q, d, sum);
        if (j < nc) {
            const int64_t ib = (int64_t) (feature/QK8_1_MMQ)*ncols + col + j;
            mmq_store_glu_q8_1(blocks[ib], feature % QK8_1_MMQ, layout, q, d, sum);
        }
    }
}

#endif
static constexpr int MMQ_Q8_0_ASYNC_TILE = 128;
static constexpr int MMQ_Q8_0_ASYNC_GROUP = 8;
static constexpr int MMQ_Q8_0_ASYNC_STRIDE = 176;

// Eight warps in a 4 x 2 grid. Each warp computes 32 x 64 values and alternates between two K tiles.
template <bool has_fusion, bool split_k = false, bool check_k = false>
static __global__ void __launch_bounds__(8*ggml_cuda_get_physical_warp_size(), 1) mul_mat_q8_0_async(const mmq_args args, const int nsm) {
#if defined(AMPERE_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE)
    using namespace ggml_cuda_mma;
    typedef tile<16, 8, int> tile_C;
    typedef tile< 8, 8, int> tile_B;

    constexpr int T = MMQ_Q8_0_ASYNC_TILE;
    constexpr int ntx = T / (4*tile_C::I);
    constexpr int nty = T / (2*tile_C::J);
    constexpr int nthreads = 8*ggml_cuda_get_physical_warp_size();
    constexpr int stride = sizeof(block_q8_1_mmq);
    constexpr int nvec = stride / sizeof(uint4);
    constexpr int stride_x = check_k ? MMQ_Q8_0_ASYNC_STRIDE : stride;
    constexpr int stage = T*(stride_x + stride);
    constexpr int group_bytes = 4*sizeof(block_q8_0);
    static_assert(nvec == 9 && 4*sizeof(block_q8_0) == 136, "unexpected Q8 block size");

    extern __shared__ uint4 data_mmq_q8_0[];
    const int tid = threadIdx.y*ggml_cuda_get_physical_warp_size() + threadIdx.x;
    const int i0 = (threadIdx.y / 2) * (T/4);
    const int j0 = (threadIdx.y % 2) * (T/2);
    const int row = blockIdx.y * (has_fusion ? T/2 : T);
    const int col = (blockIdx.z*gridDim.x + blockIdx.x)*T;
    if (col >= args.ncols_dst) {
        return;
    }
    const int nc = min(T, int(args.ncols_dst) - col);
    const int nsteps = (args.ncols_x + QK8_1_MMQ - 1) / QK8_1_MMQ;
    constexpr int rows = has_fusion ? T/2 : T;
    const bool check_m = row + rows > args.nrows_x;
    const int64_t row_bytes = args.stride_row_x*sizeof(block_q8_0);
    const int64_t total_x_bytes = (args.nrows_x - 1)*row_bytes + args.ncols_x/QK8_0*sizeof(block_q8_0);

    auto local_row = [](int i) {
        constexpr int R = GGML_CUDA_MMQ_FUSION_ROWS;
        return has_fusion ? (i/(2*R))*R + i%R : i;
    };
    auto load = [&](const int step) {
        const unsigned int buf = ggml_cuda_cvta_generic_to_shared(data_mmq_q8_0 + (step%2)*(stage/sizeof(uint4)));
        // A 136-byte group can start up to 14 bytes into its first vector.
        constexpr int copies = check_k ? 10 : 9;
#pragma unroll
        for (int p = tid; p < T*copies; p += nthreads) {
            const int i = p/copies;
            const int v = p%copies;
            const int m = row + local_row(i);
            const char * src = has_fusion && (i/GGML_CUDA_MMQ_FUSION_ROWS)%2 ? (const char *) args.fusion.gate : args.x;
            const int64_t start = m*row_bytes + int64_t(step)*group_bytes;
            const int64_t addr = (start & ~15LL) + v*16;
            const unsigned int dst = buf + i*stride_x + v*16;
            if (check_k || check_m) {
                const int bytes = m >= args.nrows_x || addr >= total_x_bytes ? 0 : int(min(int64_t(16), total_x_bytes - addr));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" : : "r"(dst), "l"(bytes ? src + addr : src), "r"(bytes) : "memory");
            } else {
                cp_async_cg_16<0>(dst, src + addr);
            }
        }
#pragma unroll
        for (int p = tid; p < T*nvec; p += nthreads) {
            const int64_t c = step*args.ncols_y + col + min(p/nvec, nc - 1);
            cp_async_cg_16<0>(buf + T*stride_x + p*sizeof(uint4), (const uint4 *) args.y + c*nvec + p%nvec);
        }
        cp_async_commit_group();
    };

    // In a single wave with at least two tiles per three SMs, Stream-K cuts a tile at most twice.
    int cut0 = 0, cut1 = 0;
    if constexpr (split_k) {
        static_assert(MMQ_ITER_K == 2*QK8_1_MMQ, "unexpected Stream-K chunk size");
        const int tiles = gridDim.x * gridDim.y;
        const int tile = blockIdx.y * gridDim.x + blockIdx.x;
        const int64_t first = tiles - (int64_t(tile)*nsm)%tiles;
        cut0 = 2*(first*(nsteps/2)/nsm);
        cut1 = 2*((first + tiles)*(nsteps/2)/nsm);
    }

    constexpr int unroll_k = split_k ? 2 : 4;
    float part[ntx][nty][tile_C::ne] = {};
    float sum[ntx][nty][tile_C::ne] = {};
    load(0);
    for (int s = 0; s < nsteps; ++s) {
        if (s + 1 < nsteps) {
            load(s + 1);
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();

        if constexpr (split_k) {
            if (s == cut0 || s == cut1) {
#pragma unroll
                for (int i = 0; i < ntx; ++i) {
#pragma unroll
                    for (int j = 0; j < nty; ++j) {
#pragma unroll
                        for (int l = 0; l < tile_C::ne; ++l) {
                            part[i][j][l] = sum[i][j][l] + part[i][j][l];
                            sum[i][j][l] = 0.0f;
                        }
                    }
                }
            }
        }

        const char * x = (const char *) data_mmq_q8_0 + (s%2)*stage;
        const block_q8_1_mmq * y = (const block_q8_1_mmq *) (x + T*stride_x);
#pragma unroll unroll_k
        for (int k = 0; k < 4; ++k) {
            if (check_k && 4*s + k >= args.ncols_x/QK8_0) {
                break;
            }
            tile_C a[ntx];
            float dx[ntx][2];
#pragma unroll
            for (int i = 0; i < ntx; ++i) {
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const int ii = i0 + i*tile_C::I + tile_C::get_i(2*r);
                    const int shift = check_k ? (local_row(ii)*row_bytes + int64_t(s)*group_bytes)%16 : (s%2)*8;
                    const block_q8_0 & b = ((const block_q8_0 *) (x + ii*stride_x + shift))[k];
                    dx[i][r] = __half2float(b.d);
                    a[i].x[r]     = get_int_b2(b.qs, tile_B::get_j(0));
                    a[i].x[r + 2] = get_int_b2(b.qs, tile_B::get_j(1));
                }
            }
#pragma unroll
            for (int j = 0; j < nty; ++j) {
                const int jj = j0 + j*tile_C::J;
                tile_B b;
#pragma unroll
                for (int l = 0; l < tile_B::ne; ++l) {
                    b.x[l] = get_int_b4(y[jj + tile_B::get_i(l)].qs, k*QI8_1 + tile_B::get_j(l));
                }
#pragma unroll
                for (int i = 0; i < ntx; ++i) {
                    tile_C c;
                    mma(c, a[i], b);
#pragma unroll
                    for (int l = 0; l < tile_C::ne; ++l) {
                        const float dy = y[jj + tile_C::get_j(l)].d4[k];
                        sum[i][j][l] += c.x[l] * dx[i][l/2] * dy;
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int j = 0; j < nty; ++j) {
#pragma unroll
        for (int l = 0; l < (has_fusion ? tile_C::ne/2 : tile_C::ne); ++l) {
            const int jj = j0 + j*tile_C::J + tile_C::get_j(l);
            if (jj >= nc) {
                continue;
            }
#pragma unroll
            for (int i = 0; i < ntx; ++i) {
                const int ii = (i0 + i*tile_C::I)/(has_fusion ? 2 : 1) + tile_C::get_i(l);
                if (check_m && row + ii >= args.nrows_x) {
                    continue;
                }
                float val = sum[i][j][l];
                if constexpr (split_k) {
                    static_assert(!has_fusion);
                    val += part[i][j][l];
                }
                if constexpr (has_fusion) {
                    val = ggml_cuda_op_glu_single(args.fusion.glu_op, sum[i][j][l + tile_C::ne/2], val, args.fusion.glu_limit);
                    if (args.q8_layout >= 0) {
                        ((float *) data_mmq_q8_0)[jj*MMQ_GLU_STRIDE + ii] = val;
                        continue;
                    }
                }
                ((float *) args.dst)[(col + jj)*args.nrows_dst + row + ii] = val;
            }
        }
    }
    if (has_fusion && args.q8_layout >= 0) {
        static_assert(T == QK8_1_MMQ && T*MMQ_GLU_STRIDE*sizeof(float) <= 4*T*stride);
        mmq_pack_glu_q8_1((const float *) data_mmq_q8_0, args.dst, args.q8_layout, row, col, nc, args.ncols_y);
    }
#else
    GGML_UNUSED_VARS(args, nsm);
    NO_DEVICE_CODE;
#endif // defined(AMPERE_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE)
}

static bool ggml_cuda_try_mul_mat_q8_0_async(const mmq_args & args, const int device, cudaStream_t stream) {
    constexpr int T = MMQ_Q8_0_ASYNC_TILE;
    constexpr int G = MMQ_Q8_0_ASYNC_GROUP;
    const auto & dev = ggml_cuda_info().devices[device];
    const bool gate = args.fusion.gate != nullptr;
    const int rows = gate ? T/2 : T;
    if (!ampere_mma_available(dev.cc) || !cp_async_available(dev.cc) || args.J_best != T ||
            (!gate && args.q8_layout >= 0) || args.y_scale ||
            args.fusion.x_bias || args.fusion.gate_bias || args.fusion.x_scale || args.fusion.gate_scale ||
            args.fusion.shared_up || args.fusion.shared_gate || args.fusion.shared_dst ||
            args.ncols_dst < 2*T || args.ncols_dst > INT_MAX || args.ncols_x <= 0 || args.ncols_x > INT_MAX || args.ncols_x % QK8_0 != 0 ||
            args.nrows_x <= 0 || args.nrows_x > 65535*rows || args.nrows_dst < args.nrows_x || args.nrows_dst > INT_MAX ||
            args.stride_row_x < args.ncols_x/QK8_0 || args.stride_row_x > INT_MAX/(T - 1) ||
            (uintptr_t) args.x % 16 || (uintptr_t) args.y % 16 || (uintptr_t) args.fusion.gate % 16) {
        return false;
    }

    const bool check_k = args.ncols_x % MMQ_ITER_K != 0;
    const size_t smem = 2*T*(sizeof(block_q8_1_mmq) + (check_k ? MMQ_Q8_0_ASYNC_STRIDE : sizeof(block_q8_1_mmq)));
    if (dev.smpbo < smem) {
        return false;
    }
    const int64_t nti = (args.nrows_x + rows - 1)/rows;
    const int64_t tiles = args.ntj*nti;
    const int64_t waves = (tiles + dev.nsm - 1)/dev.nsm;
    // Match launch_mul_mat_q. Only a single wave uses the in-register Stream-K cuts.
    const bool whole = 10*tiles >= 9*waves*dev.nsm;
    const bool split_k = !gate && !check_k && args.ncols_x > MMQ_ITER_K && !whole && waves == 1 && 3*tiles >= 2*dev.nsm;
    const bool grouped = whole && args.ntj > G;
    if ((grouped && args.ntj > G*65535) || (!check_k && args.stride_row_x*sizeof(block_q8_0)%16 != 0)) {
        return false;
    }

    // Visit up to eight adjacent column tiles per row before advancing to the next group.
    const dim3 grid = grouped ? dim3(G, nti, (args.ntj + G - 1)/G) : dim3(args.ntj, nti);
    const dim3 block(dev.warp_size, 8);
    if (gate && check_k) {
        CUDA_SET_SHARED_MEMORY_LIMIT((mul_mat_q8_0_async<true, false, true>), smem);
        mul_mat_q8_0_async<true, false, true><<<grid, block, smem, stream>>>(args, dev.nsm);
    } else if (gate) {
        CUDA_SET_SHARED_MEMORY_LIMIT(mul_mat_q8_0_async<true>, smem);
        mul_mat_q8_0_async<true><<<grid, block, smem, stream>>>(args, dev.nsm);
    } else if (split_k) {
        CUDA_SET_SHARED_MEMORY_LIMIT((mul_mat_q8_0_async<false, true>), smem);
        mul_mat_q8_0_async<false, true><<<grid, block, smem, stream>>>(args, dev.nsm);
    } else if (check_k) {
        CUDA_SET_SHARED_MEMORY_LIMIT((mul_mat_q8_0_async<false, false, true>), smem);
        mul_mat_q8_0_async<false, false, true><<<grid, block, smem, stream>>>(args, dev.nsm);
    } else {
        CUDA_SET_SHARED_MEMORY_LIMIT(mul_mat_q8_0_async<false>, smem);
        mul_mat_q8_0_async<false><<<grid, block, smem, stream>>>(args, dev.nsm);
    }
    return true;
}
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// A tile can read J - 1 extra columns. Round up to a full load by all threads.
static size_t mmq_src1_padding(int J, int nthreads) {
    const size_t chunk = nthreads * sizeof(int);
    return ((J * sizeof(block_q8_1_mmq) + chunk - 1) / chunk) * chunk;
}

bool ggml_cuda_mmq_can_pack_glu(const ggml_backend_cuda_context & ctx, const ggml_tensor * down) {
    const ggml_tensor * w   = down->src[0];
    const ggml_tensor * glu = down->src[1];
    const auto & dev = ggml_cuda_info().devices[ctx.device];
    const ggml_prec prec = ggml_prec_get_src(down, 1);
    if (ggml_cuda_internal_async_open(ctx) || !ggml_cuda_mmq_prec_src1_supported(prec) ||
            ggml_cuda_mmq_get_prec_src1(w->type, prec, dev.cc) != GGML_PREC_Q8) {
        return false;
    }

    int nthreads = 0;
    const int J = ggml_cuda_mmq_get_J_best(w->type, glu->ne[1], ggml_cuda_mmq_needs_fallback(w->ne[1]),
                                            dev.cc, dev.smpbo, GGML_PREC_Q8, &nthreads);
    const size_t nblocks = ggml_nelements(glu)/QK8_1_MMQ;
    return J > 0 && nblocks*sizeof(block_q8_1_mmq) + mmq_src1_padding(J, nthreads) <= ggml_nbytes(glu);
}

static void ggml_cuda_mul_mat_q_impl(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion, const int q8_layout, const bool prequantized) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32 || dst->type  == GGML_TYPE_BF16);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    // Fused gate/up/GLU: src0 is the up weight, dst the GLU output.
    // Fused scale (no gate): dst is the MUL_MAT whose attached weight scale is applied.
    const ggml_tensor * gate = fusion ? fusion->gate : nullptr;
    ggml_cuda_mm_fusion_args_device fusion_device = {};
    if (fusion) {
        GGML_ASSERT(!fusion->x_bias && !fusion->gate_bias);
        // NVFP4 weight scales (only applied for NVFP4): one value per tensor, or one per expert with ids.
        for (const ggml_tensor * scale : { fusion->x_scale, fusion->gate_scale }) {
            GGML_ASSERT(!scale || (src0->type == GGML_TYPE_NVFP4 && scale->type == GGML_TYPE_F32 && ggml_is_contiguous(scale) &&
                ggml_nelements(scale) == (ids ? src0->ne[2] : 1)));
        }
        if (gate) {
            GGML_ASSERT(!fusion->x_scale == !fusion->gate_scale);
            GGML_ASSERT(gate->type == src0->type && ggml_are_same_shape(gate, src0) && ggml_are_same_stride(gate, src0));
            fusion_device.gate       = gate->data;
            fusion_device.gate_scale = fusion->gate_scale ? fusion->gate_scale->data : nullptr;
            fusion_device.glu_op     = fusion->glu_op;
            fusion_device.glu_limit  = fusion->glu_limit;
        } else {
            GGML_ASSERT(!fusion->gate_scale && fusion->x_scale);
        }
        fusion_device.x_scale = fusion->x_scale ? fusion->x_scale->data : nullptr;
    }

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const int    id    = ggml_cuda_get_device();
    const int    cc    = ggml_cuda_info().devices[id].cc;
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    const char  * src0_d = (const char  *) src0->data;
    void        *  dst_d =                  dst->data;

    // If src0 (or the fused gate weight) is a temporary compute buffer, clear any potential padding.
    for (const ggml_tensor * t : { src0, gate }) {
        if (t && ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            const size_t size_data  = ggml_nbytes(t);
            const size_t size_alloc = ggml_backend_buffer_get_alloc_size(t->buffer, t);
            if (size_alloc > size_data) {
                GGML_ASSERT(ggml_is_contiguously_allocated(t));
                GGML_ASSERT(!t->view_src);
                CUDA_CHECK(cudaMemsetAsync((char *) t->data + size_data, 0, size_alloc - size_data, stream));
            }
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const bool fallback = ggml_cuda_mmq_needs_fallback(ne01);

    // With fusion dst can be the GLU output, not a MUL_MAT; the src1 precision requested by the fused MUL_MATs is in the fusion args.
    const ggml_prec prec_src1 = ggml_cuda_mmq_get_prec_src1(src0->type, fusion ? fusion->prec_src1 : ggml_prec_get_src(dst, 1), cc);

    const bool use_native_fp4 = prec_src1 == GGML_PREC_Q4;
    const size_t y_block_size       = use_native_fp4 ? sizeof(block_fp4_mmq) : sizeof(block_q8_1_mmq);
    const size_t y_values_per_block = use_native_fp4 ? QK_FP4_MMQ            : QK8_1_MMQ;

    int J_best        = 0;
    int nthreads_best = 0;
    {
        int64_t ncols_opt = ne11;
        if (ids) {
            const int64_t n_expert_used = ids->ne[0];
            ncols_opt = ne12;

            // Each expert only sees ne12*n_expert_used/ne02 tokens on average.
            ncols_opt = (ne12*n_expert_used + ne02 - 1) / ne02;
            if (src0->type == GGML_TYPE_IQ2_XXS && fusion && ne12 >= 256 && ncols_opt <= 64 &&
                    !fallback && prec_src1 == GGML_PREC_Q8 && ampere_mma_available(cc)) {
                ncols_opt = 64;
            }
        }

        J_best = ggml_cuda_mmq_get_J_best(src0->type, ncols_opt, fallback, cc, smpbo, prec_src1, &nthreads_best);
    }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const bool q2_down = ids && !fusion && prec_src1 == GGML_PREC_Q8 && ggml_cuda_mmq_q2_K_down_eligible(src0, src1, ids, dst, id);
    if (q2_down) {
        J_best = mmq_q2_K_down_j;
        nthreads_best = WARP_SIZE*MMQ_NWARPS;
    }
#endif
    GGML_ASSERT(J_best > 0);

    const size_t src1_q8_1_padding = mmq_src1_padding(J_best, nthreads_best);

    if (!ids) {
        const int ntj = (ne1 + J_best - 1) / J_best;

        const size_t nbytes_src1_q8_1 = ne13*ne12 * ne11*ne10_padded * y_block_size/y_values_per_block + src1_q8_1_padding;
        ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
        void * packed = nullptr;
        bool ready = false;

        // [TAG_CONVERT_SCRATCH] MMQ packs are transposed and have layout-specific scales and sums.
        if (!prequantized && !use_native_fp4 && ctx.curr_stream_no == 0 && ggml_is_matrix(src1)) {
            ggml_tensor * scratch = ggml_cuda_convert_scratch(src1);
            if (scratch && ggml_get_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_TYPE) == GGML_TYPE_I8 &&
                    ggml_get_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_NROWS) == ne11 && ggml_nbytes(scratch) >= nbytes_src1_q8_1) {
                const int layout = 1 + mmq_get_q8_1_ds_layout(src0->type);
                const int cached = ggml_get_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_LAYOUT);
                if (cached == 0 || cached == layout) {
                    packed = scratch->data;
                    ready = cached == layout;
                    ggml_set_op_params_i32(scratch, GGML_CUDA_CONVERT_PARAM_LAYOUT, layout);
                }
            }
        }
        if (prequantized) {
            GGML_ASSERT(!use_native_fp4 && ggml_nbytes(src1) >= nbytes_src1_q8_1);
            packed = src1->data;
            ready = true;
        } else if (!packed) {
            packed = src1_q8_1.alloc(nbytes_src1_q8_1);
        }
        ggml_cuda_pool_alloc<float> src1_scale(ctx.pool());
        if (src0->type == GGML_TYPE_NVFP4 && use_native_fp4) {
            src1_scale.alloc(ne13*ne12*ne11 + J_best-1); // Needs to be padded for unconditional memory access.
        }

        if (!ready) {
            const int64_t s11 = src1->nb[1] / ts_src1;
            const int64_t s12 = src1->nb[2] / ts_src1;
            const int64_t s13 = src1->nb[3] / ts_src1;
            if (use_native_fp4) {
                static constexpr size_t align_float8 = 32;
                const bool use_aligned_float8 = ggml_cuda_is_aligned(src1, align_float8);
                static_assert(sizeof(block_fp4_mmq) == 4 * sizeof(block_q8_1));
                quantize_mmq_fp4_cuda(src1->data, src1->type, nullptr, packed, src1_scale.ptr, src0->type, use_aligned_float8, ne10, s11, s12, s13, ne10_padded,
                                        ne11, ne12, ne13, stream);

            } else {
                quantize_mmq_q8_1_cuda(src1->data, src1->type, nullptr, packed, src0->type, ne10, s11, s12, s13, ne10_padded,
                                       ne11, ne12, ne13, stream);
            }
            CUDA_CHECK(cudaGetLastError());
        }

        // Stride depends on quantization format
        const int64_t s12 = use_native_fp4 ?
                                ne11 * ne10_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int)) :
                                ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
        const int64_t s13 = ne12*s12;

        const mmq_args args = {
            src0_d, src0->type, (const int *) packed, nullptr, nullptr, dst_d, dst->type,
            src0->type == GGML_TYPE_NVFP4 && use_native_fp4 ? src1_scale.ptr : nullptr,
            ne00, ne01, ne1, s01, ne11, s1,
            ne02, ne12, s02, s12, s2,
            ne03, ne13, s03, s13, s3,
            ntj, J_best, fusion_device, q8_layout};

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        if (src0->type == GGML_TYPE_Q8_0 && dst->type == GGML_TYPE_F32 && prec_src1 == GGML_PREC_Q8 &&
                ggml_is_matrix(src0) && ggml_is_matrix(src1) && ne1 == ne11 && nb01 % sizeof(block_q8_0) == 0 &&
                ggml_cuda_is_aligned(dst, alignof(float)) && ggml_cuda_try_mul_mat_q8_0_async(args, id, stream)) {
            return;
        }
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

        ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);
        return;
    }

    GGML_ASSERT(ne13 == 1);
    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;
    GGML_ASSERT(ne1 == n_expert_used);

    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), ne_get_rows);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), ne_get_rows + J_best-1); // Needs to be padded for unconditional memory access.

    const int ntj = (ne_get_rows + J_best - 1) / J_best + ne02;
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(ctx.pool(), ntj);

    // gate/up activations are broadcast across experts (ne11 == 1): quantize each token once and
    // scatter to its slots. ids_src1 then holds the inverse map (token slot -> compact row).
    const bool dedup_bcast = ne11 == 1 && n_expert_used > 1;

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 12080
    // Native MXFP4 gathers packed tokens with the forward map instead of scattering them to the slots.
    if ((dedup_bcast || (ne11 == n_expert_used && ne11 > 1)) && !fusion && use_native_fp4 && src0->type == GGML_TYPE_MXFP4 &&
            ggml_cuda_mxfp4::try_experts(ctx, src0, src1, ids, dst, J_best, ntj, ids_src1.get(), ids_dst.get(), tile_spec.get())) {
        return;
    }
    if ((dedup_bcast || (ne11 == n_expert_used && ne11 > 1)) &&
            (!fusion || (!fusion->gate && !fusion->x_bias && !fusion->gate_bias && !fusion->gate_scale)) &&
            use_native_fp4 && src0->type == GGML_TYPE_NVFP4 &&
            ggml_cuda_nvfp4_experts::try_experts(ctx, src0, src1, ids, dst, fusion ? fusion->x_scale : nullptr,
                J_best, ntj, ids_src1.get(), ids_dst.get(), tile_spec.get())) {
        return;
    }
#endif

    {
        GGML_ASSERT(ids->nb[0] == ggml_element_size(ids));
        const int si1  = ids->nb[1] / ggml_element_size(ids);
        const int sis1 = nb12 / nb11;

        ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), tile_spec.get(),
            ne02, ne12, n_expert_used, ne11, J_best, si1, sis1, /*write_inverse =*/ dedup_bcast, dst_d, ne0, s1, s2, dst->type, stream);
        CUDA_CHECK(cudaGetLastError());
    }

    const size_t nbytes_src1_q8_1 = ne12*n_expert_used*ne10_padded * y_block_size/y_values_per_block + src1_q8_1_padding;
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), nbytes_src1_q8_1);
    ggml_cuda_pool_alloc<float> src1_scale(ctx.pool());
    if (src0->type == GGML_TYPE_NVFP4 && use_native_fp4) {
        src1_scale.alloc(ne12*n_expert_used + J_best-1); // Needs to be padded for unconditional memory access.
    }

    const int64_t ne11_flat = ne12*n_expert_used;
    const int64_t ne12_flat = 1;
    const int64_t ne13_flat = 1;

    {
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;

        if (use_native_fp4) {
            static constexpr size_t align_float8 = 32;
            const bool use_aligned_float8 = ggml_cuda_is_aligned(src1, align_float8);
            if (dedup_bcast) {
                quantize_scatter_mmq_fp4_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src1_scale.ptr, src0->type, use_aligned_float8, ne10,
                                        /*stride_token=*/s12, ne10_padded, ne12, ne11_flat, n_expert_used, stream);
            } else {
                quantize_mmq_fp4_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src1_scale.ptr, src0->type, use_aligned_float8, ne10, s11, s12, s13,
                                        ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
            }
        } else if (dedup_bcast) {
            quantize_scatter_mmq_q8_1_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src0->type, ne10,
                                    /*stride_token=*/s12, ne10_padded, ne12, ne11_flat, n_expert_used, stream);
        } else {
            quantize_mmq_q8_1_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src0->type, ne10, s11, s12, s13,
                                   ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    static_assert(QK_FP4_MMQ == 8 * QK_MXFP4, "QK_FP4_MMQ needs to be 8 * QK_MXFP4");
    const int64_t s12 = use_native_fp4 ? ne11 * ne10_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int)) :
                                         ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
    const int64_t s13 = ne12*s12;

    // Note that ne02 is used instead of ne12 because the number of y channels determines the z dimension of the CUDA grid.
    const mmq_args args = {
        src0_d, src0->type, (const int *) src1_q8_1.get(), ids_dst.get(), tile_spec.get(), dst_d, dst->type,
        src1_scale.ptr,
        ne00, ne01, ne_get_rows, s01, ne_get_rows, s1,
        ne02,    1, s02, s12, s2,
        ne03, ne13, s03, s13, s3,
        ntj, J_best, fusion_device};

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (q2_down) {
        const dim3 grid((ne01 + mmq_q2_K_down_i - 1)/mmq_q2_K_down_i, ntj);
        mul_mat_q2_K_down<<<grid, dim3(WARP_SIZE, MMQ_NWARPS), 0, stream>>>(args);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
#endif
    ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);
}

void ggml_cuda_mul_mat_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion, ggml_tensor * down) {
    GGML_ASSERT(!down || (!ids && fusion && fusion->gate && down->src[1] == dst));
    const int layout = down ? mmq_get_q8_1_ds_layout(down->src[0]->type) : -1;
    ggml_cuda_mul_mat_q_impl(ctx, src0, src1, ids, dst, fusion, layout, /*prequantized =*/ false);
    if (down) {
        CUDA_CHECK(cudaGetLastError());
        ggml_cuda_mul_mat_q_impl(ctx, down->src[0], dst, nullptr, down, nullptr, -1, /*prequantized =*/ true);
    }
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 12080
// Reuse the expert map for the down product and pack GEGLU directly into its Q8_1 input.
static bool mmq_mxfp4_ds4_down(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * x,
        const ggml_tensor * ids, ggml_tensor * dst, int J, int ntj, int32_t * ids_src1, int32_t * ids_dst, ggml_cuda_mm_id_tile_spec * tile_spec) {
    const auto & dev = ggml_cuda_info().devices[ctx.device];
    const int64_t tokens  = x->ne[2];
    const int64_t experts = w->ne[2];
    const int64_t pairs   = tokens*ids->ne[0];
    const int64_t ncols   = (pairs + experts - 1)/experts;
    const ggml_tensor * down      = dst->src[0];
    const ggml_prec     prec_down = ggml_prec_get_src(dst, 1);
    const bool          fallback  = ggml_cuda_mmq_needs_fallback(down->ne[1]);
    int nthreads = 0;
    if (!ggml_is_quantized(down->type) || !ggml_is_contiguous(down) || down->ne[1] <= 0 || down->ne[1] > INT_MAX/pairs ||
            down->ne[0] != w->ne[1]/2 || down->ne[2] != experts || down->ne[3] != 1 || down->nb[0] != ggml_type_size(down->type) ||
            dst->ne[0] != down->ne[1] || !ggml_cuda_mmq_prec_src1_supported(prec_down) ||
            ggml_cuda_mmq_get_prec_src1(down->type, prec_down, dev.cc) != GGML_PREC_Q8 || !ggml_cuda_should_use_mmq(down->type, dev.cc, tokens, experts) ||
            mmq_get_q8_1_ds_layout(down->type) != MMQ_Q8_1_DS_LAYOUT_DS4 ||
            ggml_cuda_mmq_get_J_best(down->type, ncols, fallback, dev.cc, dev.smpbo, GGML_PREC_Q8, &nthreads) != J ||
            ggml_cuda_mmq_get_config(down->type, J, fallback, dev.cc, GGML_PREC_Q8).K_vram != MMQ_ITER_K) {
        return false;
    }

    const size_t padding = mmq_src1_padding(J, nthreads);
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), pairs*(GGML_PAD(down->ne[0], MMQ_ITER_K)/QK8_1_MMQ)*sizeof(block_q8_1_mmq) + padding);
    if (!ggml_cuda_mxfp4::try_experts<ggml_cuda_mxfp4::output::geglu_q8>(
            ctx, w, x, ids, dst, J, ntj, ids_src1, ids_dst, tile_spec, src1_q8_1.get())) {
        return false;
    }

    const size_t ts = ggml_type_size(down->type);
    const mmq_args args = {
        (const char *) down->data, down->type, (const int *) src1_q8_1.get(), ids_dst, tile_spec, dst->data, dst->type, nullptr,
        down->ne[0], down->ne[1], pairs, int64_t(down->nb[1]/ts), pairs, int64_t(dst->nb[1]/sizeof(float)),
        experts, 1, int64_t(down->nb[2]/ts), 0, int64_t(dst->nb[2]/sizeof(float)),
        1, 1, 0, 0, 0,
        ntj, J, {}};
    ggml_cuda_mul_mat_q_switch_type(ctx, args, ctx.stream(), GGML_PREC_Q8);
    return true;
}
#endif

bool ggml_cuda_mxfp4_geglu(ggml_backend_cuda_context & ctx, const ggml_tensor * merged, ggml_tensor * dst) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 12080
    const ggml_tensor * w   = merged->src[0];
    const ggml_tensor * x   = merged->src[1];
    const ggml_tensor * ids = merged->src[2];

    const int       cc      = ggml_cuda_info().devices[ctx.device].cc;
    const size_t    smpbo   = ggml_cuda_info().devices[ctx.device].smpbo;
    const int64_t   tokens  = x->ne[2];
    const int64_t   slots   = ids->ne[0];
    const int64_t   experts = w->ne[2];
    const ggml_prec prec    = ggml_prec_get_src(merged, 1);

    // The merged product must take the native MXFP4 path of ggml_cuda_mul_mat_q.
    if (w->type != GGML_TYPE_MXFP4 || x->ne[1] != 1 || tokens <= 0 || tokens >= (1 << 22) || slots < 2 || slots >= (1 << 10) ||
            experts <= 0 || experts > UINT16_MAX || dst->ne[1] != slots || !ggml_cuda_mmq_prec_src1_supported(prec) ||
            ggml_cuda_mmq_get_prec_src1(w->type, prec, cc) != GGML_PREC_Q4 || !ggml_cuda_should_use_mmq(w->type, cc, tokens, experts)) {
        return false;
    }

    const int64_t pairs = tokens*slots;
    if (w->ne[1] <= 0 || w->ne[1] > INT_MAX/pairs) {
        return false;
    }
    const int64_t ncols = (pairs + experts - 1)/experts;
    const int     J     = ggml_cuda_mmq_get_J_best(w->type, ncols, ggml_cuda_mmq_needs_fallback(w->ne[1]), cc, smpbo, GGML_PREC_Q4);
    if (J == 0 || (pairs + J - 1)/J + experts > UINT16_MAX) {
        return false;
    }
    const int ntj = (pairs + J - 1)/J + experts;

    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), pairs);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), pairs + J - 1);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(ctx.pool(), ntj);
    if (dst->op != GGML_OP_MUL_MAT_ID) {
        return ggml_cuda_mxfp4::try_experts<ggml_cuda_mxfp4::output::geglu>(
            ctx, w, x, ids, dst, J, ntj, ids_src1.get(), ids_dst.get(), tile_spec.get());
    }

    return mmq_mxfp4_ds4_down(ctx, w, x, ids, dst, J, ntj, ids_src1.get(), ids_dst.get(), tile_spec.get());
#else
    GGML_UNUSED_VARS(ctx, merged, dst);
    return false;
#endif
}

bool ggml_cuda_should_use_mmq(enum ggml_type type, int cc, int64_t ne11, int64_t n_experts) {
#ifdef GGML_CUDA_FORCE_CUBLAS
    return false;
#endif // GGML_CUDA_FORCE_CUBLAS

    bool mmq_supported;

    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
// -------------------------------------------------
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
// -------------------------------------------------
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_NL:
// -------------------------------------------------
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
            mmq_supported = true;
            break;
        default:
            mmq_supported = false;
            break;
    }

    if (!mmq_supported) {
        return false;
    }

    // MMQ tiles require at least 48 KiB per-block shared memory; fall back to BLAS otherwise.
    {
        const int    id    = ggml_cuda_get_device();
        const size_t smpbo = ggml_cuda_info().devices[id].smpbo;
        if (smpbo < 48 * 1024) {
            return false;
        }
    }

    if (turing_mma_available(cc)) {
        return true;
    }

    if (ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_DP4A) {
        // for MoE, mmq is faster even without native dp4a
        // TODO: check if cards older than pascal might benefit from this as well
        return cc >= GGML_CUDA_CC_PASCAL && n_experts > 0;
    }

#ifdef GGML_CUDA_FORCE_MMQ
    return true;
#endif //GGML_CUDA_FORCE_MMQ

    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        return !fp16_mma_hardware_available(cc) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE || n_experts > 0;
    }

    if (amd_mfma_available(cc)) {
        // As of ROCM 7.0 rocblas/tensile performs very poorly on CDNA3 and hipblaslt (via ROCBLAS_USE_HIPBLASLT)
        // performs better but is currently suffering from a crash on this architecture.
        // TODO: Revisit when hipblaslt is fixed on CDNA3
        if (GGML_CUDA_CC_IS_CDNA3(cc)) {
            return true;
        }
        if (n_experts > 64 || ne11 <= 128) {
            return true;
        }
        if (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1) {
            return true;
        }
        if (ne11 <= 256 && (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K)) {
            return true;
        }
        return false;
    }

    if (amd_wmma_available(cc)) {
        if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
            // High expert counts are almost always better on MMQ due to
            //     the synchronization overhead in the cuBLAS/hipBLAS path:
            // https://github.com/ggml-org/llama.cpp/pull/18202
            if (n_experts >= 64) {
                return true;
            }

            // For some quantization types MMQ can have lower peak TOPS than hipBLAS
            //     so it's only faster for sufficiently small batch sizes:
            switch (type) {
                case GGML_TYPE_Q2_K:
                    return ne11 <= 128;
                case GGML_TYPE_Q6_K:
                    return ne11 <= (GGML_CUDA_CC_IS_RDNA3_0(cc) ? 128 : 256);
                case GGML_TYPE_IQ2_XS:
                case GGML_TYPE_IQ2_S:
                    return GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc) || ne11 <= 128;
                default:
                    return true;
            }
        }

        // For RDNA4 MMQ is consistently faster than dequantization + hipBLAS:
        // https://github.com/ggml-org/llama.cpp/pull/18537#issuecomment-3706422301
        return true;
    }

    // gfx900 (Vega 10), gfx909, and gfx90c lack native dp4a, losing to dequant + hipBLAS
    // for dense matrices; keep MMQ only for MoE, where the
    // hipBLAS path is much slower.
    if (cc == GGML_CUDA_CC_VEGA || GGML_CUDA_CC_IS_GCN_APU(cc)) {
        return n_experts > 0;
    }

    // MUSA: the MMQ kernels compute wrong values on PH1 (MTT S5000).
    if (cc == GGML_CUDA_CC_PH1) {
        return false;
    }

    return (!GGML_CUDA_CC_IS_CDNA(cc)) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE;
}

bool ggml_cuda_mmq_fusion_is_efficient(
        const ggml_type type, const ggml_prec prec_requested, const int64_t nrows_x, const int64_t ncols, const int64_t nchannels, const int device) {
    const int    cc    = ggml_cuda_info().devices[device].cc;
    const int    nsm   = ggml_cuda_info().devices[device].nsm;
    const size_t smpbo = ggml_cuda_info().devices[device].smpbo;

    // Same tile width as ggml_cuda_mul_mat_q; the fused kernel has no fallback and writes I/2 output rows per tile.
    const bool      fallback  = false;
    const ggml_prec prec_src1 = ggml_cuda_mmq_get_prec_src1(type, prec_requested, cc);
    const int       J_best    = ggml_cuda_mmq_get_J_best(type, ncols, fallback, cc, smpbo, prec_src1);
    if (J_best == 0) {
        return false;
    }
    const int64_t nrows_tile = ggml_cuda_mmq_get_config(type, J_best, fallback, cc, prec_src1).I / 2;
    const int64_t ntiles     = (ncols + J_best - 1)/J_best * ((nrows_x + nrows_tile - 1)/nrows_tile) * nchannels;
    // Same condition as launch_mul_mat_q uses to run the stream-k kernel with one block per tile.
    const int64_t tiles_nwaves             = (ntiles + nsm - 1) / nsm;
    const int64_t tiles_efficiency_percent = 100 * ntiles / (nsm*tiles_nwaves);
    return tiles_efficiency_percent >= 90;
}

static int ggml_cuda_mmq_get_J_best_q8_1(const ggml_tensor * src0, const int64_t ncols, int * nthreads) {
    const int    id    = ggml_cuda_get_device();
    const int    cc    = ggml_cuda_info().devices[id].cc;
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;
    GGML_ASSERT(ggml_cuda_mmq_get_prec_src1(src0->type, GGML_PREC_Q8, cc) == GGML_PREC_Q8);
    const int J = ggml_cuda_mmq_get_J_best(src0->type, ncols, ggml_cuda_mmq_needs_fallback(src0->ne[1]), cc, smpbo, GGML_PREC_Q8, nthreads);
    GGML_ASSERT(J > 0);
    return J;
}

size_t ggml_cuda_mul_mat_q_q8_1_size(const ggml_tensor * src0, const int64_t ncols) {
    int nthreads = 0;
    const int J = ggml_cuda_mmq_get_J_best_q8_1(src0, ncols, &nthreads);
    return ncols * GGML_PAD(src0->ne[0], MATRIX_ROW_PADDING) * sizeof(block_q8_1) / QK8_1 + mmq_src1_padding(J, nthreads);
}

void ggml_cuda_mul_mat_q_q8_1(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const void * src1_q8_1, const int64_t ncols, float * dst) {
    GGML_ASSERT(ggml_is_matrix(src0) && src0->nb[0] == ggml_type_size(src0->type));
    GGML_ASSERT(src0->ne[0] % MATRIX_ROW_PADDING == 0);

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t s01  = src0->nb[1] / ggml_type_size(src0->type);
    const int64_t s12  = ncols * ne00 * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
    const int     J    = ggml_cuda_mmq_get_J_best_q8_1(src0, ncols, nullptr);

    const mmq_args args = {
        (const char *) src0->data, src0->type, (const int *) src1_q8_1, nullptr, nullptr, dst, GGML_TYPE_F32, nullptr,
        ne00, ne01, ncols, s01, ncols, ne01,
        1, 1, ne01 * s01, s12, ne01 * ncols,
        1, 1, ne01 * s01, s12, ne01 * ncols,
        (ncols + J - 1) / J, J, {}};
    ggml_cuda_mul_mat_q_switch_type(ctx, args, ctx.stream(), GGML_PREC_Q8);
}

bool ggml_cuda_mul_mat_q_cols_independent(const ggml_tensor * src0) {
    const int       cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const bool      fallback  = ggml_cuda_mmq_needs_fallback(src0->ne[1]);
    const ggml_prec prec_src1 = ggml_cuda_mmq_get_prec_src1(src0->type, GGML_PREC_UNDEFINED, cc);
    // Stream-K splits a tile only at multiples of K_vram.
    for (int J = 8; J <= 128; J += 8) {
        const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(src0->type, J, fallback, cc, prec_src1);
        if (config.type != GGML_TYPE_COUNT && config.stream_k && src0->ne[0] > config.K_vram) {
            return false;
        }
    }
    return true;
}

bool ggml_cuda_mmq_splits_k(
        const ggml_type type, const ggml_prec prec_requested, const int64_t ne00, const int64_t ne01, const int64_t ncols, const int64_t n_experts,
        const int64_t n_expert_used, const int device) {
    const int    cc    = ggml_cuda_info().devices[device].cc;
    const int    nsm   = ggml_cuda_info().devices[device].nsm;
    const size_t smpbo = ggml_cuda_info().devices[device].smpbo;

    // Same tile width as ggml_cuda_mul_mat_q.
    const bool      fallback  = ggml_cuda_mmq_needs_fallback(ne01);
    const ggml_prec prec_src1 = ggml_cuda_mmq_get_prec_src1(type, prec_requested, cc);
    const int64_t   nrows_y   = n_experts > 0 ? ncols*n_expert_used : ncols;
    const int64_t   ncols_opt = n_experts > 0 ? (nrows_y + n_experts - 1)/n_experts : ncols;
    const int       J         = ggml_cuda_mmq_get_J_best(type, ncols_opt, fallback, cc, smpbo, prec_src1);
    if (J == 0) {
        return true;
    }
    const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(type, J, fallback, cc, prec_src1);
    if (!config.stream_k) {
        return false;
    }

    // Same choice of kernel and grid as launch_mul_mat_q.
    const int64_t ntiles_dst               = ((nrows_y + J - 1)/J + std::max<int64_t>(n_experts, 0)) * ((ne01 + config.I - 1)/config.I);
    const int64_t tiles_nwaves             = (ntiles_dst + nsm - 1) / nsm;
    const int64_t tiles_efficiency_percent = 100 * ntiles_dst / (nsm*tiles_nwaves);
    const bool    multi_block_cu           = GGML_CUDA_CC_IS_GCN(cc) || GGML_CUDA_CC_IS_CDNA(cc);
    const int64_t stream_k_blocks          = multi_block_cu ? nsm * config.occupancy : nsm;
    const int64_t k_chunks                 = (ne00 + config.K_vram - 1) / config.K_vram;
    if (multi_block_cu && (tiles_efficiency_percent >= 90 || ntiles_dst >= 2*stream_k_blocks || k_chunks <= config.occupancy * tiles_nwaves)) {
        return false;
    }
    const int64_t nwork   = ntiles_dst * k_chunks;
    int64_t       nblocks = GGML_CUDA_CC_IS_NVIDIA(cc) && tiles_efficiency_percent >= 90 ? ntiles_dst : std::min(stream_k_blocks, nwork);
    if (multi_block_cu && ntiles_dst < nsm) {
        nblocks = std::min<int64_t>(nwork, nsm * std::max(1, 512 / config.nthreads));
    }

    // Without a fixup every block gets whole tiles, else check the first K block of each block as mul_mat_q.
    if (ntiles_dst % nblocks == 0) {
        return false;
    }
    const int64_t blocks_per_ne00 = ne00 / ggml_blck_size(type);
    const int64_t blocks_per_iter = config.K_vram / ggml_blck_size(type);
    for (int64_t b = 1; b < nblocks; ++b) {
        int64_t kbc = b*ntiles_dst*blocks_per_ne00 / nblocks;
        kbc -= kbc % blocks_per_ne00 % blocks_per_iter;
        if (kbc % blocks_per_ne00 != 0) {
            return true;
        }
    }
    return false;
}
