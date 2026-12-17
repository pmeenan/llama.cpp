#pragma once

#include "common.cuh"
#include "cp-async.cuh"
#include "mma.cuh"
#include "mmq.cuh"

static constexpr int mmq_pair_j = 64;

template <ggml_type type, bool write_q8>
static __global__ __launch_bounds__(WARP_SIZE*MMQ_NWARPS, 1) void mmq_pair_glu_up(const mmq_args args) {
#if defined(AMPERE_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE)
    constexpr int J = mmq_pair_j;
    constexpr int rows = ggml_cuda_mmq_get_I(type, J, false, GGML_PREC_Q8)/2;
    const ggml_cuda_mm_id_tile_spec tile = args.tile_spec[blockIdx.y];
    const int nc = tile.col_high - tile.col_low;
    if (nc <= 0) {
        return;
    }

    // A packed column stays in expert order. F32 goes back to its token and slot.
    extern __shared__ __align__(16) int data_mul_mat_q[];
    const int j = threadIdx.y*ggml_cuda_get_physical_warp_size() + threadIdx.x;
    if (j < nc) {
        data_mul_mat_q[j] = write_q8 ? j : args.ids_dst[tile.col_low + j];
    }
    __syncthreads();

    const int row = blockIdx.x*rows;
    const int offset = tile.expert*args.stride_channel_x + row*args.stride_row_x;
    const int * y = args.y + tile.col_low*(sizeof(block_q8_1_mmq)/sizeof(int));
    mul_mat_q_process_tile<type, J, false, false, GGML_PREC_Q8, true>(
        args.x, (const char *) args.fusion.gate, offset, y, data_mul_mat_q, args.dst, row, nullptr, nullptr,
        args.fusion.glu_op, args.fusion.glu_limit, nullptr, nullptr, args.stride_row_x, args.ncols_y, args.nrows_dst,
        rows - 1, nc, 0, args.ncols_x/QK_K, GGML_TYPE_F32, write_q8 ? MMQ_Q8_1_DS_LAYOUT_D4 : -1, blockIdx.x, tile.col_low);
#else
    GGML_UNUSED(args);
    NO_DEVICE_CODE;
#endif
}

template <ggml_type type, bool write_q8>
static void launch_mmq_pair(const mmq_args & args, size_t smem, cudaStream_t stream) {
    CUDA_SET_SHARED_MEMORY_LIMIT((mmq_pair_glu_up<type, write_q8>), smem);
    mmq_pair_glu_up<type, write_q8><<<dim3(args.nrows_x/64, args.ntj), dim3(WARP_SIZE, MMQ_NWARPS), smem, stream>>>(args);
}

static constexpr int mmq_iq4_nl_pitch = 7;
static constexpr size_t mmq_iq4_nl_smem = 2*128*(mmq_iq4_nl_pitch*sizeof(uint4) + sizeof(block_q8_1_mmq));

static __global__ __launch_bounds__(WARP_SIZE*MMQ_NWARPS, 1) void mul_mat_iq4_nl_async(const mmq_args args) {
#if defined(AMPERE_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE)
    using tile_A = ggml_cuda_mma::tile<16, 8, int>;
    using tile_B = ggml_cuda_mma::tile< 8, 8, int>;
    using tile_C = ggml_cuda_mma::tile<16, 8, int>;
    constexpr int T = 128;
    constexpr int pitch = mmq_iq4_nl_pitch;
    constexpr int bytes = 4*sizeof(block_iq4_nl);
    constexpr int nvec = sizeof(block_q8_1_mmq)/sizeof(uint4);
    extern __shared__ uint4 data_mmq_iq4_nl[];
    uint4 * sx = data_mmq_iq4_nl;
    uint4 * sy = sx + 2*T*pitch;

    const ggml_cuda_mm_id_tile_spec tile = args.tile_spec[blockIdx.y];
    const int nc = tile.col_high - tile.col_low;
    if (nc <= 0) {
        return;
    }
    const int row0 = blockIdx.x*T;
    const int steps = args.ncols_x/QK8_1_MMQ;
    const int64_t size = args.nrows_x*steps*bytes;
    const char * x = args.x + tile.expert*args.stride_channel_x*sizeof(block_iq4_nl);
    const int i0 = (threadIdx.y / 4)*64;
    const int j0 = (threadIdx.y % 4)*32;
    float sum[4][4][tile_C::ne] = {};

    auto load = [&](int step) {
        mmq_load_async_x<bytes, pitch>(sx + (step%2)*T*pitch, x, size, row0, args.nrows_x, steps, step);
        mmq_load_async_y(sy + (step%2)*T*nvec, args, step, tile.col_low, nc);
        cp_async_commit_group();
    };
    load(0);
    for (int step = 0; step < steps; ++step) {
        if (step + 1 < steps) {
            load(step + 1);
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        __syncthreads();
        const block_q8_1_mmq * y = (const block_q8_1_mmq *) (sy + (step%2)*T*nvec);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            tile_A a[4];
            float dx[4][2];
#pragma unroll
            for (int m = 0; m < 4; ++m) {
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const int i = i0 + m*tile_C::I + tile_C::get_i(2*r);
                    const int shift = ((uint32_t(row0 + i)*steps + step)*bytes) & 15;
                    const block_iq4_nl * row = (const block_iq4_nl *) ((const char *) (sx + ((step%2)*T + i)*pitch) + shift);
                    const int2 q = get_int_from_table_16(get_int_b2(row[k].qs, threadIdx.x%4), kvalues_iq4nl);
                    a[m].x[r] = q.x;
                    a[m].x[r + 2] = q.y;
                    dx[m][r] = __half2float(row[k].d);
                }
            }
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int j = j0 + n*tile_C::J;
                tile_B b;
                ggml_cuda_mma::load_generic(b, (const int *) y[j].qs + k*QI8_1, MMQ_TILE_Y_K);
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    tile_C c;
                    ggml_cuda_mma::mma(c, a[m], b);
#pragma unroll
                    for (int l = 0; l < tile_C::ne; ++l) {
                        const float dy = y[j + tile_C::get_j(l)].d4[k];
                        sum[m][n][l] = fmaf(float(c.x[l]), dx[m][l/2]*dy, sum[m][n][l]);
                    }
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int n = 0; n < 4; ++n) {
#pragma unroll
        for (int l = 0; l < tile_C::ne; ++l) {
            const int j = j0 + n*tile_C::J + tile_C::get_j(l);
            if (j >= nc) {
                continue;
            }
            const int64_t base = args.ids_dst[tile.col_low + j]*args.nrows_dst;
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int i = row0 + i0 + m*tile_C::I + tile_C::get_i(l);
                if (i < args.nrows_x) {
                    if (args.type_dst == GGML_TYPE_BF16) {
                        ((nv_bfloat16 *) args.dst)[base + i] = ggml_cuda_cast<nv_bfloat16>(sum[m][n][l]);
                    } else {
                        ((float *) args.dst)[base + i] = sum[m][n][l];
                    }
                }
            }
        }
    }
#else
    GGML_UNUSED(args);
    NO_DEVICE_CODE;
#endif
}

static void launch_mmq_iq4_nl_async(const mmq_args & args, cudaStream_t stream) {
    CUDA_SET_SHARED_MEMORY_LIMIT(mul_mat_iq4_nl_async, mmq_iq4_nl_smem);
    mul_mat_iq4_nl_async<<<dim3((args.nrows_x + 127)/128, args.ntj), dim3(WARP_SIZE, MMQ_NWARPS), mmq_iq4_nl_smem, stream>>>(args);
}

static bool try_mmq_iq4_nl_async(const mmq_args & args, cudaStream_t stream) {
    const auto & dev = ggml_cuda_info().devices[ggml_cuda_get_device()];
    if (!args.ids_dst || !args.tile_spec || args.J_best != 128 || args.ntj <= 0 || args.ntj > UINT16_MAX ||
            args.nsamples_x != 1 || args.nsamples_y != 1 || args.nchannels_y != 1 ||
            args.fusion.gate || args.fusion.x_bias || args.fusion.gate_bias || args.fusion.x_scale || args.fusion.gate_scale ||
            args.fusion.shared_up || args.fusion.shared_gate || args.fusion.shared_dst || args.y_scale || args.q8_layout >= 0 ||
            (args.type_dst != GGML_TYPE_F32 && args.type_dst != GGML_TYPE_BF16) ||
            args.ncols_x <= 0 || args.ncols_x > INT_MAX || args.ncols_x % QK8_1_MMQ || args.stride_row_x != args.ncols_x/QK4_NL ||
            args.nrows_x <= 0 || args.nrows_x > INT_MAX || args.nrows_dst != args.nrows_x ||
            args.ncols_y != args.ncols_dst || args.stride_channel_x % 8 ||
            (uintptr_t(args.x) | uintptr_t(args.y)) % sizeof(uint4) || uintptr_t(args.dst) % alignof(float) ||
            !ampere_mma_available(dev.cc) || !cp_async_available(dev.cc) || dev.smpbo < mmq_iq4_nl_smem) {
        return false;
    }
    launch_mmq_iq4_nl_async(args, stream);
    return true;
}

template <bool write_q8>
static void launch_mmq_pair_type(const mmq_args & args, size_t smem, cudaStream_t stream) {
    switch (args.type_x) {
        case GGML_TYPE_IQ2_XXS: launch_mmq_pair<GGML_TYPE_IQ2_XXS, write_q8>(args, smem, stream); break;
        case GGML_TYPE_IQ2_S:   launch_mmq_pair<GGML_TYPE_IQ2_S,   write_q8>(args, smem, stream); break;
        case GGML_TYPE_IQ3_XXS: launch_mmq_pair<GGML_TYPE_IQ3_XXS, write_q8>(args, smem, stream); break;
        case GGML_TYPE_IQ3_S:   launch_mmq_pair<GGML_TYPE_IQ3_S,   write_q8>(args, smem, stream); break;
        default: GGML_ABORT("unsupported low-bit expert type");
    }
}

bool ggml_cuda_try_lowbit_pair(ggml_backend_cuda_context & ctx, const ggml_tensor * up, const ggml_tensor * gate,
        ggml_tensor * glu, ggml_tensor * down, bool compact_down) {
    const auto & dev = ggml_cuda_info().devices[ctx.device];
    const ggml_tensor * w = up->src[0];
    const ggml_tensor * input = up->src[1];
    const ggml_tensor * ids = up->src[2];
    const int64_t k = w->ne[0];
    const int64_t width = w->ne[1];
    const int64_t experts = w->ne[2];
    const int64_t slots = ids->ne[0];
    const int64_t tokens = ids->ne[1];
    if (!ampere_mma_available(dev.cc) || !cp_async_available(dev.cc) || !ggml_cuda_mmq_lowbit_pair(w->type) ||
            gate->src[0]->type != w->type || gate->src[1] != input || gate->src[2] != ids ||
            !ggml_are_same_shape(w, gate->src[0]) || !ggml_are_same_stride(w, gate->src[0]) ||
            slots <= 0 || slots >= (1 << 10) || slots > experts || experts > UINT16_MAX || tokens <= 0 || tokens >= (1 << 22) ||
            ids->type != GGML_TYPE_I32 || !ggml_is_matrix(ids) || ids->nb[0] != sizeof(int32_t) ||
            ids->nb[1] < size_t(slots)*sizeof(int32_t) || ids->nb[1] % sizeof(int32_t) || ids->nb[1]/sizeof(int32_t) > size_t(INT_MAX/tokens) ||
            !ggml_cuda_is_aligned(ids, alignof(int32_t))) {
        return false;
    }
    const int64_t cols = slots*tokens;
    const int64_t ntj = (cols + mmq_pair_j - 1)/mmq_pair_j + experts;
    if (ntj > UINT16_MAX || width <= 0 || width % QK8_1_MMQ || width > INT_MAX/cols ||
            k <= 0 || k % QK_K || k > INT_MAX/cols || k > UINT16_MAX*(4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ) ||
            k/QK_K > INT_MAX/width/experts || w->ne[3] != 1 || input->type != GGML_TYPE_F32 ||
            input->ne[0] != k || input->ne[1] != 1 || input->ne[2] != tokens || input->ne[3] != 1 ||
            !ggml_is_contiguous(input) || !ggml_cuda_is_aligned(input, alignof(float4)) ||
            glu->type != GGML_TYPE_F32 || !ggml_is_contiguous(glu) || !ggml_cuda_is_aligned(glu, alignof(float4)) ||
            glu->ne[0] != width || glu->ne[1] != slots || glu->ne[2] != tokens || glu->ne[3] != 1 ||
            up->type != GGML_TYPE_F32 || gate->type != GGML_TYPE_F32 || !ggml_are_same_shape(up, glu) || !ggml_are_same_shape(gate, glu)) {
        return false;
    }
    const auto cfg = ggml_cuda_mmq_get_config(w->type, mmq_pair_j, false, dev.cc, GGML_PREC_Q8);
    if (cfg.type != w->type || cfg.I != 128 || cfg.nthreads != WARP_SIZE*MMQ_NWARPS || cfg.K_vram != QK_K) {
        return false;
    }
    const size_t smem = mmq_get_nbytes_shared(cfg, dev.cc);
    if (smem > dev.smpbo) {
        return false;
    }
    if (down) {
        const ggml_tensor * wd = down->src[0];
        if (wd->type != GGML_TYPE_IQ4_NL || wd->ne[0] != width || wd->ne[1] != down->ne[0] || wd->ne[2] != experts || wd->ne[3] != 1 ||
                down->ne[0] <= 0 || down->ne[0] > INT_MAX/cols || down->ne[1] != slots || down->ne[2] != tokens || down->ne[3] != 1 ||
                (down->type != GGML_TYPE_F32 && down->type != GGML_TYPE_BF16) || !ggml_is_contiguous(down) ||
                uintptr_t(down->data) % alignof(float) || (width/QK4_NL*down->ne[0]) % 8 || dev.smpbo < mmq_iq4_nl_smem) {
            return false;
        }
    }

    const int64_t padded = GGML_PAD(k, MATRIX_ROW_PADDING);
    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<int32_t> src(ctx.pool(), cols);
    ggml_cuda_pool_alloc<int32_t> dst(ctx.pool(), cols);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tiles(ctx.pool(), ntj);
    ggml_cuda_pool_alloc<block_q8_1_mmq> packed(ctx.pool(), cols*(padded/QK8_1_MMQ) + mmq_pair_j);
    GGML_ASSERT(!compact_down || down);
    ggml_tensor * out = down ? down : glu;
    const ggml_type out_type = compact_down ? GGML_TYPE_BF16 : out->type;
    auto map = [&](int J, bool inverse) {
        ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, src.get(), dst.get(), tiles.get(),
            experts, tokens, slots, inverse ? 1 : slots, J, ids->nb[1]/sizeof(int32_t), inverse ? 1 : slots, inverse,
            out->data, out->ne[0], out->ne[0], out->ne[0]*slots, out_type, stream);
        CUDA_CHECK(cudaGetLastError());
    };
    map(mmq_pair_j, true);
    quantize_scatter_mmq_q8_1_cuda(input->data, input->type, src.get(), packed.get(), w->type, k, k, padded, tokens, cols, slots, stream);
    CUDA_CHECK(cudaGetLastError());

    const int64_t blocks = k/QK_K;
    mmq_args args = {
        (const char *) w->data, w->type, (const int *) packed.get(), dst.get(), tiles.get(), glu->data, glu->type, nullptr,
        k, width, cols, blocks, cols, width, experts, 1, width*blocks, 0, width*slots, 1, 1, 0, 0, 0, ntj, mmq_pair_j};
    args.fusion.gate = gate->src[0]->data;
    args.fusion.glu_op = ggml_get_glu_op(glu);
    args.fusion.glu_limit = ggml_get_op_params_f32(glu, 3);
    if (!down) {
        launch_mmq_pair_type<false>(args, smem, stream);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    launch_mmq_pair_type<true>(args, smem, stream);
    CUDA_CHECK(cudaGetLastError());

    // Changing tile width preserves the compact order of the expert columns.
    map(128, false);
    const ggml_tensor * wd = down->src[0];
    const int64_t rows = down->ne[0];
    const mmq_args d = {
        (const char *) wd->data, wd->type, (const int *) glu->data, dst.get(), tiles.get(), down->data, out_type, nullptr,
        width, rows, cols, width/QK4_NL, cols, rows, experts, 1, rows*(width/QK4_NL), 0, rows*slots, 1, 1, 0, 0, 0,
        (cols + 127)/128 + experts, 128};
    launch_mmq_iq4_nl_async(d, stream);
    return true;
}
