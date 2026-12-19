#pragma once

// Find the first and last K/V block of each tile with a visible mask value, only -inf is hidden.
// The first half of the warps scans forward, the second half backward, each warp reads every groups-th row.
template<int ncols1, int batch, int groups>
static __global__ void flash_attn_range_scan(const uint4 * mask, int2 * bounds, int cells, int rows) {
    constexpr int width = sizeof(uint4)/sizeof(half);
    constexpr int step = WARP_SIZE*width;
    static_assert(step == FATTN_KQ_STRIDE && step % batch == 0, "bad mask stride");
    const int jt = blockIdx.x;
    const int warp = threadIdx.y;
    const int j0 = jt*ncols1 + warp%groups;
    const int j1 = min((jt+1)*ncols1, rows);
    const bool begin = warp < groups;
    const int pitch = cells/width;

    ggml_cuda_pdl_sync();
    int bound = begin ? cells : 0;
    for (int i = begin ? 0 : cells - step; i >= 0 && i < cells; i += begin ? step : -step) {
        uint32_t live = 0;
#pragma unroll
        for (int j = j0; j < j0 + ncols1; j += groups) {
            if (j < j1) {
                const uint4 m = mask[int64_t(j)*pitch + i/width + threadIdx.x];
                constexpr uint32_t hidden = 0xfc00fc00u;
                live |= (m.x ^ hidden) | (m.y ^ hidden) | (m.z ^ hidden) | (m.w ^ hidden);
            }
        }
        const unsigned lanes = ggml_cuda_ballot(live != 0);
        if (lanes) {
            bound = i + width*(begin ? __ffs(lanes) - 1 : WARP_SIZE - __clz(lanes));
            break;
        }
    }

    __shared__ int ends[2*groups];
    if (threadIdx.x == 0) {
        ends[warp] = bound;
    }
    __syncthreads();
    if (warp == 0 && threadIdx.x == 0) {
        int lo = ends[0];
        int hi = ends[groups];
#pragma unroll
        for (int g = 1; g < groups; ++g) {
            lo = min(lo, ends[g]);
            hi = max(hi, ends[g + groups]);
        }
        bounds[jt] = hi ? make_int2(lo/batch, (hi + batch - 1)/batch) : make_int2(0, 0);
    }
}

template<int D, int ncols1, int ncols2, bool pipe>
__launch_bounds__(ggml_cuda_fattn_mma_get_nthreads(D, D, ncols1*ncols2), ggml_cuda_fattn_mma_get_occupancy(D, D, ncols1*ncols2))
static __global__ void flash_attn_range(
        const float2 * q, const half2 * k, const half2 * v, const half * mask, const int2 * bounds,
        float2 * dst, float2 * meta, const float scale, const uint3 rows, const int heads, const int groups_per_kv,
        const int iter_j, const int iter_k, const int work, const int parts,
        const int sq1, const int sq2, const int sk1, const int sk2, const int sv1, const int sv2) {
#if defined(AMPERE_MMA_AVAILABLE)
    constexpr int nwarps = ggml_cuda_fattn_mma_get_nthreads(D, D, ncols1*ncols2)/WARP_SIZE;
    constexpr int batch = ggml_cuda_fattn_mma_get_nbatch_fa(D, D, ncols1*ncols2);
    constexpr bool rotate = ggml_cuda_fattn_mma_get_nstages(D, D, ncols1, ncols2, false) > 1;
    const int blocks = gridDim.x;
    const auto cut = [&](int b) { return int(int64_t(b)*work/blocks); };

    ggml_cuda_pdl_sync();
    const bool split = int(blockIdx.y) < parts;
    int jt, h, start, count;
    if (split) {
        // The first half goes to the previous block's fixup slot. The second half writes dst.
        const bool first = blockIdx.y == 0;
        const int b = blockIdx.x + int(first);
        const int edge = cut(b);
        const int rem = edge % iter_k;
        if (rem == 0) {
            return;
        }
        const int tile = edge/iter_k;
        h  = tile/iter_j;
        jt = tile%iter_j;
        const int pos = first ? edge - rem : edge;
        start = rotate ? (pos - cut(b-1))%iter_k : pos%iter_k;
        count = first ? rem : iter_k - rem;
    } else {
        // Whole tiles follow the split tiles and keep the K rotation of the block that owns them.
        const int tile = (int(blockIdx.y) - parts)*blocks + blockIdx.x;
        if (tile >= work/iter_k) {
            return;
        }
        h  = tile/iter_j;
        jt = iter_j - 1 - tile%iter_j;
        const int pos = (h*iter_j + jt)*iter_k;
        const int owner = ((int64_t(pos) + 1)*blocks - 1)/work;
        if (cut(owner+1) < pos + iter_k) {
            return;
        }
        start = rotate ? (pos - cut(owner))%iter_k : 0;
        count = iter_k;
    }

    // Rebase K, V and the mask to the first visible block, the K/V order stays the same.
    const int2 range = bounds[jt];
    int base = range.x;
    int size = range.y - base;
    int kb0  = start >= base && start < range.y ? start - base : 0;
    int len  = size;
    if (split) {
        const int end = start + count;
        const int pre = max(0, min(end, range.y) - max(start, base));
        const int post = max(0, min(end - iter_k, range.y) - base);
        len = pre + post;
        if (!len) {
            base = max(start, min(base, end - 1));
            len = size = 1;
        }
    } else if (!len) {
        base = start;
        len = size = 1;
    }

    const int offset = base*batch;
    const int hq = h*ncols2;
    const int hk = h/groups_per_kv;
    const auto run = [&](auto needs_fixup, auto is_fixup) {
        flash_attn_ext_f16_process_tile<D, D, ncols1, ncols2, nwarps, false, false, false,
            decltype(needs_fixup)::value, decltype(is_fixup)::value, half2, half2, pipe>(
            q + sq2*hq, k + sk2*hk + sk1*offset, v + sv2*hk + sv1*offset, mask + offset, nullptr, nullptr,
            dst + hq*(D/2), meta, scale, 1.0f, 0.0f, rows, heads, ncols2, size*batch,
            sq1, sq2, sk1, sv1, iter_k*batch, jt, 0, kb0, kb0 + len, size);
    };
    if (!split) {
        run(std::false_type{}, std::false_type{});
    } else if (blockIdx.y == 1) {
        run(std::true_type{}, std::false_type{});
    } else {
        run(std::false_type{}, std::true_type{});
    }
#else
    GGML_UNUSED_VARS(q, k, v, mask, bounds, dst, meta, scale, rows, heads, groups_per_kv, iter_j, iter_k, work, parts, sq1, sq2, sk1, sk2, sv1, sv2);
    NO_DEVICE_CODE;
#endif
}

// Each CUDA block runs its stock stream-K pieces with the stock fixup slots and K/V order, skipping fully masked K/V blocks.
template<int D, int ncols1, int ncols2, bool pipe>
__launch_bounds__(ggml_cuda_fattn_mma_get_nthreads(D, D, ncols1*ncols2), ggml_cuda_fattn_mma_get_occupancy(D, D, ncols1*ncols2))
static __global__ void flash_attn_range_stream(
        const float2 * q, const half2 * k, const half2 * v, const half * mask, const int2 * bounds,
        float2 * dst, float2 * meta, const float scale, const uint3 rows, const int heads, const int groups_per_kv,
        const int iter_j, const int iter_k, const int work,
        const int sq1, const int sq2, const int sk1, const int sk2, const int sv1, const int sv2) {
#if defined(AMPERE_MMA_AVAILABLE)
    constexpr int nwarps = ggml_cuda_fattn_mma_get_nthreads(D, D, ncols1*ncols2)/WARP_SIZE;
    constexpr int batch = ggml_cuda_fattn_mma_get_nbatch_fa(D, D, ncols1*ncols2);
    constexpr bool rotate = ggml_cuda_fattn_mma_get_nstages(D, D, ncols1, ncols2, false) > 1;
    const int blocks = gridDim.x;
    const auto cut = [&](int b) { return int(int64_t(b)*work/blocks); };

    ggml_cuda_pdl_sync();
    const int stop = cut(blockIdx.x + 1);
    for (int kbc = cut(blockIdx.x); kbc < stop; kbc += iter_k - kbc % iter_k) {
        const int tile = kbc/iter_k;
        const int h    = tile/iter_j;
        const int jt   = tile%iter_j;
        const int pos  = tile*iter_k;
        const int p0   = kbc - pos;
        const int p1   = min(iter_k, stop - pos);

        // Piece position p reads K/V block (rot + p) % iter_k, rot comes from the CUDA block that started the tile.
        const int owner = ((int64_t(pos) + 1)*blocks - 1)/work;
        const int rot   = rotate ? (pos - cut(owner)) % iter_k : 0;

        // The visible blocks lo, lo+1, ... are at positions a, a+1, ... modulo iter_k.
        const int2 range = bounds[jt];
        const int n    = range.y - range.x;
        const int a    = (range.x - rot + iter_k) % iter_k;
        const int tail = iter_k - a;
        const auto seen = [&](const int p) {
            return min(max(p - a, 0), min(n, tail)) + max(0, min(n, p + tail) - tail);
        };
        const int skip = seen(p0);
        int len  = seen(p1) - skip;
        int base = range.x;
        int size = n;
        int kb0  = n > tail ? (tail + skip) % n : skip;
        if (!len) {
            // Process one masked block to write an empty partial result.
            base = (rot + p0) % iter_k;
            size = len = 1;
            kb0  = 0;
        }

        const int offset = base*batch;
        const int hq = h*ncols2;
        const int hk = h/groups_per_kv;
        const auto run = [&](auto needs_fixup, auto is_fixup) {
            flash_attn_ext_f16_process_tile<D, D, ncols1, ncols2, nwarps, false, false, false,
                decltype(needs_fixup)::value, decltype(is_fixup)::value, half2, half2, pipe>(
                q + sq2*hq, k + sk2*hk + sk1*offset, v + sv2*hk + sv1*offset, mask + offset, nullptr, nullptr,
                dst + hq*(D/2), meta, scale, 1.0f, 0.0f, rows, heads, ncols2, size*batch,
                sq1, sq2, sk1, sv1, iter_k*batch, jt, 0, kb0, kb0 + len, size);
        };
        if (p1 != iter_k) {
            run(std::false_type{}, std::true_type{});
        } else if (p0 != 0) {
            run(std::true_type{}, std::false_type{});
        } else {
            run(std::false_type{}, std::false_type{});
        }
    }
#else
    GGML_UNUSED_VARS(q, k, v, mask, bounds, dst, meta, scale, rows, heads, groups_per_kv, iter_j, iter_k, work, sq1, sq2, sk1, sk2, sv1, sv2);
    NO_DEVICE_CODE;
#endif
}

template<int D, int ncols1, int ncols2, bool pipe>
static void launch_fattn_range(ggml_backend_cuda_context & ctx, ggml_tensor * dst, dim3 threads, size_t smem, int blocks, float2 * meta, bool tile_grid) {
    const ggml_tensor * q    = dst->src[0];
    const ggml_tensor * k    = dst->src[1];
    const ggml_tensor * v    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    constexpr int batch = 32;
    constexpr int groups = 4;
    const int iter_k = k->ne[1]/batch;
    const int iter_j = (q->ne[1] + ncols1 - 1)/ncols1;
    const int groups_per_kv = q->ne[2]/k->ne[2]/ncols2;
    const int tiles = iter_j*k->ne[2]*groups_per_kv;
    ggml_cuda_pool_alloc<int2> bounds(ctx.pool(), iter_j);

    const ggml_cuda_kernel_launch_params scan(dim3(iter_j), dim3(WARP_SIZE, 2*groups), 0, ctx.stream());
    ggml_cuda_kernel_launch(flash_attn_range_scan<ncols1, batch, groups>, scan, static_cast<const uint4 *>(mask->data),
        bounds.get(), int(k->ne[1]), int(q->ne[1]));

    if (!tile_grid) {
        CUDA_SET_SHARED_MEMORY_LIMIT((flash_attn_range_stream<D, ncols1, ncols2, pipe>), smem);
        const ggml_cuda_kernel_launch_params params(dim3(blocks), threads, smem, ctx.stream());
        ggml_cuda_kernel_launch(flash_attn_range_stream<D, ncols1, ncols2, pipe>, params,
            static_cast<const float2 *>(q->data), static_cast<const half2 *>(k->data),
            static_cast<const half2 *>(v->data), static_cast<const half *>(mask->data), bounds.get(), static_cast<float2 *>(dst->data),
            meta, ggml_get_op_params_f32(dst, 0), init_fastdiv_values(q->ne[1]), int(q->ne[2]), groups_per_kv, iter_j, iter_k, tiles*iter_k,
            int(q->nb[1]/sizeof(float2)), int(q->nb[2]/sizeof(float2)), int(k->nb[1]/sizeof(half2)), int(k->nb[2]/sizeof(half2)),
            int(v->nb[1]/sizeof(half2)), int(v->nb[2]/sizeof(half2)));
        return;
    }

    const int parts = tiles % blocks == 0 ? 0 : 2;
    const dim3 grid(blocks, (tiles + blocks - 1)/blocks + parts);
    CUDA_SET_SHARED_MEMORY_LIMIT((flash_attn_range<D, ncols1, ncols2, pipe>), smem);
    const ggml_cuda_kernel_launch_params params(grid, threads, smem, ctx.stream());
    ggml_cuda_kernel_launch(flash_attn_range<D, ncols1, ncols2, pipe>, params,
        static_cast<const float2 *>(q->data), static_cast<const half2 *>(k->data),
        static_cast<const half2 *>(v->data), static_cast<const half *>(mask->data), bounds.get(), static_cast<float2 *>(dst->data),
        meta, ggml_get_op_params_f32(dst, 0), init_fastdiv_values(q->ne[1]), int(q->ne[2]), groups_per_kv, iter_j, iter_k, tiles*iter_k, parts,
        int(q->nb[1]/sizeof(float2)), int(q->nb[2]/sizeof(float2)), int(k->nb[1]/sizeof(half2)), int(k->nb[2]/sizeof(half2)),
        int(v->nb[1]/sizeof(half2)), int(v->nb[2]/sizeof(half2)));
}
