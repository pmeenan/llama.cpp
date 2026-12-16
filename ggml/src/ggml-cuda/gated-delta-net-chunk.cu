#include "gated-delta-net-mma.cuh"
#include "gated_delta_net.cuh"
#include "unary.cuh"

#include <climits>

// One block per value head keeps S^T[v][k] in F32 registers across chunks of 16 tokens.
// Accumulate the high and residual BF16 products in the same order as gated-delta-net-mma.cu.
namespace ggml_cuda_gdn_chunk {
constexpr int C       = 16;
constexpr int D       = 128;
constexpr int KP      = D + 8;
constexpr int TP      = C + 8;
constexpr int AP      = C + 4;
constexpr int NW      = 8;
constexpr int THREADS = NW * WARP_SIZE;

struct pair {
    nv_bfloat16 hi[C][KP];
    nv_bfloat16 lo[C][KP];
};

struct tile_pair {
    nv_bfloat16 hi[C][TP];
    nv_bfloat16 lo[C][TP];
};

struct smem {
    pair k;

    union {
        pair q;  // until the state products

        struct {
            tile_pair t;  // T = (I + A)^-1
            tile_pair p;
        } tp;
    } w;

    float a[C][AP];

    float vo[C][D + 4];  // v, then the output before its norm
    float gc[C];
    float beta[C];
    float gam[C];    // expf(gc[t])
    float dlast[C];  // expf(gc[n - 1] - gc[t])
};

static_assert(sizeof(smem) <= 48 * 1024, "no opt-in for dynamic shared memory");

#if defined(AMPERE_MMA_AVAILABLE)
static __device__ __forceinline__ uint32_t smem32(const void * p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

static __device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void * p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem32(p)));
}

static __device__ __forceinline__ void ldsm4_trans(uint32_t (&r)[4], const void * p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem32(p)));
}

static __device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
        "{%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Keep both cross products, omit the low-low product.
static __device__ __forceinline__ void mma3(float (&c)[4], const uint32_t (&ah)[4], const uint32_t (&al)[4],
                                            uint32_t bh0, uint32_t bh1, uint32_t bl0, uint32_t bl1) {
    mma(c, al, bh0, bh1);
    mma(c, ah, bl0, bl1);
    mma(c, ah, bh0, bh1);
}

// In transposed products, keep the low-high term of the source first.
static __device__ __forceinline__ void mma3_trans(float (&c)[4], const uint32_t (&ah)[4], const uint32_t (&al)[4],
                                                  uint32_t bh0, uint32_t bh1, uint32_t bl0, uint32_t bl1) {
    mma(c, ah, bl0, bl1);
    mma(c, al, bh0, bh1);
    mma(c, ah, bh0, bh1);
}

// The hi and lo BF16 pairs of two values.
static __device__ __forceinline__ void split(float x0, float x1, uint32_t & hi, uint32_t & lo) {
    const nv_bfloat162 h  = __floats2bfloat162_rn(x0, x1);
    const float2       hf = __bfloat1622float2(h);
    const nv_bfloat162 l  = __floats2bfloat162_rn(x0 - hf.x, x1 - hf.y);
    hi                    = *reinterpret_cast<const uint32_t *>(&h);
    lo                    = *reinterpret_cast<const uint32_t *>(&l);
}

static __device__ __forceinline__ float2 unpack(uint32_t hi, uint32_t lo) {
    const float2 h = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162 *>(&hi));
    const float2 l = __bfloat1622float2(*reinterpret_cast<const nv_bfloat162 *>(&lo));
    return make_float2(__fadd_rn(h.x, l.x), __fadd_rn(h.y, l.y));
}

// The float4 sum of squares in the order of rms_norm_f32.
static __device__ __forceinline__ float rms_norm_add4(float tmp, const float4 v) {
    float s = __fmul_rn(v.y, v.y);
    s       = __fmaf_rn(v.x, v.x, s);
    s       = __fmaf_rn(v.z, v.z, s);
    s       = __fmaf_rn(v.w, v.w, s);
    return __fadd_rn(tmp, s);
}

// sum / D is exact, so the fused and the separate add round the same.
static __device__ __forceinline__ float rms_norm_scale(float sum, float eps) {
    return rsqrtf(__fmaf_rn(sum, 1.0f / D, eps));
}

static __device__ __forceinline__ float4 load4(const float * p) {
    return *reinterpret_cast<const float4 *>(p);
}

// bias is a zero argument: fast math keeps the + 0.0f of the separate kernels.
static __device__ __forceinline__ float conv_silu(float i0, float i1, float i2, float i3, const float4 w, float bias) {
    float sum = fmaf(i0, w.x, 0.0f);
    sum       = fmaf(i1, w.y, sum);
    sum       = fmaf(i2, w.z, sum);
    sum       = fmaf(i3, w.w, sum);
    sum       = sum + bias;
    return ggml_cuda_op_silu_single(sum);
}

// The rows row0 .. row0 + 4 of four channels: the history before row 0, zero after the last token.
static __device__ __forceinline__ void load_window(float4 (&win)[5], const float * x, const float * history,
                                                   int64_t stride, int c0, int row0, int tokens) {
#pragma unroll
    for (int r = 0; r < 5; ++r) {
        const int row = row0 + r;
        if (row >= 0 && row < tokens) {
            win[r] = load4(x + static_cast<int64_t>(row) * stride + c0);
        } else if (row < 0) {
            const float * p = history + static_cast<int64_t>(c0) * 3 + (row + 3);
            win[r]          = make_float4(p[0], p[3], p[6], p[9]);
        } else {
            win[r] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }
}

static __device__ __forceinline__ float gate_act(float z, bool silu) {
    return silu ? ggml_cuda_op_silu_single(z) : 1.0f / (1.0f + expf(-z));
}
#endif  // defined(AMPERE_MMA_AVAILABLE)

static __global__ __launch_bounds__(THREADS, 1) void gdn_chunk(const ggml_cuda_gdn_chunk_args a, float scale, float bias) {
#if defined(AMPERE_MMA_AVAILABLE)
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    static_assert(warp_size == WARP_SIZE && 2 * NW == C && 16 * NW == D, "one warp per 16 value columns");

    const float * x           = a.x;
    const int     heads       = a.heads;
    const int     tokens      = a.tokens;
    const int     qk_channels = 2 * a.qk_heads * D;
    extern __shared__ __align__(16) unsigned char raw[];
    smem &    s    = *reinterpret_cast<smem *>(raw);
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid % warp_size;
    const int warp = tid / warp_size;
    const int gi   = lane / 4;
    const int ti   = lane % 4;
    const int h    = static_cast<int>(blockIdx.x);
    const int hq   = h % a.qk_heads;
    const int vw   = 16 * warp;  // the first value column of the warp

    // k, q and v of four channels per lane
    const int channel[3] = { qk_channels / 2 + hq * D + 4 * lane, hq * D + 4 * lane, qk_channels + h * D + 4 * lane };
    ggml_cuda_pdl_sync();
    float4 weights[3][4];
#pragma unroll
    for (int which = 0; which < 3; ++which) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            weights[which][j] = reinterpret_cast<const float4 *>(a.weight)[channel[which] + j];
        }
    }
    const float4 nw = load4(a.norm_w + 4 * lane);
    // H^T rows (value columns vw + gi (+8)), columns k = 8 nt + 2 ti (+1).
    float hs[16][4];
    {
        const float * s0 = a.state_in + static_cast<int64_t>(h) * D * D;
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const int    kk = 8 * nt + 2 * ti;
            const float2 lo = *reinterpret_cast<const float2 *>(s0 + static_cast<int64_t>(vw + gi) * D + kk);
            const float2 hi = *reinterpret_cast<const float2 *>(s0 + static_cast<int64_t>(vw + gi + 8) * D + kk);
            hs[nt][0]       = lo.x;
            hs[nt][1]       = lo.y;
            hs[nt][2]       = hi.x;
            hs[nt][3]       = hi.y;
        }
    }
    const int64_t so     = static_cast<int64_t>(heads) * D;
    const int     chunks = static_cast<int>((static_cast<int64_t>(tokens) + C - 1) / C);
    for (int c = 0; c < chunks; ++c) {
        const int t0 = c * C;
        const int n  = min(C, tokens - t0);

        // A warp computes k, q and v of two tokens. Only k and q need an L2 norm.
        {
            const int first = 2 * warp;
            const int row0  = t0 + first - 3;
            float4    win[3][5];
            // Load the three windows together. Only the edges need a check per row.
            if (row0 >= 0 && row0 + 4 < tokens) {
#pragma unroll
                for (int r = 0; r < 5; ++r) {
                    const float * row = x + static_cast<int64_t>(row0 + r) * a.x_stride;
#pragma unroll
                    for (int which = 0; which < 3; ++which) {
                        win[which][r] = load4(row + channel[which]);
                    }
                }
            } else {
#pragma unroll
                for (int which = 0; which < 3; ++which) {
                    load_window(win[which], x, a.history, a.x_stride, channel[which], row0, tokens);
                }
            }
#pragma unroll
            for (int which = 0; which < 3; ++which) {
                const float4 * w    = weights[which];
                pair &         dstp = which == 0 ? s.k : s.w.q;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    float4 y;
                    y.x = conv_silu(win[which][j].x, win[which][j + 1].x, win[which][j + 2].x, win[which][j + 3].x, w[0], bias);
                    y.y = conv_silu(win[which][j].y, win[which][j + 1].y, win[which][j + 2].y, win[which][j + 3].y, w[1], bias);
                    y.z = conv_silu(win[which][j].z, win[which][j + 1].z, win[which][j + 2].z, win[which][j + 3].z, w[2], bias);
                    y.w = conv_silu(win[which][j].w, win[which][j + 1].w, win[which][j + 2].w, win[which][j + 3].w, w[3], bias);
                    if (which == 2) {
                        if (first + j < n) {
                            *reinterpret_cast<float4 *>(&s.vo[first + j][4 * lane]) = y;
                        }
                        continue;
                    }
                    const float sc  = rms_norm_scale(warp_reduce_sum(rms_norm_add4(0.0f, y)), a.eps);
                    const int   tok = first + j;
                    if (tok < n) {
                        y.x = a.l2_scale * (sc * y.x) + bias;
                        y.y = a.l2_scale * (sc * y.y) + bias;
                        y.z = a.l2_scale * (sc * y.z) + bias;
                        y.w = a.l2_scale * (sc * y.w) + bias;
                    } else {
                        y = make_float4(0.f, 0.f, 0.f, 0.f);
                    }
                    if (which == 1) {
                        y.x *= scale;
                        y.y *= scale;
                        y.z *= scale;
                        y.w *= scale;
                    }
                    uint32_t h0 = 0, l0 = 0, h1 = 0, l1 = 0;
                    split(y.x, y.y, h0, l0);
                    split(y.z, y.w, h1, l1);
                    *reinterpret_cast<uint2 *>(&dstp.hi[tok][4 * lane]) = make_uint2(h0, h1);
                    *reinterpret_cast<uint2 *>(&dstp.lo[tok][4 * lane]) = make_uint2(l0, l1);
                }
            }
        }

        if (c + 1 < chunks) {
            // the rows of the next chunk into L2
            const int t1 = t0 + C;
            const int n1 = min(C, tokens - t1);
            for (int i = tid; i < n1 * 12; i += THREADS) {
                const int tok  = i / 12;
                const int part = i % 12;
                const int col  = part < 4 ? qk_channels / 2 + hq * D + part * 32 :
                                 part < 8 ? hq * D + (part - 4) * 32 :
                                            qk_channels + h * D + (part - 8) * 32;
                ggml_cuda_prefetch_l2(x + static_cast<int64_t>(t1 + tok) * a.x_stride + col);
            }
        }
        if (warp == 0) {
            float gv = 0.f, bv = 0.f;
            if (lane < n) {
                const int64_t gb    = static_cast<int64_t>(t0 + lane) * a.ab_stride + h;
                const float   alpha = a.alpha[gb] + a.dt[h];
                gv                  = (alpha > 20.0f ? alpha : log1pf(expf(alpha))) * a.ssm_a[h];
                bv                  = 1.0f / (1.0f + expf(-a.beta[gb]));
            }
            const float gc    = warp_prefix_inclusive_sum(gv);
            const float glast = ggml_cuda_shfl(gc, n - 1);
            if (lane < C) {
                s.gc[lane]    = gc;
                s.beta[lane]  = bv;
                s.gam[lane]   = lane < n ? expf(gc) : 0.f;
                s.dlast[lane] = lane < n ? expf(glast - gc) : 0.f;
            }
        }
        __syncthreads();

        // K K^T and Q K^T in parallel
        float pacc[2][4] = {};
        if (warp < 2) {
            const bool   is_p      = warp == 1;
            float        acc[2][4] = {};
            const pair & px        = is_p ? s.w.q : s.k;
#pragma unroll
            for (int ks = 0; ks < D / 16; ++ks) {
                const int ar = lane % 8 + (lane / 8) % 2 * 8;
                const int ac = 16 * ks + lane / 16 * 8;
                const int br = lane % 8 + lane / 16 * 8;
                const int bc = 16 * ks + (lane / 8) % 2 * 8;
                uint32_t  ah[4], al[4], bh[4], bl[4];
                ldsm4(ah, &px.hi[ar][ac]);
                ldsm4(al, &px.lo[ar][ac]);
                ldsm4(bh, &s.k.hi[br][bc]);
                ldsm4(bl, &s.k.lo[br][bc]);
                mma3(acc[0], ah, al, bh[0], bh[1], bl[0], bl[1]);
                mma3(acc[1], ah, al, bh[2], bh[3], bl[2], bl[3]);
            }
            if (is_p) {
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        pacc[nt][e] = acc[nt][e];
                    }
                }
            } else {
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                    for (int hi = 0; hi < 2; ++hi) {
                        const int   i  = gi + hi * 8;
                        const int   j  = 8 * nt + 2 * ti;
                        const float b  = s.beta[i];
                        // Prefix sums can round differently past the last valid row.
                        s.a[i][j]     = i < n && i > j     ? acc[nt][2 * hi]     * expf(s.gc[i] - s.gc[j])     * b : 0.f;
                        s.a[i][j + 1] = i < n && i > j + 1 ? acc[nt][2 * hi + 1] * expf(s.gc[i] - s.gc[j + 1]) * b : 0.f;
                    }
                }
            }
        }

        // The state part of the 16 value columns of a warp: Y = S^T K^T, O = S^T Q^T.
        constexpr int NT       = C / 8;
        float         y[NT][4] = {};
        float         o[NT][4] = {};
#pragma unroll
        for (int ks = 0; ks < D / 16; ++ks) {
            uint32_t ah[4], al[4];
            split(hs[2 * ks][0], hs[2 * ks][1], ah[0], al[0]);
            split(hs[2 * ks][2], hs[2 * ks][3], ah[1], al[1]);
            split(hs[2 * ks + 1][0], hs[2 * ks + 1][1], ah[2], al[2]);
            split(hs[2 * ks + 1][2], hs[2 * ks + 1][3], ah[3], al[3]);
#pragma unroll
            for (int np = 0; np < C / 16; ++np) {
                uint32_t  bh[4], bl[4];
                const int row = 16 * np + lane % 8 + lane / 16 * 8;
                const int col = 16 * ks + (lane / 8) % 2 * 8;
                ldsm4(bh, &s.k.hi[row][col]);
                ldsm4(bl, &s.k.lo[row][col]);
                mma3_trans(y[2 * np], ah, al, bh[0], bh[1], bl[0], bl[1]);
                mma3_trans(y[2 * np + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
                ldsm4(bh, &s.w.q.hi[row][col]);
                ldsm4(bl, &s.w.q.lo[row][col]);
                mma3_trans(o[2 * np], ah, al, bh[0], bh[1], bl[0], bl[1]);
                mma3_trans(o[2 * np + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
            }
        }
        // Apply beta to the residual before its split into BF16 pairs.
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            float     vr0 = 0.f, vr1 = 0.f, vr2 = 0.f, vr3 = 0.f;
            const int tok0 = 8 * nt + 2 * ti;
            const int tok1 = tok0 + 1;
            const int col0 = vw + gi;
            const int col1 = col0 + 8;
            if (tok0 < n) {
                vr0 = s.vo[tok0][col0];
                vr2 = s.vo[tok0][col1];
            }
            if (tok1 < n) {
                vr1 = s.vo[tok1][col0];
                vr3 = s.vo[tok1][col1];
            }
            const float g0 = s.gam[tok0];
            const float g1 = s.gam[tok1];
            y[nt][0]       = s.beta[tok0] * (vr0 - g0 * y[nt][0]);
            y[nt][1]       = s.beta[tok1] * (vr1 - g1 * y[nt][1]);
            y[nt][2]       = s.beta[tok0] * (vr2 - g0 * y[nt][2]);
            y[nt][3]       = s.beta[tok1] * (vr3 - g1 * y[nt][3]);
            o[nt][0] *= g0;
            o[nt][1] *= g1;
            o[nt][2] *= g0;
            o[nt][3] *= g1;
        }
        __syncthreads();  // q and v are dead, A is complete
        // P = e^(gc_i - gc_j) (q_i . k_j), lower or diagonal, as BF16 pairs
        if (warp == 1) {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                for (int hi = 0; hi < 2; ++hi) {
                    const int   i  = gi + hi * 8;
                    const int   j  = 8 * nt + 2 * ti;
                    const float p0 = i < n && i >= j     ? pacc[nt][2 * hi]     * expf(s.gc[i] - s.gc[j]) : 0.f;
                    const float p1 = i < n && i >= j + 1 ? pacc[nt][2 * hi + 1] * expf(s.gc[i] - s.gc[j + 1]) : 0.f;
                    uint32_t    ph = 0, pl = 0;
                    split(p0, p1, ph, pl);
                    *reinterpret_cast<uint32_t *>(&s.w.tp.p.hi[i][j]) = ph;
                    *reinterpret_cast<uint32_t *>(&s.w.tp.p.lo[i][j]) = pl;
                }
            }
        }

        // T = (I + A)^-1 by forward substitution. A half warp solves one row, both halves reach the same shuffles.
        {
            static_assert(warp_size == 2 * C, "two rows per warp");
            const int row = 2 * warp + lane / C;
            const int col = lane % C;
            float     t   = col == row ? 1.f : (col < row ? -s.a[row][col] : 0.f);
            for (int pivot = 2 * warp; pivot > 0; --pivot) {
                const float tp = ggml_cuda_shfl(t, pivot, C);
                if (pivot < row && col < pivot) {
                    t -= tp * s.a[pivot][col];
                }
            }
            const nv_bfloat16 hi  = __float2bfloat16_rn(t);
            s.w.tp.t.hi[row][col] = hi;
            s.w.tp.t.lo[row][col] = __float2bfloat16_rn(t - __bfloat162float(hi));
        }
        __syncthreads();

        // Vn^T = R T^T, R split from y
        float vn[NT][4] = {};
#pragma unroll
        for (int ks = 0; ks < C / 16; ++ks) {
            uint32_t ah[4], al[4];
            split(y[2 * ks][0], y[2 * ks][1], ah[0], al[0]);
            split(y[2 * ks][2], y[2 * ks][3], ah[1], al[1]);
            split(y[2 * ks + 1][0], y[2 * ks + 1][1], ah[2], al[2]);
            split(y[2 * ks + 1][2], y[2 * ks + 1][3], ah[3], al[3]);
#pragma unroll
            for (int np = ks; np < C / 16; ++np) {
                const int row = 16 * np + lane % 8 + lane / 16 * 8;
                const int col = 16 * ks + (lane / 8) % 2 * 8;
                uint32_t  bh[4], bl[4];
                ldsm4(bh, &s.w.tp.t.hi[row][col]);
                ldsm4(bl, &s.w.tp.t.lo[row][col]);
                mma3_trans(vn[2 * np], ah, al, bh[0], bh[1], bl[0], bl[1]);
                mma3_trans(vn[2 * np + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
            }
        }
        // Vn^T P^T from zero, before the state part is added
        float add[NT][4] = {};
#pragma unroll
        for (int ks = 0; ks < C / 16; ++ks) {
            uint32_t ah[4], al[4];
            split(vn[2 * ks][0], vn[2 * ks][1], ah[0], al[0]);
            split(vn[2 * ks][2], vn[2 * ks][3], ah[1], al[1]);
            split(vn[2 * ks + 1][0], vn[2 * ks + 1][1], ah[2], al[2]);
            split(vn[2 * ks + 1][2], vn[2 * ks + 1][3], ah[3], al[3]);
            // the state update reads Vn after its round trip through BF16 pairs
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 xy                     = unpack(ah[i], al[i]);
                vn[2 * ks + i / 2][2 * (i % 2)]     = xy.x;
                vn[2 * ks + i / 2][2 * (i % 2) + 1] = xy.y;
            }
#pragma unroll
            for (int np = ks; np < C / 16; ++np) {
                const int row = 16 * np + lane % 8 + lane / 16 * 8;
                const int col = 16 * ks + (lane / 8) % 2 * 8;
                uint32_t  bh[4], bl[4];
                ldsm4(bh, &s.w.tp.p.hi[row][col]);
                ldsm4(bl, &s.w.tp.p.lo[row][col]);
                mma3_trans(add[2 * np], ah, al, bh[0], bh[1], bl[0], bl[1]);
                mma3_trans(add[2 * np + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
            }
        }

        // The output goes through vo so that a warp can normalize and gate two whole rows.
        {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int tok0           = 8 * nt + 2 * ti;
                const int col0           = vw + gi;
                s.vo[tok0][col0]         = o[nt][0] + add[nt][0];
                s.vo[tok0 + 1][col0]     = o[nt][1] + add[nt][1];
                s.vo[tok0][col0 + 8]     = o[nt][2] + add[nt][2];
                s.vo[tok0 + 1][col0 + 8] = o[nt][3] + add[nt][3];
            }
            __syncthreads();
            const int first = 2 * warp;
            float4    zv[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int tok = first + j;
                if (tok < n) {
                    zv[j] = load4(a.z + static_cast<int64_t>(t0 + tok) * a.z_stride + h * D + 4 * lane);
                }
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int tok = first + j;
                if (tok < n) {
                    const float4 ov   = *reinterpret_cast<const float4 *>(&s.vo[tok][4 * lane]);
                    const float  r    = rms_norm_scale(warp_reduce_sum(rms_norm_add4(0.0f, ov)), a.norm_eps);
                    const float4 out4 = make_float4(
                        r * ov.x * nw.x * gate_act(zv[j].x, a.silu), r * ov.y * nw.y * gate_act(zv[j].y, a.silu),
                        r * ov.z * nw.z * gate_act(zv[j].z, a.silu), r * ov.w * nw.w * gate_act(zv[j].w, a.silu));
                    *reinterpret_cast<float4 *>(a.dst + static_cast<int64_t>(t0 + tok) * so + h * D + 4 * lane) = out4;
                }
            }
        }

        // H^T = e^glast H^T + (Vn^T o e^(gc_last - gc_tok)) K
        const float dl = s.gam[n - 1];
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                hs[nt][e] *= dl;
            }
        }
#pragma unroll
        for (int ks = 0; ks < C / 16; ++ks) {
            uint32_t    ah[4], al[4];
            const int   tok0 = 16 * ks + 2 * ti;
            const float d0   = s.dlast[tok0];
            const float d1   = s.dlast[tok0 + 1];
            const float d2   = s.dlast[tok0 + 8];
            const float d3   = s.dlast[tok0 + 9];
            split(vn[2 * ks][0] * d0, vn[2 * ks][1] * d1, ah[0], al[0]);
            split(vn[2 * ks][2] * d0, vn[2 * ks][3] * d1, ah[1], al[1]);
            split(vn[2 * ks + 1][0] * d2, vn[2 * ks + 1][1] * d3, ah[2], al[2]);
            split(vn[2 * ks + 1][2] * d2, vn[2 * ks + 1][3] * d3, ah[3], al[3]);
#pragma unroll
            for (int np = 0; np < 8; ++np) {
                const int row = 16 * ks + lane % 8 + (lane / 8) % 2 * 8;
                const int col = 16 * np + lane / 16 * 8;
                uint32_t  bh[4], bl[4];
                ldsm4_trans(bh, &s.k.hi[row][col]);
                ldsm4_trans(bl, &s.k.lo[row][col]);
                mma3_trans(hs[2 * np], ah, al, bh[0], bh[1], bl[0], bl[1]);
                mma3_trans(hs[2 * np + 1], ah, al, bh[2], bh[3], bl[2], bl[3]);
            }
        }
        __syncthreads();
    }
    float * s1 = a.state_out + static_cast<int64_t>(h) * D * D;
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        const int kk = 8 * nt + 2 * ti;
        *reinterpret_cast<float2 *>(s1 + static_cast<int64_t>(vw + gi) * D + kk)     = make_float2(hs[nt][0], hs[nt][1]);
        *reinterpret_cast<float2 *>(s1 + static_cast<int64_t>(vw + gi + 8) * D + kk) = make_float2(hs[nt][2], hs[nt][3]);
    }
#else
    GGML_UNUSED_VARS(a, scale, bias);
    NO_DEVICE_CODE;
#endif  // defined(AMPERE_MMA_AVAILABLE)
}

// Q and K share the history of the value heads, so it is updated after the chunk kernel.
static __global__ void store_history(const float * x, float * history, int64_t channels, int64_t stride) {
    const int64_t k = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k < channels) {
        history[3 * k + 0] = x[k];
        history[3 * k + 1] = x[k + stride];
        history[3 * k + 2] = x[k + 2 * stride];
    }
}
}  // namespace ggml_cuda_gdn_chunk

using namespace ggml_cuda_gdn_chunk;

bool ggml_cuda_gdn_chunk_available(int device, int64_t heads, int64_t qk_heads) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(device, heads, qk_heads);
    return false;
#else
    const auto & info = ggml_cuda_info().devices[device];
    return ampere_mma_available(info.cc) && info.warp_size == WARP_SIZE &&
           ggml_cuda_gdn_mma_supported_heads(device, heads, qk_heads);
#endif  // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
}

bool ggml_cuda_gdn_chunk_supported(int device, const ggml_cuda_gdn_chunk_args & a) {
    if (!ggml_cuda_gdn_chunk_available(device, a.heads, a.qk_heads) || a.heads % a.qk_heads != 0 ||
        a.tokens < 3) {
        return false;
    }
    const int64_t width      = int64_t(a.heads) * D;
    const int64_t channels   = int64_t(a.qk_heads) * 2 * D + width;
    const int64_t max_stride = INT64_MAX / int64_t(sizeof(float)) / a.tokens;
    if (channels > INT_MAX / 3 || a.x_stride < channels || a.z_stride < width || a.x_stride % 4 || a.z_stride % 4 ||
        a.x_stride > max_stride || a.z_stride > max_stride || a.ab_stride < a.heads || a.ab_stride > max_stride) {
        return false;
    }
    const auto aligned = [](const void * p, size_t bytes) {
        return p != nullptr && reinterpret_cast<uintptr_t>(p) % bytes == 0;
    };
    return aligned(a.x, 16) && aligned(a.z, 16) && aligned(a.weight, 16) && aligned(a.norm_w, 16) &&
           aligned(a.dst, 16) && aligned(a.state_in, 8) && aligned(a.state_out, 8) && aligned(a.history, 4) &&
           aligned(a.alpha, 4) && aligned(a.beta, 4) && aligned(a.dt, 4) && aligned(a.ssm_a, 4);
}

void ggml_cuda_gdn_chunk_launch(const ggml_cuda_gdn_chunk_args & a, cudaStream_t stream) {
    const float   scale    = 1.0f / sqrtf(float(D));
    const int64_t channels = int64_t(a.qk_heads) * 2 * D + int64_t(a.heads) * D;
    ggml_cuda_kernel_launch(gdn_chunk, { dim3(a.heads), dim3(THREADS), sizeof(smem), stream }, a, scale, 0.0f);
    store_history<<<channels / D, D, 0, stream>>>(a.x + (a.tokens - 3) * a.x_stride, a.history, channels, a.x_stride);
    CUDA_CHECK(cudaGetLastError());
}
