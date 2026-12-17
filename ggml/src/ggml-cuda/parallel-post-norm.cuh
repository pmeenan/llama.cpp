// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-FileCopyrightText: 2026 llmpalooza contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "common.cuh"

namespace ggml_cuda_parallel_post {

constexpr int threads = 1024;

static __device__ __forceinline__ float norm_scale(float4 v, int width, float eps, float * scratch) {
    // Match the one-float4 reduction in rms_norm_f32.
    float sum = __fmul_rn(v.y, v.y);
    sum = __fmaf_rn(v.x, v.x, sum);
    sum = __fmaf_rn(v.z, v.z, sum);
    sum = __fmaf_rn(v.w, v.w, sum);
    sum = block_reduce<block_reduce_method::SUM, threads>(sum, scratch);
    __syncthreads();

    // The one-float4 rms_norm_f32 adds epsilon separately on Blackwell.
    const float inv = 1.0f / width;
#if __CUDA_ARCH__ >= GGML_CUDA_CC_BLACKWELL
    return rsqrtf(__fadd_rn(__fmul_rn(sum, inv), eps));
#else
    return rsqrtf(__fmaf_rn(sum, inv, eps));
#endif
}

static __global__ __launch_bounds__(threads)
void parallel_post_norm(const float4 * dn, const float4 * wd, const float4 * rt, const float4 * wr,
                        const float4 * wp, const float4 * res, const float * scalar, float4 * dst,
                        int width, float eps_dn, float eps_rt, float eps_post) {
    ggml_cuda_pdl_sync();

    __shared__ float scratch[threads/WARP_SIZE];
    const int col = threadIdx.x;
    const int64_t i = int64_t(blockIdx.x)*(width/4) + col;
    const bool valid = col < width/4;
    const float4 a = valid ? dn[i] : float4{};
    const float4 b = valid ? rt[i] : float4{};
    const float sa = norm_scale(a, width, eps_dn, scratch);
    const float sb = norm_scale(b, width, eps_rt, scratch);
    float4 c = {};

    if (valid) {
        const float4 wa = wd[col];
        const float4 wb = wr[col];
        // RMS_NORM + MUL rounds before the second RMS_NORM + MUL + ADD.
        c.x = __fmaf_rn(sb*b.x, wb.x, __fmul_rn(sa*a.x, wa.x));
        c.y = __fmaf_rn(sb*b.y, wb.y, __fmul_rn(sa*a.y, wa.y));
        c.z = __fmaf_rn(sb*b.z, wb.z, __fmul_rn(sa*a.z, wa.z));
        c.w = __fmaf_rn(sb*b.w, wb.w, __fmul_rn(sa*a.w, wa.w));
    }

    const float sc = norm_scale(c, width, eps_post, scratch);
    ggml_cuda_pdl_lc();
    if (valid) {
        const float4 w = wp[col];
        const float4 r = res[i];
        const float s = scalar[0];
        dst[i] = make_float4(s*__fmaf_rn(sc*c.x, w.x, r.x), s*__fmaf_rn(sc*c.y, w.y, r.y),
                             s*__fmaf_rn(sc*c.z, w.z, r.z), s*__fmaf_rn(sc*c.w, w.w, r.w));
    }
}

} // namespace ggml_cuda_parallel_post
