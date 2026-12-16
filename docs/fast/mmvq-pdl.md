# Overlap for dense quantized matrix-vector products

## Scope

Port llmp `02315a7c5dabfb58d5e14034b24ae576c97101c3`, `third_party/patches/ggml/0009-llmp-immutable-mmvq-pdl.patch`, `RunMmvqPrepared` in `src/kernels/ggml/mul_mat_q.cu` and `MmvqPreparedOriginal` in `src/kernels/ggml/llmp_ops.cc`. The owner's changes are MIT here (D-006). The previous runtime is `cd0fd208b`. Later changes through `485da5efb` affected the harness and docs. Upstream is `a10292098`. Use the [build, models and corpus](measurements.md).

The original entry point takes already prepared rows and has no caller here. The live path, `ggml_cuda_mul_mat_vec_q`, gets Q8_1 activations either from a preceding fused normalization or from its own quantizer. CUDA programmatic dependent launch (PDL) lets a dependent grid begin independent work while its producer finishes. Hint the first blocks of constant weights into L2 before the existing dependency wait. Keep the actual loads after the wait. Signal the next kernel once the dot loop has finished, before reduction and writeback. The sum order, output format and dispatch between MMVQ and MMQ stay the same.

Pass a bounded row count in place of the unused ID stride on the ordinary kernel. The indexed MoE kernel still needs and gets its stride. The product must use a contiguous, two-dimensional WEIGHTS leaf and a separate activation buffer. Indexed products and graph fusions are excluded. The [multi-column NVFP4 scalar scale](nvfp4-weights.md) can share the ordinary kernel. Reject views, parameters, inputs, buffer reuse with the result, batched matrices and sizes outside the signed indexing range. Limit the prefetch to existing rows and blocks. Setting the count to zero disables both changes, including on the raw pointer entry.

Check the device compute capability first to avoid a second lookup under the kernel cache mutex on devices below Hopper. The launch wrapper and the prefetch path use the same cached `ggml_cuda_kernel_can_use_pdl` check on the loaded kernel (`ptxVersion >= 90`, subject to the existing PDL setting). The device code requires PDL support and at least the Hopper instruction set. No device name or fixed SM count participates. GB10 exercises the path. RTX 3080 Ti exercises fallback.

## Selection and correctness

The first GB10 screen on `f2d44588c` used the same G and Q models as below. At 1024 tokens the signal alone gave 1.00646 [0.99928, 1.01370] on G and 1.00308 [0.99700, 1.00919] on Q. Adding weight prefetch gave 1.06247 [1.05902, 1.06593] and 1.01820 [1.01409, 1.02233]. At 4096 tokens, prefetch alone gave 1.05398 and 1.00780. The combination gave 1.05862 and 1.01233. These comparisons are screening data against the earlier fork.

On the same earlier fork, signaling in addition to prefetch at 4096 tokens gave 1.00773 [1.00466, 1.01081] on G and 1.00570 [1.00018, 1.01124] on Q relative to prefetch alone. G with fixed batches of 1, 2 and 4 sequences gave 1.00642, 1.02271 and 1.01531. Keep both operations. Combining the fused and unfused launch sites instead gave similar rates (separate / combined 1.00036, 0.99973 and 0.99967). Keep the existing launch structure.

Run `test-backend-ops test -b CUDA0` with the following selectors on both hosts.

| Op | Pattern | Passed per GPU |
| --- | --- | --- |
| MUL_MAT | `weights=1\|type_a=(q[458]_0\|q[3456]_K),type_b=(f32\|bf16),m=[0-9]+,n=[12348],` | 340 |
| MUL_MAT_ID | `type_a=(q[48]_0\|q[46]_K\|iq2_xxs),.*n=([1248]\|13),` | 198 |
| MUL_MAT_FUSION | `m=[1248],` | 1865 |

The added WEIGHTS cases cover 256 rows with F32 activations, 127 rows with BF16 activations and a two-column strided view. These use F32 results. A diagnostic build recorded 256, 127 and 0 prefetched rows respectively on GB10. With `GGML_CUDA_PDL=0` all three became zero. On GB10 all eight WEIGHTS tests passed with graphs disabled, PDL disabled, launch logging with and without PDL, and a separate stress build. The stress build delayed the final producer block by 40000 device clocks after signaling, following llmp's `tests/support/pdl_slow_copy.cu`. On the normal GB10 `mmvq.cu.o`, llmp's `tools/pdl_audit.py` checked 363 functions. None had a flagged access before the dependency wait or a signal without a wait.

A separate set of 12 cases with BF16 activations and BF16 output passed on both GPUs (Q4_K and Q8_0 weights, 127 and 256 rows, 1, 2 and 4 columns, K = 2048). Four one-column products used prefetch on GB10. The delayed producer build also passed all 12.

On both hosts `test-llama-archs` passed 11 cases at seed 17 across nine architectures (qwen3, gemma4, llama, phi3, qwen35, gemma2, deepseek4, metis16 and t5). Llama and Gemma 4 ran dense and MoE variants. The tool skips mixed batches for DeepSeek 4 and T5, and roundtrip for T5. The KV cache, FP8 fixture and FP8 KV CTests passed. `quality.py --decode` matched upstream to four decimals in every case. GB10 also reproduced these numbers without graphs, without PDL, with logging and with producer delays.

| GPU | G 512 x 4 | G 512, one row | Q 512 x 4 | Q 512, one row |
| --- | --- | --- | --- | --- |
| GB10 | 126.2582 | 67.3266 | 27.6001 | 15.1919 |
| RTX 3080 Ti | 127.2126 | 66.7834 | 27.5908 | 15.2372 |

## Path verification

Log the unfused launch argument in a diagnostic build. Run `llama-bench -v -fa 1 -p 0 -n 10 -r 1 -ngl 999 -t 1` with each model and `GGML_CUDA_PDL` set to 1 and 0. On GB10 with PDL on, the row count was positive for 272/272 G and 172/172 Q launches. With PDL off or on the RTX 3080 Ti the count was always zero.

Compare the device instructions for `mul_mat_vec_q` in the RTX 3080 Ti builds with and without this change. The compiled bodies were identical for all 363 symbols. The host still passes a different final argument to the ordinary kernel.

In separate Nsight Systems traces of two nine-token requests, count the last seven graph replays in each. G at 1024 tokens ran 136 unfused and 35 fused products per token. On GB10 the median unfused product after a plain RMS normalization started 4704 to 4736 ns before that kernel ended. After Q8_1 quantization the overlap was 1168 to 1312 ns. Q at 4096 tokens ran 86 unfused and 83 fused products per token. For the 28 consecutive MMVQ pairs per token the median start was 416 ns before the preceding end on GB10 and 64 ns after on RTX 3080 Ti. These are overlaps in kernel execution. The dependency wait still precedes the activation reads.

## Performance

Measure G (Gemma 4 E2B IT Q4_K_M) and Q (Qwen3-1.7B Q8_0) on the [small matrix](measurements.md#speed) with F16 KV. Use `bench.py --depth 1024 4096 --gen 97 --before PREVIOUS --upstream UPSTREAM --gate --speed-slice`, adding `--target tg1024` for G on GB10. The target is at least 1% more decode tokens/s with a lower 95% limit above 1 versus previous. Block any resolved loss relative to previous (D-020). Report the 0.98 lower bound against upstream separately. Rates are tokens/s in reference / candidate order. Ratios are candidate over reference with paired 95% intervals.

| GPU | Model | Prompt | Upstream / fork pp | Upstream / fork tg | pp ratio | tg ratio | Wall ratio |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GB10 | G | 1024 | 19878.54 / 20019.36 | 109.71 / 116.23 | 1.00708 [1.00097, 1.01323] | 1.05947 [1.05391, 1.06505] | 1.05612 [1.05091, 1.06135] |
| GB10 | G | 4096 | 24661.35 / 24635.07 | 106.82 / 112.90 | 0.99893 [0.98471, 1.01337] | 1.05690 [1.05071, 1.06311] | 1.04733 [1.04146, 1.05323] |
| GB10 | Q | 1024 | 14262.49 / 14262.01 | 107.44 / 110.37 | 0.99997 [0.99039, 1.00963] | 1.02729 [1.02342, 1.03118] | 1.02529 [1.02105, 1.02955] |
| GB10 | Q | 4096 | 13800.91 / 13781.69 | 92.56 / 94.34 | 0.99861 [0.99150, 1.00577] | 1.01923 [1.01322, 1.02527] | 1.01454 [1.00981, 1.01929] |
| RTX 3080 Ti | G | 1024 | 23470.74 / 23451.56 | 238.40 / 238.27 | 0.99918 [0.99432, 1.00407] | 0.99944 [0.99741, 1.00147] | 0.99967 [0.99777, 1.00158] |
| RTX 3080 Ti | G | 4096 | 29042.75 / 29186.39 | 231.60 / 233.66 | 1.00495 [0.99723, 1.01272] | 1.00887 [0.99290, 1.02510] | 1.00798 [0.99515, 1.02097] |
| RTX 3080 Ti | Q | 1024 | 20848.63 / 20835.62 | 286.42 / 286.66 | 0.99938 [0.99579, 1.00297] | 1.00086 [0.99821, 1.00351] | 1.00088 [0.99837, 1.00340] |
| RTX 3080 Ti | Q | 4096 | 19031.57 / 19041.38 | 253.24 / 253.24 | 1.00052 [0.99944, 1.00159] | 1.00000 [0.99377, 1.00626] | 1.00009 [0.99594, 1.00425] |

The same test against the previous fork isolates the change.

| GPU | Model | Prompt | pp | tg | Wall |
| --- | --- | --- | --- | --- | --- |
| GB10 | G | 1024 | 1.01097 [1.00149, 1.02054] | 1.06169 [1.04799, 1.07557] | 1.05843 [1.04703, 1.06995] |
| GB10 | G | 4096 | 1.00104 [0.99193, 1.01023] | 1.06116 [1.05253, 1.06987] | 1.05101 [1.04449, 1.05758] |
| GB10 | Q | 1024 | 1.00508 [0.99807, 1.01214] | 1.01729 [1.01585, 1.01873] | 1.01593 [1.01484, 1.01702] |
| GB10 | Q | 4096 | 1.00566 [1.00136, 1.00998] | 1.01030 [1.00677, 1.01384] | 1.00934 [1.00660, 1.01208] |
| RTX 3080 Ti | G | 1024 | 1.00197 [0.99194, 1.01211] | 1.00072 [0.99706, 1.00439] | 1.00118 [0.99806, 1.00431] |
| RTX 3080 Ti | G | 4096 | 0.99892 [0.99504, 1.00281] | 1.00074 [0.99949, 1.00199] | 1.00006 [0.99766, 1.00246] |
| RTX 3080 Ti | Q | 1024 | 0.99798 [0.99305, 1.00294] | 1.00151 [0.99685, 1.00620] | 1.00149 [0.99765, 1.00535] |
| RTX 3080 Ti | Q | 4096 | 1.00199 [0.99611, 1.00791] | 0.99797 [0.99136, 1.00463] | 0.99952 [0.99669, 1.00236] |

Use `batched.py --depth N --gen 128` against upstream and add `--speed-slice` against previous for fixed decode concurrency at N = 1024 and 4096.

| GPU | Model | Prompt | C | Upstream / fork total | Per sequence | vs upstream | vs previous |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GB10 | G | 1024 | 1 | 114.73 / 122.01 | 114.73 / 122.01 | 1.06344 [1.06182, 1.06507] | 1.06383 [1.06319, 1.06447] |
| GB10 | G | 1024 | 2 | 216.30 / 241.10 | 108.15 / 120.55 | 1.11467 [1.11363, 1.11571] | 1.11505 [1.11347, 1.11663] |
| GB10 | G | 1024 | 4 | 400.99 / 434.98 | 100.25 / 108.75 | 1.08477 [1.08168, 1.08787] | 1.08530 [1.08288, 1.08773] |
| GB10 | G | 4096 | 1 | 112.10 / 118.94 | 112.10 / 118.94 | 1.06098 [1.06014, 1.06182] | 1.06080 [1.05900, 1.06260] |
| GB10 | G | 4096 | 2 | 206.56 / 228.61 | 103.28 / 114.30 | 1.10673 [1.10608, 1.10738] | 1.10761 [1.10645, 1.10877] |
| GB10 | G | 4096 | 4 | 372.14 / 400.85 | 93.04 / 100.21 | 1.07714 [1.07295, 1.08134] | 1.07996 [1.07830, 1.08163] |
| GB10 | Q | 1024 | 1 | 110.71 / 113.52 | 110.71 / 113.52 | 1.02535 [1.02376, 1.02695] | 1.01562 [1.01447, 1.01677] |
| GB10 | Q | 1024 | 2 | 199.03 / 198.96 | 99.52 / 99.48 | 0.99965 [0.99568, 1.00363] | 0.99885 [0.99510, 1.00260] |
| GB10 | Q | 1024 | 4 | 347.70 / 347.79 | 86.93 / 86.95 | 1.00026 [0.99504, 1.00550] | 0.99934 [0.99567, 1.00302] |
| GB10 | Q | 4096 | 1 | 95.26 / 97.21 | 95.26 / 97.21 | 1.02049 [1.02023, 1.02074] | 1.01337 [1.01210, 1.01465] |
| GB10 | Q | 4096 | 2 | 153.02 / 153.08 | 76.51 / 76.54 | 1.00036 [0.99203, 1.00877] | 1.00145 [0.99928, 1.00362] |
| GB10 | Q | 4096 | 4 | 228.41 / 228.62 | 57.10 / 57.15 | 1.00091 [0.98767, 1.01432] | 1.00287 [0.99933, 1.00642] |
| RTX 3080 Ti | G | 1024 | 1 | 257.58 / 257.81 | 257.58 / 257.81 | 1.00090 [0.99721, 1.00461] | 1.00107 [0.99716, 1.00500] |
| RTX 3080 Ti | G | 1024 | 2 | 480.33 / 480.49 | 240.17 / 240.24 | 1.00033 [0.99830, 1.00235] | 0.99801 [0.99504, 1.00098] |
| RTX 3080 Ti | G | 1024 | 4 | 677.06 / 677.39 | 169.27 / 169.35 | 1.00048 [0.99856, 1.00240] | 1.00118 [0.99647, 1.00592] |
| RTX 3080 Ti | G | 4096 | 1 | 251.49 / 251.28 | 251.49 / 251.28 | 0.99914 [0.99561, 1.00269] | 1.00030 [0.99705, 1.00356] |
| RTX 3080 Ti | G | 4096 | 2 | 463.10 / 463.21 | 231.55 / 231.61 | 1.00025 [0.99718, 1.00333] | 1.00103 [0.99717, 1.00490] |
| RTX 3080 Ti | G | 4096 | 4 | 640.96 / 641.70 | 160.24 / 160.42 | 1.00116 [0.99925, 1.00307] | 1.00113 [0.99976, 1.00250] |
| RTX 3080 Ti | Q | 1024 | 1 | 297.90 / 297.89 | 297.90 / 297.89 | 0.99998 [0.99867, 1.00129] | 0.99990 [0.99902, 1.00078] |
| RTX 3080 Ti | Q | 1024 | 2 | 542.52 / 542.99 | 271.26 / 271.50 | 1.00086 [0.99607, 1.00568] | 0.99985 [0.99433, 1.00541] |
| RTX 3080 Ti | Q | 1024 | 4 | 859.68 / 860.52 | 214.92 / 215.13 | 1.00097 [0.99938, 1.00257] | 0.99947 [0.99717, 1.00178] |
| RTX 3080 Ti | Q | 4096 | 1 | 264.23 / 264.01 | 264.23 / 264.01 | 0.99916 [0.99649, 1.00183] | 1.00082 [0.99731, 1.00434] |
| RTX 3080 Ti | Q | 4096 | 2 | 441.98 / 441.68 | 220.99 / 220.84 | 0.99934 [0.99732, 1.00136] | 1.00088 [0.99582, 1.00597] |
| RTX 3080 Ti | Q | 4096 | 4 | 636.90 / 636.40 | 159.23 / 159.10 | 0.99921 [0.99569, 1.00273] | 1.00032 [0.99692, 1.00373] |

For simultaneous server requests on G use `bench.py --depth N --gen 129 --slots C` with C = 2 and 4 at both prompt lengths. Rates are aggregate. Use the standard pair of requests per arm at 4096. At 1024 a local variant of `measure()` reduces timing noise. Time eight one-token batches with first-token offsets 1000 through 8000 in steps of 1000. Immediately after batches 1, 4 and 7, insert a 129-token batch with offsets 9000, 12000 and 15000 respectively. Add the slot index to the first token as usual. Use the mean short time for prefill and subtract it from the mean full time for decode.

| GPU | Prompt | Slots | Upstream / fork tg | vs upstream pp | tg | Wall | vs previous pp | tg | Wall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GB10 | 1024 | 2 | 202.60 / 224.40 | 1.02104 [1.00109, 1.04139] | 1.10757 [1.10356, 1.11160] | 1.10094 [1.09773, 1.10415] | 1.02192 [0.99034, 1.05451] | 1.11288 [1.10733, 1.11846] | 1.10591 [1.09916, 1.11270] |
| GB10 | 1024 | 4 | 359.90 / 388.65 | 1.00291 [0.99359, 1.01232] | 1.07989 [1.07767, 1.08212] | 1.07074 [1.06849, 1.07300] | 1.00034 [0.98252, 1.01849] | 1.08378 [1.08033, 1.08725] | 1.07383 [1.07039, 1.07728] |
| GB10 | 4096 | 2 | 192.24 / 211.69 | 1.00739 [1.00256, 1.01225] | 1.10118 [1.09760, 1.10476] | 1.08042 [1.07699, 1.08385] | 1.00686 [1.00125, 1.01251] | 1.10121 [1.09484, 1.10762] | 1.08031 [1.07538, 1.08526] |
| GB10 | 4096 | 4 | 323.86 / 348.37 | 1.00682 [1.00359, 1.01007] | 1.07569 [1.07127, 1.08014] | 1.05375 [1.05081, 1.05669] | 1.00752 [0.99773, 1.01741] | 1.06434 [1.06255, 1.06614] | 1.04628 [1.04217, 1.05040] |
| RTX 3080 Ti | 1024 | 2 | 405.31 / 405.40 | 1.00054 [0.98550, 1.01581] | 1.00024 [0.98442, 1.01631] | 1.00029 [0.98598, 1.01481] | 1.00138 [0.98440, 1.01865] | 1.00410 [0.99138, 1.01699] | 1.00374 [0.99323, 1.01437] |
| RTX 3080 Ti | 1024 | 4 | 582.35 / 581.44 | 0.99778 [0.99450, 1.00108] | 0.99843 [0.99228, 1.00463] | 0.99833 [0.99289, 1.00380] | 1.00926 [1.00268, 1.01588] | 0.99879 [0.99379, 1.00382] | 1.00034 [0.99585, 1.00484] |
| RTX 3080 Ti | 4096 | 2 | 402.91 / 401.75 | 0.99555 [0.98009, 1.01125] | 0.99713 [0.98646, 1.00791] | 0.99662 [0.98533, 1.00803] | 1.00080 [0.99861, 1.00298] | 0.99484 [0.98912, 1.00060] | 0.99671 [0.99257, 1.00086] |
| RTX 3080 Ti | 4096 | 4 | 539.95 / 541.92 | 1.00391 [0.99595, 1.01192] | 1.00365 [0.99413, 1.01326] | 1.00376 [0.99736, 1.01020] | 1.00019 [0.99811, 1.00229] | 0.99667 [0.98981, 1.00358] | 0.99801 [0.99413, 1.00190] |

## Decision

On GB10 the G decode target rose from 110.68 to 117.50 tokens/s at 1024 tokens against the previous fork (+6.17%, 95% interval +4.80% to +7.56%). Against unmodified llama.cpp G gained 5.95% and Q gained 2.73% there. On RTX the corresponding changes were -0.06% and +0.09%, both consistent with zero.

Before the capability precheck, the 1024-token C2 server screen had five intervals crossing both 0.98 and 1 across the two hosts. Fixed RTX G decode at C2 was 0.15% below upstream in that screen. Retest the final code on both hosts, using the grouped server measurements above for short requests.

In the final RTX G server run at 4096 tokens and C2, decode relative to previous fell 1.078% [-2.075%, -0.070%] in 12 ABBA blocks. The single fixed 12-block BAAB repeat gave +0.049% [-0.467%, +0.568%]. All 24 blocks together gave 404.60 / 402.51 tokens/s, -0.516% [-1.088%, +0.060%] (D-022). The table uses all samples for all three metrics. The data do not rule out a small loss on this fallback.

The GB10 G server comparison with upstream at 1024 tokens and C2 gave -1.053% [-1.871%, -0.228%] for prompt throughput in four ABBA blocks. The paired comparison with previous had already passed. A separate diagnostic with 12 fixed BAAB blocks against upstream gave +3.179% [+0.768%, +5.647%]. The table uses all 16 blocks, +2.104% [+0.109%, +4.139%] for prompt throughput. The reversal suggests sensitivity to run order or conditions. Do not infer a prefill win here. Aggregate decode improved by 11.19% and 10.61% in the two orders.

Keep the change. All 72 comparisons against previous cleared the speed rule, including the one confirmation. All 72 reported comparisons with upstream have lower limits above 0.98. The separate phase-close comparison with llmp remains due. These gains apply to eligible products. Other paths, including the RTX fallback, still need monitoring at phase close.
