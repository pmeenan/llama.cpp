# Dense CUDA product trials

These historical trials leave dispatch unchanged. Preserving the Q8_0 accumulation order improved Qwen3 prefill on both RTX devices. That variant still needs a GB10 speed check. The four-column Q4_K schedule that helped Gemma on RTX lost speed on GB10.

The sources are llmp `c80403980` under `src/kernels/`. The main integer MMA and vector kernels match the original pin `02315a7c5`. The owner's Apache-2.0 contributions fall under D-006. The ggml-derived vector, I16, IQ1 and product wrappers also credit the ggml authors under MIT.

B is fast `f2d44588c` with the runtime of `116e95386` (0025). U is upstream `a10292098`. Ratios divide experimental throughput by B unless marked otherwise. Brackets give paired 95% intervals. Server screens used four ABBA blocks, one request, F16 KV, FlashAttention, 4096 prompt tokens and batch / microbatch 2048 / 512. NLL changes are against U in nats per token over four 512-token chunks. The microbatch was 512 unless stated. Repeat on the [current fork](measurements.md) before accepting a change.

Q is Qwen3-1.7B Q8_0, G is Gemma 4 E2B IT Q4_K_M and E is Qwen3-8B Q4_0. K is dot length, M is output rows and T is token columns. C counts simultaneous sequences in fixed decode. Isolated `MUL_MAT` screens used CUDA `test-backend-ops perf` with two paired blocks unless stated. Large fixtures can repeat packed weight data. Shapes identify workloads and traces establish which products actually ran.

## Integer matrix products

llama.cpp already uses integer MMA and Q8_1 packs. The llmp kernels stage compressed weights and packed activations asynchronously and accumulate whole output tiles. This changes the shared layout and can change rounding and the split-K reduction. Keep [gate/up pairing and output packing](mmq-trials.md) separate.

| Q8_0 trial on Q, 33 outputs | GPU | Prefill | Decode | NLL change |
| --- | --- | --- | --- | --- |
| Two-stage 128 x 128 tiles | GB10 | 1.18042 [1.17546, 1.18540] | 0.99922 | +0.0021607 |
| Same | RTX 3080 Ti | 1.07133 [1.05381, 1.08914] | 0.99663 | -0.0022206 |
| T >= 256, final tile and wave at least two thirds full | GB10 | 1.12281 [1.11191, 1.13381] | 0.99613 | +0.0013180 |
| Preserve scale order and skip split-K | RTX 3080 Ti | 1.00631 [0.99783, 1.01486] | 1.00005 | 0 |
| Same | RTX 4080 SUPER | 1.01539 [1.00878, 1.02204] | 1.00565 | - |
| Also handle one wave with split-K | RTX 3080 Ti | 1.05448 [1.03647, 1.07281] | 0.98089 [0.93801, 1.02573] | 0 |
| Same | RTX 4080 SUPER | 1.04565 [1.03964, 1.05169] | 0.99601 | - |
| Force existing J128 tiling alone | RTX 3080 Ti | 1.04834 [1.04439, 1.05231] | 0.98934 [0.97943, 0.99935] | - |

The first kernel adapted `ggml/q4k_q80_int8_mma.cu` and `q4k_q80_int8_mma_common.cuh` with narrower shared rows and T >= 128. llmp starts plain Q8_0 at T256. Both traces show the asynchronous kernel. All 216 fused GLUs on RTX still fed a separate down pack. At K6144 M2048 T129 the ratios fell to 0.62245 on GB10 and 0.49760 on RTX. Tightening the fill and width limits still missed the +0.001 NLL limit on GB10. On Gemma 2 2B IT Q8_0 the initial variant gave 1.03864 prefill and 1.02198 decode on RTX 3080 Ti. NLL changed by -0.0021237 there and -0.0019884 on GB10.

Restoring `dot * dx * dy` alone gave +0.0026062 NLL on RTX 3080 Ti. The next two variants also required the existing tile width of 128 and the tighter fill limits. The first skipped products that would split K. The second reproduced up to two Stream-K cuts per tile within one wave and combined the partial sums in registers. Both gave zero NLL change on GB10 and RTX 3080 Ti and passed 298 operator tests on each. Both matched B byte for byte on all three devices over 30,199,040 values each, including fallback controls.

At M2048 T512 on RTX 3080 Ti the one-wave variant gave 1.29068 at K2048 and 1.05496 at K6144. The unsplit trial lost in five of 120 operator cases on that GPU. All five should fall back by shape. Verify selection and controls on the current fork. At K2048 T512 the one-wave rule predicts a split for M1024 on GB10 and for M2048 on both RTX devices.

The multi-type trial also used `ggml/q2k_q3k_int8_mma.cu`, `q5k_q6k_int8_mma.cu` and `iq4_int8_mma.cu`. On RTX 4080 SUPER with 17 outputs, prefill / decode gave 0.93693 / 0.99228 on Q, 0.97152 / 0.99078 on G and 0.92976 / 1.00038 on E. G prefill was unresolved [0.87131, 1.08324]. E NLL rose by 0.0021292 on RTX 4080 SUPER and G NLL by 0.0047251 on GB10. Several types changed together. The ordinary dispatch hook could not enable new gate/up pairs.

The following K=M=2048 screen on RTX 4080 SUPER used one sequential sample per build. Plain dispatch also requires 98,816 bytes of opt-in shared memory and type-specific alignment. No trace confirmed selection.

| Weight | Minimum T | T512 | T1024 |
| --- | ---: | ---: | ---: |
| Q4_0 / Q4_1 | 64 | 1.108 / 1.221 | 0.927 / 1.032 |
| Q5_0 / Q5_1 | 64 | 0.924 / 1.038 | 0.775 / 0.875 |
| Q2_K | 64 | 1.338 | 1.108 |
| Q4_K / Q5_K / Q6_K | 128 | 1.115 / 1.057 / 0.822 | 0.943 / 0.900 / 0.716 |

Q3_K gave 0.750 at its T4096 threshold. Only B completed the IQ4_XS T4096 and IQ4_NL T6144 samples. Nemotron Nano Q5_0 at K4480 and K15680 and Gemma 4 MoE Q5_1 at K704 fail the K multiple of 256 check. Verify an eligible caller for each. Gemma 4 31B UD-IQ2_XXS and Mistral 7B Instruct v0.3 IQ1_M contain seven K21504 M5376 and four K14336 M4096 Q2_K down weights respectively. These are the relevant shapes for a separate Q2_K trial.

Separate T512 trials on RTX 3080 Ti gave 0.92332 for Q4_0 and 1.04742 for Q4_1 at E's K12288 M4096 down shape. Q4_K at K1536 M256 gave 0.83749 / 0.74461 on GB10 / RTX 3080 Ti. At K12288 M1536 it gave 1.09198 / 0.79128. The last shape is pruned from full-width ordinary prompt processing in G's later layers. At depth 4096 the baseline trace shows 56 Q6_K downs at K6144 and 56 Q6_K value projections at K1536. Test those separately.

## Few rows and prefetch

`ggml/capabilities.cc` and `measured_ranks.h` choose among `vecq.cu`, `mmvq_rows.cu` and matrix products. In llama.cpp, eligible few-row MMQ precedes MMVQ. On native GB10, aligned Q8_0 K2048 can switch at T2. The corresponding RTX 3080 Ti switch is T5. G's K1536 misses the K2048 minimum. [Concurrent server traces](graph-reuse.md#what-the-server-already-shares) confirm the split. [Decode coverage](decode-coverage.md) lists the 21 observed formats and the losses from lowering the Q4_K threshold.

In llmp's own Q4_0 trial, switching dense, GLU and sibling products to VecQ gave 1.103 for Qwen3-0.6B and 1.005 for Gemma 4 12B QAT. These were RTX 3080 Ti medians over three 128-token decode runs against llmp's ggml path (`docs/experiments/m310-q40-vecq-qgate.md`). The Q4_1 report (`w16-q41-vecq-qgate.md`) covers speculative drafters outside this phase.

An independent-warp variant used two warps with four output rows each for dense Q4_K T4. It skipped the shared reduction for one original K iteration, with M divisible by eight and at least eight blocks per SM. At K1536 M12288 the RTX 3080 Ti operator ratios against B were 1.37884 for this schedule and 1.27206 for four warps with two rows each. Both matched B over 1,285,120 GB10 values per arm including controls and matched G NLL at microbatch four on GB10 and RTX 3080 Ti.

| G fixed decode, two warps, depth 4096, 128 steps, four blocks | C1 | C2 | C4 aggregate t/s (per sequence) | C4 ratio |
| --- | ---: | ---: | --- | --- |
| GB10 | 1.00068 | 1.00040 | 369.30 to 364.32 (92.33 to 91.08) | 0.98650 [0.98510, 0.98790] |
| RTX 3080 Ti | 1.00374 | 1.00035 | 634.72 to 696.60 (158.68 to 174.15) | 1.09748 [1.08072, 1.11450] |
| RTX 4080 SUPER | 1.00406 | 1.00560 | 719.38 to 731.67 (179.85 to 182.92) | 1.01708 [1.00617, 1.02812] |

Check the interaction with [constant-weight prefetch](mmvq-pdl.md) on GB10. A separate four-row block kept the original reduction for Q8_0 and Q4_0 at T4. At the same depth and step count Q fixed C4 gave 0.99971 [0.99690, 1.00252] on RTX 3080 Ti and 1.00135 [0.99890, 1.00380] on RTX 4080 SUPER.

Moving E's K4096 M151936 Q6_K head to few-row MMQ on RTX 3080 Ti gave 0.90232 / 0.92830 at T2 / T3. Check Q5_K, single-column fused MMA and T9-16 separately. [0027](verification.md) tested a different reduction policy.

- `decode/i16_products.cu` supplies Q's 113 prepares per token in llmp. The combined fork trial lost at fixed C1 and C4 on GB10. The F32 input alternative in `decode/decode_q8_0.cu` remains open.
- The separate stream from `ggml/l2_prefetch.cu` gave 0.97126 for GB10 Q at fixed C2 and 64 steps. The extra in-loop hints in `vecq.cu` cover Q2_K, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S. A two-iteration lead at four warps requires K above 8192. Compare Gemma 31B K21504 downs with K8192 controls. Short one-warp hints, expert scans and the Q8_0 / Q6_K cache policy above 4 MiB remain separate.
- Bonsai 27B uses Q1_0 or repacked native Q2_0. The latter has 64 values per scale. The donor's PQ2_0 has 128. Extending llama.cpp few-row MMQ at K5120 M17408 gave 2.89173 / 2.45217 at T8 on RTX 3080 Ti. The Q2_0 T25 fallback gave 0.97493. A transposed Q8 pack with exact integer sums from `decode/decode_iq1.cu` at T4 gave 1.44945 / 1.29942 on RTX 4080 SUPER, dropping to 0.88429 for Q2_0 M1024. Q1_0 direct pair sums gave 0.41277 at T4. The BF16 prefill pipeline from `decode/decode_iq1_pipe.cu` gave 0.53079 at T512. Retest the few-row changes with active widths and model quality. IQ1_M F32 inputs remain open.

## Floating-point vectors

The C1 trial from `ggml/mmvq_rows.cu` streams aligned F16 or BF16 weights into F32 accumulators. It changes F16 arithmetic. It passed 79 operator cases on RTX 3080 Ti. Sixteen lanes per row gave 1.89308 for Qwen4 BF16 K256 M8192. Full warps gave 1.91303. Eight cooperating warps gave 0.79313 [0.74482, 0.84457] for K8192 M260 and 0.77312 for F16 K4096 M512. F16 K1024 M8192 and K512 M32128 gave 1.35036 and 2.09371 with one warp per row. The latter is a FLAN-T5 head shape. A separate C2 reduction change for F32 K256 M1536 gave 1.21102 [1.16773, 1.25591] on GB10 and 1.21494 [0.59036, 2.50027] on RTX 3080 Ti.

With 65 outputs the eight-layer Qwen4 Q8_0 slice gave 1.08296 [0.90690, 1.29320] decode on RTX 3080 Ti and 1.00500 [0.95102, 1.06203] on RTX 4080 SUPER. The four-layer DeepSeek V4 Flash IQ2_XXS slice gave 1.00534 and 1.00057. Baseline traces show the BF16 and F16 calls. Verify the candidate kernels, longer-row controls and affected-model NLL before extending the short-row schedule.

## Sharing work and L2

`ggml/mul_mat_q.cu` shares one input pack across compatible projections. Upstream already packs eligible weighted RMSNorm results for MMVQ and shares the gate/up input inside fused MMQ. MMQ needs a different transposed layout. On GB10 Q at C2 and C4, 197 few-row packs per decode step included 56 K/V and 28 second feed-forward packs to check for reuse. [Sharing MMQ preparation](dispatch-trials.md#activation-and-sampling-trials) improved GB10 Q prefill by 1.65% against B with 129 outputs. A separate three-product MMVQ grid gave 0.98418 G decode against B and 0.98193 against U on RTX 4080 SUPER with 97 outputs. In llmp, 15 sibling grids replace 45 G products per token. Verify scratch lifetime, allocation and stream compatibility.

[0014](mmq-trials.md#0014-and-0016-column-groups) groups ordinary MMQ columns. The L2 work in `ggml/hc_norm.cc`, `llmp_fused.cu` and `lower.cc` tiles a Qwen4 hyper-connection chain across preparation, down projection, activation, up projection and folding. It reserves two thirds of L2 and subtracts the two weights before sizing a multiple of 128 rows. On RTX 3080 Ti the 4 MiB budget cannot hold the two 4 MiB matrices at rank 256. This calls for a separate chain measurement on an eligible device.
