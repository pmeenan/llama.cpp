# Paired Q4_0 projection trials

**Hold the paired projections.** The [matched widths](#matching-the-ordinary-tile-width) cleared the 288-token control but lost speed on other requests. On the RTX 3080 Ti, the first trial (`qt261`) lost prefill speed at 257 and 288 tokens. The narrower rule (`qt329`) avoids the excess work at those lengths. A small 288-token loss remained and the server lost 0.34% in single-request decode at 4096 tokens after the one allowed confirmation. The [partial tile results](#partial-tiles-and-the-narrower-rule) follow the original server and correctness checks.

With `qt261` on Qwen3-8B Q4_0, one 4096-token prompt ran 23.24% faster on GB10 and 5.92% faster on RTX 3080 Ti than on unmodified llama.cpp. Relative to the previous fork the gains were 23.47% and 6.05%. Four simultaneous requests gained 14.65% and 4.54% in total wall throughput against upstream. The kernel targets prefill. It leaves decode dispatch unchanged.

## Work removed

The gate and up projections read the same activation. Pack that input once, compute both Q4_0 products in one kernel, apply SwiGLU and write packed Q8_1 blocks for the down projection. This avoids writing the three intermediate F32 tensors to global memory and reading them back. The down projection uses the existing quantized matrix product (MMQ). Its input occupies the private buffer assigned to the GLU output.

The design follows llmp `c252511d0`, `src/kernels/ggml/q4k_q80_int8_mma.cu` (`Q40Q51Int8MmaKernel`) and `q4k_q80_int8_mma_common.cuh`, unchanged through `5d2c3dac4`. Both are the owner's Apache-2.0 code, MIT on port under D-006. The kernel uses ggml's integer MMA, asynchronous copy and SwiGLU helpers. Two buffers stage the weights, three stage the input, and groups of up to eight column tiles share weights through the cache.

- Match adjacent gate and up products, a split SwiGLU and the down product. Both weights must be contiguous Q4_0 with the same shape and share an F32 input. Require MMQ with Q8_1 activations for all three products and the DS4 layout for the down input. External scales, extra readers, requested intermediate outputs, open asynchronous operations and overlapping GLU and down buffers prevent this fusion.
- Require Ampere integer MMA, asynchronous copies and at least 92160 bytes of shared memory per block. The kernel processes 64 rows of each weight and 128 tokens per tile. The input width must be divisible by 256 and the intermediate width by 512. Keep ordinary dispatch through 128 tokens. The final tile shifts back into range and writes only its new columns.
- Preserve ascending accumulation order. If the ordinary up and gate products use Stream-K, apply its 90% tile efficiency rule so neither would split the reduction. Other geometries keep their existing kernels. HIP and MUSA also keep their existing paths.
- The [earlier trial](custom-trials.md#q4_0-pairing-and-output-packing) changed ordinary MMQ and missed the decode controls. The new implementation adds one separate kernel. On RTX all 9363 existing CUDA kernel instruction sequences matched the control. This slice excludes the residual add and decode packing experiments.

Nsight Systems recorded 280 paired launches per 4096-token prompt on each GPU. The RTX two-request trace with 17 outputs also captured two 510-token microbatches per visit. Both used the paired kernel. In three visits, GPU busy time for those two batches together went from 192.71-193.36 ms on the previous fork to 182.86-183.47 ms. This trace is separate from the timed runs below.

## Measurements for qt261

The target fixed before timing was RTX 3080 Ti prefill on Qwen3-8B Q4_0 at 4096 tokens, one request, at least 1.01x the previous fork and a paired 95% lower bound above 1.00. The ratio was 1.06045 [1.0598, 1.0611]. The [model and gate definitions](measurements.md) apply. Use F16 KV, FlashAttention, batch 2048 and microbatch 512 for the server, with 65 outputs on the paired workload.

- U is upstream `a10292098`. B uses `3faaf76b9` for text inference, unchanged through `78a3fb30d`. The intervening backend graph copy fix affects tests and the audio change affects the Gemma projector. The candidate is `qt261`.
- On GB10, `spark-c4e2` ran the target and `spark-56f5` ran the controls. Both used `tb139-bin`, `qt261-bin` and `upstream`. The scratch drivers were `tail261/qr.sh` and `tail261/up.sh`. A missing tool stopped the first target attempt before measurement.
- On RTX 3080 Ti, `linux` ran `qt285/match.sh` and `qt285/up.sh`. The CUDA libraries were built with CUDA 13.5. U (`x-u285-bin`) uses upstream executables and the CUDA library rebuilt from upstream CUDA sources. B was `x-c267-bin` for timing and `x-r285-bin` for the longer quality check. The six checked binaries match between these two control directories now. The first timing run against CUDA 13.1 `x-tb139-bin` is excluded.
- These drivers use `bench.py` and `batched.py`. For example, run `bench.py --before B --fast F --model MODEL --corpus CORPUS --depth 4096 --gen 65 --gate --speed-slice --target pp4096 --out OUT` with the respective paths. Use `--slots 2` or `--slots 4` without the target for concurrent requests. Compare separately with U. Keep every block in the [confirmations](#confirmation).

## Server results

The rates are reference / paired in tokens/s, followed by percent change and its paired 95% interval. U and B use separate runs. The wall rate counts prompt and generated tokens over the time to finish all requests. For C2 and C4, the harness estimates decode time by subtracting a separate prompt run. This includes any change in how the server mixes prompt and decode work.

| GPU | Ref | Slots | Blocks | Prefill | Decode | Wall |
| --- | --- | --- | --- | --- | --- | --- |
| GB10 | U | C1 | 4 | 3718.03 / 4582.11 (+23.24 [+22.78, +23.70]) | 46.29 / 47.16 (+1.88 [+1.63, +2.13]) | 1673.47 / 1846.77 (+10.36 [+10.07, +10.65]) |
| GB10 | U | C2 | 4 | 3655.03 / 4494.52 (+22.97 [+22.63, +23.30]) | 74.06 / 76.09 (+2.74 [+0.81, +4.71]) | 2096.32 / 2374.30 (+13.26 [+12.40, +14.13]) |
| GB10 | U | C4 | 4 | 3644.82 / 4470.87 (+22.66 [+21.45, +23.89]) | 112.37 / 114.11 (+1.55 [+0.41, +2.71]) | 2457.25 / 2817.16 (+14.65 [+13.51, +15.79]) |
| GB10 | B | C1 | 4 | 3672.36 / 4534.19 (+23.47 [+22.92, +24.02]) | 44.01 / 43.99 (-0.04 [-0.23, +0.15]) | 1617.72 / 1762.63 (+8.96 [+8.72, +9.20]) |
| GB10 | B | C2 | 4 | 3654.05 / 4503.48 (+23.25 [+22.19, +24.31]) | 71.48 / 71.31 (-0.24 [-0.93, +0.46]) | 2063.65 / 2302.69 (+11.58 [+10.86, +12.31]) |
| GB10 | B | C4 | 4 | 3649.31 / 4481.64 (+22.81 [+22.45, +23.17]) | 108.45 / 108.44 (-0.01 [-0.52, +0.51]) | 2429.72 / 2766.36 (+13.86 [+13.79, +13.92]) |
| RTX | U | C1 | 4 | 5411.80 / 5732.42 (+5.92 [+5.79, +6.06]) | 130.78 / 130.29 (-0.37 [-1.03, +0.29]) | 3333.95 / 3445.60 (+3.35 [+3.01, +3.69]) |
| RTX | U | C2 | 4 | 5336.62 / 5668.80 (+6.22 [+6.00, +6.45]) | 207.87 / 208.20 (+0.16 [-0.57, +0.90]) | 3869.20 / 4039.97 (+4.41 [+4.20, +4.63]) |
| RTX | U | C4 | 4 | 5334.48 / 5659.27 (+6.09 [+5.98, +6.20]) | 288.48 / 287.09 (-0.48 [-1.53, +0.58]) | 4204.33 / 4395.25 (+4.54 [+4.28, +4.80]) |
| RTX | B | C1 | 4 | 5411.88 / 5739.05 (+6.05 [+5.98, +6.11]) | 132.49 / 132.54 (+0.04 [-0.41, +0.49]) | 3351.30 / 3471.61 (+3.59 [+3.46, +3.72]) |
| RTX | B | C2 | 16 | 5350.11 / 5676.76 (+6.11 [+6.05, +6.16]) | 212.91 / 211.67 (-0.58 [-1.34, +0.18]) | 3902.59 / 4063.67 (+4.13 [+3.89, +4.37]) |
| RTX | B | C4 | 4 | 5347.10 / 5671.24 (+6.06 [+5.99, +6.13]) | 298.18 / 297.98 (-0.07 [-1.24, +1.11]) | 4243.04 / 4440.66 (+4.66 [+4.34, +4.98]) |

## Fixed decode

These runs keep all sequences decoding for 64 steps in `llama-batched-bench`. Each row gives aggregate rates and rates per sequence for the same samples, in tokens/s. The Q4_0 prompt has 4096 tokens. The Q8_0 control uses 1024.

| GPU | Weights | Slots | Ref | Blocks | Total ref / paired | Per sequence ref / paired | Change % [95%] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GB10 | Q4_0 | C1 | U | 4 | 46.31 / 47.10 | 46.31 / 47.10 | +1.72 [+1.51, +1.93] |
| GB10 | Q4_0 | C2 | U | 4 | 80.89 / 82.84 | 40.45 / 41.42 | +2.41 [+2.03, +2.79] |
| GB10 | Q4_0 | C4 | U | 4 | 133.46 / 136.17 | 33.37 / 34.04 | +2.03 [+1.39, +2.67] |
| GB10 | Q4_0 | C1 | B | 4 | 44.59 / 44.59 | 44.59 / 44.59 | +0.02 [-0.08, +0.12] |
| GB10 | Q4_0 | C2 | B | 4 | 76.96 / 77.01 | 38.48 / 38.51 | +0.07 [-0.24, +0.38] |
| GB10 | Q4_0 | C4 | B | 4 | 126.10 / 126.28 | 31.53 / 31.57 | +0.14 [-0.32, +0.60] |
| RTX | Q4_0 | C1 | U | 4 | 134.97 / 134.92 | 134.97 / 134.92 | -0.04 [-0.29, +0.20] |
| RTX | Q4_0 | C2 | U | 4 | 236.98 / 236.74 | 118.49 / 118.37 | -0.10 [-0.27, +0.06] |
| RTX | Q4_0 | C4 | U | 4 | 358.60 / 359.83 | 89.65 / 89.96 | +0.34 [+0.14, +0.54] |
| RTX | Q4_0 | C1 | B | 4 | 135.50 / 135.50 | 135.50 / 135.50 | +0.00 [-0.09, +0.09] |
| RTX | Q4_0 | C2 | B | 4 | 238.29 / 238.08 | 119.14 / 119.04 | -0.09 [-0.27, +0.09] |
| RTX | Q4_0 | C4 | B | 4 | 360.55 / 362.07 | 90.14 / 90.52 | +0.42 [+0.26, +0.59] |
| GB10 | Q8_0 | C1 | U | 4 | 109.23 / 112.10 | 109.23 / 112.10 | +2.62 [+2.38, +2.87] |
| GB10 | Q8_0 | C2 | U | 4 | 195.68 / 195.56 | 97.84 / 97.78 | -0.06 [-0.43, +0.30] |
| GB10 | Q8_0 | C4 | U | 4 | 343.20 / 342.82 | 85.80 / 85.70 | -0.11 [-0.64, +0.42] |
| GB10 | Q8_0 | C1 | B | 4 | 112.24 / 112.31 | 112.24 / 112.31 | +0.07 [-0.13, +0.26] |
| GB10 | Q8_0 | C2 | B | 4 | 196.05 / 195.58 | 98.03 / 97.79 | -0.24 [-0.53, +0.05] |
| GB10 | Q8_0 | C4 | B | 4 | 343.87 / 342.92 | 85.97 / 85.73 | -0.28 [-0.62, +0.07] |
| RTX | Q8_0 | C1 | U | 4 | 295.49 / 295.11 | 295.49 / 295.11 | -0.13 [-0.85, +0.59] |
| RTX | Q8_0 | C2 | U | 4 | 535.59 / 534.28 | 267.79 / 267.14 | -0.24 [-0.81, +0.32] |
| RTX | Q8_0 | C4 | U | 4 | 850.42 / 849.45 | 212.61 / 212.36 | -0.11 [-0.45, +0.22] |
| RTX | Q8_0 | C1 | B | 4 | 296.46 / 296.49 | 296.46 / 296.49 | +0.01 [-0.49, +0.51] |
| RTX | Q8_0 | C2 | B | 4 | 537.82 / 537.84 | 268.91 / 268.92 | +0.00 [-0.49, +0.50] |
| RTX | Q8_0 | C4 | B | 4 | 856.54 / 854.84 | 214.13 / 213.71 | -0.20 [-1.06, +0.68] |

## Single-request controls

Qwen3-1.7B Q8_0 (Q) and Gemma 4 E2B IT Q4_K_M (G) use 97 outputs. Entries are percent changes with paired 95% intervals.

| GPU | Model | Ref | Prompt | Blocks | Prefill | Decode | Wall |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GB10 | Q | U | 1024 | 4 | +0.31 [-0.21, +0.83] | +2.26 [+2.16, +2.35] | +2.08 [+1.96, +2.20] |
| GB10 | Q | U | 4096 | 4 | +0.11 [-0.53, +0.75] | +2.06 [+1.78, +2.34] | +1.62 [+1.49, +1.76] |
| GB10 | Q | B | 1024 | 4 | +0.46 [-0.24, +1.17] | +0.02 [-0.23, +0.27] | +0.05 [-0.22, +0.32] |
| GB10 | Q | B | 4096 | 4 | +0.61 [+0.02, +1.21] | +0.11 [-0.12, +0.34] | +0.21 [-0.09, +0.52] |
| GB10 | G | U | 1024 | 4 | +1.12 [+0.55, +1.69] | +6.51 [+6.19, +6.83] | +6.16 [+5.82, +6.49] |
| GB10 | G | U | 4096 | 4 | +1.02 [+0.44, +1.61] | +6.13 [+5.59, +6.67] | +5.29 [+4.82, +5.77] |
| GB10 | G | B | 1024 | 4 | +0.13 [-1.68, +1.99] | -0.14 [-0.68, +0.40] | -0.14 [-0.72, +0.45] |
| GB10 | G | B | 4096 | 4 | -0.29 [-1.30, +0.73] | -0.13 [-0.84, +0.58] | -0.16 [-0.90, +0.59] |
| RTX | Q | U | 1024 | 4 | +0.41 [-0.91, +1.76] | +0.39 [-1.13, +1.93] | +0.34 [-1.05, +1.75] |
| RTX | Q | U | 4096 | 4 | +0.13 [-0.17, +0.43] | -0.07 [-1.55, +1.44] | +0.00 [-1.01, +1.02] |
| RTX | Q | B | 1024 | 16 | -0.04 [-0.43, +0.35] | -0.10 [-0.89, +0.69] | -0.05 [-0.76, +0.67] |
| RTX | Q | B | 4096 | 16 | -0.02 [-0.10, +0.07] | -0.32 [-0.79, +0.15] | -0.20 [-0.49, +0.10] |
| RTX | G | U | 1024 | 12 | +0.62 [-1.25, +2.53] | +0.72 [-0.15, +1.59] | +0.74 [-0.13, +1.62] |
| RTX | G | U | 4096 | 12 | +0.35 [-1.18, +1.90] | -0.27 [-1.48, +0.97] | -0.14 [-1.25, +0.99] |
| RTX | G | B | 1024 | 12 | +2.02 [+0.05, +4.04] | +2.15 [+0.72, +3.60] | +2.10 [+0.65, +3.57] |
| RTX | G | B | 4096 | 12 | +0.99 [-0.60, +2.60] | +0.94 [-0.11, +2.00] | +0.93 [-0.12, +1.99] |

## Confirmation

Two RTX comparisons with B needed a single reverse-order run. The Q4_0 C2 loss was in estimated server decode (D-022). The two Q8_0 losses were linked measurements on the same requests (D-024). All three comparisons are at 4096 tokens. The pooled estimates keep every block. Their intervals still allow small losses.

| Metric | First 4 blocks % [95%] | Reverse 12 % [95%] | All 16 % [95%] |
| --- | --- | --- | --- |
| Q4_0 C2 decode | -0.438 [-0.81, -0.06] | -0.631 [-1.67, +0.42] | -0.583 [-1.34, +0.18] |
| Q8_0 C1 decode | -0.185 [-0.35, -0.02] | -0.371 [-1.02, +0.28] | -0.325 [-0.79, +0.15] |
| Q8_0 C1 wall | -0.120 [-0.14, -0.10] | -0.221 [-0.63, +0.18] | -0.196 [-0.49, +0.10] |

## Correctness and additional hardware

On each primary GPU, upstream, B and the paired build printed the same perplexity for each input. Four 512-token chunks gave 20.8492 on GB10 and 20.8349 on RTX. One 8192-token chunk with microbatch 512 gave 21.9493 and 21.9396 respectively. The reported NLL change was zero in each case. Full-corpus quality and the comparison with llmp are due at phase close.

Both GPUs passed 19/19 `GLU_MUL_MAT` cases and 311/311 cases across that suite and the selected Q4_0 and Q8_0 `MUL_MAT_FUSION` cases with fusion enabled and disabled. The 311 include the 19. The new cases compare the down projection with a second path that exposes the GLU output, require exact floating-point equality and test zero tokens, partial tiles, reuse, scales and fallback shapes. The CUDA backend does not export the generic debugging API for `test-fusion`, so that executable could not run the comparison. The graph tests and traces exercise it directly.

Both GPUs passed 14 architecture checks and three CTest entries including the model fixture setup, KV cache and FP8 KV tests. Compute Sanitizer memcheck on RTX passed four cases with zero errors.

On an RTX 4080 SUPER under WSL, both 19-case runs passed and short perplexity matched at 20.8305. Qwen3-8B prefill rose from 8165.01 to 8771.69 tokens/s against B (+7.43% [+5.57, +9.33]). Fixed C1/C2/C4 and simultaneous C2/C4 passed. Two additional single-request control runs still had wide intervals after 12 blocks. Gemma 4 prefill at 4096 changed by -0.17% [-2.84, +2.57]. Qwen3-1.7B decode and wall throughput at 1024 changed by -0.80% [-2.19, +0.62] and -0.70% [-2.00, +0.62]. Those intervals do not rule out losses larger than 2%.

## Partial tiles and the narrower rule

The first server panel used 512-token prompt chunks. At small prompt lengths the ordinary kernel can choose narrower tiles than the 128 columns used by the paired kernel. The following checks use Qwen3-8B Q4_0 at one active sequence, F16 KV and FlashAttention. They keep the old and new trials separate.

### Why 257 to 288 tokens lost speed

For the 12288 intermediate rows in this model, ordinary MMQ assigns 96 row tiles to each projection. At 257-288 tokens it uses three column tiles of width 96. Each projection has 288 blocks. On the 80-SM GPUs this fills 90% of four waves, enough to keep each reduction in one block. Fusion uses 576 blocks and fills the same fraction of eight waves. It computes 384 columns in place of 288, a third more work on both products. With 289 tokens ordinary MMQ moves to width 112. The overhead drops to 14.3%. At 337 both use width 128.

In the RTX 3080 Ti trace at 257 and 288 tokens, B issued 70 gate and up products with 288 blocks each and width 96. The first trial issued 35 paired kernels instead. At 512 tokens the ordinary tile already spans 128 columns.

The initial screen (`edges323/edge.py`) compared B with `qt261` at 17 lengths. It ran four paired blocks alternating ABBA and BAAB. Each visit started with a 512-token warmup and ran the length list in both directions. The initial RTX 3080 Ti control was `x-c267-bin`. The GB10 and RTX 4080 SUPER controls were `tb139-bin`.

| GPU | 257 tokens, % [95%] | 288 tokens, % [95%] | 512 tokens, % [95%] |
| --- | --- | --- | --- |
| RTX 3080 Ti | -4.82 [-5.25, -4.40] | -3.14 [-3.67, -2.61] | +6.95 [+6.50, +7.41] |
| GB10 | +7.16 [+6.13, +8.20] | +7.51 [+0.36, +15.17] | +24.56 [+22.00, +27.16] |

The RTX 4080 SUPER under WSL had inconclusive results at 257 and 288 in this screen, -2.86% [-6.28, +0.69] and -1.27% [-6.37, +4.11]. A separate 12-block sweep with three warmups (`edges323/confirm328.py`, 16 lengths) measured -4.75% [-5.53, -3.96] and -3.14% [-3.90, -2.39]. The 272-token result in that sweep was -3.09% [-3.81, -2.37]. The 255-token control still had a wide interval, -0.64% [-2.08, +0.82].

### Skip tiles that add a third or more work

`qt329` adds a check on the ordinary MMQ tile width. Keep ordinary MMQ when the selected width is at most three quarters of the paired width. This rule also gives up the short-prompt GB10 gains above. It uses the existing device and tensor geometry. The CUDA instruction sequences of all 9364 RTX kernels matched `qt261`, including the new paired kernel. All 9363 kernels from B matched both trials.

On the RTX 3080 Ti workstation (`linux`), `guard329/check.sh rtx` compared `x-qt329-bin` with `x-r285-bin` (CUDA 13.5). On WSL, `guard329/native.sh` used `qt329-bin` and `tb139-bin`. The command for each arm used `llama-batched-bench` with `-c 1024 -b 2048 -ub 512 -ntg 2 -npl 1`. The 12 blocks alternated between ABBA and BAAB with three warmups and 21 lengths in both directions. At 288 tokens the 3080 Ti showed one loss, so a single 12-block BAAB confirmation repeated the full set of lengths. The 3080 Ti column uses all 24 blocks. The 4080 SUPER column uses all 12.

| Prompt tokens | RTX 3080 Ti, % [95%] | RTX 4080 SUPER, % [95%] |
| ---: | ---: | ---: |
| 257 | +0.03 [-0.05, +0.10] | -0.19 [-0.99, +0.62] |
| 272 | +0.04 [-0.07, +0.14] | +0.37 [-0.31, +1.06] |
| 288 | -0.25 [-0.35, -0.14] | -0.09 [-0.78, +0.61] |
| 289 | +0.85 [+0.75, +0.95] | +0.88 [+0.01, +1.76] |
| 385 | +0.75 [+0.66, +0.84] | +1.16 [+0.69, +1.63] |
| 510 | +6.59 [+6.48, +6.70] | +7.95 [+7.28, +8.62] |
| 512 | +6.81 [+6.74, +6.89] | +8.25 [+7.76, +8.75] |

Only the 288-token interval stayed entirely below parity on the 3080 Ti. The initial loss was -0.278% [-0.466, -0.089] and the confirmation gave -0.214% [-0.345, -0.083]. At 128 tokens the confirmation alone showed a loss. All 24 blocks gave -0.073% [-0.229, +0.084].

On the 3080 Ti, Nsight Systems confirmed the expected dispatch in 40 requests at 20 lengths. Both 288-token visits ran ordinary MMQ. Both 289-token visits ran 35 paired kernels. Each 4096-token visit ran 280. In the concurrent trace, both 510-token batches used fusion in all three visits.

The result varied with the preceding prompt and sweep direction. After 272 tokens, the 288-token rates changed by -0.015% in the first run and +0.167% in the repeat. After 289 tokens they changed by -0.540% and -0.594%. These are geometric means over 24 visits per arm and order in each run. This split is diagnostic. The verdict keeps both orders and every sample.

### Server check of the narrower rule

On the 3080 Ti, `regate330/run.sh rtx B-target` used the same 4096-token prefill target and 65 outputs. Decode lost speed in both orders. The harness reported a regression under D-020 and D-022. The remaining RTX gate runs stopped here. The owner later accepted this decode cost on the same requests under D-026, conditional on fixing the 288-token slowdown and passing the remaining checks.

| Metric | First 4 blocks % [95%] | Reverse 12 % [95%] | All 16 % [95%] |
| --- | --- | --- | --- |
| Prefill | +5.964 [+5.682, +6.247] | +6.006 [+5.961, +6.052] | +5.996 [+5.941, +6.050] |
| Decode | -0.449 [-0.713, -0.184] | -0.303 [-0.552, -0.053] | -0.340 [-0.526, -0.153] |
| Wall | +3.370 [+3.135, +3.606] | +3.452 [+3.344, +3.560] | +3.432 [+3.344, +3.519] |

On the 3080 Ti, `qt329` passed 24/24 GLU cases and 316/316 in the combined set with fusion on and off, 14 architecture tests and the same three CTest entries as `qt261`. Compute Sanitizer memcheck and synccheck each passed six shapes with zero errors. The generic fusion debugging API was unavailable. Perplexity matched upstream at 20.8349 and 21.9396 for the two inputs above. The 4080 SUPER passed both runs of 24/24 and matched the short perplexity of 20.8305.

### Time after the paired prefill

On the RTX 3080 Ti, `q4diag335/timeline.py rtx` compared `x-r285-bin` with `x-qt329-bin` on Qwen3-8B Q4_0 at 4096 tokens with F16 KV and a single slot. We restarted the server for each visit, warmed it up, then used 65 outputs without streaming and 193 with streaming. Each microbatch size has four paired blocks in alternating ABBA and BAAB order. NVML sampled the device at a median interval of 16.44 ms. This run investigates the timing difference and leaves the earlier gate results in place.

| Microbatch | Prefill ms, 65 outputs | Decode ms, 64 steps | First 64 streamed steps ms | GPU clock during those steps, MHz |
| --- | --- | --- | --- | --- |
| 512, paired eligible | 758.893 -> 715.433 | 483.002 -> 483.132 | 482.511 -> 483.377 | 1761 -> 1738 |
| 256, both ordinary | 818.804 -> 818.628 | 483.603 -> 482.721 | 483.499 -> 484.332 | 1768 -> 1768 |

The first 64 streamed steps took longer in all four blocks after paired prefill (+0.33 to +1.56 ms). On the next 64 steps, the mean clocks were 1829 and 1831 MHz and the time difference ranged from -4.80 to +4.64 ms. At microbatch 256, the change on the first 64 steps ranged from -2.87 to +5.91 ms. At that size, ordinary MMQ also uses 128 columns, but 192 tiles fill only 80% of three waves on 80 SMs, so both builds take the ordinary path. The clock difference is consistent with a transient after prefill. These measurements cannot isolate its contribution.

Each 512-token microbatch visit also followed a 272- or 289-token prompt with three consecutive 288-token prompts. Each sequence ran twice per visit in balanced order. The first 288-token prefill took 0.303 ms longer after 289 tokens (+0.13 to +0.58 ms across blocks), then 0.037 and 0.073 ms longer on the next two. After 272 tokens the differences were -0.113, -0.082 and -0.044 ms. The preceding paired request saved 0.734 ms at 289 tokens. Keep the 288-token control separate when judging fallback costs.

## Matching the ordinary tile width

The later `qg359` trial on the recurrent fork (`g344`) selects widths 96, 112 or 128 from ordinary MMQ and keeps the Stream-K guard. On Qwen3-8B Q4_0 it cleared the declared 288-token controls, including the first prompt after 289, on the RTX 3080 Ti, RTX 4080 SUPER and GB10. The first 256-token prompt after 257 exposed another loss in a separate four-block RTX 3080 Ti test. The speed ratios were 0.99443 [0.99227, 0.99660] in fixed batches and 0.99320 [0.98729, 0.99915] on the server.

With F16 KV, batch 2048, microbatch 512 and one 4096-token prompt with 65 outputs, server prefill rose from 5395.03 to 5719.28 tokens/s on the RTX 3080 Ti and from 3680.01 to 4531.13 on GB10. The RTX comparison includes four original and twelve reverse blocks. GB10 ran four blocks. Perplexity matched upstream at reported precision on all three devices over four 512-token chunks and one 8192-token chunk. There is no upstream speed comparison for this build.

Hold the trial. Across the 16 blocks on the RTX 3080 Ti, four-slot server decode fell 0.67% and fixed decode fell 0.23% at C1 and 0.09% at C2. D-026 covers none of these or the separate request after 257. The workstation archive `~/fast-p1/qreport394` contains the replay and intervals for the completed comparisons.
