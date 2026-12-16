# Fused Gated DeltaNet prefill

## Scope

The CUDA path handles one sequence of a Gated DeltaNet (GDN) layer. It runs the four-tap convolution and SiLU, Q and K normalization, decay and update gates, the recurrent update and the gated output norm together. One block per value head keeps its 128 by 128 state in F32 registers across 16-token chunks. A second launch stores the last three input rows after all heads have finished reading the old convolution history.

The design follows `GdnChunkedKernel` in llmp `src/kernels/ggml/gdn_chunked.cu` and the reduction order in `src/kernels/ggml/rms_norm_order.cuh` at `c252511d0`. Both files are unchanged at `1aba1b5df`. The owner's work is MIT on port (D-006). The reduction follows ggml's MIT-licensed `rms_norm_f32` (2023-2026 The ggml authors, see [LICENSE](../../LICENSE)). The llmp header credits both ggml and the llmpalooza contributors under MIT AND Apache-2.0. The [earlier trials](custom-trials.md#revised-recurrent-kernel-on-gb10) included a 32-token solve that changed perplexity. This version uses the 16-token solve and the high and residual BF16 products of llama.cpp's CUDA MMA implementation, with F32 accumulation in the same order. The existing prologue alone leaves the convolution, recurrent solve and output norm separate on this path.

The kernel needs 32-lane warps and Ampere MMA instructions. The graph must use 128-wide heads, 16 query and key heads, 16, 32, 48 or 64 value heads and one state slot. Selection follows the existing CUDA MMA path, including its architecture restrictions and 64-token minimum. This preserves the arithmetic of the token recurrence where llama.cpp uses it. HIP and MUSA keep their existing implementations.

Before allocation, the CUDA graph pass moves the convolution state update and the optional output gate projection next to their consumers where the cache reads allow it. It keeps inputs live until the last fused use. At execution, the matcher checks the graph, strides, alignment, cache stores, other readers and overlap. The updated state can replace the old state, and the final output can replace a contiguous gate input at exactly the same address. Partial overlaps, a repeated tail view, a concurrent stream region or a different normalization layout prevent fusion.

## Checks

The two regression cases exercise distinct problems found during development. A three-dimensional view can repeat the same channels for the history copy. Checking the row count alone admitted that layout and produced a different history. The matcher now checks the channel dimension too. In the 67-token case, three very large decay values make the rounded prefix for a padded row exceed the final valid prefix. Evaluating its exponential can multiply infinity by a padded zero. The kernel masks the unused rows in both triangular products and zeroes the unused decay factors. Each test failed on the corresponding earlier build.

The synthetic comparison against the previous fork with fusion disabled checks the outputs, recurrent state, history and guards. It includes both gate functions, packed and separate projections, cache-cell moves, extra readers and the dispatch boundary. An additional real-model check compares Qwen3.5-4B logits for different batch splits, multiple sequences, reset, sequence removal, restore and copy. Separate tests exercise the backends with and without fusion.

On each of the three GPUs below, the focused backend runs passed all 16 GDN_CHUNK cases with fusion on and off, 94 GATED_DELTA_NET cases, 10 GDN_PROLOGUE cases, 16 SSM_CONV_STATE cases and eight cache fusion cases. The direct comparison ran 62 cases per value head count. At each of 16, 32, 48 and 64 heads the kernel ran in 16 cases. At 80 heads it ran in none. The largest absolute difference was zero. The seven real-model comparisons also matched the reference exactly.

GB10 and RTX 3080 Ti passed 14 architecture configurations and three CTests (KV cache, FP8 fixture generation and FP8 KV). The architecture test skips individual unsupported round trips and mixed configurations. The generic fusion test was unavailable for CUDA, so the direct checks include activation. Compute Sanitizer memcheck and synccheck reported zero errors on the 16 RTX 3080 Ti cases. These runs do not cover HIP or MUSA.

One numerical limit remains. Extreme negative gates can reverse two rounded prefixes on valid rows in the existing CUDA MMA implementation. Both paths then fail the same finite-state check at 68 and 80 tokens. See [RE-008](rough-edges.md#re-008) for the reproducer and the difference from the padding case.

## Measurements

The full model is unsloth Qwen3.5-4B Q8_0 at `e87f1764` (file SHA-256 starts with `10cc391b`). The predeclared target was one request on GB10 with 4096 prompt tokens, 33 outputs and batch and microbatch 4096. Require at least 1% higher prefill throughput over the previous fork and a paired 95% lower bound above parity. All runs use FlashAttention and F16 K and V. C1, C2 and C4 refer to one, two and four sequences. Simultaneous requests to the server and fixed decode batches measure different workloads.

The candidate is `g344`. U is upstream `a10292098`. B uses the text inference code of `3faaf76b9`, unchanged through `eb5eb4e25`. The graph copy fix in `73eadd5d7` affects backend comparisons. It does not run in normal inference. The Gemma audio change in `eeda279cf` affects the audio encoder. No paired Q4_0 projection, expert product or hyperconnection trial is in this comparison.

On GB10 (spark-b), B was `tb139`. On the RTX 3080 Ti (workstation), B and U were `x-r285` and `x-u285`. On the RTX 4080 SUPER (WSL), B was `tb139`. Each comparison used binaries built for that host. The RTX 4080 SUPER adds one server setting and quality and operator checks.

The first profiled 4096-token prefill on GB10 dropped from 1864 to 1624 launches. Summed kernel time fell from 807.30 to 653.25 ms. On the RTX 3080 Ti the same counts were 1674 and 1434, and the times were 434.15 and 409.81 ms. Each trace replaced 24 `gdn_single` calls with 24 `gdn_chunk` calls plus 24 history stores. The reduction includes 72 norm and 24 convolution launches. The speed results below use separate runs without profiling.

### Perplexity

`scripts/fast/quality.py --attention --batch 4096 --ubatch 4096` ran four chunks of 512 tokens and one of 8192 on the [quality corpus](measurements.md#quality). The short case uses batch and microbatch 512. U, B and the fused build gave the same reported perplexity on each GPU. Each measured change in negative log likelihood was zero at the precision of the logs.

| GPU | 512 | 8192 |
| --- | ---: | ---: |
| GB10 | 17.1868 | 18.9523 |
| RTX 3080 Ti | 17.1617 | 18.9857 |
| RTX 4080 SUPER | 17.1796 | 18.9745 |

### Server and fixed decode

Use `scripts/fast/bench.py --gate --before B --speed-slice --fast F --depth 4096 --gen 33 --batch 4096 --ubatch 4096` with the model, corpus and a fresh output directory. Add `--target pp4096` for the GB10 C1 target. Use `--slots 2` and `--slots 4` for C2 and C4. For the smaller C1 run set batch to 2048 and microbatch to 512. Use `scripts/fast/batched.py --before B --speed-slice --fast F --depth 4096 --gen 64` for fixed batches. For U, use `--upstream U` in the server test or `--before U` in the fixed test and omit `--speed-slice` and the target. The Qwen3-1.7B Q8_0 and Gemma 4 E2B IT Q4_K_M server controls use 1024 and 4096 prompt tokens, 97 outputs, batch 2048 and microbatch 512.

The first column gives the microbatch for Qwen3.5, the fixed decode test or the control model. The metric gives concurrency and prefill (pp), decode (tg) or total throughput (wall). Rates are aggregate tokens/s, reference / fused, with per-sequence decode in parentheses for C2 and C4. Multi-request server decode is an [estimate](measurements.md#decode-concurrency). The last two columns give changes in percent with paired 95% intervals. Each pair of block counts is B / U. The two comparisons use separate samples.

#### GB10

| Setting | Metric | Blocks | B / fused | U / fused | vs B, % | vs U, % |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4096 | C1 pp4096 | 16 / 4 | 4856.87 / 5912.88 | 4856.45 / 5897.55 | +21.743 [+21.460, +22.026] | +21.438 [+20.570, +22.311] |
| 4096 | C1 tg4096 | 16 / 4 | 46.80 / 46.79 | 46.21 / 46.80 | -0.002 [-0.117, +0.114] | +1.279 [+1.075, +1.484] |
| 4096 | C1 wall4096 | 16 / 4 | 2699.60 / 2994.41 | 2684.53 / 2991.24 | +10.920 [+10.769, +11.072] | +11.425 [+11.012, +11.839] |
| 512 | C1 pp4096 | 4 / 4 | 5276.43 / 6014.78 | 5264.39 / 5987.69 | +13.993 [+12.704, +15.298] | +13.739 [+13.361, +14.119] |
| 512 | C1 tg4096 | 4 / 4 | 46.88 / 46.89 | 46.19 / 46.73 | +0.033 [-0.341, +0.408] | +1.155 [+0.971, +1.339] |
| 512 | C1 wall4096 | 4 / 4 | 2825.31 / 3023.34 | 2802.74 / 3010.79 | +7.009 [+6.492, +7.528] | +7.423 [+7.249, +7.597] |
| Fixed | C1 tg | 4 / 4 | 47.50 / 47.47 | 46.88 / 47.49 | -0.067 [-0.262, +0.129] | +1.307 [+1.212, +1.403] |
| Fixed | C2 tg | 4 / 4 | 88.39 / 88.25 (44.19 / 44.13) | 88.40 / 88.32 (44.20 / 44.16) | -0.151 [-0.320, +0.018] | -0.101 [-0.176, -0.026] |
| Fixed | C4 tg | 4 / 4 | 160.04 / 160.24 (40.01 / 40.06) | 160.17 / 160.39 (40.04 / 40.10) | +0.124 [+0.036, +0.212] | +0.135 [+0.004, +0.267] |
| 4096 | C2 pp4096 | 4 / 12 | 4870.83 / 5945.60 | 4859.02 / 5917.11 | +22.066 [+21.310, +22.826] | +21.776 [+21.354, +22.199] |
| 4096 | C2 tg4096 | 4 / 12 | 84.08 / 84.15 (42.04 / 42.08) | 83.98 / 83.42 (41.99 / 41.71) | +0.090 [-1.632, +1.842] | -0.661 [-1.544, +0.229] |
| 4096 | C2 wall4096 | 4 / 12 | 3380.09 / 3861.77 | 3373.24 / 3837.94 | +14.251 [+13.239, +15.271] | +13.776 [+13.338, +14.215] |
| 4096 | C4 pp4096 | 12 / 12 | 4859.12 / 5940.27 | 4869.99 / 5941.78 | +22.250 [+21.349, +23.157] | +22.008 [+21.537, +22.481] |
| 4096 | C4 tg4096 | 12 / 12 | 138.16 / 138.15 (34.54 / 34.54) | 139.19 / 138.27 (34.80 / 34.57) | -0.013 [-2.267, +2.294] | -0.662 [-3.314, +2.062] |
| 4096 | C4 wall4096 | 12 / 12 | 3842.15 / 4481.54 | 3855.06 / 4483.60 | +16.642 [+16.090, +17.196] | +16.304 [+15.636, +16.976] |
| Qwen3 | C1 pp1024 | 16 / 4 | 14214.89 / 14231.88 | 14122.97 / 14221.01 | +0.120 [-0.270, +0.511] | +0.694 [+0.089, +1.303] |
| Qwen3 | C1 tg1024 | 16 / 4 | 108.87 / 108.84 | 106.05 / 108.63 | -0.032 [-0.169, +0.106] | +2.435 [+2.157, +2.713] |
| Qwen3 | C1 wall1024 | 16 / 4 | 1172.09 / 1172.05 | 1143.32 / 1169.22 | -0.004 [-0.144, +0.136] | +2.265 [+1.968, +2.563] |
| Qwen3 | C1 pp4096 | 16 / 4 | 13771.84 / 13752.40 | 13691.00 / 13684.30 | -0.141 [-0.496, +0.215] | -0.049 [-0.907, +0.817] |
| Qwen3 | C1 tg4096 | 16 / 4 | 93.34 / 93.25 | 91.28 / 93.26 | -0.105 [-0.287, +0.076] | +2.164 [+1.819, +2.511] |
| Qwen3 | C1 wall4096 | 16 / 4 | 3157.05 / 3153.53 | 3098.92 / 3150.15 | -0.111 [-0.271, +0.048] | +1.653 [+1.342, +1.965] |
| Gemma | C1 pp1024 | 4 / 4 | 19995.68 / 20028.06 | 19850.81 / 20071.84 | +0.162 [-0.805, +1.139] | +1.113 [-0.234, +2.479] |
| Gemma | C1 tg1024 | 4 / 4 | 114.76 / 114.92 | 108.73 / 115.34 | +0.135 [-0.317, +0.588] | +6.084 [+5.544, +6.627] |
| Gemma | C1 wall1024 | 4 / 4 | 1260.69 / 1262.33 | 1197.49 / 1266.96 | +0.131 [-0.187, +0.449] | +5.801 [+5.346, +6.258] |
| Gemma | C1 pp4096 | 4 / 4 | 24660.66 / 24814.28 | 24766.09 / 24862.83 | +0.623 [-0.814, +2.080] | +0.391 [-0.444, +1.233] |
| Gemma | C1 tg4096 | 4 / 4 | 111.47 / 111.45 | 105.55 / 111.90 | -0.018 [-0.688, +0.656] | +6.016 [+4.980, +7.062] |
| Gemma | C1 wall4096 | 4 / 4 | 4072.86 / 4076.64 | 3892.33 / 4090.92 | +0.093 [-0.235, +0.422] | +5.102 [+4.105, +6.108] |

#### RTX 3080 Ti

| Setting | Metric | Blocks | B / fused | U / fused | vs B, % | vs U, % |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4096 | C1 pp4096 | 4 / 4 | 8591.56 / 9060.33 | 8572.64 / 9041.63 | +5.456 [+5.264, +5.649] | +5.471 [+4.812, +6.133] |
| 4096 | C1 tg4096 | 4 / 4 | 140.11 / 140.75 | 140.95 / 140.86 | +0.454 [-1.052, +1.984] | -0.062 [-0.328, +0.205] |
| 4096 | C1 wall4096 | 4 / 4 | 5841.69 / 6062.31 | 5844.11 / 6055.92 | +3.777 [+3.158, +4.400] | +3.624 [+3.110, +4.141] |
| 512 | C1 pp4096 | 4 / 12 | 7962.20 / 8392.77 | 7968.68 / 8381.98 | +5.408 [+4.632, +6.189] | +5.187 [+4.830, +5.544] |
| 512 | C1 tg4096 | 4 / 12 | 140.78 / 140.91 | 140.19 / 140.39 | +0.094 [-0.157, +0.344] | +0.147 [-0.655, +0.955] |
| 512 | C1 wall4096 | 4 / 12 | 5554.16 / 5760.32 | 5549.31 / 5747.24 | +3.712 [+3.152, +4.275] | +3.567 [+3.182, +3.953] |
| Fixed | C1 tg | 4 / 4 | 146.84 / 147.15 | 146.69 / 147.08 | +0.213 [+0.191, +0.235] | +0.263 [+0.139, +0.387] |
| Fixed | C2 tg | 4 / 4 | 273.24 / 273.27 (136.62 / 136.64) | 273.11 / 273.16 (136.56 / 136.58) | +0.010 [-0.113, +0.133] | +0.015 [-0.058, +0.089] |
| Fixed | C4 tg | 4 / 4 | 461.93 / 462.60 (115.48 / 115.65) | 461.76 / 462.14 (115.44 / 115.53) | +0.144 [-0.069, +0.357] | +0.081 [-0.048, +0.210] |
| 4096 | C2 pp4096 | 12 / 12 | 8525.03 / 8978.85 | 8504.21 / 8978.08 | +5.323 [+4.817, +5.833] | +5.572 [+5.138, +6.008] |
| 4096 | C2 tg4096 | 12 / 12 | 245.39 / 244.95 (122.69 / 122.48) | 246.46 / 245.50 (123.23 / 122.75) | -0.177 [-2.195, +1.882] | -0.390 [-3.444, +2.761] |
| 4096 | C2 wall4096 | 12 / 12 | 6758.48 / 7035.31 | 6751.09 / 7038.22 | +4.096 [+3.762, +4.431] | +4.253 [+3.777, +4.731] |
| 4096 | C4 pp4096 | 12 / 12 | 8496.07 / 8966.36 | 8534.07 / 8998.92 | +5.535 [+4.762, +6.314] | +5.447 [+4.897, +6.000] |
| 4096 | C4 tg4096 | 12 / 12 | 373.49 / 381.86 (93.37 / 95.47) | 380.60 / 374.74 (95.15 / 93.69) | +2.242 [-2.366, +7.069] | -1.539 [-5.827, +2.945] |
| 4096 | C4 wall4096 | 12 / 12 | 7267.16 / 7634.13 | 7316.79 / 7634.72 | +5.050 [+4.066, +6.043] | +4.345 [+3.699, +4.996] |
| Qwen3 | C1 pp1024 | 4 / 4 | 20939.43 / 20967.52 | 20999.51 / 20923.33 | +0.134 [-0.932, +1.211] | -0.363 [-1.378, +0.663] |
| Qwen3 | C1 tg1024 | 4 / 4 | 284.04 / 284.31 | 285.30 / 284.34 | +0.097 [-1.467, +1.685] | -0.339 [-1.078, +0.406] |
| Qwen3 | C1 wall1024 | 4 / 4 | 2891.04 / 2895.83 | 2905.33 / 2886.09 | +0.165 [-1.281, +1.633] | -0.662 [-1.786, +0.474] |
| Qwen3 | C1 pp4096 | 4 / 4 | 19024.60 / 19025.35 | 19016.17 / 19032.19 | +0.004 [-0.275, +0.284] | +0.084 [-0.385, +0.555] |
| Qwen3 | C1 tg4096 | 4 / 4 | 252.02 / 253.30 | 253.33 / 252.77 | +0.509 [-0.298, +1.322] | -0.224 [-1.157, +0.717] |
| Qwen3 | C1 wall4096 | 4 / 4 | 7012.45 / 7036.55 | 7035.67 / 7024.44 | +0.344 [-0.125, +0.814] | -0.160 [-0.723, +0.407] |
| Gemma | C1 pp1024 | 12 / 4 | 23712.57 / 23683.80 | 23495.78 / 23707.60 | -0.121 [-1.062, +0.828] | +0.901 [-0.840, +2.674] |
| Gemma | C1 tg1024 | 12 / 4 | 237.39 / 236.24 | 235.33 / 237.55 | -0.482 [-1.253, +0.295] | +0.943 [-0.324, +2.227] |
| Gemma | C1 wall1024 | 12 / 4 | 2499.06 / 2487.00 | 2477.37 / 2500.83 | -0.483 [-1.237, +0.277] | +0.947 [-0.307, +2.217] |
| Gemma | C1 pp4096 | 12 / 4 | 29340.34 / 29297.87 | 29213.55 / 29133.94 | -0.145 [-0.366, +0.077] | -0.273 [-0.656, +0.112] |
| Gemma | C1 tg4096 | 12 / 4 | 232.26 / 231.75 | 230.09 / 232.44 | -0.219 [-0.564, +0.128] | +1.018 [-1.097, +3.179] |
| Gemma | C1 wall4096 | 12 / 4 | 7559.11 / 7544.76 | 7499.00 / 7549.55 | -0.190 [-0.475, +0.096] | +0.674 [-0.984, +2.360] |

#### RTX 4080 SUPER

| Setting | Metric | Blocks | B / fused | U / fused | vs B, % | vs U, % |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4096 | C1 pp4096 | 4 / 4 | 11060.47 / 12021.04 | 11069.10 / 12200.60 | +8.685 [+4.780, +12.735] | +10.222 [+9.083, +11.373] |
| 4096 | C1 tg4096 | 4 / 4 | 117.77 / 118.58 | 118.66 / 118.52 | +0.694 [+0.000, +1.392] | -0.119 [-1.460, +1.240] |
| 4096 | C1 wall4096 | 4 / 4 | 6407.72 / 6735.41 | 6431.15 / 6789.00 | +5.114 [+3.123, +7.143] | +5.564 [+4.583, +6.554] |

### Verdict

The GB10 target passed. Prefill rose 21.743% over B and 21.438% over U. No incremental interval ended below parity after the two [D-022 confirmations](measurements.md#verdict). On GB10, C1 decode initially fell 0.198% [-0.349, -0.047] and rose 0.064% [-0.068, +0.195] in reverse order. The Qwen3 control at 4096 lost 0.187% [-0.263, -0.110] in wall throughput and 0.086% [-0.305, +0.133] in reverse order. Both final comparisons include all four original and twelve reverse-order blocks.

Server decode against B remained uncertain at C4 on GB10 and at C2 and C4 on the RTX 3080 Ti. All three intervals include parity and losses greater than 2%. The direct comparisons with U were inconclusive in the same three cases after twelve blocks. The fixed decode tests measure a different workload. In fixed C2 decode on GB10, the change against U was -0.101% [-0.176, -0.026], within the cumulative 2% bound. The [phase-close comparison](plan.md) still has to establish cumulative performance against upstream and parity with llmp.
