# Packed NVFP4 scales in CUDA matrix-vector products

The dense NVFP4 path already consumes packed weights. It reads four bytes of E4M3 scales and 32 bytes of E2M1 nibbles per 64 weights. The two costs addressed here are software scale conversion and a separate read, scale and write of the entire output at multiple decode columns.

## Source and arithmetic

The sources in llmp `c80403980e445a35ee597637b76efc89f89a853d` are `Ue4m3x2ToFloat2`, `fetch_scales` and `consume_pair` in `src/kernels/decode/sm86_kernels.cu`. See the earlier conversion work in `7844e5864`. The owner's work is MIT on port under D-006. This adaptation keeps llama.cpp's Q8_1 activation pack and integer dot products. It requires no change to the file, model buffer, graphs or request scheduler.

- In NVIDIA builds with the FP8 library but no native E4M3 conversion instruction, place the exponent and mantissa in the matching half fields. The bias difference of eight makes the result exactly 1/256 of the E4M3 value, even for subnormals. Widen to F32 and multiply by 128 because the integer lookup table stores twice each E2M1 value. Preserve the sign and map both NaN codes to zero as in the existing CUDA conversion. Only a scale passes through a half register. No F16 weight tensor is produced.
- Each lane in the vector product consumes two adjacent 16-weight groups. Read their scales as a pair and reuse one Q8_1 activation block. Retain the original reads when native FP8 conversion is available. The shared conversion helper also serves conversion, packing and MMQ. HIP, MUSA and builds without the FP8 library retain the existing conversion.
- On dense products that already select MMVQ, apply a contiguous, aligned F32 scalar weight scale at the final F32 store when there are multiple columns. Read the scalar after the dependency wait, in the lanes assigned to output rows. This still permits the [weight prefetch](mmvq-pdl.md). The graph fusion rules for biases and gates stay unchanged. Keep the old behavior for BF16 output where rounding precedes scaling, an overlapping scale, per-row scaling, indexed products, single columns and other dispatch paths.

## Workloads and method

Use the [CUDA builds and fixed corpus](measurements.md). The upstream control is unmodified llama.cpp `a10292098` and the previous fork runtime is `8359f7b0f`. All arms of a comparison load the same GGUF. All caches use F16.

| Key | GGUF |
| --- | --- |
| L | Llama 3.1 8B Instruct, the [NVIDIA NVFP4 conversion](measurements.md#wider-baseline) |
| N | FreedomAISVR Qwen3.5-4B NVFP4 at `fb9f8b9e` with the missing weight scales restored |
| Q | Qwen3-1.7B Q8_0 |
| G | Gemma 4 E2B IT Q4_K_M |

Upstream rejects the original N file. For every NVFP4 tensor ending in `.weight`, append a one-element F32 tensor named by changing the suffix to `.scale`, set to 1. Keep the original tensor bytes and metadata. There are 248 additions. The fixture SHA-256 is `1eb25df56f0a02608d966c1d9070e5c4af9b5bb46b212a84444290663bd0782c`. This checks consistency on that fixture and cannot establish the correct scale values of the original checkpoint.

The target was aggregate L decode at C4 on RTX 3080 Ti, at least 1.01x the previous fork with a paired lower 95% limit above 1.00. Use [the regular gate and concurrency procedure](measurements.md#decode-concurrency) with these settings.

- Fixed concurrency on L, N and Q uses `batched.py --depth 1024 --gen 96` at C1, C2 and C4.
- Single server requests on L and N use `bench.py --depth 1024 --gen 97`. Also run L with `--slots 2` and `--slots 4`. Controls Q and G use 1024 and 4096 tokens and 97 outputs. Wall throughput includes the prompt. Server decode excludes the first output.
- Use the speed gate against the previous fork and the cumulative gate against upstream. Keep all samples under the [fixed confirmation rule](measurements.md#verdict). Each ratio uses the geometric mean of paired block ratios. Brackets are nominal 95% intervals. Paired reference and candidate rates are in tokens/s. Columns from different runs have separate controls.

## Which parts matter

These are development screens on RTX 3080 Ti. Each row gives aggregate decode tokens/s from one forward and one reverse pass of `llama-batched-bench` at depth 1024, 64 generated tokens, batch 2048, microbatch 512, FlashAttention on. Warm up C1 first. Use the paired runs below for acceptance.

| Variant | L C1 | L C2 | L C4 | L C8 | N C1 | N C2 | N C4 | N C8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Upstream | 134.54 | 228.29 | 341.49 | 447.22 | 191.56 | 281.61 | 382.60 | 426.91 |
| Register conversion | 135.30 | 239.84 | 373.21 | 538.97 | 206.02 | 364.24 | 522.60 | 706.16 |
| Conversion and output scale | 135.01 | 252.93 | 384.83 | 525.21 | 205.85 | 393.51 | 552.41 | 701.63 |
| Conversion and paired loads | 135.91 | 241.58 | 390.74 | 588.56 | 212.40 | 371.85 | 563.09 | 783.66 |
| All three | 135.88 | 256.35 | 409.15 | 608.35 | 212.21 | 405.81 | 601.32 | 814.27 |
| Also fuse gate and up at C2 to C4 | 135.87 | 249.69 | 425.10 | 608.58 | 212.31 | 388.28 | 652.02 | 815.80 |

The extra SwiGLU fusion helped C4 and lost throughput at C2. It also changed some rounded outputs. Keep it separate. The [earlier packed MMA trial](wins.md#nvfp4-decode-on-rtx-3080-ti) evaluated a different way of sharing weights across columns.

The original all-three trial used paired reads on every GPU. At C1 on GB10 it cost 0.323% on L (95% interval -0.432% to -0.215%) and 2.717% on N (-2.766% to -2.667%) against the preceding fork. These include all four initial and twelve reverse-order blocks per model. The initial and reverse ratios were 0.99663 and 0.99681 for L and 0.97281 and 0.97284 for N. All four single-column NVFP4 specializations in the corrected GB10 build have the same machine instructions as the previous fork.

## Checks

On GB10, fixed L decode at C4 rose from 162.46 to 165.91 tokens/s against upstream. At C1 the change from the previous fork was unresolved on both L and N.

For L, the declared RTX target rose from 341.86 to 407.43 tokens/s against the previous fork, 1.19180x [1.18953, 1.19408]. The four-request server test gave 318.44 to 377.26 tokens/s against upstream. On N, the fixed C4 rate reached 601.60 tokens/s against 383.02 upstream. Those rates are totals across the active sequences.

### Work removed

Count launches within a steady token step in Nsight Systems at depth 1024 with two or four requests. The RTX control converts scales in registers and pairs the scale reads. The GB10 control keeps native conversion. Both controls still run a separate output pass. Each eliminated pass reads and writes an F32 output. The activation pack count stays at 64 in L. N uses one additional few-row pack at C4 on both GPUs and at C2 on GB10.

| GPU | Model | Requests | Control launches | Combined launches | Separate scale launches removed |
| --- | --- | ---: | ---: | ---: | ---: |
| Both | L | 2 and 4 | 868 | 644 | 224 |
| GB10 | N | 2 and 4 | 885 | 637 | 248 |
| RTX 3080 Ti | N | 2 | 884 | 636 | 248 |
| RTX 3080 Ti | N | 4 | 885 | 637 | 248 |

At C1, L has 580 launches and N has 572 in both builds. Only RTX changes the single-column scale conversion and reads here.

In the ordinary C4 kernel on SM 8.6, the compiled loop span falls from 1092 instruction slots with 81 branches in the previous fork to 393 with one branch. The old span includes out-of-line paths. Excluding these, the old loop has 672 slots. These are static counts. The two loops issue the same 64 integer dot products in the listing. Registers per thread rise from 70 to 92 with no spills. SM 12.1 already converts E4M3 in hardware. Its corresponding spans are 399 and 395 slots with one branch each. All 11 inspected SM 12.1 NVFP4 matrix-vector kernels keep dependent loads after their programmatic launch wait.

### Correctness

- Run `test-backend-ops test -b CUDA0 -p nvfp4`. The scale test rotates all 127 unsigned finite codes through the four sub-block positions and checks exact outputs at both signs. Additional tests cover widths 2 to 8, K-loop tails, per-channel scales and BF16 output.
- A separate probe supplies all 256 scale bytes and all 16 weight nibbles with exact powers of two for the Q8_1 scales. Check C2 and C4 for plain products and a SwiGLU graph. The activation remains a separate kernel at those widths. Compare against software E4M3 including both zeroed NaN encodings. Then sample 257 rows per projection from L and N and compare output hashes against upstream. Signed scale codes exercise the existing conversion behavior outside the normal unsigned encoding.
- Run the model architecture cases for Llama, Qwen3, Qwen3.5, Qwen4, Gemma 2, Gemma 4, DeepSeek V4, Metis16, Phi-3 and T5, plus the KV and FP8 CTests. CUDA does not export the debug interface required by `test-fusion`. Count scale kernels in the dispatch traces and exercise both graph shapes in the probe.
- Use `quality.py --decode` for each file. Score four chunks of 512 tokens and one forced-decode chunk on a single sequence. Also check L and N with microbatch sizes 2 and 4 to exercise the new output scale.

On each GPU all 510 operator tests, 12 architecture cases and three CTests passed. The scale probe had zero mismatches across 49,152 values. The real-weight probe matched the upstream hashes. The four prefill and four forced-decode perplexities matched at reported precision, as did the additional four-chunk checks at microbatch sizes 2 and 4 on L and N.

## Paired measurements

Each pair of rates lists reference / candidate. The two GB10 hosts split the measurements. One ran all fixed decode tests and single requests on L and N. The other ran simultaneous requests on L and the Q and G server controls. Both arms of each comparison ran on the same machine.

Use four paired blocks except for the following twelve-block server comparisons. On GB10 these were L at two requests against upstream, L at four against the previous fork and Q against upstream. On RTX 3080 Ti the G control against the previous fork needed twelve. All 66 intervals per GPU cleared their gates.

### Fixed decode

| GPU | Model | C | Total t/s | t/s per sequence | Ratio vs upstream | Total vs previous | Ratio vs previous |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GB10 | L | 1 | 47.92 / 48.18 | 47.92 / 48.18 | 1.00528 [1.00350, 1.00707] | 48.29 / 48.27 | 0.99954 [0.99766, 1.00143] |
| GB10 | L | 2 | 88.29 / 90.45 | 44.15 / 45.23 | 1.02450 [1.02228, 1.02672] | 88.70 / 90.51 | 1.02049 [1.01966, 1.02133] |
| GB10 | L | 4 | 162.46 / 165.91 | 40.62 / 41.48 | 1.02122 [1.01968, 1.02277] | 162.38 / 166.36 | 1.02450 [1.02350, 1.02551] |
| GB10 | N | 1 | 83.70 / 85.36 | 83.70 / 85.36 | 1.01981 [1.01932, 1.02030] | 85.39 / 85.31 | 0.99906 [0.99786, 1.00026] |
| GB10 | N | 2 | 156.59 / 166.23 | 78.29 / 83.12 | 1.06160 [1.05994, 1.06325] | 158.00 / 166.21 | 1.05197 [1.04927, 1.05467] |
| GB10 | N | 4 | 276.72 / 293.55 | 69.18 / 73.39 | 1.06081 [1.05858, 1.06305] | 280.28 / 293.73 | 1.04799 [1.04658, 1.04940] |
| GB10 | Q | 1 | 114.95 / 117.79 | 114.95 / 117.79 | 1.02467 [1.02288, 1.02645] | 117.77 / 117.74 | 0.99968 [0.99824, 1.00112] |
| GB10 | Q | 2 | 208.32 / 208.31 | 104.16 / 104.16 | 0.99997 [0.99771, 1.00223] | 207.80 / 208.32 | 1.00250 [0.99846, 1.00655] |
| GB10 | Q | 4 | 361.62 / 361.82 | 90.40 / 90.45 | 1.00055 [0.99819, 1.00292] | 361.21 / 361.45 | 1.00067 [0.99827, 1.00308] |
| RTX 3080 Ti | L | 1 | 134.80 / 136.59 | 134.80 / 136.59 | 1.01327 [1.01259, 1.01396] | 134.96 / 136.63 | 1.01240 [1.01184, 1.01295] |
| RTX 3080 Ti | L | 2 | 228.48 / 257.30 | 114.24 / 128.65 | 1.12618 [1.12527, 1.12709] | 228.79 / 257.43 | 1.12517 [1.12386, 1.12648] |
| RTX 3080 Ti | L | 4 | 341.17 / 406.30 | 85.29 / 101.58 | 1.19091 [1.18952, 1.19230] | 341.86 / 407.43 | 1.19180 [1.18953, 1.19408] |
| RTX 3080 Ti | N | 1 | 192.05 / 212.87 | 192.05 / 212.87 | 1.10841 [1.10497, 1.11187] | 192.44 / 212.92 | 1.10641 [1.10358, 1.10924] |
| RTX 3080 Ti | N | 2 | 282.70 / 408.17 | 141.35 / 204.09 | 1.44384 [1.44306, 1.44463] | 282.60 / 408.08 | 1.44406 [1.44226, 1.44586] |
| RTX 3080 Ti | N | 4 | 383.02 / 601.60 | 95.76 / 150.40 | 1.57066 [1.56800, 1.57332] | 382.87 / 601.04 | 1.56985 [1.56478, 1.57493] |
| RTX 3080 Ti | Q | 1 | 298.07 / 298.25 | 298.07 / 298.25 | 1.00060 [0.99901, 1.00219] | 298.10 / 298.08 | 0.99996 [0.99885, 1.00106] |
| RTX 3080 Ti | Q | 2 | 543.13 / 543.43 | 271.57 / 271.71 | 1.00054 [0.99876, 1.00232] | 543.11 / 542.58 | 0.99902 [0.99582, 1.00224] |
| RTX 3080 Ti | Q | 4 | 860.53 / 859.81 | 215.13 / 214.95 | 0.99917 [0.99541, 1.00294] | 859.52 / 859.08 | 0.99949 [0.99628, 1.00271] |

### Server vs upstream

| GPU | Model | Slots | Input | Prefill t/s | Decode t/s | Prefill ratio | Decode ratio | Wall ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GB10 | L | 1 | 1024 | 6965.28 / 6965.84 | 47.23 / 47.43 | 1.00008 [0.99113, 1.00911] | 1.00417 [1.00146, 1.00689] | 1.00417 [1.00050, 1.00786] |
| GB10 | N | 1 | 1024 | 6142.81 / 6202.12 | 81.44 / 82.99 | 1.00966 [0.98746, 1.03235] | 1.01904 [1.01676, 1.02133] | 1.01752 [1.01384, 1.02121] |
| GB10 | L | 2 | 1024 | 6760.82 / 6694.81 | 82.31 / 84.42 | 0.99024 [0.98010, 1.00048] | 1.02567 [1.01992, 1.03146] | 1.02146 [1.01664, 1.02631] |
| GB10 | L | 4 | 1024 | 6793.38 / 6763.72 | 147.41 / 150.25 | 0.99563 [0.98186, 1.00960] | 1.01921 [1.01634, 1.02209] | 1.01470 [1.01267, 1.01673] |
| GB10 | Q | 1 | 1024 | 14043.59 / 14055.07 | 104.96 / 107.72 | 1.00082 [0.99125, 1.01048] | 1.02632 [1.02363, 1.02902] | 1.02460 [1.02195, 1.02725] |
| GB10 | Q | 1 | 4096 | 13559.47 / 13603.18 | 90.56 / 92.28 | 1.00322 [0.99428, 1.01225] | 1.01903 [1.01548, 1.02259] | 1.01541 [1.01303, 1.01779] |
| GB10 | G | 1 | 1024 | 19803.71 / 19959.04 | 107.92 / 114.58 | 1.00784 [0.99672, 1.01910] | 1.06168 [1.05705, 1.06634] | 1.05844 [1.05406, 1.06284] |
| GB10 | G | 1 | 4096 | 24523.93 / 24611.86 | 104.71 / 111.53 | 1.00359 [0.99319, 1.01408] | 1.06510 [1.05395, 1.07637] | 1.05504 [1.04452, 1.06566] |
| RTX 3080 Ti | L | 1 | 1024 | 4419.38 / 4715.09 | 132.04 / 134.03 | 1.06691 [1.06606, 1.06777] | 1.01500 [1.01196, 1.01806] | 1.02765 [1.02527, 1.03004] |
| RTX 3080 Ti | N | 1 | 1024 | 5342.62 / 5956.58 | 183.32 / 202.08 | 1.11492 [1.10963, 1.12023] | 1.10235 [1.09912, 1.10559] | 1.10592 [1.10187, 1.10998] |
| RTX 3080 Ti | L | 2 | 1024 | 4405.41 / 4690.43 | 217.90 / 243.02 | 1.06470 [1.05996, 1.06946] | 1.11525 [1.08705, 1.14417] | 1.09722 [1.07947, 1.11525] |
| RTX 3080 Ti | L | 4 | 1024 | 4402.27 / 4688.56 | 318.44 / 377.26 | 1.06503 [1.06210, 1.06798] | 1.18471 [1.17977, 1.18968] | 1.12943 [1.12672, 1.13216] |
| RTX 3080 Ti | Q | 1 | 1024 | 20995.72 / 20994.10 | 285.44 / 284.76 | 0.99992 [0.99630, 1.00356] | 0.99763 [0.99366, 1.00162] | 0.99792 [0.99500, 1.00085] |
| RTX 3080 Ti | Q | 1 | 4096 | 19079.80 / 19084.10 | 252.76 / 252.96 | 1.00023 [0.99712, 1.00334] | 1.00079 [0.99723, 1.00437] | 1.00062 [0.99935, 1.00189] |
| RTX 3080 Ti | G | 1 | 1024 | 23666.57 / 23847.07 | 236.17 / 237.75 | 1.00763 [1.00019, 1.01512] | 1.00669 [0.99766, 1.01580] | 1.00730 [0.99780, 1.01689] |
| RTX 3080 Ti | G | 1 | 4096 | 29230.24 / 29323.65 | 232.88 / 232.41 | 1.00320 [0.99832, 1.00810] | 0.99799 [0.98962, 1.00643] | 0.99936 [0.99214, 1.00663] |

### Server vs previous fork

| GPU | Model | Slots | Input | Prefill t/s | Decode t/s | Prefill ratio | Decode ratio | Wall ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GB10 | L | 1 | 1024 | 6934.73 / 6978.13 | 47.42 / 47.47 | 1.00626 [0.99505, 1.01759] | 1.00104 [1.00008, 1.00200] | 1.00170 [0.99940, 1.00400] |
| GB10 | N | 1 | 1024 | 6212.98 / 6261.41 | 83.04 / 83.13 | 1.00779 [0.99482, 1.02094] | 1.00105 [0.99723, 1.00488] | 1.00184 [0.99767, 1.00603] |
| GB10 | L | 2 | 1024 | 6671.34 / 6650.29 | 82.36 / 84.76 | 0.99685 [0.98613, 1.00768] | 1.02914 [1.01575, 1.04270] | 1.02528 [1.01479, 1.03589] |
| GB10 | L | 4 | 1024 | 6832.22 / 6826.36 | 146.80 / 150.39 | 0.99914 [0.99149, 1.00686] | 1.02442 [1.02198, 1.02687] | 1.01961 [1.01797, 1.02125] |
| GB10 | Q | 1 | 1024 | 14010.19 / 14110.01 | 107.00 / 106.53 | 1.00712 [0.98099, 1.03396] | 0.99559 [0.98227, 1.00910] | 0.99651 [0.98084, 1.01244] |
| GB10 | Q | 1 | 4096 | 13321.32 / 13490.39 | 91.79 / 91.37 | 1.01269 [0.98845, 1.03752] | 0.99540 [0.98998, 1.00085] | 0.99926 [0.99270, 1.00586] |
| GB10 | G | 1 | 1024 | 19985.54 / 19937.26 | 114.58 / 114.05 | 0.99758 [0.98030, 1.01517] | 0.99530 [0.98734, 1.00333] | 0.99544 [0.98748, 1.00348] |
| GB10 | G | 1 | 4096 | 24603.34 / 24594.30 | 111.35 / 110.87 | 0.99963 [0.98141, 1.01820] | 0.99566 [0.98947, 1.00190] | 0.99648 [0.99041, 1.00259] |
| RTX 3080 Ti | L | 1 | 1024 | 4423.59 / 4716.33 | 132.14 / 134.00 | 1.06618 [1.06474, 1.06762] | 1.01405 [1.01123, 1.01689] | 1.02652 [1.02447, 1.02858] |
| RTX 3080 Ti | N | 1 | 1024 | 5348.57 / 5925.00 | 183.78 / 202.05 | 1.10777 [1.10178, 1.11379] | 1.09942 [1.09605, 1.10279] | 1.10202 [1.09779, 1.10627] |
| RTX 3080 Ti | L | 2 | 1024 | 4400.46 / 4687.64 | 218.20 / 244.99 | 1.06526 [1.05986, 1.07069] | 1.12280 [1.10370, 1.14223] | 1.10220 [1.09183, 1.11267] |
| RTX 3080 Ti | L | 4 | 1024 | 4408.07 / 4694.49 | 319.20 / 376.28 | 1.06498 [1.05960, 1.07038] | 1.17884 [1.16266, 1.19524] | 1.12634 [1.11994, 1.13279] |
| RTX 3080 Ti | Q | 1 | 1024 | 20984.87 / 20940.14 | 285.24 / 284.98 | 0.99787 [0.99058, 1.00521] | 0.99910 [0.98966, 1.00864] | 0.99984 [0.99186, 1.00788] |
| RTX 3080 Ti | Q | 1 | 4096 | 19052.70 / 19039.54 | 252.46 / 251.37 | 0.99931 [0.99580, 1.00283] | 0.99567 [0.98619, 1.00525] | 0.99686 [0.99001, 1.00376] |
| RTX 3080 Ti | G | 1 | 1024 | 23808.46 / 23760.49 | 236.48 / 237.47 | 0.99799 [0.99148, 1.00454] | 1.00417 [0.99932, 1.00905] | 1.00311 [0.99861, 1.00763] |
| RTX 3080 Ti | G | 1 | 4096 | 29262.33 / 29254.59 | 232.82 / 232.86 | 0.99974 [0.99667, 1.00281] | 1.00019 [0.99758, 1.00282] | 1.00005 [0.99754, 1.00257] |
