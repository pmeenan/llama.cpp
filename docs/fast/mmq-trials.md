# CUDA MMQ scheduling and fusion trials

The early trials use llmp `c80403980`, `third_party/patches/ggml/` and callers in `src/kernels/ggml/mul_mat_q.cu` and `mul_mat_q_glu.cu`. These files match the trial pin `02315a7c5`. The patches against ggml `90cbf22e` credit the ggml authors and llmpalooza contributors under MIT AND Apache-2.0. D-006 covers the owner's contribution.

In the early comparisons, U is unmodified llama.cpp `a10292098`. B is fast `116e95386` with 0025. The trial builds add each row's change to B. Ratios divide trial throughput by the indicated control. Brackets show paired 95% intervals. These early trials use the [pinned models and corpus](measurements.md). Acceptance requires separate runs against the current fork.

Q is Qwen3-1.7B Q8_0, G is Gemma 4 E2B IT Q4_K_M and E is Qwen3-8B Q4_0. D is a four-layer slice of DeepSeek V4 Flash IQ2_XXS. T counts tokens per call and J counts columns per tile.

## Matched RTX 4080 SUPER comparisons

Each row used two forward and reverse sweeps, a single server request, F16 KV, FlashAttention and 17 outputs. The first four rows set batch and microbatch equal to the prompt length. The others used 2048 / 512. Different candidates shared the same prompts within each sweep.

| Change | Model and prompt | Prefill / decode vs B | Prefill / decode vs U |
| --- | --- | --- | --- |
| 0014 dense groups, fallback expected | Q 4096 | 0.99655 / 0.99208 | 1.00479 / 0.99759 |
| 0016 IQ2 whole tiles | D 4096 | 1.02840 / 1.00513 | 1.02810 / 1.00736 |
| 0016 IQ2 whole tiles | D 2560 | 1.02575 / 1.00180 | 1.00957 / 1.00655 |
| 0021 two-block launch bound | D 2560 | 1.00910 / 0.98421 | 0.99319 / 0.98887 |
| 0029 direct Q8_1 output | Q 4096 | 1.02128 / 1.00349 | 1.01098 / 1.00702 |
| 0029 direct Q8_1 output | G 4096 | 1.00681 / 1.02013 | 1.02065 / 0.99662 |
| 0029 GLU during packing | Q 4096 | 1.00829 / 1.01215 | 0.99812 / 1.01572 |
| 0029 GLU during packing | E 4096 | 1.02070 / 0.99545 | 1.02256 / 1.00123 |
| 0029 residual add | Q 4096 | 1.01646 / 1.00500 | 1.00621 / 1.00854 |
| Dense Q4_0 gate/up pair | E 4096 | 1.04071 / 1.00042 | 1.04260 / 1.00623 |
| Pair and direct Q8_1 output | E 4096 | 1.04848 / 0.98675 | 1.05039 / 0.99248 |

The D4096 prefill interval for 0016 was [1.02518, 1.03163] against B and [0.99052, 1.06711] against U. Q4_0 pairing gave [1.01131, 1.07096] against B and [1.00661, 1.07987] against U. Adding direct output to pairing gave 1.00747 [0.99539, 1.01971] prefill and 0.98633 [0.87054, 1.11752] decode. Check the pair independently first.

The scheduling builds matched U on four perplexity chunks each at the listed prompt lengths. The Q and D4096 operator checks passed 6/6 and 7/7 respectively. Slice NLL only checks consistency. Confirm the grids, selected J and launch bound in a trace before attributing the model ratios.

## 0014 and 0016 column groups

Upstream #32921 (`7ec7912a9`) selects JIWZ in `mmq.cuh` for J128 on a native GB10 build when Stream-K has more tiles than blocks and `ids_dst` is null. Fused gate/up exits earlier. The expert path passes a destination ID array. Neither whole-tile grouping nor expert grouping is covered by that dispatch.

- **0014** (`739c0530f`) groups dense column tiles when the packed activation sweep exceeds half of L2. At K6144 and 2048 output rows, Q's T512 down projection supplies four J128 tiles for a 16-tile group on GB10. T4096 spans 27 MiB, above the 12 MiB threshold on GB10 and below 32 MiB on RTX 4080 SUPER. GB10 Q8_0 at T4096 gave 1.15080 [1.08957, 1.21547] vs B at K6144 and 0.98443 at K2048. The narrower whole-tile path lost a K2720 control on RTX 4080 SUPER at 0.99709 [0.99513, 0.99906]. Keep current ordering pending an active GB10 model comparison.
- **0016** (`c207070d6`) groups the expert tile list. At K4096, 2048 rows and 6 of 256 experts, GB10 IQ2_XXS gave 0.97870 on the declared uniform T512 target and 0.95163 on skewed routes. Exploratory T4096 gave 1.43875 and 1.37776. The Qwen4-35B-A3B Q8_0 down projection lost at T508, 513 and 768 with 0.81174, 0.96477 and 0.85050. Skip broad grouping.
- The narrow IQ2 trial assigns one whole tile per block, iterates over rows of one list entry and requires J >= 64 and at least 90% tile efficiency. An earlier four-block D4096 run with 97 outputs gave 1.03750 [1.02349, 1.05171] prefill and 1.00433 decode vs B on RTX 4080 SUPER. An independent T1024, K2048, 768-row control with 8 of 128 experts gave 0.95196 [0.90840, 0.99760]. Resolve that loss before widening. The operator screens used two paired blocks.

## 0021 IQ2_XXS occupancy

The caller in `f41c67482` selects J64 and shares expert mapping and quantization across gate/up. The fork tested individual products using the existing width and a two-block launch bound where the occupancy query permits it. The DeepSeek shape selects J64 from T2049 to T2730. At those endpoints the ratios against B were 0.93873 / 0.93403 on GB10, 1.10103 / 1.10189 on RTX 3080 Ti and 1.08070 / 1.05034 on RTX 4080 SUPER. Holding J64 fixed and changing only the bound at T2560 gave 0.93634 [0.91471, 0.95848] on GB10. Forcing J64 and the bound at T512 gave 0.69174 and 0.69996 on the two RTX GPUs. Keep the current width and launch policy. Measure paired preparation separately from 0016.

## 0029 GLU and residual outputs

The direct path from `e758723b5` packs the fused gate/up result in the Q8_1 layout of its sole down projection reader. A separate variant computes a standalone GLU while packing. Upstream #34122 packs weighted RMSNorm output. A residual add must follow Stream-K fixup for split tiles. Test it independently and pass the add through the down projection if combining these paths.

Earlier four-block server comparisons used 4096 prompt tokens, 2048 / 512 batch sizes, 33 outputs and B as the control. Add used 17 outputs.

| Change | GPU and model | Prefill ratio [95%] | Decode ratio |
| --- | --- | --- | --- |
| Direct output | GB10 Q | 1.07885 [1.07011, 1.08766] | 0.99938 |
| Direct output | GB10 G | 1.03949 [1.02733, 1.05180] | 0.99780 |
| GLU during packing | GB10 Q | 0.99887 [0.99342, 1.00435] | 1.00288 |
| Direct output | RTX 3080 Ti E | 0.99922 [0.99662, 1.00183] | 1.00157 |
| GLU during packing | RTX 3080 Ti E | 1.02052 [1.01840, 1.02264] | 0.99636 |
| GLU during packing | RTX 4080 SUPER E | 1.02427 [1.02142, 1.02712] | 0.99977 |
| Q4_0 pairing | RTX 3080 Ti E | 1.03627 [1.03477, 1.03777] | 1.00187 |
| Q4_0 pairing | RTX 4080 SUPER E | 1.04250 [1.03755, 1.04746] | 0.99852 |
| Residual add | RTX 3080 Ti Q | 1.00833 [1.00584, 1.01083] | 0.99815 |

GB10 baseline traces counted 216 fused outputs packed per Q prompt and 120 per G prompt. RTX 3080 Ti E ran 280 separate gate/up pairs. With dense Q4_0 pairing enabled, direct output reduced the pack count from 1712 to 1432 while MMQ stayed at 1712. Both pairing builds passed 34 graph cases and matched U on four 512-token chunks. Direct output and GLU during packing matched short NLL on GB10 Q/G and RTX 3080 Ti Q/G/E. Add passed 10 focused cases with fusion on and off and 2326 wider cases on both RTX GPUs. The generic fusion test lacks CUDA hooks.

Retest with zero-amplitude groups, down shape checks, layout changes, extra readers and aliasing. The revised writer gave 0.99418 [0.99266, 0.99571] on a T341 Q8_0 control on RTX 3080 Ti. Keep the asynchronous INT8 kernel separate. It raised GB10 Q NLL by +0.0013180 before and after adding direct output.

### Separate packing and residual tests on 3faaf76b9

Take direct Q8_1 output to qualification on Q. Test GLU during packing separately on E. Hold both residual variants. Adding the residual to direct output slowed Q prefill on GB10 by 1.85% [0.96, 2.73]. None of these builds has passed the full gate.

These trials use llmp `c252511d0`, `third_party/patches/ggml/0029-llmp-mmq-add-glu-q8.patch` and `src/kernels/ggml/mul_mat_q.cu`. Both files are unchanged through `1aba1b5df` and credit the ggml authors and llmpalooza contributors under MIT AND Apache-2.0. D-006 covers the owner's contribution. Each trial starts from fast `3faaf76b9` (tb139).

| Trial | Change |
| --- | --- |
| dn251 | The fused gate and up projections write the Q8_1 blocks for the sole down projection directly into the GLU buffer. Use the down product's D4, DS4 or D2S6 layout. |
| dp251 | Compute GLU while packing the separate projection results for the down product. |
| da251 | Add a dense F32 residual once, after fixup when Stream-K splits a tile. |
| dd251 | Combine dn251 and da251. |

#### Native FP4 controls

On GB10 the tests-only build tt251 passed 211/213 cases with fusion on. For MXFP4 down weights the two SwiGLU comparisons to CPU gave NMSE 0.02438 and 0.02288 against a limit of 0.02. CUDA used native FP4 activations and CPU used Q8_0. Both CUDA paths agreed.

The revised tests (`gluref280`) require exact agreement between the fused and materialized CUDA outputs, including zero inputs. They compare the visible GLU and a separate forced-Q8 projection with CPU. The latter has a 0.005 NMSE limit. The native projection still needs a model quality check. The tests use the same five CUDA libraries on GB10 with one relinked test executable.

All five builds passed `GLU_MUL_MAT,MUL_MAT_ADD` with fusion both on and off. Each run passed 218/218 on GB10 and RTX 3080 Ti and 213/213 with the original tests on RTX 4080 SUPER. The GB10 and 3080 Ti traces cover 22 synthetic graphs each. With native MXFP4 on GB10, the direct and GLU packing trials each kept both native packs and the separate Q8 reference pack. With Q8 forced, the direct trial skipped one pack and the other trial evaluated GLU in one pack. These paths also ran with default MXFP4 weights on the 3080 Ti. The residual variants removed one add from the tested chains.

#### Batched throughput

`direct251/run-parent.sh` used `batch75/quick.py` with `llama-batched-bench`, one sequence, 4096 prompt tokens, 17 generated tokens, batch 2048, microbatch 512, F16 KV, FlashAttention, full GPU offload and one CPU thread. Each process ran a warmup and a measured sequence. Each of three blocks ran upstream, tb139 and the four trials in table order, then in reverse. The upstream columns use the archived upstream tools. The logs do not pin those binaries. Each cell gives paired geometric prefill / decode ratios. Intervals use the three block log ratios.

| GPU | Trial | Q / tb139 | G / tb139 | E / tb139 | Q / upstream | G / upstream | E / upstream |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GB10 | dn251 | 1.08327 / 1.00062 | 1.04709 / 0.99599 | 1.00674 / 0.99479 | 1.08440 / 1.02320 | 1.04604 / 1.05907 | 1.00879 / 1.01453 |
| GB10 | dp251 | 1.00321 / 0.99977 | 1.00437 / 0.99866 | 1.04407 / 1.00175 | 1.00426 / 1.02234 | 1.00336 / 1.06191 | 1.04619 / 1.02162 |
| GB10 | da251 | 0.99072 / 1.00300 | 1.00887 / 0.99812 | 1.00540 / 1.00149 | 0.99175 / 1.02563 | 1.00787 / 1.06134 | 1.00745 / 1.02136 |
| GB10 | dd251 | 1.06325 / 1.00150 | 1.02803 / 0.99656 | 1.00558 / 0.99412 | 1.06436 / 1.02410 | 1.02701 / 1.05968 | 1.00762 / 1.01384 |
| RTX 4080 SUPER | dn251 | 1.00333 / 1.00736 | 1.00704 / 1.01185 | 0.99535 / 0.99852 | 0.99998 / 1.01583 | 1.10090 / 1.01181 | 0.99843 / 1.01331 |
| RTX 4080 SUPER | dp251 | 1.00364 / 0.99266 | 0.99225 / 1.00678 | 1.01530 / 0.99983 | 1.00029 / 1.00101 | 1.08474 / 1.00674 | 1.01844 / 1.01464 |
| RTX 4080 SUPER | da251 | 1.00315 / 0.99039 | 0.98874 / 1.00307 | 1.00656 / 0.99843 | 0.99980 / 0.99872 | 1.08089 / 1.00303 | 1.00967 / 1.01321 |
| RTX 4080 SUPER | dd251 | 0.99854 / 0.98084 | 0.98559 / 1.00135 | 1.00156 / 0.99483 | 0.99521 / 0.98909 | 1.07745 / 1.00131 | 1.00466 / 1.00956 |

The declared target was GB10 Q prefill at least 1.01x tb139 with a lower limit above 1. Direct output reached 1.08327 [1.06726, 1.09952] on Q and 1.04709 [1.02182, 1.07298] on G. GLU during packing missed the Q target and gave 1.04407 [1.02418, 1.06435] on E. Residual alone gave 0.99072 [0.97568, 1.00599] on Q. On sm_121a the ordinary Q8_0 J128 Stream-K kernel went from 4/12 to 24/24 bytes of spill stores/loads with residual support. The timing effect of these spills is unknown.

All RTX 4080 SUPER intervals against tb139 include parity. The first upstream G prefill ran at 25563 t/s and the other five at 42896 to 44244 t/s. Keeping all six gives a wide interval for direct output against upstream [0.75044, 1.61502].

All six builds matched upstream Q perplexity at printed precision over four 512-token chunks, 27.6001 on GB10 and 27.6430 on RTX 4080 SUPER. Check G and E quality, real-model dispatch, the 341-token control and unfused paths on the current fork with matched compilers. Run the [per-slice gate](measurements.md#verdict) separately from these screens.
