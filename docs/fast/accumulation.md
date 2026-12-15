# Long-context attention, patches 0022 and 0030

Keep the existing attention kernel. Widening the MMA P.V accumulator reduced arithmetic error against a double-precision reference. Model NLL still exceeded the [quality bound](measurements.md#quality) on both GPUs. A smaller change to the number of partial sums also missed that bound on the RTX. This rules out both changes on quality alone.

Measured 2026-12-15. Upstream is `a10292098`. The comparison fork has the code of `116e95386` (`f2d44588c` only adds measurements). Source at llmp `02315a7c5dabfb58d5e14034b24ae576c97101c3` under `third_party/patches/ggml/` is `0022-llmp-fattn-f32-vkq.patch` and `0030-llmp-fattn-process-tile-sync.patch` (ggml MIT and owner's code under MIT per D-006). Experiments used GB10 (spark-b for the F32 trial, spark for the smaller trial) and RTX 3080 Ti.

## Arithmetic

The F32 trial kept F16 K, V and attention probabilities, widened the accumulator, rescaling, sink handling and shared partials in `fattn-mma-f16.cuh` and included the matching synchronization. It retained the fork's KV loads. At head size 512 with eight columns, warps split the value channels and exchanged probabilities. The alternative retained F16 products and requested more uniform Stream-K partitions, aiming for at most 8192 keys per partial. It used the existing F32 combination and left the schedule alone for scanned masks, sparse or indirect KV, incompatible sink layouts and more than 128 MiB of fixup storage.

The four examples below use `ggml_flash_attn_ext` on CUDA0 with scale `1/sqrt(D)`, no ALiBi and no softcap.

- Generate F32 Q and F16 K and V in head-major order within each token, then permute axes 1 and 2. Use standard normal floats from libstdc++ `mt19937` seeded with S for Q, S+1 for K and S+2 for V. Use the actual rounded inputs for the reference. For coherent V, draw a fixed per-channel offset after Q and add it before rounding V. Use the last query rows of a causal mask.
- Compare eight evenly spaced output rows including both ends. Compute their dot products, max-subtracted softmax and weighted sums independently in double precision. Include a sink with score `log(KV) + (head % 5) - 2` for the coherent cases in the table. Divide RMS error by RMS reference magnitude.
- The full set includes D576 with V sharing the first 512 K channels, D128 with Q scaled by four and single-query cases with full masks. Across 23 probes on each GPU (D64 through D576, 4096 to 131072 keys), F32 reduced normalized error by at least a quarter in 21 and the partition alternative did so in 14. All outputs were finite. Selected results below use 512 query tokens. Each cell gives original / F32 / more partitions.

| D | Keys | KV heads | GQA | Values | S | GB10 | RTX |
| ---: | ---: | ---: | ---: | --- | ---: | --- | --- |
| 128 | 65536 | 4 | 2 | random | 137 | 0.007428 / 0.000435 / 0.003286 | 0.007785 / 0.000434 / 0.004637 |
| 128 | 65536 | 1 | 8 | coherent | 383 | 0.01694 / 0.000225 / 0.000988 | 0.04351 / 0.000271 / 0.002089 |
| 512 | 65536 | 1 | 8 | coherent | 383 | 0.01507 / 0.000293 / 0.000480 | 0.1120 / 0.000700 / 0.000678 |
| 512 | 131072 | 1 | 8 | random | 137 | 0.008171 / 0.000416 / 0.008171 | 0.01320 / 0.000461 / 0.01320 |

The local experiments in `~/fast-p1` use `accum.diff` for F32, `split-study/split-unscanned.diff` for more partitions and `accum-oracle.cpp` with `oracle-cases.sh` for the reference checks.

## Model results

Use [the small matrix weights and corpus](measurements.md#speed), F16 KV and `quality.py --attention`. For 65536 tokens use `llama-perplexity -m "$gemma" -f "$corpus" --device CUDA0 -ngl all -fa on --fit off -ctk f16 -ctv f16 -c 65536 -b 512 -ub 512 --chunks 1`. Each entry is the change in mean NLL from upstream in nats per token. Values above +0.001 fail. A single long chunk can reject a candidate under this gate. More data would be needed to establish a general effect on model quality.

| Trial | Model | Tokens | GB10 | RTX |
| --- | --- | ---: | ---: | ---: |
| F32 | Qwen3-1.7B Q8_0 | 512 | -0.000598 | +0.002248 |
| F32 | Qwen3-1.7B Q8_0 | 8192 | +0.002690 | -0.000280 |
| F32 | Gemma 4 E2B IT Q4_K_M | 512 | +0.005043 | -0.003637 |
| F32 | Gemma 4 E2B IT Q4_K_M | 8192 | -0.003824 | -0.002937 |
| F32 | Gemma 4 E2B IT Q4_K_M | 65536 | +0.002038 | +0.006893 |
| More partitions | Gemma 4 E2B IT Q4_K_M | 65536 | +0.000355 | +0.005499 |

The 65536-token perplexities were 107.2045 / 107.4232 / 107.2426 on GB10 and 106.7020 / 107.4400 / 107.2904 on RTX, in upstream / F32 / more partitions order.

For F32, use `bench.py --before "$before" --gate` with the small matrix and an extra Gemma 4 run with `--depth 16384 --gen 65`. These are **incremental** C1 measurements against the previous fork. The columns give candidate/previous throughput ratios and paired 95% intervals. Qwen3 prefill at 4096 fell from 19003 to 18251 tokens/s on RTX. Gemma 4 prefill at 16384 fell from 25816 to 24767 on RTX and from 21967 to 21815 on GB10. Both RTX results failed the speed bound. The standard RTX Gemma run remained inconclusive after 12 blocks. The smaller trial stopped at quality.

| GPU | Model | Tokens | Prefill | Decode | Wall |
| --- | --- | ---: | --- | --- | --- |
| GB10 | Qwen3 | 1024 | 0.99696 [0.98476, 1.00931] | 1.00022 [0.98691, 1.01372] | 1.00005 [0.98707, 1.01320] |
| GB10 | Qwen3 | 4096 | 0.99754 [0.99237, 1.00274] | 0.99773 [0.99371, 1.00176] | 0.99765 [0.99342, 1.00190] |
| GB10 | Gemma 4 | 1024 | 1.00056 [0.99523, 1.00591] | 0.99465 [0.99040, 0.99891] | 0.99509 [0.99231, 0.99788] |
| GB10 | Gemma 4 | 4096 | 0.99877 [0.99289, 1.00467] | 0.99694 [0.98819, 1.00576] | 0.99734 [0.98952, 1.00523] |
| GB10 | Gemma 4 | 16384 | 0.99309 [0.98854, 0.99766] | 1.00198 [0.99181, 1.01226] | 0.99723 [0.99276, 1.00171] |
| RTX | Qwen3 | 1024 | 0.98776 [0.98220, 0.99336] | 0.99804 [0.98266, 1.01366] | 0.99665 [0.98231, 1.01120] |
| RTX | Qwen3 | 4096 | 0.96040 [0.95661, 0.96420] | 0.99730 [0.96647, 1.02911] | 0.98396 [0.96350, 1.00485] |
| RTX | Gemma 4 | 1024 | 1.01488 [0.97995, 1.05106] | 1.00983 [0.98543, 1.03484] | 1.01014 [0.98601, 1.03485] |
| RTX | Gemma 4 | 4096 | 0.98922 [0.97257, 1.00614] | 0.99758 [0.98144, 1.01398] | 0.99561 [0.98131, 1.01011] |
| RTX | Gemma 4 | 16384 | 0.95937 [0.95230, 0.96649] | 0.98852 [0.93745, 1.04237] | 0.96993 [0.94864, 0.99169] |

## Shared memory reuse

Patch 0030 adds a barrier after the last output reads before a block starts another Stream-K tile. It belongs with the widened layout. In the unmodified NVIDIA MMA configurations that can omit the barrier, `np == 1`, `nbatch_combine == DKQ/2` and `DKQp == DKQ == DV`. This includes the D256, GQA 6 case from the source patch. The existing final load and next Q store use the same row stride (`DKQ/2 + 4` in half2 units), thread and column mapping. The metadata lives in the padding. The wider partials invalidate that reasoning. Keep the barrier if revisiting F32.

On each GPU, both the original path and the F32 trial with the barrier passed the following check with no reported hazards. This check covers only one layout.

```sh
compute-sanitizer --tool racecheck --racecheck-report analysis test-backend-ops test -b CUDA0 -o FLASH_ATTN_EXT \
    -p 'hsk=256,hsv=256,nh=4,nr23=\[6,1\],kv=512,nb=512,'
```
