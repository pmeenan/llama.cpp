# Vector attention, patch 0025

Measured 2026-12-15 on GB10 (spark for speed and indirect KV tests, spark-b for other functional tests) and RTX 3080 Ti. Upstream `a10292098` and previous fork `cf7eb9d5e` have identical build inputs. The candidate is `116e95386`. Source is llmp `02315a7c5dabfb58d5e14034b24ae576c97101c3`, `third_party/patches/ggml/0025-llmp-fattn-vec-skip-hidden.patch` (ggml MIT and owner's code ported under MIT, D-006). The owner's `baca55148` uses the portable warp vote. The fork adds mask reuse.

## Model results

Use the [baseline builds, files, corpus and speed harness](measurements.md). Run `bench.py` with `--before "$upstream" --gate`. The target was Gemma 4 E2B IT Q4_K_M decode on GB10 with `--kv q8_0 --swa-full --depth 8192 --gen 129 --target tg8192`. Full sliding-window storage exposes hidden keys beyond the window. Use the same settings without the target flag for the Qwen3-1.7B Q8_0 dense control. Also run both models with default options. All rows passed after four ABBA blocks. Each pair is upstream / fork in tokens/s.

| GPU | Model, KV | pp8192 | tg8192 | Decode change, 95% interval | Wall change |
| --- | --- | ---: | ---: | ---: | ---: |
| GB10 | Gemma 4, Q8_0 | 20613 / 20621 | 91.54 / 99.61 | +8.82% [+8.45, +9.18] | +6.73% |
| RTX | Gemma 4, Q8_0 | 22192 / 22231 | 187.67 / 208.46 | +11.08% [+10.79, +11.36] | +6.97% |
| GB10 | Qwen3, Q8_0 | 10785 / 10772 | 87.42 / 88.39 | +1.11% [+0.77, +1.45] | +0.67% |
| RTX | Qwen3, Q8_0 | 15534 / 15529 | 230.20 / 229.13 | -0.46% [-1.21, +0.29] | -0.27% |

| GPU | Model, KV | pp1024 | tg1024 | pp4096 | tg4096 |
| --- | --- | ---: | ---: | ---: | ---: |
| GB10 | Gemma 4, F16 | 19903 / 19850 | 111.04 / 111.06 | 24768 / 24606 | 107.81 / 107.91 |
| RTX | Gemma 4, F16 | 23677 / 23624 | 236.64 / 235.76 | 29259 / 29072 | 231.57 / 231.48 |
| GB10 | Qwen3, F16 | 14225 / 14258 | 108.06 / 109.22 | 13754 / 13777 | 93.15 / 93.64 |
| RTX | Qwen3, F16 | 20738 / 20769 | 286.87 / 285.68 | 19038 / 19000 | 253.37 / 253.37 |

The lowest confidence limit across prompt, decode and wall throughput was 0.98245 on GB10 and 0.98533 on RTX. In separate Nsight Systems traces of the target with CUDA graph nodes enabled, subtract the vector kernel time for one output token from that for 33 and divide by 32. The sum of `flash_attn_ext_vec` times fell from 1.221 to 0.310 ms/token on GB10 and 0.819 to 0.297 on RTX. This includes overlapping kernels.

## Concurrent decode

After the change landed, we ran the [direct decode sweep](measurements.md#decode-concurrency) on both GPUs with `--before "$upstream" --kv q8_0 --swa-full --depth 8192 --gen 128`. These rates exclude HTTP, sampling and prompt processing. All comparisons passed after four ABBA blocks. Each pair is upstream / fork in tokens/s.

| GPU | Model | Active sequences | Aggregate | Per sequence | Change |
| --- | --- | ---: | ---: | ---: | ---: |
| GB10 | Gemma 4 | 1 | 94.90 / 103.78 | 94.90 / 103.78 | +9.36% |
| GB10 | Gemma 4 | 2 | 149.28 / 172.77 | 74.64 / 86.38 | +15.74% |
| GB10 | Gemma 4 | 4 | 213.79 / 264.30 | 53.45 / 66.08 | +23.63% |
| RTX | Gemma 4 | 1 | 199.21 / 223.70 | 199.21 / 223.70 | +12.29% |
| RTX | Gemma 4 | 2 | 313.19 / 384.57 | 156.59 / 192.28 | +22.79% |
| RTX | Gemma 4 | 4 | 395.43 / 520.49 | 98.86 / 130.12 | +31.62% |
| GB10 | Qwen3 | 1 | 90.03 / 90.84 | 90.03 / 90.84 | +0.90% |
| GB10 | Qwen3 | 2 | 140.50 / 142.75 | 70.25 / 71.37 | +1.60% |
| GB10 | Qwen3 | 4 | 203.60 / 208.92 | 50.90 / 52.23 | +2.61% |
| RTX | Qwen3 | 1 | 240.61 / 240.30 | 240.61 / 240.30 | -0.13% |
| RTX | Qwen3 | 2 | 372.36 / 384.23 | 186.18 / 192.11 | +3.19% |
| RTX | Qwen3 | 4 | 501.61 / 518.78 | 125.40 / 129.69 | +3.42% |

Repeat the Gemma server command with `--slots 2` and `--slots 4`, omitting the gain target. Each group of requests generates 129 tokens per request. Estimate decode from the difference in wall times between the full group and a separate one-token group. Wall throughput includes prefill.

| GPU | Requests | Aggregate pp | Aggregate tg | Decode change | Wall change |
| --- | ---: | ---: | ---: | ---: | ---: |
| GB10 | 2 | 20490 / 20320 | 137.08 / 157.69 | +15.03% | +9.77% |
| GB10 | 4 | 20546 / 20544 | 185.36 / 225.14 | +21.46% | +12.61% |
| RTX | 2 | 20428 / 20413 | 246.17 / 290.41 | +17.97% | +9.37% |
| RTX | 4 | 20250 / 20305 | 294.62 / 350.61 | +19.00% | +9.16% |

## Mask reuse

A direct port of the warp vote improved GB10 target decode by 8.95%. It reread the same mask for each dot product. After twelve blocks on RTX the fully visible op controls remained inconclusive at 0.98028x [0.97891, 0.98165] and 0.97946x [0.97856, 0.98035] against upstream. Each lane now applies the mask it already loaded to the score it keeps. A warp maximum replaces the group maximum and subsequent inter-group reduction.

Use the candidate test executable with each build's libraries selected via `LD_LIBRARY_PATH`. Run `test-backend-ops perf -b CUDA0 -o FLASH_ATTN_EXT -p 'type_K=q8_0,.*n_swa='` in ABBA order, taking reciprocal microseconds for the [speed gates](measurements.md#verdict). Both 512-key windows were op targets. The first pair in each row compares upstream / fork. The second pair is a separate direct comparison of skip only / skip with reuse on the same llama.cpp base. Each comparison used four blocks. Times are geometric means in microseconds.

| GPU | Keys | Visible | Upstream / fork | Skip only / reuse | Reuse throughput change |
| --- | ---: | ---: | ---: | ---: | ---: |
| GB10 | 2560 | 512 | 34.69 / 10.04 | 10.21 / 10.06 | +1.5% |
| GB10 | 2560 | all | 35.11 / 33.25 | 35.42 / 33.22 | +6.6% |
| GB10 | 16384 | 512 | 272.03 / 19.09 | 19.42 / 19.10 | +1.6% |
| GB10 | 16384 | all | 272.52 / 264.19 | 278.07 / 264.11 | +5.3% |
| RTX | 2560 | 512 | 33.47 / 14.79 | 14.81 / 14.87 | -0.4% |
| RTX | 2560 | all | 33.59 / 32.67 | 34.51 / 32.86 | +5.0% |
| RTX | 16384 | 512 | 181.30 / 20.69 | 20.75 / 20.79 | -0.2% |
| RTX | 16384 | all | 182.11 / 174.22 | 186.79 / 175.07 | +6.7% |

## Quality and checks

Run [quality.py](../../scripts/fast/quality.py) with `--attention --decode` on both models, first with F16 KV and then with `--kv q8_0 --swa-full`. All 32 comparisons matched upstream's printed perplexity to four decimals. In particular, the 8192-token chunk with microbatch 1 on the Gemma Q8_0 target measured 233.5250 on GB10 and 233.9254 on RTX for both builds. These numbers are for the fixed technical corpus.

The following passed on GB10, RTX 3080 Ti and RTX 4080 SUPER. The second filter covers indexed bias and indirect KV reads. It counts only supported cases, excluding five indexed-bias shapes with head size 72 or 256. The eight new Q8_0 KV cases exercise rotated, empty, partial, disjoint and fully visible masks. A two-query case places the only visible key for each query in a different warp.

```sh
test-backend-ops test -b CUDA0 -o FLASH_ATTN_EXT -p 'n_swa=|hsk=(64|128|256),.*kv=1024,nb=[12],|mask_padded=1|mask_heads=[2345]|signed_values=1' # 200 cases
test-backend-ops test -b CUDA0 -o FLASH_ATTN_EXT -p 'n_bins=|n_slices=' # 192 cases
test-llama-archs -a '^(qwen3|gemma4)$' -s 17 -b CUDA0 # 3 cases
ctest --test-dir build -R '^(test-kv-cache|test-fp8-kv)$' # 3 cases
```

## Cross-engine checks

Repeat the model commands with `--runtime "$runtime" --artifact "$artifact"` in place of the before, gate and target options. llmp refused the Gemma 4 Q8_0 KV configuration on both hosts during validation of the shared KV layers. No speed ratio is available there. These are separate wall-based estimates in tokens/s, llmp / fork, four blocks per pair. F16 Gemma and dense Q8_0 Qwen are controls. The remaining decode gaps count toward phase close.

| GPU | Model, KV | Depth | Prefill | Decode |
| --- | --- | ---: | ---: | ---: |
| GB10 | Qwen3, Q8_0 | 8192 | 9045 / 10722 | 91.60 / 88.46 |
| RTX | Qwen3, Q8_0 | 8192 | 13999 / 15415 | 233.37 / 229.42 |
| GB10 | Gemma 4, F16 | 1024 | 17394 / 19126 | 129.43 / 110.60 |
| RTX | Gemma 4, F16 | 1024 | 18680 / 23031 | 267.72 / 236.58 |
| GB10 | Gemma 4, F16 | 4096 | 26258 / 24134 | 125.83 / 107.52 |
| RTX | Gemma 4, F16 | 4096 | 28083 / 28860 | 254.28 / 230.75 |
