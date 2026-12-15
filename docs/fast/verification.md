# 0027 MMVQ row invariance and speculative verification, 2026-12-15

**Keep the existing dispatch.** Five dense projections became bitwise stable through eight rows on both GPUs, but speculative Qwen3 still diverged from greedy decoding. GB10 Qwen3 exceeded the NLL bound (+0.0062600 nats/token). RTX 3080 Ti Gemma decode slowed by 8.64% at width 8 on a synthetic copy task.

The source is llmp `02315a7c5`, ggml `90cbf22e`, `third_party/patches/ggml/0027-llmp-mmvq-gb10-invariance.patch` (ggml MIT, owner's contributions under MIT on port per D-006). The separate dense chunking caller is in `src/kernels/ggml/mul_mat_q.cu`.
Timing and row comparisons use A = `s25b` (upstream `a10292098` plus 0025, matching fork `116e95386`) and B = A plus `verify-study/align-guarded.patch` (`verify`). Only the quality test uses unmodified upstream as reference.
B fixes the dense reduction at four warps for Q4_K, Q5_K, Q6_K and Q8_0 on the generic NVIDIA and GB10 tables. It bypasses few-row MMQ for eligible products through eight rows and sends eligible single-token experts, including MXFP4, through the per-token kernel. This tests part of llmp's strategy.

## Arithmetic and quality

`probe27.sh` runs `verify-study/rows-all.cpp` with real layer-0 GGUF weights and synthetic FP32 activations (seed 1337). Each output float is compared bitwise with the corresponding token run alone in that build. Widths were 1-9, 16, 17, 24, 25, 31 and 32.
Q = Qwen3-1.7B Q8_0, G = Gemma 4 E2B IT Q4_K_M. The table shows the first width with any mismatch and counts across all tokens at width 8.

| Weight | RTX first A / B | GB10 first A / B | RTX differing floats A / B | GB10 differing floats A / B |
| --- | --- | --- | --- | --- |
| Q attn_q Q8_0 | 5 / 9 | 2 / 9 | 16381 / 0 | 16383 / 0 |
| Q ffn_down Q8_0 | 5 / 9 | 2 / 9 | 16381 / 0 | 16379 / 0 |
| G attn_q Q4_K | 5 / 9 | 5 / 9 | 9601 / 0 | 9601 / 0 |
| G ffn_gate Q4_K | 5 / 9 | 5 / 9 | 28438 / 0 | 28438 / 0 |
| G ffn_down Q6_K | 4 / 9 | 2 / 9 | 12287 / 0 | 12287 / 0 |
| Qwen3-8B attn_q Q4_0 control | 5 / 5 | 2 / 2 | 24704 / 24704 | 25366 / 25366 |

All five targeted products differed again at every sampled width above 8. The separate RTX-only `wide-guarded.patch` row probe chunked eligible K-quants into groups of up to eight and eliminated those differences on G. Q8_0 still diverged at 9. No server timing here used that variant.
The probe yielded no usable measurements for Qwen3-8B down or Qwen4 experts. RTX passed 52 filtered MUL_MAT and MUL_MAT_ID cases. Against double-precision dots on 64 sampled output rows per token, GB10 width-8 normalized RMS error rose from 0.00527378 to 0.00527475 for Q attn_q and fell from 0.00586368 to 0.00586227 for G ffn_down.

`quality.py --decode` used the M3 corpus, flash attention and F16 KV. Four 512-token chunks at microbatch 512 matched upstream to four PPL decimals for both models on both GPUs. At microbatch 1 on one 512-token chunk RTX also matched.
GB10 Q single-row PPL rose from 15.1919 to 15.2873 (+0.0062600 nats/token, limit +0.001). G fell from 67.3266 to 66.9809 (-0.0051479). Each case must pass independently.

## Single-slot server

Four warmed ABBA blocks per width used 1024 input tokens, 129 greedy output tokens, seed 42, ignored EOS, no prompt cache, flash attention, F16 KV and batch/microbatch 2048/512. W is one sampled token plus the maximum draft length. W1 disables speculation. A separate verbose Q block reused the first two prompts and confirmed draft lengths up to 1, 3 and 7, including shorter drafts at W4 and W8.
Each arm saw eight distinct but closely related prompts per width, two per block. For k = 0..7 the first token is 2000+k. Q uses overlapping 1023-token M3 windows starting at offset 7k and `draft-simple` with unsloth Qwen3-0.6B Q8_0 at `50968a44`. G uses the first 1023 tokens of 64 repetitions of ` An apple, two pears, three apricots, four pomegranates, five cherries, six oranges, seven limes, eight dates, nine figs, ten walnuts.` followed by a newline in each repetition after each first token and `ngram-simple` with N = min(3,W-1), M = W-1.
Entries are A / B. Decode rates are geometric means of 128 divided by server predicted seconds, including speculation. Brackets give paired 95% intervals for B/A. Matches count exact 129-token outputs out of eight per arm against that arm's W1 on the same prompt. The server check did not compare logits.

| Mode | W | RTX tokens/s | RTX interval | RTX matches | GB10 tokens/s | GB10 interval | GB10 matches |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Q greedy | 1 | 285.35 / 284.78 | [0.991,1.005] | - | 114.71 / 114.72 | [0.994,1.006] | - |
| Q draft | 2 | 204.72 / 204.71 | [0.987,1.013] | 3 / 3 | 106.25 / 103.76 | [0.935,1.020] | 5 / 3 |
| Q draft | 4 | 217.63 / 218.35 | [0.996,1.011] | 3 / 3 | 121.94 / 116.06 | [0.857,1.057] | 5 / 3 |
| Q draft | 8 | 187.05 / 166.87 | [0.704,1.131] | 3 / 3 | 99.38 / 105.56 | [0.903,1.250] | 3 / 5 |
| G greedy | 1 | 238.32 / 237.39 | [0.99183,1.00039] | - | 118.18 / 117.89 | [0.99551,0.99964] | - |
| G ngram | 2 | 332.73 / 334.64 | [0.999,1.012] | 8 / 8 | 168.16 / 172.80 | [1.020,1.035] | 8 / 8 |
| G ngram | 4 | 593.40 / 592.97 | [0.979,1.020] | 8 / 8 | 387.14 / 396.04 | [1.014,1.032] | 8 / 8 |
| G ngram | 8 | 840.24 / 767.65 | [0.891,0.937] | 8 / 8 | 628.57 / 618.36 | [0.975,0.992] | 8 / 8 |
| G ngram | 9 | 954.05 / 963.56 | [0.989,1.032] | 8 / 8 | 653.03 / 659.99 | [0.995,1.027] | 8 / 8 |
| G ngram | 16 | 1379.13 / 1394.00 | [0.997,1.025] | 8 / 8 | 1049.16 / 1042.10 | [0.986,1.001] | 8 / 8 |
| G ngram | 32 | 1720.41 / 1726.80 | [0.966,1.042] | 8 / 8 | 1517.66 / 1546.54 | [1.00044,1.03797] | 8 / 8 |

At Q W8, RTX accepted 779/1679 drafts in A and 758/1813 in B. GB10 accepted 767/1764 and 789/1602. Output and draft work changed, so timing cannot isolate a kernel cost. RTX A and B matched each other on only one W8 output. GB10 A and B already differed on one of two greedy outputs in the verbose run.
G accepted all proposals at W4 and above on the synthetic copy task. RTX G W8 prefill was 23893 / 23585 tokens/s [0.954,1.021], decode 0.91361x [0.89128,0.93650] and total wall throughput 5878 / 5460 [0.905,0.953]. Both decode and wall upper limits miss 0.98. These four-block diagnostics leave some other cells unresolved.

The following table gives all observed decreases in prefill and wall throughput, with paired 95% intervals for B/A. A dash means the point estimate held or improved. Widths with no declines are omitted.

| Mode | W | RTX prefill | RTX wall | GB10 prefill | GB10 wall |
| --- | ---: | --- | --- | --- | --- |
| Q greedy | 1 | - | 0.99957 [0.99289, 1.00629] | - | - |
| Q draft | 2 | - | - | - | 0.97864 [0.93936, 1.01956] |
| Q draft | 4 | - | - | - | 0.95684 [0.86680, 1.05622] |
| Q draft | 8 | - | 0.90347 [0.72767, 1.12175] | - | - |
| G greedy | 1 | - | 0.99659 [0.99185, 1.00135] | - | 0.99763 [0.99549, 0.99978] |
| G ngram | 4 | 0.99974 [0.98689, 1.01277] | 0.99944 [0.98109, 1.01813] | - | - |
| G ngram | 8 | 0.98711 [0.95402, 1.02136] | 0.92890 [0.90497, 0.95346] | - | 0.98790 [0.98139, 0.99447] |
| G ngram | 16 | - | - | 0.99630 [0.97665, 1.01634] | 0.99631 [0.98684, 1.00586] |
| G ngram | 32 | 0.99234 [0.94459, 1.04249] | 0.99971 [0.95900, 1.04215] | - | - |

## Fixed concurrency without speculation

Four ABBA blocks of `llama-batched-bench` used independent synthetic 4096-token prompts and 128 synchronized steps, discarding a warmup C1. Each entry gives aggregate A / B tokens/s and per-sequence A / B in parentheses. C counts active sequences. No simultaneous HTTP requests were measured.

| GPU and model | C1 | C2 | C4 |
| --- | --- | --- | --- |
| RTX Q | 264.83 / 264.95 | 443.39 / 443.20 (221.70 / 221.60) | 639.21 / 639.39 (159.80 / 159.85) |
| RTX G | 252.38 / 252.60 | 465.49 / 466.14 (232.75 / 233.07) | 644.05 / 639.98 (161.01 / 159.99) |
| GB10 Q | 101.67 / 101.69 | 163.27 / 161.29 (81.64 / 80.64) | 245.43 / 241.82 (61.36 / 60.45) |
| GB10 G | 119.98 / 119.81 | 219.43 / 224.93 (109.71 / 112.46) | 391.65 / 399.29 (97.91 / 99.82) |

All fixed-concurrency results cleared the 2% bound. B/A ratios with their paired 95% intervals follow.

| GPU and model | C1 | C2 | C4 |
| --- | --- | --- | --- |
| RTX Q | 1.00043 [0.99872, 1.00215] | 0.99956 [0.99770, 1.00142] | 1.00029 [0.99874, 1.00184] |
| RTX G | 1.00086 [0.99932, 1.00241] | 1.00138 [0.99558, 1.00721] | 0.99368 [0.98949, 0.99789] |
| GB10 Q | 1.00020 [0.99890, 1.00150] | 0.98783 [0.98235, 0.99334] | 0.98526 [0.98172, 0.98880] |
| GB10 G | 0.99856 [0.99674, 1.00038] | 1.02508 [1.02384, 1.02632] | 1.01952 [1.01386, 1.02522] |

RTX G C4 and GB10 Q C2 and C4 showed resolved slowdowns. GB10 G gained 2.51% at C2 and 1.95% at C4. Isolate the K-quant dispatch change before reconsidering those gains.

To reproduce, use fresh outputs and the [CUDA Release builds and measurements](measurements.md) with the [required host reservations](workflow.md#hosts). In the staged `~/fast-p1` setup run `bash probe27.sh ARM BIN q g e` per build, `quality.py --decode` against upstream and `bash verifytiming.sh` for both `spec27.py` cases and `bsweep.sh`. RTX logs are in that directory. GB10 row and quality results are in `results/proof27` and timing in `results/27time`.
