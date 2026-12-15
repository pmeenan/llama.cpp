# Q4_0 vector attention, patch 0024

The original vector kernel quantizes Q to Q8_1 before taking a dot product with Q4_0 keys. Its offset correction subtracts eight times the sum of the original query. That sum can differ from the one implied by the quantized products. Even a key with no nonzero coordinates in common with Q can receive a nonzero score.

The source is llmp `02315a7c5dabfb58d5e14034b24ae576c97101c3`, `third_party/patches/ggml/0024-llmp-fattn-vec-q4-0-signed-dot.patch`. The owner contributions are MIT on port (D-006). The F32 query path and paired key and value unpacking are local alternatives. Upstream is `a10292098`. Initial trials use the CUDA runtime of `f2d44588c`. The models, GPUs and build settings follow [CUDA measurements](measurements.md).

## Correctness and selection

In `test-backend-ops test -b CUDA0 -o FLASH_ATTN_EXT -p 'zero_dot=1'`, Q has a peak in element 0 and small values in elements 2 through 31. All K rows are zero except in element 1. The two groups of equal size have opposite signs there. V is one in the first half and zero elsewhere. The result should be 0.5 in every component. On RTX 3080 Ti the old normalized mean square error was 0.603411 against a limit of 0.0005.

The quality target is at least 25% lower relative RMS error against a double-precision reference for one D128 query at 8192 cells, with [all model quality checks](measurements.md#quality) passing separately. The inputs use eight KV heads, two query heads per KV head and a fully visible mask. Compare eight query heads, using zero-based indices floor(15*i/7) for i from 0 to 7. Scale Q by the F32 value of 1/sqrt(128). Generate standard normal Q, K and V with separate MT19937 seeds 137, 138 and 139. Pack K and V as Q4_0 using `ggml_quantize_chunk`. Decode these same packed bytes for the reference and compute scores, softmax and the weighted sums in double precision. Divide the RMS difference by the RMS reference output.

| GPU | Original | Two-byte unpack, 16 lanes |
| --- | --- | --- |
| GB10 | 0.0131203 | 2.78e-7 |
| RTX 3080 Ti | 0.0131203 | 3.10e-7 |

Test the model with `quality.py --attention --decode --kv q4_0`. These are the 512 and 8192 token single-row differences in mean negative log likelihood from upstream, in nats/token. Negative values favor the trial. Q is Qwen3-1.7B Q8_0 and G is Gemma 4 E2B IT Q4_K_M. Each trial uses the same model as its reference.

| Trial | GPU | Q 512 | Q 8192 | G 512 | G 8192 |
| --- | --- | --- | --- | --- | --- |
| Signed integer | GB10 | +0.02946 | -0.04940 | -0.02385 | -0.01947 |
| Signed integer | RTX 3080 Ti | -0.02720 | -0.01061 | +0.06374 | -0.02730 |
| Direct F32 | GB10 | -0.08903 | -0.04689 | +0.03333 | -0.01993 |
| Direct F32 | RTX 3080 Ti | -0.19198 | -0.01195 | -0.00033 | -0.00816 |
| Paired F32 | GB10 | -0.20749 | -0.03289 | -0.02820 | -0.00243 |
| Paired F32 | RTX 3080 Ti | -0.14105 | -0.02541 | -0.00101 | -0.00240 |

The signed integer correction from 0024 removes the offset mismatch. Its largest increase was 0.06374 on G. A direct F32 dot with the existing V decoder and the original reduction width still exceeded the limit on GB10 G. The paired version keeps F32 queries and uses 16 lanes per score. A lane reads two adjacent bytes and takes the low nibbles together, then the high ones. Their positions are 16 elements apart. It restores the output order when storing the partial V sum. Both inputs to the product then represent the actual stored operands, up to rounding of Q scaling and F32 arithmetic.

The CPU reference and the existing HIP and MUSA paths are unchanged. CUDA still selects the vector kernel only when its original requirements hold and the K/V pair is compiled. Other K types retain the old dot product. Only Q4_0 values paired with Q4_0 keys need the new output order. The existing F16 fallback handles uncompiled pairs.

## Simpler alternatives

Measure with `test-backend-ops perf -b CUDA0 -o FLASH_ATTN_EXT` using one query, Q4_0 keys and values, paired ABBA blocks and the same driver on each side. The following exploratory ratios on RTX 3080 Ti compare to the original vector path. The D128 case has eight KV heads, two queries per KV head and a fully visible 8448-cell cache. D256 has one KV head, eight queries per KV head and 512 visible cells. Each ratio uses three blocks with short kernel runs. The D512 control is outside the vector path.

| Approach | D128 | D256 |
| --- | --- | --- |
| Subtract zero point before the integer dot | 0.967 | 0.897 |
| F32 query, original reduction width | 0.894 | 0.777 |
| Paired keys only, 16 lanes | 1.092 | 1.001 |
| Paired keys and values, 16 lanes | 1.197 | 1.196 |

To convert a nibble starting at bit s, set an F32 exponent of 23 - s, leaving only those four mantissa bits. Subtract 2^(23 - s) + 8. Both terms and their difference are exactly representable. A simpler shift, mask, integer subtraction and cast gave 21.14 versus 19.79 us on the D128 workload and 9.10 versus 8.65 us at D256 on RTX 4080 SUPER. These are operator measurements. End-to-end results and the speed gate are separate.


## Integrated checks

The previous fork is `843f701ca`. The paired path runs with the existing mask reuse, softmax and broadcast changes. RTX here means the RTX 3080 Ti. Both hosts use the same [release settings and models](measurements.md). The op filter includes the regression, Q4_0 keys or values, other cache formats, sinks, windows and indexed bias. The same regression fails against the previous fork. A separate driver with extra padded-query cases on the paired trial also passed 367 checks on RTX. Compute Sanitizer memcheck reported zero errors on a four-case subset covering the zero dot and padded queries at D64, D128 and D256.


Each GPU passed 738/738 CUDA attention tests, 11/11 architecture cases with seed 17 and 3/3 CTest cases for FP8 KV and the KV cache. The test commands use the release build and the following filters.

```sh
test-backend-ops test -b CUDA0 -o FLASH_ATTN_EXT -p 'zero_dot=1|type_K=q4_0,|type_V=q4_0,|hsk=(64|128|256),.*kv=1024,nb=[12],|n_swa=|mask_heads=[2345]|n_bins=|n_slices='
test-llama-archs -a '^(qwen3|gemma4|llama|phi3|qwen35|gemma2|qwen4|deepseek4|metis16|t5)$' -s 17 -b CUDA0
ctest --test-dir build -R '^(test-fp8-kv|test-kv-cache)$' --output-on-failure
```

The normal build instantiates the vector kernel for Q4_0 K and Q4_0 V. On RTX 4080 SUPER, the paired version passed 393/393 attention checks and reproduced the RTX single-row NLL deltas above. A second build with `GGML_CUDA_FA_QUANTS` including Q4_0 K paired with every supported V type passed 360/360 checks filtered by `zero_dot=1|type_K=q4_0,` and 96 extra mixed-cache checks. For each of F16, BF16, F8_E4M3, Q4_0, Q4_1, Q5_0, Q5_1 and Q8_0 V these use D64/128/256, 1280 cells, two KV heads and one or two query rows. Test two queries per KV head, then four with sinks, views and four floats of head padding.

The integrated Q4_0 one-row deltas matched the paired trial above. Perplexity fell in all eight cases. Prefill at both depths matched upstream to four decimals. An extra RTX check with two-row batches on four 512-token chunks also matched (Q 36.4068, G 130.1394). The F16 controls matched at both depths with both batch sizes. The quality measurements are specific to these weights and this corpus.

A separate Qwen3 trace at 8192 tokens with Q4_0 KV and `--gen 33` shows `flash_attn_ext_vec` taking 1.604 ms per decode step on GB10 and 0.751 ms on RTX. Prefill uses the F16 attention kernel after conversion in this run.

## Server measurements

Run [bench.py](../../scripts/fast/bench.py) with `--depth 8192 --gen 129 --kv q4_0 --before PREVIOUS --upstream UPSTREAM --gate`. Repeat Q with `--slots 2` and `--slots 4`. One slot uses the normal request sequence. The other rows run simultaneous requests. Rates are reference / candidate. Ratios are candidate over reference with paired 95% intervals. The wall rate includes prompt and generation. The two references use separate interleaved runs.

| GPU | Model | Reference | Slots | Depth | Prefill t/s | Decode t/s | Prefill ratio | Decode ratio | Wall ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GB10 | Q | Fork | 1 | 8192 | 11169 / 11229 | 97.03 / 98.04 | 1.00542 [0.99413, 1.01684] | 1.01040 [1.00689, 1.01392] | 1.00876 [1.00350, 1.01405] |
| GB10 | Q | Upstream | 1 | 8192 | 11214 / 11218 | 96.35 / 97.85 | 1.00037 [0.99005, 1.01081] | 1.01556 [1.01060, 1.02055] | 1.01026 [1.00446, 1.01608] |
| GB10 | G | Fork | 1 | 8192 | 22632 / 22738 | 101.63 / 101.67 | 1.00470 [0.99721, 1.01225] | 1.00039 [0.99707, 1.00372] | 1.00134 [0.99868, 1.00401] |
| GB10 | G | Upstream | 1 | 8192 | 22654 / 22867 | 100.48 / 101.61 | 1.00942 [1.00083, 1.01809] | 1.01116 [1.00411, 1.01825] | 1.01075 [1.00449, 1.01704] |
| GB10 | Q | Fork | 2 | 8192 | 11158 / 11163 | 152.51 / 153.25 | 1.00047 [0.99573, 1.00524] | 1.00482 [1.00104, 1.00863] | 1.00279 [1.00151, 1.00407] |
| GB10 | Q | Upstream | 2 | 8192 | 11163 / 11149 | 150.60 / 153.75 | 0.99871 [0.98862, 1.00891] | 1.02087 [1.01558, 1.02618] | 1.01048 [1.00326, 1.01776] |
| GB10 | Q | Fork | 4 | 8192 | 11156 / 11214 | 219.64 / 220.26 | 1.00512 [1.00270, 1.00756] | 1.00283 [1.00144, 1.00421] | 1.00410 [1.00221, 1.00600] |
| GB10 | Q | Upstream | 4 | 8192 | 11197 / 11121 | 215.24 / 220.15 | 0.99322 [0.98474, 1.00177] | 1.02282 [1.01497, 1.03073] | 1.00627 [1.00036, 1.01222] |
| RTX | Q | Fork | 1 | 8192 | 15723 / 15719 | 231.09 / 240.71 | 0.99978 [0.99866, 1.00090] | 1.04163 [1.03806, 1.04522] | 1.02080 [1.01852, 1.02307] |
| RTX | Q | Upstream | 1 | 8192 | 15697 / 15685 | 231.07 / 240.85 | 0.99920 [0.99620, 1.00222] | 1.04231 [1.03732, 1.04733] | 1.02096 [1.01732, 1.02462] |
| RTX | G | Fork | 1 | 8192 | 24540 / 24518 | 208.48 / 211.22 | 0.99912 [0.99446, 1.00380] | 1.01311 [1.00962, 1.01662] | 1.00812 [1.00468, 1.01158] |
| RTX | G | Upstream | 1 | 8192 | 24535 / 24562 | 206.10 / 211.29 | 1.00106 [0.99756, 1.00458] | 1.02517 [1.01275, 1.03774] | 1.01663 [1.00902, 1.02429] |
| RTX | Q | Fork | 2 | 8192 | 15615 / 15607 | 346.44 / 365.38 | 0.99953 [0.99843, 1.00062] | 1.05466 [1.04858, 1.06077] | 1.02159 [1.01946, 1.02373] |
| RTX | Q | Upstream | 2 | 8192 | 15604 / 15600 | 337.72 / 365.78 | 0.99973 [0.99893, 1.00052] | 1.08308 [1.07540, 1.09082] | 1.03306 [1.02952, 1.03662] |
| RTX | Q | Fork | 4 | 8192 | 15580 / 15592 | 435.52 / 469.86 | 1.00078 [0.99962, 1.00195] | 1.07886 [1.06946, 1.08834] | 1.02745 [1.02407, 1.03084] |
| RTX | Q | Upstream | 4 | 8192 | 15574 / 15576 | 423.76 / 469.69 | 1.00013 [0.99881, 1.00145] | 1.10840 [1.10084, 1.11601] | 1.03709 [1.03429, 1.03988] |

## Fixed concurrency

Run [batched.py](../../scripts/fast/batched.py) with `--depth 8192 --kv q4_0` and 128 generated tokens per sequence against each reference. These calls keep one, two or four sequences active together. Generation rates are reference / candidate.

| GPU | Model | Reference | C | Total t/s | Per sequence | Decode ratio |
| --- | --- | --- | --- | --- | --- | --- |
| GB10 | Q | Fork | 1 | 99.18 / 99.74 | 99.18 / 99.74 | 1.00565 [0.99654, 1.01484] |
| GB10 | Q | Fork | 2 | 165.48 / 166.22 | 82.74 / 83.11 | 1.00444 [0.99000, 1.01909] |
| GB10 | Q | Fork | 4 | 258.16 / 257.55 | 64.54 / 64.39 | 0.99764 [0.98898, 1.00638] |
| GB10 | G | Fork | 1 | 105.70 / 106.68 | 105.70 / 106.68 | 1.00932 [1.00870, 1.00993] |
| GB10 | G | Fork | 2 | 179.16 / 180.63 | 89.58 / 90.32 | 1.00824 [1.00614, 1.01034] |
| GB10 | G | Fork | 4 | 282.73 / 284.21 | 70.68 / 71.05 | 1.00525 [1.00129, 1.00922] |
| GB10 | Q | Upstream | 1 | 98.92 / 100.57 | 98.92 / 100.57 | 1.01664 [1.01437, 1.01892] |
| GB10 | Q | Upstream | 2 | 164.40 / 167.15 | 82.20 / 83.57 | 1.01675 [1.01446, 1.01905] |
| GB10 | Q | Upstream | 4 | 255.04 / 258.86 | 63.76 / 64.72 | 1.01499 [1.01244, 1.01754] |
| GB10 | G | Upstream | 1 | 105.51 / 106.59 | 105.51 / 106.59 | 1.01026 [1.00487, 1.01568] |
| GB10 | G | Upstream | 2 | 178.63 / 180.77 | 89.32 / 90.39 | 1.01198 [1.01014, 1.01382] |
| GB10 | G | Upstream | 4 | 279.50 / 284.48 | 69.88 / 71.12 | 1.01780 [1.01614, 1.01946] |
| RTX | Q | Fork | 1 | 242.28 / 252.50 | 242.28 / 252.50 | 1.04220 [1.04046, 1.04394] |
| RTX | Q | Fork | 2 | 389.39 / 412.45 | 194.69 / 206.23 | 1.05924 [1.05648, 1.06201] |
| RTX | Q | Fork | 4 | 529.51 / 578.38 | 132.38 / 144.60 | 1.09229 [1.09074, 1.09385] |
| RTX | G | Fork | 1 | 222.48 / 225.76 | 222.48 / 225.76 | 1.01471 [1.01296, 1.01646] |
| RTX | G | Fork | 2 | 388.30 / 393.40 | 194.15 / 196.70 | 1.01311 [1.00975, 1.01649] |
| RTX | G | Fork | 4 | 529.48 / 537.50 | 132.37 / 134.37 | 1.01514 [1.00943, 1.02088] |
| RTX | Q | Upstream | 1 | 241.38 / 252.10 | 241.38 / 252.10 | 1.04440 [1.04394, 1.04486] |
| RTX | Q | Upstream | 2 | 378.01 / 411.82 | 189.01 / 205.91 | 1.08944 [1.08751, 1.09138] |
| RTX | Q | Upstream | 4 | 512.43 / 577.33 | 128.11 / 144.33 | 1.12667 [1.12440, 1.12894] |
| RTX | G | Upstream | 1 | 221.31 / 225.47 | 221.31 / 225.47 | 1.01879 [1.01233, 1.02530] |
| RTX | G | Upstream | 2 | 384.99 / 393.58 | 192.49 / 196.79 | 1.02233 [1.02179, 1.02287] |
| RTX | G | Upstream | 4 | 524.99 / 537.74 | 131.25 / 134.44 | 1.02428 [1.02114, 1.02744] |

## Controls

The standard [two-depth control](measurements.md#speed) uses F16 KV with one server slot and the previous fork as reference. Run `bench.py --before PREVIOUS --gate`.

| GPU | Model | Depth | Prefill ratio | Decode ratio | Wall ratio |
| --- | --- | --- | --- | --- | --- |
| GB10 | Q | 1024 | 0.99981 [0.99397, 1.00568] | 1.00009 [0.99837, 1.00181] | 1.00032 [0.99839, 1.00225] |
| GB10 | Q | 4096 | 0.99829 [0.99301, 1.00361] | 0.99802 [0.99609, 0.99995] | 0.99799 [0.99599, 0.99999] |
| GB10 | G | 1024 | 1.00649 [0.98782, 1.02552] | 1.00028 [0.99410, 1.00649] | 1.00048 [0.99431, 1.00669] |
| GB10 | G | 4096 | 0.99876 [0.99210, 1.00546] | 0.99863 [0.99154, 1.00578] | 0.99854 [0.99258, 1.00454] |
| RTX | Q | 1024 | 1.00074 [0.99472, 1.00680] | 0.99853 [0.99575, 1.00132] | 0.99892 [0.99585, 1.00199] |
| RTX | Q | 4096 | 0.99869 [0.99679, 1.00059] | 1.00232 [0.99396, 1.01074] | 1.00094 [0.99517, 1.00674] |
| RTX | G | 1024 | 1.00028 [0.99614, 1.00443] | 0.99973 [0.99659, 1.00287] | 1.00043 [0.99727, 1.00360] |
| RTX | G | 4096 | 0.99897 [0.99444, 1.00352] | 0.99337 [0.98686, 0.99992] | 0.99481 [0.98910, 1.00054] |

All 96 throughput comparisons cleared the 2% bound. Three F16 measurements had upper limits below unity. GB10 Qwen3 decode and wall throughput at 4096 fell 0.198% and 0.201%. RTX Gemma 4 decode at 4096 fell 0.663%. These configurations do not select the Q4_0 branch. The owner approved these costs under D-019 on 2026-12-15.

The quality target and the Q4_0 speed measurements favor the paired F32 version over the original path. [Try it in llmp](port-ledger.md#backport-candidates-for-llmp) alongside its signed integer correction.
