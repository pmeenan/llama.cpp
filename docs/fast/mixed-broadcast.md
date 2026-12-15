# Mixed F32 and F16 broadcast, patch 0012

The CPU and CUDA implementations of ADD, SUB, MUL and DIV need to read an F16 right operand at its actual width when the left operand and result are F32. Both backends advertised support. CPU lacked that dispatch and CUDA read the multiplier through a float pointer. On a contiguous F16 operand the two-byte stride fails the CUDA stride assertion. Use the existing conversion templates on CPU and CUDA. Reuse the CUDA dispatcher for fused ADD and MUL so chains of broadcasts have the same operand types as single operations.

Source is llmp `02315a7c5dabfb58d5e14034b24ae576c97101c3`, `third_party/patches/ggml/0012-llmp-f32-f16-binbcast.patch` (ggml MIT and owner's contributions under MIT per D-006). The CPU and SYCL changes and reuse of the CUDA dispatcher are local. The previous fork is `cfca98e66` and unmodified llama.cpp is `a10292098`. Measured 2026-12-15 on GB10 (spark) and RTX 3080 Ti (RTX) with the [CUDA builds, source weights and M3 corpus](measurements.md).

## Reproduction

- Run `test-llama-archs -a '^metis16$' -s 17 -b CUDA0`. The generated model has an F16 `stream_embd.weight`, a type its converter can retain. With the original libraries CPU aborts in binary dispatch. With the fixed CPU and original CUDA library, CUDA aborts in `binbcast.cu`. This is an architecture fixture. No trained Metis16 checkpoint was available.
- Start with Qwen3-1.7B Q8_0. In GGUF tensor order copy the metadata and data with the gguf API. Change only `blk.0.ffn_norm.weight` from F32 to F16. All 2048 values round-trip to F32 bit for bit. The F32 control is byte-identical to the original. The F16 file has SHA-256 `28103d8df2c3086f984348e60a7427b4fa88af5f97e2035db5c89f6982b95cf9`. The F32 file has SHA-256 `0becaa825564295d82e9af4d008bca5f8b7f5f73bf1c6a0b58f7c53ef26b47fd`.
- Run `llama-perplexity` on the mixed file with the [quality settings](measurements.md#quality). Unmodified llama.cpp and the previous fork abort in `binbcast.cu`. The F32 file provides a reference with exactly the same numbers for the mixed file. All ordinary controls compare identical files across builds.

On RTX 3080 Ti, Nsight Systems with CUDA graph node tracing counted 39 additional `k_bin_bcast` multiplications with F32 and F16 inputs over the entire trace with one converted vector. Converting all 55 exactly representable attention, FFN and output multipliers gave 2145 such launches. The unmodified file gave zero. F16 multipliers make RMSNorm and MUL run separately. These counts include warmup. A separate trace of the three-operation tests showed both ADD and MUL kernels taking three F16 pointers.

## Checks

```sh
test-backend-ops test -b CUDA0 -o ADD,SUB,MUL,DIV
test-backend-ops test -b CUDA0 -o ADD,SUB,MUL,DIV -p 'type=f32,.*type_b=f16'
test-backend-ops grad -b CPU -o ADD -p 'type=f32,.*type_b=f16'
test-llama-archs -a '^(metis16|t5|qwen3|gemma4|llama|phi3|qwen35|gemma2|qwen4|deepseek4)$' -s 17 -b CUDA0
ctest --test-dir "$build" -R '^(test-fp8-kv|test-kv-cache)$' --output-on-failure
```

The 13 new op cases include contiguous and permuted inputs, a repeated dimension large enough to use the flattened grid, weight buffers and three-operation chains. The CUDA backend has no recording hook for `test-fusion`. The fused cases run through `test-backend-ops`.

On both NVIDIA GPUs, 638/638 forward tests passed, including all 13 mixed cases against the CPU implementation. All 11 architecture tests with seed 17 passed, as did the two cache tests and their CTest fixture. The CPU gradient runner counts skips in its summary. It skipped all mixed ADD cases because they use F16 parameters or do not define gradients. The Metis16 field order in the fixture was cleaned up after the first model runs without changing the generated model, then checked again on RTX.

A separate CPU check compared all four operations on a 34 x 12 x 3 F32 tensor and a 17 x 4 F16 operand, contiguous and transposed. Fill the tensors in logical order with 0.5 + i/256 and 1 + i/16 respectively. All 9792 outputs matched scalar F32 arithmetic within 1e-6.

### SYCL compatibility

SYCL also advertised mixed F32/F16 broadcasts but aborted in `ggml_sycl_op_bin_bcast`. A trial that declined this type combination ran the Metis16 fixture via CPU fallback. The wider suite still aborted on an existing ADD with the operands reversed and F32 output. Instantiate the existing SYCL template for both orders. This lets the same shared tests run on the GPU.

On `plex`, source `/opt/intel/oneapi/setvars.sh` (DPC++ 2026.1.1). Select the Arc Pro B50 with `ONEAPI_DEVICE_SELECTOR=level_zero:0`. Build Release with `-DGGML_SYCL=ON -DGGML_SYCL_F16=ON -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx`. Repeat the forward commands above with `SYCL0` in place of `CUDA0`. All 13 new cases passed, as did 644/644 forward cases overall. The Metis16 fixture passed at seed 17 with normalized mean square error 2.04e-12 against CPU. With the two Qwen3 files below, SYCL perplexity was 27.6460 on each file at microbatch 512 and 15.2732 on each at microbatch 1. The CPU fallback trial gave the same four values.

As a compatibility check on the B50, run `batched.py` with `SYCL0`, depth 512, 32 decode steps and the mixed file on both sides. Compare the temporary fallback with direct SYCL dispatch. Aggregate tokens/s at C1, C2 and C4 were 89.28 / 89.36, 163.60 / 163.78 and 289.02 / 289.46. All three 95% intervals included parity. This check compares two ways of fixing the abort.

## Model quality

Each PPL pair below uses the same weights. For Qwen3 with the converted multiplier, the left value uses F32 storage on unmodified llama.cpp and the right value uses F16 storage on the candidate. The 512-token and 8192-token prefill cells use microbatch 512. The single-token cell uses microbatch 1. The original Qwen3 and Gemma 4 controls matched upstream to four decimals in both 512-token checks on each GPU.

| GPU | 512 prefill | 512 single-token | 8192 prefill |
| --- | --- | --- | --- |
| GB10 | 27.6001 / 27.6001 | 15.1919 / 15.1919 | 36.1622 / 36.1622 |
| RTX | 27.5908 / 27.5908 | 15.2372 / 15.2372 | 36.1192 / 36.1192 |

## Throughput

Use `bench.py --before "$before" --upstream "$upstream" --gate` on the two unchanged [control files](measurements.md#speed). Q is Qwen3-1.7B Q8_0 and G is Gemma 4 E2B IT Q4_K_M. For the converted Qwen3 case (M), use the F32 file in the reference server and the mixed file in the candidate server. Compare against upstream at the two standard depths. In both Python drivers, select the model following `-m` by binary directory and keep the token IDs fixed for each pair. For simultaneous requests add `--depth 4096 --slots 2` or `--depth 4096 --slots 4` and include both comparators. Report the simultaneous request rates separately from the fixed-concurrency test.

### Server

The two rates show reference / candidate totals in tokens/s. The single-request measurements use server timings and the multi-request rows use client wall times. The last three columns are candidate/reference throughput ratios and paired 95% intervals. The primary comparison for the controls is the previous fork. The extra upstream results include all earlier changes.

| GPU | File | Reference | Slots | Depth | Prefill | Decode | Prefill ratio | Decode ratio | Wall ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GB10 | Q | Fork | 1 | 1024 | 14294 / 14196 | 107.56 / 107.39 | 0.99318 [0.99009, 0.99627] | 0.99840 [0.99159, 1.00526] | 0.99806 [0.99193, 1.00422] |
| GB10 | Q | Fork | 1 | 4096 | 13792 / 13748 | 92.29 / 92.32 | 0.99683 [0.99230, 1.00138] | 1.00033 [0.99696, 1.00371] | 0.99982 [0.99705, 1.00260] |
| GB10 | Q | Upstream | 1 | 1024 | 14142 / 14096 | 105.96 / 106.69 | 0.99677 [0.98365, 1.01007] | 1.00695 [1.00152, 1.01241] | 1.00612 [0.99929, 1.01300] |
| GB10 | Q | Upstream | 1 | 4096 | 13657 / 13669 | 91.25 / 91.85 | 1.00090 [0.99508, 1.00675] | 1.00667 [1.00393, 1.00942] | 1.00544 [1.00210, 1.00880] |
| GB10 | G | Fork | 1 | 1024 | 19794 / 19827 | 108.76 / 108.89 | 1.00168 [0.99240, 1.01104] | 1.00114 [0.99198, 1.01039] | 1.00140 [0.99245, 1.01043] |
| GB10 | G | Fork | 1 | 4096 | 24635 / 24583 | 105.93 / 105.74 | 0.99786 [0.98434, 1.01158] | 0.99816 [0.99043, 1.00595] | 0.99799 [0.99132, 1.00470] |
| GB10 | G | Upstream | 1 | 1024 | 19681 / 19737 | 108.58 / 108.61 | 1.00287 [1.00104, 1.00469] | 1.00025 [0.99862, 1.00189] | 1.00081 [0.99931, 1.00231] |
| GB10 | G | Upstream | 1 | 4096 | 24480 / 24548 | 105.33 / 105.60 | 1.00278 [0.99663, 1.00896] | 1.00248 [0.99569, 1.00933] | 1.00252 [0.99670, 1.00838] |
| GB10 | M | Upstream | 1 | 1024 | 14099 / 14041 | 105.37 / 106.39 | 0.99588 [0.98928, 1.00253] | 1.00961 [1.00573, 1.01351] | 1.00821 [1.00488, 1.01155] |
| GB10 | M | Upstream | 1 | 4096 | 13606 / 13618 | 90.98 / 91.55 | 1.00086 [0.99601, 1.00574] | 1.00626 [1.00304, 1.00949] | 1.00507 [1.00199, 1.00816] |
| GB10 | M | Fork | 2 | 4096 | 13412 / 13397 | 139.85 / 140.37 | 0.99885 [0.99272, 1.00503] | 1.00375 [0.99748, 1.01006] | 1.00224 [0.99663, 1.00788] |
| GB10 | M | Upstream | 2 | 4096 | 13370 / 13394 | 140.41 / 140.37 | 1.00181 [0.99729, 1.00636] | 0.99967 [0.99695, 1.00240] | 1.00033 [0.99743, 1.00325] |
| GB10 | M | Fork | 4 | 4096 | 13395 / 13477 | 201.21 / 200.95 | 1.00610 [1.00347, 1.00873] | 0.99875 [0.99395, 1.00357] | 1.00161 [0.99807, 1.00516] |
| GB10 | M | Upstream | 4 | 4096 | 13470 / 13435 | 201.14 / 200.65 | 0.99737 [0.99446, 1.00028] | 0.99754 [0.99297, 1.00213] | 0.99748 [0.99526, 0.99970] |
| RTX | Q | Fork | 1 | 1024 | 21004 / 21004 | 286.90 / 287.04 | 0.99997 [0.99585, 1.00411] | 1.00049 [0.98447, 1.01678] | 1.00012 [0.98629, 1.01414] |
| RTX | Q | Fork | 1 | 4096 | 19155 / 19161 | 255.25 / 254.80 | 1.00034 [0.99774, 1.00295] | 0.99822 [0.99029, 1.00621] | 0.99881 [0.99352, 1.00413] |
| RTX | Q | Upstream | 1 | 1024 | 20905 / 20971 | 286.27 / 288.08 | 1.00313 [0.99544, 1.01087] | 1.00633 [0.99775, 1.01498] | 1.00630 [0.99855, 1.01412] |
| RTX | Q | Upstream | 1 | 4096 | 19099 / 19076 | 253.84 / 254.96 | 0.99881 [0.99732, 1.00030] | 1.00440 [0.99611, 1.01276] | 1.00255 [0.99670, 1.00843] |
| RTX | G | Fork | 1 | 1024 | 23403 / 23454 | 236.12 / 237.16 | 1.00219 [0.99300, 1.01147] | 1.00439 [0.99065, 1.01833] | 1.00389 [0.99009, 1.01789] |
| RTX | G | Fork | 1 | 4096 | 29121 / 29119 | 233.44 / 232.31 | 0.99992 [0.99544, 1.00441] | 0.99518 [0.98860, 1.00180] | 0.99636 [0.99092, 1.00183] |
| RTX | G | Upstream | 1 | 1024 | 23326 / 23421 | 237.39 / 237.28 | 1.00408 [0.99017, 1.01819] | 0.99955 [0.99363, 1.00551] | 0.99881 [0.99257, 1.00509] |
| RTX | G | Upstream | 1 | 4096 | 29082 / 29168 | 233.60 / 231.26 | 1.00295 [0.99437, 1.01161] | 0.98998 [0.97790, 1.00222] | 0.99325 [0.98352, 1.00308] |
| RTX | M | Upstream | 1 | 1024 | 20886 / 20902 | 284.11 / 283.30 | 1.00075 [0.99579, 1.00573] | 0.99713 [0.98530, 1.00910] | 0.99696 [0.98620, 1.00785] |
| RTX | M | Upstream | 1 | 4096 | 19043 / 19025 | 252.38 / 251.37 | 0.99903 [0.99593, 1.00214] | 0.99600 [0.99119, 1.00085] | 0.99710 [0.99331, 1.00090] |
| RTX | M | Fork | 2 | 4096 | 18860 / 18852 | 388.17 / 390.42 | 0.99956 [0.99669, 1.00244] | 1.00579 [0.98928, 1.02257] | 1.00288 [0.99465, 1.01118] |
| RTX | M | Upstream | 2 | 4096 | 18855 / 18849 | 390.54 / 390.28 | 0.99965 [0.99687, 1.00244] | 0.99933 [0.99562, 1.00306] | 0.99948 [0.99742, 1.00156] |
| RTX | M | Fork | 4 | 4096 | 18786 / 18782 | 531.08 / 529.91 | 0.99980 [0.99917, 1.00044] | 0.99779 [0.99196, 1.00365] | 0.99889 [0.99633, 1.00145] |
| RTX | M | Upstream | 4 | 4096 | 18766 / 18746 | 530.68 / 529.36 | 0.99893 [0.99679, 1.00107] | 0.99751 [0.99113, 1.00394] | 0.99827 [0.99561, 1.00095] |

### Fixed concurrency

Use `batched.py` at depth 4096 for 128 steps with one, two and four active sequences. Use the F32 reference for M as above. Rates are reference / candidate in tokens/s.

| GPU | File | Reference | Sequences | Aggregate | Per sequence | Ratio and 95% interval |
| --- | --- | --- | --- | --- | --- | --- |
| GB10 | M | Upstream | 1 | 93.55 / 94.18 | 93.55 / 94.18 | 1.00673 [1.00471, 1.00876] |
| GB10 | M | Upstream | 2 | 150.33 / 150.59 | 75.17 / 75.29 | 1.00171 [1.00011, 1.00331] |
| GB10 | M | Upstream | 4 | 224.89 / 224.95 | 56.22 / 56.24 | 1.00029 [0.99651, 1.00407] |
| GB10 | M | Fork | 1 | 94.18 / 94.22 | 94.18 / 94.22 | 1.00036 [0.99895, 1.00177] |
| GB10 | M | Fork | 2 | 150.19 / 150.58 | 75.10 / 75.29 | 1.00257 [1.00046, 1.00469] |
| GB10 | M | Fork | 4 | 224.49 / 225.27 | 56.12 / 56.32 | 1.00346 [1.00199, 1.00494] |
| GB10 | Q | Fork | 1 | 94.25 / 94.20 | 94.25 / 94.20 | 0.99943 [0.99776, 1.00110] |
| GB10 | Q | Fork | 2 | 150.50 / 150.46 | 75.25 / 75.23 | 0.99970 [0.99650, 1.00292] |
| GB10 | Q | Fork | 4 | 225.00 / 224.94 | 56.25 / 56.24 | 0.99973 [0.99608, 1.00339] |
| GB10 | G | Fork | 1 | 109.70 / 109.75 | 109.70 / 109.75 | 1.00043 [0.99976, 1.00110] |
| GB10 | G | Fork | 2 | 202.69 / 202.72 | 101.34 / 101.36 | 1.00017 [0.99837, 1.00196] |
| GB10 | G | Fork | 4 | 366.04 / 366.04 | 91.51 / 91.51 | 1.00001 [0.99735, 1.00268] |
| GB10 | Q | Upstream | 1 | 93.58 / 94.25 | 93.58 / 94.25 | 1.00715 [1.00610, 1.00820] |
| GB10 | Q | Upstream | 2 | 150.42 / 150.63 | 75.21 / 75.31 | 1.00141 [1.00045, 1.00238] |
| GB10 | Q | Upstream | 4 | 225.07 / 225.51 | 56.27 / 56.38 | 1.00199 [1.00149, 1.00248] |
| GB10 | G | Upstream | 1 | 109.81 / 109.78 | 109.81 / 109.78 | 0.99969 [0.99736, 1.00204] |
| GB10 | G | Upstream | 2 | 202.71 / 202.59 | 101.35 / 101.30 | 0.99943 [0.99633, 1.00254] |
| GB10 | G | Upstream | 4 | 366.19 / 365.78 | 91.55 / 91.45 | 0.99888 [0.99609, 1.00168] |
| RTX | M | Upstream | 1 | 264.80 / 264.52 | 264.80 / 264.52 | 0.99895 [0.99808, 0.99983] |
| RTX | M | Upstream | 2 | 443.28 / 442.95 | 221.64 / 221.47 | 0.99925 [0.99802, 1.00047] |
| RTX | M | Upstream | 4 | 638.83 / 636.64 | 159.71 / 159.16 | 0.99657 [0.99280, 1.00036] |
| RTX | M | Fork | 1 | 264.87 / 264.65 | 264.87 / 264.65 | 0.99917 [0.99809, 1.00026] |
| RTX | M | Fork | 2 | 443.50 / 443.31 | 221.75 / 221.66 | 0.99958 [0.99876, 1.00041] |
| RTX | M | Fork | 4 | 639.66 / 637.60 | 159.91 / 159.40 | 0.99678 [0.99535, 0.99820] |
| RTX | Q | Fork | 1 | 264.89 / 264.54 | 264.89 / 264.54 | 0.99869 [0.99645, 1.00094] |
| RTX | Q | Fork | 2 | 443.33 / 442.54 | 221.67 / 221.27 | 0.99821 [0.99534, 1.00108] |
| RTX | Q | Fork | 4 | 639.19 / 638.76 | 159.80 / 159.69 | 0.99933 [0.99806, 1.00060] |
| RTX | G | Fork | 1 | 252.97 / 253.18 | 252.97 / 253.18 | 1.00082 [0.99844, 1.00320] |
| RTX | G | Fork | 2 | 467.67 / 467.30 | 233.83 / 233.65 | 0.99922 [0.99716, 1.00128] |
| RTX | G | Fork | 4 | 646.93 / 646.65 | 161.73 / 161.66 | 0.99955 [0.99559, 1.00353] |
| RTX | Q | Upstream | 1 | 264.83 / 264.92 | 264.83 / 264.92 | 1.00031 [0.99872, 1.00190] |
| RTX | Q | Upstream | 2 | 443.15 / 443.08 | 221.57 / 221.54 | 0.99985 [0.99704, 1.00267] |
| RTX | Q | Upstream | 4 | 639.45 / 639.33 | 159.86 / 159.83 | 0.99982 [0.99755, 1.00210] |
| RTX | G | Upstream | 1 | 252.01 / 252.01 | 252.01 / 252.01 | 0.99999 [0.99945, 1.00053] |
| RTX | G | Upstream | 2 | 463.99 / 464.54 | 231.99 / 232.27 | 1.00119 [0.99904, 1.00335] |
| RTX | G | Upstream | 4 | 643.00 / 643.34 | 160.75 / 160.84 | 1.00053 [0.99688, 1.00419] |

## Decision

Keep the fix for correctness. All comparisons with the previous fork cleared the 0.98 lower bound. Two small losses against that fork had intervals below one. GB10 Qwen3 prefill at 1024 tokens fell 0.68% on the unchanged file. On RTX the mixed-file comparison at C4 fell 0.32%. Comparing the mixed file with upstream on the original file, GB10 wall throughput at four requests fell 0.25% and RTX decode at C1 fell 0.11%. The owner approved these costs on 2026-12-15.

The extra comparison of the unchanged RTX Gemma 4 control with upstream was inconclusive at 4096 tokens for decode (-1.00%, interval -2.21% to +0.22%). Its comparison with the previous fork passed. Repeat the cumulative control at phase close. A direct speed ratio with unmodified llama.cpp on the F16 file is undefined because that build aborts. There is no llmp artifact of the converted model. See the [three-way baseline](measurements.md) for the two original files.
