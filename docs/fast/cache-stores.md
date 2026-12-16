# Quantized CUDA cache writes

In llama.cpp, one thread of `k_set_rows_quant` reads the 32 values in each Q8_0 or Q4_0 block, finds the largest magnitude and quantizes the values. The new kernel gives each value a lane. The warp reads adjacent floats, finds the scale together, then writes one block. This removes the serial scan and gives more warps work even during single-token decode.

## Scope and origin

The source is llmp `02315a7c5dabfb58d5e14034b24ae576c97101c3`, `QuantizedStores` in `src/kernels/ggml/kv_quant_store.cu` and `StoreBlockWarp` in `src/kernels/ggml/kv_quant.cuh`. The ggml code is MIT and the owner's contribution is MIT on port (D-006). The previous runtime is `ee712b1df`. Upstream is unmodified llama.cpp `a10292098`. See [builds and models](measurements.md).

- Preserve llama.cpp's separate K and V operations and ordinary graph scheduling. Use the warp kernel for float matrices with tight row strides, contiguous I64 indices, packed Q8_0 or Q4_0 output and 32-lane warps. Require up to 65535 input rows for grid Y and a width representable in 32 bits. Other cases retain the generic kernel.
- Q8_0 writes each byte directly with the existing rounding rule. Q4_0 takes the signed value of the first maximum. A ballot on the maximum magnitude and a shuffle from the first matching lane replace the donor's reduction of value, magnitude and lane index together. A zero block starts with positive zero before division by -8, just as in the serial loop. Lanes 0 through 15 pack the high nibble from their partner 16 lanes away.
- The width is a multiple of 32, so every participating warp is full even in a partial CUDA block. The dependency wait precedes the index and source loads. The destination row and block offsets use 64-bit arithmetic.

## Operator speed and dispatch

The predeclared target was the Qwen3-1.7B Q8_0 cache write at 1024 columns and 512 rows on GB10. Require at least 1.05x over previous with a lower 95% bound above 1 and confirm the work on the model. For four ABBA blocks run the same candidate `test-backend-ops perf -b CUDA0 -o SET_ROWS --test-file stores.ops` with each library directory. These are the two lines of `stores.ops`.

```text
41 8 1024 512 1 1 0 3 0 1024 512 1 1 4 4096 2097152 2097152 27 512 1 1 1 8 4096 4096 4096 8 1024 512 1 1 34 1088 557056 557056 q8-w1024-r512
41 2 1024 512 1 1 0 3 0 1024 512 1 1 4 4096 2097152 2097152 27 512 1 1 1 8 4096 4096 4096 2 1024 512 1 1 18 576 294912 294912 q4-w1024-r512
```

Times are microseconds per operation. Ratios use reciprocal time and paired 95% intervals.

| GPU | Cache | Previous / fork us | vs previous | Upstream / fork us | vs upstream |
| --- | --- | --- | --- | --- | --- |
| GB10 | Q8_0 | 31.99 / 4.89 | 6.53673 [6.41243, 6.66344] | 31.80 / 4.87 | 6.53204 [6.42919, 6.63655] |
| GB10 | Q4_0 | 12.04 / 5.37 | 2.23970 [2.20977, 2.27004] | 11.95 / 5.34 | 2.23864 [2.18941, 2.28898] |
| RTX 3080 Ti | Q8_0 | 18.17 / 3.85 | 4.72536 [4.57477, 4.88090] | 17.95 / 3.86 | 4.64812 [4.60183, 4.69488] |
| RTX 3080 Ti | Q4_0 | 8.68 / 4.37 | 1.98824 [1.98058, 1.99594] | 8.70 / 4.38 | 1.98742 [1.97857, 1.99632] |

In warmed Nsight Systems captures of Qwen3-1.7B Q8_0 with 4096 input tokens, both arms launched 448 stores for the prompt (eight microbatches of 512, 28 layers, K and V) and 56 per decode step. Every one used the new kernel on the candidate. The table reports summed store time, previous / fork. Average two one-output requests for prefill. Use the eight extra steps of each of two nine-output requests for decode. Profiling is separate from throughput measurement.

| GPU | Cache | 4096-token prompt, ms | One decode step, us |
| --- | --- | --- | --- |
| GB10 | Q8_0 | 14.37 / 3.67 | 110.89 / 71.15 |
| GB10 | Q4_0 | 6.09 / 3.96 | 98.97 / 75.97 |
| RTX 3080 Ti | Q8_0 | 8.66 / 2.47 | 140.50 / 75.39 |
| RTX 3080 Ti | Q4_0 | 4.25 / 2.61 | 133.75 / 78.42 |

## Correctness

On each GPU all 216 SET_ROWS tests, 18 extra shapes, 11 architecture tests and three CTests passed. The serial comparison matched on all 46 inputs per format. Only the two CUDA devices were tested. A backend with a different physical warp width uses the original code.

Run `test-backend-ops test -b CUDA0 -o SET_ROWS`, including the one-row and partial-block cases, then repeat with 9 extra shapes per format. Check `test-llama-archs` with seed 17 on Qwen3, Qwen3.5, Gemma 2, Gemma 4 (dense and MoE), Llama (dense and MoE), Phi-3, DeepSeek 4, Metis16 and T5. Run `ctest -R '^(test-fp8-kv|test-kv-cache)$'` including fixture generation.

The independent cache check runs I64 and I32 row indices on the same GPU, using I32 to force the serial reference. Shuffle unique indices and check the entire output byte for byte, including the three untouched guard rows. Test Q8_0, Q4_0 and the unchanged F8_E4M3 path. For each, cross widths 32, 96, 224, 256, 288, 512 and 1024 with row counts 1, 2, 4, 17, 511 and 512. Add 65535 and 65536 rows at width 32 and two padded source views. Include signed zeros, opposite-sign ties in both orders, rounding boundaries, subnormals and random values.

Use `quality.py --kv q8_0 --attention --decode` and repeat with `--kv q4_0`. Q is Qwen3-1.7B Q8_0. G is Gemma 4 E2B IT Q4_K_M. The columns give upstream / fork perplexity, showing a single number when equal at reported precision. Forced decode uses one-row microbatches. The existing [F32 query path](q4-attention.md) changes Q4_0 decode relative to upstream.

| GPU | Model | KV | 512 | 8192 | 512, forced | 8192, forced |
| --- | --- | --- | --- | --- | --- | --- |
| GB10 | Q | Q8_0 | 27.6979 | 36.1088 | 15.4136 | 36.0921 |
| GB10 | Q | Q4_0 | 42.7618 | 50.6922 | 25.0812 / 20.3816 | 51.1508 / 49.4957 |
| GB10 | G | Q8_0 | 127.4210 | 235.4156 | 67.7289 | 234.2395 |
| GB10 | G | Q4_0 | 129.9626 | 238.8285 | 69.7434 / 67.8039 | 242.0752 / 241.4866 |
| RTX 3080 Ti | Q | Q8_0 | 27.5592 | 36.0807 | 15.3105 | 36.0648 |
| RTX 3080 Ti | Q | Q4_0 | 40.3064 | 48.5384 | 24.0438 / 20.8808 | 50.3190 / 49.0566 |
| RTX 3080 Ti | G | Q8_0 | 126.8300 | 233.2891 | 68.0276 | 234.8317 |
| RTX 3080 Ti | G | Q4_0 | 128.4662 | 235.8317 | 68.3730 / 68.3039 | 244.0054 / 243.4196 |

## Model throughput

All 96 speed comparisons per GPU cleared the gate against the previous runtime and upstream. No upper bound fell below 1. The GB10 single-request and simultaneous-request runs used spark. The fixed-concurrency runs used spark-b. The two hosts have the same GPU. On GB10, single-request Q8_0 decode on Qwen3 was inconclusive for this change alone. The interval on that cell includes 1. The C1, C2 and C4 fixed-concurrency results all improved.

Use the [small matrix](measurements.md#speed) with F16 cache, then Q8_0 and Q4_0 cache at 4096. Run `bench.py --gate --speed-slice --before PREVIOUS --upstream UPSTREAM --depth N --gen 97` with `--kv` as shown. Rates are tokens/s. Each ratio is fork / reference with a paired 95% interval. Compare first to unmodified llama.cpp.

| GPU | Model | KV | Prompt | pp, upstream / fork | tg, upstream / fork | pp ratio | tg ratio | Wall ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GB10 | Q | Q8_0 | 4096 | 11819.02 / 12256.05 | 96.74 / 99.72 | 1.03698 [1.03363, 1.04033] | 1.03081 [1.02784, 1.03380] | 1.03244 [1.03124, 1.03364] |
| GB10 | Q | Q4_0 | 4096 | 12202.04 / 12314.02 | 101.17 / 105.24 | 1.00918 [0.99731, 1.02118] | 1.04026 [1.03241, 1.04817] | 1.03195 [1.02665, 1.03728] |
| GB10 | Q | F16 | 1024 | 14075.53 / 14096.17 | 106.43 / 109.32 | 1.00147 [0.99139, 1.01165] | 1.02717 [1.02360, 1.03075] | 1.02492 [1.02249, 1.02735] |
| GB10 | Q | F16 | 4096 | 13624.37 / 13623.91 | 91.48 / 93.46 | 0.99997 [0.99151, 1.00850] | 1.02156 [1.01517, 1.02800] | 1.01664 [1.01007, 1.02325] |
| GB10 | G | Q8_0 | 4096 | 22632.08 / 22966.76 | 102.51 / 108.57 | 1.01479 [1.00572, 1.02394] | 1.05916 [1.04356, 1.07498] | 1.05149 [1.03928, 1.06384] |
| GB10 | G | Q4_0 | 4096 | 22900.66 / 23192.92 | 102.77 / 110.17 | 1.01276 [1.01058, 1.01495] | 1.07200 [1.06234, 1.08176] | 1.06218 [1.05338, 1.07105] |
| GB10 | G | F16 | 1024 | 19907.19 / 20045.79 | 109.18 / 115.75 | 1.00696 [1.00014, 1.01383] | 1.06018 [1.05437, 1.06602] | 1.05679 [1.05113, 1.06247] |
| GB10 | G | F16 | 4096 | 24516.79 / 24807.41 | 106.24 / 112.15 | 1.01185 [1.00456, 1.01920] | 1.05561 [1.05330, 1.05793] | 1.04833 [1.04549, 1.05118] |
| RTX 3080 Ti | Q | Q8_0 | 4096 | 17860.12 / 18309.44 | 251.34 / 255.68 | 1.02516 [1.01979, 1.03055] | 1.01727 [1.01389, 1.02066] | 1.02022 [1.01686, 1.02360] |
| RTX 3080 Ti | Q | Q4_0 | 4096 | 18059.73 / 18206.53 | 252.88 / 262.57 | 1.00813 [1.00491, 1.01136] | 1.03833 [1.03644, 1.04022] | 1.02681 [1.02531, 1.02831] |
| RTX 3080 Ti | Q | F16 | 1024 | 20930.01 / 20948.66 | 284.82 / 284.16 | 1.00089 [0.99957, 1.00222] | 0.99768 [0.98995, 1.00547] | 0.99846 [0.99229, 1.00468] |
| RTX 3080 Ti | Q | F16 | 4096 | 19050.76 / 19040.05 | 252.65 / 252.12 | 0.99944 [0.99770, 1.00117] | 0.99793 [0.99143, 1.00447] | 0.99839 [0.99365, 1.00315] |
| RTX 3080 Ti | G | Q8_0 | 4096 | 25109.30 / 25345.44 | 218.53 / 218.73 | 1.00940 [1.00550, 1.01332] | 1.00090 [0.99435, 1.00749] | 1.00314 [0.99761, 1.00871] |
| RTX 3080 Ti | G | Q4_0 | 4096 | 25174.62 / 25427.35 | 216.03 / 221.60 | 1.01004 [1.00218, 1.01796] | 1.02579 [1.01500, 1.03671] | 1.02163 [1.01156, 1.03180] |
| RTX 3080 Ti | G | F16 | 1024 | 23845.96 / 23842.76 | 235.64 / 237.12 | 0.99987 [0.99197, 1.00782] | 1.00627 [0.98608, 1.02688] | 1.00548 [0.98640, 1.02494] |
| RTX 3080 Ti | G | F16 | 4096 | 29400.64 / 29426.45 | 231.36 / 233.02 | 1.00088 [0.99847, 1.00330] | 1.00718 [0.99013, 1.02452] | 1.00598 [0.99266, 1.01948] |

The same runs against the previous fork isolate the cache change.

| GPU | Model | KV | Prompt | pp | tg | Wall |
| --- | --- | --- | --- | --- | --- | --- |
| GB10 | Q | Q8_0 | 4096 | 1.02638 [1.02264, 1.03014] | 1.00531 [0.99991, 1.01074] | 1.01080 [1.00596, 1.01567] |
| GB10 | Q | Q4_0 | 4096 | 1.01137 [1.00872, 1.01403] | 1.00450 [0.99620, 1.01287] | 1.00623 [1.00023, 1.01227] |
| GB10 | Q | F16 | 1024 | 0.99700 [0.98698, 1.00712] | 0.99928 [0.99439, 1.00420] | 0.99928 [0.99513, 1.00344] |
| GB10 | Q | F16 | 4096 | 0.99831 [0.98417, 1.01266] | 0.99979 [0.99763, 1.00195] | 0.99945 [0.99550, 1.00341] |
| GB10 | G | Q8_0 | 4096 | 1.01184 [1.00559, 1.01812] | 1.00252 [0.99853, 1.00653] | 1.00401 [1.00099, 1.00703] |
| GB10 | G | Q4_0 | 4096 | 1.00586 [0.99516, 1.01669] | 1.00339 [0.99632, 1.01052] | 1.00388 [0.99868, 1.00910] |
| GB10 | G | F16 | 1024 | 0.99967 [0.98376, 1.01583] | 0.99905 [0.99204, 1.00610] | 0.99853 [0.99137, 1.00575] |
| GB10 | G | F16 | 4096 | 0.99769 [0.98695, 1.00854] | 0.99798 [0.99077, 1.00523] | 0.99815 [0.99367, 1.00266] |
| RTX 3080 Ti | Q | Q8_0 | 4096 | 1.02333 [1.01618, 1.03053] | 1.01447 [1.01370, 1.01523] | 1.01787 [1.01493, 1.02082] |
| RTX 3080 Ti | Q | Q4_0 | 4096 | 1.00673 [1.00347, 1.00999] | 1.01421 [1.00959, 1.01886] | 1.01133 [1.00770, 1.01498] |
| RTX 3080 Ti | Q | F16 | 1024 | 0.99933 [0.99576, 1.00292] | 1.00140 [0.99923, 1.00358] | 1.00120 [0.99961, 1.00278] |
| RTX 3080 Ti | Q | F16 | 4096 | 0.99882 [0.99460, 1.00306] | 1.00327 [0.99529, 1.01132] | 1.00167 [0.99576, 1.00762] |
| RTX 3080 Ti | G | Q8_0 | 4096 | 1.01460 [0.99914, 1.03030] | 1.01207 [0.98806, 1.03668] | 1.01274 [0.99166, 1.03427] |
| RTX 3080 Ti | G | Q4_0 | 4096 | 1.00930 [1.00538, 1.01324] | 1.00398 [0.99744, 1.01056] | 1.00550 [1.00028, 1.01075] |
| RTX 3080 Ti | G | F16 | 1024 | 0.99899 [0.99067, 1.00737] | 1.00221 [0.99049, 1.01406] | 1.00142 [0.98875, 1.01425] |
| RTX 3080 Ti | G | F16 | 4096 | 0.99945 [0.99550, 1.00342] | 0.99601 [0.98822, 1.00387] | 0.99689 [0.99053, 1.00329] |

Run `batched.py --depth 4096 --gen 128` with each cache type and add `--speed-slice` against previous. C counts active sequences per decode step. Both rate columns are in upstream / fork order.

| GPU | Model | KV | C | Upstream / fork total | Per sequence | vs upstream | vs previous |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GB10 | Q | Q8_0 | 1 | 99.89 / 102.56 | 99.89 / 102.56 | 1.02666 [1.02564, 1.02769] | 1.00371 [1.00283, 1.00459] |
| GB10 | Q | Q8_0 | 2 | 168.30 / 172.75 | 84.15 / 86.38 | 1.02644 [1.02547, 1.02740] | 1.00885 [1.00678, 1.01094] |
| GB10 | Q | Q8_0 | 4 | 268.58 / 280.57 | 67.14 / 70.14 | 1.04464 [1.04342, 1.04587] | 1.01449 [1.01261, 1.01636] |
| GB10 | Q | Q4_0 | 1 | 104.73 / 107.80 | 104.73 / 107.80 | 1.02928 [1.02652, 1.03204] | 1.00174 [1.00020, 1.00327] |
| GB10 | Q | Q4_0 | 2 | 183.59 / 187.76 | 91.79 / 93.88 | 1.02273 [1.02191, 1.02354] | 1.00359 [1.00252, 1.00466] |
| GB10 | Q | Q4_0 | 4 | 310.66 / 320.27 | 77.67 / 80.07 | 1.03094 [1.02950, 1.03237] | 1.00802 [1.00644, 1.00960] |
| GB10 | G | Q8_0 | 1 | 107.31 / 113.56 | 107.31 / 113.56 | 1.05824 [1.05707, 1.05943] | 1.00168 [1.00070, 1.00267] |
| GB10 | G | Q8_0 | 2 | 194.79 / 216.32 | 97.39 / 108.16 | 1.11052 [1.10778, 1.11326] | 1.00192 [0.99969, 1.00416] |
| GB10 | G | Q8_0 | 4 | 323.65 / 353.02 | 80.91 / 88.25 | 1.09072 [1.08699, 1.09447] | 1.00236 [0.99739, 1.00735] |
| GB10 | G | Q4_0 | 1 | 107.71 / 115.06 | 107.71 / 115.06 | 1.06828 [1.06565, 1.07092] | 1.00120 [0.99920, 1.00320] |
| GB10 | G | Q4_0 | 2 | 197.40 / 221.01 | 98.70 / 110.51 | 1.11960 [1.11793, 1.12127] | 1.00062 [0.99585, 1.00541] |
| GB10 | G | Q4_0 | 4 | 331.99 / 365.17 | 83.00 / 91.29 | 1.09993 [1.09636, 1.10352] | 1.00162 [0.99777, 1.00548] |
| RTX 3080 Ti | Q | Q8_0 | 1 | 264.20 / 268.91 | 264.20 / 268.91 | 1.01782 [1.01603, 1.01961] | 1.01276 [1.01093, 1.01459] |
| RTX 3080 Ti | Q | Q8_0 | 2 | 448.29 / 463.65 | 224.15 / 231.82 | 1.03425 [1.03311, 1.03539] | 1.02974 [1.02720, 1.03228] |
| RTX 3080 Ti | Q | Q8_0 | 4 | 641.49 / 678.38 | 160.37 / 169.60 | 1.05751 [1.05620, 1.05882] | 1.04069 [1.03882, 1.04256] |
| RTX 3080 Ti | Q | Q4_0 | 1 | 265.41 / 277.10 | 265.41 / 277.10 | 1.04402 [1.04127, 1.04677] | 1.01324 [1.01000, 1.01649] |
| RTX 3080 Ti | Q | Q4_0 | 2 | 455.68 / 482.73 | 227.84 / 241.36 | 1.05937 [1.05810, 1.06065] | 1.01958 [1.01697, 1.02220] |
| RTX 3080 Ti | Q | Q4_0 | 4 | 660.10 / 730.19 | 165.02 / 182.55 | 1.10618 [1.10397, 1.10840] | 1.02481 [1.02338, 1.02625] |
| RTX 3080 Ti | G | Q8_0 | 1 | 235.56 / 235.75 | 235.56 / 235.75 | 1.00077 [0.99903, 1.00251] | 1.00473 [1.00222, 1.00725] |
| RTX 3080 Ti | G | Q8_0 | 2 | 421.91 / 423.28 | 210.95 / 211.64 | 1.00325 [1.00093, 1.00557] | 1.00440 [1.00348, 1.00532] |
| RTX 3080 Ti | G | Q8_0 | 4 | 575.13 / 583.07 | 143.78 / 145.77 | 1.01380 [1.01283, 1.01477] | 1.00658 [1.00498, 1.00819] |
| RTX 3080 Ti | G | Q4_0 | 1 | 232.94 / 238.88 | 232.94 / 238.88 | 1.02551 [1.02280, 1.02822] | 1.00382 [1.00112, 1.00653] |
| RTX 3080 Ti | G | Q4_0 | 2 | 418.05 / 428.05 | 209.03 / 214.03 | 1.02392 [1.01707, 1.03081] | 1.00260 [0.99776, 1.00747] |
| RTX 3080 Ti | G | Q4_0 | 4 | 577.68 / 595.77 | 144.42 / 148.94 | 1.03131 [1.02797, 1.03466] | 1.00328 [0.99955, 1.00703] |

For simultaneous requests run `bench.py --depth 4096 --gen 129 --slots C` on Q. The server forms its own batches. Rates are aggregate.

| GPU | Model | KV | Slots | Upstream / fork tg | vs upstream pp | tg | Wall | vs previous pp | tg | Wall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GB10 | Q | Q8_0 | 2 | 158.15 / 162.22 | 1.03303 [1.02374, 1.04242] | 1.02574 [1.02113, 1.03038] | 1.02791 [1.02591, 1.02992] | 1.03322 [1.02222, 1.04434] | 1.00526 [1.00107, 1.00947] | 1.01360 [1.01219, 1.01502] |
| GB10 | Q | Q8_0 | 4 | 241.33 / 250.87 | 1.03162 [1.02973, 1.03351] | 1.03954 [1.03765, 1.04143] | 1.03640 [1.03535, 1.03744] | 1.03464 [1.02724, 1.04209] | 1.00946 [1.00879, 1.01013] | 1.01942 [1.01653, 1.02231] |
| GB10 | Q | Q4_0 | 2 | 171.45 / 175.64 | 1.01044 [1.00063, 1.02035] | 1.02443 [1.02203, 1.02683] | 1.02002 [1.01630, 1.02376] | 1.00521 [0.99141, 1.01920] | 1.00098 [0.99750, 1.00448] | 1.00231 [0.99665, 1.00801] |
| GB10 | Q | Q4_0 | 4 | 275.40 / 283.36 | 1.00401 [0.99963, 1.00841] | 1.02889 [1.02285, 1.03498] | 1.01829 [1.01431, 1.02228] | 1.00489 [0.99925, 1.01056] | 1.00667 [1.00194, 1.01142] | 1.00591 [1.00313, 1.00870] |
| RTX 3080 Ti | Q | Q8_0 | 2 | 403.14 / 411.87 | 1.02279 [1.02069, 1.02490] | 1.02165 [1.00015, 1.04361] | 1.02208 [1.00948, 1.03485] | 1.02364 [1.02051, 1.02677] | 1.02721 [1.01567, 1.03888] | 1.02569 [1.01833, 1.03310] |
| RTX 3080 Ti | Q | Q8_0 | 4 | 550.27 / 578.62 | 1.02354 [1.02190, 1.02518] | 1.05152 [1.04731, 1.05576] | 1.03733 [1.03602, 1.03865] | 1.02454 [1.02358, 1.02551] | 1.04107 [1.02690, 1.05544] | 1.03269 [1.02534, 1.04010] |
| RTX 3080 Ti | Q | Q4_0 | 2 | 408.11 / 430.18 | 1.00428 [1.00118, 1.00738] | 1.05408 [1.04794, 1.06026] | 1.03242 [1.03022, 1.03463] | 1.00629 [1.00596, 1.00662] | 1.01795 [1.01580, 1.02010] | 1.01287 [1.01176, 1.01399] |
| RTX 3080 Ti | Q | Q4_0 | 4 | 560.12 / 611.00 | 1.00804 [1.00571, 1.01037] | 1.09083 [1.07768, 1.10413] | 1.04760 [1.04060, 1.05465] | 1.00744 [1.00506, 1.00982] | 1.02048 [1.00573, 1.03545] | 1.01366 [1.00730, 1.02006] |
