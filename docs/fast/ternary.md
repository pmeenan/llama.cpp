# Dense ternary products on CUDA

The [perplexity table](#perplexity) reports quality. The server and fixed decode tables report model throughput. The [operator comparison](#what-the-direct-kernel-adds) isolates direct reads from CUDA placement.

- GB10 TQ1_0 single-request decode at 64 tokens went from 32.07 to 365.46 t/s against upstream (11.40x). The matched comparison against `f102f` gave 11.50x.
- GB10 TQ2_0 single-request decode at 64 tokens went from 43.71 to 344.56 t/s against upstream (7.88x). The matched comparison against `f102f` gave 7.82x.
- RTX 3080 Ti TQ1_0 single-request decode at 64 tokens went from 29.69 to 482.31 t/s against upstream (16.24x). The matched comparison against `x-f102f` gave 15.66x.
- RTX 3080 Ti TQ2_0 single-request decode at 64 tokens went from 58.37 to 494.00 t/s against upstream (8.46x). The matched comparison against `x-f102f` gave 8.87x.

TriLM 1.1B has 168 ternary matrices. Upstream llama.cpp `a10292098` (b13278) and the comparison fork use CPU products for these weights. The new CUDA path changes placement, transfers, activation precision and arithmetic together. Earlier verbose RTX runs showed 71.04 MiB of CUDA model buffers upstream and 265.96 / 309.27 MiB with TQ1_0 / TQ2_0 support. These figures exclude temporary storage. llmp at `c252511d0` rejected both files during import on the redundant `llama.attention.layer_norm_epsilon` field. The direct comparison on these files is unavailable.

## Origin and scope

The port uses llmp `c80403980e445a35ee597637b76efc89f89a853d`. The relevant source is unchanged at `c252511d0`. Both ternary decoders came from `51705e34e`. Under `src/kernels/`, see `decode/decode_iq1.cu` for Tq1_0Blocks and Tq2_0Blocks, `decode/products.cc` for layouts, `decode/templates.cuh` for vector and matrix products and `ggml/mul_mat_cublas.cu` for conversion. The two CUDA files carry MIT AND Apache-2.0 for the ggml authors and llmpalooza contributors. The registry and templates carry Apache-2.0 for llmpalooza contributors. The owner's work is MIT on port under D-006. The fork uses existing MIT ggml layouts and CPU decoding rules. No new third-party tables or libraries are included.

- For contiguous 2D F32 activations and F32 output, up to eight input columns and a queried warp width of 32, four warps per block compute one output row per warp and one input column per grid row. Each lane reads eight positions per 256 weights. Both types use the same positions and summation order. The fork applies the scale after the eight-term partial sum and decodes again for each column. llmp scales individual values and can share them across columns. The partial sum can overflow for inputs near the F32 limit even if a small scale brings the final answer back into range. The wide-value tests cover F16 overflow.
- Other eligible dense products use pairwise contiguous or strided conversion and cuBLAS. This includes BF16 activations, supported BF16 output, batches, larger widths and forced cuBLAS. The fallback materializes a decoded weight matrix per call. A 5120 x 1792 projection needs 17.5 MiB at 16 bits or 35 MiB at F32 by dimension. Wider shapes can require more. The direct vector kernel avoids that temporary. The F32 tile experiment below tests one wider layout. The kernel does not fuse GLU.
- The default cuBLAS path converts both types to F32. Devices with `prefer_fp32_acc` retain their BF16 path. TQ2_0 code 3 represents twice the scale. TQ1_0 weights fit in F16, but activations and sums in either format can exceed 65504. An explicit `GGML_CUDA_CUBLAS_COMPUTE_TYPE=fp16` can still overflow. BF16 can round scales. CPU TQ products use Q8_K activations.
- Selection checks whole rows, strides, alignment, batch bounds and scales. TQ right operands, activation scales and routed products are excluded. Only weights with MMVQ dot products can select MMVQ or its Q8_1 producer fusion. IQ1_S and IQ1_M retain their existing width of one. Neither the file format nor server scheduling changes.

## Inputs and checks

Use `Mungert/TriLM_1.1B_Unpacked-GGUF@c385941d` and a local repack. Copy the original half scale, map decoded trits to TQ2_0 codes 0 through 2 and set the GGUF file type to 37. CPU readback compared all 968,884,224 decoded F32 values bit for bit and all 125,321,728 bytes of the other 51 tensors. This tests two encodings of one checkpoint. The repack has no code 3.

| TriLM GGUF | SHA-256 |
| --- | --- |
| TQ1_0 | `33e968bc4a632547694798eb2fb3a68c645d5e9969f26531d91a7b9628dc7ec8` |
| TQ2_0 | `5ab414be8f320f5771d0c55e17fd8110008864e714af0f07de4c17c29d1628dc` |

An untimed independent layout model checked each of 256 byte values at each of 256 decoded positions per format against CPU, llmp, pairwise conversion and direct extraction formulas. CUDA tests project packed bytes at N=8, 9 and 256. They cover the direct limit, wide sums and code 3 at scale 32768, and the identity through conversion. Run `test-backend-ops test -b CUDA0 -o MUL_MAT,MUL_MAT_FUSION -p 'type(_a)?=tq'`. CUDA lacks the [recording hook for test-fusion](mixed-broadcast.md). The backend cases include SwiGLU and FFN residual graphs. Scheduled model traces check actual kernel selection. Support-only checks probe invalid right operands, scales, strides and batch limits without launching those products.

The eight packed-byte cases require exact equality. A separate view check on RTX 3080 Ti used one-block offsets, 257 output rows, N=8 with compact rows and N=9 with double row strides. For each shape, all 65,792 scalar projections per format matched and the input bytes stayed unchanged. Support checks rejected misaligned starts and routed products. With the earlier F16 temporary, all nine BF16 results for the TQ1_0 sum test were infinite. Widening the result alone left a second failure when an activation was 65536. The nine-column test now exercises the input range too. Separate checks confirmed 65536 for both F32 and BF16 outputs in both formats.

- GB10. 89 / 89 CUDA0 tests passed. 8 supported and 28 rejected CUDA descriptors matched expectations. `test-llama-archs` reported 14 passes with seed 17. CTest reported 3 passes for KV tests including fixture generation. TQ1_0 had 2691, 2691 / 2691, 2691 / 3033, 2691 direct launches per 17-output group at 1 / 2 / 4 equal 64-token requests over two captures. TQ2_0 had 2691, 2691 / 2691, 2691 / 2862, 2862 direct launches per 17-output group at 1 / 2 / 4 equal 64-token requests over two captures.
- RTX 3080 Ti. 89 / 89 CUDA0 tests passed. 8 supported and 28 rejected CUDA descriptors matched expectations. `test-llama-archs` reported 14 passes with seed 17. CTest reported 3 passes for KV tests including fixture generation. TQ1_0 had 2691, 2691 / 2862, 2862 / 3204, 3204 direct launches per 17-output group at 1 / 2 / 4 equal 64-token requests over two captures. TQ2_0 had 2691, 2691 / 2862, 2691 / 3033, 2862 direct launches per 17-output group at 1 / 2 / 4 equal 64-token requests over two captures.

### Perplexity

Use [quality.py](../../scripts/fast/quality.py) with `--decode` and F16 KV on the M3 reference corpus. Each row gives upstream / candidate perplexity and log of candidate / upstream in nats per token. The limit is +0.001 per case. Test four chunks of 512 at microbatch 512 and one chunk of 512 at microbatch 1.

| GPU | Format | PPL at 512 | Delta NLL | PPL at 1 | Delta NLL |
| --- | --- | --- | --- | --- | --- |
| GB10 | TQ1_0 | 31.6566 / 31.5883 | -0.0021599 | 24.6174 / 24.6392 | +0.0008852 |
| GB10 | TQ2_0 | 31.6566 / 31.5883 | -0.0021599 | 24.6174 / 24.6392 | +0.0008852 |
| RTX 3080 Ti | TQ1_0 | 31.6512 / 31.6082 | -0.0013595 | 24.6704 / 24.6349 | -0.0014400 |
| RTX 3080 Ti | TQ2_0 | 31.6512 / 31.6082 | -0.0013595 | 24.6704 / 24.6349 | -0.0014400 |

### Original vocabulary and llmp

All upstream and fork gates use the files above. llmp `c252511d0` initially rejects the extra unused layer norm epsilon. Removing it leaves the RMS epsilon (`0x3727c5ac`, about 1e-5) unchanged for all 49 norms. The server then rejects missing byte 192 in the GPT-2 byte BPE vocabulary. See [RE-003](rough-edges.md#re-003-trilm-omits-impossible-utf-8-bytes--2026-12-16-status-worked-around).

On RTX 3080 Ti, a separate llmp build allowed missing fallbacks only for byte values that cannot occur in well-formed UTF-8. It used TriLM's original token table. All 155 tokenizer tests passed. For the same 1020 targets at context 512, prompt log probabilities gave perplexity 31.6132 for both formats (identical per-token loss hashes). The fork scored 31.6082. This is a compatibility diagnostic with a modified llmp runtime.

A second diagnostic filled the missing entries by relabeling UNUSED IDs 50419 through 50431 and changing their type to NORMAL in copies. Both copies preserved all tensor bytes, all 210808 corpus IDs and tokenization of all 13 literal padding labels. Comparing original and edited files on RTX 3080 Ti gave bit-identical logits for 8192 teacher-forced and 4096 greedy rows per format (619708416 F32 values each). The combined probability of the 13 IDs at temperature 1 averaged 3.665e-8 and 2.224e-8 respectively. The best rank was 16319. Unrestricted sampling can still choose one. An original ID decodes to nothing, while the replacement emits an invalid UTF-8 byte. Keep the original vocabulary.

## Throughput

The previous runtime is `4bdaee94d`, including the NVFP4 changes. The next commit, `cfdb4bb0d`, changed masks for encoders without a KV cache. None of the timed models use that input path. The 19 changed ggml and backend or architecture test files in the cumulative build match this slice byte for byte. Both arms use the earlier mask code.

- GB10 on spark-c4e2 compares `tf128` with `f102f` and upstream. 78 paired cells available.
- RTX 3080 Ti compares `x-tf128` with `x-f102f` and upstream. 78 paired cells available.

Use the [CUDA build and measurement settings](measurements.md), batch 2048, microbatch 512, FlashAttention, F16 KV and one inference thread. On TriLM use `bench.py --before PREVIOUS --upstream UPSTREAM --gate --speed-slice --depth 64 --gen 33`, separately for one, two and four slots. The declared target is GB10 TQ1_0 with one slot and `--target tg64`, requiring a ratio of at least 1.01 and lower limit above 1. Qwen3-1.7B Q8_0 and Gemma 4 E2B IT Q4_K_M use the default 1024 and 4096 prompts and 97 outputs.

Rates are geometric mean tokens/s, reference / candidate. Ratios divide candidate by the reference in the same paired run. Brackets give nominal 95% Student's t intervals on block log ratios. ABBA starts with the reference. D-022 retains all normalized reverse-order blocks in the pooled estimates. Upstream measures the full stack. Previous estimates the ternary increment.

### Server

One request uses server prompt and prediction timings. Two or four simultaneous requests estimate aggregate decode by subtracting one-token group wall time from full group wall time. These estimates include scheduling and client overhead. Wall covers all prompt and output tokens. Short prompts leave longer contexts open.

| GPU | Model | Reference | Blocks | Depth | Slots | pp t/s | pp ratio | tg t/s | tg ratio | Wall ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GB10 | TQ1_0 | Upstream | 4 | 64 | 1 | 37.48 / 3320.51 | 88.58916 [87.19619, 90.00438] | 32.07 / 365.46 | 11.39503 [11.20922, 11.58392] | 25.20270 [24.82225, 25.58898] |
| GB10 | TQ1_0 | Previous | 4 | 64 | 1 | 37.08 / 3314.75 | 89.38250 [88.35204, 90.42497] | 31.57 / 363.07 | 11.50144 [11.08714, 11.93121] | 25.32438 [24.59691, 26.07336] |
| GB10 | TQ2_0 | Upstream | 4 | 64 | 1 | 53.63 / 3783.70 | 70.55366 [70.02309, 71.08825] | 43.71 / 344.56 | 7.88379 [7.80642, 7.96194] | 17.41778 [17.24277, 17.59457] |
| GB10 | TQ2_0 | Previous | 4 | 64 | 1 | 53.63 / 3783.73 | 70.55736 [69.54908, 71.58025] | 43.79 / 342.50 | 7.82135 [7.60366, 8.04528] | 17.36035 [16.97430, 17.75518] |
| GB10 | TQ1_0 | Upstream | 4 | 64 | 2 | 37.54 / 4121.67 | 109.78563 [64.83409, 185.90350] | 34.08 / 579.50 | 17.00386 [13.52623, 21.37561] | 36.85920 [33.09510, 41.05142] |
| GB10 | TQ1_0 | Previous | 4 | 64 | 2 | 37.19 / 4447.29 | 119.57537 [78.77892, 181.49868] | 33.76 / 573.94 | 17.00275 [14.81542, 19.51301] | 37.66231 [34.81966, 40.73703] |
| GB10 | TQ2_0 | Upstream | 4 | 64 | 2 | 53.74 / 4314.36 | 80.27516 [65.88366, 97.81031] | 46.99 / 579.64 | 12.33422 [11.09004, 13.71797] | 26.44162 [25.23911, 27.70143] |
| GB10 | TQ2_0 | Previous | 4 | 64 | 2 | 53.89 / 5264.96 | 97.69546 [74.06576, 128.86389] | 47.10 / 533.17 | 11.31941 [10.50898, 12.19234] | 25.75264 [23.60482, 28.09590] |
| GB10 | TQ1_0 | Upstream | 4 | 64 | 4 | 37.62 / 5849.48 | 155.48069 [131.90473, 183.27049] | 34.85 / 706.77 | 20.28073 [19.53278, 21.05731] | 46.49214 [46.19285, 46.79336] |
| GB10 | TQ1_0 | Previous | 4 | 64 | 4 | 37.24 / 5832.48 | 156.63273 [132.99447, 184.47243] | 34.65 / 711.62 | 20.53976 [19.93832, 21.15934] | 47.14063 [46.80283, 47.48087] |
| GB10 | TQ2_0 | Upstream | 4 | 64 | 4 | 53.94 / 6887.28 | 127.69412 [106.68746, 152.83698] | 48.85 / 741.72 | 15.18380 [13.75101, 16.76588] | 34.99470 [32.66128, 37.49483] |
| GB10 | TQ2_0 | Previous | 4 | 64 | 4 | 53.96 / 6757.04 | 125.22869 [89.43747, 175.34289] | 49.03 / 720.00 | 14.68441 [13.84748, 15.57191] | 33.99258 [33.76246, 34.22427] |
| GB10 | Qwen3 | Upstream | 4 | 1024 | 1 | 14217.82 / 14253.04 | 1.00248 [0.99093, 1.01416] | 106.31 / 109.05 | 1.02575 [1.02158, 1.02994] | 1.02375 [1.01965, 1.02787] |
| GB10 | Qwen3 | Upstream | 4 | 4096 | 1 | 13720.69 / 13744.46 | 1.00173 [0.99813, 1.00534] | 91.56 / 93.22 | 1.01818 [1.00966, 1.02677] | 1.01435 [1.00710, 1.02164] |
| GB10 | Qwen3 | Previous | 4 | 1024 | 1 | 14268.71 / 14341.38 | 1.00509 [1.00079, 1.00942] | 109.57 / 110.32 | 1.00678 [1.00154, 1.01204] | 1.00702 [1.00219, 1.01188] |
| GB10 | Qwen3 | Previous | 4 | 4096 | 1 | 13801.98 / 13834.49 | 1.00236 [0.99438, 1.01040] | 93.68 / 94.36 | 1.00727 [1.00173, 1.01285] | 1.00610 [1.00218, 1.01004] |
| GB10 | Gemma 4 | Upstream | 4 | 1024 | 1 | 19784.96 / 19959.82 | 1.00884 [1.00421, 1.01348] | 109.09 / 115.58 | 1.05955 [1.05640, 1.06271] | 1.05642 [1.05293, 1.05992] |
| GB10 | Gemma 4 | Upstream | 4 | 4096 | 1 | 24575.68 / 24554.58 | 0.99914 [0.99411, 1.00420] | 106.17 / 111.80 | 1.05308 [1.04807, 1.05811] | 1.04403 [1.03967, 1.04840] |
| GB10 | Gemma 4 | Previous | 4 | 1024 | 1 | 20041.13 / 20077.73 | 1.00183 [0.98608, 1.01782] | 115.78 / 115.81 | 1.00028 [0.99619, 1.00439] | 0.99998 [0.99711, 1.00287] |
| GB10 | Gemma 4 | Previous | 4 | 4096 | 1 | 24691.47 / 24623.26 | 0.99724 [0.99035, 1.00417] | 111.98 / 112.45 | 1.00416 [0.99697, 1.01141] | 1.00305 [0.99661, 1.00954] |
| RTX 3080 Ti | TQ1_0 | Upstream | 4 | 64 | 1 | 35.06 / 3950.72 | 112.67944 [108.88772, 116.60319] | 29.69 / 482.31 | 16.24349 [14.44345, 18.26785] | 35.44038 [32.24375, 38.95391] |
| RTX 3080 Ti | TQ1_0 | Previous | 4 | 64 | 1 | 35.16 / 3893.92 | 110.76055 [107.69144, 113.91712] | 30.07 / 470.90 | 15.65815 [14.98245, 16.36432] | 34.09108 [32.71457, 35.52551] |
| RTX 3080 Ti | TQ2_0 | Upstream | 4 | 64 | 1 | 88.72 / 4336.56 | 48.87928 [48.23841, 49.52866] | 58.37 / 494.00 | 8.46269 [8.24648, 8.68457] | 15.90925 [15.56851, 16.25746] |
| RTX 3080 Ti | TQ2_0 | Previous | 4 | 64 | 1 | 81.21 / 4355.07 | 53.62606 [48.96941, 58.72554] | 55.19 / 489.71 | 8.87348 [8.38025, 9.39574] | 16.83895 [15.69138, 18.07044] |
| RTX 3080 Ti | TQ1_0 | Upstream | 4 | 64 | 2 | 37.13 / 3835.23 | 103.28965 [92.50306, 115.33405] | 33.97 / 722.26 | 21.26062 [18.68231, 24.19477] | 43.70014 [38.97589, 48.99703] |
| RTX 3080 Ti | TQ1_0 | Previous | 4 | 64 | 2 | 37.91 / 4376.23 | 115.43650 [106.42614, 125.20971] | 34.40 / 694.31 | 20.18579 [19.19296, 21.22997] | 43.04419 [42.47402, 43.62201] |
| RTX 3080 Ti | TQ2_0 | Upstream | 4 | 64 | 2 | 87.97 / 4414.60 | 50.18274 [46.64059, 53.99391] | 67.86 / 812.54 | 11.97320 [11.28078, 12.70811] | 22.23291 [21.39949, 23.09878] |
| RTX 3080 Ti | TQ2_0 | Previous | 4 | 64 | 2 | 88.11 / 4462.21 | 50.64250 [45.38112, 56.51387] | 65.31 / 768.64 | 11.76867 [10.21629, 13.55693] | 21.70742 [20.26274, 23.25511] |
| RTX 3080 Ti | TQ1_0 | Upstream | 4 | 64 | 4 | 38.71 / 4975.76 | 128.54378 [121.86281, 135.59102] | 36.00 / 930.55 | 25.85156 [25.33224, 26.38153] | 53.78540 [53.29020, 54.28520] |
| RTX 3080 Ti | TQ1_0 | Previous | 4 | 64 | 4 | 38.14 / 5307.22 | 139.14260 [135.12977, 143.27460] | 36.90 / 901.62 | 24.43352 [22.72799, 26.26704] | 53.54498 [52.62460, 54.48146] |
| RTX 3080 Ti | TQ2_0 | Upstream | 4 | 64 | 4 | 88.93 / 5710.45 | 64.21629 [62.89325, 65.56717] | 75.97 / 981.17 | 12.91479 [12.72223, 13.11026] | 26.03748 [25.64390, 26.43710] |
| RTX 3080 Ti | TQ2_0 | Previous | 4 | 64 | 4 | 83.93 / 5664.63 | 67.49439 [61.86083, 73.64099] | 67.61 / 984.04 | 14.55360 [13.56037, 15.61958] | 28.20392 [27.62531, 28.79465] |
| RTX 3080 Ti | Qwen3 | Upstream | 4 | 1024 | 1 | 21055.04 / 21045.08 | 0.99953 [0.99356, 1.00553] | 286.11 / 285.81 | 0.99894 [0.99616, 1.00174] | 0.99856 [0.99565, 1.00148] |
| RTX 3080 Ti | Qwen3 | Upstream | 4 | 4096 | 1 | 19147.52 / 19178.73 | 1.00163 [0.99780, 1.00548] | 253.80 / 253.75 | 0.99980 [0.99866, 1.00094] | 1.00047 [0.99863, 1.00231] |
| RTX 3080 Ti | Qwen3 | Previous | 16 | 1024 | 1 | 21090.51 / 21102.51 | 1.00057 [0.99926, 1.00188] | 285.95 / 286.06 | 1.00038 [0.99887, 1.00189] | 1.00041 [0.99918, 1.00165] |
| RTX 3080 Ti | Qwen3 | Previous | 16 | 4096 | 1 | 19199.36 / 19205.94 | 1.00034 [0.99935, 1.00134] | 253.59 / 253.51 | 0.99969 [0.99862, 1.00076] | 0.99989 [0.99913, 1.00065] |
| RTX 3080 Ti | Gemma 4 | Upstream | 4 | 1024 | 1 | 24043.75 / 24002.39 | 0.99828 [0.99303, 1.00356] | 238.53 / 238.55 | 1.00012 [0.99897, 1.00126] | 0.99976 [0.99915, 1.00037] |
| RTX 3080 Ti | Gemma 4 | Upstream | 4 | 4096 | 1 | 29421.19 / 29414.34 | 0.99977 [0.99318, 1.00640] | 233.72 / 233.64 | 0.99963 [0.99668, 1.00259] | 0.99968 [0.99634, 1.00303] |
| RTX 3080 Ti | Gemma 4 | Previous | 4 | 1024 | 1 | 23998.26 / 23876.53 | 0.99493 [0.98744, 1.00247] | 238.26 / 238.45 | 1.00079 [0.99751, 1.00408] | 1.00000 [0.99467, 1.00537] |
| RTX 3080 Ti | Gemma 4 | Previous | 4 | 4096 | 1 | 29407.72 / 29376.17 | 0.99893 [0.99260, 1.00530] | 233.43 / 233.58 | 1.00066 [0.99603, 1.00531] | 1.00022 [0.99857, 1.00188] |

### Fixed decode

Use `batched.py --depth 64 --gen 32` for TriLM, once per reference. Add `--speed-slice` only for the previous fork. Discard the first C1 pass. Each active sequence advances one token per step. The per-sequence rate divides aggregate throughput by the sequence count.

| GPU | Model | Reference | Blocks | Depth / steps | Active | Aggregate t/s | Per sequence | tg ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GB10 | TQ1_0 | Upstream | 4 | 64 / 32 | C1 | 32.79 / 409.79 | 32.79 / 409.79 | 12.49724 [12.33968, 12.65682] |
| GB10 | TQ1_0 | Upstream | 4 | 64 / 32 | C2 | 34.17 / 607.79 | 17.08 / 303.90 | 17.78937 [17.63191, 17.94824] |
| GB10 | TQ1_0 | Upstream | 4 | 64 / 32 | C4 | 35.04 / 764.65 | 8.76 / 191.16 | 21.81996 [21.61190, 22.03002] |
| GB10 | TQ1_0 | Previous | 4 | 64 / 32 | C1 | 32.24 / 411.23 | 32.24 / 411.23 | 12.75664 [12.71847, 12.79493] |
| GB10 | TQ1_0 | Previous | 4 | 64 / 32 | C2 | 33.86 / 604.64 | 16.93 / 302.32 | 17.85584 [17.74439, 17.96800] |
| GB10 | TQ1_0 | Previous | 4 | 64 / 32 | C4 | 34.76 / 758.77 | 8.69 / 189.69 | 21.83017 [21.61620, 22.04626] |
| GB10 | TQ2_0 | Upstream | 4 | 64 / 32 | C1 | 44.85 / 380.91 | 44.85 / 380.91 | 8.49365 [8.43848, 8.54918] |
| GB10 | TQ2_0 | Upstream | 4 | 64 / 32 | C2 | 47.33 / 595.16 | 23.67 / 297.58 | 12.57427 [12.50218, 12.64678] |
| GB10 | TQ2_0 | Upstream | 4 | 64 / 32 | C4 | 49.11 / 783.42 | 12.28 / 195.86 | 15.95225 [15.89213, 16.01259] |
| GB10 | TQ2_0 | Previous | 4 | 64 / 32 | C1 | 45.12 / 379.43 | 45.12 / 379.43 | 8.40878 [8.35272, 8.46521] |
| GB10 | TQ2_0 | Previous | 4 | 64 / 32 | C2 | 47.46 / 595.87 | 23.73 / 297.94 | 12.55644 [12.42372, 12.69058] |
| GB10 | TQ2_0 | Previous | 4 | 64 / 32 | C4 | 49.49 / 784.38 | 12.37 / 196.10 | 15.84825 [15.75437, 15.94269] |
| GB10 | Qwen3 | Upstream | 4 | 4096 / 96 | C1 | 94.18 / 96.23 | 94.18 / 96.23 | 1.02176 [1.01715, 1.02640] |
| GB10 | Qwen3 | Upstream | 4 | 4096 / 96 | C2 | 150.98 / 151.09 | 75.49 / 75.55 | 1.00077 [0.99692, 1.00465] |
| GB10 | Qwen3 | Upstream | 4 | 4096 / 96 | C4 | 225.66 / 225.72 | 56.42 / 56.43 | 1.00029 [0.99797, 1.00261] |
| GB10 | Qwen3 | Previous | 4 | 4096 / 96 | C1 | 96.59 / 96.61 | 96.59 / 96.61 | 1.00018 [0.99539, 1.00498] |
| GB10 | Qwen3 | Previous | 4 | 4096 / 96 | C2 | 151.63 / 151.47 | 75.81 / 75.74 | 0.99897 [0.99327, 1.00470] |
| GB10 | Qwen3 | Previous | 4 | 4096 / 96 | C4 | 226.46 / 226.38 | 56.61 / 56.59 | 0.99965 [0.99754, 1.00176] |
| RTX 3080 Ti | TQ1_0 | Upstream | 4 | 64 / 32 | C1 | 32.86 / 538.18 | 32.86 / 538.18 | 16.37833 [15.76083, 17.02003] |
| RTX 3080 Ti | TQ1_0 | Upstream | 4 | 64 / 32 | C2 | 34.91 / 805.23 | 17.46 / 402.62 | 23.06378 [22.63849, 23.49705] |
| RTX 3080 Ti | TQ1_0 | Upstream | 4 | 64 / 32 | C4 | 35.81 / 933.56 | 8.95 / 233.39 | 26.06669 [25.68161, 26.45753] |
| RTX 3080 Ti | TQ1_0 | Previous | 4 | 64 / 32 | C1 | 33.21 / 543.47 | 33.21 / 543.47 | 16.36442 [15.63873, 17.12378] |
| RTX 3080 Ti | TQ1_0 | Previous | 4 | 64 / 32 | C2 | 34.64 / 805.66 | 17.32 / 402.83 | 23.25578 [23.00814, 23.50608] |
| RTX 3080 Ti | TQ1_0 | Previous | 4 | 64 / 32 | C4 | 36.09 / 939.36 | 9.02 / 234.84 | 26.02564 [25.63729, 26.41988] |
| RTX 3080 Ti | TQ2_0 | Upstream | 4 | 64 / 32 | C1 | 57.68 / 562.80 | 57.68 / 562.80 | 9.75702 [9.60473, 9.91173] |
| RTX 3080 Ti | TQ2_0 | Upstream | 4 | 64 / 32 | C2 | 65.95 / 879.65 | 32.97 / 439.83 | 13.33888 [12.66673, 14.04669] |
| RTX 3080 Ti | TQ2_0 | Upstream | 4 | 64 / 32 | C4 | 74.98 / 1022.56 | 18.75 / 255.64 | 13.63694 [13.38747, 13.89106] |
| RTX 3080 Ti | TQ2_0 | Previous | 4 | 64 / 32 | C1 | 58.10 / 567.22 | 58.10 / 567.22 | 9.76339 [9.60081, 9.92872] |
| RTX 3080 Ti | TQ2_0 | Previous | 4 | 64 / 32 | C2 | 67.47 / 870.14 | 33.74 / 435.07 | 12.89597 [12.37120, 13.44299] |
| RTX 3080 Ti | TQ2_0 | Previous | 4 | 64 / 32 | C4 | 75.62 / 1022.48 | 18.90 / 255.62 | 13.52202 [13.32019, 13.72692] |
| RTX 3080 Ti | Qwen3 | Upstream | 4 | 4096 / 96 | C1 | 264.29 / 264.07 | 264.29 / 264.07 | 0.99916 [0.99721, 1.00112] |
| RTX 3080 Ti | Qwen3 | Upstream | 4 | 4096 / 96 | C2 | 441.58 / 441.43 | 220.79 / 220.72 | 0.99967 [0.99348, 1.00590] |
| RTX 3080 Ti | Qwen3 | Upstream | 4 | 4096 / 96 | C4 | 636.76 / 635.74 | 159.19 / 158.94 | 0.99841 [0.99668, 1.00013] |
| RTX 3080 Ti | Qwen3 | Previous | 4 | 4096 / 96 | C1 | 263.05 / 263.00 | 263.05 / 263.00 | 0.99980 [0.99565, 1.00397] |
| RTX 3080 Ti | Qwen3 | Previous | 4 | 4096 / 96 | C2 | 440.62 / 440.26 | 220.31 / 220.13 | 0.99918 [0.99735, 1.00102] |
| RTX 3080 Ti | Qwen3 | Previous | 4 | 4096 / 96 | C4 | 636.06 / 635.43 | 159.01 / 158.86 | 0.99901 [0.99366, 1.00438] |

- GB10 had no resolved loss in the available incremental controls. The lowest upper limit was fixed Qwen3 tg4 at 0.99965 [0.99754, 1.00176].
- RTX 3080 Ti control Qwen3 vs previous used 16 blocks and returned `pass`.
- RTX 3080 Ti control Qwen3 vs previous pp1024 initial 1.00243 [0.99762, 1.00727], reverse 0.99995 [0.99866, 1.00124], pooled 1.00057 [0.99926, 1.00188].
- RTX 3080 Ti control Qwen3 vs previous tg1024 initial 0.99867 [0.99734, 1.00000], reverse 1.00095 [0.99901, 1.00289], pooled 1.00038 [0.99887, 1.00189].
- RTX 3080 Ti control Qwen3 vs previous wall1024 initial 0.99860 [0.99681, 1.00040], reverse 1.00102 [0.99954, 1.00250], pooled 1.00041 [0.99918, 1.00165].
- RTX 3080 Ti control Qwen3 vs previous pp4096 initial 1.00109 [0.99888, 1.00331], reverse 1.00009 [0.99883, 1.00135], pooled 1.00034 [0.99935, 1.00134].
- RTX 3080 Ti control Qwen3 vs previous tg4096 initial 1.00052 [0.99847, 1.00257], reverse 0.99941 [0.99803, 1.00079], pooled 0.99969 [0.99862, 1.00076].
- RTX 3080 Ti control Qwen3 vs previous wall4096 initial 1.00067 [0.99946, 1.00189], reverse 0.99962 [0.99866, 1.00059], pooled 0.99989 [0.99913, 1.00065].
- RTX 3080 Ti had no resolved loss in the available incremental controls. The lowest upper limit was control Qwen3 wall4096 at 0.99989 [0.99913, 1.00065].

## What the direct kernel adds

For a GPU-only comparison, both arms place ternary products on CUDA. The comparison measures the whole product, including expansion and cuBLAS in the conversion arm. Each paired operator survey inverts the N <= 8 selection for the tested widths in one build and keeps the other build unchanged. Use four ABBA blocks of `test-backend-ops perf -b CUDA0 -o MUL_MAT` with contiguous F32 inputs and outputs. Test (K, M) of (1792, 1792), (1792, 5120) and (5120, 1792). Cells span the three point estimates for direct / conversion plus cuBLAS throughput. Above eight columns, swap the two arms and invert the ratios and interval endpoints. Higher than one favors direct.

| GPU | Format | N=1 | N=4 | N=7 | N=8 | N=9 | N=12 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GB10 | TQ1_0 | 10.328-11.988 | 3.220-3.757 | 1.880-2.186 | 1.665-1.935 | 1.492-1.740 | 1.133-1.316 |
| GB10 | TQ2_0 | 8.571-11.639 | 2.901-3.858 | 1.742-2.284 | 1.532-2.002 | 1.354-1.781 | 1.037-1.358 |
| RTX 3080 Ti | TQ1_0 | 8.013-11.625 | 3.681-3.965 | 2.196-2.370 | 1.925-2.091 | 1.716-1.883 | 1.294-1.437 |
| RTX 3080 Ti | TQ2_0 | 6.593-10.938 | 3.672-3.918 | 2.149-2.348 | 1.883-2.081 | 1.694-1.873 | 1.272-1.426 |

Eight columns follows the existing MMVQ batch limit. Direct reads also won at nine and twelve on these shapes. Broader coverage would be needed to raise the limit.

## Alternative kernels

These short comparisons use the same two TriLM files and the direct CUDA build above as reference. They include the three GPUs to check how a rule transfers. They use alternating forward and reverse orders in `llama-batched-bench`, 2048 / 512, F16 KV and FlashAttention on. Each entry gives percent change in mean aggregate throughput. They are screens for the choice of implementation.

The column-reuse variant decodes one weight per lane and uses it for two, four or eight columns. The previous version reads the same packed block for each column. Using one warp for each output row cuts the number of independent warps as well. Three blocks per pair, depth 64, 64 decode steps.

| GPU | Format | C2 | C4 | C8 |
| --- | --- | ---: | ---: | ---: |
| GB10 | TQ1_0 | +14.50 | +20.66 | +25.94 |
| GB10 | TQ2_0 | +16.48 | +18.83 | +16.78 |
| RTX 3080 Ti | TQ1_0 | +5.01 | +3.79 | +13.64 |
| RTX 3080 Ti | TQ2_0 | +0.09 | -2.25 | +3.70 |
| RTX 4080 SUPER | TQ1_0 | -2.55 | -8.50 | -1.49 |
| RTX 4080 SUPER | TQ2_0 | +2.49 | -10.57 | -9.28 |

The prefill comparison adapts the 64 x 64 F32 FMA tile from llmp's `decode/templates.cuh`. It stages 32 values of K at a time. It avoids writing the decoded matrix to global memory. The reference converts the weights and uses cuBLAS. Two blocks, one sequence, 33 decode steps.

| GPU | TQ1_0 pp64 | TQ1_0 pp512 | TQ2_0 pp64 | TQ2_0 pp512 |
| --- | ---: | ---: | ---: | ---: |
| GB10 | -60.25 | -73.37 | -42.85 | -70.88 |
| RTX 3080 Ti | -84.13 | -70.43 | -70.97 | -59.79 |
| RTX 4080 SUPER | -83.80 | -70.47 | -73.44 | -60.44 |

Keep the independent columns and the cuBLAS fallback. The column results vary across devices. Removing the decoded buffer with the F32 tile cost throughput in every prefill case here. llmp also has a higher-priority MMA implementation with F16 inputs and F32 accumulation. Narrowing its inputs loses the large values in the conversion checks above. This comparison measures the F32 alternative only.

## Earlier experiments

These runs use different builds and stay separate from the candidate above. An earlier TQ1_0-only comparison added the original direct kernel to CUDA conversion on both GPUs. At depth 1024 it used 65 server outputs, 64 synchronized decode steps and four blocks. Server decode rates are conversion / direct. At depth 512 an earlier GB10 capture attributed 11.9362 ms per added token to dequantization in the conversion build and 1.9390 ms to direct products in the other build. These timings cover different operations.

| GPU | pp ratio | Server tg t/s | tg ratio | C1 | C2 | C4 |
| --- | --- | --- | --- | --- | --- | --- |
| GB10 | 1.005 [0.990, 1.019] | 61.65 / 269.97 | 4.379 [4.305, 4.453] | 4.677 [4.652, 4.701] | 3.149 [3.135, 3.163] | 2.015 [2.008, 2.021] |
| RTX 3080 Ti | 1.002 [0.988, 1.015] | 97.74 / 399.26 | 4.085 [4.061, 4.109] | 4.332 [4.326, 4.338] | 2.967 [2.961, 2.972] | 1.784 [1.779, 1.788] |

The older td55-stack operator survey on RTX predates the TQ1_0 F32 result fix. Its N=8 direct / conversion ratios ranged from 1.371 to 1.467 for TQ1_0 and 1.875 to 2.093 for TQ2_0. At N=12 the ranges were 0.908 to 1.006 and 1.271 to 1.446. Eight was conservative on that hardware. The td55-stack model comparison also included the Lightning Indexer and lost RTX Gemma tg1024 and wall1024 against its previous build, 0.99584 [0.99230, 0.99940] and 0.99609 [0.99273, 0.99946]. An earlier GB10 TQ1_0 lane order missed the forced decode NLL bound at +0.0010191. Sharing the TQ2_0 lane order gave +0.0008852 on that check. This leaves 0.0001148 nats/token of margin on one chunk.
