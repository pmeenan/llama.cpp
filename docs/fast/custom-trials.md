# Custom CUDA kernel trials

Use these comparisons to choose which fusions to qualify together and which pieces to offer separately. The [wins index](wins.md) lists accepted changes. All new results below are exploratory. An improvement relative to upstream includes earlier fork changes. Percentages from different runs cannot be added.

The reference is unmodified llama.cpp `a10292098`. The donor inventory is llmp `c252511d0eedb74d06856ff44e4037e0203f1f12`. Sources include `src/kernels/ggml/{q4k_q80_int8_mma,mul_mat_q,mul_mat_q_glu,vecq,hc_norm}.cu` and the attention and low-precision kernels in the [port ledger](port-ledger.md). The Gemma attention, MXFP4, post-norm and Q8_0 expert trials used c80403980. The Qwen4 hyperconnection code came from 52d11ae8d and the four-tap convolution from 02315a7c5. The later direct expert pack uses c252511d0, including QuantizeStageToQ8Mmq from 142695753 and RunExpertProducts from 55a95708a. D-006 applies to the owner's code. This report adds no kernel source.

## Large routed models on GB10

The base before experimental patches was fast `f2d44588c` (runtime `116e95386`). On spark for Gemma and spark-b for Qwen4, the scratch driver `combos79/options.sh` ran `stage73 m ARM upstream 4096 4096` or the same command with `w`. Each pair used the same GGUF, F16 cache, FlashAttention, one request, a 4096-token prompt, batch and microbatch 4096, and 17 outputs. Four interleaved ABBA blocks per comparison. The interval is the paired 95% interval for the prefill ratio. Each row compares the indicated trial with its own upstream sample. The short arm names identify the measurement archives.

| Model and prefill change | Arm | Prefill t/s, upstream -> trial | Change [95%], % | Decode t/s, upstream -> trial |
| --- | --- | --- | --- | --- |
| Gemma 4 26B A4B IT MXFP4_MOE, parallel post-norm | g100p | 3064.06 -> 3141.01 | +2.51 [+1.92, +3.10] | 46.85 -> 53.91 |
| Same, native MXFP4 expert tiles | g97m | 3058.26 -> 3255.48 | +6.45 [+5.83, +7.07] | 46.91 -> 53.99 |
| Same, both | ma118 | 3050.86 -> 3353.39 | +9.92 [+9.54, +10.29] | 46.78 -> 53.79 |
| Same, ordered attention | g116a | 3056.88 -> 3266.44 | +6.86 [+6.77, +6.94] | 46.77 -> 53.86 |
| Same, earlier combined trial | g97p | 3062.33 -> 4728.81 | +54.42 [+53.72, +55.12] | 46.85 -> 53.92 |
| Same, combined with ordered attention and tighter guards | g116p | 3064.12 -> 4487.43 | +46.45 [+45.70, +47.21] | 46.67 -> 53.86 |
| Same as g116p, fuse GEGLU into the expert projection | ma125 | 3074.35 -> 4771.58 | +55.21 [+54.96, +55.46] | 46.93 -> 53.66 |
| Same as g116p, fuse GEGLU, pack Q8_1 directly and reuse expert indices | mp125 | 3081.34 -> 4896.12 | +58.90 [+58.19, +59.61] | 46.85 -> 53.83 |
| Qwen4-35B-A3B Q8_0, packed expert products | d91c | 2407.85 -> 2710.53 | +12.57 [+12.28, +12.86] | 50.94 -> 50.99 |
| Same, four-tap convolution | wd106 | 2411.86 -> 2500.88 | +3.69 [+3.38, +4.00] | 50.40 -> 50.69 |
| Same, combined with hyperconnection preparation and reduction | hj109 | 2409.65 -> 3235.69 | +34.28 [+33.26, +35.31] | 50.64 -> 50.61 |
| Same, including direct packing of D4 activation blocks | hk109 | 2420.99 -> 3337.82 | +37.87 [+36.83, +38.92] | 50.71 -> 50.42 |

Gemma's combined trials also use direct expert scale lookup, Q8_0 tiles, paired gate and up projections and shared activation preparation. The roughly 15% Gemma decode gain is common to the single-change arms on the shared base. Do not assign it to a prefill fusion. The Qwen4 rows retain F32 intermediates in the reduction. The [faster BF16 trial](wins.md#qwen4-expert-and-hyperconnection-fusions) lost accuracy with cancellation.

The ordered attention patch (`mx116/replay.patch`) preserves upstream key order. Adding GEGLU to the native expert projection cut 29 launches per prompt. The direct pack also removed 29 activation packs and 29 expert index preparations. Two traces per arm counted 2109, 2080 and 2022 launches for g116p, ma125 and mp125 respectively. On the initial four 4096-token chunks both new trials matched upstream printed perplexity with and without chat formatting. Repeat on the full 52 chunks and compare the variants directly before assigning an incremental gain.

Two traces help prioritize further work. For one 4096-token Gemma prompt, g116p launched 2109 kernels, including 197 Q8_0 tiled products. llmp launched 1466. Summed kernel times were close at 844.87 and 846.40 ms, but attention, mask and RoPE accounted for 140.19 and 85.21 ms respectively. These are separate profiles, with overlaps and gaps. Use interleaved server runs to measure parity.

### Attention quality

On the initial four chat-formatted 4096-token chunks, perplexity was 22.0270 for g97p and 21.6055 for g116p. On 48 further paired chunks it was 27.58948 and 27.57315. Each trial won 24 of those chunks. The difference was +0.059% for g97p, with a paired bootstrap 95% interval of -0.310% to +0.434%. Across all 52 chunks (106444 scored targets), the difference was +0.203%, or +0.002033 nats per token. The 95% interval was -0.177% to +0.588%. The larger sample does not establish a material loss. The chat-formatted point estimate exceeds the screening limit.

Raw text gave the opposite direction over all 52 chunks. Perplexity was 5061.24 for g97p and 5113.01 for g116p (-1.013%, paired 95% interval -2.570% to +0.528%). On the 48 held-out chunks the difference was -1.360% [-3.002%, +0.238%]. On the four initial 4096-token chunks it was +3.253%. For the shorter four 512-token chunks it was -3.954% raw and +0.053% chat-formatted. Compare only within each format. Keep ordered attention since g116p matched upstream printed per-chunk perplexity in both formats throughout.

## Separating fused work on RTX 3080 Ti

The following comparisons use `llama-batched-bench` with three mirrored blocks, F16 cache and FlashAttention. C1, C2 and C4 measure aggregate throughput with separate prompts. A repeated initial C1 warms the process. The previous fork is `3faaf76b9` (tb139). A slice retains real layer shapes but cannot establish full-model performance or quality.

### Qwen3-8B Q4_0

4096 prompt tokens, 33 outputs, batch 2048 and microbatch 512. Each entry is in tokens/s.

| Path | C1 prefill | C2 prefill | C4 prefill | C1 decode | C2 decode | C4 decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Upstream | 5375.39 | 5390.23 | 5383.59 | 134.12 | 236.42 | 359.48 |
| Previous fork | 5374.13 | 5389.95 | 5383.12 | 134.23 | 236.53 | 359.86 |
| Paired prefill and residual add (vi180) | 5777.96 | 5787.40 | 5784.21 | 134.26 | 237.11 | 360.61 |
| Gate and SwiGLU writing packed Q8_1 during decode (vb180) | 5372.68 | 5388.02 | 5383.04 | 135.00 | 241.55 | 368.66 |
| Both (vu180) | 5779.58 | 5784.63 | 5779.94 | 135.18 | 242.29 | 368.87 |
| Both without the residual fusion (vx180) | 5687.63 | 5695.51 | 5691.09 | 134.97 | 242.20 | 368.43 |

Two 4096-token prefill traces per arm gave the same counts. The combination cut launches from 7985 to 6304 versus the previous fork. Separate packing calls fell from 1992 to 1432, adds from 561 to 1 and GLUs from 280 to zero. The 280 paired kernels replaced separate projections and emitted packed activations. The C1 prefill gain was 7.52% against upstream. The decode gains were 0.79%, 2.48% and 2.61%. All rows printed perplexity 17.7607 on three 512-token chunks. Check single-token precision independently before landing.

### Other trials

- Qwen3.5-4B Q8_0, 4096 / 17 tokens, batch and microbatch 4096. C1 prefill rose from 9214.29 t/s upstream to 9362.38 with the dense tile, 9619.76 with convolution and gate fusion, and 9807.04 together (+6.43%). The previous fork measured 9177.01. Perplexity printed 17.1617 on four 512-token chunks.
- Gemma 4 26B A4B IT MXFP4_MOE, 12-layer slice, same settings. C1 prefill rose from 15640.86 t/s upstream to 16689.60 with pipelined ordered attention and 17546.01 with the combined trial (+12.18%).
- Llama 3.1 8B NVFP4, 4096 / 17 tokens. Four lanes per packed weight block brought C1 prefill to 4766.99 t/s from 4222.85 upstream and 4487.01 on the previous fork. All three printed perplexity 23.3455 on four 512-token chunks. The first operator screen lost 2.83% on a 32-row projection. Restricting the change to full tiles and using two lanes each introduced further losses. Keep the existing implementation until the crossover is explained.
- Gemma 4 E2B Q4_K_M, 1024 / 65 tokens. Broad use of integer MMA for K-quant vector products improved C4 decode from 677.17 to 733.65 t/s. C1 fell from 257.99 to 235.22 and C2 from 479.95 to 429.73. Reject broad dispatch. Check projection shape, reuse across columns and the arithmetic of the activation sum separately.
