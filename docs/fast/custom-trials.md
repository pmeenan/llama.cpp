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

### Gemma expert fusion on the current base

On spark, `replay253/measure.sh` ran separate `mx` and `mxmore` screens of Gemma 4 26B A4B IT MXFP4_MOE on fast `3faaf76b9` (tb139). Each used two mirrored blocks of `batch75/quick.py` at C1, 4096 input tokens, 17 outputs, batch and microbatch 4096, F16 cache and FlashAttention. The first C1 pass was warmup. Each row below gives mean rates and the geometric mean of paired prefill ratios. The last column gives the change against the named build and the range across blocks.

| First screen | Prefill t/s | Decode t/s | Prefill vs upstream | Incremental prefill |
| --- | ---: | ---: | ---: | --- |
| Upstream | 3504.29 | 47.65 | | |
| tb139 | 3504.43 | 56.14 | 0.00% | |
| Native MXFP4 expert tiles (n154) | 3745.57 | 56.13 | +6.89% | +6.88% vs tb139 (+6.85 to +6.91%) |
| Fuse GEGLU (ng204) | 3892.48 | 56.13 | +11.08% | +3.92% vs n154 (+3.72 to +4.12%) |
| Pack Q8_1 and reuse expert indices (np204) | 3979.84 | 56.10 | +13.57% | +2.24% vs ng204 (+2.09 to +2.40%) |
| Parallel post-norm (p156) | 3589.56 | 56.10 | +2.43% | +2.43% vs tb139 (+2.39 to +2.47%) |
| Ordered attention (fo163) | 3695.19 | 56.12 | +5.45% | +5.44% vs tb139 (+5.25 to +5.63%) |
| Pipeline ordered attention (fp163) | 3723.39 | 56.05 | +6.25% | +0.76% vs fo163 (+0.73 to +0.79%) |
| Earlier combined kernels with pipelined attention (pp163) | 5179.49 | 55.89 | +47.80% | +47.80% vs tb139 (+47.51 to +48.09%) |

The pp163 build uses the earlier expert and dense products, paired gate and up projections, dense GEGLU fused into Q8_1 packing, direct scale lookup, shared activation preparation, parallel post-norm and pipelined attention. The ng204 and np204 patches fuse work on the expert path and are absent from pp163. Its decode throughput was 0.45% below tb139 across the two blocks (-0.61% and -0.29%). Isolate the paired projections, dense GEGLU and shared activation preparation before attributing the combined gain.

In the second screen, upstream and tb139 gave 3498.72 and 3500.37 prefill t/s. Direct expert scale lookup with its guard (si153) gave 3831.62 (+9.51% vs upstream). Q8_0 dense products alone (d155) gave 3598.10 (+2.84% vs upstream). Adding them to the native expert tiles and parallel post-norm (np157 -> dn160) raised throughput from 3870.57 to 3994.14 t/s (+3.19% against np157, +14.16% against upstream).

The isolated trials use llmp `c252511d0` under `src/kernels/ggml/`, including `mxfp4_mxfp8_mma.cu`, `q4k_q80_int8_mma_common.cuh`, `llmp_fused.cu`, `rms_norm_order.cuh` and `fattn_owner_{range,kernel}.cuh`. The earlier combined trial also uses the sources listed above. These two timing screens establish neither quality nor a release gate.

### Grouped expert products and scale lookup on GB10

The full Gemma 4 26B A4B IT MXFP4_MOE model uses Q5_1 for the expert down projection. We tried two changes that can work together. The first schedules neighboring column tiles together to reuse the packed activations. It applies to 128-column expert tiles when the original launch already assigns a whole tile to each block, preserving the order of the dot product. The second looks up each expert's scale in the weighted reduction after the packed projection, avoiding a separate read and write of the product.

On spark (GB10), `gmstack265/run.sh` ran `llama-batched-bench` on `unsloth/gemma-4-26B-A4B-it-GGUF@c099eb48` with FlashAttention, F16 KV, a 4096-token prompt, batch and microbatch 4096, one sequence and 17 generated tokens. U is upstream `a10292098`. B is `3faaf76b9` with the graph-copy fix from `73eadd5d7` (tb274). Each of three blocks ran the ten builds in both orders. Rates are means in tokens/s. Changes use paired geometric means. Brackets give the range over blocks.

| Build | Prefill | Decode | Prefill vs U | Incremental prefill |
| --- | ---: | ---: | ---: | ---: |
| U | 3497.20 | 47.72 | | |
| B | 3500.75 | 56.16 | +0.10% | |
| Earlier combination (pp163) | 5181.68 | 55.98 | +48.17% | +48.02% vs B [+47.77, +48.25] |
| Packed experts (np204) | 3976.00 | 56.17 | +13.69% | +13.58% vs B [+13.50, +13.64] |
| Grouped expert tiles (gq265) | 3930.86 | 56.12 | +12.40% | +12.29% vs B [+12.05, +12.49] |
| Packed experts with scale lookup (ns265) | 4404.84 | 56.21 | +25.95% | +10.79% vs np204 [+10.45, +11.20] |
| Shared activation packing (sm265) | 3538.46 | 56.12 | +1.18% | +1.08% vs B [+0.96, +1.22] |
| New combination without grouping (fg265) | 5255.39 | 56.08 | +50.27% | |
| New combination without shared packing (fm265) | 5610.39 | 55.96 | +60.42% | |
| New combination (fu265) | 5727.33 | 55.98 | +63.77% | +63.60% vs B [+63.35, +63.73] |

The new combination adds grouped tiles, shared packing, dense Q8_0 products, parallel post-norm and pipelined ordered attention to ns265. Grouping added 8.98% [+8.56, +9.29] over fg265 and shared packing added 2.08% [+1.76, +2.49] over fm265. These comparisons overlap. The complete combination gained 10.53% over pp163. It lost 0.31% decode against B [-0.43, -0.24]. Check longer decode and concurrency before considering it for release. The gain over U in decode was already present in B.

Separate 4096-token traces with nine outputs showed that gq265 grouped both the 29 MXFP4 gate/up products and the 29 Q5_1 down products. The native MXFP4 kernel handled gate/up in fu265, so the 8.98% gain over fg265 isolates grouping on Q5_1. The 59 separate scale launches in gq265 were absent in ns265 and fu265. All nine builds compared with U matched its reported perplexity on four chunks per length, both as raw text (6264.9644 at 512, 2185.6457 at 4096) and in the chat template (37.5583 and 21.6055). These are preliminary checks. The RTX 3080 Ti slice needs a compiler-matched comparison.

Sources at llmp `c252511d0` are `third_party/patches/ggml/0016-llmp-mmq-expert-column-groups.patch` and `0014-llmp-mmq-column-groups.patch` (ggml authors and llmpalooza contributors, MIT AND Apache-2.0), plus `src/components/moe.cc` and `src/kernels/ggml/llmp_fused.cu` for the scale lookup (MIT on port). All four files are unchanged at `35f8df7b4`.

### Gemma expert products at two microbatch sizes

Grouping helped the full model at microbatch 4096. The 512-token microbatch selects narrower tiles than the 128 columns required for grouping. The two grouping rows at 2048/512 therefore compare builds on the ordinary path. The native MXFP4 kernel alone lost prefill speed in all three blocks at 512. Looking up scales by expert ID in the reduction helped at both sizes, including on the RTX 3080 Ti where the native and packing kernels did not run.

The screen used the same model revision and settings as [the earlier trial](#grouped-expert-products-and-scale-lookup-on-gb10), with a second setting at batch 2048 and microbatch 512. GB10 ran the full 30 layers on spark. The RTX 3080 Ti ran a 12-layer slice. U is upstream `a10292098`. B uses the text path at `3faaf76b9` (`tb274` on GB10 with the graph-copy fix, `x-r285` on RTX). The second series started from `qg306`, a test build with the earlier Q4_0 and recurrent kernels. It predates the [recurrent corrections](recurrent-prefill.md). These runs cannot qualify a change against the corrected fork.

For each host, `gmeval324/batch326.sh` ran three blocks of `llama-batched-bench -m MODEL -c 4113 -t 1 -tb 1 --device CUDA0 -ngl all -fa on --fit off -b BATCH -ub UBATCH -ctk f16 -ctv f16 -npp 4096 -ntg 17 -npl 1,1 --output-format jsonl`. Each block ran all 11 builds at 4096/4096, then 2048/512, then the reverse order. We kept the second row from each process. Rates are means over six visits. The tables give geometric means of paired changes in percent. Brackets span the three block results.

**GB10, full model**

| Change | Builds | Prefill 4096/4096 | Decode 4096/4096 | Prefill 2048/512 | Decode 2048/512 |
| --- | --- | ---: | ---: | ---: | ---: |
| Group whole tiles | B -> g301 | +12.02 [+11.76, +12.53] | +0.01 [-0.05, +0.06] | +0.01 [-0.05, +0.07] | -0.15 [-0.62, +0.30] |
| Native gate and up | B -> nf314 | +7.01 [+6.62, +7.45] | -0.11 [-0.27, +0.14] | -1.04 [-1.25, -0.85] | -0.00 [-0.11, +0.06] |
| Pack GEGLU output and reuse indices | nf314 -> gf314 | +6.26 [+5.68, +6.68] | -0.18 [-0.29, -0.12] | +5.17 [+4.99, +5.45] | +0.01 [-0.27, +0.23] |
| Read scales by ID | gf314 -> sf314 | +9.89 [+7.71, +11.23] | +0.13 [-0.03, +0.39] | +8.40 [+7.96, +8.73] | -0.15 [-0.26, +0.02] |
| Group whole tiles | qg306 -> jg320 | +11.74 [+11.57, +12.05] | +0.08 [-0.17, +0.26] | +0.24 [+0.19, +0.33] | +0.05 [-0.14, +0.19] |
| Native gate and up | jg320 -> jn320 | +1.66 [+1.41, +2.01] | -0.10 [-0.21, +0.01] | -1.17 [-1.52, -0.78] | +0.27 [+0.19, +0.35] |
| Pack GEGLU output and reuse indices | jn320 -> jp320 | +6.36 [+6.05, +6.98] | +0.08 [-0.14, +0.24] | +5.08 [+4.80, +5.32] | -0.38 [-0.65, -0.21] |
| Read scales by ID | jp320 -> js320 | +11.32 [+10.79, +11.81] | -0.22 [-0.30, -0.13] | +8.32 [+8.18, +8.50] | +0.09 [-0.00, +0.18] |
| Combined | qg306 -> js320 | +34.51 [+34.16, +34.94] | -0.16 [-0.26, -0.03] | +12.76 [+12.57, +12.95] | +0.03 [-0.03, +0.12] |
| Combined vs upstream | U -> js320 | +34.55 [+34.34, +34.82] | +17.77 [+17.59, +17.94] | +12.82 [+12.75, +12.93] | +4.13 [+3.90, +4.53] |

At 4096/4096 the prefill/decode rates in t/s were U 3524.75/48.65, qg306 3525.79/57.38, js320 4742.46/57.29. At 2048/512 they were U 3579.83/55.32, qg306 3581.72/57.59, js320 4038.88/57.60.

**RTX 3080 Ti, slice**

| Change | Builds | Prefill 4096/4096 | Decode 4096/4096 | Prefill 2048/512 | Decode 2048/512 |
| --- | --- | ---: | ---: | ---: | ---: |
| Group whole tiles | B -> g301 | +0.83 [+0.32, +1.34] | -0.04 [-0.19, +0.05] | +0.07 [+0.00, +0.12] | -0.19 [-0.49, +0.26] |
| Native gate and up | B -> nf314 | -0.63 [-1.16, +0.03] | -0.22 [-0.29, -0.11] | +0.10 [-0.29, +0.53] | -0.00 [-0.19, +0.23] |
| Pack GEGLU output and reuse indices | nf314 -> gf314 | +0.06 [-1.77, +1.48] | +0.13 [-0.14, +0.35] | +0.05 [-0.13, +0.23] | +0.03 [-0.03, +0.15] |
| Read scales by ID | gf314 -> sf314 | +5.53 [+5.02, +6.48] | +0.32 [-0.05, +0.58] | +4.10 [+3.88, +4.38] | +0.56 [+0.55, +0.58] |
| Group whole tiles | qg306 -> jg320 | +1.11 [+0.94, +1.25] | -0.13 [-0.50, +0.06] | -0.04 [-0.07, +0.02] | -0.44 [-1.07, -0.12] |
| Native gate and up | jg320 -> jn320 | +0.10 [-0.14, +0.38] | +0.52 [-0.11, +1.14] | -0.12 [-0.31, -0.02] | +0.39 [-0.02, +1.22] |
| Pack GEGLU output and reuse indices | jn320 -> jp320 | -0.05 [-0.16, +0.06] | -0.11 [-0.23, -0.01] | -0.01 [-0.08, +0.07] | -0.01 [-0.08, +0.10] |
| Read scales by ID | jp320 -> js320 | +4.25 [+3.00, +4.95] | +0.33 [-0.05, +0.52] | +3.97 [+3.85, +4.05] | +0.13 [-0.54, +0.58] |
| Combined | qg306 -> js320 | +5.46 [+3.99, +6.39] | +0.61 [+0.38, +0.92] | +3.80 [+3.54, +3.96] | +0.06 [-0.74, +0.58] |
| Combined vs upstream | U -> js320 | +5.33 [+4.02, +6.21] | +0.43 [-0.08, +0.80] | +3.89 [+3.61, +4.09] | +0.27 [-0.19, +0.51] |

At 4096/4096 the prefill/decode rates in t/s were U 15781.29/258.11, qg306 15762.18/257.65, js320 16623.89/259.23. At 2048/512 they were U 13121.59/280.23, qg306 13133.19/280.81, js320 13631.68/281.00.

Separate traces at 4096/4096 gave 29 tiled Q5_1 and 29 tiled MXFP4 products for g301 on GB10. The kernel names identify the tiled path but do not show tile order. In js320 the native kernel handled all 29 gate/up pairs and packed their outputs. The 29 tiled Q5_1 down products remained. With one output, packing cut the launch count from 2309 to 2222, then the scale change cut it to 2163. With nine outputs, the scale change removed 299 separate scale launches. On the RTX slice the native and packed counts stayed at zero, and the scale change removed 23 launches with one output and 119 with nine.

Each GPU passed 194 focused case executions including controls and both fusion settings. Two sets of 14 grouping comparisons and two sets of 12 scale comparisons matched their references per GPU. All 11 builds scored four chunks each of raw and chat-formatted text at context/batch/microbatch 512/512/512, 4096/4096/4096 and 4096/2048/512. On GB10 all scores matched U. On RTX the maximum absolute NLL difference was below 4e-14 nats/token. The slice's very high perplexity makes this a numerical comparison only.

The [grouping and scale sources](#grouped-expert-products-and-scale-lookup-on-gb10) also apply here. The native projection, GEGLU packing and index reuse follow llmp `c252511d0` under `src/kernels/ggml/` in `mxfp4_mxfp8_mma.cu`, `q4k_q80_int8_mma_common.cuh` and `mul_mat_q.cu` (MIT on port).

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

## Recurrent prefill on Qwen

These trials use fast `3faaf76b9` (tb139) as their starting point. Unless noted, `batch75/quick.py` ran `llama-batched-bench` at C1 with 4096 input tokens, 17 outputs, batch and microbatch 4096, F16 cache and FlashAttention. Each of three blocks ran all arms in both orders. Tables comparing pairs of builds use geometric means of paired ratios when the individual blocks are available. Perplexity here uses four 512-token chunks. These short screens cannot establish a quality improvement.

The fused gated delta network (GDN) follows `GdnChunkedKernel` and `rms_norm_order.cuh` from llmp `c252511d0`, under `src/kernels/ggml/`. One kernel handles the convolution, Q and K normalization, gates, recurrent update and gated output norm. A separate store updates history.

### GB10 full models

On spark-b, `gdn143/study.sh "" joined161 brief ha161 ho161 hg161 hc161` ran the following four builds on Q8_0 models against upstream. The common build (ha161) combines hyperconnection and expert changes where applicable, four-tap convolution and output gate fusion. The three other builds add a GDN kernel. The 16-row version ho161 follows the order of llama.cpp's `gated-delta-net-mma.cu`. The 32-row hg161 uses llmp's blocked solve, which splits the linear system into smaller parts. The 16-row hc161 uses a single diagonal block. The log retains means only. There is no unmodified tb139 arm in this run.

| Model | Build | Prefill t/s | vs upstream | vs ha161 | Decode t/s | Perplexity |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B | Upstream | 2590.27 | | | 51.22 | 8.8346 |
| | ha161 | 3676.95 | +41.95% | | 52.49 | 8.7134 |
| | ho161 | 3970.87 | +53.30% | +7.99% | 52.50 | 8.7134 |
| | hg161 | 4017.11 | +55.08% | +9.25% | 52.47 | 8.7556 |
| | hc161 | 4015.47 | +55.02% | +9.21% | 52.44 | 8.8189 |
| Qwen3.5-4B | Upstream | 5180.91 | | | 46.97 | 17.1868 |
| | ha161 | 5677.10 | +9.58% | | 47.60 | 17.1868 |
| | ho161 | 6308.10 | +21.76% | +11.11% | 47.55 | 17.1868 |
| | hg161 | 6389.50 | +23.33% | +12.55% | 47.69 | 17.1463 |
| | hc161 | 6345.94 | +22.49% | +11.78% | 47.59 | 17.1579 |

The Qwen4 change of -0.01381 nats/token and almost all the observed decode gain were already present in ha161. The two llmp arithmetic variants raised Qwen4 loss by 0.0048 and 0.0120 nats/token against ho161, while lowering Qwen3.5 loss. Carry the llama.cpp order into the isolated test. Check both models over more text before choosing on quality.

### Revised recurrent kernel on GB10

On spark-b, `integ240/gdn.sh "" gb` repeated both full models in a single comparison per model with the previous fork, the earlier builds and a revised 16-row kernel. The revision uses the eligibility check of the stock MMA implementation. The ranges span three mirrored blocks.

| Model | Build | Prefill t/s | Decode t/s | Prefill vs upstream | Incremental prefill |
| --- | --- | ---: | ---: | ---: | --- |
| Qwen4-35B-A3B | Upstream | 2572.76 | 51.09 | | |
| | tb139 | 2582.05 | 52.57 | +0.36% | |
| | Revised kernel alone (k214) | 2922.94 | 52.46 | +13.61% | +13.20% vs tb139 (+12.88 to +13.64%) |
| | ha161 | 3669.16 | 52.38 | +42.62% | |
| | Revised kernel on ha161 (kh214) | 3987.63 | 52.40 | +54.99% | +8.68% vs ha161 (+8.30 to +8.94%) |
| | Earlier kernel on ha161 (ho161) | 3969.36 | 52.26 | +54.28% | +8.18% vs ha161 (+7.59 to +8.58%) |
| Qwen3.5-4B | Upstream | 5166.29 | 46.87 | | |
| | tb139 | 5177.20 | 47.65 | +0.21% | |
| | k214 | 6348.52 | 47.54 | +22.88% | +22.62% vs tb139 (+21.93 to +23.43%) |
| | ha161 | 5648.51 | 47.57 | +9.34% | |
| | kh214 | 6369.43 | 47.52 | +23.29% | +12.76% vs ha161 (+12.32 to +13.65%) |
| | ho161 | 6337.68 | 47.56 | +22.68% | +12.20% vs ha161 (+12.16 to +12.24%) |

On Qwen4, perplexity at 512 tokens was 8.8346 for upstream, tb139 and k214, and 8.7134 for ha161, kh214 and ho161. On Qwen3.5 all six builds gave 17.1868. The short test leaves quality at the timed microbatch open. Qwen4 traces recorded 150 chunk calls in each revised build. The GB10 checks passed all 11 cases with fusion enabled and disabled on tb139, k214 and kh214. At each of 16, 32, 48 and 64 value heads, 16 of 60 reset and output cases took the fused path in each revision and matched the reference exactly.

### RTX 3080 Ti isolation

`integ214/screen.sh x- rtx` measured the same revised kernel on Qwen3.5-4B Q8_0. All arms printed perplexity 17.1617. The range in parentheses spans the three paired block ratios.

| Build | Prefill t/s | Prefill comparison | Decode comparison |
| --- | ---: | --- | ---: |
| Upstream | 9166.33 | | |
| tb139 | 9180.64 | +0.16% vs upstream | +0.07% |
| Revised kernel alone (k214) | 9656.40 | +5.18% vs tb139 (+4.33 to +5.87%) | -0.04% |
| ha161 | 9598.19 | +4.55% vs tb139 (+3.87 to +4.95%) | +0.40% |
| Revised kernel on ha161 (kh214) | 9672.18 | +0.77% vs ha161 (+0.45 to +1.15%) | -0.21% |
| Earlier kernel on ha161 (ho161) | 9503.74 | -0.98% vs ha161 (-1.02 to -0.92%) | +0.13% |

The two gains overlap. In the combined trace the chunk and history store took 329.36 ms against 332.49 ms for the operations they replaced in ha161. All three of tb139, k214 and kh214 passed 11/11 targeted cases with fusion on and off. The reset and output checks covered 60 cases at each of 16, 32, 48 and 64 value heads. Each candidate took the new path in 16 cases per head count (64 total) with zero maximum absolute difference. A separate four-layer Qwen4 slice run had large stalls. Exclude it from the speed claim and keep the samples for diagnosis.

## Skipping masked attention blocks

On RTX 3080 Ti, `fat197/run.sh` and `fat197/models.sh x- rtx` compared tb139 with a first and last visible block scan. The port follows llmp `c252511d0` in `src/kernels/ggml/fattn_owner_{range,kernel}.cuh` and ggml patch 0026 (`llmp-fattn-whole-tiles-sync`). It keeps stream-K cuts and the original key order. The condition for splitting tiles was at least four tiles per block (fr197) or two (fs197). An ascending traversal (fa197) lost to descending on causal inputs. All three matched tb139 on all 216 output checks.

At 4096 / 17 tokens with the same settings as the Qwen run, fr197 and fs197 raised Gemma 4 E2B IT Q4_K_M prefill against tb139 by 6.51% (three-block range +2.02 to +10.74%) and 9.07% (+5.30 to +13.30%). The tb139 vs upstream control ranged from -0.63 to +3.91%. The arithmetic means were 23447.55 t/s upstream, 25176.41 with fr197 (+7.37%) and 25769.60 with fs197 (+9.90%). The two variants used the same path here. In two warm requests attention fell from 39.26 / 39.44 ms to 9.77 / 10.23 ms and 10.21 / 10.19 ms respectively. The fixed order always put fs197 in the middle of the block. These traces do not explain the 2.40% difference between variants. All arms printed perplexity 220.9224 on three 4096-token chunks.

On the 12-layer Gemma 4 MoE slice, the same changes gained 7.04% and 7.56% prefill against tb139. Decode lost 0.87% and 0.81% respectively across three blocks. Investigate the loss before accepting either path. The lower threshold also lost on some full masks. At head size 256, five KV heads, grouping factor two, 2304 keys and 2112 queries it ran at 0.898x with the full mask and 1.422x with a 1024-key window. The amount of skipped work matters.

The expected fallbacks also lost speed in the two-block probe. At the same dimensions fr197 lost 5.5% on the window and 3.1% on a causal mask. The ascending variant lost 6.0% and 4.2%. At head size 512, two KV heads, grouping factor eight, 2304 keys and 1023 queries all three variants lost 1.5% on the window. Check the cost of selection and the moved `KV_max` launch on the fallback before tuning the split threshold.

## Q4_0 pairing and output packing

On RTX 3080 Ti, `q4pair198/screen-parent.sh x- rtx` and `join212/screen.sh x- rtx` separated three changes from the [earlier Qwen3-8B run](#qwen3-8b-q4_0) with the same 4096 / 33 tokens and 2048 / 512 batch sizes. The sources are llmp `c252511d0`, `src/kernels/ggml/q4k_q80_int8_mma.cu`, its common header and `vecq.cu` (`VecQGluQ8Kernel`). The first three rows isolate one change at a time. The last row compares the combined build with tb139. The first two use three mirrored blocks, the last two use two.

| Change | Prefill C1 / C2 / C4 | Decode C1 / C2 / C4 |
| --- | --- | --- |
| Pair gate and up, write Q8_1 directly (qp198 vs tb139) | +5.82 / +5.81 / +5.83% | -0.07 / 0.00 / +0.31% |
| Add residual in the epilogue (qpr198 vs qp198) | +1.60 / +1.59 / +1.54% | +0.10 / +0.36 / +0.11% |
| Pack GLU output in decode (ju212 vs qpr198) | 0.00 / -0.05 / -0.02% | +0.61 / +2.23 / +2.21% |
| All three (ju212 vs tb139) | +7.56 / +7.39 / +7.46% | +0.45 / +2.25 / +2.34% |

Prefill launches fell from 7985 to 6865 with qp198, to 6305 with qpr198 and to 6304 with ju212. Upstream and all candidates printed perplexity 17.7607 on three 512-token chunks and 21.3579 on two 4096-token chunks.

**Hold qp198.** The separate server gate (`gate213/run.sh x- qp198 tb139`, 4096 / 65 tokens) confirmed the target in four ABBA blocks. Prefill rose from 5401.08 to 5703.64 t/s against upstream (+5.60%, 95% interval +5.38 to +5.82%) and from 5417.27 to 5719.59 against tb139 (+5.58%, +5.44 to +5.73%). Two Qwen3-1.7B Q8_0 controls at 1024 tokens still showed losses against tb139. The server lost decode and wall throughput. A separate fixed-concurrency run with 64 decode steps gained at C1 and lost at C2 and C4. Each comparison includes all 16 blocks after the single reverse-order repeat (D-022).

| Control | Previous t/s | qp198 t/s | Change | 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Server decode | 284.17 | 282.47 | -0.60% | -1.08 to -0.12% |
| Wall throughput | 2889.57 | 2876.25 | -0.46% | -0.90 to -0.02% |
| Fixed decode C1 | 296.99 | 297.95 | +0.32% | +0.12 to +0.52% |
| Fixed decode C2 | 540.87 | 539.42 | -0.27% | -0.49 to -0.05% |
| Fixed decode C4 | 859.19 | 854.73 | -0.52% | -0.56 to -0.48% |

On Qwen3-8B itself, two simultaneous server requests also lost 0.72% decode throughput against tb139 (214.11 to 212.56 t/s, 95% interval -1.03 to -0.41%) after 16 blocks. Prefill gained 5.74% and wall throughput gained 3.84% in that run. At four simultaneous requests decode was 0.66% lower against tb139 (95% interval -1.50 to +0.19%) and 1.00% lower against upstream (-1.59 to -0.41%), with 12 blocks per comparison. The two-request comparison against upstream gave -0.21% (-0.90 to +0.48%, 12 blocks).

The separate fixed-concurrency run on Qwen3-8B with 64 decode steps gave the following aggregate rates in tokens/s. Each comparison used four blocks. Parentheses show the per-sequence rates.

| Sequences | Upstream | qp198 in upstream pair | tb139 | qp198 in tb139 pair |
| --- | ---: | ---: | ---: | ---: |
| 1 | 134.96 | 134.87 | 135.27 | 135.22 |
| 2 | 238.29 (119.14) | 238.07 (119.04) | 238.48 (119.24) | 238.12 (119.06) |
| 4 | 360.24 (90.06) | 361.76 (90.44) | 360.97 (90.24) | 362.51 (90.63) |

Comparing x-tb139 and x-qp198 with `integ229/classcmp.py` found identical compiled code for all 363 vector product and 1606 attention kernels. The MMQ interfaces and packing kernels changed. Keep the paired projection separate from the ordinary MMQ path in the next trial.

The [subsequent paired trials](q4-projections.md) left the ordinary kernels intact and added support for partial prompt tiles. Both remain on hold after tests at more prompt lengths and a single-request decode confirmation.

## TriLM prefill at four slots

`tq209/width.py` compared microbatches 512 and 2048 with batch 2048, four 512-token prompts and the same RTX 3080 Ti binary (tf128, the ternary implementation in `3faaf76b9`). Across four mirrored blocks aggregate prefill rose 12.28% [8.53%, 16.16%] for TriLM 1.1B TQ1_0 and 8.74% [8.17%, 9.31%] for TQ2_0. Brackets give paired 95% intervals. Decode intervals included zero. The trace showed 330 dequantizations in place of 660. Dequantization time fell from 27.39 to 13.73 ms and 21.08 to 10.57 ms respectively. Matrix products took about 127 ms in both configurations. The llmp capture used 165 tile launches and no separate conversion. This identifies repeated conversion as one cost to test with packed prefill. It does not apportion the whole gap.
