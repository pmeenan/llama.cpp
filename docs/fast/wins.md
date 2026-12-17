# Measured wins by patch

Use this index to pick individual changes for upstream. Each evidence link gives the source, reproduction steps, controls and limitations. The [port ledger](port-ledger.md) keeps the inventory, including trials that lost. No row implies an upstream submission.

## Landed speed changes

Each entry requires the fork checks, independent review and Gemini 4 Neon review. Upstream is unmodified llama.cpp `a10292098` (b13278). The previous fork includes earlier commits. Use the previous-fork comparison to estimate what one patch adds. Recheck it in isolation on the intended upstream base before submission.

The server results below use one active request. Changes are percentages of throughput. The interval is the paired 95% interval on decode versus upstream. A positive number means faster.

| Patch and workload | GPU | Prefill vs upstream | Decode t/s upstream -> fork | Decode vs upstream [95%] | Decode vs previous |
| --- | --- | ---: | --- | --- | ---: |
| [0025 masked keys](vector-attention.md), Gemma 4 E2B IT Q4_K_M, Q8_0 KV, full SWA, 8192 | GB10 | +0.04 | 91.54 -> 99.61 | +8.82 [+8.45, +9.18] | +8.82 |
| 0025, same | RTX 3080 Ti | +0.18 | 187.67 -> 208.46 | +11.08 [+10.79, +11.36] | +11.08 |
| [0024 F32 queries](q4-attention.md), Qwen3-1.7B Q8_0, Q4_0 KV, 8192 | GB10 | +0.04 | 96.35 -> 97.85 | +1.56 [+1.06, +2.06] | +1.04 |
| 0024, same | RTX 3080 Ti | -0.08 | 231.07 -> 240.85 | +4.23 [+3.73, +4.73] | +4.16 |
| [0009 MMVQ prefetch](mmvq-pdl.md), Gemma 4 E2B IT Q4_K_M, F16 KV, 1024 | GB10 | +0.71 | 109.71 -> 116.23 | +5.95 [+5.39, +6.51] | +6.17 |
| 0009, same | RTX 3080 Ti | -0.08 | 238.40 -> 238.27 | -0.06 [-0.26, +0.15] | +0.07 |
| [Quantized cache writes](cache-stores.md), Qwen3-1.7B Q8_0, Q8_0 KV, 4096 | GB10 | +3.70 | 96.74 -> 99.72 | +3.08 [+2.78, +3.38] | +0.53 |
| Cache writes, same | RTX 3080 Ti | +2.52 | 251.34 -> 255.68 | +1.73 [+1.39, +2.07] | +1.45 |
| [NVFP4 scales](nvfp4-weights.md), Llama 3.1 8B, F16 KV, 1024 | GB10 | +0.01 | 47.23 -> 47.43 | +0.42 [+0.15, +0.69] | +0.10 |
| NVFP4, Qwen3.5 4B fixture, F16 KV, 1024 | GB10 | +0.97 | 81.44 -> 82.99 | +1.90 [+1.68, +2.13] | +0.10 |
| [NVFP4 scales](nvfp4-weights.md), Llama 3.1 8B, F16 KV, 1024 | RTX 3080 Ti | +6.69 | 132.04 -> 134.03 | +1.50 [+1.20, +1.81] | +1.41 |
| NVFP4, Qwen3.5 4B fixture, F16 KV, 1024 | RTX 3080 Ti | +11.49 | 183.32 -> 202.08 | +10.24 [+9.91, +10.56] | +9.94 |

Fixed concurrency keeps C1, C2 or C4 sequences active together. Each triple gives aggregate decode throughput changes in that order, in percent. These runs have a different request schedule from the server runs. The evidence links above also report per-sequence rates and simultaneous server requests.

| Patch | Prompt | GPU | vs upstream C1 / C2 / C4 | vs previous C1 / C2 / C4 |
| --- | ---: | --- | --- | --- |
| 0025 | 8192 | GB10 | +9.36 / +15.74 / +23.63 | same |
| 0025 | 8192 | RTX 3080 Ti | +12.29 / +22.79 / +31.62 | same |
| 0024 | 8192 | GB10 | +1.66 / +1.68 / +1.50 | +0.57 / +0.44 / -0.24 |
| 0024 | 8192 | RTX 3080 Ti | +4.44 / +8.94 / +12.67 | +4.22 / +5.92 / +9.23 |
| 0009 | 4096 | GB10 | +6.10 / +10.67 / +7.71 | +6.08 / +10.76 / +8.00 |
| 0009 | 4096 | RTX 3080 Ti | -0.09 / +0.03 / +0.12 | +0.03 / +0.10 / +0.11 |
| Cache writes | 4096 | GB10 | +2.67 / +2.64 / +4.46 | +0.37 / +0.89 / +1.45 |
| Cache writes | 4096 | RTX 3080 Ti | +1.78 / +3.43 / +5.75 | +1.28 / +2.97 / +4.07 |
| NVFP4 Llama 3.1 8B | 1024 | GB10 | +0.53 / +2.45 / +2.12 | -0.05 / +2.05 / +2.45 |
| NVFP4 Qwen3.5 4B fixture | 1024 | GB10 | +1.98 / +6.16 / +6.08 | -0.09 / +5.20 / +4.80 |
| NVFP4 Llama 3.1 8B | 1024 | RTX 3080 Ti | +1.33 / +12.62 / +19.09 | +1.24 / +12.52 / +19.18 |
| NVFP4 Qwen3.5 4B fixture | 1024 | RTX 3080 Ti | +10.84 / +44.38 / +57.07 | +10.64 / +44.41 / +56.98 |

### Encoder throughput

The [no-cache mask change](encoder-masks.md) affects encoding only. The comparison packs two documents of 2048 tokens each in one EmbeddingGemma 2 BF16 call with FlashAttention. Every CUDA output matched byte for byte. The previous measured runtime was `8359f7b0f`. The separate NVFP4 change does not apply to this model.

| GPU | Calls/s upstream -> fork | Change vs upstream [95%] | Change vs previous [95%] |
| --- | --- | --- | --- |
| GB10 | 7.115 -> 9.048 | +27.16 [+25.46, +28.89] | +27.60 [+25.86, +29.37] |
| RTX 3080 Ti | 8.633 -> 13.268 | +53.69 [+49.67, +57.82] | +48.28 [+45.62, +51.00] |

### Gemma 4 audio

[Reading overlapping audio windows directly](gemma-audio.md) removes 96 CUDA launches and 36 device copies for the two segments of Garden + forecast. The Gemma 4 E2B BF16 projector produced the same embeddings. The first-logit comparison uses the Garden recording alone. Rates are calls per second.

| GPU | Workload | Upstream -> fork | Change vs upstream [95%] | Change vs previous [95%] |
| --- | --- | --- | --- | --- |
| GB10 | Two segments | 23.48 -> 24.50 | +4.35 [+3.81, +4.89] | +4.65 [+4.16, +5.14] |
| RTX 3080 Ti | Two segments | 27.57 -> 28.68 | +4.04 [+3.47, +4.61] | +4.54 [+3.64, +5.44] |
| GB10 | Through first logits | 15.64 -> 16.05 | +2.58 [+1.88, +3.29] | +1.69 [+0.38, +3.02] |
| RTX 3080 Ti | Through first logits | 19.42 -> 19.63 | +1.07 [+0.38, +1.77] | +1.59 [+0.12, +3.08] |

### Dense ternary products

On [TriLM 1.1B](ternary.md), upstream evaluated 168 ternary matrices on the CPU. Both CUDA paths keep the packed weights on device. TQ2_0 is a lossless repack of the TQ1_0 file. The table gives throughput multiples at depth 64 for prefill with one request, fixed decode at C1 / C2 / C4 and server decode with 1 / 2 / 4 simultaneous requests. Each reference ran at the same concurrency.

| GPU | Type | Reference | Prefill | Fixed decode | Server decode |
| --- | --- | --- | ---: | --- | --- |
| GB10 | TQ1_0 | Upstream | 88.59x | 12.50x / 17.79x / 21.82x | 11.40x / 17.00x / 20.28x |
| GB10 | TQ1_0 | Previous | 89.38x | 12.76x / 17.86x / 21.83x | 11.50x / 17.00x / 20.54x |
| GB10 | TQ2_0 | Upstream | 70.55x | 8.49x / 12.57x / 15.95x | 7.88x / 12.33x / 15.18x |
| GB10 | TQ2_0 | Previous | 70.56x | 8.41x / 12.56x / 15.85x | 7.82x / 11.32x / 14.68x |
| RTX 3080 Ti | TQ1_0 | Upstream | 112.68x | 16.38x / 23.06x / 26.07x | 16.24x / 21.26x / 25.85x |
| RTX 3080 Ti | TQ1_0 | Previous | 110.76x | 16.36x / 23.26x / 26.03x | 15.66x / 20.19x / 24.43x |
| RTX 3080 Ti | TQ2_0 | Upstream | 48.88x | 9.76x / 13.34x / 13.64x | 8.46x / 11.97x / 12.91x |
| RTX 3080 Ti | TQ2_0 | Previous | 53.63x | 9.76x / 12.90x / 13.52x | 8.87x / 11.77x / 14.55x |

The [CUDA-only comparison](ternary.md#what-the-direct-kernel-adds) uses the same packed weights on both sides. Direct reads avoid decoding the full matrix for each step. Across three projection shapes and both formats the throughput multiples over conversion plus cuBLAS were as follows.

| GPU | One input column | Eight input columns |
| --- | ---: | ---: |
| GB10 | 8.57x to 11.99x | 1.53x to 2.00x |
| RTX 3080 Ti | 6.59x to 11.62x | 1.88x to 2.09x |

At 512 tokens both files had the same measured perplexity. Prefill loss fell on both hosts. Forced-decode loss fell by 0.0014400 nats/token on RTX and rose by 0.0008852 on GB10. The latter uses one chunk. The CUDA path increases GPU memory use. The trial sharing weights across columns helped GB10 but lost up to 10.57% at C4 on RTX 4080 SUPER.

### Gated DeltaNet prefill

[Fuse the convolution, gates, recurrence and output norm](recurrent-prefill.md) on the CUDA MMA path. Qwen3.5-4B Q8_0 used a 4096-token prompt, 33 outputs, one request, batch and microbatch 4096 and F16 KV. The two prefill comparisons are separate paired runs. The previous fork used the text inference code of `3faaf76b9`. This change has no dependency on the Q4_0 or expert trials.

| GPU | Previous / fused prefill, t/s | Prefill vs previous, % [95%] | Prefill vs upstream, % | Decode vs previous, % | Wall vs previous, % |
| --- | ---: | ---: | ---: | ---: | ---: |
| GB10 | 4856.87 / 5912.88 | +21.743 [+21.460, +22.026] | +21.438 | -0.002 | +10.920 |
| RTX 3080 Ti | 8591.56 / 9060.33 | +5.456 [+5.264, +5.649] | +5.471 | +0.454 | +3.777 |
| RTX 4080 SUPER | 11060.47 / 12021.04 | +8.685 [+4.780, +12.735] | +10.222 | +0.694 | +5.114 |

The state and logit checks matched the reference. Perplexity matched upstream at 512 and 8192 tokens. The [multi-request intervals](recurrent-prefill.md#verdict) leave some decode changes unresolved. Both CUDA paths share a [valid-row decay limit](rough-edges.md#re-008).

### What to isolate

- **0025** (`116e95386`, concurrency in `f2d44588c`) was the first runtime change. It skips whole masked warps and reuses mask values. Skipping needs fully masked groups on the vector path. Mask reuse can help even with all keys visible. Default F16 controls saw little change. Quality held. llmp could not run this shared-KV configuration.
- **0024** (`cd0fd208b`) keeps Q in F32 and unpacks Q4_0 pairs in registers. Relative RMS error fell from 0.0131 to about 0.0000003 in the oracle. Test separately from 0025, which touches the same loop. On GB10 most of the fixed-concurrency speedup was already present. The owner accepted small losses on unchanged F16 controls.
- **0009** (`ee712b1df`) prefetches immutable weights before the PDL wait and signals completion early. It needs programmatic dependent launch support. The RTX 3080 Ti ran the fallback. Quality held. The pooled RTX two-request control at 4096 was -0.52% [-1.09, +0.06] versus the previous fork.
- **Cache writes** (`8359f7b0f`) can be tested independently of attention changes. The 1024-column, 512-row Q8_0 store was 6.53x as fast on GB10 and 4.65x on RTX against upstream. Single-request Qwen3 prefill gained 2.64% and 2.33% against the previous runtime. The GB10 single-request decode interval against that runtime includes zero change.
- **NVFP4 scales** (`4bdaee94d`) share the ordinary MMVQ kernel with 0009 and can be ported independently of PDL. The [three component trials](nvfp4-weights.md#which-parts-matter) separate conversion, paired reads and folding. Llama at four simultaneous requests gained 18.47% on RTX against upstream. The Qwen3.5 fixture fills 248 missing scales with ones. Perplexities and sample hashes matched on both models. Keep the native FP8 reads on GB10.
- **Encoder masks** (`cfdb4bb0d`) replace host token-pair checks with contiguous fills. This change is independent of CUDA kernels and leaves dense mask storage unchanged. Test local windows, scopes and document boundaries separately.
- **Ternary products** need conversion and placement support for prefill and fallbacks. Compare the direct kernel with a conversion-only build. Test TQ2_0 code 3 and large F32 inputs and sums in both formats. Check that MMVQ producer fusion excludes unsupported weight types.

## Landed correctness changes

Both passed independent review and Gemini 4 Neon review. The owner accepted the measured tradeoffs described in the linked reports.

| Change | Reproducer and result | Healthy or comparable decode vs upstream, C1 / C2 / C4 (%) |
| --- | --- | --- |
| [0006 empty softmax](empty-softmax.md) `cfca98e66` | CPU and CUDA return zero for an empty row. FLAN-T5 went from 32,128 nonfinite logits per sequence to zero. | Healthy T5, 64 source tokens. GB10 +0.02 / +0.06 / -0.07. RTX 3080 Ti +0.10 / +0.20 / -0.01. |
| [0012 mixed broadcast](mixed-broadcast.md) `843f701ca` | F32 activations with F16 weights work on CPU, CUDA and SYCL. The mixed input previously aborted on CPU and CUDA. Metis16 fixture and losslessly converted Qwen3 norm weight. | Qwen3-1.7B Q8_0 at 4096, mixed file vs upstream's original file. GB10 +0.67 / +0.17 / +0.03. RTX 3080 Ti -0.11 / -0.08 / -0.34. |

## Preliminary trials for prioritization

These scratch builds are **unmerged**. Results below are short screens unless a separate gate is recorded. The trial kernels still need independent review and phase-close quality checks. Each GPU is measured separately.

See [custom CUDA kernel trials](custom-trials.md) for matched runs, individual components, launch counts, quality and rejected variants. On GB10 the Gemma 4 bundle with ordered attention gained 46.45% prefill. Fusing GEGLU and packing its output directly brought the combined gain to 58.90%. The Qwen4 F32 bundle gained 37.87%. On RTX 3080 Ti the paired Qwen3-8B Q4_0 path gained 7.52% prefill and 0.79% / 2.48% / 2.61% decode at C1 / C2 / C4. See below for the later Q4_0 control results.

The [Gemma follow-up](custom-trials.md#gemma-expert-fusion-on-the-current-base) isolates native MXFP4 tiles (+6.88% vs tb139), adding GEGLU (+3.92% vs the tiles) and then packing Q8_1 with expert index reuse (+2.24% vs the fused projection). Combined, those three changes gained 13.57% prefill vs upstream. The separate +47.80% bundle uses earlier kernels and lost 0.45% decode vs tb139 in two blocks.

On the same GB10 model, [grouping whole expert tiles](custom-trials.md#grouped-expert-products-and-scale-lookup-on-gb10) gained 12.29% prefill over the fork. Folding the scale into the reduction gained 10.79% over np204. Combining both with dense products, shared packing, post-norm and attention gave 5727.33 t/s, up 63.77% over upstream. Decode was 0.31% below the fork. Both prompt formats matched upstream perplexity at 512 and 4096 tokens.

A [second Gemma screen](custom-trials.md#gemma-expert-products-at-two-microbatch-sizes) compared the same 4096-token prompt at two microbatch sizes. On GB10, grouping alone gained 12.02% prefill at 4096. At 512 the same build used the ordinary path (+0.01%). Native MXFP4 alone gained 7.01% at 4096 and lost 1.04% at 512. Scale lookup by expert ID helped both sizes on GB10 and on the RTX slice. The combined GB10 trial gained 34.51% prefill and lost 0.16% decode at 4096 against the earlier Q4_0 and recurrent test build.

In the [recurrent prefill repeat](custom-trials.md#revised-recurrent-kernel-on-gb10), the revised kernel alone gained 13.61% on Qwen4-35B-A3B and 22.88% on Qwen3.5-4B against upstream on GB10. Adding it to the earlier fusion stack gained 8.68% and 12.76% respectively, for combined gains of 54.99% and 23.29% vs upstream. On RTX 3080 Ti the isolated revision gained 5.18% over tb139 on Qwen3.5. The older ho161 lost 0.98% against the stack there.

The [Q4_0 pairing trial](custom-trials.md#q4_0-pairing-and-output-packing) passed its prefill target but lost Q8_0 decode and wall throughput, plus Q4_0 decode with two simultaneous requests. Keep the residual and decode packing results separate.

The [separate Q4_0 kernel](q4-projections.md) in `qt261` raised Qwen3-8B prefill at 4096 tokens by 23.47% on GB10 and 6.05% on RTX 3080 Ti against the previous fork. It lost speed at 257 and 288 tokens on both RTX GPUs. On the 3080 Ti the narrower `qt329` gained 6.00% prefill and 3.43% wall throughput at 4096, but decode fell 0.34% at that depth. Prefill at 288 tokens fell 0.25%. Hold both. D-026 accepts the same-request decode tradeoff only if the 288-token issue is fixed and all other checks pass. The [matched widths](q4-projections.md#matching-the-ordinary-tile-width) in `qg359` resolved that control. Hold for the 257 to 256 transition and separate decode losses.

[Separate decode waves](scheduling.md) cut average completion time per request by 3.57% on GB10 and 4.18% on RTX 3080 Ti for four simultaneous Qwen3-1.7B Q8_0 prompts of 4096 tokens with separate KV streams. This is a two-block screen against the same fork with its usual scheduler. Token gaps grew. The cause of longer replacement times after cancellation is unresolved. Confirm completion times with matched slots and with shared KV.

### NVFP4 decode on RTX 3080 Ti

The small-matrix path in llmp `c80403980`, `src/kernels/decode/sm86_kernels.cu` (see also `c8c9d21ba`), unpacks packed weights in registers. The trial combines an adaptation to interleaved GGUF blocks with a fused gate/up product that shares quantized activations. Only two and four columns select these paths. The trial uses spare MMA columns for small activations. See the [llmp follow-up](port-ledger.md#backport-candidates-for-llmp).

One forward and one reverse pass of `llama-batched-bench`, F16 KV, FlashAttention on, batch 2048, microbatch 512, 64 decode steps. Compare the combination on the 0025 code base with unmodified b13278. The first C1 run warmed the model. Upstream rejects the original FreedomAISVR Qwen3.5-4B NVFP4 file at `fb9f8b9e` for missing scales. Both arms use the same fixture with 248 unit scales added. The Llama 3.1-8B file is the GGUF conversion of the NVIDIA NVFP4 checkpoint.

| Model | Prompt | C1 / C2 / C4 changes (%) | C4 t/s upstream -> trial |
| --- | ---: | --- | --- |
| Qwen3.5-4B | 512 | +0.25 / +32.95 / +61.55 | 387.38 -> 625.82 |
| Llama 3.1-8B | 512 | -0.13 / +5.29 / +15.32 | 351.72 -> 405.59 |
| Qwen3.5-4B | 4096 | +0.30 / +30.61 / +56.71 | 366.98 -> 575.09 |
| Llama 3.1-8B | 4096 | -0.13 / +3.74 / +11.57 | 296.59 -> 330.90 |

At 512, the fused gate/up path alone gave +22.92% on Qwen at C4. A separate 512-token server capture showed 885 -> 693 launches in a typical C4 Qwen decode step. This includes 248 -> 0 separate scaling kernels, 64 -> 0 `quantize_q8_1` launches and 184 new MMA activation packs. One `quantize_mmq_few_q8_1` launch remained in each build. Llama went from 868 to 676 launches. These are kernel counts. They do not measure DRAM traffic. Single-sequence perplexity over four 512-token chunks with microbatch sizes 2 / 4 gave mean negative log likelihood changes of -0.00035 / -0.00033 nats per token on Qwen and -0.00081 / -0.00087 on Llama. A 1024-token Qwen screen with 96 decode steps on RTX 4080 SUPER gave -0.70% / -0.94% at C2 / C4. Check where the added work outweighs the gain before selection.

#### Fold scales and reuse activations

An alternative keeps the existing Q8_1 integer dot product. It converts the packed E4M3 scales in registers, then folds each output scale into the final store. The third trial shares the gate and up activation pack and computes SwiGLU in the same kernel. The rows below are cumulative. Each column gives aggregate decode t/s for one forward and reverse sweep at depth 1024, 64 generated tokens, F16 KV. The Qwen3.5-4B fixture has 248 missing unit scales restored. All arms use the same file.

| RTX 3080 Ti, model and changes | C1 | C2 | C4 | C8 |
| --- | ---: | ---: | ---: | ---: |
| Llama 3.1 8B, upstream | 134.76 | 229.01 | 342.84 | 449.40 |
| Convert scales in registers | 135.06 | 239.42 | 374.64 | 539.41 |
| Also fold output scales | 135.28 | 253.21 | 384.27 | 526.62 |
| Also pair gate and up at C2-C4 | 135.22 | 246.75 | 425.85 | 526.68 |
| Qwen3.5, upstream | 191.29 | 281.37 | 382.50 | 426.93 |
| Convert scales in registers | 206.08 | 363.92 | 522.28 | 704.32 |
| Also fold output scales | 206.04 | 393.64 | 552.20 | 700.66 |
| Also pair gate and up at C2-C4 | 206.06 | 383.66 | 621.18 | 701.61 |

At C4 the stack gained 24.2% on Llama and 62.4% on Qwen. Pairing lost ground to folding alone at C2. The fold lost ground to scale conversion alone at C8. A separate Qwen C4 trace of an earlier paired integer implementation counted 885 -> 573 launches, removing 248 scale passes and 32 each of the separate projections and gated activations. It still ran 64 Q8_1 packs.

On GB10 the earlier small-matrix trial on Qwen lost 21.96% at C4 (266.71 -> 208.13 t/s). Keeping the ordinary dot product and folding scales instead gave 276.57 t/s (+3.70%). Keep these paths separate when evaluating the benefit of individual changes.

### Routed prefill on GB10

One 4096-token prompt and 17 generated tokens, four paired blocks. The wide configuration uses batch and microbatch 4096. The first comparison changes both the kernel and the batch sizes from upstream defaults (2048 / 512). The second holds the sizes fixed and compares to the same scratch build without the change. The two gains overlap.

| Model and trial | Prefill t/s vs upstream defaults | Decode vs defaults | Prefill t/s vs wide control | Decode vs wide control |
| --- | --- | ---: | --- | ---: |
| Qwen4-35B-A3B, gather packed inputs and tile Q8_0 expert products | 1714 -> 2622 (+52.97%) | -0.74% | 2404 -> 2628 (+9.32%) | -0.06% |
| Gemma 4 26B A4B MXFP4_MOE, use expert IDs to read scales in the reduction | 3003 -> 3313 (+10.32%) | +3.29% | 3071 -> 3316 (+7.98%) | +0.11% |

At matched default sizes, the Qwen trial changed prefill by -0.09% [-0.45%, +0.27%] and the Gemma trial by +7.20% [+6.46%, +7.95%] against their respective scratch controls.

The Qwen decode loss versus defaults had a 95% interval of [-1.19%, -0.30%]. The matched-size interval included zero. Qwen used the 0025 code base. The Gemma control also included trial KV, Lightning Indexer and ternary changes. Keep those dependencies out of an individual claim until isolated. Smaller Gemma 4 E2B runs lost prefill throughput with a wider batch.

#### Qwen4 expert and hyperconnection fusions

The Qwen4-35B-A3B Q8_0 stack combines llmp's packed gather and expert tiles with reductions and hyperconnection (HC) operations. The HC kernels come from llmp `52d11ae8d` and the packed tiles from `c80403980`. Each row has its own unmodified llama.cpp control. Same protocol as above, with four paired blocks at each batch setting.

| Stack | Prefill t/s at matched 4096 / 4096 | Change (95% interval) | Prefill t/s vs 2048 / 512 defaults |
| --- | --- | --- | --- |
| Packed gather, expert tiles, reductions, HC fold and post, gated delta net and host checkpoint changes | 2393.54 -> 3145.45 | +31.41% [+30.75%, +32.08%] | 1706.88 -> 3144.78 (+84.24%) |
| Also keep down projections in BF16 | 2400.10 -> 3250.94 | +35.45% [+34.88%, +36.02%] | 1708.13 -> 3257.74 (+90.72%) |
| Also fuse HC preparation with expert reduction or post-processing | 2397.33 -> 3737.78 | +55.91% [+55.20%, +56.63%] | 1707.89 -> 3740.42 (+119.01%) |

The last build decoded at 50.30 vs 49.97 t/s at matched sizes. The interval included parity. Traces counted 304 combined expert and HC tiles, 312 HC and post-processing tiles and 16 initial tiles per request. These rows rank experiments only. A cancellation test exposed a sign change in the BF16 path. A nested view could read skipped rows in the HC fusion. The narrower reader check passed the alias test on RTX 4080 SUPER. Retest with the guard and full precision before selecting a patch.

### Separating history prediction from kernel gains

RTX 3080 Ti, Q8_0, one request, 1024 input and 128 output tokens. Three samples after warmup. These are llmp measurements against upstream for phase 2 attribution. The fresh prompts use distinct corpus windows, with the final 32 token IDs checked for reuse. The rates are median decode t/s.

| Model | Prompts | Upstream | llmp history off | llmp 15 history rows |
| --- | --- | ---: | ---: | ---: |
| MiniCPM5 2B | Repeated | 224.4 | 226.8 | 382.1 |
| MiniCPM5 2B | Fresh | 225.2 | 231.0 | 398.5 |
| Granite 4.2 8B | Repeated | 80.8 | 81.8 | 645.3 |
| Granite 4.2 8B | Fresh | 80.8 | 80.4 | 80.7 |

Across the whole run, including warmup, priming and one-token probes, Granite accepted 284 of 339 proposed tokens on repeated inputs and 29 of 75 on fresh windows. A kernel comparison should disable prediction on both sides. When evaluating the predictor, report both prompt patterns.

### Attention and dispatch candidates

The [attention](attention-trials.md), [MMQ](mmq-trials.md) and [dispatch](dispatch-trials.md) trials compare a candidate with its own scratch control and, where available, unmodified `a10292098`. A dash means no paired upstream result. The initial controls used the early fork `116e95386` with 0025. The 0018 control also included preliminary MMVQ prefetch and the first 0031 register-K control included prefetch and KV writes. The two later 0031 rows use `3faaf76b9` as the control, with 12 blocks against it on RTX and four on GB10. Only the incremental column isolates the trial change.

The server used one request, F16 KV, FlashAttention and normally four ABBA blocks. Brackets give paired 95% intervals. Each wide run used batch and microbatch 4096 on both sides. Other rows used 2048 / 512. DeepSeek is V4 Flash IQ2_XXS. GLM is GLM-4.7-Flash MXFP4_MOE.

| Candidate and model | GPU | Prompt / outputs | Phase | Incremental change (%) | vs upstream (%) | What still matters |
| --- | --- | --- | --- | --- | --- | --- |
| 0019 x4 index, full DeepSeek | GB10 | 12288 / 17 | Prefill | +1.91 [+1.54, +2.28] | - | Full SWA. Check Qwen4 gated delta net. |
| 0018 dense rows, GLM | GB10 | 4096 / 65 | Prefill | +4.94 [+4.44, +5.44] | +4.61 | Confirmed Qwen3 control loss blocks this build. |
| 0026 causal tiles, GLM | GB10 | 4096 / 33 wide | Prefill | +17.35 [+16.82, +17.88] | - | Verify the ordered tail when reusing a graph. |
| 0031 register K, DeepSeek four layers | RTX 3080 Ti | 8192 / 33 | Prefill | +0.89 [+0.69, +1.10] | +0.88 | Initial trial. See the [later full-model check](attention-trials.md#register-k-on-the-current-fork). |
| 0031 on `3faaf76b9`, full DeepSeek | GB10 | 8192 / 17 | Prefill | +1.18 [+1.05, +1.30] | +0.76 | Held. Operator 4.04x vs previous. The full-model interval against upstream includes zero gain. |
| 0031 on `3faaf76b9`, DeepSeek four layers | RTX 3080 Ti | 8192 / 33 | Prefill | +0.69 [+0.57, +0.82] | +0.75 | Held. Qwen3 decode and wall throughput lost 0.38% and 0.39% after confirmation. |
| 0016 whole tiles, DeepSeek four layers | RTX 4080 SUPER | 4096 / 17 wide | Prefill | +2.84 [+2.52, +3.16] | +2.81 | Two blocks. Smaller IQ2 control lost. |
| 0029 direct GLU output, Qwen3-1.7B Q8_0 | GB10 | 4096 / 33 | Prefill | +7.89 [+7.01, +8.77] | - | Recheck down layout and zero groups. |
| 0029 GLU during packing, Qwen3-8B Q4_0 | RTX 3080 Ti | 4096 / 33 | Prefill | +2.05 [+1.84, +2.26] | - | Separate gate and up projections. |
| Gate/up pairing, Qwen3-8B Q4_0 | RTX 4080 SUPER | 4096 / 17 | Prefill | +4.07 [+1.13, +7.10] | +4.26 | Two blocks. Adding direct output gave +0.75% [-0.46, +1.97] vs pairing. |
| Dense MMQ pack reuse, Qwen3-1.7B Q8_0 | RTX 4080 SUPER | 4096 / 129 | Prefill | +1.15 [+0.32, +2.00] | +1.03 | More scratch. GB10 +1.65% incrementally. |
| Two norms and residual, Gemma 4 E2B IT Q4_K_M | RTX 4080 SUPER | 4096 / 97 | Decode | +2.71 [+0.64, +4.83] | +3.17 | Explicit F32 FMA. GB10 quality open. |
| Four-tap convolution, Qwen4-35B-A3B Q8_0 | GB10 | 4096 / 17 wide | Prefill | +2.89 [+2.64, +3.13] | - | Isolate history stores from replay. |
| Absorbed MLA, GLM | GB10 | 8064 / 97 | Decode | +3.93 [+3.48, +4.38] | - | Fixed C4 lost 1.83% in 11 completed blocks. |

In a separate [three-block 0029 screen](mmq-trials.md#separate-packing-and-residual-tests-on-3faaf76b9), direct packing improved GB10 Qwen3-1.7B Q8_0 prefill by 8.33% [6.73, 9.95] against `3faaf76b9`. Adding the residual to that path cost 1.85% [0.96, 2.73]. GLU during packing improved Qwen3-8B Q4_0 prefill by 4.41% [2.42, 6.43]. All RTX 4080 SUPER intervals against the fork included parity. These runs used `llama-batched-bench` at 4096 / 17. Current-fork qualification is open.

### Dense products and architecture trials

These screens use the 0025 runtime as the control. They do not establish a gain on the current fork. Follow the linked measurements for shapes and quality checks.

| Change | Workload | GPU | Change vs control | What to verify |
| --- | --- | --- | --- | --- |
| [Two-stage Q8_0 tiles](dense-trials.md#integer-matrix-products) | Qwen3-1.7B prefill | GB10 | +18.04% | NLL increased by 0.002161. Reject this version. |
| Same | Qwen3-1.7B prefill | RTX 3080 Ti | +7.13% | NLL decreased by 0.002221. |
| [Preserve scale and partial sum order](dense-trials.md#integer-matrix-products) | Qwen3-1.7B prefill | RTX 3080 Ti / 4080 SUPER | +5.45% / +4.56% | Check GB10 and interaction with 0029. |
| [Independent Q4_K warps](dense-trials.md#few-rows-and-prefetch) | Gemma 4 E2B C4 decode, 4096 tokens | GB10 / RTX 3080 Ti | -1.35% / +9.75% | Reject this schedule. Check sharing the weight across columns. |
| [Two-stage Q4_0 cache reads](architecture-trials.md#grouped-attention-and-packed-caches) | Qwen3-8B Q4_0 decode, 17 outputs | RTX 4080 SUPER | +1.65% | Windowed operator lost speed. Compare with 0024. |
| [Vectorized casts](architecture-trials.md#encoders-and-speech) | Gemma 4 E2B BF16 projector | RTX 3080 Ti / 4080 SUPER | +2.26% / +4.23% | Isolate cast savings from encoder graph changes. |
| Same | EmbeddingGemma 2 BF16 projector | RTX 3080 Ti / 4080 SUPER | +2.33% / +3.48% | Check packed inputs independently. |

## Selecting future patches

Use the [phase-wide inventory and ranking](plan.md#order-of-work-in-every-phase) to choose the next change. Compare [absolute rates and remaining headroom](measurements.md#ranking-and-combined-throughput) on the same workload. Entries above span different builds and settings and cannot be added together.

Screen related llmp kernels, fusions and dispatch together. Use traces to verify the active path and count the work removed. Remove one component at a time from a winning bundle. Record the full result once and mark any joint dependency. A change in batch size, precision, cache policy or prompt reuse needs a matched control. Keep exploratory numbers separate until the quality and speed gates pass.
