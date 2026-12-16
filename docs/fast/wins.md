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

### What to isolate

- **0025** (`116e95386`, concurrency in `f2d44588c`) was the first runtime change. It skips whole masked warps and reuses mask values. Skipping needs fully masked groups on the vector path. Mask reuse can help even with all keys visible. Default F16 controls saw little change. Quality held. llmp could not run this shared-KV configuration.
- **0024** (`cd0fd208b`) keeps Q in F32 and unpacks Q4_0 pairs in registers. Relative RMS error fell from 0.0131 to about 0.0000003 in the oracle. Test separately from 0025, which touches the same loop. On GB10 most of the fixed-concurrency speedup was already present. The owner accepted small losses on unchanged F16 controls.
- **0009** (`ee712b1df`) prefetches immutable weights before the PDL wait and signals completion early. It needs programmatic dependent launch support. The RTX 3080 Ti ran the fallback. Quality held. The pooled RTX two-request control at 4096 was -0.52% [-1.09, +0.06] versus the previous fork.
- **Cache writes** can be tested independently of attention changes. The 1024-column, 512-row Q8_0 store was 6.53x as fast on GB10 and 4.65x on RTX against upstream. Single-request Qwen3 prefill gained 2.64% and 2.33% against the previous runtime. The GB10 single-request decode interval against that runtime includes zero change.

## Landed correctness changes

Both passed independent review and Gemini 4 Neon review. The owner accepted the measured tradeoffs described in the linked reports.

| Change | Reproducer and result | Healthy or comparable decode vs upstream, C1 / C2 / C4 (%) |
| --- | --- | --- |
| [0006 empty softmax](empty-softmax.md) `cfca98e66` | CPU and CUDA return zero for an empty row. FLAN-T5 went from 32,128 nonfinite logits per sequence to zero. | Healthy T5, 64 source tokens. GB10 +0.02 / +0.06 / -0.07. RTX 3080 Ti +0.10 / +0.20 / -0.01. |
| [0012 mixed broadcast](mixed-broadcast.md) `843f701ca` | F32 activations with F16 weights work on CPU, CUDA and SYCL. The mixed input previously aborted on CPU and CUDA. Metis16 fixture and losslessly converted Qwen3 norm weight. | Qwen3-1.7B Q8_0 at 4096, mixed file vs upstream's original file. GB10 +0.67 / +0.17 / +0.03. RTX 3080 Ti -0.11 / -0.08 / -0.34. |

## Preliminary trials for prioritization

These scratch builds have **no acceptance decision**. Results below are short screens. They have no independent review or phase-close quality result. Each GPU is measured separately.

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

### Routed prefill on GB10

One 4096-token prompt and 17 generated tokens, four paired blocks. The wide configuration uses batch and microbatch 4096. The first comparison changes both the kernel and the batch sizes from upstream defaults (2048 / 512). The second holds the sizes fixed and compares to the same scratch build without the change. The two gains overlap.

| Model and trial | Prefill t/s vs upstream defaults | Decode vs defaults | Prefill t/s vs wide control | Decode vs wide control |
| --- | --- | ---: | --- | ---: |
| Qwen4-35B-A3B, gather packed inputs and tile Q8_0 expert products | 1714 -> 2622 (+52.97%) | -0.74% | 2404 -> 2628 (+9.32%) | -0.06% |
| Gemma 4 26B A4B MXFP4_MOE, use expert IDs to read scales in the reduction | 3003 -> 3313 (+10.32%) | +3.29% | 3071 -> 3316 (+7.98%) | +0.11% |

At matched default sizes, the Qwen trial changed prefill by -0.09% [-0.45%, +0.27%] and the Gemma trial by +7.20% [+6.46%, +7.95%] against their respective scratch controls.

The Qwen decode loss versus defaults had a 95% interval of [-1.19%, -0.30%]. The matched-size interval included zero. Qwen used the 0025 code base. The Gemma control also included trial KV, Lightning Indexer and ternary changes. Keep those dependencies out of an individual claim until isolated. Smaller Gemma 4 E2B runs lost prefill throughput with a wider batch.

## Selecting future patches

Screen related llmp kernels, fusions and dispatch together. Use traces to verify the active path and count the work removed. Remove one component at a time from a winning bundle. Record the full result once and mark any joint dependency. A change in batch size, precision, cache policy or prompt reuse needs a matched control. Keep exploratory numbers separate until the quality and speed gates pass.
