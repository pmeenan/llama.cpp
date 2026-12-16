# CUDA decode workloads

The trace survey found all 21 weight formats from llmp's `mmvq_rows.cu` in single-slot decode. The speed trials below rule out several broad changes. The [ledger](port-ledger.md#decode-products) tracks the remaining work. There is no change to runtime dispatch in this survey.

## How to read the counts

Source is llmp `02315a7c5`, under `src/kernels/`. The 18 types in `ggml/vecq.cu` also appear in `ggml/mmvq_rows.cu`, which adds IQ1_S, Q2_0 and NVFP4. The fork's `ggml/src/ggml-cuda/mmvq.cu` handles those 21 plus Q1_0 and IQ1_M. Other paths, including `mmq-few.cu`, can take precedence.

Use the [paired request profiles](measurements.md#attribution). At the same prompt depth, subtract the launches for a one-token response from those for a longer response, then divide by the number of extra tokens. Match the device, model, build and kernel arguments before subtracting. This removes prompt work and counts launches per additional token. A fused pair counts once. Summed kernel durations can overlap.

The survey used 44 completed captures across the engines and excluded an interrupted TriLM capture. The table gives selected llama.cpp counts on the RTX 3080 Ti. These include upstream, the fork with 0025 and experimental builds identified below. The counts establish which products a workload exercises. A new schedule still needs its own dispatch check, including at C2 and C4.

| Model and weights | Prompt tokens | Selected weight types and launches per added token |
| --- | ---: | --- |
| Qwen3-1.7B Q8_0 | 4096 | 169 Q8_0 |
| Gemma 4 E2B Q4_K_M | 4096 | 147 Q4_K and 24 Q6_K |
| Qwen3-8B Q4_0, MMQ epilogue trial | 4096 | 212 Q4_0 and 4 Q4_1 |
| Nemotron Nano 9B v2 Q4_K_M | 512 | 74 Q5_0, including 27 state-space input projections |
| Gemma 4 26B A4B MXFP4_MOE, 12 layers | 8192 | 12 MXFP4 and 12 Q5_1 |
| Gemma 4 31B UD-IQ2_XXS | 512 | 281 IQ2_XXS, 50 IQ3_XXS, 7 Q2_K, 6 IQ2_S, 6 IQ3_S and 1 Q3_K |
| Inkling 2 Mini IQ3_S, 18 stored blocks | 512 | 6 IQ2_XS, 3 IQ1_S, 3 Q2_0, 39 IQ4_NL, 13 IQ4_XS and 34 Q5_K |
| Qwen3.5-4B, unit-scale NVFP4 fixture | 1024 | 216 NVFP4 |

Mistral 7B Instruct v0.3 gives 124 IQ1_M or 124 IQ1_S launches at depth 512 depending on the file. Bonsai 27B gives 433 Q1_0 or 433 native Q2_0 launches at 8192. Keep native Q2_0 separate from the older PQ2_0 layout. The [direct TriLM kernels](ternary.md) give 168 TQ1_0 or 168 TQ2_0 launches at 512. The survey has no weight result for Q8_1, Q8_K or F8_E4M3. Activation and KV measurements answer different questions.

### Device and model differences

- Qwen3-1.7B uses llmp's I16 path on both hosts. Each added token has 113 preparations, 141 dots and 28 fused GLUs. The Q8 block-row kernel ran only outside the measured requests. Gemma 4 E2B has 15 sibling grids in llmp on each device. Its 35 fused Q4_K launches use MMA on GB10 and scalar warps on RTX.
- On the full DeepSeek V4 Flash IQ2_XXS at 8192, GB10 runs 43 fused IQ2_XXS and 43 Q2_K launches per token on the fork with 0025. These take 6.323 and 3.628 ms in summed kernel time. The four-layer RTX slice gives four calls of each type. The same full-model trace has 21 F16 calls with 8192 output rows taking 1.571 ms in total.
- On the full Qwen4-35B-A3B Q8_0 at 4096, upstream on GB10 has 41 BF16 calls with 8192 rows and 40 with 260 rows per token. They take 0.834 and 0.844 ms. The eight-layer RTX slice at 8192 has nine and eight respectively. The two projections have dot lengths of 256 and 8192.

## Dispatch trials

These measurements compare a trial to `f2d44588c` (unmodified `a10292098` plus the 0025 runtime change). Ratios are trial throughput divided by the earlier fork's throughput. Use [the fixed-concurrency benchmark](measurements.md#decode-concurrency) with separate prompts at depth 4096, F16 KV and the generation lengths below. The intervals are paired 95% intervals over interleaved blocks.

| Change | GPU | Generated | Blocks | C1 | C2 | C4 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Dense Q4_K few-row MMQ, Gemma 4 E2B | GB10 | 128 | 4 | 1.00121 | 1.10181 | 1.07484 |
| Same trial | RTX 3080 Ti | 128 | 4 | 1.00088 | 0.94699 | 1.12327 |
| Separate L2 prefetch stream, Qwen3-1.7B | GB10 | 64 | 4 | 0.98594 | 0.97126 | 0.98252 |
| I16 producer and schedule, Qwen3-1.7B | GB10 | 64 | 12 | 0.99243 | 1.00844 | 0.98436 |

**Q4_K.** The trial allowed the existing few-row MMQ for dense dots of length at least 512 at two to four columns. RTX C2 lost speed [0.94296, 0.95104]. A narrower four-column trial missed the quality bound on RTX. With four 512-token chunks and microbatch four, perplexity rose from 126.4556 to 126.7118 against upstream (+0.0020240 nats/token). Keep the original dispatch while testing alternatives that preserve the reduction order.

**L2 prefetch.** Adapted from `ggml/l2_prefetch.cu`. Two blocks on a separate stream prefetched the immutable output projection weights during attention. GB10 C2 lost speed [0.96654, 0.97602]. This rules out that schedule. Inline prefetch during a weight multiply and prefetch during an expert scan have different overlap opportunities.

**I16.** The combined activation preparation and product schedule from the `decode/i16_products.cu` study lost speed at C1 [0.99146, 0.99340] and C4 [0.98102, 0.98770]. Keep the current route. The direct F32 input kernel in `decode/decode_q8_0.cu` needs a separate evaluation.

### Operator screens

These are exploratory results from modified CUDA `test-backend-ops perf` drivers with two interleaved blocks. Some large quantized inputs repeat a slab of packed weights to reduce setup time. Only summaries were available for the GB10 operator results below. K is dot length and M is the number of output rows. C is the number of input columns. Check the trace for the actual width.

| Change and shape | GB10 | RTX 3080 Ti |
| --- | ---: | ---: |
| Two independent warps, four rows each, Q4_K K1536 M12288 C4 | 1.37766 | 1.37709 |
| Same schedule, Q8_0 K6144 M2048 C1 | 0.72950 | 0.93968 |
| Fused SwiGLU, Q4_0 K4096 M12288 C4 | 1.08829 | 1.08425 |
| Four-warp stream, BF16 K256 M8192 C1 | 3.64534 | 1.70106 |
| Four-warp stream, FLAN-T5 F16 K512 M32128 C1 | 1.21425 | 2.06790 |

Changing just the Q8_0 geometry to K2048 M6144 gives 1.69416 [1.41547, 2.02771] on GB10, versus [0.58813, 0.90486] for the losing shape above. The same fusion change loses on GB10 with GEGLU at Q4_K K1536 M6144 C4 (0.76946 [0.76645, 0.77248]). Do not use either change unconditionally. The floating-point trial changes F16 accumulation. It needs a separate accuracy check and a longer-row control.

### Remaining work

- Test inline L2 hints on Q2_K, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S. Eight lanes process a 256-element block. Four warps cover 16 blocks or 4096 elements per iteration. A hint two iterations ahead needs K above 8192. Gemma 4 31B has 60 down projections at K21504 and ten IQ2_XXS attention outputs at K16384. Short expert rows need a different schedule.
- Check routed products with shared and disjoint expert IDs. Include enough unused experts to reach the sparse scan. Test grouped products, sibling grids, one-column fused MMA, 9-16 columns and GLU output packing separately.
- Check the remaining low-bit products in `decode/decode_iq1.cu`, the floating-point vector paths and their fallbacks. Report model speed and quality for the selected paths before accepting any change.
