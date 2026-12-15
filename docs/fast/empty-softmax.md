# Empty softmax rows, patch 0006

Measured 2026-12-15 on GB10 (spark) and RTX 3080 Ti. Upstream is `a10292098` and the previous fork is `f2d44588c`. The source is llmp `02315a7c5dabfb58d5e14034b24ae576c97101c3`, `third_party/patches/ggml/0006-llmp-softmax-empty-rows.patch` (ggml MIT and owner's code under MIT per D-006).

## Reproduction

When every score and any attention sink equal negative infinity, subtracting the maximum gives NaN. The required output is an exact zero row. A finite sink alone absorbs all probability. A visible key tied with a sink still gets half the probability. The fork uses a finite shift and a nonzero initial divisor for the empty row on CPU and CUDA. This avoids computing an invalid difference. llmp checks for finite maxima at each CUDA output store, which also maps unrelated nonfinite inputs to zero.

Build with the [baseline settings](measurements.md#builds). Run `test-backend-ops test -b CUDA0 -o SOFT_MAX` and select the new cases with `-p 'empty=1'`. They cover F16 and F32 masks, sinks, in-place operation and two unmasked widths large enough for the cooperative kernels. The previous libraries failed all seven. The candidate passed 248/248 on each GPU. The CPU reference and GPU must each match the expected probabilities. The new tests run on the CPU and CUDA family only. Metal and Vulkan still subtract a negative-infinity maximum in their short-row kernels. Revisit the test scope when those kernels handle empty rows.

Use `google/flan-t5-small` at `0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab`, converted with `python3 convert_hf_to_gguf.py flan-t5-small --outtype f32` (GGUF SHA-256 `fd73071d749195e6f59731d6daaf94a9d57530dc3f35cebb58461184e22fdf3b`). F32 avoids a separate F16 overflow observed in the last encoder FFN on RTX 4080 SUPER.

Use the batch API directly. The server supports one encoder-decoder slot. Set unified KV, two sequences, context 512, batch and microbatch 256, two CPU threads, no pooling and FlashAttention disabled. Encode sequence 0 with token IDs `71 + 2*i` starting at position 0 and EOS 1 as the last token. For each length 4, 8, 32, 37 and 64, decode both sequences together at position 0 with the decoder start token. Sequence 1 has no encoder keys. Inspect the cross-attention softmax tensors in the evaluation callback and read both logit rows after synchronization.

On both hosts the previous fork produced 32,128 nonfinite logits in **each** sequence on both CPU and CUDA. The candidate gave finite logits for both, 48 exact zero rows across eight layers for the empty sequence and probability sums within 0.00001 of one for the other sequence. These results held at all five lengths. llmp has no matching FLAN-T5 mapping.

## Throughput

For healthy inputs, use the same weights and API with four slots, context 1024, 64 source tokens per sequence (add `5*seq` to non-EOS IDs) and 96 synchronized decoder steps. Use the start token then `10 + 96*seq + step`. Clear memory between runs. Discard one warm run and average eight runs, timing 16 encodes per run for the encoder mean. Request logits throughout. The combined rate counts one encode plus the decoder steps. Use the [paired block rule](measurements.md#verdict) on the three rates for each concurrency. GB10 used four blocks and RTX used twelve. Entries are upstream / candidate tokens/s. The preceding CUDA change only affects FlashAttention, which is disabled here.

| GPU | Active | Encoder | Decoder total | Decoder per sequence | Decoder change, 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| GB10 | 1 | 56624 / 56565 | 824.57 / 824.75 | 824.57 / 824.75 | +0.02% [-0.17, +0.21] |
| GB10 | 2 | 76716 / 76790 | 1546.46 / 1547.34 | 773.23 / 773.67 | +0.06% [-0.12, +0.23] |
| GB10 | 4 | 69469 / 69287 | 2618.63 / 2616.84 | 654.66 / 654.21 | -0.07% [-0.89, +0.76] |
| RTX | 1 | 56388 / 56461 | 1089.75 / 1090.82 | 1089.75 / 1090.82 | +0.10% [-0.41, +0.61] |
| RTX | 2 | 70226 / 70463 | 1822.02 / 1825.70 | 911.01 / 912.85 | +0.20% [-0.43, +0.83] |
| RTX | 4 | 61599 / 61652 | 3140.88 / 3140.58 | 785.22 / 785.15 | -0.01% [-0.29, +0.27] |

All intervals include parity. Other negative means were GB10 encoder C1 -0.10% [-0.31, +0.11] and C4 -0.26% [-0.64, +0.12], GB10 combined C4 -0.07% [-0.88, +0.74] and RTX combined C4 -0.01% [-0.29, +0.28].

## Controls

Run [the small matrix](measurements.md#speed) with `--before "$before" --upstream "$upstream" --gate`, plus [batched decode](measurements.md#decode-concurrency) on Qwen3. The table gives upstream / candidate tokens/s. All speed intervals cleared the 0.98 lower bound.

| GPU | Model | pp1024 | tg1024 | pp4096 | tg4096 |
| --- | --- | ---: | ---: | ---: | ---: |
| GB10 | Qwen3 | 14181 / 14076 | 107.86 / 109.17 | 13754 / 13655 | 93.13 / 93.72 |
| GB10 | Gemma 4 | 19823 / 19878 | 111.22 / 111.12 | 24721 / 24570 | 107.94 / 108.10 |
| RTX | Qwen3 | 20916 / 20862 | 284.49 / 283.27 | 19006 / 19001 | 251.10 / 251.91 |
| RTX | Gemma 4 | 23688 / 23694 | 236.05 / 236.82 | 29194 / 29144 | 231.89 / 232.46 |

Negative means with 95% intervals, in percent. For each group the values follow pp, tg, wall order, omitting positive means.

| Reference | GPU | Model | At 1024 | At 4096 |
| --- | --- | --- | --- | --- |
| Previous fork | GB10 | Qwen3 | pp -0.459 [-0.906, -0.009], tg -0.09 [-0.27, +0.09], wall -0.11 [-0.29, +0.07] | pp -0.30 [-0.84, +0.25], tg -0.01 [-0.20, +0.18], wall -0.08 [-0.33, +0.16] |
| Previous fork | RTX | Qwen3 | tg -0.01 [-0.77, +0.75], wall -0.03 [-0.67, +0.62] | - |
| Previous fork | RTX | Gemma 4 | pp -0.23 [-0.86, +0.41] | pp -0.06 [-0.36, +0.23] |
| Upstream | GB10 | Qwen3 | pp -0.74 [-1.67, +0.20] | pp -0.72 [-1.56, +0.13] |
| Upstream | GB10 | Gemma 4 | tg -0.09 [-0.61, +0.43], wall -0.12 [-0.68, +0.45] | pp -0.61 [-1.77, +0.56] |
| Upstream | RTX | Qwen3 | pp -0.26 [-0.77, +0.26], tg -0.43 [-1.50, +0.65], wall -0.48 [-1.52, +0.57] | pp -0.03 [-0.70, +0.65] |
| Upstream | RTX | Gemma 4 | - | pp -0.17 [-0.67, +0.32] |

GB10 Qwen3 pp1024 against the previous fork was 14234 / 14169 tokens/s after twelve blocks. The interval lies just below parity. The baseline trace for this FlashAttention control shows no standalone CUDA softmax kernels. The owner approved this specific cost on 2026-12-15 under D-019, conditional on the remaining checks and reviews passing.

Qwen3 batched decode at 4096, previous fork / candidate in tokens/s. All intervals included parity.

| GPU | Active | Aggregate | Per sequence | Change, 95% interval |
| --- | ---: | ---: | ---: | ---: |
| GB10 | 1 | 96.83 / 96.86 | 96.83 / 96.86 | +0.03% [-0.14, +0.20] |
| GB10 | 2 | 154.03 / 154.12 | 77.01 / 77.06 | +0.06% [-0.49, +0.62] |
| GB10 | 4 | 230.09 / 230.29 | 57.52 / 57.57 | +0.09% [-0.53, +0.71] |
| RTX | 1 | 264.69 / 264.38 | 264.69 / 264.38 | -0.12% [-0.29, +0.06] |
| RTX | 2 | 442.83 / 442.51 | 221.42 / 221.25 | -0.07% [-0.27, +0.12] |
| RTX | 4 | 638.31 / 638.21 | 159.58 / 159.55 | -0.02% [-0.26, +0.22] |

On both GPUs `quality.py --attention` gave identical perplexity to four decimals for both controls over four 512-token chunks and one 8192-token chunk. Adding `--decode` gave identical single-row perplexities at 512 and 8192 tokens. GB10 measured 15.1919 and 36.2456 for Qwen3 and 67.3266 and 233.6838 for Gemma 4. RTX measured 15.2372 and 36.2152 for Qwen3 and 66.7834 and 233.3124 for Gemma 4. The scoped test binary repeated 248/248 on CUDA, ran 7/7 directly on CPU and failed 7/7 against the original libraries. All ten runnable `test-llama-archs` cases passed with seed 17, including T5. T5 encoder-only was skipped. CTest passed all three checks including the fixture for `test-fp8-kv` and `test-kv-cache`.
