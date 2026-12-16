# CUDA attention at head width 192

**Park 0008.** Multi-row MMA and single-row vector attention were both faster than upstream with FlashAttention disabled on a widened test model. The single-row path reduced arithmetic error. The multi-row path increased it. The vector trial missed two individual checks against the [NLL bound](measurements.md#quality). Twelve longer passages on a third GPU did not show a sustained loss. Revisit when there is a native workload for these configurations.

## Applicability

Source at llmp `02315a7c5` is `third_party/patches/ggml/0008-llmp-fattn-d192.patch` plus the selection and instantiation in `src/kernels/ggml/{fattn.cu,fattn_mma_common.cu,fattn_mma.cu}` (RE-060). These experiments kept all code out of the fork. The patch supplies tiles for equal 192-wide keys and values, enables group-one MMA at 8 and 32 query columns, and bounds the last vector iteration. The tail matters for a 128-thread block writing 192 channels. Existing vector instantiations do not include 192.

Upstream `a10292098` already supports eligible 192/128 attention with grouped queries. A model with 192 query channels can use a different value width or absorb a projection and attend in the latent space. We found no native 192/192 case in 92 local model records. This inventory is incomplete.

For a test workload, start with `bartowski/Llama-3.2-1B-Instruct-GGUF@067b946c`, Q4_K_M. In all 16 layers keep 32 query heads and 8 KV heads. Set key, value and RoPE widths to 192. Unpack Q and the attention output projection to F32. Preserve active K and V rows byte for byte in their original quantized types. Move each adjacent Q/K pair and its frequency to three times its old pair index and multiply Q by sqrt(3) before rounding to F32 to compensate for the new scale. Move V channel i of KV head g and the matching output projection column to `3*i + g%3` within each corresponding head. Zero unused channels and use unit frequency factors there. This preserves the intended attention calculation in real arithmetic. Check both builds with the same converted file (SHA-256 `1d066e520c25344433af771303b0661a2be9e6890406c5ff632e0594bfee3e3b`).

## Throughput

The trial builds include the code of `cd0fd208b` and the preliminary 0009 prefetch experiment. Use the [Release builds and corpus](measurements.md) with F16 KV. Force FlashAttention off on upstream to keep attention on the GPU, and on for each trial. Upstream with FlashAttention forced on falls back to CPU attention for this geometry. These four-block ABBA screens compare whole configurations. They do not isolate 0008 against the preceding fork or measure automatic selection.

Both trials use MMA for prefill. The vector trial selects the bounded vector path for one masked query with a padded KV extent. Use `bench.py --depth 1024 --gen 33` for single-slot prefill and decode and `batched.py --depth 1024 --gen 32` for aggregate fixed-concurrency decode, with the FlashAttention override above. Ratios are trial over upstream.

| Host | Single row | Prefill | Decode | C1 | C2 | C4 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| GB10 | MMA | 1.3533 | 0.9430 | 0.9440 | 0.9160 | 0.7953 |
| GB10 | Vector | 1.3591 | 1.0519 | 1.0520 | 1.0675 | 1.1120 |
| RTX 3080 Ti | MMA | 1.0724 | 0.8864 | 0.8876 | 0.8002 | 0.7531 |
| RTX 3080 Ti | Vector | 1.0558 | 1.0653 | 1.0933 | 1.1381 | 1.2470 |

Rates below are aggregate tokens/s with per-sequence rates in parentheses. Each pair lists upstream and trial in that order.

| Host | Single row | C1 | C2 | C4 |
| --- | --- | ---: | ---: | ---: |
| GB10 | MMA | 84.84 / 80.09 | 159.78 / 146.36 (79.89 / 73.18) | 269.88 / 214.63 (67.47 / 53.66) |
| GB10 | Vector | 84.80 / 89.21 | 159.82 / 170.61 (79.91 / 85.31) | 269.41 / 299.59 (67.35 / 74.90) |
| RTX 3080 Ti | MMA | 256.14 / 227.34 | 441.10 / 352.98 (220.55 / 176.49) | 672.33 / 506.36 (168.08 / 126.59) |
| RTX 3080 Ti | Vector | 253.73 / 277.41 | 436.59 / 496.90 (218.29 / 248.45) | 663.85 / 827.82 (165.96 / 206.95) |

At C4 the vector ratio had a 95% interval of 1.10485 to 1.11922 on GB10 and 1.22117 to 1.27336 on RTX 3080 Ti. Every fixed-concurrency interval was above 1 for vector and below 1 for MMA. Offering only vector support also carries a risk. The automatic probe in `src/llama-context.cpp` uses a single token per sequence to choose FlashAttention for the context, including later multi-row calls.

## Quality

Use `quality.py --attention --decode` with FlashAttention on for both sides. The vector trial on RTX 3080 Ti changed NLL by -0.000114 and -0.000056 nats/token with microbatch 512 at context 512 and 8192, and -0.001951 and +0.001284 with microbatch 1. The last result was 46.3026 to 46.3621 perplexity. On GB10 the short checks were -0.000073 and +0.004261 respectively. The GB10 vector screen stopped at the short checks. With single-row MMA the GB10 forced-decode deltas were +0.004444 and -0.000654.

For a larger sample, run `llama-perplexity -ngl all -fa on --fit off -ctk f16 -ctv f16 -c 8192 -b 512 -ub 1 --chunks 12 --ppl-output-type 1 -t 8 -tb 8` on RTX 4080 SUPER with the same fixture and corpus. Also run with `-ub 512` and repeat upstream with `-fa off`. Recover passage means by differencing the cumulative mean NLL times the number of equal-length passages. The table gives paired means and two-sided Student intervals across the 12 passages. Contiguous passages can be correlated.

| Vector trial | Upstream FA | Mean delta NLL | 95% interval |
| --- | --- | ---: | ---: |
| Microbatch 1 | On | -0.000064 | [-0.000505, +0.000377] |
| Microbatch 1 | Off | -0.000075 | [-0.000656, +0.000506] |
| Microbatch 512 | On | -0.000157 | [-0.000526, +0.000212] |
| Microbatch 512 | Off | +0.000509 | [-0.000061, +0.001079] |

The first forced-decode passage against FA on gave +0.001428. Eight of the twelve improved. Keeping all passages gave perplexity 37.1440 to 37.1416. This diagnostic leaves the original per-case decisions intact.

Capture actual inputs at 512, 4096 and 8192 keys. Sample layer 7 for prefill and layers 0, 7 and 15 when decoding the last token again. Replay the CPU and CUDA operations on identical tensors and compare 288 output rows per mode with an FP64 reference using the original F32 queries and scale. Relative RMS errors were as follows.

| Host | Mode | Upstream CPU | Trial MMA | Trial vector |
| --- | --- | ---: | ---: | ---: |
| GB10 | Prefill | 8.64e-7 | 1.15e-3 | - |
| GB10 | Decode | 3.40e-7 | 7.13e-4 | 1.50e-7 |
| RTX 3080 Ti | Prefill | 7.97e-7 | 2.04e-3 | - |
| RTX 3080 Ti | Decode | 3.53e-7 | 6.50e-4 | 1.59e-7 |

The vector trial passed 289 targeted `FLASH_ATTN_EXT` cases on RTX 3080 Ti. Compute Sanitizer memcheck reported no errors on 12 cases on each target GPU, including 192/128 and 192/192 at 512 keys with one and nine queries.
