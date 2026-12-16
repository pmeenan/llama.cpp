# Activation precision with FP4 weights

**Keep upstream activation selection.** Q8_1 reduced perplexity on Llama and Gemma. Prefill throughput fell 6.5% to 50.4% in the Q8_1 comparisons and 4.2% to 10.4% with generic MXFP8 MMQ. The routed pipeline lost up to 17.7%. MXFP8 also missed the GPT-OSS quality bound.

The source is llmp `02315a7c5dabfb58d5e14034b24ae576c97101c3`, ggml `90cbf22e`, under `third_party/patches/ggml/` (ggml MIT, owner's contributions under MIT on port per D-006). Upstream is `a10292098`. The fork reference is `116e95386` (upstream plus 0025). The harness update at `f2d44588c` left that code unchanged. The trials here are diagnostics.

## Scope

- `0001-llmp-adaptations.patch` guards the MMQ and MMVQ padding clears for llmp's externally backed weights with no backend buffer. The llama.cpp callers in `ggml-cuda.cu` and `fusion.cu` pass graph weights. `ggml_backend_tensor_alloc` sets the buffer and `ggml_backend_view_init` inherits it. Dense dispatch already calls `ggml_backend_buffer_get_usage` before either kernel. No supported fork caller with a missing weight buffer was found by inspection. Skip these guards.
- The other 0001 experiment used `GGML_CUDA_MMQ_PREC=q8` to exercise Q8_1 activations on MXFP4 and NVFP4 weights. This overrides graph requests. The llmp policy preserves explicit Q4, so the override tests the arithmetic choice only.
- `0015-llmp-mxfp8-activations.patch` supplied the mixed MMA and quantizer. The trial selected MXFP8 in full MMQ only for MXFP4 weights, Blackwell MMA, automatic precision and F32 or BF16 input aligned to four elements at the base and higher strides. It retained explicit Q4 and Q8, NVFP4, MMVQ and few-row dispatch. The prototype used a private template tag for F8. Each group of 32 E4M3 activations shared a UE8M0 scale rounded up from the maximum absolute value divided by 448. The MMA used E2M1 weights and F32 accumulators. In llmp, the caller explicitly requests F8 and verifies the loaded image. This trial asked whether it could be the default for eligible GGUF products.
- `0028-llmp-mxfp4-f8-occ2.patch` raised the launch bound from one to two blocks per SM for valid MXFP8 tiles of width J <= 64. The Stream-K grid stayed the same. Actual residency was not measured.

## Arithmetic and quality

Use the [baseline corpus, CUDA builds and GGUF files](measurements.md) for Llama 3.1 8B Instruct NVFP4 and Gemma 4 26B A4B IT MXFP4_MOE. GLM is `unsloth/GLM-4.7-Flash-GGUF@0d32489e/GLM-4.7-Flash-MXFP4_MOE.gguf`. GPT-OSS is `ggml-org/gpt-oss-20b-GGUF@ef9b12f2/gpt-oss-20b-MXFP4.gguf`.

Perplexity used the first four 512-token M3 chunks, batch and microbatch 512, flash attention and F16 KV. Q8_1 used unmodified upstream in both arms, with auto then q8. MXFP8 used upstream auto then the fork with 0015. Each delta is log(candidate PPL / reference PPL) in nats/token. The limit is +0.001 per case.

| Activations | Model | Reference PPL | Candidate PPL | Delta NLL |
| --- | --- | ---: | ---: | ---: |
| Q8_1 | Llama | 23.7272 | 23.3496 | -0.0160422 |
| Q8_1 | Gemma | 6264.9644 | 5580.4081 | -0.1157110 |
| MXFP8 | Gemma | 6264.9644 | 5550.4587 | -0.1210923 |
| MXFP8 | GLM | 17.1551 | 16.4663 | -0.0409796 |
| MXFP8 | GPT-OSS | 36.7496 | 38.2637 | +0.0403743 |

On 0015, `test-backend-ops test -b CUDA0 -o MUL_MAT,MUL_MAT_ID -p 'type_a=mxfp4,.*(k=(256|512|1024|2048|3072|4096),|type_b=bf16)'` passed 77 dense and 103 indexed cases, including BF16 input and skipped expert IDs. The 36 unsupported F16 cases are excluded. The upstream Blackwell tolerance allows NMSE up to 0.02 and the CPU MXFP4 dot uses Q8_0 activations. These checks cannot establish an arithmetic improvement. We did not check standalone dots against a high-precision reference, test explicit Q4/Q8 on 0015 or validate these rejected prototypes on RTX 3080 Ti. That GPU lacks the Blackwell MMA instructions used in the changed path. Adding 0028 to 0015 reproduced all three MXFP8 perplexities to four decimals.

## Single-slot throughput

On `spark` (GB10), use four warmed ABBA blocks of `bench.py --depth 4096 --gen 33 --batch 2048 --ubatch 512` with the baseline CUDA server settings and M3 corpus. Decode times the last 32 greedy tokens. The Q8_1 pair used upstream auto and a separate `build/bin` with q8. The latter comparison spans builds and cannot isolate the override. The 0015 pair used the fork and the fork plus 0015. The 0028 pair used 0015 and 0015 plus 0028.

Rates give reference / candidate tokens/s. Ratios are candidate / reference with paired 95% intervals. Wall includes prompt and generation. These exploratory runs check for losses. They have no predeclared gain target.

| Trial | Model | Prefill | Prefill ratio | Decode | Decode ratio | Wall ratio |
| --- | --- | --- | --- | --- | --- | --- |
| Q8_1 | Llama | 6658 / 3306 | 0.4965 [0.4940, 0.4990] | 43.05 / 42.91 | 0.9968 [0.9926, 1.0009] | 0.6849 [0.6823, 0.6875] |
| Q8_1 | Gemma | 3018 / 2820 | 0.9345 [0.9314, 0.9377] | 55.24 / 55.14 | 0.9982 [0.9949, 1.0015] | 0.9527 [0.9499, 0.9556] |
| 0015 | Gemma | 3019 / 2838 | 0.9399 [0.9330, 0.9467] | 56.28 / 56.31 | 1.0004 [0.9979, 1.0030] | 0.9570 [0.9522, 0.9618] |
| 0015 | GLM | 2352 / 2254 | 0.9584 [0.9538, 0.9629] | 58.94 / 58.80 | 0.9975 [0.9934, 1.0017] | 0.9673 [0.9645, 0.9701] |
| 0015 | GPT-OSS | 4735 / 4245 | 0.8964 [0.8945, 0.8983] | 79.97 / 79.92 | 0.9993 [0.9971, 1.0016] | 0.9268 [0.9252, 0.9283] |
| 0028 | Gemma | 2824 / 2795 | 0.9894 [0.9812, 0.9978] | 56.31 / 56.28 | 0.9995 [0.9935, 1.0056] | 0.9922 [0.9873, 0.9972] |
| 0028 | GLM | 2255 / 2278 | 1.0104 [1.0067, 1.0142] | 58.91 / 58.71 | 0.9967 [0.9905, 1.0029] | 1.0071 [1.0054, 1.0088] |
| 0028 | GPT-OSS | 4256 / 4406 | 1.0353 [1.0308, 1.0397] | 79.73 / 79.78 | 1.0006 [0.9913, 1.0100] | 1.0248 [1.0214, 1.0282] |

Every Q8_1 and 0015 prefill and wall upper limit fell below the [0.98 regression bound](measurements.md#verdict). Adopting a slowdown for quality requires owner approval. All eight decode intervals in the table included 1.00. The 0028 comparisons cleared 0.98 against 0015, with a resolved prefill loss on Gemma. Gains on GLM and GPT-OSS are relative to 0015 alone. No pair here compares 0015 plus 0028 directly to the fork.

The 0015 trace failed after timing because the shell did not export the model path. A separate Nsight Systems trace on 0028 confirmed Gemma dispatch at depth 1024. Each warmed request launched 58 MXFP8 scatter quantizers (layout 3) and 58 `mul_mat_q` kernels (type 39, J = 32, precision 0, 128 registers/thread and 44,160 bytes of dynamic shared memory per block). Summed times averaged 4.225 and 113.373 ms respectively over two one-token requests. Both 17-token requests had the same counts.

Use separate [Release builds](measurements.md#builds) with their own libraries. For the Q8_1 comparison set `GGML_CUDA_MMQ_PREC=auto` for upstream and `GGML_CUDA_MMQ_PREC=q8` for the separate build. The comparison wrapper sets the environment for each server process separately. For 0015 and 0028 leave precision on auto. Run `quality.py` against upstream for both MXFP8 variants and time each pair with `--before` and `--fast` on cores 15-19.

## Routed products

Test the other implementation in llmp's `src/kernels/ggml/mxfp4_mxfp8_mma.cu` separately from 0028. Reuse the MXFP8 conversion and expert lists from the 0015 build, then pipeline loads of the original weight blocks for eligible routed products with F32 output. The two builds used the same tile rule. A comparison of the applied patches found that the intended change to the routing estimate was missing. They differ by an include of `<algorithm>` and both use the rounded-up mean. Count the second run as a repeat. Run each against the fork with the same 4096-token settings. Each cell gives the prefill ratio against the fork and its paired 95% interval.

| Trial | Gemma | GLM | GPT-OSS |
| --- | --- | --- | --- |
| Pipelined | 0.95107 [0.94528, 0.95690] | 0.86997 [0.86730, 0.87264] | 0.82531 [0.82339, 0.82723] |
| Repeat | 0.95543 [0.94912, 0.96178] | 0.87055 [0.86486, 0.87627] | 0.82265 [0.82024, 0.82507] |

Both builds passed 341 operator cases, 10 tail cases and 16 cases each for auto, Q4 and Q8. They reproduced the MXFP8 perplexities above, including the GPT-OSS loss. GPT-OSS decode in the first run rose to 1.00968 [1.00357, 1.01583]. All six wall throughput upper limits were below 0.98. These model timings include changing activation precision and the existing fallback. The pipeline does not qualify.

### Routed tile estimate

Test llmp's `ExpertColumnsOpt` from `src/kernels/ggml/mul_mat_q.cu` at the same pin. It adds `max(8, mean/2)` to the rounded-up mean number of columns per expert when the column grouping override is off. Apply the estimate only to routed MXFP8 products in the pipeline above. On GB10, two ABBA blocks per case comparing this estimate with the rounded-up mean gave ratios of 0.89851 to 1.33813 across 36 operator cases. Paired 95% intervals were above one for 22 and below one for five. Treat this small survey as diagnostic.

Measure the combined pipeline and estimate against the same fork with 4096 input tokens, 33 generated tokens and four ABBA blocks. Rates are tokens/s. Ratios include paired 95% intervals.

| Model | Prefill fork / trial | Prefill ratio | Decode ratio | Wall ratio |
| --- | ---: | --- | --- | --- |
| Gemma | 3021.32 / 2950.60 | 0.97659 [0.96967, 0.98357] | 0.99982 [0.99534, 1.00433] | 0.98342 [0.97885, 0.98801] |
| GLM | 2354.36 / 2115.17 | 0.89841 [0.89026, 0.90663] | 1.00419 [0.99981, 1.00858] | 0.92171 [0.91484, 0.92862] |
| GPT-OSS | 4702.77 / 4176.57 | 0.88811 [0.88234, 0.89391] | 0.99454 [0.98928, 0.99982] | 0.91932 [0.91454, 0.92413] |

All three models lost prefill and wall throughput. Keep the current path. These results cover MXFP8 only. Evaluate other expert products with their own routing distributions.
