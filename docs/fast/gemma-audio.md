# Gemma 4 audio window copies

## Scope

The Gemma 4 audio encoder reads overlapping key and value windows during the required permutations. The relative shift uses a strided view of the padded scores. The query rows within one block start S elements apart, where S is the attention window. Consecutive blocks remain (S + 1) * C elements apart for C queries. The mask goes into softmax, and the output permutation writes the flattened layout directly. Trimming the final rows preserves a contiguous prefix. Streaming history still gets its own copy.

The change follows `RelativeEmit` in llmp `src/components/audio_blocks.cc` and the relative window kernels in `src/kernels/ggml/attention_f32.cu` at `c252511d0`. The owner's code is MIT here (D-006). The llmp kernel takes one dot product against the sum of key and relative terms. The llama.cpp graph keeps both dot products and their original addition order. It uses existing ggml operations and leaves text generation, cache layout and request scheduling alone.

## Measurement

We used the trained BF16 projector and Q4_K_M text weights from `unsloth/gemma-4-E2B-it-GGUF@0314792d`. Its audio encoder has 12 layers with 8 heads of width 128 and 12 queries per block. U is unmodified llama.cpp `a10292098`. B is the previous fork's inference code (`3faaf76b9`, unchanged through `63b9f92de`). The change applies only to `gemma4a`. The RTX 3080 Ti (linux) and GB10 (spark-c4e2) ran the same encoder graph.

We timed each encoder call and report the reciprocal of the mean time in calls per second. The target was encoding the 41.5-second Garden + forecast recording in two segments of 750 and 288 positions. The initial runs targeted elapsed time for that recording and Garden through the first logits. The qualification criterion for two segments was more than 1% higher throughput than B with a positive lower limit in four paired blocks. Shorter recordings cover 230 (Library), 436 (MP3) and 658 (Garden) positions. The additional Garden run clears the decoder memory and evaluates the audio and "Transcribe the audio." through the first logits. It uses batch 2048 and microbatch 512. The encoder runs once per input segment. Subsequent C1/C2/C4 decode steps do not call it.

Each comparison used four ABBA blocks, three warmups and twelve timed calls per process. U and B have separate pairs. Rates show reference / candidate. Changes and paired 95% intervals are percentages. The 95% interval for Library against U on RTX includes zero. Model load and file decoding are outside the timer.

| GPU | Workload | U pair | Change vs U [95%] | B pair | Change vs B [95%] |
| --- | --- | ---: | --- | ---: | --- |
| GB10 | Library | 104.60 / 107.59 | +2.86 [+0.99, +4.77] | 104.07 / 108.82 | +4.56 [+3.47, +5.67] |
| GB10 | MP3 | 61.02 / 62.78 | +2.89 [+1.66, +4.15] | 60.82 / 62.61 | +2.95 [+0.82, +5.12] |
| GB10 | Garden | 40.93 / 42.21 | +3.14 [+1.86, +4.43] | 40.91 / 42.68 | +4.32 [+3.33, +5.32] |
| GB10 | Garden + forecast | 23.48 / 24.50 | +4.35 [+3.81, +4.89] | 23.47 / 24.56 | +4.65 [+4.16, +5.14] |
| GB10 | Garden to first logits | 15.64 / 16.05 | +2.58 [+1.88, +3.29] | 15.81 / 16.08 | +1.69 [+0.38, +3.02] |
| RTX | Library | 118.80 / 124.12 | +4.48 [-1.55, +10.88] | 118.65 / 125.46 | +5.74 [+2.35, +9.24] |
| RTX | MP3 | 71.22 / 74.14 | +4.09 [+3.91, +4.27] | 70.94 / 74.11 | +4.46 [+3.33, +5.61] |
| RTX | Garden | 45.59 / 47.32 | +3.79 [+2.94, +4.64] | 45.22 / 47.23 | +4.45 [+3.61, +5.30] |
| RTX | Garden + forecast | 27.57 / 28.68 | +4.04 [+3.47, +4.61] | 27.27 / 28.51 | +4.54 [+3.64, +5.44] |
| RTX | Garden to first logits | 19.42 / 19.63 | +1.07 [+0.38, +1.77] | 19.27 / 19.57 | +1.59 [+0.12, +3.08] |

## Checks

The trained encoder produced byte-identical F32 embeddings for each recording, comparing on the same device. The Garden run through the decoder also matched all 262144 first logits. On CPU the two-segment recording matched all 1038 embedding rows against B.

The `test-mtmd-model -v -p '^gemma4a$'` fixture includes an exact 12-position block, 25, 750 and 1125 positions and a 79-row streaming run. CPU and CUDA output dumps matched B on each host. No case needed a larger buffer after warmup. The complete test-mtmd-model CTest passed on workstation CPU with the candidate library. The extra graph probe compared the output projection for eight (positions, history) pairs, including a single position and a partial history. Each case matched byte for byte. The attention subgraph dropped from ten copies to five for partial blocks and from nine to five for exact multiples. The CUDA operator run checked twelve ADD, SOFT_MAX and CONT cases from the graph.

Nsight Systems counted 2136 -> 2040 kernel launches for two segments on each GPU. This removes 72 copy kernels and 24 mask additions, plus 36 device-to-device transfers. A single partial segment (Garden) saves 36 copy kernels, 12 adds and 24 transfers. Both profiles kept the same counts for all other kernels. The profiled calls are separate from the timing blocks.

## Reproduction

From the scratch measurement directory, run `audio270/run.py perf two <candidate-bin> --before <reference-bin> --out <new-directory>` under the host's timing lock. Replace `perf` with `check` for a separate output comparison or `trace` for launch counts. Replace `two` with `library`, `mp3`, `garden` or `full` for the other workloads. The driver calls `mtmd_encode_chunk` on every audio segment, or `mtmd_helper_eval_chunks` followed by `llama_synchronize` for the first logits. The WAV recordings come from llmp `docs/experiments/m35-p4-audio/inputs` at the source revision above. The MP3 is llama.cpp's `test-2.mp3`. On the workstation, the trained RTX comparisons and traces used `x-ga270-bin`. The CPU and RTX fixture, CPU CTest and CPU two-segment check used the cleaned-up build `x-ga286-bin`. Both builds have byte-identical `libmtmd.so` (SHA256 `a24900e16baee4ef2de146c518940fdf05fdfb8e27cd5ae7e2993ddf0673218d`). The GB10 used `ga286-bin` throughout.
