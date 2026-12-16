# Packed encoder masks

The host computes each query's visible interval before filling a no-cache attention mask. It still builds a dense mask and, when required, a local mask. K/V padding, transfers, attention kernels, scheduling and cached decoder masks are unchanged.

## Source and scope

The change adapts llmp's `VisibleKeyRange` in `src/kernels/ggml/stateless_attn.cu` and the stateless branch in `src/components/attention.cc` at `c252511d0eedb74d06856ff44e4037e0203f1f12` (original change `0a65f9664`). The owner's interval arithmetic is MIT on port under D-006. No third-party code was copied. llmp's fused CUDA kernel consumes per-query sequence bounds directly. Its EmbeddingGemma 2 mapping accepts safetensors only, so these GGUF runs have no matched llmp comparator.

For increasing groups of primary sequence IDs with consecutive nonnegative positions, the difference between positions equals the difference between row indices inside a group. Intersect the group with the inclusive symmetric radius `n_swa/2` for local masks. Causal rows stop at the diagonal. Write negative infinity before and after the interval, including padding, and zero inside. EmbeddingGemma 2 uses the same inclusive radius of 512 in both engines. llmp passes 513 to its kernel and llama.cpp's converter stores 1024 in GGUF.

ALiBi, nonconsecutive positions, negative starts and unordered or interleaved groups retain the pairwise loop. A scope disables the interval for the dense mask. The local mask still ignores scopes and uses its own causal flag. Standard, chunked and unsupported local widths retain the pairwise loop for that mask.

For two 2048-token documents the two masks keep 64 MiB in F16 or 128 MiB in F32. The loop change removes 33,554,432 token-pair checks and 12,061,696 second writes to visible elements per call. These counts follow from the geometry. Mask storage and fill traffic still scale quadratically.

## Measurement

Use the BF16 text GGUF converted from `google/embeddinggemma-2@914f7f89`, SHA-256 `a1b5107de9c450518fc94ade7998c93257b252b0b00b2ee68572b0763040a6e3`. Run on CUDA0 with full offload, two CPU threads, context, batch and microbatch 4096, unified KV and one sequence ID per document. Read successive excerpts of the M3 corpus, prefix each with `title: none | text: `, tokenize with special tokens, truncate to length and replace the last token with EOS. Reset positions for each document. Use 32768 bytes per excerpt including prefix, or 1024 for the 32-document case, reading through the end of the line that reaches the limit.

Measure synchronized `llama_process(LLAMA_PROCESS_TYPE_ENCODE)` calls with mean pooling. Each process warms up three times and times eight calls, excluding loading, tokenization and result checks. Run four ABBA blocks per reference. Report geometric mean calls/s and candidate/reference ratios with paired two-sided 95% Student intervals. Compare each process's final 768-component F32 row per document bytewise with the first reference. The 32 x 28 case matches llmp's document and total token counts with different text.

The primary case uses two 2048-token documents and FlashAttention. Use the [model gate](measurements.md#speed) on calls per second. The controls vary the number and length of documents and include F32 masks with FlashAttention off. This encoder has no decode phase. A document in a packed batch is a separate sequence. One call returns one vector per document.

The references are unmodified llama.cpp `a10292098` and the measured fork runtime `8359f7b0f`. Both fork arms used the same ggml libraries. The [NVFP4 change](nvfp4-weights.md) landed separately after the measurement. The BF16 encoder uses no NVFP4 weights.

## Correctness

On GB10 and RTX 3080 Ti all 320 final outputs matched their references byte for byte, including all 2496 pooled rows. A separate check packed documents of lengths 511, 512, 513 and 514 together. Their outputs also matched. Changing only the second document of a 513 + 127 batch preserved the first vector and changed the second on both builds with FlashAttention on and off. A diagnostic run on RTX confirmed that both dense and local masks used intervals for two 2048-token documents.

On each GPU the dense-only FLAN-T5 small F32 check with FlashAttention off matched all 321280 logits on inputs of lengths 4, 8, 32, 37 and 64. Each case supplied an encoder input to one sequence and decoded the start token for both sequences.

The patched `test-kv-cache` ran directly on both machines. Its F16 and F32 checks compare 65536 entries against a pairwise reference, poisoning the destination before each call. The eight scenarios cover dense and local visibility, padding, extreme positions, causal flags, scopes, ALiBi, standard windows, repeated positions and interleaved IDs. The original CTest runs used older test drivers. A separate CPU CTest run with freshly compiled `test-kv-cache` and `test-batch-alloc` against the changed library passed both. All ten architecture fixtures passed CPU vs CUDA comparison per GPU, including T5, Dream, LLaDA, LLaDA MoE and RND1.

## Paired encoder calls

Every lower confidence limit exceeded 1.00. Each row compares the same GGUF on the same host and uses four paired blocks.

| GPU | Reference | FA | Tokens per document | Blocks | Reference calls/s | Fork calls/s | Ratio [95% CI] |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| RTX 3080 Ti | previous | on | 2048 + 2048 | 4 | 8.989 | 13.329 | 1.48282 [1.45617, 1.50995] |
| RTX 3080 Ti | previous | on | 513 + 127 | 4 | 97.714 | 111.015 | 1.13612 [1.10360, 1.16959] |
| RTX 3080 Ti | previous | on | 32 x 28 | 4 | 60.570 | 63.315 | 1.04532 [1.03942, 1.05126] |
| RTX 3080 Ti | previous | on | 1024 | 4 | 54.232 | 69.156 | 1.27520 [1.26858, 1.28185] |
| RTX 3080 Ti | previous | off | 2048 + 2048 | 4 | 6.330 | 6.989 | 1.10407 [1.09690, 1.11129] |
| RTX 3080 Ti | upstream | on | 2048 + 2048 | 4 | 8.633 | 13.268 | 1.53691 [1.49671, 1.57820] |
| RTX 3080 Ti | upstream | on | 513 + 127 | 4 | 93.853 | 109.275 | 1.16432 [1.15012, 1.17869] |
| RTX 3080 Ti | upstream | on | 32 x 28 | 4 | 59.656 | 62.826 | 1.05314 [1.05148, 1.05479] |
| RTX 3080 Ti | upstream | on | 1024 | 4 | 52.467 | 68.357 | 1.30285 [1.29968, 1.30602] |
| RTX 3080 Ti | upstream | off | 2048 + 2048 | 4 | 6.266 | 6.934 | 1.10670 [1.10344, 1.10996] |
| GB10 | previous | on | 2048 + 2048 | 4 | 7.114 | 9.077 | 1.27601 [1.25860, 1.29367] |
| GB10 | previous | on | 513 + 127 | 4 | 73.811 | 81.154 | 1.09949 [1.08784, 1.11125] |
| GB10 | previous | on | 32 x 28 | 4 | 55.727 | 57.665 | 1.03478 [1.01681, 1.05307] |
| GB10 | previous | on | 1024 | 4 | 46.028 | 53.343 | 1.15891 [1.15497, 1.16287] |
| GB10 | previous | off | 2048 + 2048 | 4 | 3.572 | 3.827 | 1.07123 [1.06923, 1.07324] |
| GB10 | upstream | on | 2048 + 2048 | 4 | 7.115 | 9.048 | 1.27163 [1.25458, 1.28890] |
| GB10 | upstream | on | 513 + 127 | 4 | 73.762 | 80.710 | 1.09420 [1.08489, 1.10360] |
| GB10 | upstream | on | 32 x 28 | 4 | 55.590 | 57.817 | 1.04006 [1.02632, 1.05398] |
| GB10 | upstream | on | 1024 | 4 | 45.797 | 53.274 | 1.16326 [1.14636, 1.18041] |
| GB10 | upstream | off | 2048 + 2048 | 4 | 3.573 | 3.833 | 1.07263 [1.06920, 1.07607] |

## Other backend check

An earlier SYCL build on the Intel Arc Pro B50 used the same host change and GGUF. Four paired blocks with six timed calls per process gave 3.816 to 4.405 calls/s, 1.15435x [1.14786, 1.16088], for two 2048-token documents with FlashAttention. With FlashAttention off the ratio was 1.02195 [1.01977, 1.02414]. At 513 + 127 with FlashAttention it was 1.04343 [1.03160, 1.05540]. For 32 documents of 28 tokens it was 1.01010 [1.00490, 1.01533] with FlashAttention and 1.00217 [0.99847, 1.00589] without.

At 2048 + 2048 some pooled vectors differed in low bits, including between two runs of the unchanged build. The maximum normalized mean squared error was below 2.8e-15 and the minimum cosine similarity exceeded 0.999999999999998. The smaller inputs matched byte for byte. These are additional host-path checks against an earlier fork build.
