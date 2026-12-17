# Feature matrix

The scope ledger. Three tiers:

- **Confirmed** - stated project scope. Milestone assignment happens in [plan.md](plan.md) as the plan firms up.
- **Proposed** - candidate additions awaiting a yes/no from the project owner.
- **Open questions** - things that shape architecture and still need an answer.

Status legend: `confirmed`, `proposed`, `rejected (D-NNN)`

The owner triaged this ledger on 2026-12-14 (D-008 to D-017). All `proposed` rows are now resolved: D-017 narrowed the project to three phases focused strictly on optimizing the GGUF formats and model architectures llama.cpp already supports (dropping native safetensors loading, new weight encodings, and new model architectures). The item-by-item state of what is being ported is in [port-ledger.md](port-ledger.md).

**How to read the confirmed rows.** The owner confirmed each phase as a whole (D-017). The rows below break a phase into the items a read-only survey of llmp found on 2026-12-14 (llmp at `3e68c222`). An item being `confirmed` means it is in scope; it does not mean it still wins. Upstream moves fast in the same areas, so every item gets a check before it is ported: already upstream, superseded, or still a gain on the fork's own baseline. Gains quoted in the notes are llmp's recorded numbers on llmp's engine (GB10 unless stated), not measurements of this fork.

Paths in the notes are relative to `~/src/llmp` unless they name a llama.cpp file.

## Phase 1 - faster paths for the formats llama.cpp already runs

| Feature | Status | Notes |
| --- | --- | --- |
| Evaluate llmp's carried ggml patches for porting | confirmed | [26 patches](phase-1-inventory.md#carried-ggml-patches) under `third_party/patches/ggml/` through 0032 at `3c1be7502`. Of the original 25 in the [port ledger](port-ledger.md), 18 applied cleanly as text, seven conflicted, nine had the llmp build guard and four were build glue. Upstream #32921 covers [part of 0014](mmq-trials.md#0014-and-0016-column-groups). 0025 matches the existing branch `origin/pr/cuda-fattn-vec-skip-masked` |
| INT8 tensor-core GEMMs for Q4_K and Q8_0, and their siblings (Q2_K..Q6_K, IQ4_NL, IQ4_XS, Q4_0..Q5_1) | confirmed | `src/kernels/ggml/q4k_q80_int8_mma.cu` and related; include ggml's `mmq.cuh`. llmp recorded +32-46% and +18-25% against ggml `mul_mat_q` in a microbenchmark, +8.8% 8K prefill on a 27B Q4_K_M |
| Decode-time (few-row) products for every GGML encoding | confirmed | `src/kernels/ggml/vecq.cu`, `mmvq_rows.cu`; includes IQ2/IQ3 prefetch. llmp reports 90-98.8% of GB10 memory bandwidth at decode across formats |
| Fused MMQ epilogues (residual add, GLU, Q8 writeback) | confirmed | Patch 0029; llmp recorded +4.1% / +6.4% prefill. Must fit llama.cpp's own fusion support (`ggml/src/ggml-cuda/fusion.cu`, `tests/fusion`) |
| L2-tiled product path for large GGUF matrices ("HC corridor") | confirmed | llmp recorded 1.222x 8K prefill on a UD-Q4_K_XL model |
| F16 / BF16 streaming GEMV | confirmed | |
| MXFP4 / NVFP4 / FP8 paths for the types ggml already has | confirmed | ggml has `MXFP4`, `NVFP4`, `F8_E4M3` and its own kernels for them. llmp's fast GEMMs here are built on CUTLASS, which the fork does not take (D-012): rewrite without it or skip, per open question 12. Patch 0015 adds MXFP8 activations |
| Attention kernels | confirmed | Patched ggml `fattn` MMA variants (head dims 128/192/256/512, grouped-query variants, quantized KV, MLA), a FlashAttention-2 port for prefill (`src/kernels/ggml/fa2_*`, BSD-3-Clause origin, D-006), absorbed-MLA split-KV decode (+8% on GLM), sparse attention, GPU-built masks |
| MoE kernels | confirmed | Compact expert-major MMQ, expert column groups (patch 0016), routed GLU pairs, launch chaining on the routing kernels. llama.cpp already has `topk-moe`, `moe-weighted-reduction`, `mmid`. llmp's CUTLASS grouped GEMM is excluded by D-012 |
| Scheduling and dispatch | confirmed | In llmp: CUDA graphs captured per shape, programmatic dependent launch across kernels, a direct step driver, fusions (norm+RoPE, GLU, residual+norm, gate/up pairs), shared Q8 activation prep. These live in llmp's engine, not in kernels, and land as changes to llama.cpp's own mechanisms (D-013). See [the architecture draft](architecture.md#phase-1-integration) |
| Prefill-specific paths | confirmed | Row-band templates (vector at <=16 rows, matrix above), large prefill chunks (4,096 / 8,192 rows) |
| Kernels that batch concurrent requests | confirmed | Joined one-row products across requests (llmp recorded +31% at 2 and +70% at 4 concurrent requests on a Qwen GGUF), multi-request attention. Depends on how `llama-server` batches slots |
| Request scheduling in `llama-server` | confirmed for evaluation (D-023) | [llmp's prompt ordering, starvation bound and choice of decode waves](port-ledger.md#server-request-scheduling). Measure in P1d |
| Sampling and host-side speedups | confirmed | Evaluate during P1d. Device-side greedy choice, faster argmax, split sampler. llama.cpp already has backend sampling; check overlap first |

## Phase 2 - cache and prediction features

llama.cpp already has speculative decoding (`draft-simple`, `draft-eagle3`, `draft-mtp`, `draft-dflash`, `draft-dflash2`, `draft-dspark`, `draft-lilicorr`, `ngram-simple`, `ngram-map-*`, `ngram-mod`, `ngram-cache`), context checkpoints, a RAM prompt cache, `--cache-reuse` and slot save/restore. Every row here is measured against those before it is ported; `confirmed` means in scope to evaluate, and a feature is kept only where it wins (D-003).

| Feature | Status | Notes |
| --- | --- | --- |
| Adaptive drafter width | confirmed | Named at kickoff. In llmp: `src/engine/adaptive_draft.*` (draft depth from an acceptance average, with probes and a saved prior) and `src/execution/draft_schedule.*` (verify width chosen as best expected-tokens per measured cost). Host-only C++. Lossless |
| History-based predictions | confirmed | Named at kickoff. In llmp: `src/execution/history_drafts.*` (drafts copied from earlier context by n-gram match; llmp recorded about 2.1-2.3x on small models and 6.39x on a code-edit workload) and `src/execution/cross_history.*` (a pool shared across conversations). Host-only. Lossless under greedy verify. Overlaps llama.cpp's n-gram speculators: measure the difference first |
| Segmented KV cache = shared-prefix reuse | confirmed | Named at kickoff; meaning clarified by the owner (D-016). Block-chained prefix keys plus turn-boundary checkpoints, so requests that share a prefix reuse KV: llmp `src/runtime/prefix_key.*`, `src/engine/checkpoint_file.*`. llmp recorded 141.6 s -> 0.51 s for a 64K restore, but its storage side sits on llmp's pager, which is not ported (D-013). llama.cpp's context checkpoints and prompt cache overlap heavily |
| Drafter and history arbitration | confirmed | D-016. llmp `src/engine/decoding.h` (`history_propose`, `trim_drafts`, `fill_verify`). Lets history drafts and a draft model work together; llmp recorded 1.3-1.9x on code and JSON with a drafter present |
| Speculate-or-not policy per concurrency level | confirmed | D-016. llmp `src/execution/speed_policy.h`. Turns speculation off where it measures slower; llmp reports within about 1% of the best arm |
| Distribution-exact sampled speculation | confirmed | D-016. llmp `src/execution/sampling.*` (`VerifySampledDraft`). Check what llama.cpp's sampled verify already guarantees |
| Tool-call and grammar constraint fast paths | confirmed | D-016. llmp `docs/tool-calls.md`. Keeps the device argmax when the grammar allows it |
| Confidence-budgeted verify; prefill chunks mixed into decode steps | rejected (D-016) | llmp built both and measured them slower. Listed so nobody ports them by mistake |

## Phase 3 - other backends

| Feature | Status | Notes |
| --- | --- | --- |
| Port the optimizations to Metal | confirmed | Test hardware: `m1`, `mac` |
| Port the optimizations to WebGPU | confirmed | llama.cpp has a `ggml-webgpu` backend |
| Other relevant backends with test hardware | confirmed | Bounded by the hardware list in [workflow.md](workflow.md). Which backends that means is decided before phase 3: Vulkan would cover the Arc Pro B50 and the Pixel; SYCL covers the B50 |

## Rejected scope (non-goals)

Kept here so future agents do not re-propose or port these by mistake.

| Feature | Status | Notes |
| --- | --- | --- |
| Native safetensors loading | rejected (D-017) | Reverses D-011. The fork stays GGUF-only |
| New weight encodings (EXL3, affine AWQ/GPTQ/MLX, block-scaled FP8, ModelOpt MXFP8, PrismML PQ2_0) | rejected (D-017) | Fork sticks strictly to GGUF encodings llama.cpp already supports |
| New model architectures (LLMs, vision/audio encoders, speech/TTS/Whisper) | rejected (D-017) | Fork sticks strictly to architectures llama.cpp already supports |
| Image and video diffusion | rejected (D-013) | A non-goal: there is no diffusion pipeline in llama.cpp |

## Cross-cutting

| Feature | Status | Notes |
| --- | --- | --- |
| Quality measurement (perplexity or equivalent) | confirmed | D-014, added by the owner. Quality must be maintained, not only speed. See [quality](measurements.md#quality) |
| Three-way A/B harness: upstream `master`, the fork, llmp | confirmed | D-014. Use llmp's `tools/fast_abba.py` and `tools/parity_gate.py` with local builds via [bench.py](../../scripts/fast/bench.py) (D-013) |
| Benchmark matrix | confirmed | D-014. Models x quants x GPUs x {prefill, decode} x context length x concurrency. A small set rerun every slice (fork before vs. after); a wider three-way set at baseline, after upstream merges, and at phase close. See [speed](measurements.md#speed) |
| Quality gate against upstream `master` | confirmed | D-014, D-019. `test-backend-ops` for touched ops plus a logit or perplexity comparison on real weights. More accurate results can differ from upstream |
| Results kept in git | confirmed | D-014. Aggregate numbers and their provenance under `docs/fast/`; raw logs stay out |
| Port ledger | confirmed | D-016. [port-ledger.md](port-ledger.md): llmp item -> origin and license, fork commit, measured result, upstream PR status. First version is the M0 inventory |
| Capability-based kernel selection | confirmed | D-015. By queried device features, never by GPU model |
| Upstream merges into `fast`, run by an agent when the owner asks | confirmed | D-008. No fixed rhythm |
| Spark work through `spark-job` | confirmed | D-009 |
| llmp's head as the port source and comparator | confirmed | D-010. Each slice records the llmp commit |
| A switch to turn ported fast paths off | rejected (D-016) | Comparisons are between builds; regressions are bisected by commit |

## Open questions

Numbers are never reused, so references elsewhere stay valid. Riskiest first within the open list.

### Open

12. **Without CUTLASS, which GEMMs are rewritten and which are skipped?** (Raised by D-012; narrowed by D-017 to types ggml already has: NVFP4 dense and grouped MoE, MXFP4, F8_E4M3.) The fork head already has kernels for these types; the baseline shows the gap to llmp on those cells and so what a rewrite is worth. *Answered by:* the M0 baseline, then a decision per kernel.

### Answered

1. **How do engine gains land?** Separate kernel and host time with [paired traces](measurements.md#attribution). Keep launch ordering, CUDA graphs and fusion in the [existing backend](architecture.md#phase-1-integration).
2. **Where do kernels live?** Start in the existing ggml-cuda files and dispatch. Revisit placement only if independently useful families justify it. See [architecture.md](architecture.md#phase-1-integration).
3. **How do the new encodings reach llama.cpp?** Moot: new encodings and native safetensors loading were dropped (D-017, superseding D-011).
4. **How does `fast` stay in sync with upstream?** Merge, never rebase; an agent runs the merge when the owner asks (D-008).
5. **Performance gate.** See the [matrix and bounds](measurements.md#speed), including the repeat rule and parity test.
6. **Is CUTLASS acceptable as a build dependency?** No (D-012). For notices see 13.
7. **What does "segmented KV cache" refer to?** Shared-prefix reuse: prefix keys plus turn-boundary checkpoints (D-016).
8. **How does this project share the Sparks with llmp work?** The same `spark-job` queue and admission classes (D-009).
9. **Which llmp revision is the reference?** llmp's head; each slice records the commit (D-010).
10. **What is the design of the native safetensors loader?** Closed as moot: native safetensors loading was dropped (D-017).
11. **Does the architecture phase include architectures that exist only as safetensors?** Closed as moot: new architectures and safetensors loading were dropped (D-017).
13. **Third-party notices.** Keep copyright in each derived file and the full notice under `licenses/` (owner, 2026-12-15).
14. **Quality.** Compare mean negative log likelihood per [fixed case](measurements.md#quality) and score the full corpus at phase close.
15. **Which model families beyond LLMs does the architecture phase include?** Closed as moot: new architectures were dropped (D-017).
16. **Patches 0022 and 0027.** Measure both during phase 1. Ask the owner before accepting any slowdown (owner, 2026-12-15).
