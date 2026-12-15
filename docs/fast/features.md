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
| Forward-port llmp's 25 carried ggml patches | confirmed | `third_party/patches/ggml/0001..0031`, diffs against llama.cpp b13046. Inventoried one by one in [port-ledger.md](port-ledger.md): 18 merge cleanly as text and 7 conflict; 9 are inert until llmp's build guard is removed; 4 are llmp build glue and are not ported; the idea of 0014 is already upstream (#32921). 0025 matches the existing branch `origin/pr/cuda-fattn-vec-skip-masked` |
| INT8 tensor-core GEMMs for Q4_K and Q8_0, and their siblings (Q2_K..Q6_K, IQ4_NL, IQ4_XS, Q4_0..Q5_1) | confirmed | `src/kernels/ggml/q4k_q80_int8_mma.cu` and related; include ggml's `mmq.cuh`. llmp recorded +32-46% and +18-25% against ggml `mul_mat_q` in a microbenchmark, +8.8% 8K prefill on a 27B Q4_K_M |
| Decode-time (few-row) products for every GGML encoding | confirmed | `src/kernels/ggml/vecq.cu`, `mmvq_rows.cu`; includes IQ2/IQ3 prefetch. llmp reports 90-98.8% of GB10 memory bandwidth at decode across formats |
| Fused MMQ epilogues (residual add, GLU, Q8 writeback) | confirmed | Patch 0029; llmp recorded +4.1% / +6.4% prefill. Must fit llama.cpp's own fusion support (`ggml/src/ggml-cuda/fusion.cu`, `tests/fusion`) |
| L2-tiled product path for large GGUF matrices ("HC corridor") | confirmed | llmp recorded 1.222x 8K prefill on a UD-Q4_K_XL model |
| F16 / BF16 streaming GEMV | confirmed | |
| MXFP4 / NVFP4 / FP8 paths for the types ggml already has | confirmed | ggml has `MXFP4`, `NVFP4`, `F8_E4M3` and its own kernels for them. llmp's fast GEMMs here are built on CUTLASS, which the fork does not take (D-012): rewrite without it or skip, per open question 12. Patch 0015 adds MXFP8 activations |
| Attention kernels | confirmed | Patched ggml `fattn` MMA variants (head dims 128/192/256/512, grouped-query variants, quantized KV, MLA), a FlashAttention-2 port for prefill (`src/kernels/ggml/fa2_*`, BSD-3-Clause origin, D-006), absorbed-MLA split-KV decode (+8% on GLM), sparse attention, GPU-built masks |
| MoE kernels | confirmed | Compact expert-major MMQ, expert column groups (patch 0016), routed GLU pairs, launch chaining on the routing kernels. llama.cpp already has `topk-moe`, `moe-weighted-reduction`, `mmid`. llmp's CUTLASS grouped GEMM is excluded by D-012 |
| Scheduling and dispatch | confirmed | In llmp: CUDA graphs captured per shape, programmatic dependent launch across kernels, a direct step driver, fusions (norm+RoPE, GLU, residual+norm, gate/up pairs), shared Q8 activation prep. These live in llmp's engine, not in kernels, and land as changes to llama.cpp's own mechanisms (D-013). The riskiest item in the project: open question 1 |
| Prefill-specific paths | confirmed | Row-band templates (vector at <=16 rows, matrix above), large prefill chunks (4,096 / 8,192 rows) |
| Kernels that batch concurrent requests | confirmed | Joined one-row products across requests (llmp recorded +31% at 2 and +70% at 4 concurrent requests on a Qwen GGUF), multi-request attention. Depends on how `llama-server` batches slots |
| Sampling and host-side speedups | confirmed | In scope as "all of the performance optimizations"; the owner did not assign a phase. Device-side greedy choice, faster argmax, split sampler. llama.cpp already has backend sampling; check overlap first |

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
| Request scheduling (shortest remaining prompt first, starvation bound) | rejected (D-016) | `llama-server`'s slot scheduling stays as upstream has it |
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
| Quality measurement (perplexity or equivalent) | confirmed | D-014, added by the owner. Quality must be maintained, not only speed. Metric, data and bounds: open question 14 |
| Three-way A/B harness: upstream `master`, the fork, llmp | confirmed | D-014. Start from llmp's `tools/fast_abba.py` and `tools/parity_gate.py`; today they run llmp against a pinned `llama-server` Docker image, not a local build. Lives in `scripts/fast/`, outside `tools/` (D-013) |
| Benchmark matrix | confirmed | D-014. Models x quants x GPUs x {prefill, decode} x context length x concurrency. A small set rerun every slice (fork before vs. after); a wider three-way set at baseline, after upstream merges, and at phase close. Contents: open question 5 |
| Output-equivalence gate against upstream `master` | confirmed | D-014. `test-backend-ops` for touched ops plus a logit or perplexity comparison on real weights |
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

1. **How much of llmp's advantage is engine, not kernel, and how does that part land in llama.cpp?** llmp's graphs per shape, launch chaining, step driver and planner-chosen fusions have no file to copy, and llama.cpp's engine is not rewritten to match (D-013). llama.cpp has its own graph compute, CUDA graph support and fusion table. If most of the gap is dispatch, phase 1 is mostly design work inside llama.cpp's scheduler, not kernel ports. *Answered by:* the M0 baseline and attribution spike in [plan.md](plan.md).
2. **Where does ported kernel code live, and how is it selected?** llmp's own CUDA is about 95K lines over ggml types plus 45K in its own decoder family, against about 58K for all of `ggml-cuda`. Putting it inside the existing `mmq` / `mmvq` / `fattn` files keeps it upstreamable but exposes it to every upstream change; a separate directory called from ggml-cuda's dispatch merges cleanly. Start with the existing files and dispatch. One option if the measured gains justify separate kernel families is a hybrid: small surgical patches (P1b) go in the existing `ggml-cuda` files, while large standalone kernel families (`q4k_q80_int8_mma.cu`, `vecq.cu`, `fa2_*`) live in a dedicated directory (e.g., `ggml/src/ggml-cuda/fast/`) wired through small dispatch hooks. Selection is by capability either way (D-015). *Answered by:* the M0 architecture draft for the first slice. Revisit placement after two or three ports show the actual conflict cost.
5. **What are the parity tolerance and the benchmark matrix?** D-003 says "within a stated tolerance of llmp"; the number is not stated yet. llmp's own standard is a predeclared 1% equivalence bound on repeated ABBA runs. The matrix must cover both short and long prefill and decode context lengths so attention and L2-tiling changes are exercised. *Answered by:* the M0 baseline run, which shows the noise floor per host.
12. **Without CUTLASS, which GEMMs are rewritten and which are skipped?** (Raised by D-012; narrowed by D-017 to types ggml already has: NVFP4 dense and grouped MoE, MXFP4, F8_E4M3.) The fork head already has kernels for these types; the baseline shows the gap to llmp on those cells and so what a rewrite is worth. *Answered by:* the M0 baseline, then a decision per kernel.
13. **How are non-MIT notices carried?** The FlashAttention-2 port is BSD-3-Clause (D-006). The agent's suggestion: the notice text under `licenses/`, as upstream does for its own third-party code, and the origin's copyright line on each derived file. *Answered by:* the owner, before the first slice that ports such a file.
14. **What exactly is the quality gate?** (Raised by D-014.) Two-tier design against upstream `master` on the same GGUF file: fast per-slice (`test-backend-ops` plus logit/NLL comparison on a small fixed prompt set, including a long-context prompt when attention changes) and full phase-close (`llama-perplexity`). Still to decide: the exact prompt set and bounds. *Answered by:* the M0 toolchain task.
16. **Two carried patches need an owner call** ([port-ledger.md](port-ledger.md)). Patch 0022 fixes F16 accumulation error in flash attention at long context and costs a few percent of speed in llmp: D-014 says quality must hold, D-003 says a correctness/quality fix that costs speed needs owner sign-off. Patch 0027 makes batched and single-row MMVQ results match; it is not a speed patch and only matters if phase 2 wants bit-exact speculative verify. *Answered by:* the owner; 0022 is better decided after the quality gate can measure the error on the fork.

### Answered

3. **How do the new encodings reach llama.cpp?** Moot: new encodings and native safetensors loading were dropped (D-017, superseding D-011).
4. **How does `fast` stay in sync with upstream?** Merge, never rebase; an agent runs the merge when the owner asks (D-008).
6. **Is CUTLASS acceptable as a build dependency?** No (D-012). The notices half of the question continues as 13.
7. **What does "segmented KV cache" refer to?** Shared-prefix reuse: prefix keys plus turn-boundary checkpoints (D-016).
8. **How does this project share the Sparks with llmp work?** The same `spark-job` queue and admission classes (D-009).
9. **Which llmp revision is the reference?** llmp's head; each slice records the commit (D-010).
10. **What is the design of the native safetensors loader?** Closed as moot: native safetensors loading was dropped (D-017).
11. **Does the architecture phase include architectures that exist only as safetensors?** Closed as moot: new architectures and safetensors loading were dropped (D-017).
15. **Which model families beyond LLMs does the architecture phase include?** Closed as moot: new architectures were dropped (D-017).
