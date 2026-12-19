# Decision log

Newest first. Every entry: what was decided, why, and what would reopen it. Entries are for choices that are expensive to reverse or that a future agent might silently undo - not routine implementation calls; a few per milestone is the target. Existing entries are never edited into a different decision - reversing or amending one gets a *new* entry that supersedes it (a status-line annotation on the old entry is fine). When an entry hangs on a claim about current technology state, check a current source or run a local experiment - training knowledge is stale.

**Reading:** scan the D-NNN headings (or grep) and read only the entries your task touches. Full read is for structural or cross-cutting work.

**Culling:** the log may be periodically pruned - superseded or moot entries whose context no longer informs anything current are deleted outright; git history is the archive. D-numbers are never reused.

Format:

```
## D-NNN: Title  (YYYY-MM-DD, status: accepted | proposed | superseded by D-MMM)
Decision / Context / Consequences / Reopen if
```

---

## D-028: Add Phase 2.5 to archive missing models and close broad CUDA coverage gaps  (2026-12-18, status: accepted, amends D-017)

**Decision.** Insert Phase 2.5 between Phase 2 (cache and prediction) and Phase 3 (other backends) to archive representative full GGUFs for llama.cpp-supported architectures, quant types and speech/encoder workloads outside the initial Phase 1 priority set, and to screen, rank and close or formally retire the remaining unlanded llmp CUDA kernel, quant, fusion and scheduling optimizations.

**Context.** Phase 1 focused on the 9 Phase 1 closing-matrix checkpoints and general-purpose CUDA foundations, leaving unlanded or parked optimizations across other quant formats (`Q4_0`/`Q4_1`/`Q5_*`/`Q2_K`/`Q3_K`/`Q5_K`/`IQ4_*`/`NVFP4`, RTX low-bit decode), non-priority architectures (`nemotron_h`, `kimi-linear`, `glm5-next`, `lfm2`, `inkling2`, `kokoro`, `qwen3tts`), attention/KV fusions (`akv`, `akvgroup` / `src/kernels/ggml/kv_quant_rope.cu`, `0031`), and scheduling (`rbranches`, `relay`, `finalrows`, `x-sched`). Closing these on CUDA before Phase 3 ensures broad GGUF model coverage and avoids porting an incomplete optimization set to other backends.

**Consequences.** Phase 2.5 follows the same D-027 screen-and-rank order and D-003/D-014 speed and quality gates, stays strictly within GGUF formats and architectures llama.cpp already supports (preserving D-017's exclusions and D-012's no-CUTLASS rule), and closes when every remaining CUDA candidate has a measured disposition in [port-ledger.md](port-ledger.md).

**Reopen if** the owner chooses to move directly to Phase 3 or narrows the target model set.

---

## D-027: Measure and rank the whole phase before polishing ports  (2026-12-16, status: accepted)

**Decision.** The owner wants quick imports and measurements across the whole phase first. Record an impact estimate for each applicable optimization, measure compatible changes together and rank the remaining opportunities across milestones. Only then spend time on production correctness work, tuning, full qualification and landing, highest impact first.

**Context.** Deep work on the first promising ports left large parts of the inventory without comparable measurements. Multiple optimizations can remove the same work. Adding individual gains overstates the available improvement.

**Consequences.** Track upstream, current fork and combined trial rates on matched workloads, with llmp alongside where comparable. Use the combined result as the measured upper-end target for that set of trials. Show missing coverage and failed checks. Refresh the ranking as changes land. Screens never qualify a port or relax a gate.

**Reopen if** the owner changes the order of work or the basis for ranking it.

---

## D-026: Accept one Q4_0 decode tradeoff on the same request  (2026-12-16, status: accepted, amends D-020)

**Decision.** The owner accepts the [observed loss in early decode](q4-projections.md#server-check-of-the-narrower-rule) for the paired Q4_0 prefill kernel on RTX 3080 Ti, provided the same requests gain both prefill and wall throughput and all other checks pass. This covers only Qwen3-8B Q4_0 with one slot, 4096 prompt tokens, 65 outputs and a 512-token microbatch against the previous fork.

**Context.** The confirmed result was +6.00% prefill, -0.34% decode and +3.43% wall throughput. A separate timing run found lower GPU clocks during the first 64 decode steps. The 288-token slowdown affected a different request.

**Consequences.** Keep the harness verdict, all samples and the usual confirmation rule. Report any use of this exception alongside the result. Fix the 288-token slowdown and repeat the checks on the revised build. All other controls, quality checks and phase-close bounds stand.

**Reopen if** the decode loss grows, persists beyond early decode or extends to another workload.

## D-025: Prioritize completion time for ordinary requests  (2026-12-16, status: accepted, amends D-023)

**Decision.** Judge llmp scheduling trials first by the time each ordinary request takes from send to last token. Include queue time. Show the effect on long and short prompts and on requests already generating when a new prompt arrives.

**Context.** The owner values finishing individual prompts over smooth token delivery and gives rare cancellation cases less weight. [Separate decode waves](scheduling.md) can finish four requests sooner while increasing the longest gap between tokens.

**Consequences.** Use this priority to select trials for qualification. Report first-token latency, streaming gaps and cancellation timing separately. Check that replacement requests complete. The speed and quality gates still apply. Under D-020, a significant loss in any measured configuration, including a secondary result, blocks landing. Bring such tradeoffs to the owner. Incorrect output, starvation or broken cancellation always blocks a change.

**Reopen if** interactive streaming or frequent cancellations become primary workloads.

## D-024: Confirm linked decode and wall losses together  (2026-12-16, status: accepted, amends D-022)

**Decision.** The owner approved the same single reverse-order repeat when the only two losing controls are decode and wall throughput from the same generation requests at one prompt depth.

**Context.** On the RTX Qwen3-1.7B control for the Lightning Indexer trial, 1024-token decode fell 0.74% and wall throughput fell 0.72% against the previous fork. Both rates include the time spent generating those same tokens.

**Consequences.** Keep all samples and test both metrics separately on the pooled data. Either can block the change. Any target in that comparison must already pass. Other combinations of losses and comparisons with upstream or llmp have no such repeat.

**Reopen if** the harness stops measuring decode and wall throughput on the same requests.

## D-023: Include llmp request scheduling in phase 1  (2026-12-16, status: accepted, amends D-016, priority amended by D-025)

**Decision.** The owner opened `llama-server` scheduling to optimizations that llmp also implemented. Evaluate them in P1d and record each donor implementation and outcome in the [port ledger](port-ledger.md#server-request-scheduling).

**Context.** When a new prompt arrives during generation, the server can mix prompt rows and decode rows. The resulting batch sizes can change which kernels run. llmp also uses remaining prompt length and waiting time to choose work. A fixed batch benchmark cannot measure these effects on individual requests.

**Consequences.** Adapt the scheduling choices inside llama.cpp's server. Keep its interfaces and slot management. D-013 still excludes llmp's serving core. Measure scheduling separately from kernel changes, check [per-request latency and progress](measurements.md#server-scheduling), and apply the existing speed and quality gates. D-016's other decisions stand.

**Reopen if** the owner wants a scheduling policy that llmp has not implemented.

## D-022: Confirm an isolated speed loss once  (2026-12-15, status: accepted, amends D-020, amended by D-024)

**Decision.** The owner approved one fixed reverse-order repeat for an isolated slowdown. Keep every sample and judge the pooled data. Apply this to a single losing control cell in a speed comparison with the previous fork. A target in that run must already qualify.

**Context.** In an RTX 3080 Ti server trial the same binary in both arms produced a significant throughput difference. A single significant result across many controls can be a false alarm. A second order tests sensitivity to which arm runs first.

**Consequences.** Use the [confirmation protocol](measurements.md#verdict) below the initial gate. Report the original, repeat and pooled intervals. Keep the original samples even when one looks anomalous. Multiple losses, a missed target and cumulative phase checks have no such repeat. Owner review of quality and correctness tradeoffs still applies.

**Reopen if** identical-build controls show a persistent order bias or the same loss recurs across slices.

## D-021: Evaluate dependent changes together  (2026-12-15, status: accepted, clarifies D-018 and D-020)

**Decision.** A kernel change and an optimization it enables can form one logical slice. Judge the combined result against the fork before either change. Measure the components to attribute the gain. They need no independent minimum gain.

**Context.** A faster kernel can unlock a fusion, a better layout or a different schedule. A model may see little benefit until both changes run together. Unrelated changes still stand on their own.

**Consequences.** Cover the whole diff in each required review. Use the combined build for the target, controls and quality checks. Report the combined effect against upstream. The 2% phase-close tolerance applies to the cumulative fork on each comparable workload.

**Reopen if** a group hides a regression on a workload that takes only part of the new path.

## D-020: One platform or configuration can establish a speed gain  (2026-12-15, status: accepted, amends D-018, amended by D-026)

**Decision.** A repeatable gain on one declared platform and workload is sufficient for a performance change. A statistically significant slowdown in any measured configuration against the previous fork blocks that change. Use the paired per-cell intervals in [measurements.md](measurements.md#verdict).

**Context.** The owner accepts wins on one platform when the others have no statistically significant loss. An interval that includes both a loss of more than 2% and parity leaves the size of any loss uncertain. Equivalence needs stronger evidence.

**Consequences.** Measure both GPUs and all relevant controls. Extend wide intervals to twelve blocks and disclose any that still span parity and a loss of more than 2%. Retain the original target criteria, quality checks, owner approval for speed costs of quality or correctness fixes and cumulative bounds at phase close. Preserve the original verdicts for completed experiments.

**Reopen if.** A series of individually unresolved changes produces a measurable cumulative loss.

## D-019: Better quality at unchanged speed is a win  (2026-12-15, status: accepted, clarifies D-014 and D-018)

**Decision.** A demonstrable improvement in quality can justify a change at unchanged performance. Differences from upstream output are acceptable when the new result is better. The speed, quality and review checks still apply. Ask the owner before accepting a speed loss for quality or correctness.

**Context.** The owner explicitly included higher-precision intermediate arithmetic. Agreement with an implementation that accumulates rounding error can penalize the more accurate result.

**Consequences.** Declare the quality target and reference before measurement. Compare on matched inputs, exercise the path on a representative model and check other cases for regressions. A speed change still needs a speed gain. See [quality evidence](measurements.md#quality).

**Reopen if.** A candidate improves one relevant quality metric while degrading another beyond its bound.

## D-018: Require a demonstrated gain for performance code  (2026-12-15, status: accepted, amends D-003)

**Decision.** A performance slice must exercise the changed path and show a repeatable gain on a predeclared target workload against the previous fork build. Keep the existing no-regression and quality gates. Correctness and quality fixes retain their separate justification and owner approval rule for speed losses.

**Context.** A fixed matrix can miss a specialized path entirely. Even a neutral result on every cell could otherwise justify carrying another kernel through every upstream merge.

**Consequences.** Start with the simplest change to the existing implementation. Keep additional specialization only where measurements justify it. Record skipped candidates in the port ledger. Compare the fork before and after each slice. Run the three-way comparison at baseline, after upstream merges and at phase close. Only phase close requires parity with llmp. See [workflow.md](workflow.md#performance-gate-d-003-d-018-d-020-d-022) for the evidence required.

**Reopen if.** A measured bottleneck needs several independently useful changes whose gains can only be resolved together.

## D-017: Drop safetensors, new encodings, and new architectures; three-phase optimization scope  (2026-12-14, status: accepted; supersedes D-002 and D-011; amended by D-028)

**Decision.** Reverse D-011 and narrow D-002 to three phases focused strictly on optimizing what llama.cpp already supports:

1. **Phase 1:** Faster CUDA kernels, scheduling, attention and dispatch for the GGUF formats, encodings and model architectures llama.cpp already supports.
2. **Phase 2:** Cache and prediction features (formerly phase 4: adaptive drafter width, history-based predictions, shared-prefix reuse, drafter/history arbitration, speculate-or-not policy, distribution-exact sampled speculation, tool-call/grammar fast paths).
3. **Phase 3:** Other backends (formerly phase 5: Metal, WebGPU, and other relevant backends with test hardware).

Native safetensors loading, new weight encodings (EXL3, affine AWQ/GPTQ/MLX, block-scaled FP8, ModelOpt MXFP8, PrismML PQ2_0), and new model architectures are out of scope.

**Context.** Decided by the owner on 2026-12-14 after reviewing the M0 scaffold: adding a native safetensors loader and new encodings/architectures adds a large fork-only loader surface that distracts from straight optimization of llama.cpp's existing GGUF models, and the port inventory already showed no text LLM missing from llama.cpp by name.

**Consequences.** The fork stays GGUF-only and much closer to upstream, making merges cheaper and more work upstreamable. Open questions 10 (safetensors loader design), 11 (safetensors architectures in phase 3), and 15 (encoders/speech in phase 3) are closed as moot. The quality gate simplifies because upstream `master` can run every GGUF model the fork optimizes; no independent reference is needed. The remaining CUTLASS question (open question 12) narrows to the types ggml already has (NVFP4, MXFP4, F8_E4M3).

**Reopen if.** The owner later wants EXL3 or safetensors-only models in this fork as a separate effort.

## D-016: M0 triage of the proposed conventions and phase 4 rows  (2026-12-14, status: accepted, scheduling amended by D-023)

**Decision.** From the agent-proposed rows in [features.md](features.md), the owner accepted and rejected the following.

Accepted: a port ledger (one table per llmp item: the fork commit it became, its origin license, its measured result, its upstream PR status). For phase 4, in addition to the three features named at kickoff: drafter and history arbitration, a speculate-or-not policy per concurrency level, distribution-exact sampled speculation, and tool-call and grammar constraint fast paths. Also accepted: not porting the two features llmp built and measured slower (confidence-budgeted verify; prefill chunks mixed into decode steps).

Rejected: a run-time switch to turn ported fast paths off. Rejected: porting llmp's request scheduling (shortest remaining prompt first with a starvation bound) into `llama-server`.

The owner also clarified that "segmented KV cache" in D-002 means shared-prefix reuse: block-chained prefix keys plus turn-boundary checkpoints, so requests that share a prefix reuse KV (llmp `src/runtime/prefix_key.*`, `src/engine/checkpoint_file.*`).

**Context.** Owner answers in the M0 triage conversation, 2026-12-14. Each feature was offered with llmp's recorded result; none has been measured on this fork.

**Consequences.** Accepted means in scope to evaluate and port; each still has to win on the fork's own measurements against llama.cpp's existing speculative and cache features (D-003). Without an off switch, a same-binary A/B is not available: comparisons are between builds, and a regression is bisected by commit. `llama-server`'s slot scheduling is left as upstream has it.

**Reopen if.** Comparing builds proves too slow or too noisy to gate slices, or a measured server workload shows scheduling is the bottleneck.

## D-015: Kernels are selected by device capability, never by GPU model  (2026-12-14, status: accepted)

**Decision.** Ported kernels, tile sizes and fallbacks are chosen from queried device features and budgets (tensor-core data types, shared-memory and cache sizes, core counts), as in llmp, as far as llama.cpp's structure allows. No allowlist of GPU models or generations for a ported fast path.

**Context.** Accepted by the owner in the M0 triage, 2026-12-14. It is an existing owner rule in llmp (2026-12-04): untested and future GPUs should inherit every applicable fast path. llama.cpp selects per architecture in places (the `mmq-config-*.cuh` files).

**Consequences.** A fast path is bounded by a real architectural limit or a measured crossover, not by the set of GPUs it happened to be tested on. Where llama.cpp's own per-architecture tables are the mechanism, a port extends them rather than adding a model check beside them. Testing on the 3080 Ti and the 4080 SUPER as well as GB10 is what keeps this honest.

**Reopen if.** Upstream's structure makes capability gating impossible for a kernel without a large refactor, or a capability-gated path regresses on a GPU that cannot be tested.

## D-014: Quality is measured and must hold; measurement infrastructure  (2026-12-14, status: accepted)

**Decision.** Speed is not the only gate. Quality is measured, with perplexity or an equivalent measurement, to confirm it is maintained. The owner also accepted four pieces of measurement infrastructure: a three-way A/B harness (upstream `master`, the fork, llmp) built from llmp's `tools/fast_abba.py` and `tools/parity_gate.py`; a fixed benchmark matrix (a small set rerun for every slice, a wider set at each phase close); an output-equivalence gate against upstream `master` (`test-backend-ops` for touched ops plus a logit or perplexity comparison on real weights); and results kept in git (aggregates and provenance under `docs/fast/`, raw logs out).

**Context.** Owner answers in the M0 triage, 2026-12-14. The quality requirement was added by the owner in their own words: "We also need to make sure we do a quality measurement so the quality is maintained (perplexity or equivalent measurements)."

**Consequences.** A slice that changes numerics does not land on a speed result alone. For formats llama.cpp already runs, the reference is upstream `master` on the same file. For a new encoding or architecture (phases 2 and 3), where upstream cannot run the model, the reference has to be an independent one. Which metric, which data and which bounds are not decided; that is an M0 toolchain task ([plan.md](plan.md)) and open question 14 in features.md.

**Reopen if.** The chosen metric fails to catch a real quality loss, or its noise is larger than the differences it has to detect.

## D-013: Non-goals: llmp's product core, diffusion models, new CLI tools, an engine rewrite  (2026-12-14, status: accepted)

**Decision.** Four things are out of scope. llmp's product core is not ported: model switching and paging, the VMM catalog, the prepared-artifact format, the conductor, the management API and llmp's API front door. Image and video diffusion models are not ported. No new CLI tool or binary is added; benchmarking and testing extend the existing ones. llama.cpp's graph and backend architecture is not reshaped to look like llmp's engine; engine-level gains land inside llama.cpp's existing structure.

**Context.** Proposed by the scaffolding agent and accepted by the owner in the M0 triage, 2026-12-14.

**Consequences.** A phase 4 feature that depends on llmp's pager or VMM (for example spilling state to disk under memory pressure) is ported only as far as it works on llama.cpp's own memory model. llmp's scheduling and dispatch gains have to be re-expressed in llama.cpp's graph compute, CUDA graph support and fusion table. The harness is a script outside the binaries, not a new tool in `tools/`.

**Reopen if.** A measured gap cannot be closed inside llama.cpp's structure, or the owner wants one of these as a follow-on project.

## D-012: No CUTLASS dependency  (2026-12-14, status: accepted)

**Decision.** The fork does not take NVIDIA CUTLASS as a build dependency. llmp's CUTLASS-backed GEMMs for NVFP4, MXFP8 and FP8 are rewritten without it, accepting more work and a possible speed loss, or skipped.

**Context.** Chosen by the owner in the M0 triage, 2026-12-14, over an optional build flag and over a required dependency. llmp uses CUTLASS 4.9.0 (BSD-3-Clause) in `src/kernels/ggml/{moe,nvfp4}_cutlass.cu`, `src/kernels/device/mxfp8_cutlass.cu` and `src/kernels/decode/{fp4_gemm,fp8_gemm}.cu`.

**Consequences.** Those files are not ported as they are. On the cells they serve, the fork may not reach llmp's speed; under D-003 that gap is measured, explained and tracked rather than hidden. The fork head already has its own kernels for the NVFP4, MXFP4 and FP8 types, so the baseline shows how much there is to gain before any rewrite. A rewrite of `fp8_gemm.cu` may also remove the one Apache-2.0-derived file noted in D-006. Which GEMMs are rewritten and which are skipped is open question 12 in [features.md](features.md).

**Reopen if.** The measured loss without CUTLASS is large on a format that matters, or upstream llama.cpp adopts CUTLASS itself.

## D-011: Phase 2 encodings are loaded natively from safetensors  (2026-12-14, status: superseded by D-017)

**Decision.** The encodings of phase 2 (EXL3, affine AWQ / GPTQ / MLX, block FP8, the ModelOpt formats) reach the fork by native safetensors loading: llama.cpp reads the original files, with no conversion step into GGUF.

**Context.** Chosen by the owner in the M0 triage, 2026-12-14, over the scaffolding agent's recommendation (new ggml tensor types with conversion into GGUF) and over deciding later. These formats are published as safetensors; llama.cpp loads GGUF only. llmp has readers for them (`src/import/readers/{safetensors,exl3,hf_quant,mlx}.cc`), but as part of an importer that writes llmp's own artifact, not as a run-time loader.

**Consequences.** A new loader surface in llama.cpp, which upstream is unlikely to take; phase 2 is probably fork-only for a long time. A safetensors model does not carry what llama.cpp reads from GGUF metadata (hyperparameters, tokenizer, chat template), so the loader also has to read the Hugging Face config and tokenizer files that sit beside the weights. Relayouts that llmp does at import have to happen at load. Executing these encodings still needs ggml-side tensor types and kernels; only the container changes. The loader parses untrusted files, so upstream's security review rules for loaders apply in full. It also changes which containers the fork supports, which touches D-002's "GGUF only" for phase 3: open question 11 in [features.md](features.md). The loader's design is open question 10.

**Reopen if.** The loader's size or maintenance cost against upstream changes proves out of proportion, or upstream adds its own path for these formats.

## D-010: Ports and comparisons use llmp's head  (2026-12-14, status: accepted)

**Decision.** Ports are taken from, and benchmark comparisons are run against, llmp at whatever its head is at the time. Each slice records the llmp commit it used.

**Context.** Chosen by the owner in the M0 triage, 2026-12-14, over pinning with re-pins at milestones and over a single frozen commit. llmp is under active development; its head changed on the day of the triage.

**Consequences.** Numbers from different slices are not directly comparable to each other on the llmp side, because llmp may have changed in between. A phase-close comparison is run fresh against llmp's head at that time. An llmp change can open a gap in a phase that was at parity; that is new work, not a regression of the fork. The recorded commit is what makes a result reproducible.

**Reopen if.** A moving comparator makes it impossible to tell fork regressions from llmp improvements, or a phase cannot close because llmp keeps moving.

## D-009: Spark work goes through spark-job  (2026-12-14, status: accepted)

**Decision.** All of this project's work on the two Sparks goes through `spark-job`, in the same queue and with the same admission classes llmp uses: `--gpu` (exclusive) for timing, `--gpu-functional` for GPU tests that are not timed, `--shared` for builds and CPU work.

**Context.** Chosen by the owner in the M0 triage, 2026-12-14, over dedicating one Spark to this project and over using the Sparks only at phase close. The Sparks are llmp's primary target and run its timing jobs; `spark-job` (`~/.local/bin/spark-job`) is how those stay exclusive.

**Consequences.** Timing runs of both projects stay clean, at the cost of waiting in a shared queue. Nothing is run on a Spark by plain ssh. A build never runs inside an exclusive job. llmp's `docs/workflow-reference.md` ("Long runs on the Sparks") is the procedure. The workstation stays under `hostlock`.

**Reopen if.** Queue contention with llmp work stalls either project.

## D-008: Upstream is merged into fast, by an agent when the owner asks  (2026-12-14, status: accepted)

**Decision.** `fast` stays in sync with upstream llama.cpp by merging upstream `master` into it. `fast` is never rebased. When the owner asks, an agent runs the merge, resolves conflicts, gets an independent review of any non-trivial conflict resolution, and re-runs the checks and benchmarks before committing the merge. The owner pushes.

**Context.** Chosen by the owner in the M0 triage, 2026-12-14, over owner-only merges and over rebasing. `fast` is the fork's published default branch.

**Consequences.** History is never rewritten, so slice commits and the port ledger stay stable. There is no fixed merge rhythm; a merge happens on request. A merge is its own unit of work with its own check and benchmark run, since upstream changes can move the baseline. An upstream PR branch is cut from upstream `master`, not from `fast`.

**Reopen if.** Merges become so conflict-heavy that a patch-stack layout would be cheaper, or the fork drifts far enough behind that a merge is routinely a multi-day job.

## D-007: Fork rulebook is a block at the top of AGENTS.md; project docs live in docs/fast/  (2026-12-14, status: accepted)

**Decision.** The fork's rulebook is a delimited block (`BEGIN fast-fork block` ... `END fast-fork block`) at the top of the root `AGENTS.md`. Upstream's text stays intact below it. Where the two disagree, the fork block wins on the `fast` branch; upstream's text still governs code style and everything about pull requests, issues and comments on ggml-org/llama.cpp. Project docs live in `docs/fast/`, and fork-only harness scripts live in `scripts/fast/`. `CLAUDE.md` is one line that imports `AGENTS.md`. `README.md` gets a short fork title and banner that links to `docs/fast/README.md`.

**Context.** Chosen by the owner at kickoff from three options (fork block in AGENTS.md, a tracked `AGENTS.local.md`, or replacing AGENTS.md). Upstream owns `AGENTS.md`, `README.md` and `docs/` and edits them often; upstream's own text says forks are exempt from its contribution rules. The README banner was added by the scaffolding agent on the same reasoning and is the owner's to keep or drop.

**Consequences.** An upstream merge conflicts in `AGENTS.md` or `README.md` only when upstream edits the first few lines. Nothing fork-specific goes below the END marker or into upstream's `docs/` files. The fork-owned paths are a short, fixed list (the AGENTS.md block, the README title and banner, `CLAUDE.md`, `docs/fast/`, `scripts/fast/`), so they are easy to exclude when a patch is lifted for an upstream PR. Agents on any harness get the fork rules from the always-loaded file.

**Reopen if.** Upstream merges conflict in these files often enough to cost real time, or upstream adds its own `CLAUDE.md` or `docs/fast/`.

## D-006: The owner's llmp code enters this fork under MIT; third-party notices are kept  (2026-12-14, status: accepted; the CUTLASS question is answered by D-012)

**Decision.** Code that the owner wrote for llmp is relicensed to MIT as it is ported, so it matches llama.cpp's license and every slice can be upstreamed. Files derived from a third party keep that party's copyright line and license notice. A slice records where its code came from (llmp path and commit, and the upstream origin of any third-party part).

**Context.** Chosen by the owner at kickoff. Verified in the repos on 2026-12-14: llama.cpp is MIT ("The ggml authors"); llmp's own code is Apache-2.0 under "llmpalooza contributors", and all of its commits are by the owner. A read-only survey of llmp on the same date found these third-party origins in the kernel code: ggml/llama.cpp (MIT), ExLlamaV3 (MIT), ds4 (MIT), NVIDIA CUTLASS (BSD-3-Clause), FlashAttention-2 by way of vLLM's fork (BSD-3-Clause), and one file adapted from vLLM (Apache-2.0, `src/kernels/decode/fp8_gemm.cu`).

**Consequences.** The owner can relicense only their own code. MIT-origin ports are straightforward. BSD-3-Clause parts need their notice carried (upstream keeps third-party notices in `licenses/`). The vLLM-derived Apache-2.0 part cannot become MIT; it stays under Apache-2.0 in a clearly marked file and is not upstreamable as MIT without a rewrite. llmp's copyleft-linked modules (FFmpeg media decode) are not kernels and are not ported under this decision. How the fork carries non-MIT notices, and whether CUTLASS becomes a build dependency, are open questions in [features.md](features.md).

**Reopen if.** Someone other than the owner contributes to llmp code that is being ported, a third-party origin turns out to have unclear or non-permissive terms, or upstream asks for a different arrangement.

## D-005: Agents commit each slice after an independent agent review; nobody pushes without an explicit request  (2026-12-14, status: accepted)

**Decision.** The loop is build -> independent review -> commit. A fresh-context read-only reviewer agent reviews the whole diff (the builder applies any fixes and the reviewer re-checks them), the checks and benchmarks pass, and then the main agent (the one the owner is talking to) makes one commit per slice on `fast`. Subagents and reviewers never commit. No agent pushes, tags, amends, rebases or otherwise rewrites history, merges upstream, or opens or comments on pull requests or issues, unless the owner explicitly asks for that action in the conversation.

**Context.** Stated by the owner at kickoff: "Our normal workflow should change to allow for agents to commit each slice of work after it has been reviewed but still not allow pushing unless explicitly requested." The owner then chose independent agent review as the gate, over owner review of every slice or owner review of heavy changes only. It mirrors llmp's loop (llmp D-075 and its `docs/workflow.md`).

**Consequences.** This overrides, on `fast`, the line in upstream's AGENTS.md that asks for confirmation before each `git commit`. It does not override upstream's rules for `git push` or any `gh` action; those still need the owner. An unreviewed change stays in the working tree. A commit is a claim that the slice was reviewed, checked and measured, so the commit message says what it contains.

**Reopen if.** An agent commits something unreviewed or pushes without being asked, review quality proves too weak for a class of change, or other contributors join.

## D-004: CUDA first; other backends where a ported feature supports them; a later phase ports the rest  (2026-12-14, status: accepted)

**Decision.** Work targets NVIDIA CUDA first, because that is what llmp implements. Where a ported feature can sensibly apply to other platforms it is applied to as many as it supports, particularly the phase 4 features. After phases 1-4, phase 5 ports the optimizations to WebGPU, Metal and any other relevant backend for which test hardware is available.

**Context.** Stated by the owner at kickoff, with the hardware list: two GB10 DGX Sparks (`spark`, `spark-b`), an RTX 3080 Ti in the workstation, an RTX 4080 SUPER (`wsl`), an Intel Arc Pro B50 (`plex`), an M1 Pro Mac (`m1`), an M5 Max Mac (`mac`) and a Pixel 11 Pro over adb.

**Consequences.** Phases 1-3 are judged on CUDA. Host-side logic (most of phase 4) should not be written against CUDA types. "Other relevant backends" is bounded by the hardware list; which backends that means beyond WebGPU and Metal is an open question in [features.md](features.md).

**Reopen if.** llmp gains another backend, the hardware list changes, or a CUDA-only design blocks a later backend port in a way that is cheap to avoid now.

## D-003: Every step is benchmarked against llmp; no regression to land, parity to close  (2026-12-14, status: accepted, amended by D-018)

**Decision.** At each step the fork is benchmarked to confirm that the gains translated. Prefill and decode are measured separately, in interleaved A/B runs. A perf slice lands only if no measured cell regresses beyond the predeclared gate bound (against the fork before the slice, reusing a cached previous-HEAD build); a correctness or quality fix that regresses speed requires explicit owner sign-off. A phase closes (and baseline / post-merge checkpoints run) with a full three-way comparison against upstream `master` and llmp, where the fork must be at or within a stated tolerance of llmp on the same model, quant and GPU; any remaining gap is explained and tracked as an open item.

**Context.** The owner stated the requirement at kickoff ("At each step of the way, llama.cpp should be benchmarked against llmp to make sure the performance gains translated and are realized") and chose this bar over llmp parity per slice and over measure-and-record-only.

**Consequences.** A benchmark harness and a baseline come before any port. The tolerance value, the benchmark matrix and the harness are not decided yet; they are M0 outputs ([plan.md](plan.md)). Numbers recorded in llmp's docs are llmp's history on llmp's engine, mostly on GB10 and against older llama.cpp builds; they are not measurements of this fork and are never quoted as such. A gain in one phase never offsets a loss in the other.

**Reopen if.** The bar blocks work that is clearly right (for example a correctness fix that costs speed), or the measured noise on a host is larger than the effects being gated.

## D-002: Five phases, in this order  (2026-12-14, status: superseded by D-017)

**Decision.** The work is done in phases:

1. Copy, merge or adopt all of llmp's kernel, scheduling, attention and encoding improvements for the formats and encodings llama.cpp already supports, wired so that every GGUF llama.cpp already supports uses the faster implementations.
2. Port the encodings llmp implements that llama.cpp does not (EXL3 is the named example), so that every quant llmp supports is supported.
3. Add the model architectures llmp supports that llama.cpp does not, only in containers llama.cpp supports (GGUF, per the owner's stated assumption).
4. Port the advanced features llmp implements outside the raw kernels, particularly cache and prediction (adaptive drafter width, history-based predictions, segmented KV cache and the like).
5. After that, port the optimizations to WebGPU, Metal and other relevant backends with test hardware (D-004).

**Context.** Stated by the owner at kickoff, introduced as "I think something like this would be best".

**Consequences.** The order is settled; the breakdown inside each phase is not, and is M0's job. Phase 2 depends on an unanswered question: most of those encodings arrive in safetensors, and llama.cpp loads GGUF ([features.md](features.md), open question 3). "And the like" in phase 4 is bounded by the triage of the proposed rows in features.md.

**Reopen if.** M0's baseline shows a different order would realize gains sooner, or a phase turns out to depend on work placed in a later one.

## D-001: This fork carries llmp's performance work into llama.cpp; upstreaming is a separate track  (2026-12-14, status: accepted; the product-core non-goal is settled by D-013)

**Decision.** The `fast` branch of the owner's llama.cpp fork (`pmeenan/llama.cpp`) is updated with all of the performance optimizations from the llmp project (`~/src/llmp`, `pmeenan/llmp`). llmp is the source; this branch is the target. Individual patches are upstreamed to ggml-org/llama.cpp in parallel, as a separate track that the owner drives.

**Context.** Stated by the owner at kickoff. Verified on 2026-12-14: `fast` equals upstream master at build b13278 (`a10292098`) with no fork commits yet; llmp pins llama.cpp b13046 (`90cbf22e`, an ancestor 232 commits back) and builds on ggml's CUDA kernels with 25 carried patches plus its own kernels.

**Consequences.** The fork holds everything, including work that upstream may never take. Staying close to upstream's patterns keeps merges cheap and patches liftable. llmp's product core (model paging, its artifact format, its serving front door) is not "performance optimizations" by the owner's description; whether any of it is in scope is a proposed non-goal in [vision.md](vision.md), pending triage. "fast-llama.cpp" is a working name taken from the checkout directory.

**Reopen if.** The goal changes from a fork to an upstream-only effort, or llmp stops being the source of truth for an optimization.
