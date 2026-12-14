# Plan

**This is a living document.** Milestones will be re-scoped, re-ordered, split, or added as planning conversations and findings come in. That churn is expected; what is *not* allowed is silent change. Scope changes get a decision-log entry; progress is reflected here by checking boxes and updating status lines as work lands.

Check a box only when the item is done and verified; partially done items stay unchecked, optionally with a note. A port item is done when it is committed after review with its speed and quality measurements recorded (D-003, D-005, D-014), not when the code exists.

**Status legend:** `pending`, `in progress`, `done`, `parked`

**Naming.** P1-P5 are the owner's five phases (D-002). M0 is the planning milestone below. The milestones inside a phase are named in M0.

## M0 - Plan the plan  `in progress`

Goal: turn the kickoff brief into a settled vision, feature matrix, architecture and milestone ladder - through planning conversations with the owner plus targeted measurement where a decision needs evidence.

- [x] Repo scaffolding for the AI-directed workflow (uncommitted until the owner has read it).
- [ ] Feature triage: walk [features.md](features.md) with the owner; promote or reject every `proposed` row; answer the open questions; record significant calls in [decisions.md](decisions.md). *Held 2026-12-14 (D-008 to D-016). Left open: the two phase 3 rows the owner deferred until the port inventory (now done: open questions 11 and 15 have their data), the owner call on patches 0022 and 0027 (16), and the open questions that need evidence (1, 2, 5, 12, 14) or come later (10, 13).*
- [x] Decide how `fast` syncs with upstream (D-008) and how this project shares the Sparks with llmp work (D-009).
- [x] Port inventory: llmp's 25 ggml patches, its encodings and its architectures, each diffed against the fork head. Output: [port-ledger.md](port-ledger.md), first version (D-016). *Done 2026-12-14 with stated limits: the patch check is a text merge with nothing built, and the architecture check compares names with nothing loaded. llmp's own kernels are not itemized yet; that follows the baseline.* Findings that change the plan: nine of the patches are inert outside llmp's build until their guard is removed; upstream already landed the idea of patch 0014; by name, no text LLM is missing from llama.cpp.
- [ ] Harness: make a three-way A/B run (upstream `master`, the fork, llmp at its head) work from local builds in `scripts/fast/`, starting from llmp's `tools/fast_abba.py` and `tools/parity_gate.py` (D-014). Verify `llama-server` overhead and jitter against `llama-bench`, and confirm CUDA graphs are active in the benchmarked configuration. Output: one documented command per host; on the Sparks it runs under `spark-job` (D-009).
- [ ] Quality gate: choose the two-tier metric (fast per-slice logit/NLL check including long-context for attention changes; full `llama-perplexity` at phase close), the data and the bounds, and the reference for models upstream cannot run (D-014, open question 14). Output: one documented command and a written bound.
- [ ] Baseline spike: run the harness on a starter matrix (including short and long prefill and decode context lengths) on a Spark and on the 3080 Ti, upstream `master` against llmp, prefill and decode separately. Output: the current gap per cell and the noise floor per host. This sets the parity tolerance and the matrix (open question 5), shows where phase 1 should start, and shows what the CUTLASS-backed kernels are worth (open question 12).
- [ ] Attribution spike: on two models from the baseline, profile both engines and split the gap into kernel time, `ggml-cuda` dispatch/graph overhead, and `llama-server` overhead (open question 1). Output: a short table, and the decision on how llmp's engine-level gains land inside llama.cpp's structure (D-013).
- [ ] First full draft of [architecture.md](architecture.md), including where ported kernels live and how they are selected (open question 2).
- [ ] Toolchain decisions: build configuration per host (persistent build dirs, `ccache`, rolling previous-HEAD build cache for fast before/after A/B, host-scoped `CMAKE_CUDA_ARCHITECTURES` for dev builds), the check set per slice, where results are recorded in `docs/fast/`. Record the ones that are expensive to reverse in decisions.md.
- [ ] Rewrite the provisional ladder below into real milestones with exit criteria.

**Exit criteria:** the owner says the plan is good enough to build from; the questions that block phase 1 are answered (1, 2, 5, 14 - the rest may ride along); the harness, the quality gate and a baseline exist; the first milestones have scopes. M0 is a conversation, not a phase - it exits on the owner's call, not on a checklist reaching zero.

## Provisional milestone ladder  `pending - to be rewritten in M0`

The order of P1-P5 is settled (D-002). Everything inside them is a sketch by the scaffolding agent - do not start work from these entries. Ordered by risk inside each phase: the measuring substrate and one end-to-end port before breadth.

- **P1a - One patch, end to end.** Forward-port a single carried ggml patch (the vector-FlashAttention skip already on `origin/pr/cuda-fattn-vec-skip-masked` is the natural first) through the whole loop: build, checks, quality gate, three-way measurement, review, commit. Proves the harness, the gates and the workflow before there is volume.
- **P1b - The rest of the carried patches.** By the groups in [port-ledger.md](port-ledger.md): the four fixes and the six speed patches that take effect as they are, then the four that need a guard removed or a caller, then the three that need a rebase (0029, the fused MMQ epilogues, as its own slice). 0014 and 0016 are checked against upstream's #32921 instead of ported. This is where conflict cost with upstream is learned (feeds open question 2).
- **P1c - llmp's own kernels for existing GGUF encodings.** Matmul first (Q4_K / Q8_0 and siblings, decode-time products), then attention, then MoE - each ordered by the gap the baseline shows. CUTLASS-backed kernels are rewritten or skipped (D-012).
- **P1d - Scheduling, dispatch and fusion.** Shape depends entirely on the attribution spike. May move ahead of P1c if dispatch turns out to be most of the gap.
- **P1 close.** Full matrix against llmp's head at that time (D-010); every remaining gap explained (D-003).
- **P2 - New encodings.** The native safetensors loader first (D-011; its design is open question 10), then EXL3 as the owner's named example, then the others.
- **P3 - New architectures.** The inventory found no text LLM missing by name, so this starts as a verification pass: load what llmp serves, compare against an independent reference on real weights, and port only what fails. Known candidates are a few drafter file formats and, if speech is in scope, Breeze-TTS-2 and possibly Whisper.
- **P4 - Cache and prediction.** The features confirmed in features.md, each measured against llama.cpp's existing equivalent first. They are host-side, so they are measured on at least one non-CUDA backend as well (D-004).
- **P5 - Other backends.** Metal and WebGPU, then whichever others are selected from the hardware list.

Two tracks run alongside, outside the ladder: merging upstream `master` into `fast`, which an agent does when the owner asks (D-008), and upstream pull requests, which the owner drives.
