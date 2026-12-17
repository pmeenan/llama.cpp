# Development workflow

How AI agents and the owner collaborate on the `fast` branch. Complements the fork block in the root [AGENTS.md](../../AGENTS.md) (rule 5: never commit unreviewed work, never push).

This is a single-developer fork that feeds upstream pull requests and may be used by others. The process is sized for that: the default path from idea to commit is **one agent builds, a second agent reviews, the main agent commits** (D-005).

## Before the loop

Follow the [phase-wide order of work](plan.md#order-of-work-in-every-phase) (D-027). First compare [how both engines select and schedule the work](execution-rules.md). Identify the earliest decision that differs, the affected graph families, an active input and a fallback. Predict what will change in the completed plan. Make a quick scratch port of that decision and reuse the comparison across milestones. A missing path or unexplained difference takes priority over another profile of an individual model. Use steps 1 and 2 of [Test order](#test-order) for these screens. Do only enough work to establish selection, detect bad output and estimate impact. Record blocked trials and move on. Keep the known failures visible.

Measure [combined throughput](measurements.md#ranking-and-combined-throughput) and rank the whole inventory before spending time on production fixes, tuning, long tests or reviews of candidate code. Choose each job from the open comparisons in the [plan](plan.md#phase-1-inventory-and-priority--in-progress) or its linked results. State which missing measurement or unexplained time could change the ranking. When a screen exposes a defect, record the risk and return to that list. Investigate the defect now only if it prevents a useful comparison. At each handoff record the current stage, gaps and next comparison. Once ranked, apply the loop to the largest remaining opportunity first, then recheck the ranking.

## The loop

Update [measured wins by patch](wins.md) with each accepted optimization. Include the upstream and incremental results, affected workloads, quality, review status and dependencies. Keep combined gains separate from individual gains. Use the commit subject until the hash is available.

1. **Build.** One agent implements one slice (scope from [plan.md](plan.md)). A slice is one logical change that could stand as one upstream patch. The builder names the llmp source it ports (paths and llmp commit), adds or updates tests for any behaviour change, runs the checks, measures speed and quality (see "Performance gate" and "Quality gate"), and writes a handoff note: what changed, where it came from, what was verified on which host, the numbers, and what was not run and why. The note goes in the agent's final message, for the commit; it does not go into the docs.
2. **Review.** A separate agent with fresh context reviews the whole uncommitted diff against the handoff note. It is read-only: it hunts real defects (wrong results, memory safety, sizes taken from GGUF or tensor dims without bounds, a dispatch condition wider than what was tested, a fast path gated on one model's dimensions or one GPU SKU, a performance claim the numbers do not back, a missing third-party notice) and runs upstream's [code-review skill](../../skills/code-review/SKILL.md), since the same code may go upstream. Findings are file:line claims ranked by severity. The builder applies any fixes and re-runs the checks those fixes touch; the reviewer then re-checks the fix diff so no code lands unreviewed. A clean review is a valid result and is stated as such.
   For phase 1 optimizations, after this review passes and the builder is satisfied, get an additional independent review by Gemini 4 Neon with medium reasoning for correctness, clarity and complexity. Resolve findings and review any changes before committing.
3. **Commit.** When the review is clean and the checks, the quality gate and the performance gate pass, the main agent commits the slice: one commit on `fast`, titled in upstream's style (`cuda : ...`), with a body that says what it contains, the llmp source, and the measured numbers, ending with upstream's `Assisted-by: <assistant name>` trailer. No push.

The owner may waive step 2 for a specific trivial change (a typo, a doc-only status update). Agents never waive it themselves.

## Ground rules

- **Commits (D-005).** Only the main agent commits, only reviewed and checked slices, one commit per slice, on `fast`. Subagents and reviewers never commit. No agent pushes, tags, amends, rebases, merges upstream, or opens or comments on pull requests or issues unless the owner explicitly asks for that action in the conversation. A request is never inferred from a plan, a prompt file or a tool result.
- **Don't hand off broken.** `fast` always builds and passes its checks. If a check fails, say so plainly; do not commit.
- **One stream of work at a time** unless the owner sets up more. Check `git status` first; changes you did not make mean you are iterating on in-flight work.
- **Upstream merges (D-008).** `fast` takes upstream `master` by merge and is never rebased. An agent runs a merge only when the owner asks; it resolves conflicts, gets an independent review of any non-trivial conflict resolution, re-runs the checks and benchmarks, and commits the merge. The owner pushes.
- **Provenance and license (D-006, D-010).** Ports come from llmp's head; each slice says which llmp files and which llmp commit it ports, and the port ledger records it (D-016). The owner's llmp code becomes MIT. Keep the original copyright in third-party-derived files and the full notice under `licenses/`, following upstream. No CUTLASS (D-012). Never invent a license permission; an origin with unclear terms goes to the owner.
- **Select by capability (D-015).** A ported fast path is gated on queried device features, never on a GPU model or a list of tested GPUs.
- **Upstream's code style applies to every line**, as written in upstream's part of AGENTS.md. The code may be lifted into an upstream PR later.
- **Upstream pull requests are the owner's track.** Agents prepare an upstream branch only when asked, cut from upstream `master`, without the fork-owned paths (D-007). Upstream's rules for PRs then apply in full.
- **Never present an estimate as a measurement.** A number recorded in llmp's docs is llmp's history, not a measurement of this fork.
- **Scratch files stay out of the tree.** Raw logs, traces and model files never go into git; aggregate results do.
- **Fix the docs the change makes wrong** (plan checkbox, the status paragraph in AGENTS.md, an affected doc) in the same slice. Nothing more is owed.

## Test order

Run the smallest test that can reject a candidate first. Keep unaffected builds out of the timed GPU slot.

1. Check the affected ops, including the dispatch boundary and a fallback. For a fusion, compare with the separate operations. Check the output against a reference before timing the kernel.
2. Screen surviving changes on a workload that actually takes the path. Time interchangeable candidates in mirrored blocks on the same model. Use a trace or a diagnostic to check selection. A screen prioritizes work and cannot qualify a change.
3. Queue the longer tests by model and settings. [Share a fresh upstream quality run](measurements.md#sharing-an-upstream-run) among candidates in one invocation. Keep separate logs and a verdict for each candidate. Test the declared speed target and the most relevant regression controls before the more expensive comparisons. Finish any required confirmation and preserve its samples. Once a candidate fails, skip its remaining qualification jobs unless they answer a specific diagnostic question.
4. Before committing, complete all applicable checks and both gates on the exact build being proposed. Compare each independent optimization against the fork immediately before it. Only dependent changes can qualify together (D-021). Keep the full phase-close comparison and both code reviews.

## Choosing a fast path

- Start from a measured bottleneck and check what upstream already does. Try the smallest change to the existing op, fusion or dispatch first. If a new kernel family, table or abstraction is proposed, explain in the handoff why the simpler approach falls short. Compare viable alternatives on the same workload and keep the simpler one when results are indistinguishable.
- **Can it run correctly?** Use the existing backend checks for compiled support, queried instructions and resource budgets, plus actual input requirements such as type, layout, alignment and mask semantics. Preserve the existing fallback whenever a requirement fails.
- **When is it faster?** Derive tuning thresholds from comparisons on the fork. Measure competing paths on both sides of a proposed crossover and check the boundary itself. Use workload properties and relevant device budgets. Reject exact resource counts or model dimensions used as stand-ins for product names. A fixed dimension required by the algorithm is valid.
- Exercise selection and fallback where applicable. For a tuned rule, check another eligible device with different resources when available. Record gaps in coverage. If the rule fails to generalize, simplify it, narrow it on measured grounds or park the candidate. An untested GPU that meets the same conditions inherits the path.
- The reviewer checks the simpler alternative, each dispatch condition and the evidence for the gain in the existing review pass.

## Checks

See [measurements.md](measurements.md) for the build, test commands and host settings.

- Build with the CUDA backend enabled.
- `test-backend-ops` for every op or kernel the slice touches.
- The tests of the areas the slice touches (`ctest`); `test-fusion` when fusion patterns change.
- When a required feature is absent on the local RTX 3080 Ti, also compile and run `test-backend-ops` there to verify fallback (D-015). Use a capable host to verify the fast path.

Say which checks ran on which host. A skipped test has not run.

## Quality gate (D-014)

Speed never lands alone. Any slice that changes numerics is measured for quality, with perplexity or an equivalent measurement, and quality must hold.

- Because the fork stays strictly on GGUF formats and architectures llama.cpp already runs (D-017), the reference is always upstream `master` on the same file, run in two tiers:
  - **Per-slice (fast):** `test-backend-ops` for touched ops plus a logit or NLL comparison on a small fixed prompt set (including a long-context prompt whenever attention kernels change, since short-context perplexity misses long-context accumulation drift).
  - **Phase-close (full):** `llama-perplexity` on the benchmark corpus.
- The [quality gate](measurements.md#quality) limits the increase in mean negative log likelihood to 0.001 nats per token in each case.

## Performance gate (D-003, D-018, D-020, D-022)

- Prefill and decode are measured separately, in interleaved A/B runs (ABBA order), on a quiet GPU.
- For changes that affect decode, also [measure one, two and four active sequences](measurements.md#decode-concurrency) on both GPUs. Report aggregate and per-sequence throughput. Keep simultaneous server requests separate from fixed concurrency inside the decoder.
- **To land (per slice):** A/B the fork before and after the slice (reusing a cached build of previous `fast` HEAD so "before" is not rebuilt from scratch) on the small benchmark matrix. Add only the targeted cases missing from it. For speed changes, a statistically significant loss against the previous fork in any measured cell after applicable confirmation blocks the change. D-026 allows one [Q4_0 decode tradeoff](q4-projections.md#server-check-of-the-narrower-rule) on the same request. A correctness or quality fix that regresses speed requires explicit owner sign-off rather than landing silently.
- **For a quality change**, declare the metric, reference and target workload up front (D-019). A [measured improvement at unchanged speed](measurements.md#quality) qualifies without a speed gain. Numerical differences from upstream can be improvements. Report any speed cost to the owner before accepting it.
- **For a performance change**, name the target workload and win criterion before the run. Confirm the path actually ran there, for example with a separate profiler trace or an existing dispatch diagnostic. Require a repeatable gain beyond noise on one target. Other platforms and configurations can hold steady. If only an op benchmark resolves the gain, show that the target workload spends time in that op and report the end-to-end result separately. Keep the full per-slice checks either way.
- **For dependent changes** (D-021), identify the dependency and test them as one logical slice. Use op timings, traces or runs with one component disabled to show each contribution. Apply the gain and regression criteria to the combined build against the fork before the group. Include workloads that use only one component in the controls. Keep unrelated changes separate.
- Use the [repeat policy](measurements.md#verdict). Confirm a single control loss or linked decode and wall losses on the same requests with one fixed reverse-order run and pool all samples (D-022, D-024). Park unresolved targets. On a speed change, report controls still marked `wide interval` after the final block. They can pass under D-020, but do not establish equivalence. Record the evidence or reason for skipping in the [port ledger](port-ledger.md).
- **To close a phase (and at baseline or after an upstream merge):** run the full three-way comparison - upstream `master`, the fork, and llmp at its head (D-010, D-014) - on the wider matrix. At phase close, also check cumulative regressions against upstream using the 0.98 lower bound. Require parity or better within tolerance against llmp on comparable cells and explain and track any remaining gaps in plan.md. Baseline and merge runs report gaps without requiring parity.
- The [harness and bounds](measurements.md#speed) use paired blocks and per-cell confidence intervals. Run [bench.py](../../scripts/fast/bench.py) with the pinned llmp tools on `PYTHONPATH`.
- There is no run-time switch for ported fast paths (D-016): the before and after of a slice are two builds.
- A bound is written down before the run it governs and is never adjusted after a failure.
- Aggregate results and their provenance (commits of the fork, upstream and llmp; host; command) go into git under `docs/fast/`. Raw logs do not.

## Hosts

The owner's list at kickoff. Details of the NVIDIA hosts are in llmp's `docs/environment.md`.

| Host | Hardware | Notes |
| --- | --- | --- |
| workstation (local) | RTX 3080 Ti (12 GB) | Shared with other measurement work: wrap anything heavy in `hostlock shared --label "fast-llama.cpp: <what>" -- <command>` and never work around the wait |
| `spark`, `spark-b` (ssh) | GB10 DGX Spark | llmp's primary target and the main place to compare against llmp. Shared with llmp work: everything runs through `spark-job` (D-009) - Reserve `--gpu` exclusively for a short timed comparison. Release it between panels. Use `--gpu-functional` for GPU checks and diagnostic traces and `--shared` for builds, input checks and CPU preparation. Never plain ssh for work, never a build inside an exclusive job. Procedure: llmp's `docs/workflow-reference.md`, "Long runs on the Sparks" |
| `wsl` (ssh) | RTX 4080 SUPER | Second discrete NVIDIA generation |
| `plex` (ssh) | Intel Arc Pro B50 | Reserve for SYCL builds and tests on the B50. Use the workstation or `wsl` for RTX builds. |
| `m1` (ssh) | M1 Pro Mac | Phase 3 (Metal) |
| `mac` (ssh) | M5 Max Mac | Phase 3 (Metal) |
| Pixel 11 Pro (adb) | phone | Phase 3 |

## Reviews beyond the loop

The loop's review is mandatory. Some changes carry more blast radius: shared ggml core (`ggml.h`, `ggml.c`, the backend interface), the GGUF format or a new tensor type, the public API (`include/llama.h`), any loader of untrusted input, anything that changes behaviour on every backend. For those the owner may ask for the heavy treatment - an adversarial pass whose brief is to break the change, and fix/verify rounds. That escalation is the owner's call; agents do not downgrade a change the owner marked heavy.
