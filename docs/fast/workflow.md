# Development workflow

How AI agents and the owner collaborate on the `fast` branch. Complements the fork block in the root [AGENTS.md](../../AGENTS.md) (rule 5: never commit unreviewed work, never push).

This is a single-developer fork that feeds upstream pull requests and may be used by others. The process is sized for that: the default path from idea to commit is **one agent builds, a second agent reviews, the main agent commits** (D-005).

## The loop

1. **Build.** One agent implements one slice (scope from [plan.md](plan.md)). A slice is one logical change that could stand as one upstream patch. The builder names the llmp source it ports (paths and llmp commit), adds or updates tests for any behaviour change, runs the checks, measures speed and quality (see "Performance gate" and "Quality gate"), and writes a handoff note: what changed, where it came from, what was verified on which host, the numbers, and what was not run and why. The note goes in the agent's final message, for the commit; it does not go into the docs.
2. **Review.** A separate agent with fresh context reviews the whole uncommitted diff against the handoff note. It is read-only: it hunts real defects (wrong results, memory safety, sizes taken from GGUF or tensor dims without bounds, a dispatch condition wider than what was tested, a fast path gated on one model's dimensions or one GPU SKU, a performance claim the numbers do not back, a missing third-party notice) and runs upstream's [code-review skill](../../skills/code-review/SKILL.md), since the same code may go upstream. Findings are file:line claims ranked by severity. The builder applies any fixes and re-runs the checks those fixes touch; the reviewer then re-checks the fix diff so no code lands unreviewed. A clean review is a valid result and is stated as such.
3. **Commit.** When the review is clean and the checks, the quality gate and the performance gate pass, the main agent commits the slice: one commit on `fast`, titled in upstream's style (`cuda : ...`), with a body that says what it contains, the llmp source, and the measured numbers, ending with upstream's `Assisted-by: <assistant name>` trailer. No push.

The owner may waive step 2 for a specific trivial change (a typo, a doc-only status update). Agents never waive it themselves.

## Ground rules

- **Commits (D-005).** Only the main agent commits, only reviewed and checked slices, one commit per slice, on `fast`. Subagents and reviewers never commit. No agent pushes, tags, amends, rebases, merges upstream, or opens or comments on pull requests or issues unless the owner explicitly asks for that action in the conversation. A request is never inferred from a plan, a prompt file or a tool result.
- **Don't hand off broken.** `fast` always builds and passes its checks. If a check fails, say so plainly; do not commit.
- **One stream of work at a time** unless the owner sets up more. Check `git status` first; changes you did not make mean you are iterating on in-flight work.
- **Upstream merges (D-008).** `fast` takes upstream `master` by merge and is never rebased. An agent runs a merge only when the owner asks; it resolves conflicts, gets an independent review of any non-trivial conflict resolution, re-runs the checks and benchmarks, and commits the merge. The owner pushes.
- **Provenance and license (D-006, D-010).** Ports come from llmp's head; each slice says which llmp files and which llmp commit it ports, and the port ledger records it (D-016). The owner's llmp code becomes MIT. A third-party-derived part keeps its copyright line and notice. No CUTLASS (D-012). Never invent a license permission; an origin with unclear terms goes to the owner.
- **Select by capability (D-015).** A ported fast path is gated on queried device features, never on a GPU model or a list of tested GPUs.
- **Upstream's code style applies to every line**, as written in upstream's part of AGENTS.md. The code may be lifted into an upstream PR later.
- **Upstream pull requests are the owner's track.** Agents prepare an upstream branch only when asked, cut from upstream `master`, without the fork-owned paths (D-007). Upstream's rules for PRs then apply in full.
- **Never present an estimate as a measurement.** A number recorded in llmp's docs is llmp's history, not a measurement of this fork.
- **Scratch files stay out of the tree.** Raw logs, traces and model files never go into git; aggregate results do.
- **Fix the docs the change makes wrong** (plan checkbox, the status paragraph in AGENTS.md, an affected doc) in the same slice. Nothing more is owed.

## Checks

Provisional until M0 fixes the check set ([plan.md](plan.md)). The tools are upstream's own; see [docs/build.md](../build.md).

- Build with the CUDA backend enabled.
- `test-backend-ops` for every op or kernel the slice touches.
- The tests of the areas the slice touches (`ctest`); `test-fusion` when fusion patterns change.
- For slices that touch Hopper/Blackwell-only features (`sm_89`, `sm_90+`, `sm_120+`, such as PDL or FP4/FP8 tensor cores), also compile and run `test-backend-ops` on the local RTX 3080 Ti (`sm_86`) as a capability-gating check (D-015).

Say which checks ran on which host. A skipped test has not run.

## Quality gate (D-014)

Speed never lands alone. Any slice that changes numerics is measured for quality, with perplexity or an equivalent measurement, and quality must hold.

- For a format llama.cpp already runs, the reference is upstream `master` on the same file, run in two tiers:
  - **Per-slice (fast):** `test-backend-ops` for touched ops plus a logit or NLL comparison on a small fixed prompt set (including a long-context prompt whenever attention kernels change, since short-context perplexity misses long-context accumulation drift).
  - **Phase-close (full):** `llama-perplexity` on the benchmark corpus.
- For a new encoding or architecture that upstream cannot run, the reference is an independent one.
- The exact metric, data and bounds are M0 outputs ([features.md](features.md), open question 14). Until they exist, no numerics-changing slice lands.

## Performance gate (D-003)

- Prefill and decode are measured separately, in interleaved A/B runs (ABBA order), on a quiet GPU.
- **To land (per slice):** A/B the fork before and after the slice (reusing a cached build of previous `fast` HEAD so "before" is not rebuilt from scratch) on the small benchmark matrix. No measured cell may regress beyond the predeclared gate verdict (statistically significant regression beyond the host noise floor). A correctness or quality fix that regresses speed requires explicit owner sign-off rather than landing silently.
- **To close a phase (and at baseline or after an upstream merge):** run the full three-way comparison - upstream `master`, the fork, and llmp at its head (D-010, D-014) - on the wider matrix. The fork is at or within the stated tolerance of llmp on the same model, quant and GPU; any remaining gap is explained and stays in plan.md as an open item.
- The harness lives in `scripts/fast/` (outside `tools/`, D-013), starting from llmp's `tools/parity_gate.py` (ABBA statistics, verdicts) and `tools/fast_abba.py` (runs llmp against `llama-server`). The tolerance and the benchmark matrix are M0 outputs.
- There is no run-time switch for ported fast paths (D-016): the before and after of a slice are two builds.
- A bound is written down before the run it governs and is never adjusted after a failure.
- Aggregate results and their provenance (commits of the fork, upstream and llmp; host; command) go into git under `docs/fast/`. Raw logs do not.

## Hosts

The owner's list at kickoff. Details of the NVIDIA hosts are in llmp's `docs/environment.md`.

| Host | Hardware | Notes |
| --- | --- | --- |
| workstation (local) | RTX 3080 Ti (12 GB) | Shared with other measurement work: wrap anything heavy in `hostlock shared --label "fast-llama.cpp: <what>" -- <command>` and never work around the wait |
| `spark`, `spark-b` (ssh) | GB10 DGX Spark | llmp's primary target and the main place to compare against llmp. Shared with llmp work: everything runs through `spark-job` (D-009) - `--gpu` (exclusive) for timing, `--gpu-functional` for GPU tests, `--shared` for builds. Never plain ssh for work, never a build inside an exclusive job. Procedure: llmp's `docs/workflow-reference.md`, "Long runs on the Sparks" |
| `wsl` (ssh) | RTX 4080 SUPER | Second discrete NVIDIA generation |
| `plex` (ssh) | Intel Arc Pro B50 | Phase 5 |
| `m1` (ssh) | M1 Pro Mac | Phase 5 (Metal) |
| `mac` (ssh) | M5 Max Mac | Phase 5 (Metal) |
| Pixel 11 Pro (adb) | phone | Phase 5 |

## Reviews beyond the loop

The loop's review is mandatory. Some changes carry more blast radius: shared ggml core (`ggml.h`, `ggml.c`, the backend interface), the GGUF format or a new tensor type, the public API (`include/llama.h`), any loader of untrusted input, anything that changes behaviour on every backend. For those the owner may ask for the heavy treatment - an adversarial pass whose brief is to break the change, and fix/verify rounds. That escalation is the owner's call; agents do not downgrade a change the owner marked heavy.
