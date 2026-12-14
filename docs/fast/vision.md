# Vision

## What this is

llmp ("llmpalooza", `~/src/llmp`) is the owner's independent CUDA inference runtime. Over many milestones it accumulated performance work that llama.cpp does not have: faster matmul and attention kernels for the GGUF encodings, fusion and dispatch changes, kernels for encodings llama.cpp cannot load, model architectures, and host-side cache and prediction features. llmp already builds on ggml's CUDA kernels (it pins a llama.cpp build and carries patches on top), so much of that work is close to llama.cpp's shape.

This project carries that work into llama.cpp, on the `fast` branch of the owner's fork, in five phases (D-002). The fork holds all of it. Individual patches are upstreamed to ggml-org/llama.cpp in parallel, by the owner, as a separate track (D-001).

Two facts shape what "carrying it over" can mean:

- **llmp's speed is not all in its kernels.** Part of it comes from llmp's engine: CUDA graphs captured per shape, launch ordering, a step driver that skips the scheduler, fusions and thresholds chosen by a planner from measured tables. Those do not copy over as files. They need a llama.cpp-shaped equivalent, or they do not translate. How much of the gap they account for is the first open question in [features.md](features.md).
- **llmp's recorded gains are not predictions for this fork.** They were measured on llmp's engine, mostly on GB10, against older llama.cpp builds, and upstream has moved since. The fork's own baseline is measured first (D-003).

## Who it's for

1. **The owner**, who wants llmp's measured gains available in llama.cpp, and a tested place to cut upstream patches from.
2. **llama.cpp users on NVIDIA GPUs** who can run the fork to get the gains before, or without, upstream acceptance.
3. **Upstream maintainers and reviewers**, who receive individual patches that have already been measured and reviewed here.
4. **Users of other backends** (Metal, WebGPU and others), from phase 4's portable features and phase 5.

## Success criteria

Drafted by the scaffolding agent from the kickoff brief; the owner confirms or rewrites them in M0. Each is checked by measurement. The numbers marked "set in M0" do not exist yet.

- **Nothing that works upstream breaks.** Every GGUF that upstream llama.cpp runs on CUDA at the fork's merge base also runs on the fork, with output quality equivalent to upstream's within upstream's own run-to-run variance (comparison method set in M0).
- **Phase 1 gains are realized, per phase of inference.** On the benchmark matrix (set in M0), the fork does not regress against upstream `master` beyond the predeclared gate bound in any cell (unless an explicit owner-approved correctness or quality fix requires it), for prefill and for decode separately, and is at or within the tolerance (set in M0) of llmp on the same model, quant and GPU. Any remaining gap has a measured explanation.
- **Quality is maintained.** Every change to numerics is measured with perplexity or an equivalent measurement, and the result holds against the reference within a stated bound (D-014; metric and bound set in M0).
- **Phase 2: every weight encoding llmp executes can be run by the fork**, loaded natively from the safetensors files it is published in (D-011). The list of encodings is closed by M0's diff of llmp's encodings against ggml's tensor types. Where llmp's kernel depends on CUTLASS, the fork's version may be slower (D-012); that gap is measured and stated.
- **Phase 3: every architecture in scope that llmp serves and upstream lacks runs on the fork from GGUF**, checked against an independent reference on real weights. The list is closed by M0's diff of llmp's mappings against `src/models/`.
- **Phase 4 features win where they run.** Each ported cache or prediction feature shows a measured gain on the workloads it targets and is neutral or off elsewhere. A feature described as lossless does not change output.
- **The fork stays mergeable.** Upstream `master` keeps being merged into `fast`, and a slice can be lifted into an upstream PR without untangling it from fork-only files.
- **Phase 5:** the ported optimizations run on WebGPU and Metal on the hardware listed in [workflow.md](workflow.md), each measured against that backend's own upstream baseline.

## Non-goals

All decided by the owner (at kickoff, or in the M0 triage of 2026-12-14).

- **New containers in phase 3.** Architectures are added only in containers llama.cpp supports, which the owner assumed to mean GGUF (D-002). Reason: scope. Phase 2's safetensors loader (D-011) raises whether that still holds: open question 11 in [features.md](features.md).
- **Non-CUDA backends before phase 5**, except where a ported feature supports them for free (D-004). Reason: llmp implements CUDA only.
- **Agents pushing or opening upstream PRs.** Both need the owner's explicit request (D-005). Reason: upstream limits and scrutinizes AI-assisted contributions, and the owner is responsible for every line.
- **llmp's product core** (D-013): model switching and paging, the VMM catalog, the prepared-artifact format, the conductor, the management API and the API front door. Reason: the scope is performance optimizations plus cache and prediction features; this is llmp's product, and llama.cpp has its own loader and server.
- **Image and video diffusion models** (D-013). Reason: llama.cpp has no diffusion pipeline to add an architecture to.
- **A new CLI tool or binary** (D-013). Reason: upstream rejects new tools without prior discussion, and the existing ones (`llama-bench`, `llama-server`, `test-backend-ops`) cover benchmarking and testing.
- **Rewriting llama.cpp's graph or backend architecture** to look like llmp's engine (D-013). Reason: it would make merges and upstreaming impractical; engine-level gains land as changes inside llama.cpp's existing structure.
- **A CUTLASS dependency** (D-012). Reason: owner decision; llama.cpp does not use it.
- **Changing `llama-server`'s request scheduling** (D-016). Reason: owner decision; left as upstream has it.
- **A run-time switch for ported fast paths** (D-016). Reason: owner decision; builds are compared instead.
