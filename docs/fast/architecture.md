# Architecture

> **Phase 1 draft.** The [baseline and traces](measurements.md) determine which existing paths to investigate first.

llama.cpp's own architecture is documented upstream ([docs/build.md](../build.md), [docs/ops.md](../ops.md), [docs/development/](../development/HOWTO-add-model.md)). This file covers only what the fork adds or changes.

## Fixed points (from decisions)

- **llmp is the source, `fast` is the target** (D-001). Code flows one way, from llmp's head (D-010). Nothing in this fork depends on llmp at build or run time; llmp is needed only as the benchmark comparator.
- **The structure is llama.cpp's, and it is not rewritten** (D-013). Ported work lands inside llama.cpp's existing layers (ggml ops and backends, `src/` model graphs, `common/`, `tools/server`). llmp's engine-level gains become changes to llama.cpp's own mechanisms - its CUDA graph capture, its fusion table, its graph plan. No second scheduler, no new binary.
- **Not ported:** llmp's paging and VMM catalog, its artifact format, its serving front door, diffusion models (D-013), and native safetensors loading, new weight encodings, or new model architectures (D-017). The fork stays GGUF-only and optimizes the formats and architectures llama.cpp already supports.
- **`fast` takes upstream by merge** and is never rebased (D-008).
- **Fork-owned paths are a fixed short list:** the block at the top of `AGENTS.md`, the title and banner in `README.md`, `CLAUDE.md`, `docs/fast/`, and `scripts/fast/` (D-007).
- **CUDA first** (D-004). Host-side logic is written without CUDA types so that it can serve other backends.
- **Kernels are selected by device capability**, never by GPU model (D-015).
- **No CUTLASS** (D-012). Kernels that llmp builds on it are rewritten without it or skipped.
- **Every ported file has a recorded origin and license** (D-006), tracked in the port ledger (D-016).
- **Two gates, measured outside the binaries.** Speed per phase of inference - prefill and decode separately - against the fork's previous build, upstream `master` and llmp (D-003, D-014). Quality by perplexity or an equivalent measurement (D-014). There is no run-time switch for ported fast paths; comparisons are between builds (D-016).

## What the two codebases look like (verified 2026-12-14)

Items marked (survey) come from a read-only agent survey of llmp at `3e68c222` and were not individually re-checked.

- The baseline `fast` tree at `be008ced5` has the same build inputs as upstream b13278 (`a10292098`).
- llmp pins llama.cpp b13046 (`90cbf22e`), an ancestor of the fork head, 232 commits back. It compiles ggml's tensor code and CUDA kernels under its own dispatch and at the original survey carried 25 patches (`third_party/patches/ggml/`). The [phase 1 inventory](phase-1-inventory.md) tracks later additions.
- llmp's own CUDA is about 144K lines: about 95K in `src/kernels/ggml/` (kernels over ggml types; 50 of those files include ggml's `mmq.cuh` or `common.cuh` directly) and about 45K in `src/kernels/decode/` (llmp's own per-encoding decoder family). All of `ggml/src/ggml-cuda/` at the fork head is about 58K lines.
- llmp does not run a GGUF file directly. It imports into its own artifact, but keeps every GGUF tensor's ggml type and bytes; no relayout of GGUF block types was found that its fast kernels depend on. Import-time relayouts exist for NVFP4 / MXFP8 / MXFP4 only (scale atoms for CUTLASS, expert stacking). (survey)
- llmp's kernel bodies take raw pointers and strides and are comparatively liftable. Selection, fusion and thresholds live elsewhere: a planner, measured rank tables, per-architecture tables. Workspace, graphs and launch ordering come from llmp's engine. (survey)
- llmp selects kernels by queried device features (`src/execution/registry.h`). Its tested GPUs are GB10, RTX 3080 Ti and RTX 4080 SUPER. (survey)
- The fork head already has, in `ggml-cuda`: the `MXFP4`, `NVFP4` and `F8_E4M3` tensor types, a fusion mechanism with a golden-baseline test (`fusion.cu`, `tests/fusion`), per-architecture MMQ configs, and kernels for several architectures llmp also covers. Overlap is real and item-by-item.
- `llama-server` already has speculative decoding with draft-model and n-gram implementations, context checkpoints, a RAM prompt cache and slot save/restore ([docs/speculative.md](../speculative.md)).

## Phase 1 integration

- **Matrix products.** Start at `ggml_cuda_mul_mat` and `ggml_cuda_mul_mat_id` in `ggml-cuda.cu`. Compare the existing vector, small-batch and MMQ choices before adding a kernel. Keep data layout, scratch allocation and stream ownership with the backend. Reuse its type, stride, alignment, compiled-architecture and device checks. Preserve the current path outside measured eligibility. Compare both sides and the boundary of any crossover, including eligible hardware with different resource budgets.
- **Attention.** `ggml_cuda_get_best_fattn_kernel` in `fattn.cu` drives support, workspace size and execution. Keep those decisions consistent. Extend the selected implementation in place first. Sparse hints, explicit masks, indexed bias and compacted KV rows have different semantics. A shape or a model name cannot establish causality.
- **Scheduling and fusion.** Investigate kernel time first where products dominate. Attribute host gaps separately before changing graph reuse or submission. Use `ggml_cuda_try_fuse` and the existing graph traversal for matching, with the same consumer, aliasing and lifetime checks as other fusions. Compare to unfused execution and run `test-fusion`. Keep host interfaces free of CUDA types. Change the model graph only for a measured need.
- **Server scheduling.** Adapt [llmp's scheduling choices](port-ledger.md#server-request-scheduling) inside `tools/server` (D-023). Check cache reuse, batch compatibility, fairness and cancellation as well as throughput.
- **Source placement.** Use the existing files in `ggml/src/ggml-cuda/`. Revisit a separate directory only if large, separately measured families justify it. Use [the selection rules](workflow.md#choosing-a-fast-path) for any new predicate.

### Vector attention

Patch 0025 changes work inside `flash_attn_ext_vec` in `fattn-vec.cuh`. It needs no new device feature or crossover. A warp can omit a block of keys only if the explicit mask hides every key from every live query. A finite bias, a visible lane or a visible second query must keep the computation. Never skip a synchronization involving other warps. Preserve accumulation, sinks and the final reduction. Do not change the tile and MMA alternatives.

Each lane loads the mask for the key whose dot product it will retain. After the warp vote, it reuses this value for the score and participates in the warp maximum. The [skip-only version](vector-attention.md) read the mask again for every dot product in a group and missed the fully visible control bound.

## Measurement and later phases

[External scripts](measurements.md) run upstream, the previous and current fork binaries, and llmp. The benchmark interpreter imports llmp's tools. No built target links to llmp. Compare server timings to `llama-bench` and inspect separate traces before attributing an end-to-end difference to a kernel.

Phase 2 extends the host-side cache and speculative implementations in `common/` and `tools/server/`. Phase 3 evaluates equivalent mechanisms in other backends.
