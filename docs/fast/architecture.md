# Architecture

> **Status: skeleton.** The first full draft is an M0 exit criterion; what is written here now is the load-bearing shape already settled, so drafting can build on it rather than re-derive it.

llama.cpp's own architecture is documented upstream ([docs/build.md](../build.md), [docs/ops.md](../ops.md), [docs/development/](../development/HOWTO-add-model.md)). This file covers only what the fork adds or changes.

## Fixed points (from decisions)

- **llmp is the source, `fast` is the target** (D-001). Code flows one way, from llmp's head (D-010). Nothing in this fork depends on llmp at build or run time; llmp is needed only as the benchmark comparator.
- **The structure is llama.cpp's, and it is not rewritten** (D-013). Ported work lands inside llama.cpp's existing layers (ggml ops and backends, `src/` model graphs, `common/`, `tools/server`). llmp's engine-level gains become changes to llama.cpp's own mechanisms - its CUDA graph capture, its fusion table, its graph plan. No second scheduler, no new binary.
- **Not ported:** llmp's paging and VMM catalog, its artifact format, its serving front door, diffusion models (D-013), its request scheduling (D-016), and native safetensors loading, new weight encodings, or new model architectures (D-017). The fork stays GGUF-only and optimizes the formats and architectures llama.cpp already supports.
- **`fast` takes upstream by merge** and is never rebased (D-008).
- **Fork-owned paths are a fixed short list:** the block at the top of `AGENTS.md`, the title and banner in `README.md`, `CLAUDE.md`, `docs/fast/`, and `scripts/fast/` (D-007).
- **CUDA first** (D-004). Host-side logic is written without CUDA types so that it can serve other backends.
- **Kernels are selected by device capability**, never by GPU model (D-015).
- **No CUTLASS** (D-012). Kernels that llmp builds on it are rewritten without it or skipped.
- **Every ported file has a recorded origin and license** (D-006), tracked in the port ledger (D-016).
- **Two gates, measured outside the binaries.** Speed per phase of inference - prefill and decode separately - against the fork's previous build, upstream `master` and llmp (D-003, D-014). Quality by perplexity or an equivalent measurement (D-014). There is no run-time switch for ported fast paths; comparisons are between builds (D-016).

## What the two codebases look like (verified 2026-12-14)

Facts the draft can build on. Items marked (survey) come from a read-only agent survey of llmp at `3e68c222` and were not individually re-checked.

- `fast` equals upstream `master` at build b13278 (`a10292098`). There are no fork commits yet.
- llmp pins llama.cpp b13046 (`90cbf22e`), an ancestor of the fork head, 232 commits back. It compiles ggml's tensor code and CUDA kernels under its own dispatch and carries 25 patches (`third_party/patches/ggml/`).
- llmp's own CUDA is about 144K lines: about 95K in `src/kernels/ggml/` (kernels over ggml types; 50 of those files include ggml's `mmq.cuh` or `common.cuh` directly) and about 45K in `src/kernels/decode/` (llmp's own per-encoding decoder family). All of `ggml/src/ggml-cuda/` at the fork head is about 58K lines.
- llmp does not run a GGUF file directly. It imports into its own artifact, but keeps every GGUF tensor's ggml type and bytes; no relayout of GGUF block types was found that its fast kernels depend on. Import-time relayouts exist for NVFP4 / MXFP8 / MXFP4 only (scale atoms for CUTLASS, expert stacking). (survey)
- llmp's kernel bodies take raw pointers and strides and are comparatively liftable. Selection, fusion and thresholds live elsewhere: a planner, measured rank tables, per-architecture tables. Workspace, graphs and launch ordering come from llmp's engine. (survey)
- llmp selects kernels by queried device features (`src/execution/registry.h`). Its tested GPUs are GB10, RTX 3080 Ti and RTX 4080 SUPER. (survey)
- The fork head already has, in `ggml-cuda`: the `MXFP4`, `NVFP4` and `F8_E4M3` tensor types, a fusion mechanism with a golden-baseline test (`fusion.cu`, `tests/fusion`), per-architecture MMQ configs, and kernels for several architectures llmp also covers. Overlap is real and item-by-item.
- `llama-server` already has speculative decoding with draft-model and n-gram implementations, context checkpoints, a RAM prompt cache and slot save/restore ([docs/speculative.md](../speculative.md)).

## Expected shape (to be validated in the M0 draft)

These are the scaffolding agent's design assumptions, not decisions. The draft confirms or replaces each.

- **Kernels go where ggml-cuda already dispatches.** A ported matmul or attention kernel is an additional implementation behind the existing op, chosen by the same kind of predicate ggml-cuda uses today, not a parallel op set. Extend the existing implementation first. Consider a separate directory only if measured wins justify large standalone families (open question 2). Follow the [selection rules](workflow.md#choosing-a-fast-path) for eligibility, tuning and fallback.
- **Phase 2 features are host-side code in `common/` and `tools/server`**, extending the existing speculative and cache implementations rather than adding parallel ones.
- **The harness is a script in `scripts/fast/`** that drives `llama-server` builds and llmp from outside, in the shape of llmp's `tools/fast_abba.py`.

## Open architecture questions

See the numbered list in [features.md](features.md#open-questions). Questions 1 (engine versus kernel) and 2 (where ported kernels live) decide most of this document.
