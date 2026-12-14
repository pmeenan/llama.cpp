# fast-llama.cpp

The `fast` branch of [pmeenan/llama.cpp](https://github.com/pmeenan/llama.cpp): a fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) that is being updated with the performance work of the llmp project, while individual patches are upstreamed separately. "fast-llama.cpp" is a working name.

Everything upstream's [README](../../README.md) says about building and using llama.cpp still applies. This page covers only what the fork is for.

## What it is

- **A port, in five phases.** Faster CUDA kernels, scheduling and attention for the formats llama.cpp already runs; then weight encodings llama.cpp cannot load today; then model architectures; then cache and prediction features; then other backends. The confirmed scope and everything still being triaged is in [features.md](features.md).
- **Measured, not assumed.** Every step is benchmarked against llmp and against upstream, with prefill and decode judged separately. A change that makes any measured case slower does not land.
- **NVIDIA CUDA first.** Other backends follow where a feature supports them, and in the last phase.
- **MIT licensed**, like llama.cpp. Ported third-party code keeps its original notices.

Almost all code is written by AI agents working from the project documentation, directed and reviewed by a human.

## Status

**Planning (M0). No llmp code has been ported yet.** The branch is upstream `master` plus these planning documents. There are no measured results for this fork; do not expect it to be faster than upstream today.

## Start here

- [AGENTS.md](../../AGENTS.md) - the fork's rulebook (the block at the top), then upstream's contribution rules
- [vision.md](vision.md) - why, for whom, success criteria, non-goals
- [features.md](features.md) - the scope ledger: confirmed, proposed, open questions
- [port-ledger.md](port-ledger.md) - each llmp item and what became of it
- [plan.md](plan.md) - what is being worked on
- [workflow.md](workflow.md) - how agents and the owner collaborate
- [architecture.md](architecture.md) - what the fork adds to llama.cpp's structure
- [decisions.md](decisions.md) - settled choices
- [rough-edges.md](rough-edges.md) - findings log
