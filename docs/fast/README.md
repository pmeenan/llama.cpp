# fast-llama.cpp

The `fast` branch of [pmeenan/llama.cpp](https://github.com/pmeenan/llama.cpp): a fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) that is being updated with the performance work of the llmp project, while individual patches are upstreamed separately. "fast-llama.cpp" is a working name.

Everything upstream's [README](../../README.md) says about building and using llama.cpp still applies. This page covers only what the fork is for.

## What it is

- **A phased port.** Faster CUDA kernels, scheduling and attention for the GGUF formats and architectures llama.cpp already runs; then cache and prediction features; then Phase 2.5 broad CUDA coverage and gap closure; then other backends. The confirmed scope and open questions are in [features.md](features.md).
- **Measured, not assumed.** Performance changes must show a repeatable gain against the previous fork build and pass regression checks for prefill and decode separately. A quality improvement at the same speed also qualifies. Baseline, upstream merges and phase close also compare against upstream and llmp.
- **NVIDIA CUDA first.** Other backends follow where a feature supports them, and in the last phase.
- **MIT licensed**, like llama.cpp. Ported third-party code keeps its original notices.

Almost all code is written by AI agents working from the project documentation, directed and reviewed by a human.

## Status

**Phases 1, 2, and 2.5 complete.** CUDA kernel/attention coverage, portable cache/speculation features, and broad CUDA gap closure are landed on `fast`. See [optimizations.md](optimizations.md) for the user-facing summary of wins, or [throughput.md](throughput.md) and [port-ledger.md](port-ledger.md) for the full measurements. Ready for Phase 3 (other backends).

## Start here

- [optimizations.md](optimizations.md) - user-facing overview of the bigger performance wins and changes
- [AGENTS.md](../../AGENTS.md) - the fork's rulebook (the block at the top), then upstream's contribution rules
- [vision.md](vision.md) - why, for whom, success criteria, non-goals
- [features.md](features.md) - the scope ledger: confirmed, proposed, open questions
- [port-ledger.md](port-ledger.md) - each llmp item and what became of it
- [plan.md](plan.md) - what is being worked on
- [workflow.md](workflow.md) - how agents and the owner collaborate
- [architecture.md](architecture.md) - what the fork adds to llama.cpp's structure
- [decisions.md](decisions.md) - settled choices
- [rough-edges.md](rough-edges.md) - findings log
