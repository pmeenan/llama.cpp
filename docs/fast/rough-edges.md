# Rough edges - findings log

CUDA, driver, compiler, ggml and tooling bugs, quirks, surprising limits, performance cliffs and missing capabilities encountered while porting llmp's work into this fork. Log the ones that burned real debugging time and will bite again - this is a save-future-you log, not a compliance artifact.

**Before adding:** grep for the API or library involved to avoid duplicates. llmp keeps its own much longer log (`~/src/llmp/docs/rough-edges.md`) and per-project upstream notes (`~/src/llmp/docs/upstream/`); grep those too, since many CUDA and ggml findings were already made there.
**Before debugging weirdness:** check here and in llmp's log first - it may be known.

A good entry says what environment it happened in and what was observed vs. expected; include a reproduction when it's cheap to capture.

Format:

```
## RE-NNN: Title  (YYYY-MM-DD, status: open | fixed-upstream | worked-around | wontfix)
Environment / Repro or measurement / Observed / Expected / Impact / Links
```

Newest first. RE-numbers are never reused.

---

<a id="re-011"></a>
## RE-011: Direct F16->F32 cuBLAS output regresses half-rate GeForce tensor cores (2026-12-17, status: fixed)

In `53dbcf2fe`, `ggml_cuda_cublas_preferred_type` enabled direct F16->F32 `cublasGemmEx` (`CUBLAS_COMPUTE_32F`) for all NVIDIA GPUs from Volta up. On RTX 3080 Ti (SM86), interleaved `test-backend-ops perf` for F16 weights x F32 activations regressed latency by +45.2% to +58.4% across 2048x512x2048 through 4096x4096x4096 because consumer GeForce tensor cores run F32-accumulated FP16 MMA at half rate compared to `CUBLAS_COMPUTE_16F` (SM86 measured; Turing SM75, Ada SM89 and Blackwell SM120 per NVIDIA specs).

Fixed in `86de0f43a` by gating direct F16->F32 cuBLAS output on `GGML_CUDA_CC_IS_NVIDIA(cc) && device.prefer_fp32_acc` (already populated in `ggml_cuda_init()` for GB10 and Ampere-or-newer workstation Quadro/RTX parts; Volta SM70 remains covered by its existing check). On RTX 3080 Ti, `MUL_MAT(type_a=f16,type_b=f32)` passed 323/323 and `m=4096,n=512,k=14336` recovered to 93.17 TFLOPS.

<a id="re-010"></a>
## RE-010: Intermittent Q80 HC mix NaN after other HC tests (2026-12-17, status: fixed)

On RTX 3080 Ti (SM86) at `53dbcf2fe`, run `test-backend-ops test -b CUDA0 -o DSV4_HC_WEIGHTS,DSV4_HC_COMB,HC_POST_NORM,Q80_HC_MIX,DSV4_HC_PRE,DSV4_HC_POST` with `TEST_ARG_HARDWARE_CONCURRENCY=8 TEST_ARG_PARALLEL_WORKERS=1`. Three of 20 runs failed at DSV4_HC_PRE index 32696 for `Q80_HC_MIX(tokens=257,expose=0,shared_glu=0)`. A tensor readback probe identified the second HC pre output (BF16 up weights, CUDA0 NaN, CPU finite).

In `b7409ea01`, `load_ldmatrix_swizzled` stopped wrapping the column for the 16x8 tile. It expects `threadIdx.x` to be the warp lane. The BF16 fold launched 256 threads along x, so warp w added `8*w` BF16 pairs to each activation load. This shifted the products and let the last rows read into the next shared-memory stage while asynchronous copies wrote it. Racecheck found two errors in `dsv4_hc_fold` even when the isolated numerical test passed.

Launch eight warps along y and use x for the lane. Keep a linear thread index for staging. Increasing the test's BF16 up weight range from +/-0.1 to +/-0.5 exposed finite errors above the existing NMSE limit in all three runs against the old library. The full command passed 30 consecutive runs with the original test binary and another 30 with the stronger test (78/78 each). The isolated 257-token case passed memcheck and racecheck with zero errors or warnings after the fix. Initcheck still reports the same benign MMQ padding reads on both builds (padded rows never reach the output; clearing that Q8_1 padding in a scratch build removed those reports, and filling it with 0xff also passed the isolated numerical test).

<a id="re-009"></a>
## RE-009: A cold completion can still save prompt state  (2026-12-17, status: open)

A zero cache hit count measures reads. On a server with sliding-window attention or limited rollback, `cache_prompt=false` and `--cache-ram 0` can still leave writes enabled. On the RTX 3080 Ti, the combined Gemma 4 31B IQ2_XXS trial copied 1600 MiB of state to the host during one 4096-token completion. The save also split the prompt near its end. Fixed-batch timing missed both costs.

In llmp a raw token array sets both reusable boundaries to zero. Structured chat can save a shared prefix and a turn, with some overlap between copying and writing. Restart spills can occur after the response. Trace the request boundaries, copies, registration, save and restore separately. Keep the default result. Use `--ctx-checkpoints 0` only to isolate the cost and test reuse on real chat turns. See [server costs](server-costs.md#when-llmp-saves-state).

<a id="re-008"></a>
## RE-008: A rounded decay prefix can increase on CUDA  (2026-12-16, status: open)

In a 16-token Gated DeltaNet solve, set gates at positions 64 through 67 (zero based) to `[-2147483648, -640, -256, -32]`. The parallel F32 scan groups the additions differently across lanes. Its last two prefixes are -2147484672 and -2147484416. The difference is +256, so the matrix products can evaluate `expf(256)` and turn a zero contribution into a NaN. The scalar recurrence stays finite.

At 68 and 80 tokens the standalone CUDA MMA operation produced nonfinite state in upstream `a10292098` on the RTX 3080 Ti and in `tb139` (the same MMA source) on the RTX 4080 SUPER. The [fused layer](recurrent-prefill.md) reproduced the failure on both GPUs. Comparing these paths to each other can miss the error. At 67 tokens the fourth row is padding and this input passed on both paths. Reversing the rounding error can still break the standalone state update, which evaluates decay on padded rows. Keep the valid-row case separate from the padding test and compare to a scalar reference. A bound on negative gates also needs a mixed-sign control because a later positive sum can overflow.

<a id="re-007"></a>
## RE-007: Slot placement changes the number of decode microbatches  (2026-12-16, status: open)

In the [server trials](scheduling.md) on Qwen3-1.7B Q8_0 with four slots and separate KV streams, two active sequences could take twice as many microbatches depending on which slots they got. With sequential splitting, `llama_batch_allocr::split_equal` accepts another sequence only if its ID follows the previous one. Compare slots 0 and 1 with slots 0 and 2.

With two equal prompts, median decode step time for adjacent and separated slots was 4.91 and 9.27 ms on RTX 3080 Ti and 13.68 and 21.99 ms on GB10. Separated slots occurred in 12 of 32 RTX groups and 9 of 32 GB10 groups across builds. The control or upstream got 11 of the 12 separated RTX groups, favoring the trials. Record the actual slot IDs. Check the same slot assignments in each build before crediting a scheduling change.

<a id="re-006"></a>
## RE-006: Graph copies can change fusion in determinism tests  (2026-12-16, status: worked-around)

On the RTX 3080 Ti, `test-backend-ops test -b CUDA0 -o DSV4_HC_MIX` passed 31/39 cases with the experimental joined projection and 39/39 with fusion off. Repeating each calculation separately gave identical bytes. The test compared the original graph with a copy on the same backend. In upstream `a10292098`, `ggml_backend_graph_copy` dropped node use counts. The copy could lose a fusion and round differently.

Preserve the counts of visited nodes under their new addresses. The new `test-backend-tensor` regression fails on the original CPU implementation and passes on CPU and CUDA. With the fix, the joined projection passed 39/39 with fusion on and off. Keep running both modes to compare each against the reference. The copy check compares two executions of the same calculation. Normal llama.cpp inference does not call this helper.

## RE-005: Truncated vocabulary previews can break UTF-8 decoding  (2026-12-16, status: worked-around)

At `-lv 4` the model loader shows a preview of the vocabulary. With DeepSeek V4 Flash this preview ends in the middle of a UTF-8 character, causing `UnicodeDecodeError` in `quality.py`. The harness preserves the raw log and replaces invalid bytes only when reading the text for the checks.

<a id="re-004"></a>
## RE-004: Perplexity can silently use a smaller microbatch  (2026-12-16, status: worked-around)

With the small `llama-dense.gguf` test model on CPU, upstream `a10292098` running `llama-perplexity -c 8192 -b 512 -ub 4096 -lv 4` reported `n_batch = 512` and `n_ubatch = 512`. `llama_context` limits the microbatch to the batch. This can miss a kernel that runs only on wide prefill, even on a long prompt. Also, a batch larger than the context can make the tool evaluate several sequences together.

For a 4096-token microbatch, use a context of at least 4096 and set both `-b` and `-ub` to 4096. The [quality harness](measurements.md#sharing-an-upstream-run) checks the reported context, sequence count, batch and microbatch for each build. Use a trace to establish the actual kernel path.

## RE-003: TriLM omits impossible UTF-8 bytes  (2026-12-16, status: worked-around)

llmp `c252511d0` cannot serve TriLM's original vocabulary even for literal token IDs. After dropping the redundant layer norm epsilon for import, tokenizer creation requires all 256 single-byte symbols. Encoding all 1112064 Unicode scalar values gives exactly the 243 distinct UTF-8 bytes present in TriLM. The missing bytes are 0xC0, 0xC1 and 0xF5 through 0xFF. No valid UTF-8 input uses them.

For [diagnostics](ternary.md#original-vocabulary-and-llmp), leave the vocabulary alone and relax this check only for byte BPE on valid UTF-8 input. Keep the raw-byte modes strict. Reassigning padding IDs can change decoded bytes. Record either workaround separately from locked reference timings.

## RE-002: A fresh prompt can still pay for the previous request  (2026-12-15, status: worked-around)

On b13278 with Qwen3-1.7B Q8_0, alternating 1024- and 4096-token prompts reported zero cached tokens with `cache_prompt=false`. Wall time minus prompt and prediction time still varied with the length of the previous request. On RTX 3080 Ti it reached 120 ms after 4096 tokens and on GB10 it reached 78 ms. Adding `--cache-ram 0` reduced it to under 3 ms on both devices. This matters especially when subtracting a one-token request from a full generation to separate prefill and decode.

Also set `history_rows = 0` in the llmp model config for phase 1. The runtime at `02315a7c5` reported `speculation=false` with `history_rows=15` on Qwen3. History prediction can accelerate repeated text even without a drafter, introducing a phase 2 feature into a plain decode comparison.

## RE-001: Two resident servers bias the identical-build control on GB10  (2026-12-15, status: worked-around)

On spark-b, launch two copies of b13278, warm both and interleave requests in ABBA order. At context lengths 512 and 4096 the second copy decoded Qwen3-1.7B Q8_0 4.64% and 4.51% faster and Gemma 4 E2B Q4_K_M 7.40% and 4.55% faster. There were no code differences. Pinning alone did not remove the bias. The cause is unresolved.

Keep one server resident at a time, pin CPUs, warm each depth on entry to an arm and measure only requests. Absolute decode differences fell below 0.30% on these GB10 controls. Set `LD_LIBRARY_PATH` to the selected bin directory because copied binaries can still have the original build directory in RUNPATH. See [measurements.md](measurements.md#controls).
