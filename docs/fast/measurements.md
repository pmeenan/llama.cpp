# CUDA measurements

Use [the workflow](workflow.md) for reviews, provenance and host access. Record the source revisions, model, build, options and aggregate results for each candidate. Keep logs, profiler data and JSON outside git.

## Builds

Use separate Release builds of the same upstream base, previous fork and candidate. Use a persistent Ninja directory and ccache per host. Archive the complete previous `bin/` directory, including shared libraries and symlinks, before rebuilding. Select it with `LD_LIBRARY_PATH` as well as the executable path (RE-001). The harness does both.

For Spark lock duration, use `~/.local/bin/spark-job status NAME --json`. The age column in the job list includes queue time even when the current state is `running`. Use `admitted - start` for the wait and `end - admitted` for time in the allocation, in seconds. A waiting job has no admission yet. For example, one Qwen4 timing block on GB10 B waited 638 seconds and used the allocation for 111 seconds. Keep build, staging and diagnostic jobs separate from timed blocks.

Check cache hits in the environment used by the compiler. The phase 1 scratch builds set `CCACHE_DIR=$HOME/fast-p1/ccache` in the build subprocess. A separate shell can show statistics from a different cache. Check the Ninja CUDA launch command and the change in `ccache --show-stats` for the selected directory. A lifetime hit rate cannot establish how much a single build reused. On a shared host, account for both concurrent translation units and parallel compilation within each CUDA command.

On the workstation wrap the build in `hostlock shared --label "fast-llama.cpp: build" -- bash build.sh`. On either GB10 use the installed `~/.local/bin/spark-job start --owner fast-llama --shared --name build-fast --timeout 2700 -- bash build.sh` followed by `~/.local/bin/spark-job wait build-fast`. Stage inputs separately using a shared job. Use a unique job name and output directory per run. Both llama.cpp tools require CUDA0. llmp sees the first device in `CUDA_VISIBLE_DEVICES`, defaulting to device 0.

```sh
# build.sh, from a checkout with GCC 13, Ninja, CUDA and ccache on PATH
set -eu
arch=86
jobs=11
if [ "$(uname -m)" = aarch64 ]; then arch=121a; jobs=16; fi
CC=gcc-13 CXX=g++-13 CUDAHOSTCXX=g++-13 cmake -G Ninja -S "$src" -B "$build" \
    -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DGGML_CUDA_GRAPHS=ON \
    -DCMAKE_CUDA_ARCHITECTURES="$arch-real" -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache \
    -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_UI=OFF
cmake --build "$build" --parallel "$jobs" --target llama-bench llama-batched-bench llama-server llama-perplexity test-backend-ops test-fusion
```

Use llmp's `tools/refbuild export` and `tools/refbuild build` at the recorded SHA with targets `llmp-runtime llmp`. On the Sparks select `spark-native`, on the workstation `native`. Set `LLMP_CUDA_ARCHITECTURES` to 121 or 86 respectively in the reference CMake cache to avoid building unused architectures. Import the same GGUF with `llmp import "$model" --store "$store"` and use the artifact directory it prints. The harness checks the multiset of GGUF source digests and rejects lossy transcodes. The fork itself has no llmp dependency.

## Model loading

Use the same load mode on both sides of a comparison. Keep it fixed across repeats. For a new large-file server comparison, time startup separately and check that each shard actually opened with direct I/O. The common argument is `--load-mode dio` or `LLAMA_ARG_LOAD_MODE=dio`. Keep the default on tools without this option. Load time is outside the prefill and decode measurements.

On upstream `a10292098`, `io194/start.sh` ran `llama-server` in auto / direct / direct / auto order, reversing that order for the second block where present. Times below are mean seconds from the start of model loading to the server's model-loaded message. These are repeated launches without flushing the filesystem cache. Each direct run reported a direct open without fallback. A greedy nine-token request returned the same digest across modes for each file.

| Host | GGUF | Runs per mode | Auto | Direct |
| --- | --- | ---: | ---: | ---: |
| spark-b, GB10 | DeepSeek-V4-Flash IQ2_XXS, 86.72 GB | 2 | 76.784 | 10.628 |
| spark, GB10 | Gemma 4 26B A4B IT MXFP4_MOE | 2 | 2.040 | 2.983 |
| spark, GB10 | Qwen3-1.7B Q8_0 | 4 | 0.460 | 0.731 |
| RTX 3080 Ti | Qwen3-8B Q4_0 | 4 | 0.734 | 1.085 |
| RTX 3080 Ti | Qwen3-1.7B Q8_0 | 4 | 0.354 | 0.659 |

Use direct I/O on the large DeepSeek file for new server comparisons on spark-b. It cut the mean by 66.16 s per load. For startup alone, auto was faster for the other four cases here. The later matched server screens on GB10 used direct I/O across the fork arms to keep the load mode fixed. Check the actual open mode or fallback message, not just the requested setting. Recheck after a change of host, storage or file.

## Ranking and combined throughput

For every phase 1 comparison with llmp, including quick screens, set `history_rows = 0` on the measured model and run without a drafter. Verify both `history_rows=0` and `speculation=false` in the runtime's model settings before timing. History prediction can run even when speculation is false (RE-002). Keep history-enabled results in phase 2.

Start from the [execution rules](execution-rules.md) and [planner index](planner-choices.md). Compare inputs, graph rewrites, implementation precedence, backend substitutions, actual launches, streams and response ordering. Inspect a completed request. Count warmup and replay separately. State the expected change before timing. Group inputs by the decision they exercise. Add an input when the selector, layout, fallback, quality risk or likely ranking changes. A trace should answer a remaining question about that decision.

Use short, mirrored comparisons for the [phase inventory](plan.md#order-of-work-in-every-phase). Start with the [priority models on GB10](plan.md#priority-workloads). Keep missing GB10 results explicit even when RTX measurements are available. Save the actual builds, workload, which paths ran, quick output check and spread across blocks. Distinguish a direct measurement from an estimate, an operator result, a model slice and an unmeasured case. Never treat missing evidence as zero gain.

For large RTX checkpoints, record the card's VRAM, GGUF variant, tensor encodings, context and actual layer placement. Include room for KV and compute buffers. Check the loader and the active kernels before attributing a result to an encoding. An IQ file name alone cannot establish trellis support. Keep CPU offload and reduced-context runs separate from full GPU runs at the target depth. Record a failed fit and try the next supported variant. Small models remain controls.

For each model and GPU, hold the weights, context, prompt and output lengths, batch, microbatch, KV format, concurrency and timing method fixed. Report **absolute prefill and decode tokens/s** for unmodified upstream, the current fork and a build with all compatible optimizations enabled. Include comparable llmp rates. Keep separate rows for conflicting alternatives. Record the combined build's contents and omissions. If incomplete, label the target partial. For scheduling use [per-request completion time](#server-scheduling) as the primary measure and keep throughput alongside it.

The combined rate is an empirical upper-end target for the measured set. It can change with the mix of optimizations. Never sum or multiply individual speedups, or combine the best prefill from one build with the best decode from another. Measure a component's additional value with it enabled and disabled in the same combination where gains overlap. Count a dependent group once.

Before ranking, investigate gaps to llmp that could change the order. Check actual prompt chunks, cache hits, graph selection, intermediate precision and state transfers. Compare fixed batches with the server to locate missing work. Use a controlled change in one runtime to measure the cost. Keep diagnostics that disable features separate from the default rates. Check cold token arrays and repeated chat turns separately when a change affects reuse. For decode, check the queue, first and last output, sampling and device token handoff. The [phase 1 controls](server-costs.md) show why this matters.

For checkpoint timing, compare the same save and restore points. Separate time to finish the response, background work and any wait that reaches the next request. Include an immediate follow-up and one after a measured pause for user input or a tool. Report both turns together after subtracting the planned pause. Check restored state, cached tokens, output and peak staging memory. Check a busy server before landing. Disabling checkpoints only bounds their cost.

For each throughput metric report remaining tokens/s as `combined - current`. Where the combined improvement over upstream is clear and the builds are comparable, also show the share captured as `(current - upstream) / (combined - upstream)`. Keep regressions visible. If the denominator is small, noisy or negative, report the raw rates alone. Rank by additional benefit on real workloads and state the workload and metric behind each rank. Keep prompt lengths, hardware and concurrency visible instead of averaging unrelated percentages. Refresh the comparison after each landing. The [verdict rules](#verdict) apply separately to production candidates.

## Speed

The small matrix uses Qwen3-1.7B Q8_0 and Gemma 4 E2B IT Q4_K_M at 1024 and 4096 prompt tokens on GB10 and RTX 3080 Ti. Use one slot, all layers on GPU, flash attention, F16 KV, batch 2048, microbatch 512 and 97 greedy output tokens with EOS ignored. Disable llmp history prediction and the server RAM prompt cache (RE-002). For each applicable llmp optimization select a model and workload that exercise the changed path, verify dispatch and include a relevant fallback or dense control. For the wider matrix also include Qwen3-1.7B at two and four concurrent requests, Qwen3-8B Q4_0 and Llama 3.1 8B Instruct NVFP4 where supported, Gemma 4 26B A4B IT MXFP4_MOE and Qwen4-35B-A3B Q8_0 on GB10, and the targets of landed optimizations. Report any unavailable or incomparable cell with its reason.

For a three-way run set `scripts` to `scripts/fast`, `llmp_src` to the reference source, `upstream` and `fast` to bin directories and `runtime` to the reference executable. Set `model`, `artifact`, `corpus` and `out` to absolute paths. Export these in the job or source a file that sets them.

```sh
# speed.sh, one model per output directory
set -eu
cores=5-7
if [ "$(uname -m)" = aarch64 ]; then cores=15-19; fi
export PYTHONPATH="$llmp_src/tools"
taskset -c "$cores" python3 -B "$scripts/bench.py" --model "$model" --corpus "$corpus" \
    --upstream "$upstream" --fast "$fast" --runtime "$runtime" --artifact "$artifact" --out "$out" "$@"
```

- Workstation, quiet GPU only. Run `hostlock shared --label "fast-llama.cpp: timing" -- bash speed.sh`.
- GB10. Run `~/.local/bin/spark-job start --owner fast-llama --gpu --name speed-fast --timeout 3600 -- bash speed.sh && ~/.local/bin/spark-job wait speed-fast`.
- For per-slice runs replace the upstream, runtime and artifact options with `--before "$before" --gate`. For speed changes add `--speed-slice` on both target and control runs. Include `--upstream "$upstream"` for representative numbers on both GPUs as each optimization lands. Add `--target tg8192` or the declared cell on the target run. At baseline the upstream and previous fork build inputs are identical. One comparison serves both purposes if the two references are identical. Use `--gate` on the three-way run at phase close.

[bench.py](../../scripts/fast/bench.py) runs separate reference/candidate/candidate/reference blocks per comparator, with only one server resident. Warm every depth on each server change. Pair the same token IDs in each half-block, vary the first token between prompts and check token counts and reported cache hits. For single-slot llama.cpp pairs, pp uses prompt time and tg uses predicted time for the remaining 96 tokens. At depths up to 1024, average prompt time over the full request and two extra one-token requests to reduce jitter. For cross-engine pairs and concurrent runs, both sides use client wall time. Estimate prefill by a one-token request and decode by subtraction from the full request, changing only the first input token to prevent prefix reuse. Wall throughput uses all prompt and output tokens over the full request. Use `--slots 2` to time two independent simultaneous prompts as a group with the same per-slot context budget. Compare like metrics within each pair.

### Decode concurrency

For decode changes, run [batched.py](../../scripts/fast/batched.py) on the representative workload and a control on both GPUs. Use the same job type, CPU affinity and `PYTHONPATH` as for speed.sh. Use the previous fork for the gate and unmodified upstream for reporting. The default depth is 4096. Match the target's KV settings and depth where they differ.

```sh
taskset -c "$cores" python3 -B "$scripts/batched.py" --model "$model" --before "$before" --fast "$fast" --out "$out" "$@"
```

The upstream `llama-batched-bench` driver uses synthetic token IDs, independent prompts and a fixed context allocation for four sequences. Discard the first C1 pass. At each of C1, C2 and C4, all active sequences advance one token in each synchronized step for 128 steps. Report aggregate decode tokens/s and divide by the number of sequences for each sequence's rate. Compare the same concurrency across builds. Apply the regression rule below to every concurrency. For speed changes use `--speed-slice` on both target and control runs against the previous fork. Add `--target tg4` if C4 is the declared gain target.

Also use `bench.py --slots 2` and `--slots 4` on the target to check simultaneous requests, and on Qwen3-1.7B for the wider three-way matrix. Requests can enter and leave a server batch at different times. The wall-based decode estimate includes scheduling and client overhead and may differ from the direct rate.

### Server scheduling

For P1d (D-023), hold the kernels fixed and compare the same arrivals on upstream, the previous fork and the scheduling trial. Use C1 as a control, then C2 and C4 with equal prompts, short and long prompts together, and new prompts arriving during decode. Include repeated short arrivals while a long prompt waits. Check progress, cancellation, cache reuse and output quality.

Use the time from each client's send to receipt of that request's last token as the primary scheduling metric. Include queue time. Average these durations within a visit before pairing the blocks. Report short and long prompts separately and distinguish new arrivals from requests already decoding. Keep the slowest request and whole-group wall throughput visible. Match [slot placement](rough-edges.md#re-007) across builds and check normal automatic assignment separately. Test both separate KV streams and the shared cache used with automatic slot count. Use control time divided by trial time for the speed ratio.

Record time to first token, gaps between streamed tokens and the time to finish a replacement request after cancellation as secondary results under [D-025](decisions.md). Take confirmed secondary losses to the owner before landing. Confirm that cancellation releases the slot and other requests complete. Check the batch sizes that actually ran. A prompt-only request can use a different kernel from a mixed batch. Keep the wall-based decode estimate and report directly observed generation times alongside it.

### Verdict

Freeze each target and its criterion before running. Use the geometric mean of paired throughput ratios and Student's t interval over block log ratios from llmp's `parity_gate.py`. Report nominal two-sided 95% intervals per cell. These intervals have no adjustment for multiple cells or for looking again after an initial result.

- For a speed change, use `bench.py --gate --speed-slice --before PREVIOUS` and `batched.py --speed-slice --before PREVIOUS`. Compare each GPU and configuration to the previous fork. An upper limit below 1.00 in any measured cell after applicable confirmation blocks the change (D-020, D-022). Record the verdict even for the one [owner-approved Q4_0 exception](q4-projections.md#server-check-of-the-narrower-rule) in D-026.
- Require a gain on one declared target. Use `--target` for that run. Require a mean of at least 1.01 and a lower limit above 1.00. An upper limit below 1.01 rules out the target. An op-only target must be declared in advance, reach 1.05 with lower limit above 1.00 and have a trace showing the hot op on the real model. Report end-to-end speed separately and check other cases for losses.
- Start with four blocks. If the target is unresolved or any control has a lower limit below 0.98 without a resolved loss, extend the original sample to twelve blocks. Park any unresolved target. After twelve blocks, `wide interval` on a speed comparison means a control still spans parity and a loss greater than 2%. Report the interval and the uncertainty. This can pass for a speed change.
- Confirm an isolated loss against the previous fork only if any target in that comparison already passes. This applies when exactly one control has an upper limit below 1.00 (D-022), or when only decode and wall throughput from the same generation requests fall below that limit (D-024). For example, `tg1024` and `wall1024` can qualify together, but `tg1024` and `wall4096` cannot.
- For either case, run twelve more blocks once in candidate/reference/reference/candidate order. Replay the prompt sequence from the start. Keep the same pairings and normalize each block to reference/candidate/candidate/reference order for analysis. Record both sets of intervals under `initial` and `repeat` in `results.json`. Apply all criteria again to the combined 16 or 24 blocks, including the target. Judge each metric separately. Never drop a sample or repeat again.
- The regular gate still requires every lower limit to reach 0.98. Use it for correctness and quality changes, cumulative upstream comparisons and parity with llmp. An upper limit below 0.98 fails. Otherwise extend an inconclusive sample from four to twelve blocks and park it if still unresolved. Always report ratios against unmodified upstream. Check cumulative non-regression and parity at phase close.

  M0 chose 2% as a tolerance for a possible loss. The identical-build runs checked whether the harness could resolve that margin. They did not determine how much faster a change needs to be. For a kernel and a dependent optimization, apply the target criteria once to their combined effect (D-021).
- A correctness fix needs evidence of the defect. Ask the owner before accepting any slowdown for correctness or quality. Keep failures in the ledger. Only rerun an invalid experiment after explaining and fixing its cause.

## Quality

Use the local llmp M3 reference corpus `~/.local/share/llmp/corpus/m3-reference-corpus.txt` (817275 bytes, SHA-256 `55381941fdb19f99a88c5170f25d7cbc3e091d7d839a8776ac491a593c978ceb`). Use this technical text only to measure relative regressions on fixed input.

Run `test-backend-ops test -b CUDA0 -o OP` on the affected operations, including new cases. Build and run the relevant CTest targets and `test-fusion` when changing fusion. Verify both path selection and fallback. Run quality on the same weights, KV and buffers as the timed cases. Use `hostlock shared` locally and `spark-job --gpu-functional` on GB10.

```sh
python3 -B "$scripts/quality.py" --model "$model" --corpus "$corpus" \
    --upstream "$upstream" --fast "$fast" --out "$out" --attention --decode
```

[quality.py](../../scripts/fast/quality.py) compares teacher-forced perplexity over the first four 512-token chunks. Add `--attention` for a full 8192-token chunk when attention changes and `--decode` for one 512-token chunk with microbatch 1 when single-row arithmetic changes. Combining both flags also tests 8192 tokens with microbatch 1, including decode beyond the sliding window. Use `--full` for the entire corpus in 2048-token chunks at phase close. The increase in mean negative log likelihood, `log(PPL_fast / PPL_upstream)`, must be at most 0.001 nats/token **in each case**. This allows about 0.1% relative PPL drift and is above the tool's rounding at baseline. Also check the affected length and arithmetic directly for changes such as long-context accumulation and row invariance.

### Sharing an upstream run

For multiple builds on the same GPU, pass all candidate directories in one invocation. Each case gets one fresh upstream measurement, then a separate process and log per candidate. All use the same model, text, KV types, chunk count and batch settings. No score is reused across invocations. A missing result, configuration mismatch or failed comparison makes the command fail. Inspect each candidate's result separately.

```sh
python3 -B "$scripts/quality.py" --model "$model" --corpus "$corpus" \
    --upstream "$upstream" --fast "previous=$before" "candidate=$fast" \
    --out "$out" --attention --batch 4096 --ubatch 4096
```

Use a fresh output directory. Labels identify the builds in the report and in `<case>-<label>.log`. Repeating `--fast` also works. A single unnamed candidate retains the original `fast` label. The two batch options default to 512. The microbatch must fit the batch and the batch must fit the largest prefill context. For shorter cases, the harness limits both to the context length to keep one sequence per run. The example uses 512 for the short case and 4096 for the long one. Forced decode keeps batch 512 and microbatch 1. Check the effective settings in the log ([RE-004](rough-edges.md#re-004)). A context length alone does not establish that a large prefill kernel ran.

On the RTX 3080 Ti, we timed four sets of three Qwen3-1.7B Q8_0 checks. The first and last sets ran separately for each candidate, taking 7.510 and 7.230 seconds per set. The middle two sets shared the upstream run and took 4.919 seconds each. Sharing cut mean wall time by 33% for this set of builds, from six process starts to four. This timed the entire harness on four 512-token chunks, with one upstream build (`a10292098`) and three candidates (`3faaf76b9`, [k214 and kh214](custom-trials.md)). All reported PPL 27.5908. A separate run with the options above and the first two candidates confirmed batch and microbatch 4096 at context 8192. All three builds reported PPL 36.0695. These are harness checks on a control model.

### Quality improvements

The NLL bound is one-sided. A lower perplexity is allowed even if the outputs differ substantially from upstream. An optimization can qualify on quality alone (D-019).

- Before testing, name the affected workload, quality metric and success criterion. Compare the previous fork, candidate and upstream on the same inputs. Demonstrate a repeatable gain beyond measurement noise in NLL or an equivalent metric. For intermediate arithmetic, measure error against an independent higher-precision reference on representative inputs. Widening a type by itself proves no gain.
- Confirm dispatch on real weights and keep the per-case NLL checks above. Report any disagreement between the arithmetic and model results. Test bitwise invariance separately when a caller relies on it.
- Run the same speed checks with `--before` and `--gate` without a speed target. Report all observed decreases and intervals. Unchanged speed requires passing every regression bound with no resolved slowdown. An interval wholly below 1.00 shows a slowdown even inside the 2% bound. Ask the owner before accepting a slowdown for accuracy or correctness, including on 0022 and 0027.

## Baseline

On 2026-12-15, upstream `a10292098` (b13278) and fork `be008ced5` had identical build inputs. The A/A test used a copy of that Release build. The reference used llmp's locked SDK and native preset for each host. llmp `02315a7c5dabfb58d5e14034b24ae576c97101c3` pinned ggml `90cbf22e`. llama.cpp binaries used GCC 13.3 and CUDA 13.0.88 on GB10 (driver 580.196.07), GCC 13.4 and CUDA 13.1.115 on the RTX 3080 Ti (driver 595.112.07). Both GB10 hosts have the same configuration. Every pair ran on one host.

| Model | GGUF revision | SHA-256 |
| --- | --- | --- |
| Qwen3-1.7B Q8_0 | unsloth/Qwen3-1.7B-GGUF@d7f544ee | `0becaa825564295d82e9af4d008bca5f8b7f5f73bf1c6a0b58f7c53ef26b47fd` |
| Gemma 4 E2B IT Q4_K_M | unsloth/gemma-4-E2B-it-GGUF@0314792d | `740185b21d22ceb83a11c3aa62ad5842ef32c70f6096d756bbee85a1e4ec34b8` |
| Qwen3-8B Q4_0 | bartowski/Qwen_Qwen3-8B-GGUF@0b69f75b | `c9bd6e5597ad3a70ef5b9a0acb995f739e545c5f16cbdf52b1c78835172b893c` |
| Gemma 4 26B A4B IT MXFP4_MOE | unsloth/gemma-4-26B-A4B-it-GGUF@c099eb48 | `a8908250f2a72a5824382d488158f12b65effa24e6c6b1244e5b4818ac0a1459` |
| Qwen4-35B-A3B Q8_0, shard 1 | ggml-org/Qwen4-35B-A3B-GGUF@a13293c9 | `b03df4acf9c15005f646f0fe5800e08f6612d8e91542037c5efec740752afe97` |
| Shard 2 | same | `3c4409015f3c39342f41797094ba5d0789c4001c8cf5ad0162292f9737146ff7` |
| Shard 3 | same | `1711040e2f336c3772a028c25efd184327278ee07461ae4f2e913da883f15a8d` |
| Llama 3.1 8B Instruct NVFP4 | nvidia/Llama-3.1-8B-Instruct-NVFP4@bdb54e24 | `da7d510bd51068777704584bf534ed8cee654969bb0ccd5d02f9e8f5f4314135` |

The NVFP4 file was converted with b13278's `convert_hf_to_gguf.py` using the default output type. llmp rejects the checkpoint's `blk.0.attn_k.k_scale` tensor at import. Use it for comparisons within llama.cpp only. Both MoE models exceed the RTX card's memory budget.

### Controls

With the RAM cache off, one prompt timing per arm gave an inconclusive identical-build control on RTX Gemma pp1024 (0.9964x, interval 0.9773-1.0160). One of the 48 observations took 55.1 ms instead of about 47 ms. We added two short prompt evaluations per arm during calibration, kept the 2% bound and repeated both models on both hosts before testing any optimization.

The resulting identical-build control passed on all 24 cells, including wall throughput. Each entry shows upstream / fork tokens/s. GB10 used spark-b. Maximum absolute pp and tg differences were 0.76% and 0.26% on GB10 and 0.29% and 0.34% on the RTX. Gemma on RTX used twelve blocks, all others four. The lowest confidence limit was 0.9800 on GB10 and 0.9891 on the RTX. The RTX controls ran on CPU cores separate from a concurrent llmp build that used no GPU time.

| GPU | Model | pp1024 | tg1024 | pp4096 | tg4096 |
| --- | --- | ---: | ---: | ---: | ---: |
| GB10 | Qwen3 | 14326 / 14217 | 106.53 / 106.32 | 13797 / 13763 | 91.68 / 91.61 |
| GB10 | Gemma 4 | 19944 / 19863 | 108.37 / 108.65 | 24719 / 24751 | 105.31 / 105.28 |
| RTX | Qwen3 | 20539 / 20519 | 270.48 / 269.95 | 19008 / 19010 | 240.19 / 239.83 |
| RTX | Gemma 4 | 21070 / 21010 | 215.68 / 214.95 | 27868 / 27895 | 211.26 / 210.89 |

For a separate server overhead check before disabling the RAM cache and adding extra short prompt samples, use `llama-bench -t 1 -ngl 999 -fa 1 -r 5 -p 512,4096 -n 0` and `-p 0 -n 128 -d 512,4096` on the same CPU set. Compare to the upstream arm of `bench.py --depth 512 4096 --gen 129`. Each entry shows bench / server tokens/s. The difference includes real prompt work, logits, sampling and submission differences. It cannot be assigned entirely to HTTP.

| GPU | Model | pp512 | tg512 | pp4096 | tg4096 |
| --- | --- | ---: | ---: | ---: | ---: |
| GB10 | Qwen3 | 14525 / 13434 | 113.04 / 109.95 | 13576 / 13557 | 94.09 / 91.81 |
| GB10 | Gemma 4 | 21248 / 15982 | 113.92 / 109.36 | 25049 / 24405 | 110.56 / 105.40 |
| RTX | Qwen3 | 20866 / 20289 | 305.76 / 275.55 | 19005 / 19106 | 265.73 / 241.18 |
| RTX | Gemma 4 | 26132 / 18200 | 255.02 / 219.36 | 30116 / 27748 | 248.41 / 214.79 |

The five-run coefficient of variation of bench pp512 was 2.66-5.39%, versus 0.15-0.62% at pp4096 and 0.09-0.35% for decode. Use 1024 as the short gate to reduce startup sensitivity. Separate CUDA traces confirmed graph launches in steady decode on both hosts. No graph launches were observed in the 4096-token prefill requests. Shorter prompts can use graphs.

Identical-build PPL was equal to four decimals in every case. Short / long / 512-token single-row PPL was 27.6001 / 36.1622 / 15.1919 for Qwen3 and 126.2582 / 234.9850 / 67.3266 for Gemma 4 on GB10. On RTX it was 27.5908 / 36.1192 / 15.2372 and 127.2126 / 234.8918 / 66.7834 respectively. The 8192-token single-row control on Gemma 4 with Q8_0 KV and full sliding-window storage was 233.5250 on GB10 and 233.9254 on RTX.

### Cross-engine measurements

Each entry gives llmp / fork tokens/s and the fork difference from llmp on matched wall timings. The upstream comparison above uses server timings for pp and tg. Do not divide rates from different tables.

| GPU | Model | pp1024 | tg1024 | pp4096 | tg4096 |
| --- | --- | ---: | ---: | ---: | ---: |
| GB10 | Qwen3 | 15276 / 13733 (-10.1%) | 115.88 / 109.47 (-5.5%) | 16108 / 13676 (-15.1%) | 96.08 / 94.33 (-1.8%) |
| GB10 | Gemma 4 | 17468 / 19277 (+10.4%) | 129.81 / 111.73 (-13.9%) | 26383 / 24327 (-7.8%) | 125.95 / 108.42 (-13.9%) |
| RTX | Qwen3 | 20304 / 20873 (+2.8%) | 293.19 / 284.29 (-3.0%) | 21332 / 19147 (-10.2%) | 252.01 / 252.98 (+0.4%) |
| RTX | Gemma 4 | 18249 / 23415 (+28.3%) | 260.46 / 238.58 (-8.4%) | 27356 / 29120 (+6.4%) | 240.73 / 233.10 (-3.2%) |

### Wider baseline

The same four-block runs cover larger models and two simultaneous requests (`--slots 2`). Each cell shows upstream / fork tokens/s. These are calibration measurements. The two-slot identical-build intervals extended below 0.98 on both GPUs, so check the full twelve blocks if needed at phase close.

| GPU | Model | pp1024 | tg1024 | pp4096 | tg4096 |
| --- | --- | ---: | ---: | ---: | ---: |
| GB10 | Qwen3-1.7B, two slots | 13860 / 13837 | 193.52 / 192.10 | 13545 / 13510 | 144.18 / 144.38 |
| RTX | Qwen3-1.7B, two slots | 19968 / 19941 | 454.26 / 452.55 | 18589 / 18612 | 365.21 / 365.34 |
| GB10 | Qwen3-8B | 3833 / 3840 | 47.36 / 47.30 | 3721 / 3727 | 43.37 / 43.38 |
| RTX | Qwen3-8B | 5705 / 5693 | 138.96 / 138.48 | 5363 / 5361 | 128.78 / 128.66 |
| GB10 | Llama 3.1 8B | 6897 / 6933 | 46.52 / 46.60 | 6678 / 6695 | 43.13 / 43.22 |
| RTX | Llama 3.1 8B | 4389 / 4388 | 129.15 / 128.93 | 4214 / 4214 | 121.05 / 120.91 |
| GB10 | Gemma 4 26B A4B | 2525 / 2519 | 57.14 / 57.08 | 3028 / 3010 | 55.47 / 55.46 |
| GB10 | Qwen4-35B-A3B | 1553 / 1552 | 50.94 / 50.90 | 1701 / 1700 | 50.20 / 50.17 |

Corresponding llmp / fork tokens/s and differences on matched wall timings follow.

| GPU | Model | pp1024 | tg1024 | pp4096 | tg4096 |
| --- | --- | ---: | ---: | ---: | ---: |
| GB10 | Qwen3-1.7B, two slots | 15260 / 13887 (-9.0%) | 215.55 / 193.65 (-10.2%) | 16054 / 13591 (-15.3%) | 159.70 / 145.03 (-9.2%) |
| RTX | Qwen3-1.7B, two slots | 19324 / 20548 (+6.3%) | 521.97 / 488.38 (-6.4%) | 20795 / 18886 (-9.2%) | 419.59 / 390.54 (-6.9%) |
| GB10 | Qwen3-8B | 4814 / 3786 (-21.3%) | 46.82 / 47.14 (+0.7%) | 4880 / 3692 (-24.4%) | 42.77 / 43.28 (+1.2%) |
| RTX | Qwen3-8B | 5854 / 5747 (-1.8%) | 143.52 / 142.79 (-0.5%) | 6119 / 5385 (-12.0%) | 129.29 / 132.17 (+2.2%) |
| GB10 | Gemma 4 26B A4B | 3819 / 2483 (-35.0%) | 61.02 / 57.20 (-6.2%) | 4871 / 2994 (-38.5%) | 59.55 / 55.29 (-7.2%) |
| GB10 | Qwen4-35B-A3B | 2832 / 1549 (-45.3%) | 52.65 / 50.74 (-3.6%) | 4487 / 1696 (-62.2%) | 51.90 / 50.19 (-3.3%) |

### Attribution

On spark and RTX, capture two warmed pairs of 1 and 33 output tokens on the same GGUF files at depths 1024 and 4096. Mark each client request and wrap `llama_process` and `llama_synchronize` with NVTX ranges in a temporary interposer. Use `nsys profile --sample=none --cpuctxsw=none -t cuda,nvtx --cuda-graph-trace=node --export=sqlite`. Use the union of kernel intervals to avoid double counting overlapping launches. For decode subtract the matching one-token measurement and divide by 32. All timings below are milliseconds at depth 4096.

GB10

| Model | Engine | Phase | GPU kernels | Other core time | Outside core |
| --- | --- | --- | ---: | ---: | ---: |
| Qwen3 | llama.cpp | prompt | 287.77 | 11.75 | 3.50 |
| Qwen3 | llmp | prompt | 250.42 | 0.87 | 8.27 |
| Qwen3 | llama.cpp | per token | 10.47 | 0.25 | 0.29 |
| Qwen3 | llmp | per token | 10.52 | 1.27 | 0.61 |
| Gemma 4 | llama.cpp | prompt | 148.86 | 17.43 | 6.12 |
| Gemma 4 | llmp | prompt | 146.64 | 6.44 | 5.45 |
| Gemma 4 | llama.cpp | per token | 8.78 | 0.38 | 0.38 |
| Gemma 4 | llmp | per token | 8.50 | 0.45 | 0.24 |

RTX 3080 Ti

| Model | Engine | Phase | GPU kernels | Other core time | Outside core |
| --- | --- | --- | ---: | ---: | ---: |
| Qwen3 | llama.cpp | prompt | 204.05 | 10.73 | 3.66 |
| Qwen3 | llmp | prompt | 184.05 | 0.36 | 5.42 |
| Qwen3 | llama.cpp | per token | 3.68 | 0.58 | 0.42 |
| Qwen3 | llmp | per token | 3.91 | 1.22 | 0.91 |
| Gemma 4 | llama.cpp | prompt | 114.56 | 28.76 | 7.08 |
| Gemma 4 | llmp | prompt | 130.70 | 12.50 | 6.24 |
| Gemma 4 | llama.cpp | per token | 3.90 | 0.80 | 0.61 |
| Gemma 4 | llmp | per token | 3.80 | 1.33 | 0.43 |

For llama.cpp the core spans the marked calls plus GPU work. Other core time includes dispatch, graph submission, copies and synchronization outside kernel execution. Outside core includes server, sampling, HTTP and client time. llmp has no equivalent exported call boundary, so its core spans first to last kernel. The two residual columns are approximations. Profiling perturbs launch gaps enough to reverse the small Qwen decode difference. Use untraced runs for speed verdicts.

In llama.cpp on GB10, `mul_mat_q` accounted for 192.0 ms on Qwen3 prefill and 81.6 ms on Gemma 4. During decode `mul_mat_vec_q` accumulated 8.52 and 7.09 ms per token respectively, including overlap. On RTX those times were 121.0 and 56.8 ms for prefill and 2.50 and 2.18 ms per token for decode. CUDA graphs launched twice per Qwen3 token and three times per Gemma 4 token, versus once in llmp. Investigate quantized products, attention and the existing fusion and graph paths. Changing only the server's batch and microbatch from 2048/512 to 4096/4096 in four ABBA blocks reduced pp4096 by 6.8% and 31.3% respectively on GB10. The same experiment on RTX improved Qwen3 pp4096 by 2.9% but reduced Gemma 4 pp4096 by 34.1%. Keep the default configuration.

On spark-b, a separate Qwen4-35B-A3B trace at 4096 prompt tokens (1 and 17 output tokens) spent 1528 ms of 2329 ms of GPU time in `mul_mat_q`. The llmp trace spent 463 ms of 896 ms in `Q80Int8MmaKernel`. The two engines issued 25487 and 3870 prefill kernels respectively. llmp selected a 4096-token prefill chunk. On unmodified llama.cpp, four blocks at depth 4096 with 33 output tokens measured the effect of changing the batch alone.

| Batch / microbatch vs 2048 / 512 | Baseline pp | New pp | Change | Baseline tg | New tg |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2048 / 1024 | 1689.71 | 2002.27 | +18.5% | 49.89 | 49.86 |
| 2048 / 2048 | 1698.61 | 2220.53 | +30.7% | 50.10 | 50.06 |
| 4096 / 4096 | 1697.40 | 2407.50 | +41.8% | 50.25 | 50.15 |

Batching explains part of the gap. Investigate the remaining kernel and launch costs with matched chunk sizes. Keep the effects of different activation precision and packing separate.
