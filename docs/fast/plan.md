# Plan

**This is a living document.** Milestones will be re-scoped, re-ordered, split, or added as planning conversations and findings come in. That churn is expected; what is *not* allowed is silent change. Scope changes get a decision-log entry; progress is reflected here by checking boxes and updating status lines as work lands.

Check a box only when the item is done and verified; partially done items stay unchecked, optionally with a note. A port item is done when it is committed after review with its speed and quality measurements recorded (D-003, D-005, D-014), not when the code exists.

**Status legend:** `pending`, `in progress`, `done`, `parked`

**Naming.** P1-P3 are the owner's three phases (D-017), with P2.5 inserted between P2 and P3 for broad CUDA gap closure (D-028). M0 is the planning milestone below. The milestones inside a phase are named in M0.

## Order of work in every phase

**Finish the phase 1 inventory and ranking first.** P1b, P1c and P1d form one queue. Their order below groups related work. Hold further polishing, qualification and landing until the phase-wide comparison is ready. Apply this order again in phases 2, 2.5 and 3 (D-027, D-028).

1. Inventory all applicable llmp changes at the donor commit, including how GGUF weights are split or merged, custom kernels, planner choices, intermediate storage, scheduling and request handling outside the patch series. Map each to a workload and record exclusions, dependencies and alternatives in the [port ledger](port-ledger.md).
2. [Compare the execution rules](execution-rules.md) before making multiple ports or profiling individual configurations. Follow the same inputs from graph construction through rewrite order, layout and precision, kernel choice, scheduling, sampling and state saves. Check the conditions that select each path, what can take precedence and where fallback starts. A compiled kernel or a matching kernel name does not establish equivalent work.
3. Make quick scratch ports and run short matched comparisons. Vary one distinct rule at a time with the other choices fixed. Where two rules depend on each other, measure the pair and the available intermediate steps. Use one representative of each affected graph family plus an inactive control. Measure additional shapes when they cross a decision boundary or the result would change the ranking. Check that the path ran and the output is usable. Record the measured or estimated impact, evidence and uncertainty for each item. Flag missing measurements, inactive paths and correctness failures. Move on when a trial needs substantial repair.
4. Measure the compatible changes together for each workload. Track absolute prefill and decode tokens/s for upstream, current fork and the combined trial, plus llmp where comparable. Use the [combined results](measurements.md#ranking-and-combined-throughput) as the practical upper bound for the tested set. List omissions and competing implementations. Never add individual gains.
5. Check the combined build against llmp. Revisit the first divergent decision shared by affected workloads before collecting another profile. Use a trace to test a specific remaining explanation. For a gap that could change the ranking, compare the work each runtime actually did, from request arrival through the last output. Check the [server and planner controls](measurements.md#ranking-and-combined-throughput). Add missing paths to the inventory and measure a new combination where feasible. Attribute a gap to a later phase only when the evidence supports that explanation.
6. Rank the whole phase by remaining impact on the [priority workloads and devices](#priority-workloads). Only after this inventory and comparison are complete, take the highest-impact item through [production work, qualification and review](workflow.md#the-loop). Land it if it passes. Update the rates, remaining gap and ranking before choosing the next item.

### Priority workloads

**GB10 comes first among CUDA devices.** Schedule its screens first, lead the results with its measurements and rank by remaining impact there. Run RTX comparisons in parallel when they do not delay GB10. Keep device results separate and retain the required regression checks on all devices.

Start each phase with **Qwen4, Gemma 4, DeepSeek V4 Flash, Qwen3.8 Flash Next, Clef-2 and Inkling 2 Mini** where supported. Refresh the list with the owner as models change. Give these models the first available measurements. Keep the rest of the inventory. A large gain on an older model or a synthetic case alone does not set the order.

On RTX, start with full **Gemma 4** and **Inkling 2 Mini** checkpoints large enough that heavy quantization makes the difference between fitting on the card and offloading layers to the CPU. Prefer low-bit IQ weights near each card's memory limit. Check for supported trellis variants as well. Verify the actual [tensor types and placement](measurements.md#ranking-and-combined-throughput) for each card. Keep small models for controls and regression checks. They cannot establish the impact on a large checkpoint.

Prefer full, supported GGUFs. Check the archive first. Where a ready-made GGUF is missing, the owner allows archiving it from Hugging Face. Pin the revision, verify the architecture and record the exact variant. Separate full models from slices and different quantizations from one another. For text generation report prefill and decode separately. For Clef-2 compare decision latency, decisions per second and agreement on the same requests. For scheduling start with time to complete each prompt, including its queue time (D-025).

## M0 - Baseline and gates  `done`

- [x] Scaffold and owner triage (D-008 to D-017). The owner requested phase 1 implementation on 2026-12-15, including measurement of 0022 and 0027. A slowdown on either requires approval. Keep third-party notices under `licenses/`.
- [x] Inventory the original 25 carried patches, encodings and architectures in the [port ledger](port-ledger.md). Check llmp's own kernel families as their workloads are profiled.
- [x] Establish the [toolchain, three-way harness, two-tier quality gate, starter matrix, identical-build controls and attribution](measurements.md). Select pp and tg targets separately and require a per-cell regression check (D-018).
- [x] Document [existing dispatch, eligibility and fallback](architecture.md#phase-1-integration) and set the phase 1 milestones below.

## Phase 1 - CUDA  `in progress`

Every slice follows [the workflow](workflow.md). Evaluate every applicable llmp optimization with a representative model that exercises it, including specialized architectures outside the small matrix. One repeatable target gain qualifies if no other measured configuration shows a statistically significant loss against the previous fork (D-020, D-022). D-026 records one exception for Q4_0. A measured quality improvement at unchanged speed also qualifies (D-019). Ask before accepting a slowdown for quality or correctness. A candidate is resolved by a reviewed, gated commit or by recorded evidence for skipping it. Record both outcomes in the [ledger](port-ledger.md). A parked candidate with an unresolved parity gap still blocks phase close.

### Phase 1 inventory and priority  `in progress`

Run all llmp references with [history prediction and other drafting disabled](measurements.md#ranking-and-combined-throughput). Measure their contribution separately in phase 2.

- [x] Reconcile [26 carried patches and 122 overlapping routes](phase-1-inventory.md) across P1b-P1d at llmp `3c1be7502`. Record an impact estimate, explicit evidence gap or exclusion for each. Check for new donor changes before selecting a port.
- [x] Map [how the engines choose their work](execution-rules.md) for the reference build. Cross-reference [131 planner entries and 53 policy and device fields](planner-choices.md) with the inventory. Check representative completed plans and distinguish physical choices from logical ones.
- [x] Publish the first [individual screens](throughput.md#individual-changes-on-the-current-fork) and [combined rates](throughput.md#gb10-rates-to-aim-for) with a [provisional order](throughput.md#provisional-order-by-measured-gain) for the priority text workloads. Keep the build, prefill and decode rates together. Record Clef-2 decisions separately.
- [x] Check the same rule in different graphs. Measure [packing reuse](execution-rules.md#one-rule-across-graphs) across model families and [tile order](execution-rules.md#which-tiles-run-together) with and without the other changes.
- [ ] Screen the remaining [distinct decisions](execution-rules.md#using-the-evidence) in descending order of likely impact. Measure the effect of a rule with other choices held fixed and check its interaction with the combined build. Leave unmeasured and inactive decisions explicit.
- [ ] Explain the [largest remaining gaps to llmp](throughput.md#remaining-gaps-to-llmp) on GB10 first, then the near-capacity RTX checkpoints. Compare time to first token and time for the remaining tokens on the same requests. Use short paired controls to separate the causes and keep an explicit unexplained balance. Prioritize shared decisions by the unexplained time they could affect. Defer production work until the ranking is ready.
- [ ] Complete the missing comparisons that could move the order. Recheck overlap, inactive paths and service differences in the [measured rates](throughput.md) and [server controls](server-costs.md). Keep a time measured without rollback separate from the normal service.
- [ ] Finalize one impact ranking across P1b-P1d, with the remaining gap in tokens/s. Resolve gaps that could change the order before selecting a port.

**Resume here.** The [remaining reply time](throughput.md#remaining-gaps-to-llmp) determines the next comparison. The [gain over the current fork](throughput.md#provisional-order-by-measured-gain) determines the provisional port ranking. The latest fixed-batch trials and server trials use different combinations.

1. On GB10 B, start with DeepSeek V4 Flash IQ2_XXS at 8192 prompt tokens, 17 outputs and microbatch 512. Compare `go538` with llmp at the first remaining difference in layout, copies or intermediate storage. Check the completed plans before timing a single change. The [earlier trace](server-costs.md#where-the-time-went) used `ic524`. Its costs cannot explain the full 510 ms left on `go538` without checking which operations remain. Use whole replies for the balance. Variation in the separate one-output request makes the derived decode interval unreliable.
2. Apply the same check to Qwen3.8 Flash Next IQ3_XXS (`nq540`, 4096 prompt tokens, 33 outputs and microbatch 4096). The remaining reply gap is 255 ms. Reuse the comparison if the same rule affects both graphs.
3. On GB10 A, separate prompt splits from state saving on Gemma 4 31B Q4_K_XL (`gv535`, 4096 prompt tokens, 17 outputs and microbatch 512). The 427 ms reply gap fell to 5 ms with saves off. Compare policies that preserve rollback before counting a gain.

- DeepSeek V4 Flash and Qwen3.8 Flash Next still trail llmp by 469 and 193 ms respectively with saves disabled. Reusing the same packed input saved less than 1% on both in fixed batches. The [Qwen3.8 breakdown](server-costs.md#where-the-time-went) separates the output projections from the other Q6_K products.
- Use the [replay notes](throughput.md#limits-of-this-ranking) to find the corresponding scratch inputs. The Qwen4 BF16 and projection trial `c478` still exceeds the NLL limit. Hold quality repairs until the ranking is ready.
- A second planner lane does not tell us how much work overlapped. The [Qwen decode comparison](execution-rules.md#what-overlaps-during-decode) points to the recurrent state format. Account for that difference separately from the in-scope token handoff.

The checklist below records coverage and past decisions. A checked item can include an evidence-based rejection. Count progress toward the measured throughput targets separately.

### P1a - Prove the loop  `done`

- [x] Measure patch 0025 on Gemma 4 E2B IT Q4_K_M with `--kv q8_0 --swa-full --depth 8192 --gen 129`. The target is tg8192 on GB10, with the [1% gain and 2% regression gates](measurements.md#verdict). Include the same case on RTX 3080 Ti, a dense Qwen3-1.7B Q8_0 control on both GPUs, the small matrix and a fully visible op control.
- [x] Confirm vector dispatch and the hidden-work reduction. Check attention and single-row perplexity, test the operator and compare all three engines. [Results and the llmp comparison limit](vector-attention.md).

Exit after the first qualifying performance change is committed with both reviews and numbers against unmodified llama.cpp on GB10 and RTX 3080 Ti.

### P1b - Carried changes  `in progress`

- [x] Reproduce and fix [0006 on FLAN-T5](empty-softmax.md) on CPU and CUDA.
- [x] Check [0022 for long-context drift and cost and 0030 for shared memory reuse](accumulation.md). Keep the current layout.
- [x] Measure [0027 for row invariance and cost](verification.md). The combined change misses the speed and quality bounds.
- [x] Reproduce and fix [0012 on mixed F32 and F16 broadcasts](mixed-broadcast.md) on CPU, CUDA and SYCL.
- [x] Reproduce the 0024 offset error and [keep the query in F32 for Q4_0 vector attention](q4-attention.md).
- [x] Check the [0001 buffer guards and FP4 activation choices, including 0015 and 0028](fp4-activations.md). Keep the upstream behavior.
- [x] Check [0008 on widened attention](attention-192.md). Revisit with a native 192/192 caller.
- [x] Compare 0003, 0018, 0019 and 0031 against [measured attention work](attention-trials.md). Reject blanket sparse widening and the measured dense-row specialization.
- [x] Check the [F16 Lightning Indexer](attention-trials.md#register-k-on-the-current-fork) on the current fork. Hold 0031 after confirmed RTX Qwen3 control losses.
- [ ] Verify the 0019 x4 load simplification independently of 0031.
- [x] Adapt [0009 to the live dense MMVQ path](mmvq-pdl.md) and measure prefetch and signaling separately.
- [x] Check [0013 on Gemma 2 and 0026 on GLM](attention-trials.md). Keep the ordinary softcap.
- [x] Compare [0014, 0016 and 0021 with upstream column order and occupancy](mmq-trials.md). Reject broad grouping and the fixed launch bound.
- [ ] Verify the causal tail for 0026 and test the remaining expert grouping cases.
- [x] Separate the [0029 packing and residual paths](mmq-trials.md#separate-packing-and-residual-tests-on-3faaf76b9) and check native FP4 fallback. Hold both residual variants.
- [ ] Rank direct Q8_1 output on Qwen3-1.7B Q8_0 and GLU during packing on Qwen3-8B Q4_0. Include the 341-token control and real-model dispatch.
- [x] Check 0032 for an existing caller that requests single-row arithmetic. Keep current dispatch. Revisit with a joined-row requirement.

Exit when every carried patch has a disposition with evidence, including the existing exclusions for build glue.

### P1c - Existing GGUF kernels  `in progress`

- [x] Map the vector weight types to [observed decode workloads](decode-coverage.md). Keep kernel selection and model speed as separate checks.
- [x] Compare [Q8_0 and Q4_0 cache writes](cache-stores.md) with serial block quantization and check the stored bytes.
- [x] Adapt [NVFP4 scale conversion, paired reads and final scaling](nvfp4-weights.md) for the existing packed vector product.
- [x] Run [dense TQ1_0 and TQ2_0 products](ternary.md) on CUDA. Separate placement from direct reads and check conversion beyond the F16 range.
- [x] Screen [paired Q4_0 projections with matched tile widths](q4-projections.md#matching-the-ordinary-tile-width). Hold `qg359` for separate request-history and decode losses outside D-026.
- [ ] Repeat the [dense product trials](dense-trials.md) on the current fork. Check Q8_0 accumulation, eligible low-bit shapes, few-row selection, inline prefetch, L2 tiling and short F16 / BF16 vectors.
- [x] Compare [grouped attention, split-KV MLA, FlashAttention-2 prefill, recurrent layers and encoders](architecture-trials.md) with existing dispatch.
- [x] Fuse [Gated DeltaNet prefill](recurrent-prefill.md) on the existing CUDA MMA path. Check the state, history, cache moves, partial chunks and real-model continuation.
- [ ] Check [extreme decay on valid rows](rough-edges.md#re-008) against the scalar recurrence in both standalone and fused CUDA paths. Track this separately from the measured prefill gain.
- [x] Fill [packed encoder masks](encoder-masks.md) by visible range and check document isolation on EmbeddingGemma 2 and dense masks on FLAN-T5.
- [x] Remove redundant [Gemma 4 audio window copies](gemma-audio.md) and check streaming output and first logits.
- [ ] Verify the remaining sparse attention, mask, projector and packed cache cases in the [architecture trials](architecture-trials.md). Check MoE routing and expert kernels. Resolve [question 12](features.md#open) per applicable low-precision family without CUTLASS.

Exit with an itemized ledger covering [the confirmed families](features.md#phase-1---faster-paths-for-the-formats-llamacpp-already-runs), measurements on selected paths and reasons for exclusions.

### P1d - Scheduling, dispatch and fusion  `in progress`

The [custom-kernel comparisons](custom-trials.md) track single changes and combinations separately, including the matched Gemma 4 and Qwen4 prompts and the Qwen3-8B decode sweep.

- [x] Check [CUDA graph reuse, launch gaps and the products shared across requests](graph-reuse.md). Compare the existing prompt sizes with wider batches on dense and routed models.
- [ ] Measure activation preparation, graph fusions, row-band dispatch and further work shared across slots. The [decode sweep](measurements.md#decode-concurrency) covers C1, C2 and C4 throughout phase 1.
- [x] Compare [llmp prompt ordering and separate decode waves](scheduling.md) independently and together on GB10 and RTX 3080 Ti (D-023).
- [x] Screen [checkpoint work after the response](server-costs.md#checkpoint-work-between-turns), [immediate and delayed turns](server-costs.md#when-the-next-turn-arrives-early) and [two concurrent chats](server-costs.md#two-conversations-at-once). The two-slot RTX 31B output varied even with ordinary timing.
- [ ] Check which checkpoint costs remain in the combined builds with the same rollback boundary and next-turn behavior. Include work left after the reply and contention on a busy server.
- [x] Compare [separate decode waves and bounded waits](throughput.md#request-completion) by individual prompt completion time on Qwen3-1.7B Q8_0. Hold both for mixed results and unresolved output differences.
- [ ] If scheduling reaches qualification, target four simultaneous 4096-token prompts with 65 outputs and separate KV streams. Require a mean completion speed ratio of at least 1.01 with a 95% lower bound above 1 against the prior fork. Check C1/C2/C4, [mixed and staggered arrivals](measurements.md#server-scheduling), matched and automatic slots, and both separate and shared KV. Track gaps and cancellation timing under D-025.
- [x] Compare [device-side sampling and host-side argmax](dispatch-trials.md) with upstream. Retain the existing sampling path.
- [ ] Check generalization of tuned rules on eligible hardware with different budgets.

Exit after measuring the remaining host and dispatch gaps and resolving the associated ledger entries. Work tied to a P1b or P1c kernel belongs with that kernel.

### Phase close  `pending`

Reconcile each combined target with the rates the fork now delivers. Explain remaining headroom and give every candidate a disposition. The comparisons below still determine phase close.

- [ ] Repeat the full [three-way comparison](measurements.md#speed) with llmp at its then-current head, verify cumulative non-regression against upstream and meet the parity bound on each comparable cell.
- [ ] Resolve [Qwen3.5 server decode uncertainty](recurrent-prefill.md#verdict) against upstream at four simultaneous requests on GB10 and at two and four on the RTX 3080 Ti.
- [x] Run [full-corpus quality](measurements.md#quality). Explain remaining differences and track any blocking gap here. (Completed across all 9 priority workloads as of `5beb82fbe` using WikiText-2 on GB10 A/RTX and the 817 KB corpus on GB10 B; DeepSeek, Qwen3.8, Qwen4, GLM 4.7 and Gemma 4 26B full-corpus runs pass `<= +0.001`, while chat-formatted RTX 26B IQ2_M had chunk 1 `+0.050` EXCEEDS. On chat-tuned Gemma 4 31B `-it`, chat-formatted `ub512` passes, chat `ub2048` exceeds at `+0.00250`/`+0.00184`, and raw unformatted WikiText-2 has ~18k-348k baseline PPL with shifts up to `+0.00741` on `Q8_0 ub2048` and `+0.01220` on `IQ2_XXS ub512` in a regime where upstream `master` (`a10292098`) on GB10 A itself shifts `0.0018`-`0.0047` across `ub512` vs `ub2048`, with 0 kernel bugs.)

## Later phases  `pending`

Start each phase with its own inventory, quick individual and combined measurements and impact ranking. Use the [priority workloads](#priority-workloads) on each supported backend before production work. Keep rates separate by backend and workload.

- **P2 - Cache and prediction (complete at `b0878493e`).** Landed all 5 slices (`5bc39dd32` history + cross-history, `5d173fa71` checkpoint gating + 3-path concurrent shared-prefix reuse, `290af4715` adaptive drafter width + concurrency speed policy, `f219a1533` backend-sampling tool-call/grammar fast path, `b0878493e` cost-gated drafter + history arbitration) and verified upstream exact sampled speculation (Item 6), qualified against `master` (`a10292098`), `llmp` (`85c074541`), and non-CUDA CPU (`--device none`, D-004). See [throughput.md](throughput.md#phase-2-closing-matrix-gb10-a-gb10-b-rtx-3080-ti-cpu) and [port-ledger.md](port-ledger.md).
- **P2.5 - Broad CUDA coverage and gap closure (D-028).** Before moving to non-CUDA backends, archive full GGUFs (pinning Hugging Face revisions where not already archived) for the remaining llama.cpp-supported architectures, quant formats and speech/encoder workloads that llmp optimizes outside the initial Phase 1 priority set, then screen, rank and close the remaining CUDA gaps:
  - [ ] Archive representative full GGUFs (pinning revisions and recording exact variants) for unclosed families and quants: Mamba-2 (`nemotron_h` / `nemotron_h_moe`), Kimi Delta Attention (`kimi-linear` / `glm5-next`), LFM2 / LFM2-MoE (`lfm2` / `lfm2moe`), Inkling 2 (`inkling2` / `inkling2_loop`), dense `Q4_0`/`Q4_1`/`Q5_0`/`Q5_1`/`Q2_K`/`Q3_K`/`Q5_K`/`IQ4_NL`/`IQ4_XS` and `NVFP4` models, routed K-quant / low-bit MoE models, `Q1_0`/`Q2_0`/ternary prefill models, and speech/encoder fixtures (`kokoro`, `qwen3tts`, `gemma-embedding2`).
  - [ ] Close the remaining quant and matmul gaps: evaluate and port or formally retire unlanded dense async MMA quants (`d40`, `d5`, `d2k`, `d3k`, `d5k`, `di4`), routed MoE quants (`r4k`, `rmerged`, non-MXFP4-paired `Q5_1`, `IQ1_*`/`IQ2_XS`), non-CUTLASS NVFP4 prefill/MoE (`nvdense`, `nvmoe`, `x-nvtile`), 1-bit/2-bit/ternary prefill (`v1`, `v1pipe`, `v8`, `x-tqmma`), and the RTX low-bit decode gap (`vrouted`, `vwarp`, non-MMA `v4k` `vecq.cu`, `vprep`, `vglupack` on near-capacity RTX 3080 Ti IQ checkpoints).
  - [ ] Close the remaining fused-kernel and non-priority architecture gaps: Mamba-2 (`ssm`), Kimi Delta Attention (`kda`), LFM2 short-conv (`short`), Inkling 2 (`inkgate`, `inkbias`, `inkconv`, `biased-attn`), quantized KV vector-attention readers (`akv`: `fattn_vec_quant.cu` / `kv_fp8.cu`), fused RoPE + quantized KV store (`akvgroup` / donor `src/kernels/ggml/kv_quant_rope.cu`), held attention/epilogue items (`0031` Q-tiled Lightning Indexer, `0008` D192 if a native caller exists, `0029` `dadd`, `rrelu`, `rgroup`/`rroute`), and speech/encoder paths (`speech`, `encskip`, `casts`).
  - [ ] Close the remaining CUDA scheduling and dispatch gaps: dual-stream shared + routed MoE overlap (`rbranches`), greedy decode relay (`relay`), generalized final-layer row cropping / non-output attention skipping (`finalrows`), and re-evaluating server request scheduling (`x-sched`) under D-025.
  - [ ] Record a final disposition (landed with speed/quality gates or retired with measured evidence) in the [port ledger](port-ledger.md) and update the three-way matrix before opening Phase 3.
- **P3 - Other backends.** Metal and WebGPU, then other selected backends on available hardware.

Upstream merges and upstream pull requests remain separate owner-directed tracks (D-008).
