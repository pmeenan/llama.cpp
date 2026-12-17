# How the two engines choose their work

The combined trials bring selected kernels, graph changes and local dispatch rules into llama.cpp. They still use llama.cpp's model graphs, backend scheduler and server. The same kernel can be present in both binaries and receive different work. An earlier decision can change its inputs, absorb it into a different operation, run it on fewer rows, or prevent it from running.

**Start at the first different decision.** Compare the rules on both sides before profiling a model. Use one representative of each affected graph family to check the prediction. Screen the change against the same combination with that decision disabled or absent. Include an input on the other side of the decision where possible. Profile a remaining gap only with a specific question. Use the [combined rates](throughput.md) to rank work, then follow the [production gates](measurements.md#verdict).

## Where the paths diverge

Source references below use llmp `3c1be7502`, the reference in the measurements, and the fork through `00e73671a`. The [planner index](planner-choices.md) covers the named patterns and policy fields. The [port inventory](phase-1-inventory.md) covers kernels, adaptations and exclusions. The two overlap.

| Decision | llmp | Fork and combined trials | Comparison to make first |
| --- | --- | --- | --- |
| Request and batch | The runtime supplies segments, positions, owners, requested outputs and state spans. A model mapping can split or join work. | `tools/server/server-context.cpp` chooses the batch and may cut it at a rollback boundary. `src/llama-batch.cpp` splits by layout and slot placement. | Compare token IDs, cached prefix, output rows, sequence IDs and actual step widths. A configured batch limit is insufficient. |
| GGUF import | The GGUF reader can split a projection into multiple weights by changing its byte ranges. | The model can multiply once and split the result with views. | Reconcile the weight names, stored bytes, projection boundaries and output slices before counting products. |
| Model and policy | `src/spec/mappings/` and `src/planner/policy.cc` select features and limits for a model, context and step. `src/components/step.h` lets a step with no outputs stop after the last state write. | `src/models/` constructs GGML operators. In Gemma 4 and Qwen4 the last layer can gather output rows after attention. DeepSeek trial `ic524` moves the gather before the last feed-forward block. | Inspect which rows reach attention, the feed-forward block and the output head. Compare the same state updates and requested logits. |
| Rewrites | `src/planner/pattern.cc` applies ordered rounds 0 to 4. Earlier changes can expose a packed reader or remove a matching site. The applicable numerical policy can decline a rewrite. | Graph builders, backend optimization before allocation and `ggml/src/ggml-cuda/fusion.cu` implement specific opportunities. A successful match can consume later nodes. Layout, readers, outputs and overlap matter. | Follow the producer through all consumers, including views. Record which earlier match claimed a site and the fallback if it declines. |
| Selection and placement | `src/planner/plan.cc` and `src/execution/registry.cc` select an implementation, using ranks when applicable. The planner can compact readers, expand an unsupported node, hoist small weight conversions, assign lanes and place activations. | `ggml/src/ggml-backend.cpp` assigns backends, splits the graph and plans allocations. The CUDA walk tries local fusions before falling through to ordinary operators. | Compare eligible alternatives, their order, the split, in-place writes and live ranges. Inspect local matches even if both engines chose MMQ. |
| Physical lowering | `src/kernels/ggml/lower.cc` can override an attention or product choice, combine steps on one lane and choose a new storage contract. `mul_mat_q.cu` still selects a launch configuration. | `ggml-cuda.cu` dispatches products by type, rows, layout and capabilities. `mmq.cu` chooses tiles, including per-expert geometry. A trial can install a new kernel without its caller. | Check the final recipe and actual fork launch, grid, tile, activation packing, intermediate dtype and next reader. Inspect fallback and partial batches separately. |
| Streams and response | `src/engine/component_source.cc` and `src/planner/lanes.cc` place compatible branch work on another lane. `src/engine/step_transaction.cc` can prelaunch an ordinary greedy step with a device token. | CUDA graph capture and optional `GGML_CUDA_GRAPH_OPT` fan-out use different criteria. The server also manages sampling, rollback and response delivery. | Separate step overlap, token handoff, checkpoint timing and client-visible completion. Keep prediction and drafting off throughout phase 1. |

Examples of policy that kernels alone cannot reproduce include Gemma's 64-row compact expert threshold versus the ordinary 256, DeepSeek's direct Q2_K down reader taking precedence over generic packed GLU output, and row-invariance choices for joined requests. A single request cannot settle a multi-owner rule. Branch lanes and scheduling independent requests together are separate decisions.

The reviewed set comprises 61 reconstructed scratch recipes, including controls. Applying the overlays to the common source exposed 141 distinct patch inputs across 62 paths. Outside CUDA, tests, notices and the graph-copy helper, changes reached selected graph, KV cache, model and audio files. No recipe in that set changes the server scheduler or ports the general planner. Separate [server trials](scheduling.md) exist. Recipe reconstruction establishes the intended source, with no retroactive attestation of old binaries.

**What the trials changed.** In all 61 recipes the bodies of `ggml_cuda_mul_mat` and `ggml_cuda_mul_mat_id` match the fork control. Three expose the latter function to other files. This is a source comparison from the opening brace to the closing brace. The same code can call different helpers and receive different inputs. The trials have 18 distinct bodies for `ggml_cuda_try_fuse`, six for `ggml_cuda_fusion_add_alloc_deps` and nine for `ggml_cuda_graph_evaluate_and_capture`. Each count includes the control. Follow changes on both sides of dispatch.

## Which choice wins

The following checks predict different paths without timing a model. Source paths on the llmp side are relative to `src/kernels/ggml/`. Check for later changes when moving the reference commit.

| Question | llmp decision | Fork difference and useful control |
| --- | --- | --- |
| Vector or tile? | `SelectMulMatQChecked` in `mul_mat_q.cu` tries dense MMVQ then MMQ. On Blackwell with at least 32 experts it selects the vector path for routed products at up to 32 tokens. That path rejects BF16 output. The rejection does not retry with MMQ. Row invariance and safe row footprint can further redirect that choice in `lower.cc`. | `ggml_cuda_should_use_mmq_few` can preempt ordinary vector dispatch. It checks the type and precision, number of rows, K divisibility, alignment and memory. Compare the same input on each side of those conditions, including the four-row server tail. A forced row-invariant trial says little about an ordinary unjoined decode. |
| Which expert reader? | After vector dispatch, direct Q2_K down can preempt compact or ordinary MMQ. `lower.cc` also tests the down reader before letting a paired gate/up write packed GLU. This requires a compatible group and lane, a supported pair and a single GLU reader. | A port of the gate/up kernel can leave the producer, sort, activation or reduction separate. Compare ordinary, direct down and packed paths against one common predecessor. Preserve the observed widths and expert counts. |
| Which attention kernel? | `FlashAttnFa2Selected` and `fa2::BandMinRows` test a supported tile, at least 128 rows, the device features, head width and query-to-KV head ratio. In the default policy a missing band disables FA2. The 30 cells include width 256 at ratio 2 from 256 rows, and width 512 at ratio 8 from 128 rows. Width 512 at ratio 64 takes a different path. | The native prefill trial in `gv535` and `gf526` has a 128-row minimum plus type, layout, mask and resource checks. It does not apply the band table. `mg433` uses range attention and `gi429` has no such native prefill overlay. Test width 256 at 252 and 256 rows with ratio 2 before comparing more checkpoints. |
| Is the mask read? | FA2 can consume positions directly for an eligible causal mask. The physical plan can elide the mask producer. | A shorter host fill does not remove the downstream mask. Compare production, transfer, scanning and consumption before crediting the same work twice. |
| Which attention shape? | At 4096 rows the Gemma 26B run splits 25 windowed layers into 100 attention recipes of 1024 rows and keeps five global layers at 4096. GLM expands into width 256 for prefill and uses latent width 576 at decode. | A request-wide token count or common op name hides these differences. Check the K/V span, actual query rows, mask and output layout before changing the kernel. |

The order in `Lowering::EmitSchedule` matters even after a successful planner match. It checks readers and memory, walks the selected steps in order, and can consume a later step. For example, the recurrent and normalization joins, shared-input vector products and expert output joins can run before ordinary group resolution. Among grouped products, routing, activation and the down reader constrain what a pair can emit. After this walk it can group remaining stores, compact qualified HC edges, tile the HC sequence, then remove masks or pack F16 queries for eligible attention. The physical lifetimes and stream regions must still work after those changes.

**Later source.** The reference already routes eligible strided batched F16 products to cuBLAS. At `465aed169` the donor can keep MMF for supported F32 activations and reconsider cuBLAS for a folded layout. Track this selector separately when refreshing the donor. The named planner table is unchanged. The measurements here use the older rule.

## Completed plan examples

Nine matched request pairs cover seven inputs and two changes to existing combinations. The captures compare completed llmp plans with fork backend splits, fusion decisions and intercepted launches. Each side received the same cold token IDs and requested five greedy outputs with one slot and F16 KV. The DeepSeek prompt has 8192 tokens, the others 4096. The runtime logged `history_rows=0`, `speculation=false` and zero drafted tokens. No profiling time from these observations enters a rate.

| Input | Fork trial | llmp prefill widths | Fork prefill widths | First large step and decode |
| --- | --- | --- | --- | --- |
| GB10 Qwen4 35B Q8_0 | `msc478` | 4096 | 4092 + 4 | Merged projections. llmp records 80 HC up/fold rewrites. The fork launches 632 BF16 folds over smaller waves. |
| GB10 Qwen3.8 Flash Next IQ3_XXS | `nj510` | 4096 | 4092 + 4 | Separate injection. llmp records 97 HC mixes and 96 combines. The fork runs 47 wide expert pairs and 46 shared-branch joins. |
| GB10 DeepSeek V4 Flash IQ2_XXS | `ic524`, `go538` | 16 x 512 | 14 x 512 + 508 + 512 + 4 | llmp has one initial and 83 joined Sinkhorn recipes. The fork replaces 84 separate post-normalizations with 84 joined launches in `go538`. Other changes in this combination require separate controls. |
| GB10 Gemma 4 26B MXFP4 | `mg433` | 4096 | 4092 + 4 | 100 grouped and 5 other logical MMA selections become 105 FA2 recipes. The fork runs 60 range attention launches and 30 scans. Window partitioning differs. |
| GB10 Gemma 4 31B Q4_K_XL | `gv535`, `sh553` | 8 x 512 | 6 x 512 + 508 + 512 + 4 | The first seven llmp steps have 59 FA2 recipes each, the last has 60. The fork runs 60 prefill attention calls on each large step. |
| GB10 GLM 4.7 Flash MXFP4 | `gf526` | 4096 | 4096 | 47 logical `vec_d256` selections become 47 FA2 recipes. The fork runs 47 `flash_attn_prefill` kernels. Expert activation formats still differ. |
| RTX 3080 Ti Gemma 4 26B IQ2_M | `gi429` | 16 x 256 | 14 x 256 + 252 + 256 + 4 | 29 logical MMA choices become 29 FA2 recipes. The fork runs 30 `flash_attn_ext_f16` calls. |

A rewrite, a physical recipe and a CUDA launch are different units. One recipe can span several kernels, and graph replay can bypass the CPU launch hooks. For these nine pairs, the reference logged 94 explicit step completions and 10 pipelined hits. Each Gemma and GLM capture had two hits. The other captures had none. Counts here describe what the plans did. Use paired times to judge the cost.

Both Qwen families use one Q16_0 load and store per recurrent layer in llmp prefill (30 and 36). The fork keeps F32 state. On decode llmp assigns those 30 and 36 Gated DeltaNet steps to lane 1, with the rest on lane 0. A lane tag establishes assignment only. Measure overlap independently of changing state precision. Both families also split a logical sparse attention step into top-k selection and attention. The fork launches index selection, a mask scan and attention. Compare the mask and row set before changing the attention kernel.

**Which scheduling decisions matter?** In `src/engine/component_source.cc`, the branch lane check applies during decode, verification and drafting when lanes are enabled. For the phase 1 comparison only decode applies. It estimates blocks for both branches. They must either fit together in one wave or the smaller must use fewer blocks than SMs and the larger fit in one wave. This estimate allows up to two blocks per SM and rejects working sets above the reported L2 size. The planner splits mixed batches by tag and removes regions without two active lanes. A tagged branch alone need not run concurrently.

The fork's `GGML_CUDA_GRAPH_OPT=1` instead enables a graph walk that can reorder work and disables one conversion sharing pass. This is a poor proxy for moving a single recurrent branch. A separate mechanism in llmp hands a generated token to the next graph. It needs a suitable one-row greedy request, a ready conditional graph, compatible state and resident storage. The [no-draft control](server-costs.md#greedy-decode-without-drafting) measures this separately. Neither mechanism schedules the fork's server slots.

## What overlaps during decode

**The recurrent update runs almost entirely on its own in the llmp traces.** Even with `wave_lanes=false`, `src/runtime/llm_policy.cc` can allocate one lane for parallel branches. The setting controls scheduling different owners. An assigned lane need not overlap another kernel. The largest intersection in these llmp captures was 4.93 microseconds over 32 decode steps.

The table uses two earlier GB10 B traces per engine, a 4096-token prompt, 4096 microbatch, 33 outputs and no drafting. Qwen4 used llmp `5d2c3dac4` and Qwen3.8 used `3c1be7502`. These are separate from the completed plan observations above. Count the state update once per recurrent layer per decode step. A one-output control locates the additional fork call per layer at the prefill tail. Exclude it, then intersect each remaining update with the union of all other kernel intervals in the request. The times are the two observations, in ms. Transfers are excluded.

| Model | Engine | Updates per request | Update time | Overlap with other kernels | Overlap on other streams |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen4 | llmp | 960 | 7.93 / 8.16 | 0 / 0.00493 | 0 / 0.00493 |
| Qwen4 | `w420` | 960 | 13.52 / 13.72 | 1.95 / 2.00 | 0 / 0 |
| Qwen3.8 | llmp | 1152 | 14.40 / 14.18 | 0.00403 / 0.00403 | 0.00403 / 0.00403 |
| Qwen3.8 | `ij434` | 1152 | 21.98 / 22.04 | 3.39 / 3.37 | 0 / 0 |

The fork's same-stream overlap was mostly with `ssm_conv_state_f32`. Kernel intervals can include time waiting on dependencies. They cannot establish simultaneous useful work or the gain from changing scheduling. The llmp `GdnColumnsKernel` signature shows Q16_0 state. The fork's `gated_delta_net_cuda` uses F32. On Qwen4, a [separate switch to F32 in llmp](server-costs.md#qwen-prefill-precision) added 6.67 ms over 32 outputs, with little change to prefill. This makes the state reader a stronger explanation than branch overlap on that workload. The Qwen3.8 effect has not been isolated. Q16_0 is [outside the porting scope](port-ledger.md#2-encodings). Keep the ordinary llmp result and show this control separately.

## Different work from the same GGUF

Qwen4 diverges at import. For `qwen4exp` the four rules in llmp's `src/import/readers/gguf.cc` split contiguous stored rows at exact byte offsets. In `src/models/qwen4exp.cpp` the fork can multiply each of the original matrices once, then use views of the result. The following counts are from one decode step of the same 35B Q8_0 checkpoint. They count projection weights. One kernel can handle both parts.

| Weight suffix in the fork | Type | Matrices | Rows per matrix | llmp rows and observed reader |
| --- | --- | ---: | ---: | --- |
| `attn_qkv_gate` | Q8_0 | 30 | 12288 | 8192 and 4096. Both read the same prepared I16 activation. |
| `ssm_beta_alpha` | BF16 | 30 | 64 | 32 and 32. One Gated DeltaNet gate operation reads both. |
| `hc_attn_down_inject` | Q8_0 | 40 | 260 | 256 and 4. The larger part selects an I16 vector product and the smaller one an F32 activation product on the same input. |
| `hc_ffn_down_inject` | BF16 | 40 | 260 | 256 and 4. The low-rank product and HC preparation take separate weights. |

For dense Q8_0 alone, only 233 weights matched by input and output size and multiplicity before this check. Accounting for the 30 and 40 splits maps all 303 fork weights to 373 llmp weights. That resolves the dimension count. The 70 extra pieces do not imply 70 extra launches. Equally, an implementation that always quantizes the merged input once cannot reproduce both arithmetic choices in the third row. The separately stored F32 injection weights on the Qwen3.8 checkpoint provide a control. None of the four merged suffixes occur in that fork step.

## Which rows reach the experts

A missing large launch can mean the caller already removed work. On Qwen4 the fork runs 39 wide expert groups, while llmp runs 40. The output gather in `src/models/qwen4exp.cpp` prunes the last layer. The 4092-token step has zero rows for its last feed-forward block. The four-token step sends only one row through that block. Earlier layers process all 4096 prompt tokens across the two steps.

Count each token once per routed layer at its gated activation (GLU), before multiplying by the number of experts selected for that token. This works for separate and merged projections, including products inside a larger fusion. The two middle columns sum the actual row dimensions across all completed prompt steps. The last column counts calls to the fork's `mm_ids_helper` for each distinct expert ID tensor in the **first** large step.

| Model and trial | Last routed layer, llmp / fork | All routed rows, llmp | All routed rows, fork | Fork map builds per ID tensor |
| --- | ---: | ---: | ---: | ---: |
| Qwen4 `msc478` | 4096 / 1 | 163840 | 159745 | 1 |
| Qwen3.8 `nj510` | 4096 / 1 | 196608 | 192513 | 2 |
| DeepSeek `ic524` and `go538` | 512 / 1 | 344576 | 344065 | 2 |
| GLM `gf526` | 4096 / 1 | 188416 | 184321 | 3 |
| Gemma 26B MXFP4 `mg433` | 1 / 1 | 118785 | 118785 | 1 |
| Gemma 26B IQ2_M `gi429` | 1 / 1 | 118785 | 118785 | 2 |

The GLM prompt has the same step width on both sides, so even removing the server split would leave a work difference. DeepSeek skips the last expert block in llmp until the final 512-token step. The fork goes further by retaining a single row there. Compare the [last-layer control](server-costs.md#testing-the-largest-gaps) before assuming that the donor's schedule is preferable.

**A second decision remains inside the layer.** In `gf526`, gate, up and down build separate maps (135 calls across 45 full layers). The first two read the same activation and IDs. In `nj510`, gate and up share a map, then the down projection builds another (94 across 47 layers). In `msc478` all three products use a single helper call per layer. The projections can require different tile widths and input strides. Even llmp's paired and prequantized paths in `src/kernels/ggml/mul_mat_q.cu` can each build a map. Compare the producer, packing layout and next reader together. A second map alone is no evidence that a port is missing.

## A width decision before the kernel

The fork's `tools/server/server-context.cpp` can stop a plain prompt with `4 + n_ubatch` and then four tokens still to process. The cap is `n_batch`. These stops allow rollback checkpoints. In llmp a literal token array supplies no stable turn or shared prefix boundary. It has no equivalent cut. Rendered chat can give llmp boundaries to save, as described in [when llmp saves state](server-costs.md#when-llmp-saves-state).

To separate batch formation from dispatch we replayed the ordinary NVIDIA quantized product selectors for widths 1 through 33 on 93 weight and input configurations from the graphs above. The comparison uses llmp's pinned ggml (`90cbf22e9`) plus `SelectMulMatQChecked`, and the fork's `mmq-few.cu`, `mmvq.cu`, `mmq.cu` and outer CUDA order. It assumes native device code, contiguous aligned storage, F32 activations and results, and no scale, fusion or precision override. The examples below use routed products with at least 32 experts on GB10.

| Weight and row length K | llmp ordinary choice | Fork ordinary choice | Deciding condition |
| --- | --- | --- | --- |
| Q8_0, 2048 or 512 | Vector 1-32, tile at 33 | Vector at 1, few-row 2-24, tile 25-33 | Routed few-row packing can handle two 256-value units per stage |
| Q8_0, 704 | Same | Vector 1-8, tile 9-33 | Fails the K divisibility check |
| IQ2_S, 2560 | Same | Vector 1-8, tile 9-33 | No few-row decoder for this type |
| IQ3_S, 2560 | Same | Vector at 1, few-row 2-24, tile 25-33 | This decoder exists and the rows fit |
| IQ4_NL, 640 | Same | Vector 1-8, tile 9-33 | Fails K divisibility even at the eight-column minimum |

We checked the resulting choice against standalone products in the fork's four-row tails and one observed decode step in each capture. Exclude larger fusion groups. Compare the dispatch family before any specialization inside the vector routine. Counts are call sites in the captures, including the two pairs of related builds.

| Standalone sites | Vector dispatch | Few-row MMQ | Total |
| --- | ---: | ---: | ---: |
| One row | 2267 | 0 | 2267 |
| Four rows | 1090 | 1584 | 2674 |

Every observed standalone site matched the projected fork family. The vector routine in the two Gemma 31B variants selected a custom K-quant MMA kernel for 252 of the four-row sites. This is a second decision inside the family. The llmp standalone selector would have chosen vector dispatch at all of these shapes. **llmp never ran the four-row step in these requests.** This is a comparison of rules on the same input, not a count of llmp launches.

For example, Qwen4's four-row tail used few-row MMQ for 220 dense and 117 routed products. Qwen3.8 used it for 347 dense and just two routed products. The first difference in both cases is the prompt cut. Changing the selector would keep that cut. Turning off checkpoints removes both the cuts and saves, so the [measured delta](server-costs.md#saving-state-during-prefill) cannot be assigned to either alone. Test scheduling with fixed selectors, and selection with fixed widths.

## What a vector match can hide

The width check compares ordinary dispatch. In the actual plans an earlier rewrite can change arithmetic. In `src/planner/pattern.cc` a general gate/up fusion can step aside when both products qualify for `block32_i16_product`. For dense GGML Q8_0 with F32 input and output the usual limit is four rows, eight for scoring and 16 for row-invariant plans. The implementation and numerical policy must also admit it. A later pass can share preparation among qualified readers of the same input with no intervening write. A subsequent pass can join a prepared gate/up pair. Check all three decisions before comparing the vector kernel.

Here is one completed decode step per case. The first two numeric columns count weight inputs. The next three partition the llmp inputs by arithmetic. A prepared pair contributes two weights to the prepared column, including when one fused operation handles both. The last column counts preparations, not products.

| Workload | Fork dense Q8_0 | llmp dense Q8_0 | I16 within product | Read prepared I16 | F32 vector | Separate preparations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4 | 303 | 373 | 131 | 172 | 70 | 81 |
| Qwen3.8 | 248 | 248 | 242 | 6 | 0 | 3 |
| DeepSeek V4 Flash | 302 | 302 | 130 | 172 | 0 | 86 |
| Gemma 4 26B MXFP4 | 206 | 206 | 61 | 145 | 0 | 60 |
| GLM 4.7 Flash | 330 | 330 | 48 | 94 | 188 | 47 |
| RTX 3080 Ti Gemma 4 26B IQ2_M | 30 | 30 | 30 | 0 | 0 | 0 |

All rows except Qwen4 agree on the multiset of dense Q8_0 weight dimensions before any importer adjustment. The two Gemma 31B Q4_K_XL captures had no such products. The fork routed these weights through `mul_mat_vec_q`, which uses Q8_1 activations. A shared launch can serve several weights. Shape agreement establishes neither the activation format nor a speed gain. The [earlier I16 trial](dense-trials.md) lost on a different workload. Keep preparation, its consumers and the numerical policy together when testing a different projection layout. This choice is separate from Q16_0 recurrent state.

## One rule across graphs

llmp can match two MMQ products sharing an activation up to 511 nodes apart on the same lane. A writer to that storage can stop the search. The dense check requires the same block type and precision, one packed F32 matrix of at least 64 rows, and both output heights divisible by 128. See `MulMatQPairDenseFits`, `CheckMulMatQPairDense` and `MulMatQPairDense` in `src/kernels/ggml/`. It quantizes the activation once for the pair.

The fork's existing small-batch sharing, paired GLU and large dense MMQ handle different consumers. In `gv535`, Q and K read the same activation but other work separates them. Trial `sh553` gives a normalized input storage for a reusable transposed pack. Its readers check layout and capacity on stream zero. The same idea already runs in `mg433`. This narrower implementation can also serve a third compatible reader.

| First large split | Groups of ordinary products with a common input and weight type | Repeated packs observed within groups | Input producer |
| --- | ---: | ---: | --- |
| Qwen4 `msc478` | 11 | 21 | HC pre and an input leaf |
| Qwen3.8 `nj510` | 49 | 61 | HC pre and an input leaf |
| DeepSeek `ic524` | 85 | 85 | Weighted normalization |
| DeepSeek `go538` | 85 | 85 | 84 views and one multiply |
| Gemma 26B `mg433` | 30 | 0 | Weighted normalization |
| Gemma 31B `gv535`, `sh553` | 60 each | 60, 0 | Weighted normalization |
| GLM `gf526` | 0 | 0 | No such group |
| Gemma 26B IQ2_M `gi429` | 30 | 55 | Weighted normalization |

The count uses one split, exact input node identity, F32 matrices of at least 64 rows, matching quant types and whole 128-row output tiles. It counts extra `quantize_mmq_q8_1` calls after the first within each group of standalone MMQ products. It excludes products hidden inside a fusion and mixed weight types. These are sites to inspect. Aliasing, scale layout, other consumers, ordering and available memory can prevent sharing.

In the Gemma 31B pair, `sh553` removes 66 packing calls per large step (289 to 223 on the first) including six beyond the same-type count. All other observed launch family counts stay unchanged. The four-token tail and decode keep their original counts. That is 528 fewer packs over the prompt. A separate two-block fixed-batch GB10 screen gives 1036.71 to 1046.00 prefill tokens/s (+0.90%, about 35 ms at 4096 tokens) and 10.98 to 10.99 decode tokens/s. Do not subtract this result from the default-server gap. The [same-build checkpoint control](server-costs.md#testing-the-largest-gaps) reduced a 427 ms reply gap to 5 ms while giving up rollback saves.

**Checking the same rule on other producers.** The next scratch change reserves one temporary pack for a pair of compatible Q8_0 or Q6_K products on one stream. It checks the input and intervening writes. Each pair reads the same F32 tensor and stays within a 511-node span. The check instruments the fork before and after this one change using the same requests as above.

| GB10 comparison | First large step, packing calls before and after | Removed over prefill | Where the calls came from |
| --- | ---: | ---: | --- |
| DeepSeek `go538` to `rd554` | 425 to 340 | 1360 | 85 standalone readers on each of 16 large steps |
| Qwen3.8 `nj510` to `ri554` | 489 to 440 | 49 | One pair per group. A third reader can still repack. |
| Qwen4 `msc478` to `rw554` | 258 to 208 | 50 | 11 standalone readers and 39 inside the seven-node expert fusion |

**Why a pair can be refused.** In the first DeepSeek step, 84 Q8_0 products with a 4096 by 2048 weight and a 4096 by 512 input form 42 shared-expert pairs in llmp. Their output buffers are separate. In `go538`, those 84 products each launch their own pack. In the same llmp step another 42 input tensors each feed one 1024-row query projection and one 512-row KV projection. These outputs overlap in both the logical and physical activation plans. For instance, the first two regions start at offset 0 and use 2097152 and 1048576 bytes. `CheckMulMatQPairDense` in `validate_ext.cc` refuses that overlap. A test that only checks the types, sizes and shared input would predict too many pairs.

The distinction affects design. Moving the two writes together requires separate storage. Keeping the original order and retaining only the packed input can serve the next projection without extending either output lifetime. The scratch trial uses up to 128 MiB of extra temporary storage. Its coverage can differ from llmp in both directions.

In the Qwen4 graph the fused group contains the shared branch's two ordinary products. Counting only standalone products missed all 39 sites. Conversely, in Qwen3.8 the number of repeats exceeds what a one-pair rule can remove. Check the launches inside a group and the number of readers before using a count as an opportunity estimate.

Across the three comparisons, graph nodes and fusion spans matched. The observed launch sequence at each decision differed only by the removed packing calls. The four-row tail and observed decode calls were unchanged. The five generated token IDs matched the predecessor on each prompt. That is a smoke check. Graph replay can skip launch interception, and a few tokens cannot establish quality.

**Effect of retaining one pack.** These fixed-batch GB10 B runs used C1, F16 KV and two mirrored blocks. The rows show geometric mean rates for one build pair at a time. Brackets give the two block extrema. The time saved is the prompt length times the difference in reciprocal rates.

| Prompt / outputs, microbatch | Build pair | Prefill tokens/s | Prefill % [blocks] | Prompt ms saved | Decode tokens/s |
| --- | --- | ---: | ---: | ---: | ---: |
| DeepSeek 8192 / 17, 512 | `go538` to `rd554` | 679.77 to 682.62 | +0.42 [+0.22, +0.62] | 50.37 | 18.64 to 18.66 |
| Qwen3.8 4096 / 33, 4096 | `nj510` to `ri554` | 1659.42 to 1665.33 | +0.36 [+0.35, +0.37] | 8.77 | 34.76 to 34.76 |
| Qwen4 4096 / 33, 4096 | `msc478` to `rw554` | 4770.65 to 4812.26 | +0.87 [+0.44, +1.31] | 7.42 | 52.57 to 52.66 |

Removing 1360 packing calls saved less than half a percent of DeepSeek prefill. This change ranks behind the expert and tile changes on these graphs. The Qwen3.8 comparison starts before BF16 expert down storage. The effect after that change is unknown. All three results are separate from the server comparisons.

## Which tiles run together

The same async Q8_0 product can also have a different schedule. In llmp's `Q80Int8MmaKernel` in `src/kernels/ggml/q4k_q80_int8_mma.cu`, the dense branch assigns blocks to groups of eight column tiles. It does so for ordinary and fused products. In `gg528` the host code excludes the fused gate/up even when all other checks succeed. This is separate from the general MMQ change in patch 0014.

The test changes that condition alone. It keeps the existing trial's limits, including more than eight column tiles, a multiple of eight, and no split of K. For 32 column tiles and 336 row tiles, a grid of `32 x 336 x 1` becomes `8 x 336 x 4`. Both cover the same 10752 tiles once. The new grid walks eight columns before moving to the next row in the logical index order. Hardware still decides when blocks run.

**Gemma 4 31B Q8_0, GB10.** The first three rows form one fixed-batch comparison. The last repeats just the fused change with the other optimizations enabled. Each uses a 4096-token prompt and microbatch, 17 outputs and F16 KV at C1. Rates are geometric means. Brackets give the range of two mirrored blocks. A separate server check used one whole prompt step and five outputs. No timing used the observer.

| Change | Before and after | Observed launches changing grid | Prefill tokens/s | Paired prefill % [blocks] | Decode % |
| --- | --- | ---: | ---: | ---: | ---: |
| Async tile and its selection after direct packing | `dn388` to `qt555` | Different implementation | 844.50 to 929.03 | +10.01 [+9.97, +10.05] | -0.03 |
| Group ordinary products | `qt555` to `qm533` | 289 | 929.03 to 1046.51 | +12.65 [+12.37, +12.93] | 0.00 |
| Group fused products too | `qm533` to `qh555` | 59 | 1046.51 to 1078.12 | +3.02 [+2.52, +3.53] | -0.01 |
| Same fused rule in the full combination | `gg528` to `gh555` | 59 | 1154.73 to 1186.29 | +2.73 [+2.12, +3.35] | +0.06 |

For the three schedule comparisons the graph, decisions, other observed launches and five greedy outputs matched within each pair. The full combination saves about 94 ms on this prompt. Do not also take credit for the 115 ms on the smaller stack. No result here establishes NLL or a server gain. The donor handles a final incomplete group. This test leaves that case open.

**Where else can it apply?** In the first large steps above, Qwen4, Qwen3.8, Gemma 26B MXFP4 and GLM already grouped 121, 241, 197 and 187 ordinary launches of this kernel respectively. Qwen3.8 had one ungrouped fused launch and GLM had 46. Neither Qwen4 nor Gemma 26B had one. Check this rule on a graph where those fused calls matter before changing a model-specific threshold.

## Using the evidence

The source of record for a gap is the matched request in [remaining gaps](throughput.md#remaining-gaps-to-llmp). Separate toggles, especially changes in storage and their consumers, can overlap. A quick screen can change the ranking. It cannot waive a quality failure or justify a production change.

Two questions have different orders. To choose a port, start with a [gain over the current fork](throughput.md#individual-changes-on-the-current-fork), then check [what it adds to a combination](throughput.md#what-accounts-for-the-gains). To find missing work, start with the time left against llmp. The following comparisons distinguish causes that recur across models. The numbers are short GB10 screens unless specified.

| Decision | What the comparison establishes | What to keep separate |
| --- | --- | --- |
| Which rows and tiles run | DeepSeek at 8192 saved 561.8 ms to first output by splitting the IQ2 gate and combining the up product with the clamped activation. Adding the dedicated down reader saved 272.0 ms. Pruning the last layer saved 205.6 ms more. | The three steps share one run. The [later comparison](server-costs.md#testing-the-largest-gaps) also includes the gate launch bound, output layout and HC. Compare residual layout and copies on that build before reusing costs from earlier traces. |
| Where expert scaling and grouping run | Gemma 26B MXFP4 at 4096 gained 9.36% from scale lookup alone, 12.50% from grouping alone and 23.57% with both. At 512, grouping can fall back while the scale lookup remains useful. | Compare the actual gate/up and down tile widths. A native gate/up can replace a grouped product. Keep the effect of scale lookup after that substitution. |
| How projections are grouped | On Gemma 31B Q8_0 the change to ordinary tile order alone gained 12.65%. Applying the same rule to fused products added 2.73% to the full combination. | Test the fused rule on other graphs that actually have ungrouped fused products. Resolve the Q4_K_XL request gap with the checkpoint controls below. |
| What the next reader accepts | On Qwen4, disabling both BF16 stores in llmp cost 108.35 ms to first output. Putting both in the fork gained 14.40% fixed-batch prefill on `w420` and 10.37% on `q447`. Qwen3.8's BF16 down reader gained 3.06% on GB10 A. | The [precision controls](server-costs.md#qwen-prefill-precision) use different baselines. Match the placement of rounding and the inputs to normalization. The merged Qwen4 projection cannot stand in for the separate Qwen3.8 injection. |
| Which representation attention consumes | GLM's expanded prompt with native attention gained 64.19% against the current fork at 4096. Expansion by itself slowed the first response. The initial 512 combination already beat llmp on this request. | Use a common producer, mask and attention backend when testing one selector. Rank the dependent changes as a pair. |
| Where the server stops the prompt | On the updated Gemma 31B Q4_K_XL build the reply gap fell from 427 ms to 5 ms when saves were disabled. The [large IQ controls](server-costs.md#first-and-last-output-on-large-iq-models) on both RTX devices also separate most of the initial delay from the later token gap. | Disabling saves removes both copies and splits. For an equivalent service compare the same restore point and next request under [realistic pauses](server-costs.md#checkpoint-work-between-turns). |
| How the next token starts | With drafting off, a greedy step can still be in flight while llmp reads the previous token. Test the [token handoff](server-costs.md#greedy-decode-without-drafting) independently of branch concurrency. | Neither the measured prefill gains nor the count of pipelined hits gives a decode saving. The activation type, output transfer and queue also differ. |

Keep the same distinction for less comparable cases. [Clef-2](throughput.md#clef-2-decisions-on-gb10) exercises the experts and HC path but the reference rejected the GGUF. Inkling 2 Mini Q8_K_XL finished 48 ms sooner than llmp on one GB10 comparison. It cannot settle a [near-capacity IQ checkpoint](throughput.md#remaining-gaps-to-llmp) on RTX.

The scratch archive in `~/fast-p1/policy551` contains the recipe reconstruction, policy and rewrite extraction, matched request checks and per-step tables. Its `dispatch.tsv` and `choices.tsv` map the [125 observed implementation names to 25 families](planner-choices.md#physical-implementations-in-the-completed-plans), including primitives and elided work. The separate `attention.tsv` checks actual head and row combinations against the donor band table. `map552` contains the observers. Validate a new input by comparing plan completions, widths, final physical nodes and fork launches. Include warmup exclusions and pipelined hits. Keep the raw data outside the tree. Refresh the source comparison when llmp changes. Unchanged names alone do not prove eligibility is unchanged.
