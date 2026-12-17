# Phase 1 inventory

**What is in scope?** This inventory reconciles the 26 committed patch files and 122 route labels against llmp `3c1be7502`. It includes work outside the patch directory, alternative implementations, inherited defects and paths we could rule out. The [port ledger](port-ledger.md) records decisions and provenance. See the [combined rates and priorities](throughput.md) and the [plan](plan.md#order-of-work-in-every-phase).

**How much is left?** Use matched absolute rates for a single workload as described in [ranking and combined throughput](measurements.md#ranking-and-combined-throughput). Each row gives an example, estimate, exclusion or open question. Start with the [priority workloads on GB10](plan.md#priority-workloads). For example, the same Gemma expert products appear under 0016, `x-groups`, `rmx` and `r51`. Only a combined build tells us what the user gets. A count of rows or checkboxes cannot tell us what fraction of that gain has landed.

## Coverage and limits

Start with the [execution rules](execution-rules.md). The [planner index](planner-choices.md) maps 131 donor entries and 53 policy and device fields to the decisions they affect. One decision can change several routes. These counts have no independent throughput credit.

We checked the committed ggml patch list, CUDA implementations, component and graph recipes, dispatch, the runtime and the server against the applicable GGUF callers. The four donor commits after `c252511d0` through `1aba1b5df` change catalog state, tests or documentation. The next two commits add serving metrics and conditional one-row arithmetic, including patch 0032. The earlier screens predate these changes. The inventory joins the original 101 route labels, ten later labels, four omissions found in the source audit and seven more found by comparing the runtimes. Through `a42688a0f` the subsequent donor changes leave the component, graph, kernel and ggml patch directories unchanged. Work on state ownership, eviction, release and serving policy postdates the pinned comparison. At `465aed169` the donor changed batched F16 dispatch, activation placement checks and native low-bit capability checks while retaining the named planner table. Changes through `b6518ab87` affect serving. The next two commits through `073277c27` touch workstation builds and spill storage, including direct I/O. They leave the ggml patches, components, planner and kernels unchanged. Keep these differences separate from the measured reference. Some labels are also patch numbers in the first table. Reconcile new donor changes by implementation and caller, then update the matching rows. Keep the old controls explicit.

The audit covers identified families. It does not establish that every template or graph variant has run. In particular, a shape match, a compiled kernel or a passing fallback test cannot prove activation. The donor's paging system, unsupported formats, architectures, CUTLASS and benchmark-only hooks stay outside the current port. [Server scheduling](scheduling.md) is in scope where llmp supplies the optimization (D-023).

**Evidence.** These are representative screening observations. They include older builds, some without matched compiler records or launch traces. The numbers can rank experiments for a closer look. They cannot qualify a change. An operator ratio measures control time divided by trial time. A slice runs only part of a model. A budget is time spent on a potentially replaceable operation, before accounting for the cost of its replacement. A gap has no assumed value. A failed check remains a reason to hold even when the rate is high.

**Reading the tables.** pp and tg mean prefill and decode throughput in tokens/s. A positive throughput change is faster. C1, C2 and C4 mean one, two and four concurrent sequences. T counts input columns. An explicit time is latency. The control after a slash belongs to the trial immediately before it. For example, `e347/g344` compares an expert trial to the fork with Gated DeltaNet prefill. Scratch names identify archived runs, not git revisions. Source filenames in the route tables are relative to llmp `src/kernels/ggml/` unless a directory is given. A source names the closest donor implementation or reference for a local adaptation. See the linked studies and the [wins log](wins.md) for fuller settings, intervals and adverse results.

## Carried ggml patches

All 26 committed patches in llmp `3c1be7502` under `third_party/patches/ggml/` match the [ledger](port-ledger.md#1-llmps-carried-ggml-patches). The IDs in the last column refer to the same work or competing paths in the custom inventory. Count each effect once. Use matched combined rates for ranking. These historical comparisons use different controls and cannot predict the remaining gain over current fast.

Unless marked otherwise, each result isolates the named fork variant on GB10. U is upstream `a10292098`, B is `116e95386` (U plus 0025), P adds preliminary fixes and MMVQ prefetch to B, and T is `3faaf76b9`. RTX means RTX 3080 Ti. Q is Qwen3-1.7B Q8_0, G is Gemma 4 E2B Q4_K_M, DS is DeepSeek V4 Flash IQ2_XXS and GLM is GLM-4.7-Flash MXFP4_MOE. Numbers after pp and tg give prompt depth for prefill and decode. Wide means batch and microbatch 4096. Op ratios measure throughput on one shape. NLL changes are nats/token against U.

| Patch and evidence | Representative result and control | State and overlap |
| --- | --- | --- |
| [0001 Adaptations](fp4-activations.md) | Llama 3.1 8B NVFP4 pp4096 0.4965x vs U auto with Q8_1 forced across builds. Policy proxy only. | Keep auto. No bufferless caller. Shares activation choice with nvdense and 0015. |
| [0002 Build](port-ledger.md#1-llmps-carried-ggml-patches) | No fork runtime comparison. Defines GGML_LLMP for the donor build. | Skip build glue. No independent route. |
| [0003 Wide sparse tiles](attention-trials.md#0019-and-0003-on-deepseek) | RTX D512 op, 512 queries and 10240 keys vs B, sliding 2.232x, disjoint 0.373x. | The full DS pair below selected the wider tiles. Hold the combination on quality. |
| [0006 Empty softmax](empty-softmax.md) | FLAN-T5 nonfinite logits per sequence 32128 to 0 vs f2d44588c. Healthy C4 decode -0.07% at 64 source tokens vs U. | Landed x-softmax on CPU and CUDA. Owner accepted Q control cost. |
| [0008 D192](attention-192.md) | GB10 widened Llama fixture, whole configurations vs U with FA off. Both used MMA prefill and preliminary 0009. The MMA-only configuration gave pp1024 +35.33%, C4 tg1024 -20.47%. With vector decode, C4 tg1024 +11.20% vs U. | Park aother D192. No native caller and vector missed NLL checks with FA on. |
| [0009 Immutable MMVQ](mmvq-pdl.md) | G F16 KV tg1024 +6.17% vs cd0fd208b. | Landed vpdl. RTX falls back. |
| [0010 Q8 descriptors](port-ledger.md#1-llmps-carried-ggml-patches) | Only a donor benchmark caller identified. No fork throughput delta. | Skip hook. vprep tests actual activation reuse separately. |
| [0012 Mixed broadcast](mixed-broadcast.md) | Converted Q tg4096 +0.63% vs U F32 file. U aborts on mixed input, so no same-file ratio. | Landed x-mixed on CPU, CUDA and SYCL. Owner accepted control costs. |
| [0013 Post-MMA softcap](attention-trials.md#0013-on-gemma-2) | Gemma 2 2B Q8_0 cap 50, F32 multiply tg4096 -0.46% vs B. | Keep ordinary caps. Extreme ratios remain a correctness question for aowner. |
| [0014 Dense groups](mmq-trials.md#0014-and-0016-column-groups) | Q8_0 op T4096 vs B, K6144 1.151x, K2048 0.984x. | Hold the broad rule. See the traced d8wide variant below. |
| [0015 MXFP8](fp4-activations.md) | GPT-OSS 20B MXFP4 pp4096 -10.36% vs B, NLL +0.04037. Private tag isolates arithmetic from 0001. | Reject default. mx8 and rmx share activation choices. |
| [0016 Expert groups](mmq-trials.md#0014-and-0016-column-groups) | IQ2_XXS uniform op vs B, T512 0.979x, T4096 1.439x. [Whole tiles](custom-trials.md#gemma-expert-products-at-two-microbatch-sizes) on Gemma 4 26B pp4096 vs tb274 gained 12.02% wide. At microbatch 512 grouping was inactive (+0.01% control). | Skip broad grouping. x-groups extends 0014 to experts. Tiled kernels traced, order unproven. Overlaps r51 and rmx. |
| [0018 Dense KV rows](attention-trials.md#0018-and-0026-on-glm) | GLM pp4096 +4.94% vs P at microbatch 512. Q four-block control pp1024 -0.58% confirmed. | Reject build. Shares dense attention tiles with awhole. |
| [0019 x4 index](attention-trials.md#0019-and-0003-on-deepseek) | Full DS full SWA pp12288 +1.91% vs B, tg12288 -0.02%. | Isolated retry ix282 vs T +2.11% pp without 0031 (scratch, build manifests unchecked). Shared load in asparse and gchunk. |
| [0021 IQ2 occupancy](mmq-trials.md#0021-iq2_xxs-occupancy) | Fixed J64 T2560 op, two-block bound -6.37% vs B on a single product. | The [full DeepSeek pair](server-costs.md#testing-the-largest-gaps) shares map and pack via riqprep and riqpair. The [separate gate](throughput.md#what-accounts-for-the-gains) in `ib536` gained 2.28% prefill over `ic524` on GB10. Count it once with `rwidth`. |
| [0022 F32 P.V](accumulation.md) | With 0030, G pp16384 -0.69% vs B, NLL +0.002038 at 65536. | Reject widened MMA layout. Shares attention reduction with a2. |
| [0023 Source count](port-ledger.md#1-llmps-carried-ggml-patches) | No measured route needs 12 sources instead of 10. No speed estimate. | Skip unless a fusion requires it. |
| [0024 Signed Q4_0 dot](q4-attention.md) | Signed correction missed NLL. Local F32 query plus paired unpack on Q Q4_0 KV tg8192 +1.04% vs 843f701ca. | Landed alternative x-query24. Shares vector reads with akv. |
| [0025 Masked keys](vector-attention.md) | G Q8_0 KV full SWA tg8192 +8.82% vs U including mask reuse. | Landed x-mask25. Vector path differs from a2 prefill. |
| [0026 Whole tiles](attention-trials.md#0018-and-0026-on-glm) | GLM wide pp4096 +17.35% vs B with ordered causal hint. Forced visible D512 op 0.829x. | Conditional awhole screen. Microbatch 512 misses schedule. Check mask order and fallback. |
| [0027 MMVQ invariance](verification.md) | RTX G width-8 synthetic copy decode -8.64% vs B with dispatch changes. GB10 Q NLL +0.00626. | Reject policy. vwarp and v4k change the same reductions. |
| [0028 MXFP8 occupancy](fp4-activations.md) | GPT-OSS pp4096 +3.53% vs 0015 alone at J <= 64. No direct pair vs B. | Dependent on rejected 0015. Same NLL miss. |
| [0029 MMQ outputs](mmq-trials.md#separate-packing-and-residual-tests-on-3faaf76b9) | Batched C1 pp4096 vs T, Q direct +8.33%, Q residual alone -0.93%, Qwen3-8B Q4_0 GLU during packing +4.41%. Residual on direct Q -1.85% vs direct. | Separate dwrite and dpack alternatives. Hold dadd. d40pair changes the producer. |
| [0030 Tile barrier](accumulation.md#shared-memory-reuse) | D256 GQA 6 racecheck clean on original and widened plus barrier on both GPUs. No isolated speed pair. | Required with 0022. No separate fix for existing layout. |
| [0031 Q-tiled indexer](attention-trials.md#register-k-on-the-current-fork) | Aligned F16 register K, full DS ordinary SWA pp8192 +1.18% vs T. RTX Q tg1024 -0.38% confirmed. | Hold asparse indexer. Distinct from 0003 selected-key attention. Preserve F8 fallback. |
| 0032 One-token norm/RoPE launch | GB10 Gemma 4 26B MXFP4_MOE four-token prefill tail on `g97m` spent 0.186 ms in 50 matching 64-thread launches. Shape proxy only. No isolated timing or fork quality result. | Keep current dispatch. Record under `qnorm`. Complements 0027 on a different reduction. No fork caller requests one-row arithmetic. |

### Follow-up comparisons on GB10

- **0003.** With 0019 and 0031 fixed, full DS prefill at 12288 with full SWA improved 1.22% over `kc414` and 0.43% over `ki414` with paired IQ2 products. All four builds missed the NLL limit. See [the matched comparisons](throughput.md#what-accounts-for-the-gains).
- **0014.** The corrected Q8_0 trial used a fixed group size on 110 launches per Gemma 4 26B prompt at microbatch 4096. Grouping improved prefill 0.74% over the same dense kernel without grouping. The grouped build still trailed `gm397` by 0.52%. The 512 control used neither grouped grid. See [dense groups](throughput.md#what-accounts-for-the-gains).
- **0018 and 0026.** Adding dense K/V to `m382` on GLM improved prefill 5.56% at microbatch 4096 and 4.52% at 512. The whole-tile schedule ran only at 4096. See [the combined rates and dispatch checks](throughput.md#other-workloads-in-the-same-queue).

## Dense prefill

See [dense products](dense-trials.md), [paired Q4_0](q4-projections.md), [MMQ](mmq-trials.md) and [the Gemma combinations](custom-trials.md). E is Qwen3-8B Q4_0, M is Gemma 4 26B MXFP4_MOE and W is Qwen4-35B-A3B Q8_0. Ada is RTX 4080 SUPER. The T control or `tb139` means the `3faaf76b9` baseline. The later `g344` build represents the current text inference path at `00e73671a`. Ratios refer to throughput unless labeled otherwise.

| ID | Operation | llmp source or origin | Evidence and limits |
| --- | --- | --- | --- |
| `d8` | Q8_0 asynchronous loads and one-wave Stream-K | `q4k_q80_int8_mma.cu` | RTX Q pp 1.0545x vs `f2d44588c`. The broader GB10 version missed quality. Replaces some direct packing opportunities. On [Gemma 4 31B Q8_0](execution-rules.md#which-tiles-run-together) the async tile and selection over direct packing gained 10.01% at 4096 on GB10 before grouping. |
| `d8wide` | Group whole Q8_0 tiles | `q4k_q80_int8_mma.cu` | GB10 M wide pp +2.79% with `d155/tb139` includes other changes. The corrected 0014 variant gave +0.74% with `gw425/gu425`. On [GB10 Gemma 4 31B Q8_0](server-costs.md#testing-the-largest-gaps), grouping eight column tiles saved 493 ms to first token with `gg528/gt528` at 4096 rows. The wave check alone saved 8 ms. At the same microbatch, direct packing and the grouped product together gained 32.92% prefill on the current fork. The [increment over direct packing](throughput.md#what-accounts-for-the-gains) was 24.12%. A [separate comparison](execution-rules.md#which-tiles-run-together) isolates +12.65% for ordinary grouping after the async tile. Applying the same rule to fused gate/up gained a further 3.02% on the smaller build and 2.73% on the full build. |
| `d40` | Plain Q4_0 and Q4_1 products | `q4k_q80_int8_mma.cu` | RTX E Q4_0 down op T512 0.923x vs `f2d44588c`. [Ada Q4_1](dense-trials.md#integer-matrix-products) at K=M=2048 gave 1.221x at T512 and 1.032x at T1024 in single untraced samples. The broad Ada trial missed quality. |
| `d40pair` | Paired gate and up projections | `mul_mat_q.cu` | RTX E pp +5.82% with `qp198/tb139`. Includes the writer below. No independent credit. |
| `d40raw` | Paired Q4_0 with packed output | `q4k_q80_int8_mma.cu` | RTX E pp4096 +6.00% with `qt329/r285`. Held. D-026 only covers one same-request loss. The [matched widths](q4-projections.md#matching-the-ordinary-tile-width) in `qg359` still lost speed in C4 server decode, fixed C1 and C2 decode and the first request at 256 after 257. |
| `d40down` | Down projection after packed output | `q4k_q80_int8_mma.cu` | Ada E pp 0.961x with `qd124/qra116`. NLL +0.001952 fails. |
| `d4k` | Plain Q4_K products | `q4k_q80_int8_mma.cu` | RTX G down op T512 0.791x vs `f2d44588c`. GB10 changed in the opposite direction. |
| `d4kpair` | Paired Q4_K and a small tile | `q4k_q80_int8_mma.cu` | RTX three-shape op geometric mean 1.013x with `kp187/tb139`. Only one interval cleared parity. On [GB10 Gemma 4 31B Q4_K_XL](server-costs.md#testing-the-largest-gaps) at microbatch 512 the paired kernel with direct packing saved 139 ms to first token with `fq527/dx497`. Do not credit packing again. |
| `d5` | Plain Q5_0 and Q5_1 products | `q4k_q80_int8_mma.cu` | [Ada K=M=2048](dense-trials.md#integer-matrix-products) vs `f2d44588c` at T512 gave 0.924x for Q5_0 and 1.038x for Q5_1. At T1024 they gave 0.775x and 0.875x. Single untraced samples. Gemma 4 MoE Q5_1 at K704 misses the alignment guard. |
| `d5k` | Q5_K and Q6_K products | `q5k_q6k_int8_mma.cu` | Ada G Q6_K down op T512 0.607x with `q6290/tb139`. On GB10 Qwen3.8 the ordinary Q6_K change at 4096 lost 0.16% to 0.24% across three combinations. Of the [51.7 ms Q6_K difference](server-costs.md#where-the-time-went) from llmp in the initial build, 30.33 ms came from output projections with 6144 inputs. No isolated timing for these alone or for Q5_K. |
| `d2k` | Dense Q2_K | `q2k_q3k_int8_mma.cu` | Ada Mistral down op T512 1.110x with `q2290/tb139`. Gemma T1024 lost. |
| `d3k` | Long Q3_K | `q2k_q3k_int8_mma.cu` | Ada K2048 T4096 op 0.750x vs `f2d44588c`. Single sample without a trace. |
| `di4` | Long IQ4_XS and IQ4_NL | `iq4_int8_mma.cu` | RTX IQ4_XS K2304 M1024 T4096 0.696x with `xp290/r285`. T4095 control 0.998x. No model gain inferred. |
| `dextra` | Other integer gate and up pairs | `q4k_q80_int8_mma.cu` | GB10 repacked Gemma fixture pp +6.43% with `xe187/tb139`. RTX microbatch 128 NLL +0.00176 fails. |
| `dplanes` | Batched matrix planes | `q4k_q80_int8_mma.cu` | Ada Kimi V op T256, 32 planes, 1.346x with `xp290/tb139`. Interval 0.928 to 1.953x is inconclusive. |
| `dshare` | Share transposed activation packing | `mul_mat_q.cu` | GB10 M wide pp +1.08% with `sm265/tb274`. On GB10 Gemma 4 31B Q4_K_XL, `sh553` eliminated 528 packing calls in a 4096-token request and gained 0.90% prefill over `gv535` in a [fixed-batch comparison](execution-rules.md#one-rule-across-graphs). Retaining one packed input for another product on GB10 B gained 0.42% on DeepSeek, 0.36% on Qwen3.8 and 0.87% on Qwen4. |
| `dwrite` | GLU writes packed Q8_1 | `mul_mat_q.cu` | GB10 Q pp4096 +8.33% with `dn251/tb139`. See 0029. Competes with d8 and d40raw. |
| `dpack` | GLU during down input packing | `mul_mat_q.cu` | GB10 E pp4096 +4.41% with `dp251/tb139`. Alternative to dwrite. Native FP4 can bypass it. |
| `dadd` | Residual at final MMQ write | `mul_mat_q.cu` | RTX E pp +1.60% with `qpr198/qp198`. Different path from the GB10 Q residual on dwrite, which lost 1.85%. |

## Routed products

See [expert trials](custom-trials.md) and [grouping and occupancy](mmq-trials.md). `s25b` is the historical 0025 control. `tb274` adds graph-copy bookkeeping to `tb139`. A routing map, packed inputs, products and reductions can all share work.

| ID | Operation | llmp source or origin | Evidence and limits |
| --- | --- | --- | --- |
| `r8` | Q8_0 expert chain | `q4k_q80_int8_mma.cu` | GB10 W wide pp +11.64%, tg -0.10% with `e347/g344`. Includes the repeated-ID fix. No shared-expert launch. Adding revised hyperconnections gives one +33.18% pp combination. |
| `rwidth` | Width and skew of expert lists | `mul_mat_q.cu` | GB10 DS IQ2_XXS J64 op T2049 and T2730 0.939x and 0.934x vs B. RTX trends differ. Related to 0021. On the full GB10 DeepSeek screen, changing the IQ2 gate launch bound while keeping J64 gave +2.28% at 8192 tokens (`ib536/ic524`). |
| `r4k` | Q4_K pair and compact down | `mul_mat_q.cu` | RTX GLM slice pp -5.73% with `lc164/tb139`. Traced 28 Q4_K calls. No separate Q6_K result. |
| `rlow` | Separate IQ2 and IQ3 pairs | `mul_mat_q_glu.cu` | GB10 Qwen3.8 Flash Next IQ3_XXS pp512 1161.07 to 1229.40 with `g355/g344`. The trace shows 47 IQ2_S pairs and one IQ3_S pair. Combined effect only. |
| `riq4down` | Wide routed IQ4_NL down after IQ2_S or IQ3_S up | `mul_mat_q_glu.cu`, `iq4_int8_mma.cu` | GB10 Qwen3.8 Flash Next IQ3_XXS pp4096 at microbatch 4096. With J64 gate/up and D4 packing, `iw486` raised `ij434` from 1408.82 to 1557.11 tok/s (+10.53%). Both traces show 47 pairs and 47 J128 down launches. This comparison includes packing. On the current fork with small tiles already present, the wide pair alone gained 5.25% with `uf495/g355`. The down change added 5.03% with `wf495/uf495`. Together with the small tiles they gained 10.51% over `g344`. |
| `rmerged` | Merged IQ and Q4_K pairs | `mul_mat_q.cu` | RTX Inkling slice pp +1.04% with `lc164/tb139` and -0.05% vs U. Selection unverified. |
| `riqprep` | Share IQ2_XXS routing map and pack | `mul_mat_q.cu` | RTX T512 op 1.006 to 1.012x with `im112/s25b`. Included in riqpair. Count [router ID tensors and maps per layer](execution-rules.md#which-rows-reach-the-experts) before estimating reuse. |
| `riqpair` | IQ2_XXS pair and clamped SwiGLU | `mul_mat_q_glu.cu` | GB10 DeepSeek V4 Flash, 8192 tokens. `di465` +6.71% prefill alone, `dk465` +7.60% when applied last, +14.81% combined. Includes preparation. On the [wider GB10 route](server-costs.md#testing-the-largest-gaps), splitting the pair into a gate and a packed up product saved another 562 ms to first token over `ws523`. This comparison keeps the wider tiles and sparse attention in both builds. RTX T512 op 1.046 to 1.070x with `if112/s25b`. |
| `riqdown` | Pack SwiGLU for Q2_K down | `mul_mat_q_glu.cu` | GB10 T4096 op 1.023x with `rdi28/iq2glu`. Interval includes parity. |
| `rrelu` | Squared ReLU to packed output | `mul_mat_q_glu.cu` | RTX IQ2 T512 op 1.153 to 1.278x with `ir112/s25b`. Four patterns, no Bolt end-to-end rate. |
| `r2` | Compact Q2_K down | `mul_mat_q2_d2r.cu` | GB10 op 1.647x at T4096 and 1.000x at T512 with `ds28-64/s25b`. Most recorded DS calls used T512. |
| `rbf` | BF16 down before reduction | `mul_mat_q.cu`, `src/planner/fusions.cc` | RTX Inkling slice pp +0.64% with `lb164/lc164`. NLL +0.009133 fails. GB10 Qwen4 `e456` gained 5.87% over `w420` at 4096. Disabling BF16 down in llmp cost 51.79 ms. Overlaps `hc-bf16`. On GB10 A Qwen3.8 at 4096, `nq540/nj510` gained 3.06% prefill with -0.09% decode. That screen did not measure NLL. |
| `rgroup` | Route count, scan and assignment | `src/kernels/decode/grouped_route.cu` | RTX Q8_0 op T2048 and up 1.148 to 1.395x with `r173/tb139`. No separate PDL or descriptor reuse gain. |
| `rroute` | Router top-k and selected IDs | `mqa_fast.cu` | Ada top-k op T512 and T4092 1.015 to 1.146x with `rd29-route-pick/s25b`. Known IDs form a separate case. |
| `rreduce` | Fold expert scale lookup into reduction | `weighted_reduce.cu` | GB10 M wide pp +9.89%, tg +0.13% with `sf314/gf314`. Increment over the packed predecessor only. |
| `rjoin` | Join route reduction and shared branch | `llmp_fused.cu` | RTX W slice pp -0.05% with `hp232/hc232`. Overlaps hyperconnection input preparation. On full GB10 Qwen3.8 Flash Next with wide experts at 4096, the join added 1.58% over `ip489` and 1.79% over `nip502` with a BF16 residual. |
| `rbranches` | Run shared and routed expert work on separate CUDA streams | `src/components/moe.cc`, `src/runtime/llm_policy.cc`, `src/planner/lanes.cc` | [Ada Qwen4 35B IQ3_XXS](server-costs.md#first-and-last-output-on-large-iq-models) at 1024 / 256, llmp overlapped 115 ms of GPU activity during decode. The combined fork had no cross-stream overlap. This is a budget, with no independent throughput credit. |
| `rmx` | Native MXFP4 expert pipeline | `mxfp4_mxfp8_mma.cu` | GB10 M wide pp +7.01%, tg -0.11% with `nf314/tb274`. RTX fallback. Replaces grouped gate and up products. |
| `rmxpack` | MXFP4 GEGLU to Q5_1 input | `mul_mat_q_glu.cu` | GB10 M wide pp +6.26%, tg -0.18% with `gf314/nf314`. Depends on rmx. |
| `r51` | Grouped Q5_1 down | `mul_mat_q.cu` | GB10 M wide pp +8.98% with `fu265/fg265`. Native gate and up retained. Distinguish from x-groups. |
| `x-groups` | Group whole expert tiles | Patch 0016 | GB10 M pp +12.02% wide with `g301/tb274`. At microbatch 512 the +0.01% difference is a fallback control. See 0016. |

## Vector products and low-bit weights

See [decode coverage](decode-coverage.md), [constant weight prefetch](mmvq-pdl.md), [FP4 activation trials](fp4-activations.md), [NVFP4 weights](nvfp4-weights.md) and [ternary weights](ternary.md). Pairs sharing a vector or a pack compete with each other. Report each C separately. A changed weight representation or a large isolated dot-product gain does not predict a whole decoder gain.

| ID | Operation | llmp source or origin | Evidence and limits |
| --- | --- | --- | --- |
| `v40` | Grouped Q4_0 vectors and GLU | `vecq.cu` | RTX E C4 tg 0.993x with `vz180/vb180`. The donor's four-warp variant still lacks an isolated timing. |
| `v4k` | K-quant vector products | `vecq.cu` | Ada G C4 tg 766.38 to 833.18 with `ga210/tb139`. Includes GLU. GB10 lost there. GB10 Gemma 4 31B Q4_K_XL one-token gate and up MMA saved 77 ms per 4096/17 reply on `fq527` ([control](server-costs.md#testing-the-largest-gaps)). |
| `vwarp` | Independent warps and few-row dispatch | `mmvq_rows.cu` | RTX G fixed C4 tg 1.097x for two warps vs `f2d44588c`. GB10 lost. A separate dispatch variant failed quality. |
| `vsib` | Sibling product grids | `vecq.cu` | Ada G tg 0.984x with `sib42/f2d44588c`. Three products, no isolated mixed-type result. |
| `v16` | One pass for 9 to 16 columns | `vecq.cu` | Ada Q8_0 T16 op 14.32 to 83.85 us with `wb186/tb139`. Keep the older path. |
| `vprep` | Reuse packed inputs at small widths | `mul_mat_q.cu` | Ada Q fixed C5 tg 1.013x vs B. GB10 Q C2 and C4 traces show 84 of 197 candidate duplicate packs per step. Input identity needs checking. |
| `vglupack` | Pack GLU for the next vector product | `vecq.cu` | RTX E C4 tg +2.21% with `ju212/qpr198`. GB10 lost. Shares the down input with other GLU variants. |
| `vrouted` | Routed four-column products | `vecq.cu` | RTX M 15-op geometric mean 1.064x with `vr183/tb139`. On 4080 SUPER Qwen4 IQ3_XXS, adding [IQ3_S down products](server-costs.md#qwen4-on-a-16-gb-rtx-4080-super) raised fixed decode 3.80% at depth 4096. Prefill fell 1.78% in the same comparison. Separate the tail and repeated-ID failures below. |
| `vpref` | Long Q2_K and IQ dot-product prefetch | `vecq.cu` | RTX nine long ops 0.936 to 0.988x with `vp183/tb139`. This isolates the hints from vrouted. |
| `vpdl` | Prefetch immutable dense weights | `mul_mat_q.cu` | Landed 0009. GB10 G tg1024 +5.95% vs U. RTX fallback. |
| `vside` | Prefetch on a side stream | `l2_prefetch.cu` | GB10 Q fixed C2 tg 0.971x vs `f2d44588c`. No separate PDL benefit established. |
| `vi16` | I16 preparation and products | `src/kernels/decode/i16_products.cu` | GB10 Q fixed C4 tg 0.984x vs `f2d44588c`. Includes scheduling and preparation. In [one-row plans](execution-rules.md#what-a-vector-match-can-hide), the reference changes arithmetic before dispatch. On Qwen4, [weight splitting](execution-rules.md#different-work-from-the-same-gguf) also changes the number of consumers. |
| `v8` | Q8_0 direct F32 dots | `src/kernels/decode/decode_q8_0.cu` | RTX 19-op geometric mean 1.369x with `vq165/tb139`. Two losses. Check changed arithmetic on a model. |
| `v1` | Q1_0 and Q2_0 transposed Q8 | `src/kernels/decode/decode_iq1.cu` | Ada Bonsai Q1_0 T4 op 1.449x vs `f2d44588c`. Q2_0 depends on shape and representation. |
| `v1pipe` | Q1_0 BF16 MMA prefill | `src/kernels/decode/decode_iq1_pipe.cu` | RTX Bonsai T512 op 0.531x vs `f2d44588c`. No model quality result. |
| `viq1` | IQ1_M direct F32 reads | `src/kernels/decode/templates.cuh` | Ada Mistral 7B tg 250.10 to 192.99 with `ip224/tb139`. No speed case. |
| `vtq` | TQ1_0 and TQ2_0 GPU placement | `src/kernels/decode/templates.cuh` | Landed. GB10 TriLM TQ1_0 fixed C1 tg at depth 64 was 12.50x U. Includes avoiding CPU fallback. |
| `vfloat` | Floating-point matrix-vector products | `mmvq_rows.cu` | RTX W BF16 K256 M8192 T1 op 1.913x vs `f2d44588c`. Longer rows lost. F16 arithmetic changes. |
| `vfsib` | Floating-point sibling projections | `mmvq_rows.cu` | DS and W eligible pairs occupied at most 1.97% and 0.66% of archived GPU kernel time. Scheduling would have to change. No measured pair gain. |
| `vsmall` | Small F32 products and router | `mul_mat_cublas.cu` | Ada K16384 M24 T1024 op 54.72 to 210.08 us with `sm186/tb139`. No router attribution. |
| `vweights` | Q8_1, Q8_K and F8_E4M3 weights | `mul_mat_cublas.cu` | Excluded. No reachable weight product for the first two and no matching donor for F8_E4M3. |
| `mx8` | Dense MXFP4 with MXFP8 inputs | `mxfp4_mxfp8_mma.cu` | GB10 GPT-OSS pp +1.07% with `mx190/tb139`. No activation or model quality credit. See 0015. |
| `nvscale` | Fold scalar NVFP4 scales | `src/kernels/decode/sm86_kernels.cu` | Landed. RTX Llama 3.1 8B fixed C4 tg1024 +19.09% vs U. |
| `nvsmall` | NVFP4 small products and vector GLU | `src/kernels/decode/sm86_kernels.cu` | RTX Llama fixed C4 tg512 +15.32% vs U includes scales. The separate small-M MMA trial lost. No extra 15% credit. |
| `nvdense` | Stage packed NVFP4 inputs | `src/kernels/decode/decode_nvfp4.cu` | RTX Llama pp +4.15% with `nv238/tb139`. Native W4A8 did not run. Overlaps x-nvtile. |
| `nvmoe` | Native NVFP4 experts | `nvfp4_grouped_mma.cu` | GB10 Gemma MoE slice pp +6.56% with `nf190/tb139` including GEGLU. RTX fallback. Degenerate slice perplexity. |
| `x-nvtile` | Four-lane NVFP4 tile loads | Local adaptation | RTX Llama pp +6.23% with `fp169/tb139`. Local alternative. Later fallback losses unresolved. |
| `x-tqmma` | Ternary tensor-core prefill | `src/kernels/decode/decode_iq1.cu` | RTX TriLM TQ1_0 pp +13.60% with `tr230/tn230`. Decode and GB10 TQ2 losses. Distinct from landed vtq. |
| `x-tail` | MMVQ partial row guard | Upstream defect | Inherited. GB10 35/52 to 52/52 with `tw208/tb139`. RTX 52-op geometric mean 0.997x for the row guard. Dense IQ2_S activation rounding is separate. |
| `x-fewdup` | Repeated IDs in few-row experts | Upstream defect | Inherited. Ada 10/29 failures on U to 0/29 with `df377`. At nine tokens and 28 experts speed fell 2.35% vs `dc377`. Bundled in r8. |

## Attention and cache

See [attention screens](attention-trials.md), [KV writes](cache-stores.md), [vector masks](vector-attention.md) and [Q4_0 reads](q4-attention.md). MLA is multi-head latent attention. Changes to key selection, masking, tile order and reductions can remove the same work.

| ID | Operation | llmp source or origin | Evidence and limits |
| --- | --- | --- | --- |
| `a2` | FlashAttention-2 mask classification | `fa2_prefill.cu` | Local hidden-tail clipping on existing grouped ggml attention, RTX E pp4096 +0.71% at C1 with `gt181/gd181`. The separate [native FA2 trial](architecture-trials.md) failed NLL on Q (+0.00298 at 8192) and G. |
| `awhole` | Ordered causal tiles | `fattn_mma_common.cu` | RTX G wide pp4096 24551.74 to 26355.43, tg 236.58 to 236.20 with `o347/g344`. GLM uses the separate 0026 schedule. |
| `agroup` | Group F16 query heads | `fattn_owner_common.cu` | RTX E C1 pp4096 +0.69% with `gd181/tb139`. Launch grouping only. |
| `aother` | Narrow heads and D192 | `fattn_mma.cu` | GB10 widened D192 fixture pp1024 1.359x vs U with FA off for the configuration with vector decode. Both configurations used MMA prefill and included preliminary prefetch. No native caller in 92 records. See 0008. |
| `aowner` | Request partition and fixup | `fattn_owner.cu` | G C4 attention time per step 690 to 694 us on RTX and 1260 to 1256 us on GB10 with `kv215/tb139`. Single profiles. |
| `amla` | Split MLA decode and latent preparation | `fattn_mla_decode.cu` | Ada GLM slice wide pp 1.239x with `m372/b372` from the prefill schedule. No decode credit from this comparison. See 0018 and 0026. |
| `amla-expand` | Expand latent keys and values during prefill | `src/components/mla.cc` | [GB10 GLM at 4096 rows](server-costs.md#testing-the-largest-gaps) lost 363 ms to first token to llmp on `mdsg413`. Expansion with ordinary attention made it slower. With native FA2, `gf526` reached 4310.5 vs 4186.5 prompt t/s in llmp. The [Ada slice](architecture-trials.md#absorbed-mla) raised NLL by +0.0027914. The expanded and absorbed schedules compete for the same attention work. |
| `asparse` | Selected keys and query index | `mqa_sparse.cu` | GB10 DS pp8192 +1.18% with 0031 vs T. Held on RTX control. The separate 64-head variant failed NLL. See 0003 and 0019. |
| `amqa` | Read aliased K and V once | `fattn_owner_common.cu` | GB10 DS pp8192 had 688 eligible calls and 1717 ms of dense attention. [Paired trials](throughput.md#what-accounts-for-the-gains) gave +0.84% alone (`kv410/kb410`) and -1.89% on `dx399`. Sparse attention competes for the same work. |
| `aout` | Compressed output and rotary transform | `outa.cu` | RTX DS op K4096 M1024 N2048 fell from 2100.65 to 1727.42 us. Exact. N2 to N8 fell back. |
| `aqsa` | Four-query gather and pool bounds | `qsa_sparse.cu` | GB10 W pp8192 1.0048x and tg 1.0001x for compact bounds vs B. Ada broad gather lost. |
| `akv` | Quantized key and value reads | `fattn_vec_quant.cu` | Ada E Q8 KV fixed tg4096 0.996x, 1.037x and 1.086x at C1, C2 and C4 for one stage vs B. No F8 attribution. |
| `akvstore` | Warp KV stores | `kv_quant_store.cu` | Landed. GB10 Q Q8 KV tg4096 +0.53%, fixed C4 +1.45% vs the preceding fork. |
| `akvgroup` | Grouped key and value writes | `set_rows_group.cu` | RTX Q C4 tg4096 681.26 to 685.36 Q8 KV and 635.70 to 643.95 F16 KV with `kq279` and `kf279` vs `kc279`. Rotation separates RoPE and quantized stores. |
| `x-mask25` | Skip fully masked vector keys | Patch 0025 | Landed 0025. GB10 G Q8 KV full SWA tg8192 +8.82% vs U. |
| `x-query24` | Keep F32 queries for Q4_0 keys | Patch 0024 | Landed alternative to 0024. GB10 Q Q4 KV tg8192 +1.04% vs the preceding fork. |
| `decoder-mask` | Cached causal mask construction | `llmp_ops.cu` | CPU probe at 4096 rows 17.78 to 1.71 ms with contiguous spans. Exact on 20 shapes. A host shortcut gave +2.11% pp on top of `gm397` on GB10 M wide. The donor device producer and mask-free consumers remain distinct. |

## Recurrent layers and model-specific work

See [recurrent prefill](recurrent-prefill.md), [architecture trials](architecture-trials.md) and [custom trials](custom-trials.md). GDN is Gated DeltaNet. HC is the hyperconnection between blocks. The Inkling slice uses an older GGUF. Keep it separate from Inkling 2 Mini on full weights.

| ID | Operation | llmp source or origin | Evidence and limits |
| --- | --- | --- | --- |
| `hc` | Qwen4 HC projections and input preparation | `hc_norm.cu` | GB10 W wide pp +16.98%, tg -0.34% with `h347/g344`. Includes tiled projections, D4 and joined input preparation. The revised HC stack adds 19.30% pp to `e347`. The separate Qwen3.8 inject matrices exclude this merged projection. |
| `hc-bf16` | Compact four internal HC residual streams | `src/planner/fusions.cc`, `lower.cc` | [Disabling this pattern](server-costs.md#qwen-prefill-precision) in llmp cost 58.82 ms on GB10 W wide. Together with `rbf` the measured cost was 108.35 ms. On the fork `r456` gained 8.68% over `w420`. Both changes together gained 14.40% with `c456`. The trial rounds before local RMS. On GB10 Qwen3.8 Flash Next, `nip502/ip489` added 2.34% prefill before the joined reduction. |
| `hcs` | Sinkhorn and residual update | `sinkhorn.cu` | Ada DS four layers pp4096 1.00190x for combine and 1.01117x for pre-norm vs B. Both intervals include 1. Two RTX post variants failed NLL. On full GB10 DeepSeek at 8192, the joined post and pre sequence added 2.92% prefill over `ic524` and 2.27% after the IQ2 launch and output layout changes (`go538/io536`). |
| `gconv` | Write convolution history directly | `llmp_fused.cu` | GB10 W wide pp +4.14% with `cv287/tb139`. History writes overlap the landed GDN work. Do not credit both. |
| `gchunk` | Fuse GDN prefill in 16-token chunks | `gdn_chunked.cu` | Landed. GB10 Qwen3.5-4B Q8_0 wide pp4096 +21.74% vs previous, tg -0.002%. One sequence. Includes the convolution, gate and normalization. |
| `gstep` | GDN decode and gate pairs | `llmp_fused.cu` | Multiple sequences already run together. RTX Qwen3.5-4B Q8_0 fixed C2 tg512 +0.74% with `gp294/r285` missed its target. The separate commit of accepted speculative rows does no work in the no-draft comparison. On GB10 Qwen4, switching llmp to F32 state added [6.67 ms over 32 outputs](server-costs.md#qwen-prefill-precision). The [recurrent update](execution-rules.md#what-overlaps-during-decode) had little overlap with other kernels. |
| `kda` | Kimi decay and chunk solve | `kda.cu` | Ada four-layer Kimi Linear pp1024 0.936x and 0.950x vs B. NLL +0.00264. A fast F32 operator at T512 did not carry to C2 at T1. |
| `ssm` | Mamba-2 scan and convolution | `ssm_chunked.cu` | Ada Nano width 80 F32 scan vs B 1.049x at T1 C1, 1.221x at T128. GB10 BF16 long scan NLL +0.00213 fails. Width 80 excludes the multiple-of-64 fusion. |
| `short` | LFM gated short convolution | `llmp_ops.cu` | Ada T512 C1 op 45.70 to 21.87 us vs B, one sample. GB10 full LFM2.5 failed at microbatch 1, NLL +0.00236. |
| `ple` | Per-layer embeddings and convolution | `llmp_ops.cu` | GB10 W IQ4_NL lookup vs B pp4096 1.000x, tg 1.001x. Selection uncertain. The BF16 convolution failed NLL at microbatch 1. |
| `inkgate` | Inkling dual output gate | `llmp_ops.cu` | RTX slice pp1024 2822 to 2930 with `x-i112/s25b`. Rank 64. A BF16 gate needs a separate check. |
| `inkbias` | Factored relative bias | `biased_attn.cu` | RTX slice pp1024 2930 to 2978 with `x-ib113/x-i112`. At T512 and 8192 keys a control lost 4.4%. |
| `inkconv` | Four-tap convolution | `llmp_ops.cu` | RTX slice pp1024 2930 to 3076 with `x-ic113/x-i112`. With gate and bias the gain was 11.35% vs U. Reuse controls inconclusive. |
| `ink-mix` | Block mixing | `src/components/block_residuals.cc` | The final normalization used 0.16% of prefill and 0.69% of decode kernel time on the historical Inkling trace. A grouped trial failed quality. Isolate the single-query normalization. |
| `biased-attn` | Biased attention and grouped decode | `biased_attn.cu` | The fork already computes online softmax with bias. The historical Inkling decode attention budget is 4.56% of GPU kernel time. Grouped decode has no separate model rate. |

## Normalization, gates and correctness

See [dispatch trials](dispatch-trials.md), [broadcasts](mixed-broadcast.md) and [empty softmax rows](empty-softmax.md). Keep arithmetic fixes separate from optimizations that happen to touch the same kernels.

| ID | Operation | llmp source or origin | Evidence and limits |
| --- | --- | --- | --- |
| `norm` | Weighted and residual RMS normalization | `llmp_fused.cu` | GB10 G fixed tg4096 vs B 1.014x, 1.014x and 1.013x at C1, C2 and C4 with F32 FMA. Other rounding variants failed NLL. |
| `normpack` | Fold residual add into RMSNorm and vector packing | `norm_fused.cu` | RTX E fixed tg4096 +0.02%, +1.46% and +2.06% at C1, C2 and C4 with `an278/r285`. Existing fusion already shares quantization. |
| `normpost` | Post-normalization and branch scale | `llmp_fused.cu` | GB10 M wide pp +2.43% with `p156/tb139`. Included in `gm397`. Scale alone unmeasured. |
| `qnorm` | Query normalization and rotation | `qhead.cu` | Ada DS four layers pp4096 1.007x vs B, NLL +0.00206 vs U fails. Query storage precision is separate. |
| `gates` | Output gates, GeGLU and bias | `llmp_fused.cu` | GB10 W wide pp +1.83% with `gt287/tb139`, overlaps `gchunk`. Separate GB10 G GeGLU pp +0.18% vs B. |
| `x-softmax` | Fully masked softmax | Patch 0006 | Landed 0006. GB10 and RTX 248/248 cases. The earlier build failed seven new cases. See the cost on controls in the study. |
| `x-mixed` | Mixed F32 and F16 broadcast | Patch 0012 | Landed 0012. GB10 and RTX 638/638 cases including 13 mixed cases. The previous build could not run these inputs. |

## Encoders, projectors and speech

See [encoder masks](encoder-masks.md), [Gemma audio](gemma-audio.md) and [architecture trials](architecture-trials.md). Use calls or utterances per second on the named fixture. These do not add to a text throughput target.

| ID | Operation | llmp source or origin | Evidence and limits |
| --- | --- | --- | --- |
| `encmask` | Visible ranges for packed documents | `stateless_attn.cu` | Landed. EmbeddingGemma2 BF16 two 2048-token documents, calls/s +27.60% GB10 and +48.28% RTX vs previous. The host still writes a dense mask. |
| `encskip` | Skip invisible attention tiles | `stateless_attn.cu` | EmbeddingGemma2 BF16 32 documents of 28 tokens, calls/s +4.78% RTX and +7.08% Ada with `r334/o334`. Increment over ordered tiles. Neither path removes the mask. |
| `casts` | Permuted casts and projector copies | `ops.cu` | RTX G and EmbeddingGemma2 BF16, 153 projected rows, calls/s 1.023x in each case vs B. The 32 casts per image were exact. Other projector fusions are separate. |
| `audio` | Gemma 4 audio windows and masks | `attention_f32.cu` | Window views and masked softmax landed. Garden plus forecast, two segments, calls/s +4.65% GB10 and +4.54% RTX vs previous. No attribution to the donor F32 attention or QKV rotation. |
| `speech` | Kokoro and Qwen3-TTS convolution | `media_ops.cu` | GB10 Kokoro Garden `trt270/trc270` reported total median 1.45 to 1.03 s, 0.690 to 0.971 utterances/s. Process wall 2.059 to 1.641 s. All 48 timed WAV hashes matched. Qwen3-TTS `dw270` failed waveform equality. The retry did not show a material gain. |

## Dispatch and scheduling

See [graph reuse](graph-reuse.md), [dispatch](dispatch-trials.md) and [scheduling](scheduling.md). Use ordinary completed requests first (D-025). Slot placement can change the batch and the result.

| ID | Operation | llmp source or origin | Evidence and limits |
| --- | --- | --- | --- |
| `graph` | Reuse graphs across shapes | `executor.cc` | GB10 Q 4096/65 pp 1.004x and tg 1.001x for three arenas vs `f2d44588c`. Both intervals include 1. |
| `bands` | Prompt chunk size and row bands | `src/runtime/model_settings.cc` | GB10 W pp4096 1697 to 2408 when batch/microbatch changed from 2048/512 to 4096/4096. G lost 31.3%. This changes the workload settings. No new policy gain measured. |
| `autotune` | Startup shape probes | `src/runtime/kernel_autotune.cc` | No switches among four archived comparisons inside llmp's probe limits. Larger apparent gains were outside the weight budget or the sampled rows. Check on new workloads before crediting tuning. |
| `sample` | Argmax and split sampling | `llmp_ops.cu` | GB10 Q and G tg4096 1.003x and 1.005x vs B with backend argmax. The wide operator win did not hold on short rows. Ada G split top-k pp 0.979x. |
| `checkpoint` | State save boundaries and staging | `src/runtime/llm_prompt.cc`, `src/engine/checkpoint_file.cc` | Turning off fork checkpoints saved 42.28 ms on GB10 W wide and 412 ms on 3080 Ti Gemma 4 31B IQ2_XXS. A [timing probe](server-costs.md#preparing-the-buffer-earlier) kept saves. The [between-turn screens](server-costs.md#checkpoint-work-between-turns) include early arrivals and concurrent chats. Do not count disabling saves as a gain. |
| `finalrows` | Stop after the final state write on chunks with no outputs and select only needed rows for the last layer | `src/components/step.cc`, `src/engine/component_source.cc` | [DeepSeek V4 Flash, GB10](server-costs.md#testing-the-largest-gaps) at 8192/512. `dk465` ran 688 long attention calls and llmp ran 673. `ic524` still computes attention but selects the requested rows before the last feed-forward layer. This saved 206 ms to first token over `id524`. Two traces showed 672 wide expert pairs in `ic524`. No additional attention saving is attributed to this trial. |
| `relay` | Greedy token handoff and early graph launch | `src/engine/step_transaction.cc`, `src/runtime/service_cohort.cc` | [GB10 Gemma 4 26B](server-costs.md#greedy-decode-without-drafting) ran 32 relays in 32 steps without drafting. Different queue delays and stop handling prevent assigning a speedup to relay alone. Overlaps `graph` and `sample`. |
| `x-sched` | Prompt ordering and separate decode waves | `src/scheduler/cohort_schedule.cc` | GB10 Q equal C4, 12 blocks with fixed slots. Mean send-to-last-token time 2484 to 2392 ms with `sw262/sn273`. Only 45/96 outputs matched. Longest gap increased. Ordering alone lost on equal C4. Prompt joining already exists. |

## Which effects overlap?

Splitting a route into smaller tests does not create more gain. These boundaries matter when choosing the next quick comparison.

- **DeepSeek V4 Flash.** In the archived GB10 trace on B at 8192 tokens with a 512-token microbatch, the dense attention kernels with shapes eligible for K/V reuse occupied 1717 ms. The compressor and its input preparation are separate. `mqa_fast.cu` and `mqa_sparse.cu` cover compression, scoring and selection. Compression and layout took 90 ms, repeated compressor input casts 43 ms and the extra indexer input cast 21 ms. The original caller still needs checking before crediting shared F16 conversion. Keep the benchmark-only token-tile HCA mirror out.
- **HC and query precision.** A DS post-HC, RMS and cast chain took 1179 ms in that trace. Query RMS plus forward rotation took 435 ms. `hc_norm.cu` and `qhead.cu` can change how the two paths feed other consumers. Separate `dh399` (HC) and `dq399` (F16 queries) from their combination. The latter changes stored precision. Neither is the Qwen4 tiled HC projection or an independent benefit for every downstream attention kernel.
- **Attention inputs and masks.** The `lower.cc` and `fa2_prefill.cu` choices to omit a causal mask and retain half inputs and outputs require compatible consumers. A faster host fill gives no evidence for removing the mask. The direct segment bounds in `stateless_attn.cu` are still distinct from packed range fill and tile skipping.
- **Inkling.** `llmp_ops.cu` has L2 clipping and short convolution K/V preparation as well as the gate, bias and convolution work. The slice rates do not isolate these preparation costs. Test the loop checkpoint with its own tensor types and layer count.
- **Independent sequences.** Measure multi-owner state updates in `ssm_chunked.cu`, `kda.cu` and `llmp_fused.cu` with multiple sequences. Distinguish those updates from `GdnOwnersCommitHistKernel` and `GdnOwnersCommitStepKernel`. The latter apply accepted rows after speculative verification in llmp's `src/components/gdn.cc` and `src/components/kda.cc`. Measure that work separately when testing prediction in phase 2.
- **Projectors and layout.** The paired projections and affine normalization in `lower.cc` and `llmp_fused.cu`, and the GELU epilogue in `mul_mat_cublas.cu`, need separate selection checks. The multi-axis rotary and transpose cases in `imrope_section.cuh` and `llmp_fused.cu` also lack isolated rates. Do not credit them from vector casts or the Gemma audio window result.
- **Execution policy.** `src/engine/component_source.cc` caches shape facts. `src/execution/fusion_ranks.cc` orders competing fusions. Both share the costs of the chosen graphs. There is no independent end-to-end gain established for either. Recheck one-row arithmetic for vector products, norm and rotation where the execution plan requires it (0027 and 0032).
- **Serving.** Prompt joining in `src/runtime/llm_prompt.cc` and `src/engine/wave_composer.cc` overlaps existing llama-server batching. Account for arrivals and partially filled batches in the scheduling comparison. A separate decode wave can shorten completion time while increasing gaps between tokens.
