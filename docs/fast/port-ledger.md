# Port ledger

One row per llmp item, with the baseline comparison and the outcome of the port (D-016). Blank result columns indicate pending work.

Check [how the paths are selected](execution-rules.md) and the [donor policy and rewrite index](planner-choices.md) before using a patch as evidence of coverage. Record the actual caller, competing matches and chosen implementation. Group affected models under the same decision.

Start with the [phase 1 inventory](phase-1-inventory.md) for impact, overlap and remaining evidence gaps. The [combined screens](throughput.md) track actual rates and remaining gains by workload. See [measured wins by patch](wins.md) for the upstream and incremental results.

**Inventory taken 2026-12-14.** Fork head `a10292098` (upstream `master`, build b13278). llmp head `3e68c222`, which pins llama.cpp b13046 (`90cbf22e`, 232 commits behind the fork head). Later rows record the llmp commit they were ported from (D-010).

**How to update.** Add the item at inventory time. Track its source, workload, incremental impact or evidence gap, overlapping work and [combined throughput](measurements.md#ranking-and-combined-throughput). Follow the [phase-wide ranking](plan.md#order-of-work-in-every-phase) before choosing a port. When a slice lands, record the fork commit (subject until its hash is available), the measured result with its host and the upstream PR if there is one. Retain skipped items with reasons. Log improvements over llmp under [Backport candidates](#backport-candidates-for-llmp), including the source, what changed, comparative evidence and what still needs checking in llmp.

Paths are relative to `~/src/llmp` unless they name a llama.cpp file.

### Shared CUDA foundations (Phase 1 big-win pass, Slice 1)

Adapted from llmp `3c1be7502` under MIT (D-006) as the shared foundation slice for the Phase 1 big-win merge pass; full model-level quality and throughput qualification run in the post-merge cleanup pass. Donor paths below are relative to `~/src/llmp`.

| Source | CUDA change |
| --- | --- |
| `src/kernels/ggml/{set_rows_group,kv_quant_store}.cu` | Pair independent cache writes in one launch. |
| `src/kernels/ggml/vecq.cu` | Group routed vector products by expert and prefetch their weights. |
| `src/kernels/ggml/{mmvq_rows,llmp_fused}.cu` | Stream single-column floating projections and reduce multiple columns together. |
| `src/kernels/ggml/{llmp_fused,topk_moe}.cu`, `src/kernels/ggml/recipe_entries.inc`, `src/components/moe.cc` | Apply a per-expert down scale in the weighted reduction. |
| Fork fixes to existing ggml code | Count duplicate expert slots in few-row MMQ and bound MMVQ output rows by the local row count. |

### Dense CUDA projections (Phase 1 big-win pass, Slice 2)

Adapted from llmp `3c1be7502` under MIT (D-006) on top of `602ee9765`. The fork trials below overlap. Combined throughput and model quality on GB10 remain unqualified.

| Source under `src/kernels/ggml/` | CUDA integration |
| --- | --- |
| `q4k_q80_int8_mma.cu`, `q4k_q80_int8_mma_common.cuh` | Dense Q8_0 and Q4_K async MMQ. Combine the grouped grid from `gh555` with byte-bounded tail loads from llmp and the layout used by `c456`. |
| `mul_mat_q_glu.cu`, `mul_mat_q.cu` | Pack a single-use GLU directly for the next dense down projection (`direct388`, `gem527`). Keep the ordinary output for other readers. |
| `norm_fused.cu`, `llmp_fused.cu` | Fuse residual ADD with RMS_NORM and MUL for MMVQ (`norm278`). Share a compatible MMQ activation pack across dense readers using the fork's conversion scratch (`sh553`). |
| `vecq.cu`, `mmvq_rows.cu` | Q4_K and Q5_K INT8 MMA decode including single-token gated products (`vgem535`). Launch sibling MMVQs with one activation conversion (`deccombo409`). |

### Routed experts, parallel post-norm and attention (Phase 1 big-win pass, Slice 3)

Adapted from llmp `3c1be7502` under MIT (D-006) on top of `baf9d7375`. Kernel paths are relative to `src/kernels/ggml/`. The fork trials overlap and the combined model quality and throughput still need qualification.

| Source | Integration |
| --- | --- |
| `third_party/patches/ggml/0016-llmp-mmq-expert-column-groups.patch` | Reuse the tiled MMQ kernel for expert column groups on whole-tile waves at J >= 64 (`groupclean301`, `gf526`). |
| `mxfp4_mxfp8_mma.cu`, `mul_mat_q.cu`, `q4k_q80_int8_mma_common.cuh` | Gather broadcast or per-slot activations for native MXFP4 products. Fuse merged GEGLU and reuse the expert map for compatible down projections (`mxfp4154`, `expert204`, `mg433`, `gf526`). DS4 is ggml's Q8_1 scale and sum layout. |
| `llmp_fused.cu`, `rms_norm_order.cuh`, `validate_ext.cc` | Fuse the two weighted norms, branch sum, post-norm, residual and scalar (`postnorm156`). |
| `fattn_owner_range.cuh`, `fattn_owner_kernel.cuh`, `stateless_attn.cu`, ggml patch `0026-llmp-fattn-whole-tiles-sync.patch` | Trim fully masked tile ends for F32 queries with F16 K/V and preserve stream-K order (`gh555` range path). Pipeline D=512 halves when shared memory permits. |
| Fork decoder mask implementation (`mask403`) | Fill F16 causal mask spans after verifying the cache holds a contiguous prefix for one sequence. |

### Native prefill and MLA (Phase 1 big-win pass, Slice 4)

Adapted from llmp `3c1be7502` on top of `31f6835e4`. Owner code is MIT on port (D-006). Kernel paths are relative to `src/kernels/ggml/`. Model quality and throughput still need qualification.

| Source | Integration |
| --- | --- |
| `fa2_prefill.h`, `fa2_prefill_kernels.cu` | Classify mask tiles and run native MMA prefill for measured head, GQA and device tiers (`fa2-study`, `gf526`). Preserve Tri Dao's BSD-3-Clause notice in [LICENSE-flash-attention](../../licenses/LICENSE-flash-attention). D512 GQA16 uses the range path when eligible, with multiple query tiles per KV head. |
| `fattn_mla_decode.cu`, `fattn_mma_mla.cu` | Split the latent F16 cache across blocks for single-row D576/V512 decode with 17 to 32 query heads and combine partial outputs (`mlasplit50`). |
| `lower.cc`, `llmp_ops.h`, ggml patch `0026-llmp-fattn-whole-tiles-sync.patch` | Recheck the ordered causal tail on graph reuse, scan complete mask tiles and keep the full KV extent for the last partial tile (`mlafit382`). |
| `src/components/mla.cc` | Reconstruct D256 prompt K/V from the F16 latent cache for eligible DeepSeek2 layers. Decode retains absorbed MLA (`mla-prefill`). |

### Server prompt checkpoint staging (Phase 1 big-win pass, Slice 5)

Fork implementation on top of `ad45a5586` from the `split496/host.c` and `overlap468/host.c` scheduling trials (`gap556_a`). No llmp code or third-party source copied. Capture target and draft state in up to two reusable GPU host buffers (2 GiB total), then copy into ordinary checkpoint storage during generation. Busy or unavailable buffers and oversized saves use the synchronous path. CUDA batch copies borrow existing host mappings. Combined throughput and quality remain unqualified.

### Qwen4 routed experts and HC mix (Phase 1 big-win pass, Slice 6)

Adapted llmp `3c1be7502` (`src/kernels/ggml/lower.cc`, `src/kernels/ggml/llmp_fused.cu`, `src/kernels/ggml/q4k_q80_int8_mma.cu` and `src/runtime/numerical_evidence.cc`) under D-006 via the `c456` trials (`joint347/expert`, `qwfit332`, `qtop420/wave`, `qsa-study/03-compact`, `carry456`). The owner's adaptation is MIT. Routed Q8_0 experts pack the GLU result for down directly. The HC mix folds four streams and can carry private expert and residual buffers in BF16 (rounding the residual streams to BF16 while keeping HC up products and pre-sigmoid gate logits in F32). QSA bounds each group's list by distinct pools and per-token tails. The later BF16 projection trials (`c478`) are excluded. Combined throughput and quality remain unqualified.

### Low-bit routed experts and dense Q6_K (Phase 1 big-win pass, Slice 7)

Adapted the owner's llmp `3c1be7502` kernels under MIT (D-006) from `src/kernels/ggml/{q5k_q6k_int8_mma.cu,iq4_int8_mma.cu,q4k_q80_int8_mma_common.cuh}` and the reconstructed `policy551` trials (`nq540` expert kernels and tile loaders, `go538` F32 write-back). The fork interleaves IQ2_XXS, IQ2_S, IQ3_XXS and IQ3_S gate and up rows in one MMQ tile. SwiGLU writes F32 or packs D4 Q8_1 directly for a private IQ4_NL down projection. Routed IQ4_NL supports F32 and BF16 results. Dense J=128 Q6_K uses two asynchronous stages and keeps fused products on the existing path; Slice 12 (`mmq-k-async.cuh`) supersedes it on IGPU (`dev.type == GGML_BACKEND_DEVICE_TYPE_IGPU`), while discrete GPUs retain this Slice 7 kernel. Combined throughput and model quality remain unqualified.

### Qwen3.8 Flash Next shared experts and HC post (Phase 1 big-win pass, Slice 8)

Adapted the owner's llmp `3c1be7502` work under MIT (D-006) from `src/components/moe.cc` and `src/kernels/ggml/{llmp_moe.cu,iq4_int8_mma.cu,hc_norm.cu,lower.cc}` via the reconstructed `policy551` stack `nq540` (`join510`, `q38hc427`, `hcwide487`, `nncarry502`, `nq540/down`). CUDA combines the routed reduction and gated shared branch, with private BF16 output from IQ4_NL down when eligible. Qwen4exp schedules separate F32 injection before Q8_0 down. The fused HC post normalizes four streams and can pass BF16 residuals to a verified HC reader. Combined throughput and model quality remain unqualified.

### DeepSeek V4 Flash experts, attention and output (Phase 1 big-win pass, Slice 9)

Adapted the owner's llmp `3c1be7502` work under MIT (D-006) from `src/components/moe.cc`, `src/kernels/ggml/{mul_mat_q.cu,mul_mat_q_glu.cu,qhead.cu,mqa_sparse.cu,fattn_mma_d512_q16.cu,outa.cu,lower.cc}` and ggml patches 0003, 0019 and 0021. The reconstructed `policy551/go538` trials were `dgap523`, `dsread536`, `ds4-down28`, `dscombo399/q`, `attention-cases/0019`, `dsout239` and `dgap524/crop`. CUDA uses J=64 with a two-block launch bound for eligible IQ2_XXS gate/up products, gathers sparse D512 tiles across eight queries and eight heads, writes normalized and rotated queries as F16, rotates partial windows in place and writes grouped projections in output order. The final layer gathers requested rows before the FFN when no consumer needs the full sequence. Combined throughput and model quality remain unqualified.

The routed Q2_K down kernel adapts Entrpi/ds4 `1be6f1f26fc1027063862ec3ff37263a50184d7e`, `cuda/mmq/ds4_mmq_d2r.cu`, via llmp `02315a7c5` patches `third_party/patches/ds4/{0001,0003,0004}`. See the [MIT notice](../../licenses/LICENSE-ds4).

### DeepSeek V4 Sinkhorn and F16 cuBLAS output (Phase 1 big-win pass, Slice 10)

Adapted the owner's llmp `3c1be7502` work under MIT (D-006) from `src/kernels/ggml/{sinkhorn_corridor.cu,mul_mat_cublas.cu}`, following the `policy551/go538`, `dsjoin538` and `go556_f16` trials. CUDA matches the four-stream HC post, projection, gates, Sinkhorn, HC pre and weighted RMS in the ordinary graph. Each block shares F16 projection weights across up to four tokens and tiles widths divisible by 16. The model schedules the attention gates together as it already does for the FFN. On NVIDIA devices where FP32 accumulation is preferred (`prefer_fp32_acc`: GB10 and Ampere-or-newer workstation RTX/Quadro parts), cuBLAS can write F32 directly for F16 weights and F16 inputs or activations converted to F16. The combined trial does not qualify this implementation for speed or quality.

## 1. llmp's carried ggml patches

The original inventory covered 25 patches under `third_party/patches/ggml/`. The later llmp revision `3c1be7502` adds 0032, bringing the total to 26. The series replay and initial groups below refer to the original 25.

**Method.** The series was replayed in a throwaway clone: applied in order at the pin (all 25 apply there), then each commit cherry-picked onto the fork head, once alone and once in series order. "Clean" means the text merges without conflict. It does not mean the result compiles or behaves; nothing was built.

**Result.** 18 apply cleanly in series order and 7 conflict. Three things matter more than that count:

- **Nine patches are guarded by `#if defined(GGML_LLMP)`**, a flag only llmp's build defines. Applied as they are, they compile to nothing. Porting one means removing the guard and making the behaviour llama.cpp's own.
- **Several add an entry point or a template policy that only llmp's dispatch calls.** They need a caller on the llama.cpp side (usually a fusion pattern or a dispatch predicate) before they do anything.
- **Upstream overlap is partial.** Upstream #32921 added a dense J128 Stream-K order on GB10. Its dispatch excludes expert IDs. The [MMQ comparisons](mmq-trials.md) distinguish that order from whole tiles, grouped columns and expert lists.

The trial rows use llmp `c80403980`. The [attention](attention-trials.md) and [MMQ](mmq-trials.md) reports identify the scratch controls. No trial row records a landed change.

**Lands** gives the result of applying each patch in series order to the original fork head. **Guard** says whether the change is inside `GGML_LLMP`. **Next step** records the current disposition or open measurement.

| Patch | What it changes | Kind | Lands | Guard | Notes and upstream overlap | Next step | Fork commit | Measured | Upstream PR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0001 adaptations | llmp build adaptations: no CUB, error returns, build-fixed PDL, null-buffer guards in the MMQ/MMVQ padding clear, Q8_1 activations for FP4 weights unless FP4 is asked for | llmp glue | clean | yes | Inert without the flag. Checked the null-buffer guard and the activation default separately | [Checked separately](fp4-activations.md). No bufferless caller. Keep auto activation precision | | Q8_1 improved both NLLs. GB10 prefill fell 6.5% to 50.4% in a cross-build comparison | |
| 0002 build | Adds `llmp/CMakeLists.txt` | llmp glue | clean | defines it | llmp's own build of the ggml subset; this is where `GGML_LLMP` is defined | Not ported | | | |
| 0003 wide sparse attention | Allow eight D512 queries per sparse tile | perf | clean | no | Cost depends on the union of selected keys | Slice 9 adds the [wide path](attention-trials.md#0019-and-0003-on-deepseek) with a narrow fallback | | RTX 3080 Ti operator 2.232x sliding, 0.373x disjoint. No complete GB10 model pair | |
| 0006 softmax empty rows | CUDA softmax on empty rows | correctness | clean | no | llmp RE-055. Reproduced on CPU and CUDA with FLAN-T5 | [Ported on CPU and CUDA](empty-softmax.md) from `02315a7c5`. Owner approved the GB10 Qwen3 control cost | `ggml : return zero for fully masked softmax rows` | FLAN-T5 C4 decode -0.07% GB10, -0.01% RTX. Both logit rows finite at all five lengths | |
| 0008 fattn d192 | MMA flash-attention configuration for head dim 192 | perf | clean | no | llmp RE-060. Existing 192/128 support differs from 192/192 | [Park until a native caller is available](attention-192.md) | | Widened Llama 3.2 fixture, vector C4 against upstream FA off +11.2% GB10 and +24.7% RTX 3080 Ti. Vector missed two NLL checks against FA on. No resolved mean loss across 12 passages on RTX 4080 SUPER | |
| 0009 immutable MMVQ PDL | MMVQ entry point that keeps launch overlap (programmatic dependent launch) across consecutive products | perf | conflict, 1 hunk in `mmvq.cu` | no | Upstream changed MMVQ after the pin (#33024 BF16 results, #34122 Q8_1 rows from RMS_NORM). llmp's diagnostic trace put the lost overlap at about 0.5 ms of a 15 ms decode step; that is a trace, not a gate result | [Use the existing unfused dense path](mmvq-pdl.md) for constant weights on PDL-capable kernels | `cuda : prefetch constant weights in dense MMVQ with PDL` | GB10 Gemma 4 E2B at 1024 tokens gained 5.95% decode over upstream. RTX 3080 Ti used the fallback | |
| 0010 Q8 dispatch descriptors | Shared Q8 preparation records for MMVQ dispatch | llmp hook | conflict, 31 hunks | no | llmp's notes say its only remaining caller is an llmp benchmark | Not ported | | | |
| 0012 F32+F16 binbcast | Broadcast op with F32 output and an F16 right operand read the F16 data as float | correctness | clean | no | CPU and CUDA abort with a mixed Metis16 fixture and CUDA aborts with a lossless Qwen3 conversion | [Ported on CPU, CUDA and SYCL](mixed-broadcast.md) from `02315a7c5` | `ggml : read F16 broadcast operands with F32 activations` | Qwen3 mixed perplexity matches F32. Against upstream with the F32 file, tg4096 +0.63% GB10 and -0.40% RTX | |
| 0013 fattn post-MMA softcap | Apply the cap to F32 scores | perf (support) | clean | no | Common owner kernel includes single-request verification | [Keep ordinary caps](attention-trials.md#0013-on-gemma-2). Check extreme ratios separately | | Gemma 2 decode -0.46% GB10 multiply and -1.37% RTX 3080 Ti divide | |
| 0014 MMQ column groups | Group dense columns by activation footprint and L2 size | perf | conflict, 9 hunks in `mmq.cuh` | yes | #32921 covers part of Stream-K | [Keep current order](mmq-trials.md#0014-and-0016-column-groups). The [31B Q8_0 screen](execution-rules.md#which-tiles-run-together) isolates the related tile order for ordinary and fused products | | GB10 Q8_0 T4096 operator 1.151x at K6144, 0.984x at K2048 | |
| 0015 MXFP8 activations | `GGML_PREC_F8` and a block-scaled tensor-core path for MXFP4 weights with MXFP8 activations | perf and quality | clean in series (conflicts alone; builds on 0001) | yes | Touches `ggml.h` (public enum) and 8 other files. Upstream's default on Blackwell is FP4 activations; llmp chose higher-precision activations (llmp D-130) | [Keep the current default](fp4-activations.md). MXFP8 improved Gemma and GLM NLL but worsened GPT-OSS by 0.04037 nats/token | | GB10 prefill fell 4.2% to 10.4%. The routed pipeline lost even with the revised expert load estimate (2.3% to 11.2% lower prefill) | |
| 0016 MMQ expert column groups | Reorder expert list entries | perf | conflict, 2 hunks | yes | Extends 0014 to products excluded from #32921 | Slice 3 limits [grouping](mmq-trials.md#0014-and-0016-column-groups) to whole-tile waves at J >= 64. [Whole tiles](custom-trials.md#gemma-expert-products-at-two-microbatch-sizes) gained 12.02% on Gemma 4 at microbatch 4096 on GB10. Grouping stayed off at 512 (+0.01%). Check the smaller IQ2 control and qualify grouping separately | | DeepSeek slice RTX 4080 SUPER prefill +3.75% at 4096. Smaller operator -4.80% | |
| 0018 fattn dense K/V rows | Specialize attention without the optional row list | perf | clean | no | Keep indexed access for #33007 | [Reject tested build](attention-trials.md#0018-and-0026-on-glm). Investigate D128 control | | GB10 GLM prefill +4.94%. Qwen3 prefill -0.58% at 1024 and -0.50% at 4096 after confirmation | |
| 0019 ldmatrix x4 index | Omit redundant remainder for 16-row warp loads | perf | clean | no | Requires `threadIdx.x` to be the warp lane (caused RE-010 in `dsv4_hc_fold`, fixed by 2D launch); Gated DeltaNet and FA callers already use 2D blocks | Slice 9 includes the [x4 index change](attention-trials.md#0019-and-0003-on-deepseek) | | Full DeepSeek V4 Flash GB10 prefill +1.91% at 12288 with full SWA. NLL matched upstream | |
| 0021 IQ2 pair occupancy two | Request two blocks per SM at J64 | perf | conflict, 3 hunks in `mmq.cuh` | yes | Donor shares expert preparation across gate/up | Slice 9 changes fused J64 launches and [keeps the single-product policy](mmq-trials.md#0021-iq2_xxs-occupancy). The [separate DeepSeek gate](throughput.md#what-accounts-for-the-gains) gained 2.28% prefill at 8192 on GB10 | | At fixed J64, T2560 GB10 operator -6.37%. Natural J64 helped both RTX GPUs at T2730 | |
| 0022 fattn F32 P.V | F32 accumulation of P.V in the MMA flash attention | quality | clean | no | llmp RE-068 reports long-context F16 accumulation error. Tested widened P.V and a smaller partition change | Keep current path | | [FP64 comparison and model results](accumulation.md). Both trials miss the 65536-token Gemma 4 quality bound on RTX. F32 also misses it on GB10 | |
| 0023 max src 12 | `GGML_MAX_SRC` 10 -> 12 | llmp glue | clean | no | The fork has 10. Only needed if a ported fused op takes more than 10 sources | Not ported now | | | |
| 0024 fattn vec Q4_0 signed dot | Q4_0 key dot product in the vector flash attention | quality | clean | no | The original offset can bias a zero dot. The llmp signed correction misses the model quality bound | [Paired F32 dot and V unpacking](q4-attention.md) in place of the integer fix from `02315a7c5` | `cuda : keep queries in F32 for Q4_0 vector attention` | D128 relative RMS error 0.0131 to about 3e-7. Qwen3 Q4_0 KV tg8192 against upstream +1.56% GB10, +4.23% RTX | |
| 0025 fattn vec skip hidden | Vector flash attention skips fully masked cells | perf | clean | no | llmp `02315a7c5`, same idea as `origin/pr/cuda-fattn-vec-skip-masked` | Ported with mask reuse | `116e95386` | [Gemma 4 E2B tg8192](vector-attention.md) +8.8% GB10, +11.1% RTX 3080 Ti with Q8_0 KV and full SWA storage | |
| 0026 fattn whole tiles | Schedule one-stage causal chunks as whole tiles | perf | clean | yes | Donor adds an ordered causal-tail hint | [Retest using capabilities](attention-trials.md#0018-and-0026-on-glm) and verify mask semantics | | GB10 GLM prefill +17.35% at matched 4096 / 4096 batch sizes. Forced visible D512 operator -17.07% | |
| 0027 MMVQ GB10 invariance | A uniform reduction order so batched and single-row MMVQ results match | row invariance | conflict, 1 hunk in `mmvq.cu` | yes | Targets bit-exact speculative verification | Keep current dispatch. Investigate K-quant speed separately | | [Row, model and server results](verification.md). Width-8 products match, but Qwen3 still diverges. GB10 Qwen3 NLL +0.00626 and RTX Gemma width-8 decode -8.64% | |
| 0028 MXFP4 F8 occupancy two | Two blocks per SM for MXFP4 with F8 activations at J <= 64 | perf | clean | yes | Builds on 0015 | [Skip with 0015](fp4-activations.md). Same quality loss on GPT-OSS | | Against 0015 alone, GB10 prefill changed by -1.06% on Gemma, +1.04% on GLM and +3.53% on GPT-OSS | |
| 0029 MMQ add / GLU / Q8 | Add after fixup or pack GLU output for the down projection | perf | conflict, 14 hunks in `mmq.cuh` | yes | Separate from #34122 RMSNorm packing. Preserve #33024 BF16 output | [Qualify direct packing, test GLU packing on Q4_0 and hold residuals](mmq-trials.md#separate-packing-and-residual-tests-on-3faaf76b9) | | GB10 Qwen3-1.7B prefill +7.89% in the early server trial and +8.33% in the batched screen against `3faaf76b9`. Adding the residual cost 1.85% against direct alone | |
| 0030 fattn process-tile sync | Missing `__syncthreads()` before the next stream-K tile | correctness | clean | no | The F32 partials in 0022 change shared memory reuse | Keep the barrier with the F32 variant if revisited | | [Layout check and racecheck](accumulation.md#shared-memory-reuse) on both GPUs. No separate fix needed for the existing layout | |
| 0031 lightning indexer Q-tiled | Keep Q resident across K tiles and skip masked tiles | perf | clean | no | Preserve F8_E4M3 support from #33913 | [Hold aligned F16 variant](attention-trials.md#register-k-on-the-current-fork) | | Register K vs previous fork. Full DeepSeek GB10 prefill +1.18%, RTX slice +0.69%. Linked RTX Qwen3 decode -0.38%, wall -0.39% after confirmation | |

**Addition since the series replay**

Patch 0032 (`third_party/patches/ggml/0032-llmp-norm-rope-one-token-launch.patch`, llmp `3c1be7502`) applies cleanly alone at `af55d44da`. It lets plans that require identical arithmetic for single and joined rows request the single-token launch for fused RMSNorm, multiply and RoPE. The fork uses the fusion but has no caller requesting that policy. Keep current dispatch. The donor's verification difference also involved vector products. No isolated fork gain is established. The file credits the ggml authors and llmpalooza contributors under MIT AND Apache-2.0.

**Initial grouping before measurement**

| Group | Patches | Count |
| --- | --- | --- |
| Fixes, clean, take effect as they are | 0006, 0012, 0024, 0030 | 4 |
| Speed, clean, take effect as they are | 0003, 0008, 0018, 0019, 0025, 0031 | 6 |
| Speed, clean, but guarded or without a caller | 0013, 0015, 0026, 0028 | 4 |
| Speed, need a rebase | 0009, 0021, 0029 | 3 |
| Partial upstream overlap | 0014, 0016 | 2 |
| Measure in P1, require approval for any slowdown | 0022 (quality fix with a speed cost), 0027 (row invariance) | 2 |
| Not ported (llmp glue or hooks) | 0001, 0002, 0010, 0023 | 4 |

llmp had already dropped five earlier patches as superseded upstream (0004, 0007, 0011, 0017, 0020), and re-derived 0005 as 0021; there is nothing more to port for those. llmp's `docs/upstream/ggml.md` also lists upstream bugs it found that carry no patch (out-of-bounds reads in the flash-attention mask pre-pass, `ssm_conv` and the attention sinks); those belong to the upstream track, not to this ledger.

## 2. Encodings

llmp's `src/format/encoding.h` against the tensor types in `ggml/include/ggml.h` at the fork head.

Every ggml tensor type has an llmp encoding. In both: F32, F16, BF16, F64, I8, I16, I32, I64, F8_E4M3, Q1_0, Q2_0, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, TQ1_0, TQ2_0, MXFP4, NVFP4. Faster kernels for these are phase 1.

**Encodings llmp executes that ggml has no type for - all not ported (D-017):**

| llmp encoding | What it is | Arrives as | llmp source | Status / notes | Fork commit | Measured |
| --- | --- | --- | --- | --- | --- | --- |
| `kExl3Trellis` | ExLlamaV3 trellis: 1-8 bits per weight, a codebook, Hadamard sign vectors | safetensors | `src/kernels/exl3/`, ExLlamaV3 v1.7.0 (MIT) with 35 patches in `third_party/patches/exllamav3/` | Not ported (D-017) | | |
| `kAffine` | Unsigned codes with a per-group scale and a bias (MLX) or zero point (AWQ, GPTQ) | safetensors | `src/kernels/decode/decode_affine.cu` | Not ported (D-017) | | |
| `kFp8Scaled` | E4M3 values with an F32 scale per 2-D block | safetensors | `src/kernels/decode/fp8_gemm.cu` | Not ported (D-017, D-012) | | |
| `kMxfp8` | E4M3 codes with an E8M0 scale per 32 | safetensors (ModelOpt) | `src/kernels/device/mxfp8_cutlass.cu` | Not ported as weight format (D-017, D-012). As an activation format it is patch 0015 | | |
| `kPq2_0` | PrismML's 128-element 2-bit blocks (34 bytes) | GGUF from PrismML's llama.cpp fork | `src/import/readers/gguf.cc` | Not ported (D-017) | | |

Supporting element types llmp has and ggml lacks (`F8E5M2`, `E8M0`, `U8`, `U16`, `U32`, `U64`, `Bool`), `kQ16_0` (llmp internal recurrent state), and safetensors source formats for existing ggml types (ModelOpt NVFP4, gpt-oss MXFP4, plain BF16/F16/F32/F8_E4M3 safetensors) are also not ported (D-017).

## 3. Architectures (not ported, D-017)

llmp's mappings (`src/spec/mapping.cc`, 72 mappings, plus the image and video pipelines in `src/spec/image_family.cc`) against the 189 architecture names in `src/llama-arch.cpp` and the 100 projector types in `tools/mtmd/mtmd-impl.h` at the fork head.

**Status: archived inventory.** D-017 dropped new model architectures; the fork sticks strictly to the architectures llama.cpp already supports and optimizes them in phase 1 (section 4). The inventory is retained below as a record of what was checked. No text LLM that llmp serves lacks a same-named architecture in llama.cpp.

### Text LLMs

All of these llmp mappings have a llama.cpp architecture of the same name: `gemma2`, `gemma3`, `gemma4`, `qwen2`, `qwen3`, `llama`, `phi3`, `command-r`, `cohere2`, `granite`, `qwen35`, `qwen35moe`, `clef`, `qwen4exp`, `deepseek4`, `deepseek2`, `kimi-linear`, `mistral4`, `nemotron_h`, `nemotron_h_moe`, `lfm2`, `lfm2moe`, `gpt-oss`, `mimo2`, `llama4`, `muse-glimmer`, `minicpm5_moe`, `inkling2`, `inkling2_loop`.

| llmp mapping | llama.cpp | Notes |
| --- | --- | --- |
| `glm5_next` | `glm5-next` exists | llmp runs it from safetensors and EXL3 only; llama.cpp has it as GGUF |
| `qwen3_omni_moe` (Clef-Omni thinker) | `clef-omni` exists | llmp: safetensors only, status open |
| `mistral` | no architecture of that name | llmp has it for synthetic tests only; real Mistral GGUFs use other names. Nothing to port |
| `nemotron_h_text`, `nemotron_h_omni`, `nemotron_h_puzzle` | not architecture names | Hugging Face `model_type` values; relevant to the safetensors loader (D-011), not to phase 3 |

### Drafters

llama.cpp has a speculative type for each drafter kind llmp runs (`draft-mtp`, `draft-eagle3`, `draft-dflash`, `draft-dflash2`, `draft-dspark`, `draft-lilicorr`) and the `gemma4-assistant`, `eagle3` and `dflash` architectures. The differences are in file format, and each needs a check:

| llmp drafter input | llama.cpp | To check |
| --- | --- | --- |
| Separate MTP GGUFs (`qwen35-mtp`, `qwen35moe-mtp`, `qwen4exp-mtp`) | `draft-mtp` uses MTP heads from the main model | Whether llama.cpp loads a separate MTP file |
| PrismML DSpark GGUF with architecture `dspark` | DSpark tensors live under the `dflash` architecture | Another fork's GGUF string; upstream does not take loader branches for those |
| Mistral 4 EAGLE drafter (safetensors, detected from `params.json`) | `eagle3` exists | Whether a converted GGUF of this drafter exists or converts |
| EAGLE-3 for gpt-oss (safetensors) | `eagle3` exists | llmp itself refuses this import |

### Embedding, decision, speech, diffusion

| llmp family | llama.cpp | Status for this project |
| --- | --- | --- |
| EmbeddingGemma-2 (`embedding_gemma2`) | `gemma-embedding2` exists | Name match |
| Clef, Clef-Flash, clef-2, Clef-Omni decision heads | `clef`, `clef2`, `clef-omni`, `vllm-decision2` exist | Name match |
| Qwen3-TTS (model, predictor, speaker, codec) | `qwen3tts` and its `mtmd` types exist | Name match |
| Kokoro-82M | `kokoro` exists | Name match |
| Breeze-TTS-2 | no match found | Not ported (D-017) |
| Whisper-large-v3-turbo (encoder, decoder) | Whisper appears in `mtmd` and the conversion code, but there is no `whisper` architecture | Not ported (D-017) |
| Image and video diffusion (Qwen-Image, Ming, FLUX.2, Ideogram, LTX, MiniMax-H3) | none | Not ported (D-013) |

### Vision and audio encoders

llmp's 16 approved encoders use these projector types, and llama.cpp has every one by name: `gemma3`, `gemma4v`, `gemma4a`, `qwen3vl_merger`, `pixtral`, `llama4`, `inkling2v`. Fourteen of the sixteen are loaded by llmp from the same GGUF mmproj files llama.cpp uses.

Encoders llmp maps but has not approved: a RADIO vision tower for Nemotron (llama.cpp has `nemotron_v2_vl` and `nemotron_omni`) and the Clef-Omni vision and audio towers (not determined which llama.cpp projector type, if any, corresponds).

## 4. llmp's own kernels

Section 1 covers the patches on top of ggml. Track the separate llmp kernels in [features.md](features.md) here, including paths that need specialized workloads outside the M0 matrix.

The [custom CUDA trials](custom-trials.md) separate native expert products, ordered attention, hyperconnection reductions and paired projections from their combined results. They include paths that ran and lost speed or accuracy.

On DeepSeek V4 Flash, [paired IQ2_XXS experts](throughput.md) in `di465` saved 1.01 s on an 8192-token prompt on GB10. Two `dk465` traces confirmed 688 paired gate and up products per prompt alongside HC input preparation, F16 queries, 0019 and 0031. Count the 2.08 s combined saving once. The pair includes the routing map and activation pack in `riqprep`.

A [second DeepSeek comparison](server-costs.md#testing-the-largest-gaps) starts with `dk465`. At 8192 tokens and microbatch 512 the remaining prompt gap to llmp fell from 2593 to 1076 ms. `ws523` adapts sparse reads from `src/kernels/ggml/fattn_mma.cu` and widens the IQ2 tiles. `is524` uses a separate gate and packed up product from `src/kernels/ggml/mul_mat_q_glu.cu`. `id524` adds the Q2_K down product. `ic524` selects the last requested rows before the final feed-forward layer, a subset of the skipped work in `src/components/step.h` and `step.cc`. All are scratch trials against llmp `3c1be7502`. The last change does not remove the last attention pass. The [inventory](phase-1-inventory.md) counts the reduced expert work once.

In llmp `3c1be7502`, `src/components/moe.cc` marks shared and routed expert work for separate streams. `src/runtime/llm_policy.cc` allows a secondary stream even without draft or joined requests. The [Qwen4 35B IQ3_XXS decode trace](server-costs.md#first-and-last-output-on-large-iq-models) shows these branches overlap. The fork's optional `GGML_CUDA_GRAPH_OPT` targets QKV work at the attention norm. No expert speedup is credited from that switch.

The [Gemma expert tests](custom-trials.md#gemma-expert-fusion-on-the-current-base) separate native products, GEGLU and direct packing. Keep the earlier combined kernels separate from that sequence. The [GDN trials](custom-trials.md#revised-recurrent-kernel-on-gb10) now cover the isolated and combined chunk kernels on both full GB10 models. The [16-token solve](recurrent-prefill.md) passed the Qwen3.5 prefill target and matched upstream perplexity at the timed microbatch. Some multi-request decode intervals remain wide. The [attention scan](custom-trials.md#skipping-masked-attention-blocks) still needs checks on fallback shapes, full masks and slice decode. Hold the [paired Q4_0 prefill trial](custom-trials.md#q4_0-pairing-and-output-packing) after the confirmed RTX control losses. The [TriLM width comparison](custom-trials.md#trilm-prefill-at-four-slots) measures repeated weight conversions at four slots.

The [standalone Q4_0 kernel](q4-projections.md) takes the packed tile and output path from `src/kernels/ggml/q4k_q80_int8_mma.cu` and `q4k_q80_int8_mma_common.cuh` at llmp `c252511d0` (MIT on port). Hold `qt261` for excess work on partial tiles. Keep `qt329` on hold for the 288-token fallback loss after paired prefill. [Matching the ordinary tile width](q4-projections.md#matching-the-ordinary-tile-width) cleared that control in `qg359`. Hold it for the first 256-token prompt after 257 and losses in fixed and concurrent decode. D-026 covers only slower early decode on the same RTX request.

### Scheduling and CUDA graphs

Fusion validation uses [copied graphs with matching node use counts](rough-edges.md#re-006). This is a local fix to the upstream comparison helper, independent of the llmp ports. The comparison helper runs only in tests here, so the model speed and quality gates do not apply.

[Graph reuse and dispatch](graph-reuse.md) compares llmp's direct step driver, graph keys and prefill sizing with llama.cpp. Paths below are relative to llmp's `src/`.

| llmp source | Outcome |
| --- | --- |
| `runtime/service_cohort.cc`, `runtime/llm_prompt.cc`, `engine/checkpoint_file.cc`, `engine/slot_lifecycle.cc` | [Checkpoint policy and copy timing](server-costs.md#when-llmp-saves-state) explain part of the combined prefill gap. Compare [finishing the transfer between turns](server-costs.md#checkpoint-work-between-turns) while preserving rollback and reuse. The full llmp spill system stays outside this port. |
| `components/step.cc`, `engine/component_source.cc` | [Final layer selection](server-costs.md#testing-the-largest-gaps) reduces work after the last required state write. On DeepSeek, compare final feed-forward rows separately from attention. Some fork architectures already narrow the last layer. |
| `engine/step_transaction.cc`, `runtime/service_cohort.cc` | [Greedy relay](server-costs.md#greedy-decode-without-drafting) can overlap host work with the next real decode step. Neither turning drafting off nor trying a device sampler removes this comparison. Measure queue time and the delivery interval separately. |
| `planner/fusions.cc`, `kernels/ggml/lower.cc` | [Qwen4 intermediate storage](server-costs.md#qwen-prefill-precision) affects the expert output and four HC streams. Turning off both BF16 policies in llmp cost 108.35 ms per GB10 prompt. Measure them together on the fork and check rounding. |
| `engine/paged_node_requests.cc`, `execution/step_shape.h`, `engine/step_runs.cc` | The calling thread already submits the next CUDA graph chunk ahead of the GPU. Separating prompt and decode graph metadata eliminated recapture on repeated requests without a qualifying speed gain. Keep the existing arenas. |
| `runtime/model_settings.cc` | Raising both batch limits to 4096 helped Qwen4-35B prefill but hurt Gemma 4 E2B prefill at 4096 tokens. Keep the configured limits. Model-specific checkpoint costs and routed products need separate measurements. |
| `engine/wave_composer.cc`, `planner/owner_products.cc`, `kernels/ggml/mul_mat_q.cu` | [Dense activation sharing](dispatch-trials.md#activation-and-sampling-trials) gave +1.65% Qwen3 prefill on GB10. Check scratch size, lifetime and graph reuse. |
| `kernels/ggml/norm_fused.cu`, `kernels/ggml/llmp_fused.cu`, `kernels/ggml/rms_norm_order.cuh` | [Explicit F32 FMA](dispatch-trials.md#activation-and-sampling-trials) preserved short Gemma 4 E2B NLL on both RTX GPUs. Check GB10. Two other rounding choices missed the limit. |
| `execution/sampling.cc`, `kernels/ggml/llmp_ops.cu` | [Keep existing sampling](dispatch-trials.md#activation-and-sampling-trials). Wide ARGMAX won in isolation. Short controls and split top-k lost speed. Verify mixed-slot probabilities. |
| `kernels/ggml/hc_norm.cc`, `kernels/ggml/llmp_fused.cu`, `kernels/ggml/lower.cc` | [Qwen4 L2 tiling](dense-trials.md#sharing-work-and-l2) spans two projections and a fold. The RTX 3080 Ti budget is too small for both matrices. Check the complete chain separately from 0014. |
| `kernels/ggml/capabilities.cc`, `kernels/ggml/measured_ranks.h` | [Row dispatch](dense-trials.md#few-rows-and-prefetch) already sends eligible Qwen3 Q8_0 products to few-row MMQ at two columns on GB10 and five on RTX 3080 Ti. Check exact shapes and launches before adjusting cutoffs. |

#### Server request scheduling

The owner reopened scheduling for llmp optimizations in P1d (D-023). The source is llmp `35f8df7b445864238d92d0a693b9452a805edc20`, `src/scheduler/cohort_schedule.{h,cc}` and `src/runtime/service_cohort.cc`. Test the following choices independently against the existing `llama-server` slot loop on the same kernel build.

| llmp behavior | Fork status |
| --- | --- |
| `NextCohortUnit` prefers the fewest remaining prompt rows after reuse, then the oldest admission. At the starvation bound it favors the longest-waiting prompt, unless the shortest has started and is close to finishing. | [Prompt ordering alone](scheduling.md) increased average completion time for four equal prompts on both GPUs. All four slots participated. Slot placement complicates the staggered case. |
| A due generation takes priority over any prompt. Ready decodes also run when no prompt is runnable. | [Separate decode waves](scheduling.md) finished four equal prompts sooner with longer gaps while streaming. Hold both [fixed-slot comparisons](throughput.md#request-completion). Limiting waits reduced the long gap but hurt mixed completion on RTX 4080 SUPER. Quality remains open. |

`SelectCompatibleCohortGroup` limits a decode wave by capacity and memory budget. The separate `RunCausalWave` trial mixes prompt and decode rows when `supports_causal_waves()` is enabled. It is off by default in llmp and remains excluded under D-016.

### Dense matrix products

[Integer matrix trials](dense-trials.md#integer-matrix-products) compare the asynchronous kernels with llama.cpp's MMQ. Paths are relative to llmp `src/kernels/ggml/` at `c80403980`.

| llmp source | Outcome |
| --- | --- |
| `q4k_q80_int8_mma.cu`, `q4k_q80_int8_mma_common.cuh` | Initial Q8_0 trial missed GB10 quality. Preserving scale and partial sum order gave Qwen3 prefill +5.45% on RTX 3080 Ti and +4.56% on RTX 4080 SUPER in historical comparisons. Verify GB10 speed, fallback controls and current dispatch. |
| `q2k_q3k_int8_mma.cu` | Check Q2_K at real down projection shapes. One Q3_K square sample at 4096 columns gave 0.750 on RTX 4080 SUPER. |
| `q4k_q80_int8_mma.cu`, `q5k_q6k_int8_mma.cu`, `iq4_int8_mma.cu` | Phase 2.5 Slice 12 (`d5k` + `r4k`, `mmq-k-async.cuh`, `25810e61a`, MIT under D-006) ports routed `Q4_K` and dense/routed `Q5_K`/`Q6_K` async INT8 MMA gated on `dev.type == GGML_BACKEND_DEVICE_TYPE_IGPU` (discrete RTX 3080 Ti regressed on all five paths and retains generic MMQ / Slice 7 dense `Q6_K`). Earlier multi-type trial missed Gemma 4 E2B quality on GB10; Pass 2 model quality remains open. |
| `mul_mat_q.cu`, `mul_mat_q_glu.cu`, `iq4_int8_mma.cu`, `q4k_q80_int8_mma.cu` and `src/kernels/device/cuda_smem_cache.cuh` | The [wide Qwen3.8 screen](throughput.md) imports J64 paired up and compact D4 packing with routed J128 IQ4_NL down via the `mma13` adapter. This path is separate from dense IQ4 and the small J16 pair. GB10 `iw486` gained 10.53% prefill over `ij434` at microbatch 4096. llmp `3c1be7502`, owner's code MIT on port, ggml MIT. |

### Decode products

[Decode coverage](decode-coverage.md) maps weight types to observed models. [Dense product trials](dense-trials.md) give the follow-up comparisons. Paths are relative to llmp `src/kernels/` at `c80403980`.

| llmp source | Fork location under `ggml/src/ggml-cuda/` | Status |
| --- | --- | --- |
| `decode/sm86_kernels.cu` | `common.cuh`, `vecdotq.cuh`, `mmvq.cu`, `fusion.cu`, `ggml-cuda.cu` | [Adapt the E4M3 conversion, paired scale reads and output scaling](nvfp4-weights.md) under D-006. At C4, Llama 3.1 8B NVFP4 gained 2.12% on GB10 and 19.09% on RTX 3080 Ti against upstream. Keep native conversion where available. Reject the extra SwiGLU fusion. |
| `ggml/vecq.cu`, `ggml/mmvq_rows.cu` | `mmvq.cu`, `mmq-few.cu` | All 21 types exercised. Reject broad Q4_K dispatch. The narrower four-column warp trial changed Gemma 4 E2B fixed C4 by +9.75% on RTX 3080 Ti and -1.35% on GB10. On GB10 with 31B Q4_K_XL, the one-token gate and up selection in `ggml/llmp_ops.cc` saved 77 ms per 4096/17 reply over `fq527` ([gv535](server-costs.md#testing-the-largest-gaps)). Check inline prefetch, routed reads and 9-16 columns. |
| `ggml/mmvq_rows.cu` | `mmvf.cu` | [F16 and BF16 streaming](dense-trials.md#floating-point-vectors) helped short dot products in isolation. Some long dot products lost speed. Check selected model paths and F16 accumulation. |
| `ggml/l2_prefetch.cu` | CUDA graph launch and `mmvq.cu` | Reject the separate stream for attention output weights. Use [inline prefetch with 0009](mmvq-pdl.md) for eligible dense products. |
| `decode/i16_products.cu` | `quantize.cu`, `mmvq.cu` | Reject the tested Q8_0 producer and schedule combination. |
| `decode/decode_q8_0.cu`, `decode/decode_iq1.cu`, `decode/decode_iq1_pipe.cu` | `mmvq.cu`, `mmvf.cu`, `mmq-few.cu` and fallback products | Check direct F32 inputs for Q8_0 and IQ1_M. Q1_0 and native Q2_0 improved on wide outputs with transposed packs. Narrow controls lost speed. Check these transposed layouts on real models. |
| `c80403980`, `decode/decode_iq1.cu`, `decode/templates.cuh`, `decode/products.cc`, `ggml/mul_mat_cublas.cu` | `ggml-cuda.cu`, `convert.cu`, `dequantize.cuh`, `mmvq.cu`, `mmvq.cuh`, `fusion.cu` | [Dense TQ1_0 and TQ2_0](ternary.md) on TriLM. Read the packed weights directly for short F32 inputs and convert for cuBLAS elsewhere. The 64 x 64 F32 tile lost prefill throughput. Coverage excludes routed products. MIT on port under D-006. |

### Architecture-specific blocks

[Architecture trials](architecture-trials.md) give the workloads, controls and limits. Paths are relative to llmp `c80403980` under `src/kernels/ggml/` and the fork under `ggml/src/ggml-cuda/` unless qualified. These are experimental results.

| Block | Fork families or callers | llmp source | Fork comparison and disposition |
| --- | --- | --- | --- |
| Gated DeltaNet | qwen35, qwen35moe, clef, qwen4exp | `llmp_fused.cu`, `gdn_chunked.cu` | [Direct four-tap history](architecture-trials.md#recurrent-state) in `ssm-conv.cu` matched full Qwen4 GB10 NLL. RTX 4080 SUPER slice prefill +2.85% at C1 vs upstream. Verify against previous fast. Clef omits the store. Park the 32-token recurrence. The [fused 16-token solve](recurrent-prefill.md) follows llmp `src/kernels/ggml/gdn_chunked.cu` and `src/kernels/ggml/rms_norm_order.cuh` at `c252511d0` (MIT on port). Qwen3.5-4B prefill gained 21.74% on GB10 and 5.46% on RTX 3080 Ti against the previous fork. The existing MMA path shares [RE-008](rough-edges.md#re-008). |
| Mamba-2 | nemotron_h, nemotron_h_moe, mamba2 | `ssm_chunked.cu`, `llmp_fused.cu` | [Nano 9B](architecture-trials.md#recurrent-state) width 80 excludes the combined convolution plus scan. Keep cuBLAS SSD in `ssm-scan.cu`. Check short F32 scan and biased history at model level. |
| Kimi Delta Attention | kimi-linear, glm5-next | `kda.cu` | [Vector gate](architecture-trials.md#recurrent-state) in `gated_delta_net.cu`. Both chunk builds failed edge decay and lost Kimi slice prefill. Check the separate F32 step and GLM5 Next. |
| LFM2 gated convolution | lfm2, lfm2moe | `src/components/short_conv.cc`, `llmp_ops.cu` | [Three taps](architecture-trials.md#recurrent-state) in `ssm-conv.cu` for `src/models/lfm-base.cpp`. Full LFM2.5-8B-A1B GB10 NLL +0.0023629 at microbatch one. Keep existing graph. |
| Absorbed MLA | deepseek2, mistral4, kimi-linear, glm5-next | `fattn_mla_decode.cu`, `fattn_mma_mla.cu`, `mla_kv_prep.cu` | [GLM](architecture-trials.md#absorbed-mla) D576/V512 in `fattn.cu` gained C1 and lost C4 on GB10. Two revised schedules missed long NLL. See also the [expanded prefill comparison](server-costs.md#testing-the-largest-gaps) from `src/components/mla.cc`. GB10 `gf526` paired expansion and native FA2, which closed the GLM gap at 4096 rows. Quality remains open. |
| DeepSeek compressed attention | deepseek4 | `mqa_fast.cu`, `mqa_sparse.cu`, `fattn_owner_common.cu`, `outa.cu`, `ds4_attention.cu` | [1x64 sparse](architecture-trials.md#sparse-attention-and-per-layer-embeddings) missed full DeepSeek GB10 NLL. Test aliased reads and dense split. Literal ds4 HCA is benchmark-only. See [0031](attention-trials.md#0031-lightning-indexer). |
| Sinkhorn | deepseek4, glm5-next, qwen4exp | `sinkhorn.cu`, `sinkhorn_corridor.cu` | [DeepSeek slice](architecture-trials.md#sparse-attention-and-per-layer-embeddings) post variants missed NLL. Slice 10 adds the four-stream CUDA fusion. Model quality and speed remain open. Track Qwen4 separately. |
| Qwen4 sparse attention | qwen4exp | `qsa_sparse.cu`, `llmp_fused.cu` | [Four-query gather](architecture-trials.md#sparse-attention-and-per-layer-embeddings) lost to the existing grouped lists. Check compact lists, pooling, selected rows and split decode independently. |
| Qwen4 per-layer embedding | qwen4exp | `src/components/ple.cc`, `llmp_ops.cu`, `llmp_fused.cu` | [IQ4_NL lookup](architecture-trials.md#sparse-attention-and-per-layer-embeddings) in `getrows.cu` gave no resolved speed gain with changed placement. Verify paired convolution at microbatch one. |
| Grouped attention | gemma4, qwen3 | `fattn_owner_common.cu`, `fattn_mma.cu` | [Keep F16 MMA grouping](architecture-trials.md#grouped-attention-and-packed-caches). Gemma 4 E2B and Qwen3-1.7B lost C1 decode on RTX 4080 SUPER. |
| FlashAttention-2 prefill | gemma4, qwen3 | `fa2_prefill.cu`, `fa2_prefill_kernels.cu` | [Native MMA trial](architecture-trials.md#grouped-attention-and-packed-caches) missed Qwen3 and Gemma NLL. Keep current dispatch. Preserve FlashAttention BSD-3-Clause notices on derived work. |
| Packed KV reads | qwen3 | `fattn_vec_quant.cu`, `kv_fp8.cu` | [Qwen3-8B Q8_0 KV](architecture-trials.md#grouped-attention-and-packed-caches) C4 gained 8.64% on RTX 4080 SUPER. Broad prefill lost speed and missed NLL. Check short queries and the separate two-stage reader. |
| Embeddings and projectors | gemma4, gemma-embedding2 | `llmp_fused.cu`, `stateless_attn.cu`, `src/components/per_layer.cc` | [Vectorized casts](architecture-trials.md#encoders-and-speech) in `cpy.cu` improved two BF16 Gemma projector rates on both RTX GPUs. Check projector casts on current builds. For text, [fill no-cache masks by range](encoder-masks.md) in `src/llama-graph.cpp` using `VisibleKeyRange` and `src/components/attention.cc` at `c252511d0` (MIT on port). Two 2048-token documents gained 27.16% on GB10 and 53.69% on RTX against upstream. Document isolation held. |
| Audio relative windows | gemma4 | `c252511d0`, `attention_f32.cu` and `src/components/audio_blocks.cc` | [Gemma 4 audio](gemma-audio.md) uses views and masked softmax in `tools/mtmd/models/gemma4a.cpp`. The fork retains the original order of relative and content scores. |
| Speech | qwen3tts, kokoro | `media_ops.cu`, `conv2d_tiled.cc` | [Operator checks](architecture-trials.md#encoders-and-speech) cover depthwise and transposed convolutions. Qwen3-TTS and Kokoro model checks remain open. |
| Looped stage and relative position bias | inkling2_loop | `llmp_ops.cu`, `biased_attn.cu` | Check the existing `inkling2.cu` bias fusion, the two output gates and the short convolution separately. |

### Quantized cache writes

| llmp source under `src/kernels/ggml/` | Fork location under `ggml/src/ggml-cuda/` | Status |
| --- | --- | --- |
| `02315a7c5`, `kv_quant_store.cu`, `kv_quant.cuh` | `set-rows.cu` | [One warp per Q8_0 or Q4_0 block](cache-stores.md) on contiguous F32 rows with I64 indices. Keep separate K and V graph nodes. |

## Backport candidates for llmp

These are changes measured in llama.cpp. A backport still needs a comparison against llmp's current implementation using its own workloads and gates.

Three unlanded experiments merit a comparison in llmp. Check ordered attention from [the Gemma trials](custom-trials.md#attention-quality) against llmp on the same 52 chunks. It matched upstream perplexity on both raw and chat-formatted inputs. The earlier trial moved in opposite directions across formats. Establish the llmp baseline before choosing an order. For Q4_0, compare the residual write in the [paired projection](custom-trials.md#qwen3-8b-q4_0) with llmp's existing epilogue. Omitting it cost 91.95 t/s of prefill at C1 on RTX 3080 Ti. For [GDN](custom-trials.md#recurrent-prefill-on-qwen), compare the 16-row MMA order with the blocked solve on longer Qwen4 and Qwen3.5 inputs. The short quality results differ in direction across models.

| llmp source | Fork change | Evidence and follow-up |
| --- | --- | --- |
| `c252511d0`, ggml 0014 and 0016, `src/components/moe.cc` and `src/kernels/ggml/llmp_fused.cu` | [Trial on Gemma 4](custom-trials.md#grouped-expert-products-and-scale-lookup-on-gb10). Group expert tiles only when the launch assigns each block a complete tile. Keep scale lookup in the reduction when the projection consumes packed GEGLU output | Check each rule against llmp on its current expert paths. On GB10 grouping alone gained 12.29% prefill over the fork and retaining scale lookup gained 10.79% over the packed expert trial. The full combination lost 0.31% decode in a short screen |
| `35f8df7b4`, `third_party/patches/ggml/0031-llmp-lightning-indexer-qtiled.patch` | Trial only. Keep 16 F16 keys per warp in registers and split by occupancy and work geometry. Preserve the original F8_E4M3 path. | [Lightning Indexer](attention-trials.md#register-k-on-the-current-fork) at 32 keys beat U by 22.85% on GB10 and 12.69% on RTX 3080 Ti. Compare against llmp's shared K and check unrelated decode before adopting. |
| `c80403980`, `src/kernels/decode/decode_iq1.cu`, `src/kernels/ggml/mul_mat_cublas.cu` | Give each lane the same eight positions for both TQ formats. Check TQ2_0 code 3 times a large scale and TQ1_0 sums beyond F16 range. | [TriLM and packed-byte checks](ternary.md). Compare with llmp's 16-value segments, reuse across columns and F32 accumulation. |
| `c80403980`, `src/kernels/decode/sm86_kernels.cu` | Check for a separate scalar scale pass on dense Q8_1 products at multiple columns. Keep single reads when the hardware converts FP8. | [Folding the scale](nvfp4-weights.md#work-removed) saved 224 launches per Llama token step in ggml. Check dispatch first. Some llmp kernels apply the scale already. |
| `c80403980`, `src/kernels/decode/sm86_kernels.cu`, `Nvfp4Sm86SmallMMmaKernel` | Trial only. Split activations across two exponent ranges in otherwise unused MMA columns at C2/C4. Keep weights packed until the register unpack and accumulate in F32. | [Initial combined measurements](wins.md#nvfp4-decode-on-rtx-3080-ti). Compare the split to llmp's current range guard, count replays and check extreme inputs, conversion cost and the Ada result. The measured bundle also contains fused gate/up. |
| `02315a7c5`, `src/kernels/ggml/kv_quant.cuh` | Use the first matching lane from a ballot to get the sign of the Q4_0 maximum. Store bytes directly for Q8_0 and Q4_0. | [Cache writes](cache-stores.md) preserve the serial output bytes. Compare both choices inside llmp's grouped store, keeping its rounding rules. |
| `02315a7c5`, `third_party/patches/ggml/0009-llmp-immutable-mmvq-pdl.patch` | Infer a safe row limit for prefetch from the ordinary dense product's weight tensor and skip the extra kernel lookup on pre-Hopper hardware. | [Prefetch and signaling](mmvq-pdl.md#selection-and-correctness) sped up Gemma 4 E2B on GB10. Check whether any llmp products still use the ordinary entry point before extending its prepared-only path. No measured gain over llmp's prepared path. |
| `02315a7c5`, `third_party/patches/ggml/0006-llmp-softmax-empty-rows.patch` | Seed a nonzero denominator and use a finite shift only when the maximum including sinks is negative infinity. | [FLAN-T5 and operator checks](empty-softmax.md#reproduction). Avoids the invalid subtraction and keeps NaNs observable on CUDA. Check llmp's broader nonfinite-input contract before changing the policy. |
| `02315a7c5`, `third_party/patches/ggml/0012-llmp-f32-f16-binbcast.patch` | Share the CUDA operand dispatcher between single operations and fused chains. | [Mixed-width checks](mixed-broadcast.md#checks) exercise the same F16 operand width for both. Check the fused caller on llmp's pin. This simplifies maintenance without a claim of higher throughput. |
| `02315a7c5`, `third_party/patches/ggml/0024-llmp-fattn-vec-q4-0-signed-dot.patch` | In `ggml/src/ggml-cuda/fattn-vec.cuh`, scale Q in F32 and unpack adjacent Q4_0 bytes in pairs with 16 lanes per score. Use the same pairing for Q4_0 V. | [All eight forced single-row NLL tests improved](q4-attention.md). The signed integer version missed two. Compare long and short contexts in llmp with both versions. |
| `02315a7c5`, `third_party/patches/ggml/0025-llmp-fattn-vec-skip-hidden.patch` | In `ggml/src/ggml-cuda/fattn-vec.cuh`, reuse the lane's mask from the warp vote for the retained score, then reduce the maximum across the warp. | [Direct comparison](vector-attention.md#mask-reuse) against skip alone. Fully visible Q8_0 KV at 16384 keys improved 5.3% on GB10 and 6.7% on RTX 3080 Ti. The 512-key window at that depth lost 0.2% on RTX. Test dense and sliding windows, indexed bias and multiple live queries on llmp's ggml pin. |
| `3c1be7502`, `third_party/patches/ggml/0019-llmp-ldmatrix-x4-index.patch` | `87fe4f2df` ([RE-010](rough-edges.md#re-010)): launch 2D `dim3(WARP_SIZE, 8)` blocks for callers of 16-row `load_ldmatrix_swizzled` (`dsv4_hc_fold`) and document that `threadIdx.x` must be the warp lane. | After `0019` dropped the column wrap for 16-row loads, 1D 256-thread blocks shifted warps 1-7 into adjacent shared-memory stages, causing 2 racecheck errors and RTX `test-backend-ops` NaNs (plus Qwen4 NaN on GB10 B at `53dbcf2fe`, fixed by `87fe4f2df`). Check any 1D-block `load_ldmatrix_swizzled` callers in llmp. |
| `3c1be7502`, `third_party/patches/ggml/0016-llmp-mmq-expert-column-groups.patch` | `94a2df680`: enable 1D expert `column_group` on fused gate/up (`has_fusion`) launches in `mmq.cuh` using `nti_dst = ceil(nrows_x / I_dst)` and `int64_t` wave math, keeping non-fused `!config.stream_k` paths on 2D tiling. | On GB10 B DeepSeek V4 Flash IQ2_XXS (8192/17, ub512), restored prefill from 606.34 to 654.99 t/s (-1.10% vs llmp; 4-chunk NLL -0.000518). Check whether llmp's fused MMQ path already applies column grouping. |
| `3c1be7502`, `src/kernels/ggml/mul_mat_cublas.cu` | `86de0f43a` ([RE-011](rough-edges.md#re-011)): gate direct F16->F32 cuBLAS output on `device.prefer_fp32_acc` (GB10 and Ampere+ workstation Quadro/RTX) rather than a compute-capability threshold. | Protects GeForce Turing/Ampere/Ada/Blackwell SM120 from half-rate F32-acc latency (+45-58% measured on SM86) while enabling full-rate workstation RTX/Quadro parts in addition to GB10. |
| `3c1be7502`, `src/kernels/ggml/q4k_q80_int8_mma.cu`, `src/kernels/ggml/sinkhorn_corridor.cu`, `src/kernels/ggml/fa2_prefill.cu` | Review-hardened fork ports: unified `mul_mat_q8_0_async` with `grid555` L2 grouping, generalized `dsv4_hc_corridor` for any `n_embd % 16 == 0` and arbitrary `T`, pre-pinned `[host, host+size-1]` span check in fork `batch-copy.cu`, mixed-quant `gate`/`up` guard in `mmq-lowbit-experts.cuh`, `F32` `VIEW` checks in `ggml_cuda_match_hc_corridor`, and `Q->type == GGML_TYPE_F32` guards on `fattn-range`/`fattn-prefill`. | Final Phase 1 single-HEAD (`5beb82fbe`) two-block GB10 closing matrix on `fast` beat llmp in total reply time on Gemma 4 31B Q8_0 (-33.9 ms), Gemma 4 26B MXFP4 (-45.8 ms) and GLM 4.7 MXFP4 (-11.6 ms); check whether llmp shares the edge-case guards above. |
| `3c1be7502`, `src/components/mla.cc` | `9788b065f`: reshape `wv_b` directly for native MMQ without `GET_ROWS` decompression, decode `MXFP4` `wk_b` to lossless `BF16` when backend-supported (keeping `Q8_0` in `F16`), floor expansion at `n_tokens >= 256`, and keep early `MXFP4` layers (`il <= n_layer_dense_lead + 1`) absorbed. | Fixed GLM 4.7 Flash MXFP4 141-chunk WikiText-2 NLL from +0.1282 (ub2048) / +0.0919 (ub512) FAIL (Chunk 84 +9.15) to -0.00939 (ub2048) / -0.00090 (ub512) PASS at a cost of +14.9 ms (+1.02%) vs `5b402defc` (owner D-019 sign-off), remaining -11.6 ms faster than llmp in the final `5beb82fbe` two-block GB10 A matrix (-15.8 ms in the targeted ABBA rerun). Check llmp's expanded MLA on 141-chunk WikiText-2 and native `wv_b` MMQ. |
| `3c1be7502`, `src/kernels/ggml/capabilities.cc`, `src/kernels/ggml/ops_ext.cu`, `src/kernels/ggml/lower.cc`, `src/components/hc.cc` | `125c4a7a8`: gate low-bit BF16 expert-down carry on `>= 16` avg routed columns/expert and compute `hc_post_norm` F32 `norm` from unrounded F32 register `v` while still storing BF16 `streams`. | Brought Qwen3.8 101-chunk ub512 NLL from +0.001020 FAIL to +0.000962 PASS with no measured speed loss at ub4096. Check `hc_post_norm` F32 `v` reuse in llmp. |
| `3c1be7502`, `src/providers/cuda/cuda_device_runtime.cc`, `src/providers/cuda/cuda_conditional_graph.cu`, `src/kernels/ggml/launch.cu` | `d2596290d`: tag `ggml_cuda_graph_get_key` bit 0 for multi-row graphs and re-instantiate instead of `cudaGraphExecUpdate` when kernel `(func, sharedMemBytes, blockDim)` changes (tolerating `cudaErrorInvalidDeviceFunction` on cuBLAS/rocBLAS nodes). | Recovered +5.25% RTX 3080 Ti Gemma 4 26B IQ2_M decode after a 4-token checkpoint prefill tail, cutting the two-block closing-matrix gap vs llmp from +154.9 ms (`5b402defc`) to +113.0 ms (`5beb82fbe`). Check whether llmp hits the same SM86 `cudaGraphExecUpdate` carveout slowdown across shape swaps. |
| `85c074541`, `src/execution/history_drafts.cc`, `src/execution/cross_history.cc`, `src/execution/sampling.cc` | Phase 2 baseline & Slice 3: `fast --spec-type history` reached 107.11 tok/s vs llmp 100.73 tok/s (+6.33%) on GB10 A Gemma 4 26B MXFP4 Track A (4-block ABBA, reasoning off, 40/40 exact matches); `fast` sampled MTP3 (`--spec-draft-sampling probabilistic`) reached 76.78 tok/s vs llmp 62.02 tok/s (+23.8%) on GB10 A Gemma 4 26B MXFP4 Track B C1. | Check llmp's sampled MTP verification overhead and history-only dispatch overhead on GB10 A Gemma 4 26B MXFP4. |
| `85c074541`, `src/runtime/llm.cc`, `src/engine/decoding.cc` | Phase 2 closing (`b0878493e`, single-HEAD 3-way vs `llmp` `85c074541`): `fast` beat `llmp` on 11/14 GB10 A panels (Gemma 26B History +7.1%, MTP C1 +7.3%, sampled MTP +25.0%, MTP C4 +16.1%, hybrid +3.2%, Prefix C4 2.21x, Tools/JSON +0.6% tok/s; Gemma 31B History +13.6%, Prefix C4 2.34x), 10/12 GB10 B panels (Qwen4 History +18.2%, MTP3 C4 +28.7%, Prefix C4 2.37x, Tools/JSON +5.7%; Qwen3.8 Prefix C4 2.81x; DeepSeek DSpark C1 +0.7%, C4 +14.5%), and all RTX 3080 Ti history/prefix/MTP/tool panels (26B IQ2_M history +33.8%, 31B IQ2_XXS history +48.3%, E2B C4 shared branches 4.57x). `llmp-runtime` also reproduced the DeepSeek V4 Flash Track A `compressed_kv` refusal (4/4) and RTX 26B MTP budget HTTP 500. | Check llmp's sampled MTP verification overhead, C4 MTP scheduling on Qwen4/Gemma 26B, RTX IQ history dispatch, concurrent C4 shared-prefix reuse (0 cached on llmp concurrent branches vs 4/4 on `fast`), and DeepSeek V4 Flash 16-row `compressed_kv` guard. |
| `25810e61a`, `src/kernels/ggml/kv_quant_rope.cu` | Phase 2.5 Pass 1 Slice 1 (`akvgroup`): extended fused RoPE + `Q8_0`/`Q4_0` KV store with `NORMAL` single-load `shfl_xor(..., 1)` pair exchange, `MROPE`/`IMROPE`, `BF16` input rounding, non-zero `n_offs`, YaRN `truncate`/Llama 3, and 5-op `RMS_NORM + MUL + ROPE + VIEW + SET_ROWS` quantized output. | Check whether llmp's `kv_quant_rope.cu` benefits from the `NORMAL` mode `shfl_xor` pair exchange, `MROPE`/`IMROPE`, `n_offs`, or QK-norm fused quantized store. |
| `25810e61a`, `src/kernels/decode/decode_nvfp4.cu` | Phase 2.5 Pass 1 Slice 2 (`nvdense`): vectorized `ggml_cuda_mmq_load_tiles_nvfp4` (`get_int_b4` u32 scale load + `float4`/`int4` `STS.128` SMEM stores) on the existing INT8 MMA path beat `decode_nvfp4.cu`'s W4A16 BF16 MMA trial by ~30% on RTX 3080 Ti (`llama31-8b-nvfp4` pp2048 +3.94% / pp512 +4.35%, exact INT8 MMA numerics). | Check whether llmp's SM86/SM89 NVFP4 prefill benefits from vectorized INT8 MMA tile loads over W4A16 BF16 MMA. |
| `25810e61a`, `src/kernels/ggml/fattn_vec_quant.cu` | Phase 2.5 Pass 1 (`akv` screen on GB10 B): `fast`'s native `dp4a` `flash_attn_ext_vec` (`Q8_1 x Q8_0`, 0 smem barriers, 384 CTAs at C4) beat `QuantDecodeMmaKernel` on `Qwen3-8B-Q4_0` `q8_0` KV (`depth=4096`) by +1.12% C1, +2.58% C2, and +5.25% C4 (`117.5` vs `143.0 us/layer`, 21.7% faster main loop in `nsys`), while `llmp`'s `QuantDecodeCombineKernel` (`3.1` vs `26.1 us/layer`) beat `fast`'s combine. | Check in `llmp` whether bypassing `QuantDecodeMmaKernel` in favor of ggml's `dp4a` `flash_attn_ext_vec` (paired with `llmp`'s fast 1-warp combine kernel) speeds up Q8_0 KV decode on GB10, especially at GQA <= 4 where `m16` MMA wastes 75% of rows. |
| `25810e61a`, `src/kernels/ggml/fa2_prefill.h` | Phase 2.5 Pass 2 (`fattn.cu` GQA fix): ggml's GQA-grouped `flash_attn_ext_mma_f16` (0% padding waste for power-of-2 GQA `2, 4, 8, 16`) beat `llmp`'s ungrouped `fa2_prefill` by **25.0%–34.5%** on RTX 3080 Ti (`sm_86`) and RTX 4080 SUPER (`sm_89`) across `D=64/128/256/512`, giving `Qwen3-8B-Q4_0` `pp4096` +1.85% (3080 Ti) / ~+3% (4080 SUPER) and `gemma-4-E2B` `pp2048` +2.82% (3080 Ti). | Check in `llmp` whether routing power-of-2 GQA (`gqa > 1 && (gqa & (gqa - 1)) == 0`) on discrete RTX GPUs to ggml's GQA-grouped MMA prefill (keeping `fa2_prefill` for `gqa == 1` and non-power-of-2 GQA) speeds up Qwen3/Gemma4/Llama3 prefill. |

### Phase 2 history drafts (Slice 3, Item 2)

Adapted the owner's `src/execution/history_drafts.{h,cc}` and `src/execution/cross_history.{h,cc}` from llmp `85c074541000ec604b7f994df94511bbf396eab6` under MIT (D-006). With `--spec-type history`, the server indexes per-slot history (4-8-gram hash chains, backward extension to 32 tokens, unanimous-continuation consensus) plus one bounded cross-request ring per target context (`--spec-cross-history-size`, default 44 MiB; set `0` to disable sharing; like `ngram-mod`, the ring is shared across non-child completion requests and is not privacy-isolated across clients). A cross-request match must be strictly longer than the local match.

Qualified on GB10 A (`spark`), RTX 3080 Ti, and non-CUDA CPU (`-ngl 0 --device none`, D-004) in mirrored ABBA blocks (Track A, C1, greedy, 128 tokens/request on GPU, 48 on CPU, reasoning off, default 44 MiB ring):

| Host and model | Plain tok/s | `ngram-cache` tok/s | `history` tok/s | `llmp` history tok/s | `history` vs plain [95% CI] | Plain control [95% CI] | Full match |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: |
| GB10 A Gemma 4 26B MXFP4 (4 blocks) | 43.47 | 79.71 | 107.11 | 100.73 | 2.464x [2.455, 2.473] (+34.4% vs ngram-cache, +6.3% vs llmp) | 1.0005x [0.9987, 1.0022] | 40/40 |
| RTX 3080 Ti Gemma 4 E2B Q4_K_M (4 blocks) | 199.88 | 381.64 | 521.07 | - | 2.607x [2.576, 2.639] (+36.5% vs ngram-cache) | 0.9964x [0.9865, 1.0064] | 40/40 |
| RTX 3080 Ti Gemma 4 26B IQ2_M (2 blocks) | 93.70 | 131.96 | 160.10 | - | 1.709x [1.679, 1.738] (+21.3% vs ngram-cache) | - | 20/20 |
| CPU (`--device none`) Gemma 4 E2B Q4_K_M | 5.47 (21.83 decode) | - | 6.28 (46.84 decode) | - | 1.148x wall (2.146x decode) | - | 5/5 |

Default-thinking divergence root cause (GB10 A Gemma 4 26B MXFP4): `ngram-cache` also diverged from plain (3/5), reproducing `history` exactly on both divergences; all 4 `history` divergences swapped the top-2 near-tied tokens; and with `-ub 1` (single-row verification), `history` matched plain 5/5 (100%) while accepting 385/688 drafts, confirming ordinary multi-row FP tie-breaking rather than a state bug.

### Phase 2 checkpoints and concurrent shared-prefix reuse (Slice 1, Item 3)

Fork implementation inspired by llmp `85c074541` prefix-reuse and checkpoint boundary policies (no llmp code copied; MIT). Gates `do_checkpoint` on `cache_prompt && !is_stateless() && !is_enc_dec`, removes redundant `{4 + n_ubatch}` tail splits (keeping `{4}` with `tail_window = n_ubatch` on recurrent/RS models), makes `server_prompt_cache::load()` non-destructive (clone + LRU splice) with branch-point retention, adds three-path concurrent shared-prefix reuse (warm-slot divergence save, aligned busy-peer snapshot, generalized `SLOT_STATE_WAIT_OTHER` cold leader/follower with cancellation promotion), and serializes speculative state across cache restore and slot copy.

Qualified on GB10 A (`spark`), RTX 3080 Ti, and non-CUDA CPU (`--device none`, D-004) in mirrored ABBA blocks (Track C):

| Host and workload | Before ms | Candidate ms | Speedup [95% CI] | Concurrent reuse |
| --- | ---: | ---: | --- | --- |
| GB10 A Gemma 4 26B MXFP4 C4 (4 blocks) | 17,054 | 9,901 | 1.723x [1.710, 1.735] (cold -284 ms) | 1/4 -> 4/4 |
| GB10 A Gemma 4 31B Q4_K_XL C4 (2 blocks) | 67,766 | 42,683 | 1.588x [1.566, 1.610] (cold -490 ms) | 1/4 -> 4/4 |
| GB10 A Gemma 4 31B Q4_K_XL C1 (2 blocks) | 38,283 | 36,210 | 1.057x [1.025, 1.090] (warm -250..-260 ms) | - |
| GB10 A Gemma 4 26B plain control (4 blocks) | 3,167 | 2,886 | 1.097x [1.094, 1.101] (decode 1.0011x) | - |
| RTX 3080 Ti Gemma 4 E2B C4 (4 blocks) | 2,984.3 | 1,972.3 | 1.513x [1.504, 1.522] (conc 1,201 -> 261 ms) | 1/4 -> 4/4 |
| RTX 3080 Ti Gemma 4 31B IQ2_XXS C1 (2 blocks) | 14,692.9 | 13,133.0 | 1.119x [1.094, 1.144] (8/8 exact) | - |
| CPU (`--device none`) Gemma 4 E2B C2 | 110,642.5 | 76,930.1 | 1.438x (conc 33,261 -> 3,068 ms) | 1/2 -> 2/2 |

Post-review B3 fix (`min_branch = n_ubatch` on warm-slot save) verified on RTX E2B C4 (2 mirrored blocks): Turn 2 improved from 171.6 ms (`before`) to 157.8 ms (`candidate`) while keeping C4 concurrent latency at 258.0 ms vs 1,238.8 ms (4/4 reuse). GB10 B (`spark-b`) recurrent/hybrid verification (B2 fix) confirmed zero multi-turn regression and 1/4 -> 4/4 concurrent branch reuse: Qwen4 35B Q8_0 C1 8.53 -> 8.46 s, C4 15.84 -> 9.64 s (conc 7.32 -> 1.20 s, 6.10x); Qwen3.8 Flash Next IQ3_XXS C1 16.31 -> 16.17 s, C4 32.66 -> 17.80 s (conc 16.09 -> 1.62 s, 9.93x). Track A `--spec-type history` on GB10 B also beat llmp on both models: Qwen4 61.84 vs 59.23 tok/s (+4.4%) and Qwen3.8 Flash Next 35.11 vs 34.50 tok/s (+1.8%). `test-server-component` passed (73 tests, 370 assertions, 0 failures).

### Phase 2 adaptive drafter width and concurrency speed policy (Slice 4, Items 1 and 5)

Adapted the owner's `src/execution/acceptance_profile.h`, `src/execution/draft_schedule.{h,cc}`, `src/execution/speed_policy.h`, `src/execution/adaptive_wave_mode.h`, and `src/engine/adaptive_draft.{h,cc}` from llmp `85c074541000ec604b7f994df94511bbf396eab6` under MIT (D-006). Raises the default `draft.n_max` ceiling to 7 for parallel block drafters (`DFLASH`, `DFLASH2`, `DSPARK`, `LILICORR`) when `--spec-draft-n-max` is not explicitly set (keeping 3 for autoregressive drafters), honors per-wave `dp.n_max` across all learned drafters, and attaches `common_verify_width_selector` (and `common_adaptive_draft_controller` above depth 15) strictly to all-learned drafter configurations (leaving `history`, `ngram-*`, and mixed configs untouched for Slice 5).

Qualified in 4-block mirrored ABBA on GB10 A (`spark`, vs `5beb82fbe`), RTX 3080 Ti, and non-CUDA CPU (`--device none`, D-004, vs `5d173fa71`):

| Host and workload | Before tok/s | Candidate tok/s | Ratio [95% CI] |
| --- | ---: | ---: | --- |
| GB10 A Qwen3.8 27B DFlash2 C1 | 21.52 | 28.90 | 1.343x [1.286, 1.402] (16/16 exact) |
| GB10 A Qwen3.8 27B DFlash2 C4 | 36.60 | 42.66 | 1.166x [1.034, 1.314] |
| GB10 A Gemma 4 26B MTP C1 greedy | 74.44 | 80.36 | 1.080x [1.073, 1.086] |
| GB10 A Gemma 4 26B MTP C1 sampled | 73.41 | 81.73 | 1.113x [1.042, 1.189] (+31.8% vs llmp 62.02) |
| GB10 A Gemma 4 26B MTP C4 greedy | 121.28 | 131.36 | 1.083x [1.069, 1.097] |
| RTX 3080 Ti Gemma 4 E2B MTP C1 greedy | 306.56 | 305.81 | 0.9975x [0.9818, 1.0135] (16/16 exact) |
| RTX 3080 Ti Gemma 4 E2B MTP C1 sampled | 313.86 | 318.84 | 1.0156x [0.9859, 1.0463] |
| RTX 3080 Ti Gemma 4 E2B MTP C4 greedy | 465.40 | 490.78 | 1.0523x [0.9354, 1.1838] |
| CPU (`--device none`) Gemma 4 E2B MTP C1 (12 blocks) | 9.80 | 9.73 | 0.9929x [0.9817, 1.0042] (48/48 exact) |

`test-speculative-schedule` and `test-history-draft` passed.

### Phase 2 tool-call and grammar backend-sampling fast path (Slice 2, Item 7)

Fork implementation inspired by llmp `85c074541` (`docs/tool-calls.md`, `src/chat/tool_sampling.*`, `src/runtime/llm_generation.cc`; no XGrammar dependency; MIT). Adds per-sequence `llama_set_seq_needs_logits` with span-coalesced per-output-row async raw-logits D2H readback (preserving CUDA graphs without toggling `llama_set_sampler`), keeps `--backend-sampling` enabled when `grmr`/`rbudget` are attached, validates greedy backend argmax in O(1) against active grammars before falling back to host `chain_cpu`, handles lazy-grammar triggers mid-speculative-verify, and wires non-server `common_init_from_params` callers safely.

Qualified in 4-block mirrored ABBA on RTX 3080 Ti (vs `290af4715`), GB10 A screen, and non-CUDA CPU (`--device none`, D-004):

| Host and workload (`--jinja --backend-sampling`) | Before tok/s | Candidate tok/s | Ratio [95% CI] | Greedy match |
| --- | ---: | ---: | --- | ---: |
| RTX 3080 Ti Gemma 4 E2B tool auto (`grammar_lazy`) | 232.5 | 252.1 | 1.086x [1.025, 1.151] | 8/8 |
| RTX 3080 Ti Gemma 4 E2B JSON schema (active) | 238.8 | 253.1 | 1.061x [1.029, 1.093] | 8/8 |
| RTX 3080 Ti Gemma 4 E2B mixed C2 | 423.8 | 459.4 | 1.085x [1.015, 1.160] | 8/8 staggered |
| RTX 3080 Ti unaffected controls (`--backend-sampling` off) | - | - | 1.000x-1.012x | - |
| GB10 A Gemma 4 26B MXFP4 tool auto (screen) | 50.46 | 53.00 | +5.0% (-121.7 ms) | 8/8 |
| CPU (`--device none`) Gemma 4 E2B Track D | - | - | PASS | 2/2 |

`test-sampling`, `test-reasoning-budget`, and `test-backend-sampler --test test_grammar_readback` passed.

### Phase 2 cost-gated drafter and history arbitration (Slice 5, Item 4)

Adapted the owner's `src/engine/decoding.h` / `src/engine/decoding.cc` drafter-plus-history arbitration and post-drafter suffix chaining from llmp `85c074541000ec604b7f994df94511bbf396eab6` under MIT (D-006). When `--spec-type` combines `history` with a learned drafter (`draft-dflash2`, `draft-mtp`, etc.), rotates the learned drafter ahead of `history`, evaluates cost-gated atomic wave preemption (`common_draft_cost::preempt`, including when the learned drafter pauses at width 0 and with uniform multi-slot trimming), runs post-drafter suffix chaining (`common_draft_cost::chain`) for block drafters and single-slot AR drafters (`block || active == 1`), splits acceptance attribution between learned and history tokens (`observe_draft`), and keeps `n_outputs_max_per_seq` scoped to block drafters while sizing draft `n_batch`/`n_ubatch` for history catch-up.

Qualified in 4-block mirrored ABBA on GB10 A (`spark`), RTX 3080 Ti, and non-CUDA CPU (`--device none`, D-004):

| Host and workload | Learned tok/s | +History tok/s | Ratio [95% CI] | Greedy match |
| --- | ---: | ---: | --- | ---: |
| GB10 A Qwen3.8 27B DFlash2 Track A C1 (no-thinking) | 31.26 | 44.88 | 1.436x [1.383, 1.490] | 40/40 |
| GB10 A Qwen3.8 27B DFlash2 Track B C1 | 26.85 | 28.57 | 1.064x [0.969, 1.169] | - |
| GB10 A Qwen3.8 27B DFlash2 Track B C4 | 42.39 | 42.62 | 1.005x [0.987, 1.024] | - |
| GB10 A Gemma 4 26B MTP Track A C1 (no-thinking) | 76.68 | 116.00 | 1.513x [1.505, 1.521] | 40/40 |
| GB10 A Gemma 4 26B MTP Track B C1 | 79.60 | 79.01 | 0.993x [0.988, 0.997] | - |
| GB10 A Gemma 4 26B MTP Track B C4 | 130.77 | 132.06 | 1.010x [0.954, 1.069] | - |
| RTX 3080 Ti Gemma 4 E2B MTP Track A C1 (no-thinking) | 377.11 | 576.94 | 1.530x [1.520, 1.540] | 40/40 |
| RTX 3080 Ti Gemma 4 E2B MTP Track B C1 | 366.69 | 352.45 | 0.961x [0.949, 0.974] | - |
| RTX 3080 Ti Gemma 4 E2B MTP Track B C4 | 579.11 | 575.33 | 0.994x [0.966, 1.021] | - |
| RTX 3080 Ti MTP-only controls C1 / C4 (vs `f219a1533`) | - | - | 0.999x / 1.004x | 16/16 (C1) |
| CPU (`--device none`) Gemma 4 E2B MTP Track A C1 | 20.2 | 21.7 | 1.068x [0.936, 1.219] | 8/8 |

`test-speculative-schedule` and `test-history-draft` passed on both workstation and GB10 A. Note: on default-thinking AR MTP Track B C1, suffix chaining on short reasoning quotes causes a small opt-in dip (-0.74% GB10 A, -3.9% RTX E2B) while prose improves and Track A gains +51.3% to +53.0%; default `draft-mtp` (without `,history`) is unaffected (0.999x/1.004x).

### Phase 2 distribution-exact sampled speculation (Item 6, already upstream)

Upstream `fast` already implements exact rejection sampling (`common_sampler_sample_and_accept_n_rejection`, `--spec-draft-sampling probabilistic`) without needing a new port. In the Phase 2 closing matrix on GB10 A Gemma 4 26B MXFP4 (`26B-B1s`, temp 0.7, top_p 0.95), `fast` reached 75.4 tok/s vs `master` 64.3 tok/s (1.172x) and `llmp` 60.3 tok/s (+25.0%). Upstream's `test-speculative-rejection-sampling` has an O(V^2) CPU scan over full-vocab dense `q` in `common/sampling.cpp`, so 5,000 trials on Qwen3-0.6B (152k vocab) exceeds several hours and was not run to completion; real inference uses top-k/top-p filtered `q`.

### Phase 2.5 Pass 1 (broad CUDA coverage, D-028)

Following the M1 two-phase flow (Pass 1 fast big-win merge pass with dual review; Pass 2 quality/correctness fixes and full closing qualification):

| Slice / Item | llmp source (`25810e61a`, MIT on port) | Fork change and Pass 1 verification |
| --- | --- | --- |
| Slice 1 (`akvgroup`) | `src/kernels/ggml/{kv_quant_rope.cu,kv_quant.cuh}` | Fused `ROPE + VIEW + SET_ROWS` and 5-op `RMS_NORM + MUL + ROPE + VIEW + SET_ROWS` into `Q8_0`/`Q4_0` KV caches (`NORMAL`/`NEOX`/`MROPE`/`IMROPE`, `F32`/`BF16`, `I64`/`I32`, `freq_factors`, `n_offs`, YaRN). RTX 3080 Ti: `test-backend-ops` 100% pass (`ROPE`, `SET_ROWS`, `ROPE_SET_ROWS`, `RMS_NORM_MUL_ROPE`) + `compute-sanitizer` memcheck/racecheck 0 errors; 1-chunk PPL exact match; `LLAMA_ATTN_ROT_DISABLE=1` Llama-3.2-1B `q8_0` pp2048 1.0076x, C4 tg2048 1.0028x. Pass 2: evaluate Hadamard KV rotation interaction and fast-math quantize / `nchannels==1` decode tuning. |
| Retired (`akv`) | `src/kernels/ggml/fattn_vec_quant.cu` | Screened on GB10 B (`spark-b`): `test-backend-ops -o FLASH_ATTN_EXT` 4795/4795 pass, but 2-block ABBA on `Qwen3-8B-Q4_0` `q8_0` KV regressed decode at all concurrencies (`C1 -1.11%`, `C2 -2.53%`, `C4 -4.99%`) because `fast`'s native `dp4a` `flash_attn_ext_vec` is already 21.7% faster (`117.5` vs `143.0 us`). Retired; uncovered 1-warp-per-head `flash_attn_combine_results` (`3.1` vs `26.1 us`) follow-up. |
| Slice 2 (`nvdense` + `nvmoe`) | `src/kernels/ggml/nvfp4_grouped_mma.cu` (`MIT AND Apache-2.0`, owner's non-CUTLASS portion MIT on port; `decode_nvfp4.cu` superseded) | Vectorized `ggml_cuda_mmq_load_tiles_nvfp4` (u32 scale load + `float4`/`int4` SMEM stores) + capability-gated native Blackwell `mmq-nvfp4-experts.cuh` (no CUTLASS, D-012). RTX 3080 Ti: `llama31-8b-nvfp4` 3-block ABBA `pp2048` +3.94% (`1.0394x [1.0374, 1.0414]`), `tg2048` `1.00003x`, `wall2048` +2.52%; `test-backend-ops` 100% pass + `compute-sanitizer` 0 errors; `sm_121a` compile clean. Pass 2: run `nvmoe` runtime tests and speed screen on GB10. |
| Slice 3 (`vrouted`) | `src/kernels/ggml/vecq.cu` (`DotMulti`, `25810e61a`, MIT under D-006; extended to `IQ4_XS`, `IQ1_S`, `Q2_0`) | Hoisted `mmvq_moe_dot_multi` for grouped routed MoE decode (`n = 2..4`), unpacking each weight block once across `pass` activations. Enabled on 10 newly specialized types (`IQ2_XS`, `IQ3_XXS`, `IQ3_S`, `IQ1_S`, `IQ4_XS`, `Q2_0`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`) alongside the 6 existing `grouped_c1` types (16 total; unspecialized `Q4_0`/`Q4_1`/`Q5_0`/`IQ1_M` excluded, and `IQ4_NL` excluded after RTX 3080 Ti A/B/C split on `gemma-4-26B-A4B-it-UD-IQ2_M` isolated a `-1.79%` C4 loss to short-`k` `IQ4_NL` ballot overhead: `377.43` base -> `378.16` without `IQ4_NL` [`+0.19%`] -> `370.68` with `IQ4_NL`). Guarded `pass == 1` with `if constexpr (grouped_c1)`, preserved `__launch_bounds__` = 5 for `grouped_c1` (`4` for newly enabled `pass == 4`, zero `STACK` spills across all `pass == 4` kernels), and shared `mmvq_moe_is_low_bit`. RTX 4080 SUPER (`wsl`): `Inkling-2-Mini-GSQ-RCO-IQ3_S` C2 `+1.37%` / C4 `+1.80%`. RTX 3080 Ti: `test-backend-ops -b CUDA0 -o MUL_MAT_ID` `1840/1840` pass. Pass 2: screen `vrouted` on GB10 + other IQ checkpoints and evaluate `IQ4_NL` long-`k` gating. |
| Slice 4 (`0031` + `finalrows`) | `third_party/patches/ggml/0031-llmp-lightning-indexer-qtiled.patch` (register-K F16-only rework, MIT on port per D-006); `src/components/step.cc`, `src/engine/component_source.cc` (`25810e61a`) | Q-resident, register-K Tensor-Core `lightning_indexer_kernel_mma_regk` (`N_HEAD in {16,32,64}`, aligned `F16` keys, `n_batch >= 32`, `turing_mma_available`, preserving `F8_E4M3` fallback) + DeepSeek V4 final-layer `state_only` path on `n_outputs == 0` prompt chunks (preserves all KV/HCA/CSA/LID state writes, skips Q/attention/O/FFN/LM head). GB10 B (`spark-b`): `test-backend-ops -o LIGHTNING_INDEXER` 292/292 pass; op perf at `kv=4096, nb=512`: 2.79x (`nh=16`), 3.31x (`nh=32`), 3.26x (`nh=64`), `nb=1` 1.0025x-1.0073x; 4-layer `ds.gguf` `depth=8192, ub=512` 2-block ABBA `0031` +0.44% pp, `finalrows` +5.14% pp (+5.61% combined), greedy output byte-exact. Pass 2: full DeepSeek-V4-Flash NLL/speed qualification and extend `finalrows` to `gemma4`/`qwen4exp`. |
| Slice 5 (`speech`) | `src/kernels/ggml/media_ops.cu` (`ConvGemmKernel<true, 64>`, `25810e61a`, MIT under D-006) | Polyphase implicit-GEMM F32 64x128 `conv_transpose_1d_gemm_kernel` (`ic >= 16`, `oc >= 16`, `s0 <= 32`, `k <= 64`, `INT_MAX` bounds). GB10 A (`spark`) & RTX 3080 Ti: `test-backend-ops -o CONV_TRANSPOSE_1D` 118/118 pass; Kokoro 4/4 byte-exact WAV hashes; GB10 A quiet `--gpu` 2-block ABBA end-to-end Kokoro `1.1806x` (+18.1%, up to +25.7% on `garden`). Note: donor patch `0033` skipped (llmp precision-enclosure hook, not a speed opt). |
| Slice 6 (`casts`) | `src/kernels/ggml/ops.cu` (`Copy4dDim0ToF16Vec4Kernel` / `F32ToF16ContigVec4Kernel` / `F16ToF32Vec4Kernel`, `25810e61a`, MIT under D-006) | Vectorized `float4 <-> half2/nv_bfloat162` contiguous casts and 3D-grid dim-0-contiguous `F32 -> F16/BF16` casts (`cpy.cu`, guarded on alignment, strides, and minimum block parallelism). GB10 A & RTX 3080 Ti: `test-backend-ops -o CPY` 286/286 pass; vision projectors 2/2 byte-exact (`max_abs=0, worst_cosine=1`). Pass 2: run quiet `--gpu` projector ABBA on GB10 A. |
| Slice 7 (`encskip`) | `src/kernels/ggml/{fattn_owner_range.cuh,fattn_owner_kernel.cuh,stateless_attn.cu}` (`25810e61a`, MIT under D-006) | Stream-K masked-tile skipping (`flash_attn_range_stream` in `fattn-range.cuh` + `fattn-common.cuh`) for short packed batches (`Q->ne[1] >= 2*FATTN_KQ_STRIDE`, `n_kv_cols - Q->ne[1] < FATTN_KQ_STRIDE`) with `groups_per_kv` GQA indexing. GB10 A & RTX 3080 Ti: `test-backend-ops -o FLASH_ATTN_EXT` 4795/4795 pass on GB10 A (6/6 targeted on RTX); EmbeddingGemma2 5/5 byte-exact. Pass 2: quiet `--gpu` EmbeddingGemma2 + decoder `pp512` ABBA and packed-doc tests. |
| Retired (`fa-combine`) | `src/kernels/ggml/fattn_vec_quant.cu` (`QuantDecodeCombineKernel`, `25810e61a`) | Root-caused the GB10 `26.1 us` vs `3.1 us` `nsys` gap to PDL overlap accounting (`fattn-vec.cuh:86` launches combine early via `ggml_cuda_pdl_lc()`). Pure combine time on RTX 3080 Ti is `2.70 us` and end-to-end `Qwen3-8B-Q4_0` `q8_0` KV decode was flat (`-0.25%`/`-0.13%`/`+0.06%`). Reverted under D-018. |
| Slice 8 (`finalrows-general`) | `src/components/step.cc`, `src/engine/component_source.cc` (`25810e61a`, MIT under D-006) | Extended `final_state_only` on `n_outputs == 0` prompt chunks to `gemma4` (also skipping trailing `!has_kv(il)` KV-shared layers), `qwen4exp`, `deepseek2`, `qwen35`, and `qwen35moe` (host-side graph optimization benefiting all backends, D-004). RTX 3080 Ti: exact 32/32 greedy parity across Gemma 4 E2B, Gemma 4 26B IQ2_M, Qwen3.5-4B, and GLM slice; 3-block ABBA `depth=4096, ub=512` pp gains: Gemma 4 E2B **+7.11%**, Gemma 4 26B IQ2_M **+2.10%**, GLM slice **+2.67%**, Qwen3.5-4B **+1.40%**. Pass 2: runtime verification on `qwen4exp` / `qwen35moe` on GB10 and shared `build_attn_store` helper cleanup. |
| Slice 9 (`relay`) | `src/engine/step_transaction.cc`, `src/runtime/service_cohort.cc` (`25810e61a`, MIT under D-006) | Host-GPU steady-state decode overlap in `tools/server/server-context.cpp` (zero CUDA types, D-004; gated on GPU offload): submits step `t+1` asynchronously before running step `t` detokenization/SSE emission, and skips per-step `yield_to_queue()` futex round-trip on relayed steps, with clean rollback on recoverable `llama_process` `ret == 1/2`. RTX 3080 Ti: `test-server-component` 73/73 pass; `nsys` dead-GPU gap `266.0 -> 169.5 us` (within `3.5 us` of `llama-bench`); 3-block ABBA improved **8/8** configs by **+1.62% to +1.86%** (`Q3 C1 def +1.86%`, `E2B C1 bs temp-only +1.84%`, `Q3 C4 bs +1.70%`, `E2B C4 bs +1.62%`); exact parity on `plain`, `stop`, `eos` (64/64), `c4`, `cancel`, and `/metrics`. Pass 2: 4-block GB10/RTX gate and chat stop-string coverage. |
| Slice 10 (`ssm` + `short`) | `src/kernels/ggml/{ssm_chunked.cu,llmp_ops.cu}` (`25810e61a`, MIT under D-006) | Vectorized `ssm_scan_f32_group_vec4_128` for aligned `d_state == 128` Mamba-2 scans (warp-broadcast `dt`/`dA` via `ggml_cuda_shfl`, guarded `__ldcs`/`__stcs`), tiled prefill/tail `ssm_conv_state_{prefill,tail}_f32` for `n_t > 32` with optional bias+SiLU in `ssm-conv.cu`/`fusion.cu`, and fused LFM2 kernel-size-3 gated short-conv `ssm_conv_gated_state_{decode,prefill,tail}_f32` (`MUL(b,x) -> TRANSPOSE -> CONCAT -> store -> SSM_CONV -> MUL(c,conv)`). Prefill/tail kernels synchronize PDL without early launch completion so in-place `state == store` cannot race. GB10 B measured gains: `Nemotron-Nano-9B-v2` pp `+2.92%`..`+5.53%`, `LFM2.5-8B-A1B` tg `+1.56%`..`+2.00%`. |
| Slice 11 (`v4k`) | `src/kernels/ggml/vecq.cu` (`25810e61a`, MIT under D-006) | Discrete-GPU (`dev.type != GGML_BACKEND_DEVICE_TYPE_IGPU`, keeping upstream `#16308`/`#15034` `integrated = false` intact) independent-warp K-quant dense decode `mul_mat_vec_q_dense_warp_rows` (`Q4_K`/`Q5_K`/`Q6_K`, `ne11 = 1..3` so `ne11 == 4` stays on Ampere INT8 MMA `ggml_cuda_vkm`, `rows=2`, `nwarps=4`, fused GLU via `ggml_cuda_should_fuse_mmvq_glu_dense` gated on Volta+, `ggml_cuda_should_use_mmvq`, default `SWIGLU_OAI` params, and pre-pad `INT32_MAX/8` bounds; `#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_CUDA_FORCE_CUBLAS)`). RTX 4080 SUPER (`wsl`): `MUL_MAT` `3060/3060`, `MUL_MAT_FUSION` `1996/1996` pass; Gemma 4 E2B IT Q4_K_M 2-block ABBA (`depth=4096, gen=256`): `C1` **+2.33%** (`254.54 -> 260.44`), `C2` +0.17%, `C4` +0.42%. RTX 3080 Ti: `MUL_MAT` `330/330` and `MUL_MAT_FUSION` `219/219` pass (`q4_K|q5_K|q6_K`); Gemma 4 E2B IT Q4_K_M 2-block ABBA (`-npp 1024 -ntg 128`): `C1` warm **+5.60%** (`267.58 -> 282.56`), `C2` **+3.00%** (`499.39 -> 514.38`), `C4` restored to `ggml_cuda_vkm` (eliminating `-1.04%` `ne11 == 4` regression). Pass 2: verify wide-K (`K >= 4096`) Q4_K/Q5_K/Q6_K models and NLL. |
| Slice 12 (`d5k` + `r4k`) | `src/kernels/ggml/{q4k_q80_int8_mma_common.cuh,q4k_q80_int8_mma.cu,q5k_q6k_int8_mma.cu}` (`25810e61a`, MIT under D-006; credits `The ggml authors` for `unpack_q4k_scales` layout) | Async `cp.async` INT8 MMA kernels in `mmq-k-async.cuh` for routed `Q4_K` (`kStagesY=3`, `J_best in (64,128]`), dense+routed `Q5_K` (`kStagesY=2`), and dense+routed `Q6_K` (`kStagesY=2, kRowXBytes=240`), with `__align__(16)` SMEM, `GGML_CUDA_RESTRICT`, and `nchannels_y/nsamples_y <= 65535` bounds. Gated on `dev.type == GGML_BACKEND_DEVICE_TYPE_IGPU` (keeping Slice 7's dense `mul_mat_q6_K_async` fallback for discrete GPUs). RTX 3080 Ti (`sm_86`, 101 KB smem -> 1 block/SM): ungated `mmq_k_async` passed `MUL_MAT` `332/332`, `MUL_MAT_ID` `227/227`, `MUL_MAT_FUSION` `219/219` (`q4_K|q5_K|q6_K`), and regressed in interleaved ABBA on all five paths (dense `Q5_K` `-7.42%` to `-23.34%`, `test-backend-ops` `4096x512x14336` `724.61 -> 823.85 us`; dense `Q6_K` `n=128` `-2.12%`; routed `Q4_K` `E=8/4 n=384` `-15.46%` / `E=32/4 n=768` `-13.58%`; routed `Q5_K` `E=8/4 n=384` `-19.61%` / `E=32/4 n=768` `-8.97%`; routed `Q6_K` `E=8/4 n=384..1024` `-27.13%` to `-40.13%`; `gemma-4-E2B-Q4_K_M` `pp2048` `30425.99 -> 30004.42 t/s`). After `IGPU` gating + Slice 7 `Q6_K` restore: all 3 `test-backend-ops` suites pass and all 18 dense/routed ABBA cases on RTX 3080 Ti match baseline (`0.999x` to `1.007x`). Pass 2: record GB10 A verification/speed numbers and full-model NLL. |
| Slice 13 (`inkgate` + `inkbias`) | `llmp` `c252511d0` / `25810e61a` (MIT under D-006) | Tiled 64x64 `loop_ctrl_up_tiled_f32` fusion (`MUL_MAT -> TANH -> MUL -> SUB -> MUL_MAT -> TANH -> MUL -> ADD`, `rows >= 5`, `rank <= 512`, Ampere+ perf gate per D-015) and deferred factored relative-position FlashAttention `fattn_bias_factored` (`PAD -> MUL_MAT -> SUB -> FLASH_ATTN_EXT`, `q->ne[1] >= 32`, `k->ne[1] <= 2048`, `carry.factored_attn` tracking + 16B `dst` alignment + scheduler alloc deps, Ampere+ perf gate). RTX 4080 SUPER (`wsl`): `Inkling-2-Mini-GSQ-RCO-IQ3_S` **+3.95%** pp1024, **+3.30%** pp4096, **+2.64%** pp8192, delta NLL `-0.000649` nats/tok. RTX 3080 Ti (`sm_86`): `test-backend-ops` fusion ON `LOOP_CTRL,LOOP_CTRL_UP,REL_ATTN,SHORT_CONV,DEPTH_MIX,REL_BIAS` **196/196** pass (incl. `no_sinks`, `intervening`, `inplace`); fusion OFF (`GGML_CUDA_DISABLE_FUSION=1`) **114/114** pass without `SHORT_CONV` and **76/76** `SHORT_CONV` `K=4` pass (unfused `ssm-conv.cu:474` rejects `K != {2,3,4,5,7,9,15}`); `FLASH_ATTN_EXT -p n_bins=` **56/56** pass; standalone CUDA0 OOB `bias_idxs` (`-1`, `n_bins`, `n_bins-1`) fused vs unfused `n=99840` `max_abs=1.004e-05` (CPU `ops.cpp:9140` asserts in-bounds). |
| Slice 14 (`d40`) | `src/kernels/ggml/{q4k_q80_int8_mma.cu,q4k_q80_int8_mma_common.cuh}` (`25810e61a`, MIT under D-006) | Dense `cp.async` INT8 MMA kernel (`mmq-q40-async.cuh`, `BK_X=256`, 3 Y stages, `ncols_dst >= 512`, `K % 256 == 0`) for `Q4_0` and `Q4_1`, reusing `cp_async_cg_16<0>` / `ggml_cuda_cvta_generic_to_shared` and `mmq_k_async::common_async_ok` (extended with defaulted `row_qk = QK_K`, passed `QK4_0`), with `__align__(16)` SMEM, `GGML_CUDA_RESTRICT`, `info.smpbo < kSmem`, `AMPERE_MMA_AVAILABLE && CP_ASYNC_AVAILABLE`, and `int64_t` grid/offset bounds. Gated on `info.type == GGML_BACKEND_DEVICE_TYPE_IGPU` (matching Slice 12; `phase-1-inventory.md:68` recorded RTX E `Q4_0` T512 `0.923x` regression for this 1-block/SM kernel). GB10 A measured gains: `gemma-4-12b-it-qat-q4_0` pp512 +8.48% / pp2048 +13.00% / pp4096 **+20.19%**, `Qwen3-8B-Q4_0` pp512 +12.07% / pp2048 +14.06% / pp4096 **+20.18%**, `tg128` flat. RTX 3080 Ti (`sm_86`): Step A ungated `MUL_MAT -p "type_a=q4_0|type_a=q4_1"` **231/231** pass (`nsys` confirmed 4 `Q4_0` + 4 `Q4_1` launches of `mul_mat_q4_legacy_async` on the 8 new partial-tail / `k=256` / batched-broadcast / `test_mul_mat_pos` cases); Step B `IGPU`-gated **231/231** pass. |
| Retired (`d5`, `d3k`, `di4`, `rmerged`/`IQ1_S`/`IQ1_M`, `0008` D192; `d2k` deferred) | `src/kernels/ggml/{q4k_q80_int8_mma.cu,q2k_q3k_int8_mma.cu,iq4_int8_mma.cu,mul_mat_q.cu}`, `third_party/patches/ggml/0008-llmp-fattn-d192.patch` (`25810e61a`) | GB10 A (`spark`, `sm_121a`, 3-block ABBA pure-kernel) audit: `d5` (`Q5_0` dense unfused `0.880x` `n512` / `0.970x` `n4096` / `0.968x` `gu n4096`, no archived dense `Q5_0` model; `Q5_1` dense `0.930x` `n512` / `1.048x-1.049x` `n4096`, no archived dense `Q5_1` model, and Gemma 4 26B routed `Q5_1` down `k=704` ineligible `k % 256 != 0`); `d3k` (`Q3_K` slower on all unfused shapes: `0.862x` `n512`, `0.939x` `n4096`, `0.873x` `gu n4096`, `0.896x` `dn n4096`, `0.983x` routed `n4096`); `di4` (`IQ4_XS` `0.766x` `n512` / `0.878x` `n4096` / `0.898x` `gu n4096` / `0.907x` routed; `IQ4_NL` `0.708x` `n512` / `0.840x` `n4096` / `0.870x` routed); `rmerged`/`IQ1_S`/`IQ1_M` (neither `fast` nor `llmp` has an async MMA or fused pair kernel for `IQ1_S`/`IQ1_M`; no archived GB10 A model uses the remaining 8 `IsMulMatIdQPairGluQ8Type` types for routed gate/up; `IQ2_XS` noted as low-priority future item); `0008` D192 (`fast` already supports grouped `192/128` for `ncols2 in {8,16}`; zero native `192/192` callers in archived models, prior trials regressed decode `0.943x` C1 / `0.795x` C4 GB10 and missed NLL `+0.004261` GB10). `d2k` (`Q2_K` dense/routed) deferred: won `1.024x-1.101x` dense / `1.083x` routed (`1.216x` fused GLU), but flagged `rel_rms = 4.89e-4..7.07e-4` (needs NLL/FP64 check) and no archived dense `Q2_K` model (DeepSeek routed `Q2_K` down already covered by `mul_mat_q2_K_down`). |
| Retired (`biased-attn`, `0029` `dadd`) | `llmp` `25810e61a` (`0029` `dadd` / `biased-attn`) | Screened on RTX 4080 SUPER (`wsl`): `dadd` **+0.06%** (flat), `biased-attn` `+0.21 ms/tok` full-attn delta (~0.4-1.0% decode ceiling). Retired in Phase 2.5 Pass 1 (not ported). |
| Retired (`vwarp`, `vglupack`, `v40`, `vprep`) | `src/kernels/ggml/{mmvq_rows.cu,vecq.cu,mul_mat_q.cu}` (`25810e61a`) | Screened on RTX 4080 SUPER (`wsl`, 2-block ABBA `depth=4096, gen=256`): `vwarp` (`R=4, W=2` lm_head) flat/C4 `0.9977x`; `vglupack` (`VecQGluQ8Kernel`) lost 4/4 at C4 (`0.9907x` on Gemma 4 E2B, flat on Qwen3-8B); `v40` (`Q4_0` independent warps) lost `-4.3%` at C4 (`0.9572x`); `vprep` already 100% covered by `TAG_CONVERT_SCRATCH` (`640/640` Gemma 4, `631/631` Qwen3-8B). Retired. |
| Retired (`kda`) | `src/kernels/ggml/` (`KdaChunkKernel`, `25810e61a`, MIT under D-006) | Retired in Phase 2.5 Pass 1 (not ported). |
| Retired (`x-tqmma`, `v1`, `0033-llmp-conv2d-direct-f32.patch`) | `src/kernels/decode/decode_iq1.cu`, `third_party/patches/ggml/0033-llmp-conv2d-direct-f32.patch` (`25810e61a`) | Audited and retired in Phase 2.5 Pass 1 (not ported): `0033` is an llmp precision-enclosure hook (`ggml.conv2d.f32`, RE-119) rather than a speed optimization; `x-tqmma` and `v1` retired without porting (see [phase-1-inventory.md](phase-1-inventory.md) and [ternary.md](ternary.md)). |
| Pass 2 Fix 1 (`fa2-gqa`) | `ggml/src/ggml-cuda/fattn.cu` (`ad45a5586` regression fix) | Skip ungrouped `flash_attn_prefill` on discrete GPUs (`dev.type != GGML_BACKEND_DEVICE_TYPE_IGPU`) when `gqa > 1 && (gqa & (gqa - 1)) == 0` (where regular `mma_f16` groups GQA heads with 0% padding waste), guarded inside `Q->ne[1] >= 128`. Keeps `gqa == 1` (-40%..-45% faster) and non-power-of-2 GQA (e.g. `gqa=3` causal -10.5% faster), while cutting `gqa=2,4,8` latency by **25.0%–33.8%** on RTX 3080 Ti (`sm_86`) and **23.0%–34.5%** on RTX 4080 SUPER (`sm_89`). RTX 3080 Ti 3-block ABBA: `Qwen3-8B-Q4_0` `pp4096` **+1.85%** (`5278.16 -> 5375.63 t/s`, zero overlap), `gemma-4-E2B-Q4_K_M` `pp2048` **+2.82%** (`11352.81 -> 11672.52 t/s`, zero overlap). |
| Pass 2 Fix 2 (realloc + q4k/q6k-igpu) | `ggml/src/ggml-alloc.c`, `ggml/src/ggml-backend.cpp`, `ggml/src/ggml-cuda/fusion.cu`, `ggml/src/ggml-cuda/mmq.cu`, `src/llama-context.cpp` | (1) Dual-plan compute-buffer reservation (`ggml_gallocr_swap_plan`/`ggml_gallocr_clear_alt_plan`, `ggml_backend_sched_reserve_alt`) preserving `max(cur_chunk_size, new_chunk_size)` across chunks for `final_state_only` zero-output pp graphs on the 7 implementing decoder arches (`deepseek2`, `deepseek4`, `deepseek41`, `gemma4`, `qwen35`, `qwen35moe`, `qwen4exp`), clearing both plans on OOM and alt on single-backend auto-reserve, separating `counts_changed` from `backend_ids_changed`, and resetting on `n_copies > 1`. (2) Made `ggml_cuda_fusion_add_alloc_deps` invariant to `MMVQ_MAX_BATCH_SIZE` (`mul_mat_pair`, fused `ADD+RMS_NORM+MUL`, fused `Q4_K`/`Q5_K`/`Q6_K` GLU) so 2-8 token verify batches keep constant `n_dep_nodes`. (3) Gated `try_mmq_q4_K_async` and `try_mmq_q6_K_async` to `GGML_BACKEND_DEVICE_TYPE_IGPU` (matching Slice 12). RTX 3080 Ti: `GGML_SCHED_DEBUG_REALLOC=2` 0 reallocs on 4 models; `gemma-4-E2B` `pp2048` **+9.3%**, `pp4096` **+10.2%**, `tg128` **+8.5%**; `nemotron` `pp2048` **+1.7%**, `tg64` **+1.4%**. |
