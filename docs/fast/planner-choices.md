# Planner choices behind the phase 1 inventory

Read the [execution comparison](execution-rules.md) first. These tables are a lookup by source name for llmp `3c1be7502`. They also cover the same names at `465aed169`. The field lists and rewrite order were checked at both commits. Implementation bodies and runtime settings can change independently.

A rule can remove later work, require another rule or create an opportunity for one. A registry entry, an implementation and a launch are different units. Do not combine these counts with the [26 patches and 122 route labels](phase-1-inventory.md), or use a fraction of entries as speed progress.

## Policy and device selectors

The tables cover all fields of `Policy` and `ProductPolicy` in `src/planner/policy.h` and `DeviceChoices` in `src/kernels/ggml/plan_step.h`. Some fields carry the result of a previous choice. They are not independent speed switches. Check the effective values in the serving, graph and backend code.

| Structure | Fields | Decision | What to compare |
| --- | --- | --- | --- |
| `Policy` | `enabled`, `disabled`, `rules` | Mapping and step | Apply the model, context, slot, segment and row rules before matching. Fork graphs and opt-in server switches set local behavior. |
| `Policy` | `max_decode_rows`, `vector_rows`, `row_invariant` | Small batches | A one-row, joined or verification step can reach a different family. Compare MMVQ, MMQ and guarded rows separately. |
| `Policy` | `ranks`, `products` | Priority | An implementation rank or product policy can prefer a decomposition or a pack. The CUDA node walk uses local priority. |
| `Policy` | `allow_lossy`, `numerical_candidates`, `numerical`, `active_stage`, `injected_numerical`, `injected_stage` | Numerics | Match declared formats and site-specific evidence. Missing qualification is a rejection. Keep any trial that changes math separate from a schedule-only change. |
| `ProductPolicy` | `compact_expert_min_rows`, `compact_experts` | Group and sort | The donor default is 256 step rows. Gemma expert mappings set 64. The fork also computes rows per expert for tile selection. These are different axes. |
| `ProductPolicy` | `pair_experts`, `pair_glu`, `pair_glu_q8`, `d2r_experts` | Routed projection | First choose compatible products, then a GLU with unique readers. A direct Q2_K down path preempts writing generic packed GLU output. |
| `ProductPolicy` | `dense_pair` | Reuse | Same-type quantized readers can share one transposed pack despite intervening operations. Check the writer barrier and compatible consumers. |
| `ProductPolicy` | `vector_floats` | Vector choice | Allow a small floating product to override ordinary MMF selection. Separate from selecting BF16 or I16 inputs. |
| `ProductPolicy` | `fp4_activations`, `mxfp8_activations`, `declared_fp4_inputs`, `declared_fp8_inputs`, `nvfp4_int8_activations`, `declared_fp4_decode` | Activations | The same weights can lead to different activation formats. Match the actual reader and arithmetic, including the decode override. |
| `DeviceChoices` | `selected`, `conv2d_tiled` | Source and convolution | A previously selected source or convolution tile can constrain lowering. Check the media consumer before counting a route. |
| `DeviceChoices` | `mul_mat`, `quant`, `dense_mmvq_shape`, `mmvq_row_footprint_ok` | Product family | Device selector, shape and row guards precede custom tiles. A tail can switch to a guarded vector kernel or block a pair. |
| `DeviceChoices` | `vector_fusible`, `float_product_fusion`, `vector_floats`, `vector_float_node`, `geglu_fusible` | Floating products | A node-specific selection and GeGLU permission can differ from general vector eligibility. Compare the branch and epilogue. |
| `DeviceChoices` | `quant_glu_fusible`, `pair_glu_fits`, `compact_relu2_q8_fits`, `q2_d2r_fits` | Quantized products | Device and layout checks restrict the requested gate pair, packed squared ReLU and direct down readers. Check producers and consumers together. |
| `DeviceChoices` | `flash_attn_vec256`, `flash_attn_fa2`, `wide_sparse_attention`, `wide_sparse_attention_node` | Attention | Logical attention can lower to FA2, wide sparse or a vector kernel. Check the mask, read length, head grouping and local override. |
| `DeviceChoices` | `row_invariant`, `fuse_norms`, `set_rows_group` | Scope of a fusion | Verify per-owner isolation, exact group identity and adjacent writes. The fork also needs valid graph uses and storage through the last consumer. |
| `DeviceChoices` | `ds4_hca`, `ds4_hca_fits`, `hc_post_experts` | DeepSeek | Token tiling and an HC post that reads expert results are independent choices. An HC prefill fusion does not cover decode. |

## Named entries

All 131 names in `src/planner/pattern.cc`, grouped by the question to ask. R0 through R4 identify rewrite rounds. Within a round the table in the source sets priority. Options, the store batch and the routing composite are separate. A route ID points to related work, including competing approaches and rejected trials. It does not assert that the fork implements the named rule.

The label (hit) marks a rewrite name recorded in at least one completed [example plan](execution-rules.md#completed-plan-examples). It covers only that decision, before physical lowering. Other names can still affect a plan, particularly options and batching. The list includes paths outside the supported model set so their absence is explicit.

| Donor entries | Related routes | Fork coverage or next comparison |
| --- | --- | --- |
| Option `narrow_final` | `finalrows` | Compare which rows reach the last block and head. The fork gathers on some graphs. ic524 selects the output rows before the last DeepSeek feed-forward block. The preceding attention still runs. |
| Option `layout_sinking`, R1 `cancel_transpose`, R0 `cancel_qkv_concat` | `casts`, `aout` | Compare producer strides and reads before a copy. io536 folds a specific DeepSeek transform. There is no shared pass across the trials. |
| Option `owner_bounded_roots`, `owner_padded_reads`, `owner_chained_masks`, `owner_solo_prompts`, `owner_row_invariant` | `aowner`, `x-sched`, `bands` | Owner-specific lengths, padding, mask joins, solo prompts and row invariance belong to the multi-request plan. Test joined and separate batches. Single requests cannot settle this. |
| R0 `owner_attention`, R1 `owner_biased_attention` | `aowner`, `biased-attn` | Compare request grouping, offsets and biased masks. GGML splits by sequence and KV layout. A solo attention kernel says little about this choice. |
| Option `mla_expanded_prefill`, `mla_expanded_always` | `amla`, `amla-expand` | Expansion competes with latent attention before dispatch. gf526 expands for prefill and uses FA2. Always expanding is a diagnostic. |
| Option `rounded_indexer`, R0 `rounded_index_mask` (hit) | `asparse` | Separate the optional rounded index recipe from its mask substitution. Check actual selected rows before changing tile width. |
| R0 `state_bank_attention` (hit), `softmax_pool_compress` (hit) | `asparse`, `amqa` | Separate bank selection and compressed-state production from the later sparse or aliased KV read. A wider reader does not implement the producers. |
| R0 `rms_norm_rope_tail` (hit), `inverse_rope_grouped_mul_mat` (hit) | `aout`, `qnorm` | Check the rotated tail and grouping of the output projection. The copy and rotation trials cover only parts of this chain. |
| R0 `mean_pool_norm_rope_store` (hit), `block_sparse_attention` (hit), `prepared_head_gate` | `aqsa`, `akvstore`, `gates` | Check the pool, normalized store, selected keys and head gate independently. w420 and i420 keep GGML mask and store contracts. |
| R0 `interleaved_norm_rope` (hit), `rms_norm_mul_rope`, `rms_norm_mul_rope_sections` | `qnorm` | GGML has local norm and rotation fusions. Compare interleaving, sections, write stride and which projection can still share an input. |
| R0 `rope_store`, Batch `grouped_stores` | `akvstore`, `akvgroup` | A rotated write and a batch of writes are different decisions. Check storage, IDs and adjacency. gv535 pairs KV writes where mg433 still emits two. |
| R0 `rms_norm_mul` (hit), `rms_norm_mul_add` (hit) | `norm`, `normpost` | Local norm, weight and addition joins exist. Check for the next normalization, branch scale and sibling uses before crediting a chain. |
| R3 `rms_norm_prepare_fp8`, `rms_norm_prepare_fp4` | `normpack`, `nvscale`, `mx8` | Inspect the consumer encoding first. Existing shared Q8 input scratch is a different representation from FP8 or FP4 row preparation. |
| R0 `sinkhorn_hc_pre` (hit), `hc_post_flat_norm` (hit), R1 `sinkhorn_hc_corridor` (hit), `sinkhorn_hc_init_corridor` (hit) | `hcs` | Compare the separate and combined Sinkhorn stages, including the first layer. co538 and go538 test a corridor in different layout contexts. |
| R0 `hc_prep` (hit), `hc_mix` (hit), `hc_combine` (hit), R1 `hc_fold_inputs` (hit), R2 `hc_up_fold` (hit) | `hc` | Distinguish merged injection, separate projection, preparation, fold and merge. w420 and its variants target merged inputs. ip489 has separate injection. |
| R3 `hc_bf16_residual` (hit), Option `bf16_residual` | `hc-bf16`, `hc` | Inspect which edge is compact and the rounding point relative to normalization. c456 and nj510 are targeted BF16 carries. A BF16 gate is independent. |
| R0 `ple_mix` (hit) | `ple` | Check whether the model has per-layer inputs. An embedding lookup or convolution alone does not establish a fused mix. |
| R0 `gdn_conv` (hit), `gdn_gate_products` (hit), `gdn_gates`, `gdn_step` (hit), `gdn_norm_gate` (hit) | `gconv`, `gstep` | Check the history write, gate products, recurrence and output separately. GGML has existing partial fusions and the fork keeps its decode recurrence. |
| R1 `gdn_chunk` (hit), R2 `gdn_chunk_gate` (hit), R3 `gdn_chunk_bf16_out`, `gdn_chunk_bf16_out_fp8` | `gchunk` | The landed chunk follows stock MMA selection and C16 arithmetic. It does not imply the same chunk length, gate write or compact output and reader. |
| R1 `gdn_owners`, `ssm_owners` | `gstep`, `ssm`, `x-sched` | Compare joined state ownership, batch order and replay. A single-sequence fast path cannot cover multiple owners. |
| R0 `ssm_gate_norm`, R3 `ssm_gate_norm_bf16_out`, R1 `ssm_chunk`, R2 `ssm_scan_state`, `ssm_dt` (hit), R3 `ssm_scan_mul_a` | `ssm` | Keep the Mamba scan, dt, state and gate choices separate from GDN. The supported Mamba trial does not prove this full sequence. |
| R0 `kda_decay_gate` | `kda` | Check the Kimi gate and downstream recurrence. A GDN chunk match does not establish KDA eligibility. |
| R1 `dual_gate_proj_tanh_mix`, `short_conv_add` | `inkgate`, `inkconv`, `short` | Check Inkling dual projections and short convolution independently. im418 exercises a subset. Confirm bias, residual and loop graph first. |
| R1 `matmul_relu2`, `relu2` | `rrelu` | The squared activation can follow a product or stand alone. Check the input representation, route and down reader before timing packed activation. |
| R0 `moe_router` (hit), Option `biased_route`, `hash_route`, Composite `route_reduce` | `rroute`, `rreduce` | Compare routed scores, bias or hash, weight normalization and the reduction as one chain. Existing top-k and scale joins can cover different subranges. |
| R0 `moe_experts`, `routed_experts` | `rgroup`, `rwidth`, `rmx`, `nvmoe` | Separate whole expert selection from primitive MMQ or MMVQ lowering. Identify merged weights, compact IDs, scaled inputs and representation before picking a kernel. |
| R0 `moe_glu`, `grouped_glu` (hit), R2 `mul_mat_id_glu`, `mul_mat_id_add` | `rmerged`, `rlow`, `riqpair`, `rmxpack`, `vrouted` | Distinguish gate/up joins from activation and addition epilogues. Select by weight type and layout, then by actual per-expert work and row width. |
| R0 `moe_combine` (hit), R1 `grouped_down_combine` | `rjoin`, `rreduce` | Identify the shared branch, route weights and down consumers. j510 and nj510 cover a particular shared-branch layout. A route-only reduction leaves the join outstanding. |
| R1 `bf16_moe_down` (hit), R2 `bf16_moe_act_out` | `rbf`, `rjoin` | Select compact down and activation storage only with their readers. c456 and nq540 test related changes with different inputs. |
| R0 `mul_mat_glu` (hit), R1 `paired_glu_products`, R0 `glu_product` (hit) | `d40pair`, `d4kpair`, `dpack`, `dwrite` | Gate/up pairing, writing packed output, and packing during down are competing cuts. gv535 combines the Q4_K stages while mg433 takes separate dense paths. |
| R0 `product_add` (hit), `product_bias`, R1 `prepared_product_add` | `dadd`, `gates` | Compare final writes and preparation. A fused residual can prevent a later norm join. Check bias and single-reader conditions separately. |
| R0 `float_mul_mat_glu`, `float_mul_mat_add` | `vfloat`, `gates` | Verify MMVF, MMF or cuBLAS selection before adding a GLU or bias. Quantized routes do not cover floating weights. |
| R0 `prepared_inputs`, R2 `shared_q8_inputs` | `dshare`, `vprep` | Trace one activation to all its readers. Shared packing in mg433 and MMVQ scratch in GGML have narrower layout and lifetime conditions than a general rewrite. |
| R1 `vecq_inputs` (hit), R0 `grouped_vecq` (hit), `vecq_glu` (hit) | `v4k`, `vrouted`, `vglupack`, `vsib` | Check pack, routed group, siblings and GLU. The few-row pair and the single-token GEGLU in gv535 cover different widths. |
| R1 `block32_i16_product` (hit), R2 `shared_i16_inputs` (hit), R3 `prepared_i16_glu` (hit) | `vi16`, `v8` | Follow Q8_0 through I16 preparation and into the paired reader. An I8 pack or direct F32 dot gives different arithmetic. The combined recipes need a separate selector. |
| R1 `bf16_vector_product`, `bf16_vector_glu`, R2 `affine_sibling_products`, `bf16_sibling_products` (hit), R4 `bf16_stacked_siblings` (hit) | `vfloat`, `vfsib` | Check the input cast, affine terms and sibling eligibility after normalization. Same-type adjacent MMVQ pairing does not cover stacked floating products. |
| R0 `mxfp8_inputs`, `selected_mxfp8_inputs`, R2 `shared_fp8_inputs`, `shared_fp4_inputs`, `mxfp8_sibling_products` | `mx8`, `nvmoe`, `rmx` | Check the declared or derived activation format and device support. Native expert products in mg433 or gf526 can consume different activations. Do not presume numerical parity. |
| R0 `bf16_glu`, R3 `bf16_glu_inputs`, `bf16_dense_glu`, R2 `glu_bf16_out`, `glu_f16_out`, `norm_gate_f16_out` | `gates`, `dwrite` | Check the GLU and gate result dtype, following reader and rounding permission. Mixed output choices require a supported caller. |
| R3 `bf16_fp8_rows`, R1 `bf16_branch`, `bf16_inputs` (hit), R2 `bf16_rows`, R1 `tf32_product` (hit) | `casts`, `vfloat` | Check row conversions and qualified arithmetic against supported GGUF weights. No blanket change of accumulation or storage precision is covered by these trials. |
| R1 `f16_attention_operands`, R2 `f16_attention_intermediates`, R1 `tf32_attention`, R0 `gelu_tanh_approx` | `encskip`, `casts`, `gates` | Compare unmasked attention and activation approximations where the graph permits them. A causal decoder screen cannot establish these choices. |
| R0 `trellis_products`, `trellis_mxfp8_inputs`, R4 `trellis_sibling_products`, `trellis_mxfp8_sibling_products`, `trellis_mxfp8_glu_product`, R3 `f16_trellis_glu` | Outside current scope | No matching supported trellis encoding in the fork inventory. Ordinary IQ tensors do not exercise these readers. Do not add an encoding for this phase. |
| R0 `spatial_channel_norm`, `split_modulate`, `split_gated_residual`, R1 `split_gated_residual_modulate`, `qk_attention` | Outside current scope | Image and modulation paths require a supported graph. Exclude diffusion-only work. Keep the GGUF media encoder and speech comparisons separate. |

## Physical implementations in the completed plans

The [nine comparisons](execution-rules.md#completed-plan-examples) contain 125 distinct implementation names. Each maps to one of 25 families below. This includes lowerer choices made after logical selection. The last column points to related inventory entries. Several entries can affect the same work. Use these as starting points for comparison, never as independent gains.

Each column lists the workloads where llmp used a plan containing the family at least once in the indicated phase. All means all seven inputs. Gemma 26B here is MXFP4, Gemma 31B is Q4_K_XL and RTX IQ is Gemma 26B IQ2_M. Repeated trials of the same input count once. A dash means absent in these plans. A recipe can stand for removed work, and physical plans can be replayed. These are neither CUDA launch counts nor assertions about fork activation.

| Family | Names | Prefill | Decode | Related routes |
| --- | ---: | --- | --- | --- |
| Dense MMQ | 2 | All | - | `d8`, `d8wide` |
| MMQ input sharing | 1 | All except GLM | - | `dshare` |
| Dense GLU | 7 | All | Gemma 26B, RTX IQ | `dwrite`, `dpack`, `d4kpair` |
| Small products | 6 | Qwen3.8, Gemma 26B, Gemma 31B, RTX IQ | All | `v8`, `vsib`, `vrouted` |
| Q8_0 vectors and I16 preparation | 5 | All except Gemma 31B | All except Gemma 31B | `vi16` |
| Float products and transforms | 7 | All except Gemma 31B | All except Gemma 31B | `vfloat`, `vfsib` |
| Routing | 5 | All except Gemma 31B | All except Gemma 31B | `rroute`, `rreduce` |
| Expert packing | 5 | All except Gemma 31B | - | `rgroup`, `riqpair`, `rwidth` |
| Direct Q2_K | 1 | DeepSeek | - | `r2` |
| Expert join | 5 | Qwen4, Qwen3.8, DeepSeek, GLM | Qwen4, Qwen3.8, DeepSeek, GLM | `rjoin`, `rbf` |
| Sinkhorn | 4 | DeepSeek | DeepSeek | `hcs` |
| HC fold and preparation | 9 | Qwen4 | Qwen4 | `hc` |
| HC state | 8 | Qwen4, Qwen3.8 | Qwen4, Qwen3.8 | `hc-bf16` |
| Per-layer inputs | 1 | Qwen4, Qwen3.8 | Qwen4, Qwen3.8 | `ple` |
| Causal mask | 2 | DeepSeek, Gemma 26B, Gemma 31B, GLM, RTX IQ | DeepSeek, Gemma 26B, Gemma 31B, GLM, RTX IQ | `decoder-mask` |
| Flash attention | 4 | Gemma 26B, Gemma 31B, GLM, RTX IQ | DeepSeek, Gemma 26B, Gemma 31B, GLM, RTX IQ | `a2`, `agroup` |
| MLA | 2 | GLM | GLM | `amla`, `amla-expand` |
| Sparse attention | 6 | DeepSeek | DeepSeek | `asparse`, `amqa`, `aout` |
| QSA | 4 | Qwen4, Qwen3.8 | Qwen4, Qwen3.8 | `aqsa` |
| GDN | 7 | Qwen4, Qwen3.8 | Qwen4, Qwen3.8 | `gconv`, `gchunk`, `gstep` |
| Q16_0 load and store | 2 | Qwen4, Qwen3.8 | - | `gstep`, `checkpoint` |
| Norm and residual | 10 | DeepSeek, Gemma 26B, Gemma 31B, GLM, RTX IQ | DeepSeek, Gemma 26B, Gemma 31B, GLM, RTX IQ | `normpack`, `normpost` |
| Position and stores | 4 | All | All | `akvstore`, `akvgroup` |
| Device argmax | 1 | All | All | `sample`, `relay` |
| Primitives | 17 | All | All | `casts`, `finalrows` |
