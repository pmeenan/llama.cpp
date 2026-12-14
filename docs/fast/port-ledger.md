# Port ledger

One row per llmp item: what it is, how it stands against the fork, and what became of it (D-016). This first version is the M0 port inventory. No item has been ported, built or measured yet, so the "Fork commit" and "Measured" columns are empty throughout.

**Inventory taken 2026-12-14.** Fork head `a10292098` (upstream `master`, build b13278). llmp head `3e68c222`, which pins llama.cpp b13046 (`90cbf22e`, 232 commits behind the fork head). Later rows record the llmp commit they were ported from (D-010).

**How to update.** When a slice lands, fill in its row: the fork commit, the measured result with its host, and the upstream PR if there is one. Add a row when a slice ports something that is not listed. Never delete a row; mark it not ported and say why.

Paths are relative to `~/src/llmp` unless they name a llama.cpp file.

## 1. llmp's carried ggml patches

`third_party/patches/ggml/`, 25 patches. All are MIT-origin diffs against llama.cpp, written by the owner.

**Method.** The series was replayed in a throwaway clone: applied in order at the pin (all 25 apply there), then each commit cherry-picked onto the fork head, once alone and once in series order. "Clean" means the text merges without conflict. It does not mean the result compiles or behaves; nothing was built.

**Result.** 18 apply cleanly in series order and 7 conflict. Three things matter more than that count:

- **Nine patches are guarded by `#if defined(GGML_LLMP)`**, a flag only llmp's build defines. Applied as they are, they compile to nothing. Porting one means removing the guard and making the behaviour llama.cpp's own.
- **Several add an entry point or a template policy that only llmp's dispatch calls.** They need a caller on the llama.cpp side (usually a fusion pattern or a dispatch predicate) before they do anything.
- **Upstream is landing the same ideas.** One of llmp's largest carried gains (0014) arrived upstream in the week since the pin.

Columns: **Lands** is the textual result on the fork head, in series order. **Guard** says whether the change is inside `GGML_LLMP`. **Next step** is the scaffolding agent's proposal, not a decision.

| Patch | What it changes | Kind | Lands | Guard | Notes and upstream overlap | Next step | Fork commit | Measured | Upstream PR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0001 adaptations | llmp build adaptations: no CUB, error returns, build-fixed PDL, null-buffer guards in the MMQ/MMVQ padding clear, Q8_1 activations for FP4 weights unless FP4 is asked for | llmp glue | clean | yes | Inert without the flag. Two parts are worth lifting on their own: the null-buffer guard (llmp records it as an open upstream bug) and the activation-precision default, which is a quality choice (see 0015) | Not ported as a patch; lift the two parts separately | | | |
| 0002 build | Adds `llmp/CMakeLists.txt` | llmp glue | clean | defines it | llmp's own build of the ggml subset; this is where `GGML_LLMP` is defined | Not ported | | | |
| 0003 wide sparse attention | Keeps eight-query sparse support at head dim 512 in the MMA flash attention (1 line) | perf | clean | no | | Port | | | |
| 0006 softmax empty rows | CUDA softmax on empty rows | correctness | clean | no | llmp RE-055; not reported upstream | Port; upstream candidate | | | |
| 0008 fattn d192 | MMA flash-attention configuration for head dim 192 | perf | clean | no | llmp RE-060 | Port | | | |
| 0009 immutable MMVQ PDL | MMVQ entry point that keeps launch overlap (programmatic dependent launch) across consecutive products | perf | conflict, 1 hunk in `mmvq.cu` | no | Upstream changed MMVQ after the pin (#33024 BF16 results, #34122 Q8_1 rows from RMS_NORM). llmp's diagnostic trace put the lost overlap at about 0.5 ms of a 15 ms decode step; that is a trace, not a gate result | Rebase; then needs a caller | | | |
| 0010 Q8 dispatch descriptors | Shared Q8 preparation records for MMVQ dispatch | llmp hook | conflict, 31 hunks | no | llmp's notes say its only remaining caller is an llmp benchmark | Not ported | | | |
| 0012 F32+F16 binbcast | Broadcast op with F32 output and an F16 right operand read the F16 data as float | correctness | clean | no | A wrong-width read | Port; upstream candidate | | | |
| 0013 fattn post-MMA softcap | Default-off template policy applying the softcap after the MMA product | perf (support) | clean | no | Only llmp's multi-request attention variant turns it on | Port together with that attention variant | | | |
| 0014 MMQ column groups | Stream-k MMQ walks column tiles outermost so weight tiles stay in L2 at wide batches | perf | conflict, 9 hunks in `mmq.cuh` | yes | **Superseded.** Upstream landed the same idea after the pin: #32921, an `mmq_iter_order` template parameter, enabled only on GB10 at J = 128 ("this only helped on GB10") | Do not port. Measure whether llmp's version wins where upstream's is off (other tile widths, other GPUs) | | | |
| 0015 MXFP8 activations | `GGML_PREC_F8` and a block-scaled tensor-core path for MXFP4 weights with MXFP8 activations | perf and quality | clean in series (conflicts alone; builds on 0001) | yes | Touches `ggml.h` (public enum) and 8 other files. Upstream's default on Blackwell is FP4 activations; llmp chose higher-precision activations (llmp D-130) | Port after the quality gate exists, since it is a quality-versus-speed choice | | | |
| 0016 MMQ expert column groups | The same tile order for MoE products (`mul_mat_id`) | perf | conflict, 2 hunks | yes | Builds on 0014. Upstream's order in #32921 includes the expert index, so it is probably covered | Do not port until checked against #32921 | | | |
| 0018 fattn dense K/V rows | Template parameter so dense attention does not carry the optional K/V row gathering | perf | clean | no | Row gathering came from upstream's K/V row lists (#33007, after the pin) | Port; measure | | | |
| 0019 ldmatrix x4 index | Keeps the simpler 16-row ldmatrix index to avoid register spills in the head-dim-512 sparse kernels | perf | clean | no | | Port; measure | | | |
| 0021 IQ2 pair occupancy two | IQ2_XXS expert pair kernel at two blocks per SM | perf | conflict, 3 hunks in `mmq.cuh` | yes | Collides with #32921's refactor. Its gate is a GB10 bridge for one model's gate/up experts, which D-015 does not allow as written | Rebase and re-gate by capability or measured crossover | | | |
| 0022 fattn F32 P.V | F32 accumulation of P.V in the MMA flash attention | quality | clean | no | llmp RE-068: F16 accumulation error grows with context length; model NLL departs from 64K tokens on. llmp keeps the cost "within a few percent of F16". A quality fix that may cost speed: D-003's no-regression rule and D-014's quality rule pull in opposite directions here | Owner call before porting | | | |
| 0023 max src 12 | `GGML_MAX_SRC` 10 -> 12 | llmp glue | clean | no | The fork has 10. Only needed if a ported fused op takes more than 10 sources | Not ported now | | | |
| 0024 fattn vec Q4_0 signed dot | Q4_0 key dot product in the vector flash attention | quality | clean | no | llmp: a small numerical fix, no speed cost expected, ready to send | Port; upstream candidate | | | |
| 0025 fattn vec skip hidden | Vector flash attention skips fully masked cells | perf | clean | no | Matches the existing branch `origin/pr/cuda-fattn-vec-skip-masked` | Port first (P1a) | | | |
| 0026 fattn whole tiles | Whole tiles for causal prompt chunks in stream-K attention, for one-stage kernels | perf | clean | yes | Scoped in llmp to its measured win on GB10. llmp's own note: measure the other one-stage kernels and add a causal-mask hint before proposing | Port with the guard replaced by a capability gate (D-015) | | | |
| 0027 MMVQ GB10 invariance | A uniform reduction order so batched and single-row MMVQ results match | row invariance | conflict, 1 hunk in `mmvq.cu` | yes | Not a speed patch. It serves llmp's bit-exact speculative verify. Upstream treats the underlying behaviour as by design | Hold; relevant only if phase 4 wants row-invariant verify | | | |
| 0028 MXFP4 F8 occupancy two | Two blocks per SM for MXFP4 with F8 activations at J <= 64 | perf | clean | yes | Builds on 0015 | Port with 0015 | | | |
| 0029 MMQ add / GLU / Q8 | Fused MMQ epilogues: residual add, GLU, Q8 writeback | perf | conflict, 14 hunks in `mmq.cuh` | yes | The largest carried perf patch (+312 lines; llmp recorded +4.1% and +6.4% prefill). Collides with #32921 and #33024. Needs a llama.cpp caller, which means fusion patterns. Upstream added a related Q8_1 writeback from RMS_NORM in #34122 | Its own slice: rebase, add fusion patterns, measure | | | |
| 0030 fattn process-tile sync | Missing `__syncthreads()` before the next stream-K tile | correctness | clean | no | A race; llmp: ready to propose | Port; upstream candidate | | | |
| 0031 lightning indexer Q-tiled | Tensor-core lightning indexer that keeps Q resident and loops over K, skipping fully masked tiles, for multi-row prefill | perf | clean | no | Upstream added F8_E4M3 support to the same file after the pin (#33913); check the new kernel handles it | Port; measure | | | |

**Summary by next step** (agent's proposal):

| Group | Patches | Count |
| --- | --- | --- |
| Fixes, clean, take effect as they are | 0006, 0012, 0024, 0030 | 4 |
| Speed, clean, take effect as they are | 0003, 0008, 0018, 0019, 0025, 0031 | 6 |
| Speed, clean, but guarded or without a caller | 0013, 0015, 0026, 0028 | 4 |
| Speed, need a rebase | 0009, 0021, 0029 | 3 |
| Superseded or probably superseded upstream | 0014, 0016 | 2 |
| Owner call | 0022 (quality fix with a speed cost), 0027 (row invariance) | 2 |
| Not ported (llmp glue or hooks) | 0001, 0002, 0010, 0023 | 4 |

llmp had already dropped five earlier patches as superseded upstream (0004, 0007, 0011, 0017, 0020), and re-derived 0005 as 0021; there is nothing more to port for those. llmp's `docs/upstream/ggml.md` also lists upstream bugs it found that carry no patch (out-of-bounds reads in the flash-attention mask pre-pass, `ssm_conv` and the attention sinks); those belong to the upstream track, not to this ledger.

## 2. Encodings

llmp's `src/format/encoding.h` against the tensor types in `ggml/include/ggml.h` at the fork head.

Every ggml tensor type has an llmp encoding. In both: F32, F16, BF16, F64, I8, I16, I32, I64, F8_E4M3, Q1_0, Q2_0, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, TQ1_0, TQ2_0, MXFP4, NVFP4. Faster kernels for these are phase 1.

**The closed list for phase 2** - encodings llmp executes that ggml has no type for:

| llmp encoding | What it is | Arrives as | llmp source | Notes | Fork commit | Measured |
| --- | --- | --- | --- | --- | --- | --- |
| `kExl3Trellis` | ExLlamaV3 trellis: 1-8 bits per weight, a codebook, Hadamard sign vectors | safetensors | `src/kernels/exl3/`, ExLlamaV3 v1.7.0 (MIT) with 35 patches in `third_party/patches/exllamav3/` | The owner's named example. Multi-part tensors (codes, sign vectors, codebook marker) | | |
| `kAffine` | Unsigned codes with a per-group scale and a bias (MLX) or zero point (AWQ, GPTQ) | safetensors | `src/kernels/decode/decode_affine.cu` | Covers AWQ, GPTQ including act-order, compressed-tensors pack-quantized, MLX 4/8-bit | | |
| `kFp8Scaled` | E4M3 values with an F32 scale per 2-D block | safetensors | `src/kernels/decode/fp8_gemm.cu` | llmp's kernel is vLLM-derived (Apache-2.0) and uses CUTLASS: rewrite or skip (D-012, D-006) | | |
| `kMxfp8` | E4M3 codes with an E8M0 scale per 32 | safetensors (ModelOpt) | `src/kernels/device/mxfp8_cutlass.cu` | llmp's GEMM uses CUTLASS (D-012). As an activation format it is patch 0015 | | |
| `kPq2_0` | PrismML's 128-element 2-bit blocks (34 bytes) | GGUF from PrismML's llama.cpp fork | `src/import/readers/gguf.cc` | Not ggml's `Q2_0` (64-element, 18-byte blocks). Legacy files use the same GGUF type number as `Q2_0`, and llmp tells them apart by tensor byte size. Upstream does not accept loader branches for another fork's GGUFs | | |

Supporting element types llmp has and ggml lacks, needed only as parts of the encodings above: F8E5M2, E8M0 (block scales), U8, U16, U32, U64, Bool.

Not a phase 2 item: `kQ16_0`, llmp's own 16-bit block format for recurrent state, used inside llmp and never stored in a model file.

**Same encoding, new source format.** ggml already has the type; what phase 2 adds is loading it from safetensors (D-011), which may mean repacking into ggml's block layout at load:

| Encoding | Source formats | Notes |
| --- | --- | --- |
| NVFP4 | ModelOpt W4A4 and W4A16, compressed-tensors `nvfp4-pack-quantized` | llmp stores codes and scales as separate parts; ggml's `NVFP4` block packs them together |
| MXFP4 | gpt-oss safetensors | |
| BF16, F16, F32, F8_E4M3 | Plain safetensors checkpoints | The simplest test of the loader |

## 3. Architectures

llmp's mappings (`src/spec/mapping.cc`, 72 mappings, plus the image and video pipelines in `src/spec/image_family.cc`) against the 189 architecture names in `src/llama-arch.cpp` and the 100 projector types in `tools/mtmd/mtmd-impl.h` at the fork head.

**This is a comparison of names only.** A matching name says llama.cpp has an implementation under that name. It does not say that the files llmp runs load in llama.cpp, or that the output is right. Nothing was loaded or run. The llmp side comes from a read-only agent survey and was not re-checked line by line.

**Result.** No text LLM that llmp serves lacks a same-named architecture in llama.cpp. Phase 3 therefore starts as a verification pass, not a porting backlog. What llmp has that llama.cpp may lack is not the architectures but faster kernels for their special blocks, and that is phase 1 work (section 4).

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
| Breeze-TTS-2 | no match found | The one clear gap. Speech is still `proposed` scope (open question 15) |
| Whisper-large-v3-turbo (encoder, decoder) | Whisper appears in `mtmd` and the conversion code, but there is no `whisper` architecture | Not determined whether llama.cpp runs it as ASR. Speech is still `proposed` scope |
| Image and video diffusion (Qwen-Image, Ming, FLUX.2, Ideogram, LTX, MiniMax-H3) | none | Not ported (D-013) |

### Vision and audio encoders

llmp's 16 approved encoders use these projector types, and llama.cpp has every one by name: `gemma3`, `gemma4v`, `gemma4a`, `qwen3vl_merger`, `pixtral`, `llama4`, `inkling2v`. Fourteen of the sixteen are loaded by llmp from the same GGUF mmproj files llama.cpp uses.

Encoders llmp maps but has not approved: a RADIO vision tower for Nemotron (llama.cpp has `nemotron_v2_vl` and `nemotron_omni`) and the Clef-Omni vision and audio towers (not determined which llama.cpp projector type, if any, corresponds).

## 4. llmp's own kernels (not yet itemized)

Section 1 covers only the patches llmp carries on top of ggml. llmp's own kernels (about 95K lines over ggml types in `src/kernels/ggml/`, about 45K in `src/kernels/decode/`) are listed by kind in [features.md](features.md) and are not broken down item by item here yet. That breakdown is done against the M0 baseline, ordered by the measured gap, because a kernel is worth a row only where the fork is measurably behind.

One part can be listed now: the blocks that are specific to an architecture. For each, llmp has its own kernel, and llama.cpp has a kernel of its own in `ggml/src/ggml-cuda/` unless the last column says otherwise. Which is faster is unknown until measured.

| Block | Families | llmp kernel | llama.cpp counterpart at the fork head |
| --- | --- | --- | --- |
| Gated DeltaNet | qwen35, qwen35moe, clef, qwen4exp | `gdn_chunked.cu` and fused `gdn_*` ops | `gated_delta_net.cu`, `gated-delta-net-mma.cu`, and fused GDN chains |
| Mamba-2 state-space scan | nemotron_h | `ssm_chunked.cu` | `ssm-scan.cu`, `ssm-conv.cu` |
| Hyper-connections ("hc", Sinkhorn mix) | deepseek4, qwen4exp, glm5_next | `sinkhorn.cu`, `sinkhorn_corridor.cu` | `dsv4-hc.cu`, with fused pre/post weights |
| Compressed-KV attention and the lightning indexer | deepseek4 | `mqa_sparse.cu`, `ds4_attention.cu` (ds4 origin, MIT) | `lightning-indexer.cu` (see patch 0031) |
| Sparse top-k attention (QSA) | qwen4exp | `qsa_sparse.cu` | K/V row lists in flash attention (#33007) |
| MLA attention | deepseek2, mistral4, kimi-linear, glm5_next | `fattn_mla_decode.cu`, `fattn_mma_mla.cu` | The MMA flash attention has an MLA case (K and V share data, `fattn-mma-f16.cuh`); no separate MLA kernel found |
| Kimi Delta Attention | kimi-linear, glm5_next | `kda.cu` | `gated_delta_net.cu`: the op takes a per-channel gate, which `ggml.h` labels KDA |
| Looped stage, relative-position bias | inkling2_loop | block-mix ops, `biased_attn.cu` | `inkling2.cu`, with a fused relative-position bias |
| Gated short convolution | lfm2, lfm2moe | `gated_short_conv` | Not determined |
