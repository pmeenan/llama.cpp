# CUDA trials by architecture

The source comparison uses fast `a77527dad` and llmp `c80403980`. Donor files in `src/kernels/ggml/` and `src/components/` match `02315a7c5`. D-006 covers the owner's code. Preserve ggml MIT credits on derived work.

**Controls.** U is upstream `a10292098`. B is fast `116e95386` with 0025. These older trials lack matched speed comparisons with current fast and llmp. Ratios give trial throughput over B unless marked U, or inverse latency for operators. Brackets give paired 95% intervals. Negative log likelihood (NLL) changes use U with the same weights. The limit is +0.001 nats/token per case.

Server screens used one request, FlashAttention, F16 KV, batch 2048, microbatch 512 and four ABBA blocks unless specified. C1/C2/C4 denote fixed sequence counts in `llama-batched-bench`, T tokens and D head width. The mirrored Qwen4 and Kimi slice sweeps compare arithmetic mean rates. Slice quality is diagnostic only. See [measurement rules](measurements.md) and the [earlier four screens](dispatch-trials.md#architecture-specific-follow-ups).

## Recurrent state

**Gated DeltaNet.** The earlier GB10 Qwen4-35B-A3B Q8_0 (`a13293c9`) trial included replay support and traced 30 long convolutions per prompt. The direct-only trial extends the four-tap SiLU path in `fusion.cu` and `ssm-conv.cu` above 32 tokens. It needs aligned F32 inputs, in-place history, channels divisible by 128 and no concurrent stream events. Only the first 32-token strip writes history. Replay and one-token decode keep the old path.

On RTX 4080 SUPER the direct build passed 29/29 state cases including packed views and tails. The eight-layer Qwen4 slice matched U NLL at 4096. Three mirrored 4096 / 17 sweeps with both batch limits 4096 gave these aggregate rates. The U comparison includes 0025.

| Sequences | Prefill t/s U to trial | Ratio | Decode t/s U to trial | Ratio |
| --- | --- | --- | --- | --- |
| 1 | 18426.09 to 18950.78 | 1.02848 | 326.29 to 338.10 | 1.03621 |
| 2 | 24794.91 to 25798.23 | 1.04046 | 555.04 to 555.13 | 1.00016 |
| 4 | 29291.59 to 30351.50 | 1.03618 | 901.32 to 933.12 | 1.03528 |

Full Qwen4 NLL with direct writes matched U on GB10 at 512 and 4096 with microbatch equal to context. Check timing and dispatch against the previous fork. Time the sigmoid output gate, Q/K normalization and combined recurrence separately. The 32-token recurrence and staged-value trials both gave +0.0012352 at 4096. The automatic two-block clusters in `gdn_chunked.cu` need ungated output and two SMs per value head. H32 exceeds 48 SMs at that ratio. Qwen3.5 MoE also builds history. Clef starts each batch from zero and skips the history store.

**Kimi Delta Attention.** The `kda.cu` vector-gated BF16 MMA solve needs one sequence, D64 or D128, at least 32 tokens and aligned views. Kimi Linear 48B A3B Q8_0 (`228dbe47`) has H32 D128. On the four-layer RTX 3080 Ti baseline slice, T512 used six recurrence calls totaling 1.781 ms. RTX 4080 SUPER tests used four operator blocks and two mirrored C1 slice sweeps at 1024 / 33.

| Launch bound | Mild decay T512 / T33 operator | Extreme decay T512 operator | Slice prefill / decode vs B | Slice prefill / decode vs U |
| --- | --- | --- | --- | --- |
| Two blocks per SM requested | 1.53956 / 0.73603 | 0.58012 | 0.93601 / 1.01311 | 0.93202 / 1.00241 |
| Thread limit alone | 1.70927 / 0.82033 | 0.64922 | 0.94970 / 1.00035 | 0.94565 / 0.98978 |

Park both. Slice NLL rose by +0.00263875 at 512. Both failed the D64 H4 T97 edge-decay test on RTX 3080 Ti (76/77). RTX 4080 SUPER passed 77/77 and 76/77 respectively. The candidate decay path lacks a trace. The [F32 step alone](dispatch-trials.md#architecture-specific-follow-ups) gave 1.55539x at T512 C1 and 0.94388x at T1 C2 on RTX 4080 SUPER. Only that step has full GB10 NLL evidence (-0.0079240 at 512). Check the convolution, gate, norm and history fusions and GLM5 Next's bounded gate independently.

**Mamba-2.** Nemotron Nano 9B v2 Q4_K_M (`b2daccaf`) uses width 80 and state 128. A full-model RTX 3080 Ti trace counted 27 scans totaling 307 us per warm decode step. RTX 4080 SUPER aligned F32 scan operators gave 1.04867 / 1.06013 / 1.05213 at T1 C1/C2/C4 and 1.22128 at T128 C1. At T129 the existing cuBLAS SSD took over (1.00066). Full GB10 NLL at 512 matched for scan and streaming, where SSD can bypass the scan. The 64-token BF16-pair SSD failed at +0.0021317. The separate `ssm_chunked.cu` convolution plus scan requires width divisible by 64. Biased history plus SiLU at T1 gave 1.48954x C4 and 1.19610x [0.88817, 1.61079] C1. Check short-row quality and model speed, time-step bias, skip and grouped gated RMS.

**LFM2.** The `llmp_ops.cu` three-tap experiment combines B times X, causal convolution, history and the C gate. The transpose in `src/models/lfm-base.cpp` differs from the Inkling reshape. The full RTX 3080 Ti trace counted 18 long convolutions totaling 286 us per 512-token prompt. One RTX 4080 SUPER operator at T512 C1 fell from 45.70 to 21.87 us. Reject this version. Full LFM2.5-8B-A1B Q8_0 (`49c14831`) on GB10 at 512 gave +0.0002119 NLL with microbatch 512 and +0.0023629 with microbatch one. Check both history cells and tap order.

## Absorbed MLA

The [GLM-4.7-Flash split trial](dispatch-trials.md#architecture-specific-follow-ups) uses 16-cell tiles with an F32 combine. It requires one query per stream, 17-32 heads, D576/V512, aliased F16 K/V with one KV head, F16 mask and aligned F32 queries. Sparse hints, row lists and sinks fall back. The RTX 3080 Ti trace on the 16-layer Q4_K_M slice shows the split and combine kernels in decode.

At 8064 with 128 fixed decode steps the slice gave C1/C2/C4 ratios of 1.07000 / 1.08663 / 1.08729 on RTX 3080 Ti and 1.06302 / 1.06118 / 1.04909 on RTX 4080 SUPER. Full GLM MXFP4_MOE (`0d32489e`) on GB10 fell from 124.08 to 121.81 aggregate t/s at C4 (31.02 to 30.45 per sequence), pooled over eleven complete blocks. Block twelve was incomplete. Two-block GB10 operators at C1 gave 1.54373x with 8192 keys and 0.90706x with 32768. At 32768 C4 gave 0.82605x. Test the split budget against concurrent cache reads.

Raising the split cap from 48 to 64 gave 1.07513x decode on the RTX 4080 SUPER slice at 8064 / 65. The cap leaves GB10 H20 unchanged. The higher cap and a wave schedule matched full GB10 NLL at microbatch 512 and failed at 8192 with microbatch one (+0.0010095 each). Reject these variants. Check the original schedule separately.

Simpler 32-head grouping with and without full tile reuse gave 0.97943x and 0.97145x full GB10 decode at 4096 / 33. Expanded K/V on the RTX 4080 SUPER slice gave 1.19095x prefill at 4096 / 33 with both batch limits 4096 and raised matched NLL by +0.0027914. Fused latent preparation gave 1.00348x [0.99799, 1.00900] and matched NLL. Verify dispatch before retrying. Mistral 4 D320/V256, NoPE D512/V512, sparse MLA, Kimi and larger groups remain open. Plain F8_E4M3 lacks llmp's mixed latent and rotary storage.

## Sparse attention and per-layer embeddings

**Qwen4.** Full GB10 Qwen4 at 4096 with microbatch 512 issued 80 grouped attention calls. Mask scan, attention and fixup totaled 42.66 ms per prompt. In `qsa_sparse.cu` the four-query path targets D256 with up to eight heads per KV head and one share. The fork shares lists across eight queries. Both RTX GPUs passed 15/15 cases. RTX 4080 SUPER F16 operators at T512 gave 1.28113x with list width 8192 from an empty prefix and 0.56452x with list width 18432 and 3584 past tokens. The [long-list losses](dispatch-trials.md#architecture-specific-follow-ups) also include 0.61713x with F8_E4M3 at 4092 cells and list width 18432.

Two mirrored 4096 / 17 sweeps on the RTX 4080 SUPER eight-layer slice measured C1 twice after warmup. Prefill ratios were 0.98661 and 0.97603 vs B, 1.14360 and 1.14949 vs U. With both batch limits 4096 they were 0.99330 and 0.98274 vs matched B. Keep the existing gather. The [compact lists and pool normalization](dispatch-trials.md#architecture-specific-follow-ups) need independent quality checks. Paired list writes and gate plus packing gave 1.31141x with compact lists and 1.56406x respectively in separate two-block RTX 4080 SUPER operators at T4092. Both, their combination and radix selection matched full GB10 NLL at 512 and 4096. Streaming stores, selections beyond 8192 pools and split decode remain open.

Moving the IQ4_NL table to CUDA with the short-row lookup gave 0.99997 / 1.00109 prefill / decode on full GB10 Qwen4 at 4096 / 33. Placement also changed and the trace did not establish selection. The separate BF16 per-layer convolution gave +0.0083073 NLL at microbatch one. The paired accumulation retry gave -0.0016067 at 4096 and still needs the single-row check.

**DeepSeek V4 Flash IQ2_XXS.** With ordinary storage at 8192 the GB10 B trace counted 688 dense 8x8 calls and no sparse launches. The one-query 64-head trial reached 336 sparse calls. Its [NLL losses](attention-trials.md#0019-and-0003-on-deepseek) rule it out. B and the alias plus tile-skip build passed six finite-mask cases each on GB10. Time K/V reuse alone in physical order. The separate `fattn_owner_common.cu` dense split requires H64/KV1 with F32 queries, aligned F16 cache and mask, D512 at one to four rows or D256 at one. It allows sinks and excludes sparse selection, softcap and ALiBi. Compression, visible-key selection, inverse rotation and grouped projection remain open. The literal `ds4_attention.cu` HCA kernel is benchmark-only and carries ds4 and Entrpi MIT credits.

At 4096 / 17 on a four-layer RTX 4080 SUPER slice, Sinkhorn combine and pre-normalization gave 1.00190x and 1.01117x prefill with intervals crossing one. Two post variants raised short slice NLL on RTX 3080 Ti by +0.0017050 and +0.0036148. Query normalization plus RoPE gave 1.00669x and +0.0020633 on RTX 4080 SUPER. Park the failing variants. Full Sinkhorn fusion and GLM5 Next remain open. See [Lightning Indexer](attention-trials.md#0031-lightning-indexer) for the independent score kernel.

## Grouped attention and packed caches

**Grouped decode.** The fork already groups F16 MMA tiles. The `fattn_owner_common.cu` adaptation splits reads across blocks and reduces their outputs. Full Gemma 4 E2B IT Q4_K_M, D512 global and D256 local, gave 0.98045 / 1.00190 / 0.98683 fixed decode at C1/C2/C4 on RTX 4080 SUPER at 4096 with 80 steps. Scanning global layers inline left all three intervals crossing one. On full Qwen3-1.7B Q8_0, D128 with two query heads per KV head, inline gave 0.95740 / 1.00432 / 1.00912. Keep current grouping. Check D96 split on Phi and chunked Llama 4 separately. See [D192](attention-192.md) for the widened fixture.

**FlashAttention-2 prefill.** The native ggml MMA trial uses aligned F32 queries, F16 K/V and mask and at least 128 queries. On RTX 4080 SUPER at D512, 512 queries over 4096 keys took 486.38 to 552.42 us causal and 472.71 to 92.35 us with a 512-key window in single operator samples. Full Qwen3-1.7B and Gemma 4 E2B gave 0.94796 / 0.99276 and 0.97391 / 1.02339 prefill / decode at 4096 / 17. Qwen3 NLL rose by +0.0029770 at 8192. GB10 Gemma with full SWA gave +0.0046936 and +0.0031739 at 512 and 8192. Reject this dispatch. The donor's `fa2_source.json` identifies FlashAttention `9cd61de38`. Derived work retains its BSD-3-Clause notice and both Tri Dao credits. The native trial uses no CUTLASS.

**Packed reads.** Both trials require aligned Ampere MMA with matching KV types, D128, four-column grouping and at least 1024 keys below 16 queries. Full Qwen3-8B Q4_0 has four query heads per KV head. RTX 4080 SUPER timings used depth 4096. One-stage MMA with Q8_0 KV gave 0.99595 / 1.03745 / 1.08636 at C1/C2/C4 over 128 steps. C4 rose from 322.97 to 350.86 t/s aggregate and 80.74 to 87.71 per sequence. Server prefill with 33 outputs fell to 0.99039x. At 512 NLL rose by +0.0011267 with Q8_0 and +0.0057860 with Q4_0. GB10 F8_E4M3 gave +0.0013554. Keep existing prefill.

The two-stage packed-half reader gave 1.01649x [1.00372, 1.02942] Q4_0 KV decode with 17 outputs. NLL matched U at 512 and 8192 with microbatch 512. At one query and 8192 keys, single operator samples gave 2.606x dense and 0.532x with a 512-key window. Check short queries against the [current vector path](q4-attention.md). [Cache writes](cache-stores.md) use a different kernel.

## Encoders and speech

The `llmp_fused.cu` copy trial vectorized permuted F32 to F16 casts at aligned widths divisible by four. A two-block GB10 cast test at D64 H12 T576 gave 5.09883x. The reuse variant gave 0.92846x. Four ABBA blocks measured synchronized mtmd encoder calls per second for one image with 153 projected rows. The RTX 3080 Ti traces counted 32 casts per image. All its saved rows matched B exactly. The RTX 4080 SUPER archive confirms exact quick checks.

| Trained BF16 projector | RTX 3080 Ti | RTX 4080 SUPER |
| --- | --- | --- |
| Gemma 4 E2B IT (`0314792d`) | 1.02257 | 1.04233 |
| EmbeddingGemma 2 (`914f7f89`) | 1.02331 | 1.03482 |

First logits matched for full Gemma on RTX 3080 Ti. EmbeddingGemma 2 BF16 text at lengths 513 and 127 in one batch returned matching 768-component pooled vectors. Casts gave 1.01284x [0.97676, 1.05025]. Combining the per-layer view, GeGLU and casts gave 1.04475x [1.03595, 1.05363]. Recheck isolation across the window boundary. See [per-layer GeGLU](dispatch-trials.md#activation-and-sampling-trials) on Gemma 4. The `stateless_attn.cu` packed path is separate.

The [Gemma 4 audio graph](gemma-audio.md) now reads overlapping key and value windows directly and keeps the original dot products. Split Q/K rotations, F32 attention and encoder epilogues remain open. The 3x3 stride-one tile misses patch embeddings and stride-two audio subsampling. On GB10 two transposed convolution variants each passed 129 standard and 15 edge cases. Depthwise convolution passed 17. Qwen3-TTS codec output, Kokoro LSTM and normalization, and DFlash2 grouped two-tap convolution lack model measurements. Prediction policy belongs to phase 2.
