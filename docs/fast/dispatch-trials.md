# Shared activations, sampling and attention dispatch

These experiments use llmp `c80403980`. Paths below are relative to its `src/kernels/ggml/` unless otherwise marked. The candidates build on B, fast `116e95386` with 0025. U is upstream `a10292098`. Each number is trial throughput divided by the paired control. Brackets show 95% intervals. A dash means no paired measurement. Results guide [further testing](measurements.md) on the current fork.

Q is Qwen3-1.7B Q8_0 and G is Gemma 4 E2B IT Q4_K_M. N uses the FreedomAISVR Qwen3.5-4B NVFP4 file at `fb9f8b9e` with 248 missing scales set to one in both arms. W is Qwen4-35B-A3B Q8_0 at `a13293c9`. Server comparisons use one slot, F16 KV, FlashAttention, batch 2048, microbatch 512 and four ABBA blocks unless stated otherwise.

## Activation and sampling trials

| Change | GPU and model | Prompt / outputs | Prefill / decode vs B | Prefill / decode vs U |
| --- | --- | --- | --- | --- |
| Dense MMQ pack reuse | GB10 Q | 4096 / 129 | 1.01648 / 1.00052 | - |
| Dense MMQ pack reuse | RTX 4080 SUPER Q | 4096 / 129 | 1.01155 / 0.99488 | 1.01034 / 1.00610 |
| Two weighted norms and residual, F32 FMA | GB10 G | 4096 / 97 | 1.00294 / 1.01079 | - |
| Same | RTX 4080 SUPER G | 4096 / 97 | 1.04104 / 1.02711 | 1.00002 / 1.03166 |
| Per-layer GeGLU | GB10 G | 4096 / 65 | 1.00176 / 1.00161 | - |
| Per-layer GeGLU | RTX 4080 SUPER G | 4096 / 97 | 1.00670 / 1.01300 | - |
| Strided sigmoid gate | RTX 4080 SUPER N | 4096 / 33 | 0.99609 / 1.00644 | 1.01597 / 1.00215 |
| Add, softplus and multiply | RTX 4080 SUPER N | 4096 / 33 | 0.99388 / 0.99283 | 1.00467 / 1.00171 |
| Three projections in one MMVQ grid | RTX 4080 SUPER G | 4096 / 97 | 0.99599 / 0.98418 | 0.99616 / 0.98193 |
| Split top-k one, backend requested | RTX 4080 SUPER G | 4096 / 97 | 0.97880 / 0.99696 | 0.97903 / 0.99880 |

The B and U columns come from separate pairs. The 11 recent RTX 4080 SUPER comparisons against B or U each matched all eight token sequences. The earlier norm comparison with B and GeGLU runs used a separate server protocol.

**Dense activations.** The `MulMatQPairDense` approach in `mul_mat_q.cu` shares quantization across compatible products. GB10 Q prefill rose from 13512.84 to 13735.50 t/s [1.00982, 1.02318]. The RTX 4080 SUPER interval was [1.00316, 1.02001] vs B. Require the same layout, scheduler lifetime and stream. A Q scheduler fixture on RTX 3080 Ti grew scratch from 18,432 to 1,200,128 bytes. Check graph reuse and allocation failures. Combining product grids as in `vecq.cu` changes arithmetic and prefetch too. G decode in that trial fell below U [0.97310, 0.99085].

**Few rows.** The separate D4 pack trial on RTX 4080 SUPER Q used 128 fixed decode steps at 4096 tokens. C5 / C8 gave 1.01337 / 1.00605 vs B and 1.00937 / 1.01445 vs U. C5 aggregate rose from 611.82 to 620.00 t/s vs B [1.00872, 1.01804]. Verify pack counts and repeat at fixed C1/C2/C4 on an eligible path.

**Normalization.** The live residual and next weighted norm share a kernel based on `norm_fused.cu`, `llmp_fused.cu` and `rms_norm_order.cuh`. Explicit F32 fused multiply-adds gave 1.01445 / 1.01363 / 1.01275 fixed C1/C2/C4 decode vs B on GB10 G at 4096 with 64 steps. The RTX 4080 SUPER server decode interval was [1.02401, 1.03936] vs U. At microbatch one, the original and separately rounded variants raised NLL by +0.0124892 and +0.0038230 nats/token. Explicit FMA matched short NLL on both RTX GPUs at microbatch 1 and 512 and on RTX 3080 Ti at 2 and 4. Verify GB10 quality and scratch lifetime with current MMVQ prefetch.

A separate fork extension to [0012](mixed-broadcast.md) reads F16 multipliers in RMSNorm. Both arms used Q with 55 losslessly converted vectors. Against the mixed-broadcast trial, RTX 3080 Ti gave 1.01300 / 1.03559 prefill / decode at 4096 with 65 outputs. GB10 gave 1.00643 / 1.00695 with 97 outputs. At 64 fixed steps, C1/C2/C4 gave 1.05076 / 1.05669 / 1.06197 on RTX at depth 2048 and 1.01013 / 1.00394 / 1.00152 on GB10 at 4096. The original F32 file on U is the quality control.

**Gates.** The two N fusions from `llmp_fused.cu` gave 5.52825x and 3.20456x on isolated RTX 4080 SUPER operations. The second lost prefill [0.99059, 0.99719] and decode [0.98839, 0.99729] against B. RTX 3080 Ti traces showed 24 sigmoid gate launches with one output and 88 with nine. Add-softplus-multiply stayed at 48. The per-layer GeGLU trial comes from llmp `src/components/per_layer.cc`.

**Sampling.** One mirrored 1024 / 33 sweep on RTX 3080 Ti G gave 228.99 t/s on B with host selection, 246.43 with device sampling requested and 239.33 with a host winner scan before expanding candidates. Upstream already supports device sampling. Preserve preceding filters, ties, bans, nonfinite inputs, seeded draws and probability outputs. The mixed two- and four-slot baseline returned empty top-logprob lists for the first slot on all nine tokens checked on Q and G. Resolve that control separately. llmp `src/execution/sampling.cc` and `llmp_ops.cu` use different draw and probability representations.

Four scalar ARGMAX loads per lane gave 2.76458x and 2.85222x on GB10 at 151936 and 262144 columns but 0.95631x at 3072. With temperature-only backend sampling, Q and G gave 1.00297x and 1.00495x decode vs B at 4096 / 97. Keep the short loop unchanged. Split top-k lost G prefill against B [0.96022, 0.99774]. The server builds a sampler graph per output, so four simultaneous requests need not issue one four-row operation.

## Architecture-specific follow-ups

- **Gated DeltaNet.** Direct four-tap convolution and history storage from `gdn_chunked.cu` and `llmp_fused.cu` gave 1.02889 [1.02645, 1.03135] prefill and 0.99614 [0.99142, 1.00089] decode vs B on GB10 W at 4096 / 17 with batch and microbatch 4096. NLL matched U at 512 and 4096. On RTX 4080 SUPER N at 2048 / 33 the ratios were 1.02706 and 1.00033. Isolate direct writes from replay support and test tails and packed views. The 32-token GDN rewrites raised W NLL by +0.0012352 at 4096.
- **Absorbed MLA.** The `fattn_mla_decode.cu` and `fattn_mma_mla.cu` trial split D576/V512 F16 cache reads and combined in F32. Full GLM-4.7-Flash MXFP4_MOE on GB10 at 8064 / 97 gave 0.99877 prefill and 1.03931 [1.03481, 1.04382] decode vs B. Eleven complete fixed blocks at 128 steps gave C1/C2/C4 of 1.04053 / 1.02541 / 0.98167. The C4 interval [0.98014, 0.98320] flags a loss. The twelfth block is incomplete. A 16-layer GLM Q4_K_M slice gave 1.03516 and 1.04499 single-request decode on RTX 3080 Ti and RTX 4080 SUPER.
- **Qwen4 sparse attention.** Bounding grouped lists by reachable pools gave 1.00482 prefill and 1.00011 decode vs B on GB10 W at 8192 / 33. NLL fell by 0.0027543 at 512 and 0.0043273 at 8192. A separate pool normalization change reduced NLL by 0.0073125 at 8192. Check both against the reference selection and full corpus. Reject the broad four-query gather from `qsa_sparse.cu`. At 4092 cells and list width 18432 on RTX 4080 SUPER, four paired operator blocks gave 0.68923 [0.68624, 0.69223] with F16 KV and 0.56509 [0.55898, 0.57127] with Q8_0 KV against B.
- **Kimi Delta Attention.** The 32-token BF16 MMA solve in `kda.cu` gave 1.53098x and 1.54239x at mild and strong decay vs B on RTX 4080 SUPER at H32 D128 T512. Its fallback profile gave 0.58025x [0.57560, 0.58494]. Retain the current fallback. A separate F32 step trial on Kimi Linear 48B A3B Q8_0 lowered GB10 NLL by 0.0079240 at 512. Its RTX 4080 SUPER one-token, two-sequence operator lost speed at 0.94388x.
