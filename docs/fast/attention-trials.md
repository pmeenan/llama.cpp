# CUDA attention trials

These first trials isolate candidates for further comparison. The trials used llmp `c80403980` sources in `third_party/patches/ggml/` and `src/kernels/ggml/`, unchanged since the trial pin `02315a7c5`. The patches target ggml `90cbf22e`. Their MIT AND Apache-2.0 notices credit the ggml authors and llmpalooza contributors. D-006 applies to the owner's changes.

U is unmodified llama.cpp `a10292098`. B is the early fork `116e95386` with 0025. P adds the empty softmax, mixed broadcast, Q4_0 query and preliminary MMVQ prefetch trials to B. K includes a revised prefetch check and warp KV writes. Ratios divide trial throughput by the specified control. A dash means no paired result. The comparison against U includes every change in the trial build.

Server runs used the [measurement harness](measurements.md) with one request, F16 KV, FlashAttention, batch 2048, microbatch 512 and four ABBA blocks unless noted. Operator comparisons used two blocks for 0003 and 0026 and four for 0031. Brackets show paired 95% intervals. NLL changes use the same weights on U and are in nats/token. The limit is +0.001 per case.

## Model results

| Patch and GPU | Model | Prompt / outputs | Control | Prefill / decode vs control | Prefill / decode vs U |
| --- | --- | --- | --- | --- | --- |
| 0019 GB10 | DeepSeek V4 Flash IQ2_XXS, full SWA | 12288 / 17 | B | 1.01911 / 0.99980 | - |
| 0018 GB10 | GLM-4.7-Flash MXFP4_MOE | 4096 / 65 | P | 1.04936 / 1.00130 | 1.04615 / 1.01152 |
| 0018 GB10 | Gemma 4 E2B IT Q4_K_M | 4096 / 97 | P | 1.01828 / 1.00264 | 1.02321 / 1.06140 |
| 0018 GB10 | Qwen3-1.7B Q8_0, first four blocks | 4096 / 97 | P | 0.99224 / 0.99915 | 0.99552 / 1.02057 |
| 0018 RTX 3080 Ti | GLM-4.7-Flash Q4_K_M, 16 layers | 4096 / 65 | P | 1.01250 / 0.99827 | 1.01214 / 0.99532 |
| 0018 RTX 3080 Ti | Gemma 4 E2B, 12 blocks | 4096 / 97 | P | 1.00659 / 1.00460 | 1.00550 / 0.99697 |
| 0026 GB10 | Full GLM, batch and microbatch 4096 | 4096 / 33 | B | 1.17352 / 0.99814 | - |
| 0031 GB10 | Full DeepSeek, shared K | 8192 / 33 | B | 1.00978 / 1.00293 | - |
| 0031 GB10 | DeepSeek, four layers, register K | 8192 / 33 | K | 1.00090 / 1.00077 | 1.00411 / 1.01488 |
| 0031 RTX 3080 Ti | DeepSeek, four layers, register K | 8192 / 33 | K | 1.00894 / 1.00545 | 1.00877 / 0.99822 |

### 0019 and 0003 on DeepSeek

**Retry 0019 alone.** With 32 threads along X, the 16-row x4 load addresses columns 0 and 4. The trial from `61eb68740` removed a redundant modulo 8 in `mma.cuh` and kept the x2 remainder. GB10 prefill rose from 375.79 to 382.97 t/s [1.01540, 1.02284]. Decode gave [0.99761, 1.00198]. NLL matched U at 512, 8192 and 12288. The trace counted 843 dense 8x8 and 210 sparse 1x8 launches per prompt. The RTX 3080 Ti slice ran only dense attention at 4096 and gave 1.00202x prefill. Declare the full SWA target before repeating it. Include ordinary storage and Qwen4 gated delta net, another caller of this load.

**Keep the sparse fallback.** Patch 0003 (`66d5b912a`, narrowed in `9ff4e9816`) enables eight queries per D512 sparse tile. DeepSeek's bound of 128 window and 512 selected keys requires at least 10240 physical keys under the trial rule. Full SWA at 12288 ran 189 wide and 21 narrow sparse launches on GB10. There was no complete timing block. Ordinary storage at 8192 ran no sparse kernels. With 512 queries at 10240 keys on RTX 3080 Ti, sliding lists formed a 647-key union and ran at 2.23191x vs B. Disjoint lists formed a 5120-key union and ran at 0.37307x. A one-query, 64-head alternative avoided unions but raised full-model GB10 NLL by +0.0015931 at 512 and +0.0012695 at 8192. Require evidence of overlap before widening.

### 0018 and 0026 on GLM

**0018 needs a new build.** The trial specializes unindexed 64-column tiles with V width at least 512 and no sparse hint. The donor `3b58f28cc` removes optional row gathering at all widths. The GLM gain on GB10 was 2357.32 to 2473.68 t/s [1.04438, 1.05436]. RTX traces counted 128 D576/V512 launches on GLM and 24 specialized 8x8 D512 launches on Gemma. Gemma also used four 1x8 and three 4x8 D512 launches per prompt. GLM decode on RTX versus U gave [0.99172, 0.99894]. GB10 NLL matched U at 512 and 8192 on all three models.

The GB10 Qwen3 control blocks this build. Four initial blocks pooled with twelve reverse blocks against P gave prefill ratios of 0.99420 [0.99023, 0.99818] at 1024 and 0.99496 [0.99191, 0.99802] at 4096. Its D128 path is outside the specialization. Investigate the control before accepting a narrower D576/V512 build.

**0026 needs a verified causal hint.** The graph trial from `9bee65f54` and `d6d234378` uses whole tiles on one-stage kernels with an ordered causal tail. At 4096 / 4096 batch sizes, full GLM prefill on GB10 rose from 2310.72 to 2711.68 t/s [1.16824, 1.17883]. NLL changed by -0.0016943 at 4096. Default microbatch 512 misses this schedule. The forced D512 operator with 4096 queries and keys gave 1.66803x on causal inputs and 0.82929x on fully visible inputs. A causal half-length rule gave 0.94469x at 2048 queries and 4096 keys. Device scan and paired schedules lost decode speed on GLM at 0.99225x and 0.99453x. A later host rule gave 1.71002x on the RTX 4080 SUPER D576/V512 causal operator, with three D512 losses in 65 cases. At 4096 / 4096 the earlier graph trial on the RTX 3080 Ti GLM slice gave 1.00066x prefill and 0.99763x decode vs B with 17 outputs. Both traces ran 16 D576/V512 launches with grid X of 1280. Test by capability, preserve arbitrary mask and indexed fallbacks and recheck ordering when a graph or wrapped cache is reused.

### 0013 on Gemma 2

**Keep the current ordinary softcap.** The default-off policy from `b018b709b` runs in llmp's common owner attention with scale one, including eligible single-request verification of two to eight rows. Gemma 2 2B IT Q8_0 uses cap 50 and prescales Q. Applying the ratio after MMA gave no resolved prefill win at 4096. F32 multiply gave 0.99541x decode [0.99141, 0.99943] on GB10 with 33 outputs. F32 divide gave 0.98626x [0.98023, 0.99233] on RTX 3080 Ti with 65. Both compare with B. Separate the extreme-cap correctness issue. U produced all nonfinite results on two RTX probes with prescaled Q and cap 1e-6. At caps 1e7 and 1e8 relative RMS error reached 0.554 against FP64. Both trial methods kept the error below 0.00195 in those probes.

### 0031 Lightning Indexer

**Retain the upstream type fallback.** The Q-tiled kernel from `b98c9860e` keeps Q resident, iterates over K and skips wholly masked tiles. Its eligibility test admits F8_E4M3 keys added in #33913, but the new dispatch lacks that case. The earlier shared-K version gave full-model NLL changes of zero at 512 and -0.0005930 at 8192.

The register-K trial requires aligned F16 keys, D128, 16, 32 or 64 heads and Turing MMA support. At 64 heads, 512 queries and 2048 keys, it ran at 4.02237x vs K and 3.99530x vs U on GB10. RTX 3080 Ti gave 3.78726x and 3.78898x. A related full-model replay changed 1,824,564 of 2,690,304 scores and preserved all 2044 tested top-k sets. The RTX 3080 Ti four-layer slice gave +0.0000121 NLL at 8192 with microbatch one. It cannot establish full-model quality.

#### Register K on the current fork

**Hold 0031.** The target passed on both GPUs. A Qwen3 control lost speed on RTX 3080 Ti after the one allowed [linked confirmation](measurements.md#verdict).

Trial `il226` adds the F16 revision, a grid-size support check for all indexer paths and tests to `tb139` (`3faaf76b9`). The donor is `third_party/patches/ggml/0031-llmp-lightning-indexer-qtiled.patch`, unchanged at llmp `35f8df7b4` with the same MIT AND Apache-2.0 notice. The shared-K kernel in llmp staged 64 keys in shared memory even for 32 keys, where the original kernel already loaded Q just once per row. Each warp now loads a 16-key tile into registers, leaving Q and head weights in shared memory. Choose the split count from the kernel's active blocks per SM, device SM count, query rows, head tiles and key tiles. Neither device names nor memory type enter the decision.

On `spark-b` (GB10) and the workstation (RTX 3080 Ti), run `test-backend-ops perf -b CUDA0 -o LIGHTNING_INDEXER` in four paired blocks. The target was at least 1.05x with a lower bound above one against the previous fork at D128, 64 heads, 512 queries, 2048 F16 keys and 7680 past positions. The 32-key check used 512 past positions.

| GPU | 2048 keys vs previous | 2048 keys vs U | U to trial (us) | 32 keys vs U |
| --- | --- | --- | --- | --- |
| GB10 | 4.04063 [3.95690, 4.12614] | 4.01071 [3.95236, 4.06993] | 1023.28 to 255.14 | 1.22846 [1.19933, 1.25830] |
| RTX 3080 Ti | 3.78855 [3.78309, 3.79402] | 3.78566 [3.77989, 3.79143] | 1033.50 to 273.00 | 1.12687 [1.12580, 1.12794] |

Run `bench.py --gate --speed-slice --depth 8192` with both references, the default SWA policy and the settings above. GB10 ran the full DeepSeek-V4-Flash IQ2_XXS with `--gen 17`. RTX used the four-layer slice with `--gen 33` and 12 blocks against the previous fork. The other comparisons used four blocks.

| GPU | Reference | Prefill (t/s) | Ratio [95% interval] | Decode (t/s) | Ratio [95% interval] |
| --- | --- | --- | --- | --- | --- |
| GB10 | Previous | 484.59 to 490.30 | 1.01178 [1.01053, 1.01303] | 18.52 to 18.53 | 1.00080 [0.99868, 1.00292] |
| GB10 | U | 484.34 to 488.03 | 1.00762 [0.99835, 1.01698] | 18.31 to 18.53 | 1.01224 [1.00775, 1.01675] |
| RTX 3080 Ti | Previous | 9396.58 to 9461.51 | 1.00691 [1.00566, 1.00816] | 363.73 to 360.48 | 0.99106 [0.98083, 1.00139] |
| RTX 3080 Ti | U | 9395.14 to 9465.96 | 1.00754 [1.00582, 1.00925] | 361.31 to 363.01 | 1.00471 [0.99360, 1.01594] |

Nsight Systems recorded 17 indexer launches per 8192-token prompt on the RTX slice. The two prefill captures averaged 8.91 ms in those launches on the previous fork (1.05% of summed kernel time) and 2.37 ms in the new kernel. With `batched.py --depth 8192 --gen 64`, RTX aggregate decode against U went from 385.21 to 386.03 t/s at C1, 645.82 to 647.39 at C2 and 1012.02 to 1015.41 at C4. Per sequence the trial gave 386.03, 323.69 and 253.85 t/s. With two and four simultaneous server requests and 65 outputs, decode ratios against U were 1.00624 and 1.03165.

Against the previous fork, RTX fixed C1/C2/C4 passed on both the slice (0.99893 / 1.00834 / 1.00531) and Qwen3-1.7B Q8_0 at depth 4096 (0.99991 / 1.00145 / 1.00009). Two RTX comparisons remained inconclusive after 12 blocks each. Gemma 4 E2B Q4_K_M prefill gave 0.99359 [0.97749, 1.00996] at 1024 and 0.99441 [0.98305, 1.00590] at 4096. Slice decode at two server requests gave 1.00049 [0.97721, 1.02432]. The first and last of those intervals include losses larger than 2%. The GB10 run on this build covered the full DeepSeek model without the unrelated model controls.

Both GPUs passed 28 grid checks, 304 operator tests, 14 architecture cases and three CTests each. With `quality.py --attention --decode`, the full model matched U at 512 tokens in both modes. At 8192 the NLL changes were -0.0004151 for prefill and +0.0000678 for forced decode. The slice gave -0.0000004 and +0.0000121 at 8192.

On RTX, Qwen3-1.7B Q8_0 at 1024 tokens and 97 outputs had two linked losses against the previous fork. The indexer is absent from that model. The 9359 existing CUDA kernel bodies matched byte for byte and the trial added three. This does not explain the loss or exempt the control. Keep all 24 blocks. Do not repeat the same comparison again.

| Metric | First 12 ABBA (%) | 12 BAAB (%) | Pooled change [95% interval] (%) |
| --- | --- | --- | --- |
| Decode | -0.744 | -0.014 | -0.380 [-0.730, -0.028] |
| Wall throughput | -0.723 | -0.054 | -0.389 [-0.727, -0.050] |

## Concurrency checks

Fixed decode uses independent sequences. Concurrent server requests include prompt processing. Each cell gives ratios in concurrency order. Gemma used 4096 tokens and 128 fixed or 129 server outputs. DeepSeek used 8192 tokens and 64 fixed or 65 server outputs.

| Trial and reference | Fixed decode C1 / C2 / C4 | Server prefill 2 / 4 | Server decode 2 / 4 |
| --- | --- | --- | --- |
| 0018 Gemma GB10 vs P | 1.00045 / 1.00006 / 0.99976 | 1.01861 / 1.01482 | 0.99799 / 1.00202 |
| Same vs U | 1.06206 / 1.10758 / 1.07976 | 1.02434 / 1.02733 | 1.10065 / 1.07230 |
| 0018 Gemma RTX 3080 Ti vs P | 1.00062 / 1.00036 / 1.00135 | 1.00356 / 0.99968 | 0.99702 / 1.01178 |
| Same vs U | 0.99974 / 0.99604 / 0.99980 | 1.01061 / 1.00238 | 1.00941 / 1.00732 |
| 0031 register K, DeepSeek slice GB10 vs K | 1.00167 / 1.00913 / 0.99574 | 1.00044 / - | 1.00146 / - |
| Same vs U | 1.01759 / 1.00555 / 1.00536 | - / - | - / - |
| 0031 register K, DeepSeek slice RTX 3080 Ti vs K | 1.00013 / 1.00330 / 1.00344 | 1.00908 / 1.00959 | 1.01303 / 0.99830 |
| Same vs U | 1.00196 / 1.00278 / 1.00137 | 1.00881 / 1.00968 | 0.99225 / 0.99599 |

RTX 3080 Ti used 12 blocks for two Gemma requests vs P and both DeepSeek server comparisons vs U. Four DeepSeek requests vs K used 12 forward and 12 reverse blocks. The GB10 archive for this initial comparison ended during the two-request run against U. The remaining cells are open.
