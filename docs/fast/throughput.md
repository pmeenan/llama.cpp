# Phase 1 throughput and priorities

These short screens estimate how much speed is still available on the [priority workloads](plan.md#priority-workloads). Start with [what the engines do differently](execution-rules.md), the [order by measured gain](#provisional-order-by-measured-gain) and the [effects of individual changes](#individual-changes-on-the-current-fork). The [inventory](phase-1-inventory.md) reconciles the donor's 26 patches and 122 overlapping route labels. Only the combined build on one workload sets its throughput target. The ranking covers P1b, P1c and P1d together. No trial below has passed the production gates on these results alone.

## Landed fast branch screening summary (GB10 and RTX 3080 Ti)

Final Phase 1 two-block single-HEAD (`5beb82fbe`, code-identical to `9788b065f`) three-way closing matrix comparing upstream `master` (`a10292098`), `fast` (`5beb82fbe`), and `llmp` (`3c1be7502`, drafting and history prediction off) with F16 KV, FA on, and ordinary checkpoints enabled. Host prefixes `A` and `B` denote GB10 A (`spark`) and GB10 B (`spark-b`); `RTX 3080 Ti` rows are SM86. `fast` vs `master` reply percentages are throughput speedups (`master_ms / fast_ms - 1`); negative reply gap means `fast` was faster than `llmp`.

| Host and checkpoint | Prompt / output, ubatch | `master` reply | `fast` reply (`5beb82fbe`) | `llmp` reply | `fast` vs `master` (prefill / reply speedup) | Reply gap vs `llmp` [b1, b2] | Full-corpus / chat NLL vs `master` ([limit](measurements.md#quality) <= +0.001) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| A Gemma 4 31B Q8_0 | 4096 / 17, 4096 | 8,460.6 ms | 6,207.8 ms | 6,241.7 ms | +55.46% / +36.29% | -33.9 ms [-21.5, -46.4] | 144 raw WT2 (`5beb82fbe`, PPL ~18.4k): ub512 +0.00256 EXCEEDS, ub2048 +0.00741 EXCEEDS; 18 chat (`5b402defc`): ub512 -0.00114 PASS, ub2048 +0.00250 EXCEEDS (0 kernel bugs) |
| A Gemma 4 26B MXFP4_MOE | 4096 / 17, 4096 | 1,693.3 ms | 1,079.9 ms | 1,125.6 ms | +71.65% / +56.81% | -45.8 ms [-44.8, -46.7] | 144 raw WT2 (`5beb82fbe`): ub512 -0.01985 PASS, ub2048 -0.00698 PASS; 24 chat (`5b402defc`): ub512 -0.00441 PASS, ub2048 -0.01398 PASS |
| A GLM 4.7 Flash MXFP4_MOE | 4096 / 33, 4096 | 2,319.4 ms | 1,473.2 ms | 1,484.7 ms | +85.16% / +57.44% | -11.6 ms [-15.7, -7.4] | 141 full WT2 (`9788b065f`): ub2048 -0.00939 PASS, ub512 -0.00090 PASS (owner D-019 sign-off for +14.9 ms vs `5b402defc`, which failed at +0.1282/+0.0919) |
| B Qwen3.8 Flash Next IQ3_XXS | 4096 / 33, 4096 | 4,315.7 ms | 3,238.6 ms | 3,189.6 ms | +44.21% / +33.26% | +49.0 ms [+42.5, +55.6] | 101 full corpus ub512 (`125c4a7a8`): +0.00096 PASS (`5b402defc`: +0.00102 FAIL; multi-chunk ub2048 -0.00211 PASS, ub4096 -0.00105 PASS) |
| B DeepSeek V4 Flash IQ2_XXS | 8192 / 17, 512 | 17,814.4 ms | 13,478.7 ms | 13,170.7 ms | +34.67% / +32.17% | +308.0 ms [+356.7, +259.3] | 97 full corpus ub512 (`5beb82fbe`): +0.00076 PASS |
| B Qwen4 35B Q8_0 | 4096 / 33, 4096 | 2,339.7 ms | 1,611.0 ms | 1,556.5 ms | +70.46% / +45.23% | +54.5 ms [+58.8, +50.1] | 101 full corpus ub2048 (`5b402defc`): +0.00048 PASS (24 ub512 +0.00025 PASS; 8 ub4096 +0.00031 PASS) |
| A Gemma 4 31B Q4_K_XL | 4096 / 17, 512 | 6,561.8 ms | 5,788.8 ms | 5,459.0 ms | +15.46% / +13.35% | +329.8 ms [+328.4, +331.2] | 144 raw WT2 (`5beb82fbe`, PPL ~25.8k): ub512 +0.00184 EXCEEDS, ub2048 -0.00458 PASS; 18 chat (`5b402defc`): ub512 -0.00083 PASS, ub2048 +0.00184 EXCEEDS (0 kernel bugs) |
| RTX 3080 Ti Gemma 4 31B IQ2_XXS | 4096 / 129, 512 | 6,302.4 ms | 6,206.1 ms | 5,762.1 ms | +7.86% / +1.55% | +444.0 ms [+453.2, +434.8] | 144 raw WT2 ub512 (`5beb82fbe`, PPL ~348k): +0.01220 EXCEEDS; 18 chat ub512 (`5b402defc`): -0.00397 PASS |
| RTX 3080 Ti Gemma 4 26B IQ2_M | 4096 / 129, 256 | 1,882.9 ms | 1,821.2 ms | 1,708.2 ms | +9.53% / +3.39% | +113.0 ms [+123.1, +102.8] | 144 raw WT2 ub256 (`5beb82fbe`, PPL ~23.8k): -0.01259 PASS; 24 chat ub256 (`5b402defc`): chunk 1 +0.050 EXCEEDS, chunks 2-24 -0.00037 PASS |

On RTX 3080 Ti, `86de0f43a` ([RE-011](rough-edges.md#re-011)) eliminated the SM86 F16->F32 cuBLAS regression (`-0.017%` to `+0.098%` across all four shapes vs `a10292098`), and `d2596290d` reduced the `26B IQ2_M` reply gap vs `llmp` from `+154.9 ms` (`5b402defc`) to `+113.0 ms` (`5beb82fbe`). On chat-tuned Gemma 4 `-it` checkpoints, raw unformatted WikiText-2 has ~18k-348k baseline PPL where even upstream `master` (`a10292098`) on GB10 A shifts by `0.0018`-`0.0047` nats/token across `ub512` vs `ub2048` (`0.0047` on 26B MXFP4, `0.0036` on 31B Q8_0, `0.0018` on 31B Q4_K_XL).

## Remaining gaps to llmp

**How much of each large gap is left on GB10?** Each row compares the starting combination, an updated combination and llmp within a single short run. Both fork builds still save checkpoints. The two rightmost columns give a separate diagnostic with saves disabled on the updated build, when measured. It cannot count as a replacement for the same service with rollback. All differences are in ms per request. Positive gaps favor llmp. Subtract the time saved once from the initial reply gap to get the remaining reply gap.

| Model and microbatch | Combined builds | Changes | Reply gap at start | Reply ms saved | Reply gap left | First gap left | Reply gap without saves | First gap without saves |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DeepSeek V4 Flash IQ2_XXS 512 | `dk465` to `go538` | Wider experts, gate launch bound, attention, HC and layout | +2,605 | +2,096 | +510 | +365 | +469 | +271 |
| Qwen3.8 Flash Next IQ3_XXS 4096 | `ij434` to `nq540` | Wide experts, BF16 residual and down, fused reduction | +833 | +578 | +255 | +246 | +193 | +186 |
| Gemma 4 31B Q4_K_XL 512 | `dx497` to `gv535` | Packed Q4_K pair and one-token decode | +641 | +214 | +427 | +427 | +5 | -5 |
| Gemma 4 31B Q8_0 4096 | `dq409` to `gg528` | Dense tile order and selection | +555 | +488 | +68 | +105 | -242 | -232 |
| GLM 4.7 Flash MXFP4_MOE 4096 | `mdsg413` to `gf526` | Native experts and expanded FA2 | +340 | +399 | -59 | -28 | - | - |
| Qwen4 35B Q8_0 4096 | `w420` to `msc478` | BF16 intermediate storage, projection changes and host mask | +158 | +151 | +7 | +34 | -31 | -3 |

**Rates in the same comparisons.** Each row shows prefill / decode tokens per second on GB10 A or B, with checkpoints enabled. The last column subtracts the unrounded updated rates from llmp. Positive values mean llmp was faster. For decode, the harness subtracts the time for a one-output request from the time for the full reply. On DeepSeek, [variation in the short request](server-costs.md#testing-the-largest-gaps) makes this rate especially sensitive to timing. Use the measured reply gap above to rank that case.

| GB10 and checkpoint | Prompt / outputs, microbatch | Starting build | Updated build | llmp without drafting | llmp - updated |
| --- | ---: | ---: | ---: | ---: | ---: |
| B DeepSeek V4 Flash IQ2_XXS | 8192 / 17, 512 | `dk465` 550.80 / 18.40 | `go538` 641.42 / 18.28 | `3c1be7502` 660.32 / 22.29 | +18.90 / +4.00 |
| B Qwen3.8 Flash Next IQ3_XXS | 4096 / 33, 4096 | `ij434` 1,315.63 / 34.12 | `nq540` 1,613.17 / 34.26 | `3c1be7502` 1,785.85 / 34.62 | +172.68 / +0.36 |
| A Gemma 4 31B Q4_K_XL | 4096 / 17, 512 | `dx497` 899.73 / 10.32 | `gv535` 928.67 / 10.82 | `3c1be7502` 1,028.25 / 10.82 | +99.58 / -0.00 |
| A Gemma 4 31B Q8_0 | 4096 / 17, 4096 | `dq409` 925.37 / 6.65 | `gg528` 1,042.04 / 6.63 | `5d2c3dac4` 1,070.63 / 6.53 | +28.59 / -0.10 |
| A GLM 4.7 Flash MXFP4_MOE | 4096 / 33, 4096 | `mdsg413` 3,053.38 / 61.48 | `gf526` 4,310.50 / 62.37 | `3c1be7502` 4,186.46 / 58.88 | -124.04 / -3.49 |
| B Qwen4 35B Q8_0 | 4096 / 33, 4096 | `w420` 3,715.80 / 52.06 | `msc478` 4,319.27 / 51.80 | `3c1be7502` 4,477.63 / 49.69 | +158.37 / -2.10 |

The updated build is the one with all the listed changes. On Qwen4 the projection and BF16 changes alone (`c478`) put the reply +3.0 ms from llmp. Adding the host mask shortcut changed the reply by +4.2 ms. The short test gives no reason to credit that shortcut on this graph. The [quality warning](#gb10-rates-to-aim-for) applies to both builds.

The [per-build measurements](server-costs.md#testing-the-largest-gaps) give both rates, queue differences and block ranges. The following tables show the original request shapes and how each change affected the first output. Experiments still carry numerical risks. In particular, a wide Qwen4 run changed NLL, GLM uses a different attention implementation, and BF16 intermediate storage changes rounding.

**The updated combinations on the server.** Each row measures all four builds on the same GB10 in two mirrored blocks. Each cell pairs prefill and decode in tokens/s. For progress, divide current minus upstream by the combination minus upstream. Show this only when both blocks gain at least 2% over upstream and the block spread is smaller than the overall gain. A blank means the denominator is too small or inconsistent. The last column is the difference in whole reply time in ms, with the two-block range. Positive means the fork took longer than llmp. All comparisons keep ordinary checkpoint behavior and use llmp with drafting disabled.

| GB10, checkpoint and trial | Prompt / output, ubatch | Upstream | Current | Combined | llmp | Combined - current | Captured | Reply ms vs llmp [blocks] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A Gemma 4 31B Q4_K_XL `gv535` | 4096 / 17, 512 | 838.0 / 10.1 | 837.6 / 10.5 | 928.0 / 10.9 | 1,029.6 / 10.9 | +90.4 / +0.5 | -0.5% / 45.0% | +432.6 [+431.6, +433.5] |

**Starting comparisons.** A faster prompt can hide a slower decode. We use the same device with llmp drafting and history prediction disabled throughout.

These are the starting points for the [paired controls](server-costs.md#testing-the-largest-gaps). Use one build per row throughout. All have one active request, F16 KV and the normal checkpoint policy of each engine. Rates are prompt / decode tokens per second. Times are arithmetic means across four visits on each side in two mirrored blocks. First measures the request with a single output. Rest subtracts that from the longer request in the same visit. It includes queue and prefill differences between requests. First plus rest gives the full reply difference before rounding. Brackets show the two block differences. They show the spread across blocks.

| GB10, checkpoint and build | Prompt / output, microbatch | Combined | llmp | First ms | Rest ms | Reply ms [blocks] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B DeepSeek V4 Flash IQ2_XXS `dk465` | 8192 / 17, 512 | 550.5 / 18.6 | 662.9 / 19.4 | +2,525 | +32 | +2,557 [+2,551, +2,563] |
| B Qwen3.8 Flash Next IQ3_XXS `ij434` | 4096 / 33, 4096 | 1,321.2 / 34.5 | 1,791.0 / 34.9 | +813 | +12 | +826 [+819, +832] |
| A Gemma 4 31B UD-Q4_K_XL `dx497` | 4096 / 17, 512 | 895.8 / 10.4 | 1,027.2 / 10.9 | +585 | +65 | +650 [+647, +654] |
| A Gemma 4 31B Q8_0 `dq409` | 4096 / 17, 4096 | 915.6 / 6.7 | 1,071.9 / 6.5 | +652 | -56 | +596 [+575, +617] |
| A GLM 4.7 Flash MXFP4_MOE `mdsg413` | 4096 / 33, 4096 | 3,050.1 / 62.8 | 4,244.5 / 60.1 | +378 | -23 | +355 [+349, +361] |
| B Qwen4 35B-A3B Q8_0 `w420` | 4096 / 33, 512 | 1,934.0 / 51.9 | 2,157.9 / 50.3 | +220 | -20 | +200 [+198, +202] |
| B Qwen3.8 Flash Next IQ3_XXS `ij434` | 4096 / 33, 512 | 1,082.1 / 34.2 | 1,111.7 / 35.1 | +101 | +24 | +124 [+122, +127] |
| B Qwen4 35B-A3B Q8_0 `c456` | 4096 / 33, 4096 | 4,203.5 / 51.4 | 4,488.0 / 49.6 | +62 | -23 | +39 [+33, +45] |
| A Gemma 4 26B-A4B UD-Q4_K_M `mg433` | 4096 / 17, 4096 | 4,428.1 / 53.0 | 4,812.7 / 47.0 | +74 | -38 | +36 [+35, +36] |
| A Gemma 4 26B-A4B Q8_0 `mg433` | 4096 / 17, 4096 | 4,220.6 / 49.1 | 4,490.7 / 44.3 | +58 | -35 | +23 [+20, +26] |
| A Gemma 4 26B-A4B MXFP4_MOE `mg433` | 4096 / 129, 4096 | 5,188.5 / 57.1 | 4,761.8 / 59.5 | -71 | +90 | +19 [+12, +26] |
| A Inkling 2 Mini Q8_K_XL `im418` | 4096 / 33, 512 | 1,333.3 / 33.7 | 1,319.8 / 33.1 | -31 | -17 | -48 [-51, -45] |
| A Gemma 4 26B-A4B MXFP4_MOE `mg433` | 4096 / 17, 4096 | 5,204.5 / 56.5 | 4,704.6 / 62.9 | -84 | +29 | -55 [-58, -52] |
| A GLM 4.7 Flash MXFP4_MOE `mdsg413` | 4096 / 33, 512 | 2,442.3 / 63.2 | 1,825.5 / 61.8 | -567 | -12 | -579 [-584, -574] |

The same GLM model gives different answers at 512 and 4096. The smaller setting already beats llmp on that workload. At 4096 the additional controls below isolate expansion and the kernel used for the expanded attention. Qwen4's BF16 trial at 4096 and the earlier 512 build differ in more than batch size. The [precision controls](server-costs.md#qwen-prefill-precision) measure the storage policies separately. See [Clef-2](#clef-2-decisions-on-gb10) for the missing GGUF match.

On the large RTX checkpoints compare the [kernel, checkpoint and sampling controls](#combined-server-including-checkpoint-timing) in the same run. Never subtract a saving measured with one pause, quantization or request length from the gap measured with another.

**What the additional controls explain.** Start again from the initial build on that panel. Change one component or group at a time. Each row ends at llmp's ordinary settings on the same run. Savings are in ms to first token, positive for less time spent. The remaining time is the last arm minus llmp. Disabling checkpoints measures the cost of the policy and can change batch shapes. That result is diagnostic only.

| GB10 prefill comparison | Start ms behind | Change | Saved ms | Still behind ms | Reply gap ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| DeepSeek, additional gate, layout and HC changes | +2,466 | `ic524` then `go538` then `go538-off` | +1,460 / +642 / +94 | +271 | +469 |
| Qwen3.8 additional BF16 expert store | +820 | `nj510` then `nq540` then `nq540-off` | +498 / +77 / +60 | +186 | +193 |
| Gemma 4 31B Q4_K_XL with one-token GLU | +569 | `fq527` then `gv535` then `gv535-off` | +141 / +1 / +432 | -5 | +5 |
| DeepSeek V4 Flash from dk465 | +2,525 | `base-off` | +62 | +2,464 | +2,536 |
| DeepSeek V4 Flash from dk465 | +2,525 | `kd507` | +238 | +2,288 | +2,365 |
| DeepSeek V4 Flash from dk465 | +2,525 | `kr507` | +170 | +2,355 | +2,440 |
| DeepSeek, gate then combined up and activation | +2,593 | `ws523` then `is524` then `id524` then `ic524` | +477 / +562 / +272 / +206 | +1,076 | +1,130 |
| Qwen3.8 Flash Next from ij434 | +817 | `ip489` then `nip502` then `nj510` then `nj510-off` | +391 / +70 / +34 / +61 | +262 | +282 |
| Gemma 4 31B Q4_K_XL from dx497 | +579 | `base-off` | +439 | +140 | +221 |
| Gemma 4 31B Q4_K_XL from dx497 | +584 | `fq527` then `fq527-off` | +139 / +445 | +1 | +76 |
| Gemma 4 31B Q4_K_XL, saves off first | +584 | `base-off` then `fq527-off` | +441 / +143 | +1 | +76 |
| Gemma 4 31B Q8_0, attention then Q8 tiles | +601 | `dx497` then `gt528` then `gg528` then `gg528-off` | -5 / +7 / +493 / +337 | -232 | -242 |
| Gemma 4 31B Q8_0, saves off first | +601 | `base-off` then `gg528-off` | +298 / +535 | -232 | -242 |
| Gemma 4 31B Q8_0 wide from dq409 | +627 | `base-off` | +354 | +273 | +232 |
| Qwen4 at 4096 from w420 | +188 | `c456` then `c478` then `msc478` then `msc478-off` | +122 / +33 / -1 / +36 | -3 | -31 |
| GLM from mdsg413 | +363 | `gn513` then `gnd513` then `gdq513` | +3 / +3 / +33 | +323 | +305 |
| GLM, expanded then native FA2 | +363 | `gdq513` then `geq522` then `gf526` | +38 / -363 / +716 | -28 | -59 |
| GLM from mdsg413 | +360 | `ge522` | -366 | +726 | +693 |
| GLM from mdsg413 | +360 | `gdq513` then `geq522` | +42 / -368 | +687 | +651 |

Each alternative starts from its own measured base. Two rows on the same checkpoint can account for the same work. The remainder is a measured difference. Assigning it to an individual operator requires a separate control.

**Near-capacity RTX models.** These [eight-way runs](server-costs.md#separating-checkpoint-timing-sampling-and-kernels) have 250 ms between requests. Compare the same client and runtime visits throughout. Start with the current fork minus llmp. First add the kernel trial. Then add the parallel checkpoint transfer and greedy device sampling together. Credit each step only once. The last three columns give the remaining gap to llmp. All times are arithmetic means in ms, with two block differences for complete replies.

| GPU, checkpoint and trial | Prompt / output, microbatch | Start | Saved by kernels | Saved with server changes | First | Rest | Reply [blocks] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3080 Ti Gemma 4 31B UD-IQ2_XXS `dp388` | 4096 / 129, 512 | +610 | +48 | +318 | +117 | +127 | +244 [+238, +250] |
| 3080 Ti Gemma 4 26B-A4B UD-IQ2_M `gi429` | 4096 / 129, 256 | +229 | +37 | +106 | +40 | +46 | +85 [+84, +86] |
| 4080 SUPER Gemma 4 31B UD-IQ3_XXS `nc455` | 4096 / 129, 512 | +799 | +98 | +562 | +115 | +23 | +139 [+129, +149] |
| 4080 SUPER Gemma 4 26B-A4B UD-IQ3_S `gi429` | 4096 / 129, 512 | +166 | +7 | +126 | -45 | +78 | +33 [+31, +35] |
| 4080 SUPER Qwen4 35B-A3B IQ3_XXS + ngram Q8_0 `v479` | 1024 / 256, 128 | +247 | +124 | +70 | -99 | +152 | +54 [+48, +59] |

On the 3080 Ti with 31B IQ2_XXS, about half the remaining 244 ms occurred before the first token. On the 4080 SUPER with 31B IQ3_XXS, the first response accounted for 115 ms of the 139 ms left. The Qwen4 comparison on the 4080 SUPER estimates 99 ms less for a single output and 152 ms more for the rest by subtracting two separate requests. Measuring from first to last text in a single streamed reply separately found a 61 ms difference. Use this second measurement for the interval within one reply. The [greedy controls](server-costs.md#greedy-decode-without-drafting) and [Qwen4 traces](server-costs.md#qwen4-on-a-16-gb-rtx-4080-super) give independent evidence on where to look. Background transfers may extend past the reply.

**Updated 31B runs.** The [single-request streaming controls](server-costs.md#separating-checkpoint-timing-sampling-and-kernels) on the same IQ checkpoints below time one 129-token stream directly. Both kernel comparisons overlap checkpoint transfer with the response and sample on the GPU. Turning saves off for the final diagnostic also changes how the server splits the prompt. These are separate visits from the eight-way comparisons above. Each column is a gap in ms versus the llmp measured in these visits.

| GPU and quant | Before, dp388 | With extra kernels | First text gap | First to last gap | Reply gap | Reply gap without saves |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3080 Ti IQ2_XXS | +200 | `nw455` | +103 | +30 | +132 | +36 |
| 4080 SUPER IQ3_XXS | +189 | `nc455` | +108 | +28 | +135 | +38 |

**Updated 26B runs.** For an individual streamed reply on the 3080 Ti IQ2_M model, changing the save from ordinary to parallel cut the gap from 158 to 96 ms. On the 4080 SUPER IQ3_S model it fell from 141 to 23 ms. In the latter case, a faster first response partly hid a 68 ms generation cost. [Separate graph traces](server-costs.md#waiting-between-decode-steps) put 18 ms more between steps on that GPU and 36 ms more inside the graphs. The donor started the next step early on Gemma, with no history drafter. The Qwen4 traces show a different schedule.

## Provisional order by measured gain

Choose one full checkpoint and fixed output count per priority text workload on GB10. Take the fastest observed prefill at that shape. Qwen4 uses 17 outputs in this ranking. The 33-output comparison below has its own control. Keep both rates and both controls from the same two-block comparison on the same host. Where both GB10s measured the same checkpoint and token counts, take the faster prefill. Rank those builds by the relative gain over current at that same microbatch. This avoids ranking a slow configuration first just because it made up a large deficit. The next table includes the other checkpoints. Individual removals explain the order within a group. A millisecond saving at a long depth can matter even if the relative change is small. Show decode beside prefill because the same change can slow generation. There is no assumed mix of requests across models, GPUs or phases.

| Priority on GB10 | Trial | Microbatch | Prefill % [blocks] | Prompt ms saved | Decode % [blocks] | Remaining tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1. Gemma 4 26B MXFP4_MOE | A `mg433` | 4096 | +68.09 [+67.88, +68.31] | 474.5 | -0.34 [-0.44, -0.24] | +2,381.08 / -0.19 |
| 2. Qwen4 35B Q8_0 | B `c478` (NLL high) | 4096 | +63.60 [+63.27, +63.93] | 547.3 | -0.30 [-0.38, -0.21] | +1,850.37 / -0.16 |
| 3. Gemma 4 31B Q8_0 | A `gh555` (no NLL on this run) | 4096 | +49.87 [+49.63, +50.12] | 1,722.0 | +0.10 [+0.10, +0.10] | +394.76 / +0.01 |
| 4. DeepSeek V4 Flash IQ2_XXS | B `rd554` (no NLL on this run) | 512 | +34.69 [+34.43, +34.96] | 4,163.6 | +0.11 [-0.03, +0.25] | +175.83 / +0.02 |
| 5. Qwen3.8 Flash Next IQ3_XXS | A `nq540` (no NLL on this run) | 4096 | +20.57 [+20.47, +20.67] | 491.3 | +1.23 [+1.11, +1.35] | +292.59 / +0.42 |
| 6. Inkling 2 Mini IQ3_S | B `im418` | 512 | +12.70 [+12.43, +12.97] | 310.4 | -0.43 [-0.53, -0.32] | +188.78 / -0.25 |
| Additional screen. GLM 4.7 Flash MXFP4_MOE | A `gf526` (no NLL on this run) | 4096 | +87.52 [+87.15, +87.89] | 816.1 | +4.85 [+4.81, +4.90] | +2,050.18 / +2.94 |

DeepSeek uses 8192 prompt tokens with ordinary sliding-window attention. The others use 4096. GLM is outside the named priority set. Its large result warrants a separate row. Expanded attention changes calculation order, and this screen has no quality verdict. For example, a 25.42% gain with `dq409` on 31B Q8_0 at microbatch 4096 still leaves prefill below its 512 rate. A checkpoint's best prefill and best decode may also come from different builds. Keep both rates from the selected build. Treat results with numerical drift as diagnostic. A ranking within the spread of the two blocks is provisional.

Gemma 4 26B expert products and Qwen4 hyperconnection (HC) projections and input preparation account for large gains in the priority set. Compare [first changes in isolation](#individual-changes-on-the-current-fork) with [their contributions in a stack](#what-accounts-for-the-gains). Two results help decide where to start. Grouping on Gemma depends on tile width. Scale lookup helps at both microbatch sizes and on lower-bit RTX weights. Keep Qwen4's routed products and HC work together in the estimate until their shared inputs have been accounted for.

## GB10 rates to aim for

Within each checkpoint and prompt size, take the highest prefill rate observed in the shortlisted combinations. Keep decode, upstream and current from that same comparison. These are provisional throughput targets, including configurations with quality risks. A short screen cannot distinguish very close alternatives. The table separates a speedup at a particular microbatch from the absolute rate available when the microbatch can change.

In the last column, 100% means the current fork has reached the trial rate relative to upstream. A dash means this screen gives no stable, positive gap over upstream from which to compute a percentage. A trial can be slower than current.

| Device, model and trial | pp/tg, microbatch | Upstream | Current | Trial | Trial - current | Captured |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B Qwen4 35B Q8_0 `c478` | 4096/17, 4096 | 2,578.44 / 51.37 | 2,909.29 / 52.69 | 4,759.66 / 52.53 | +1,850.37 / -0.16 | 15.2% / 113.4% |
| B Qwen4 35B Q8_0 `rw554` | 4096/33, 4096 | 2,581.18 / 51.36 | 2,924.25 / 52.81 | 4,812.26 / 52.66 | +1,888.00 / -0.15 | 15.4% / 111.6% |
| A Gemma 4 26B MXFP4_MOE `mg433` | 4096/17, 4096 | 3,495.84 / 47.99 | 3,496.71 / 56.49 | 5,877.78 / 56.29 | +2,381.08 / -0.19 | 0.0% / 102.3% |
| A Gemma 4 26B Q8_0 `mg433` | 4096/17, 4096 | 3,157.06 / 43.09 | 3,153.23 / 49.85 | 4,752.57 / 49.65 | +1,599.34 / -0.20 | -0.2% / 103.0% |
| A Gemma 4 26B UD-Q4_K_M `mg433` | 4096/17, 4096 | 3,240.13 / 46.24 | 3,237.38 / 54.24 | 4,911.11 / 54.03 | +1,673.72 / -0.21 | -0.2% / 102.7% |
| A Gemma 4 31B Q8_0 `gh555` | 4096/17, 4096 | 791.86 / 6.22 | 791.53 / 6.71 | 1,186.29 / 6.72 | +394.76 / +0.01 | -0.1% / 98.7% |
| A Gemma 4 31B UD-Q4_K_XL `sh553` | 4096/17, 512 | 926.99 / 10.13 | 927.61 / 10.47 | 1,045.99 / 10.99 | +118.38 / +0.52 | 0.5% / 39.5% |
| B DeepSeek V4 IQ2_XXS `rd554` | 8192/17, 512 | 506.74 / 18.46 | 506.79 / 18.64 | 682.62 / 18.66 | +175.83 / +0.02 | 0.0% / - |
| B DeepSeek V4 IQ2_XXS `kwg414` | 12288/17, 512 full SWA | 391.65 / 16.27 | 391.31 / 16.39 | 412.20 / 16.39 | +20.89 / +0.01 | -1.7% / - |
| A Qwen3.8 IQ3_XXS `nq540` | 4096/33, 4096 | 1,308.96 / 33.15 | 1,422.41 / 34.51 | 1,715.00 / 34.94 | +292.59 / +0.42 | 27.9% / 76.3% |
| B Qwen3.8 IQ3_XXS `ri554` | 4096/33, 4096 | 1,303.25 / 32.99 | 1,416.02 / 34.28 | 1,665.33 / 34.76 | +249.32 / +0.48 | 31.1% / 72.9% |
| A GLM 4.7 Flash MXFP4_MOE `gf526` | 4096/33, 4096 | 2,344.13 / 59.83 | 2,342.48 / 60.60 | 4,392.66 / 63.54 | +2,050.18 / +2.94 | -0.1% / 20.7% |
| A Inkling 2 Mini Q8_K_XL `im418` | 4096/33, 512 | 1,494.78 / 33.54 | 1,499.70 / 33.94 | 1,631.82 / 33.89 | +132.11 / -0.05 | 3.6% / - |
| B Inkling 2 Mini IQ3_S `im418` | 4096/33, 512 | 1,493.81 / 54.03 | 1,486.65 / 57.51 | 1,675.43 / 57.26 | +188.78 / -0.25 | -3.9% / 107.6% |

**Where the fastest choice needs a quality warning.** Compare negative log likelihood (NLL) per token against upstream. Each NLL value includes the context length of its one-chunk check. The workload column gives the speed test lengths. DeepSeek's 8192-token run has only a 4096-token check for the alternative. The table pairs the fastest raw observation with the fastest tested alternative within +0.001 on its own short check. They can come from separate mirrored runs. A dash indicates a missing check or no alternative meeting that threshold. Neither column establishes production quality.

| Workload | Raw trial | NLL change (context) | Alternative | Upstream | Current | Alternative prefill / decode | NLL change (context) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B Qwen4 35B Q8_0 (4096 / 17 tokens) | `c478` | +0.003077 (4096) | `c456` | 2,587.80 / 50.94 | 2,914.68 / 52.44 | 4,621.70 / 52.20 | -0.007292 (4096) |
| B Qwen4 35B Q8_0 (4096 / 33 tokens) | `rw554` | - | - | - | - | - | - |
| A Gemma 4 31B Q8_0 (4096 / 17 tokens) | `gh555` | - | `dq398` | 962.68 / 6.63 | 963.25 / 6.73 | 1,046.61 / 6.73 | +0.000000 (4096) |
| A Gemma 4 31B UD-Q4_K_XL (4096 / 17 tokens) | `sh553` | - | `dx497` | 922.08 / 10.19 | 922.85 / 10.51 | 983.93 / 10.47 | -0.029430 (4096) |
| B DeepSeek V4 IQ2_XXS (8192 / 17 tokens) | `rd554` | - | `dk465` | 507.31 / 18.48 | 507.89 / 18.62 | 583.11 / 18.66 | +0.000229 (4096) |
| B DeepSeek V4 IQ2_XXS (12288 / 17 tokens) | `kwg414` | +0.002737 (12288) | - | - | - | - | - |
| A Qwen3.8 IQ3_XXS (4096 / 33 tokens) | `nq540` | - | - | - | - | - | - |
| B Qwen3.8 IQ3_XXS (4096 / 33 tokens) | `ri554` | - | `ip489` | 1,303.97 / 33.24 | 1,415.56 / 34.55 | 1,594.98 / 34.85 | -0.002029 (4096) |
| A GLM 4.7 Flash MXFP4_MOE (4096 / 33 tokens) | `gf526` | - | `mdsg413` | 2,342.85 / 60.38 | 2,343.70 / 61.25 | 3,081.59 / 63.79 | +0.000027 (4096) |

The Qwen4 screens with 17 and 33 outputs have separate controls. Compare `rw554` only with its 33-output baseline for the impact of sharing inputs. It retains the BF16 policies and projection changes from `c478`. That earlier build increased NLL by 0.003077 nats per token at 4096. The later host mask and packing changes do not establish a fix. The Qwen4 throughput target remains diagnostic.

For 31B Q8_0 the initial `dq409` stack was faster at 512 than at 4096. The column grouping trial changes which products run efficiently at 4096. On Qwen3.8 the first wide trial (`ij434`) was 0.38% slower than the current fork for prefill and trailed llmp by 26% on the server. Pairing the experts at this width and fusing HC post-processing with normalization (`ip489`) raised fixed prefill to 1594.98 tok/s. The 512-token results cannot predict performance at 4096 because the expert product changes. Keep the measured changes at microbatch 512 for servers that need it. Clef-2 has a [separate decision rate](#clef-2-decisions-on-gb10).

## Combined server including checkpoint timing

These are separate cold-request measurements with 250 ms between requests. Start with the same kernel build, freeze the checkpoint at its original boundary, copy the retained bytes after the response and run greedy sampling on the device. Compare the resulting server with the current fork and llmp in that run. All rates are prefill / decode in tokens/s. The last column is combined reply time minus llmp reply time in ms. Positive means the user waited longer with the trial. The planned pause is outside both reply times.

| Device, model and trial | Input/output, microbatch | Current | Kernels | Combined | llmp | Reply gap, ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B Qwen4 35B Q8_0 `c456` | 4096/33, 4096 | 2,664.61 / 51.83 | 4,201.19 / 52.39 | 4,225.90 / 52.33 | 4,311.74 / 55.46 | +53.8 |
| B Qwen4 35B Q8_0 `q447` | 4096/33, 4096 | 2,672.17 / 52.24 | 3,935.84 / 52.15 | 3,953.52 / 52.70 | 4,300.66 / 56.31 | +122.4 |
| A Gemma 4 26B MXFP4_MOE `mg433` | 4096/17, 4096 | 3,037.48 / 55.80 | 5,178.35 / 56.69 | 5,456.52 / 56.24 | 4,901.57 / 57.55 | -78.5 |
| 12 GB Gemma 4 31B UD-IQ2_XXS `dp388` | 4096/33, 512 | 1,179.50 / 44.74 | 1,191.76 / 45.28 | 1,313.29 / 45.24 | 1,350.80 / 47.87 | +125.2 |
| 12 GB Gemma 4 31B UD-IQ2_XXS `dp388` | 4096/129, 512 | 1,177.42 / 44.47 | 1,191.11 / 44.55 | 1,307.89 / 45.05 | 1,355.85 / 46.90 | +222.3 |
| 12 GB Gemma 4 26B UD-IQ2_M `gi429` | 4096/129, 256 | 3,370.81 / 142.32 | 3,487.10 / 147.20 | 4,030.58 / 161.61 | 4,299.88 / 173.81 | +119.2 |
| 12 GB Gemma 4 26B UD-IQ2_M `gi429` | 4096/33, 256 | 3,699.68 / 169.59 | 3,817.95 / 159.94 | 4,128.79 / 162.32 | 4,305.14 / 172.79 | +52.6 |
| 16 GB Gemma 4 31B UD-IQ2_M `nw455` | 4096/33, 512 | 1,336.72 / 48.05 | 1,363.31 / 47.41 | 1,658.52 / 48.37 | 1,748.34 / 46.84 | +105.4 |
| 16 GB Gemma 4 31B UD-IQ3_XXS `nc455` | 4096/33, 512 | 1,484.54 / 43.67 | 1,513.38 / 43.18 | 1,867.62 / 44.71 | 1,966.83 / 44.69 | +110.0 |
| 16 GB Gemma 4 31B UD-IQ3_XXS `nc455` | 4096/129, 512 | 1,461.68 / 42.41 | 1,485.60 / 42.98 | 1,833.00 / 43.63 | 1,935.79 / 44.37 | +167.6 |
| 16 GB Gemma 4 26B UD-IQ3_S `gi429` | 4096/129, 512 | 5,881.83 / 147.31 | 6,114.45 / 142.20 | 7,153.89 / 150.05 | 6,576.98 / 163.35 | +19.1 |
| 16 GB Gemma 4 26B UD-IQ3_S `gi429` | 4096/33, 512 | 6,114.58 / 139.19 | 6,134.41 / 146.20 | 7,189.32 / 147.36 | 6,659.79 / 171.75 | -14.4 |
| 16 GB Qwen4 35B IQ3_XXS + ngram Q8_0 `v479` | 1024/256, 128 | 2,300.27 / 126.60 | 2,292.07 / 131.27 | 2,431.25 / 136.66 | 2,559.10 / 148.02 | +164.4 |

The combined trial kept the kernel run's tokens on these inputs. These screens test a particular schedule. Background work can outlast the pause. See the [full seven-arm results](server-costs.md#copying-a-frozen-checkpoint-after-the-reply) for upstream, both copy schedules, memory use and unfinished copies. The [consecutive turns](server-costs.md#consecutive-chat-turns) include actual reuse and rollback.

## How much sooner the reply finished

All entries are ms for the longer response above, from sending the prompt to receiving the reply. U is upstream. The three savings columns give the reduction in that time when adding the kernel build to current, then retaining a frozen checkpoint and delaying the host copy, then moving greedy sampling to the device. Each step uses the preceding arm in the same comparison. A negative saving means the step took longer. Timing includes contention with unfinished work from the preceding turn.

The total is measured directly from current to the final build. Brackets give the two block differences. All rate and duration summaries here use geometric means. Milliseconds from the same sequence of measured arms explain the total, up to rounding. Do not combine these with the fixed-batch changes above.

| Device, model and trial | U | Current | Kernels saved | Checkpoint saved | Sampling saved | Total saved [blocks] | Combined | llmp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B Qwen4 35B Q8_0 `c456` (33 outputs) | 2,337.8 | 2,154.6 | +568.8 | +6.5 | -1.5 | +573.8 [+567.8, +579.7] | 1,580.8 | 1,527.0 |
| B Qwen4 35B Q8_0 `q447` (33 outputs) | 2,338.0 | 2,145.4 | +491.0 | +10.5 | +0.6 | +502.1 [+498.3, +506.0] | 1,643.3 | 1,520.8 |
| A Gemma 4 26B MXFP4_MOE `mg433` (17 outputs) | 1,673.0 | 1,635.2 | +562.0 | +33.1 | +5.0 | +600.1 [+599.9, +600.3] | 1,035.2 | 1,113.7 |
| 12 GB Gemma 4 31B UD-IQ2_XXS `dp388` (33 outputs) | 4,197.9 | 4,187.9 | +44.2 | +314.8 | +2.7 | +361.7 [+361.3, +362.1] | 3,826.2 | 3,701.0 |
| 12 GB Gemma 4 31B UD-IQ2_XXS `dp388` (129 outputs) | 6,398.5 | 6,357.1 | +45.0 | +308.2 | +31.2 | +384.4 [+366.6, +402.2] | 5,972.8 | 5,750.4 |
| 12 GB Gemma 4 26B UD-IQ2_M `gi429` (129 outputs) | 2,103.6 | 2,114.6 | +70.1 | +150.2 | +86.0 | +306.3 [+297.0, +315.7] | 1,808.3 | 1,689.1 |
| 12 GB Gemma 4 26B UD-IQ2_M `gi429` (33 outputs) | 1,294.4 | 1,295.9 | +23.0 | +87.8 | -4.3 | +106.5 [+102.9, +110.2] | 1,189.3 | 1,136.7 |
| 16 GB Gemma 4 31B UD-IQ2_M `nw455` (33 outputs) | 3,730.7 | 3,730.7 | +51.0 | +534.0 | +14.2 | +599.3 [+579.9, +618.7] | 3,131.4 | 3,026.0 |
| 16 GB Gemma 4 31B UD-IQ3_XXS `nc455` (33 outputs) | 3,505.2 | 3,492.0 | +43.0 | +532.9 | +7.3 | +583.2 [+568.2, +598.2] | 2,908.8 | 2,798.8 |
| 16 GB Gemma 4 31B UD-IQ3_XXS `nc455` (129 outputs) | 5,894.0 | 5,820.3 | +85.2 | +527.3 | +39.2 | +651.6 [+632.8, +670.6] | 5,168.6 | 5,001.0 |
| 16 GB Gemma 4 26B UD-IQ3_S `gi429` (129 outputs) | 1,608.6 | 1,565.5 | -4.8 | +114.7 | +30.0 | +139.9 [+127.9, +151.8] | 1,425.6 | 1,406.5 |
| 16 GB Gemma 4 26B UD-IQ3_S `gi429` (33 outputs) | 896.0 | 901.3 | +11.4 | +99.9 | +3.0 | +114.3 [+105.6, +123.1] | 786.9 | 801.4 |
| 16 GB Qwen4 35B IQ3_XXS + ngram Q8_0 `v479` (256 outputs) | 2,477.0 | 2,459.8 | +70.5 | +37.7 | +64.4 | +172.6 [+162.8, +182.3] | 2,287.2 | 2,122.9 |

The kernel, checkpoint and sampling amounts depend on the order in which they were enabled. In particular the checkpoint comparison includes buffer preparation and retention policy as well as the timing of the copy. For long replies the [concurrent copy](server-costs.md#copying-a-frozen-checkpoint-after-the-reply) can leave less work for the next turn. An off switch omits useful work and is excluded from the combined target.

## Server changes on the current fork

The independent columns each start from Current. They show milliseconds saved per completed request. A negative number means a slower reply. Full measures kernels, concurrent checkpoint transfer and device sampling in one run. Its rate is prefill / decode in tokens/s. The reply gap is Full minus llmp in ms. A positive gap means llmp still finishes sooner. See [the measured schedules](server-costs.md#separating-checkpoint-timing-sampling-and-kernels) for time left after the response and token checks.

| Device, model and trial | Input/output, microbatch | After reply | During generation | Device sampling | Kernels | Full saved | Full rate | llmp rate | Reply gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 12 GB Gemma 4 31B UD-IQ2_XXS `dp388` | 4096/129, 512 | +296.1 | +294.8 | +25.4 | +48.1 | +366.1 | 1,310.97 / 45.13 | 1,361.92 / 47.25 | +243.8 |
| 12 GB Gemma 4 26B UD-IQ2_M `gi429` | 4096/129, 256 | +70.1 | +69.3 | +28.7 | +37.4 | +143.7 | 4,162.96 / 168.52 | 4,337.63 / 179.31 | +85.3 |
| 16 GB Gemma 4 31B UD-IQ3_XXS `nc455` | 4096/129, 512 | +545.0 | +541.6 | +71.7 | +97.5 | +659.8 | 1,856.58 / 44.83 | 1,959.15 / 45.20 | +139.0 |
| 16 GB Gemma 4 26B UD-IQ3_S `gi429` | 4096/129, 512 | +86.6 | +103.6 | +22.1 | +7.1 | +133.0 | 7,139.93 / 151.12 | 6,620.50 / 166.42 | +32.9 |
| 16 GB Qwen4 35B IQ3_XXS + ngram Q8_0 `v479` | 1024/256, 128 | +53.8 | +76.0 | +91.6 | +124.2 | +193.9 | 2,467.97 / 137.39 | 1,994.23 / 149.63 | +53.3 |

Keep this measurement separate from the earlier after-reply combination. The copy, sampling and kernel amounts overlap. Their sum is not a throughput target.

## Individual changes on the current fork

This order compares first imports in isolation on GB10. Each row starts from `g344`. Rank by relative prefill change and show time saved for that prompt as a second measure. The trials use one request, the GGUFs above and F16 KV. A group with multiple operations is one comparison. Only the build as a whole earned the reported difference. The [measurements with other changes already enabled](#what-accounts-for-the-gains) show why the order can change after a port. Do not total the rows. The last column gives nats/token relative to upstream on the accompanying short perplexity test. A dash means no paired value in that panel.

| Tested change | Trial | Input / output, microbatch | Prefill % [blocks] | Prompt ms saved | Decode % [blocks] | Remaining tokens/s | NLL change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1. Gemma 31B Q8_0 direct packing and grouped ordinary and fused products | `qh555` | 4096 / 17, 4096 | +37.07 [+36.69, +37.44] | 1,408.2 | -0.10 [-0.23, +0.04] | +291.54 / -0.01 | - |
| 2. Qwen4 HC projections and preparation | `h347` | 4096 / 17, 4096 | +16.98 [+16.77, +17.20] | 203.4 | -0.34 [-0.52, -0.16] | +496.58 / -0.18 | +0.000904 |
| 3. Gemma 26B grouped expert tiles | `gg347` | 4096 / 17, 4096 | +12.50 [+12.43, +12.58] | 129.5 | -0.01 [-0.09, +0.07] | +439.43 / -0.01 | +0.000000 |
| 4. Qwen4 routed products and repeated-ID guard | `e347` | 4096 / 17, 4096 | +11.64 [+11.62, +11.65] | 146.0 | -0.10 [-0.29, +0.10] | +340.23 / -0.05 | +0.000000 |
| 5. Qwen3.8 wide paired IQ experts with IQ4_NL down | `wf495` | 4096 / 33, 4096 | +10.51 [+10.16, +10.85] | 274.1 | -0.26 [-0.28, -0.25] | +149.30 / -0.09 | - |
| 6. Gemma 26B scale lookup | `sc347` | 4096 / 17, 4096 | +9.36 [+9.31, +9.42] | 99.8 | -0.12 [-0.27, +0.04] | +329.10 / -0.07 | +0.000000 |
| 7. Inkling IQ3_S loop, bias and convolution | `ic418` | 4096 / 33, 512 | +8.98 [+8.96, +9.01] | 225.7 | -0.07 [-0.19, +0.05] | +134.42 / -0.04 | +0.000427 |
| 8. Gemma 31B Q4_K_XL direct packing and paired product | `qk533` | 4096 / 17, 512 | +7.83 [+7.78, +7.88] | 321.9 | -0.05 [-0.17, +0.07] | +72.32 / -0.01 | - |
| 9. Gemma 31B Q8_0 direct packing at 4096 | `dn388` | 4096 / 17, 4096 | +7.36 [+7.36, +7.37] | 357.2 | -0.06 [-0.19, +0.07] | +57.93 / -0.00 | - |
| 10. Gemma 26B native expert products | `nf347` | 4096 / 17, 4096 | +7.14 [+7.12, +7.16] | 77.7 | -0.07 [-0.09, -0.06] | +250.95 / -0.04 | +0.000000 |
| 11. DeepSeek IQ2 expert pair | `di465` | 8192 / 17, 512 | +6.71 [+6.39, +7.04] | 1,014.8 | -0.00 [-0.04, +0.03] | +34.10 / -0.00 | +0.000000 |
| 12. Gemma 31B ordered attention | `o347` | 4096 / 17, 4096 | +6.35 [+6.23, +6.47] | 310.5 | -0.01 [-0.03, +0.01] | +50.04 / -0.00 | +0.000000 |
| 13. Qwen3.8 paired IQ experts | `g355` | 4096 / 33, 512 | +5.86 [+5.84, +5.87] | 195.7 | -0.03 [-0.23, +0.17] | +67.80 / -0.01 | +0.000000 |
| 14. Qwen3.8 wide paired IQ experts and packing | `uf495` | 4096 / 33, 4096 | +5.22 [+5.00, +5.44] | 142.9 | -0.14 [-0.17, -0.11] | +74.11 / -0.05 | - |
| 15. Gemma 31B Q4_K products | `gk497` | 4096 / 17, 512 | +4.98 [+4.19, +5.78] | 210.7 | -0.56 [-1.14, +0.03] | +45.99 / -0.06 | +0.016059 |
| 16. Gemma 31B Q8_0 direct packing at 512 | `dn388` | 4096 / 17, 512 | +4.14 [+4.14, +4.15] | 169.2 | -0.07 [-0.16, +0.01] | +39.86 / -0.00 | +0.000000 |
| 17. DeepSeek HC input preparation | `dh399` | 8192 / 17, 512 | +3.06 [+2.69, +3.42] | 478.6 | -0.08 [-0.09, -0.06] | +15.51 / -0.01 | +0.002453 |
| 18. Gemma 31B Q4_K_XL direct packing | `dn388` | 4096 / 17, 512 | +2.22 [+2.22, +2.23] | 96.4 | -0.02 [-0.07, +0.03] | +20.54 / -0.00 | - |
| 19. Qwen3.8 combine shared and routed experts | `gj510` | 4096 / 33, 4096 | +1.37 [+1.31, +1.42] | 38.8 | +0.11 [+0.10, +0.12] | +19.40 / +0.04 | - |
| 20. Gemma 26B host mask | `m403` | 4096 / 17, 4096 | +1.18 [+1.15, +1.21] | 13.7 | -0.06 [-0.10, -0.01] | +41.24 / -0.03 | +0.000000 |
| 21. DeepSeek Lightning Indexer | `il226` | 8192 / 17, 512 | +1.06 [+1.01, +1.11] | 168.8 | +0.24 [+0.17, +0.31] | +5.37 / +0.05 | - |
| 22. DeepSeek F16 queries | `dq399` | 8192 / 17, 512 | +0.63 [+0.47, +0.79] | 101.3 | -0.06 [-0.08, -0.03] | +3.21 / -0.01 | +0.000466 |
| 23. DeepSeek x4 attention loads | `ia350` | 8192 / 17, 512 | +0.59 [+0.54, +0.65] | 95.3 | +0.16 [+0.13, +0.20] | +3.02 / +0.03 | - |
| Additional screen. GLM expanded keys and values with native attention | `gs533` | 4096 / 33, 4096 | +64.19 [+64.15, +64.24] | 683.6 | -0.01 [-0.06, +0.03] | +1,503.75 / -0.01 | - |

On Gemma 31B the paired Q4_K and grouped Q8_0 trials both include direct packing. They use different weights. Compare each one against direct packing in its own panel. The [Q8_0 schedule comparison](execution-rules.md#which-tiles-run-together) separates the kernel and selection change, grouping ordinary tiles and grouping fused tiles. On DeepSeek and Qwen3.8, the small and wide expert kernels compete for the same products. Keep a single alternative in the combined estimate. GLM is listed separately because it is outside the named priority group.
Keep the speed order separate from readiness. The Qwen4 HC trial changed perplexity and both timing blocks lost decode speed. The expert trial includes a correctness change. On MXFP4, grouping by itself covers both gate/up and down, while the native kernel can replace the grouped gate/up product. At microbatch 512 grouping falls back. Scale lookup was active at both sizes. The Inkling combination and some DeepSeek trials have quality concerns. Keep the whole checkpoint, controls and output checks with each candidate during selection.

## Reading the rates

Each rate pair is **prefill / decode in tokens/s** from the same build and run. A is GB10 `spark-c4e2` and B is GB10 `spark-56f5`. RTX devices are the 12 GB 3080 Ti and 16 GB 4080 SUPER. `pp/tg` gives prompt and output token counts. Use one sequence and F16 KV unless stated. Batch is 2048 at microbatch 512 and below, 4096 at microbatch 4096. Flash attention is on. Lower-bit file names identify checkpoints with mixed tensor types.

- Upstream is `a10292098`. Current is `g344`, the inference code of `00e73671a`. A trial is a scratch build. Group rates use the geometric mean over both visits in each of two mirrored blocks. Brackets show the two block changes against the named control, in percent. They show the spread across blocks. Qualification requires confidence intervals. A second run with a different set of arms is a separate observation.
- **Remaining** is trial minus current. A negative value is a loss. **Captured** is (current - upstream) / (trial - upstream), per metric. Omit it unless both blocks beat upstream by at least 2% and the spread is smaller than the overall gain. This display filter leaves measured regressions and the [production gates](measurements.md#verdict) unchanged. A negative share means the current build ran slower than upstream in that screen.
- A target is the measured upper end of a compatible set on that workload. It is partial where pieces conflict, failed output checks, fell back or remain untested. Do not add dependent effects or substitute one build's best decode for another's. Recompute after each landing. A single phase-wide percentage would require workload weights.
- Fixed runs use `llama-batched-bench` with independent prompts, one warm C1 visit excluded, and full layer offload requested. Server rates use the same token IDs for all four arms and include request overhead. Prefill uses the one-output request. Decode divides the extra output tokens by the extra elapsed time. Only compare within one row. Prompt ms saved above is prompt length times the difference in reciprocal fixed prefill rates, in milliseconds.
- For llmp `5d2c3dac4` and `3c1be7502` we verified `history_rows=0` and `speculation=false` at runtime before using a result. This prevents [history prediction](rough-edges.md) from contributing phase 2 speed. The server tables also require the same actual llmp prefill chunk as the llama.cpp microbatch. Keep differing defaults separate.

## GB10 combined screens

| Device, model and trial | pp/tg, microbatch | Upstream | Current | Trial | Trial - current | Captured |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B Qwen4 35B Q8_0 `w420` | 4096/17, 4096 | 2,578.26 / 50.81 | 2,926.83 / 52.80 | 4,066.36 / 52.55 | +1,139.52 / -0.25 | 23.4% / - |
| B Qwen4 35B Q8_0 `b447` | 4096/17, 4096 | 2,578.26 / 50.81 | 2,926.83 / 52.80 | 4,184.18 / 52.70 | +1,257.35 / -0.10 | 21.7% / 105.5% |
| B Qwen4 35B Q8_0 `q447` | 4096/17, 4096 | 2,578.26 / 50.81 | 2,926.83 / 52.80 | 4,319.03 / 52.60 | +1,392.19 / -0.20 | 20.0% / - |
| B Qwen4 35B Q8_0 `x347` | 4096/17, 4096 | 2,577.50 / 50.83 | 2,912.21 / 52.25 | 3,887.72 / 52.01 | +975.51 / -0.24 | 25.5% / 119.9% |
| B Qwen4 35B Q8_0 `w420` | 4096/17, 4096 | 2,577.50 / 50.83 | 2,912.21 / 52.25 | 4,063.01 / 51.89 | +1,150.80 / -0.35 | 22.5% / - |
| B Qwen4 35B Q8_0 `x347` | 4096/17, 512 | 2,090.31 / 50.86 | 2,232.10 / 52.30 | 2,399.80 / 52.15 | +167.69 / -0.15 | 45.8% / 111.3% |
| B Qwen4 35B Q8_0 `w420` | 4096/17, 512 | 2,090.31 / 50.86 | 2,232.10 / 52.30 | 2,448.54 / 52.14 | +216.44 / -0.16 | 39.6% / 112.9% |
| A Gemma 4 26B MXFP4_MOE `gm397` | 4096/17, 4096 | 3,522.70 / 49.01 | 3,517.64 / 57.64 | 5,774.16 / 57.50 | +2,256.52 / -0.15 | -0.2% / 101.7% |
| A Gemma 4 26B Q8_0 `gm397` | 4096/17, 4096 | 3,166.42 / 42.76 | 3,158.26 / 49.48 | 4,690.48 / 49.32 | +1,532.22 / -0.16 | -0.5% / 102.5% |
| A Gemma 4 26B UD-Q4_K_M `gm397` | 4096/17, 4096 | 3,255.69 / 45.85 | 3,251.05 / 53.72 | 4,850.22 / 53.59 | +1,599.17 / -0.13 | -0.3% / 101.7% |
| A Gemma 4 31B Q8_0 `dq409` | 4096/17, 4096 | 787.77 / 6.24 | 786.82 / 6.73 | 986.86 / 6.74 | +200.04 / +0.01 | -0.5% / 98.0% |
| A Gemma 4 31B UD-Q4_K_XL `dq409` | 4096/17, 4096 | 780.42 / 9.26 | 781.88 / 10.48 | 863.62 / 10.51 | +81.74 / +0.03 | 1.8% / 98.0% |
| A Gemma 4 26B MXFP4_MOE `gm397` | 4096/17, 512 | 3,584.40 / 55.40 | 3,577.14 / 57.77 | 4,127.45 / 57.76 | +550.31 / -0.00 | -1.3% / 100.2% |
| A Gemma 4 26B Q8_0 `gm397` | 4096/17, 512 | 2,714.84 / 47.84 | 2,703.25 / 49.45 | 2,930.17 / 49.48 | +226.92 / +0.03 | -5.4% / 98.2% |
| A Gemma 4 26B UD-Q4_K_M `gm397` | 4096/17, 512 | 3,310.83 / 51.67 | 3,311.75 / 54.01 | 3,647.30 / 53.72 | +335.55 / -0.29 | 0.3% / 114.0% |
| A Gemma 4 31B Q8_0 `dq409` | 4096/17, 512 | 962.68 / 6.63 | 963.25 / 6.73 | 1,044.25 / 6.73 | +81.00 / +0.00 | 0.7% / - |
| A Gemma 4 31B UD-Q4_K_XL `dq409` | 4096/17, 512 | 922.58 / 10.12 | 920.87 / 10.46 | 944.72 / 10.48 | +23.85 / +0.02 | -7.7% / 95.1% |
| A Gemma 4 26B MXFP4_MOE `mg433` | 4096/17, 4096 | 3,495.84 / 47.99 | 3,496.71 / 56.49 | 5,877.78 / 56.29 | +2,381.08 / -0.19 | 0.0% / 102.3% |
| A Gemma 4 31B Q8_0 `mq433` | 4096/17, 4096 | 786.53 / 6.17 | 786.12 / 6.65 | 989.63 / 6.66 | +203.51 / +0.01 | -0.2% / 98.5% |
| B DeepSeek V4 IQ2_XXS `dx399` | 8192/17, 512 | 507.44 / 18.49 | 507.55 / 18.64 | 540.94 / 18.67 | +33.39 / +0.03 | 0.3% / - |
| B DeepSeek V4 IQ2_XXS `kx410` | 8192/17, 512 | 507.44 / 18.49 | 507.55 / 18.64 | 530.70 / 18.69 | +23.15 / +0.06 | 0.5% / - |
| B DeepSeek V4 IQ2_XXS `kc414` | 12288/17, 512 full SWA | 391.65 / 16.27 | 391.31 / 16.39 | 387.73 / 16.31 | -3.58 / -0.07 | - / - |
| B DeepSeek V4 IQ2_XXS `kw414` | 12288/17, 512 full SWA | 391.65 / 16.27 | 391.31 / 16.39 | 392.45 / 16.32 | +1.14 / -0.07 | - / - |
| B DeepSeek V4 IQ2_XXS `ki414` | 12288/17, 512 full SWA | 391.65 / 16.27 | 391.31 / 16.39 | 410.45 / 16.37 | +19.14 / -0.02 | -1.8% / - |
| B DeepSeek V4 IQ2_XXS `kwg414` | 12288/17, 512 full SWA | 391.65 / 16.27 | 391.31 / 16.39 | 412.20 / 16.39 | +20.89 / +0.01 | -1.7% / - |
| B Qwen3.8 IQ3_XXS `ir420` | 4096/33, 512 | 1,094.91 / 32.85 | 1,157.99 / 34.17 | 1,225.74 / 34.61 | +67.75 / +0.44 | 48.2% / 74.8% |
| B Qwen3.8 IQ3_XXS `ih427` | 4096/33, 512 | 1,094.91 / 32.85 | 1,157.99 / 34.17 | 1,256.10 / 33.62 | +98.12 / -0.55 | 39.1% / - |
| B Qwen3.8 IQ3_XXS `ir420` | 4096/33, 4096 | 1,301.39 / 32.89 | 1,411.92 / 34.23 | 1,406.61 / 34.90 | -5.30 / +0.66 | 105.0% / 66.8% |
| B Qwen3.8 IQ3_XXS `ih427` | 4096/33, 4096 | 1,301.39 / 32.89 | 1,411.92 / 34.23 | 1,407.11 / 33.85 | -4.80 / -0.38 | 104.5% / 140.0% |
| B Qwen3.8 IQ3_XXS `ir420` | 4096/33, 512 | 1,097.50 / 33.21 | 1,161.02 / 34.44 | 1,239.45 / 35.13 | +78.43 / +0.69 | 44.7% / 64.2% |
| B Qwen3.8 IQ3_XXS `ir420` | 4096/33, 4096 | 1,306.47 / 33.17 | 1,418.19 / 34.51 | 1,412.69 / 35.24 | -5.51 / +0.73 | 105.2% / 65.0% |
| B Qwen3.8 IQ3_XXS `ih427` | 4096/33, 512 | 1,097.50 / 33.21 | 1,161.02 / 34.44 | 1,267.66 / 34.20 | +106.64 / -0.24 | 37.3% / 124.6% |
| B Qwen3.8 IQ3_XXS `ih427` | 4096/33, 4096 | 1,306.47 / 33.17 | 1,418.19 / 34.51 | 1,412.16 / 34.26 | -6.04 / -0.25 | 105.7% / 123.3% |
| B Qwen3.8 IQ3_XXS `ij434` | 4096/33, 512 | 1,097.50 / 33.21 | 1,161.02 / 34.44 | 1,267.96 / 34.89 | +106.94 / +0.44 | 37.3% / 73.7% |
| B Qwen3.8 IQ3_XXS `ij434` | 4096/33, 4096 | 1,306.47 / 33.17 | 1,418.19 / 34.51 | 1,412.84 / 34.93 | -5.36 / +0.42 | 105.0% / 76.4% |
| A Inkling 2 Mini Q8_K_XL `im418` | 4096/33, 512 | 1,494.78 / 33.54 | 1,499.70 / 33.94 | 1,631.82 / 33.89 | +132.11 / -0.05 | 3.6% / - |
| A Inkling 2 Mini Q8_K_XL `in418` | 4096/33, 512 | 1,494.78 / 33.54 | 1,499.70 / 33.94 | 1,523.53 / 33.88 | +23.83 / -0.06 | - / - |
| B Inkling 2 Mini IQ3_S `im418` | 4096/33, 512 | 1,493.81 / 54.03 | 1,486.65 / 57.51 | 1,675.43 / 57.26 | +188.78 / -0.25 | -3.9% / 107.6% |
| B Inkling 2 Mini IQ3_S `im418` | 4096/33, 512 | 1,492.04 / 54.49 | 1,496.07 / 57.80 | 1,674.35 / 57.52 | +178.27 / -0.28 | 2.2% / 109.3% |
| B Qwen4 35B Q8_0 `e456` | 4096/17, 4096 | 2,587.80 / 50.94 | 2,914.68 / 52.44 | 4,277.14 / 52.20 | +1,362.46 / -0.23 | 19.3% / 118.4% |
| B Qwen4 35B Q8_0 `r456` | 4096/17, 4096 | 2,587.80 / 50.94 | 2,914.68 / 52.44 | 4,390.85 / 52.27 | +1,476.17 / -0.17 | 18.1% / 113.0% |
| B Qwen4 35B Q8_0 `c456` | 4096/17, 4096 | 2,587.80 / 50.94 | 2,914.68 / 52.44 | 4,621.70 / 52.20 | +1,707.02 / -0.23 | 16.1% / 118.6% |
| B Qwen4 35B Q8_0 `e478` | 4096/17, 4096 | 2,578.44 / 51.37 | 2,909.29 / 52.69 | 4,520.94 / 52.55 | +1,611.66 / -0.14 | 17.0% / 112.1% |
| B Qwen4 35B Q8_0 `c478` | 4096/17, 4096 | 2,578.44 / 51.37 | 2,909.29 / 52.69 | 4,759.66 / 52.53 | +1,850.37 / -0.16 | 15.2% / 113.4% |
| B DeepSeek V4 IQ2_XXS `di465` | 8192/17, 512 | 507.31 / 18.48 | 507.89 / 18.62 | 541.98 / 18.62 | +34.10 / -0.00 | 1.7% / - |
| B DeepSeek V4 IQ2_XXS `dx465` | 8192/17, 512 | 507.31 / 18.48 | 507.89 / 18.62 | 541.94 / 18.66 | +34.05 / +0.04 | 1.7% / - |
| B DeepSeek V4 IQ2_XXS `dk465` | 8192/17, 512 | 507.31 / 18.48 | 507.89 / 18.62 | 583.11 / 18.66 | +75.22 / +0.04 | 0.8% / - |
| B Qwen3.8 IQ3_XXS `qd488` | 4096/33, 4096 | 1,303.97 / 33.24 | 1,415.56 / 34.55 | 1,406.12 / 34.96 | -9.44 / +0.40 | 109.2% / 76.5% |
| B Qwen3.8 IQ3_XXS `iw486` | 4096/33, 4096 | 1,303.97 / 33.24 | 1,415.56 / 34.55 | 1,557.11 / 34.90 | +141.55 / +0.35 | 44.1% / 78.9% |
| B Qwen3.8 IQ3_XXS `p487` | 4096/33, 4096 | 1,303.97 / 33.24 | 1,415.56 / 34.55 | 1,440.68 / 34.94 | +25.12 / +0.38 | 81.6% / 77.4% |
| B Qwen3.8 IQ3_XXS `w487` | 4096/33, 4096 | 1,303.97 / 33.24 | 1,415.56 / 34.55 | 1,436.22 / 34.91 | +20.66 / +0.36 | 84.4% / 78.6% |
| B Qwen3.8 IQ3_XXS `qdw488` | 4096/33, 4096 | 1,303.97 / 33.24 | 1,415.56 / 34.55 | 1,553.42 / 34.86 | +137.86 / +0.31 | 44.7% / 80.9% |
| B Qwen3.8 IQ3_XXS `ip489` | 4096/33, 4096 | 1,303.97 / 33.24 | 1,415.56 / 34.55 | 1,594.98 / 34.85 | +179.42 / +0.30 | 38.3% / 81.5% |
| B Qwen3.8 IQ3_XXS `iw489` | 4096/33, 4096 | 1,303.97 / 33.24 | 1,415.56 / 34.55 | 1,591.08 / 35.01 | +175.52 / +0.45 | 38.9% / 74.4% |
| B Qwen3.8 IQ3_XXS `ix489` | 4096/33, 4096 | 1,303.97 / 33.24 | 1,415.56 / 34.55 | 1,588.60 / 34.93 | +173.04 / +0.37 | 39.2% / 77.9% |
| A Gemma 4 26B UD-Q4_K_M `mg433` | 4096/17, 4096 | 3,240.13 / 46.24 | 3,237.38 / 54.24 | 4,911.11 / 54.03 | +1,673.72 / -0.21 | -0.2% / 102.7% |
| A Gemma 4 26B Q8_0 `mg433` | 4096/17, 4096 | 3,157.06 / 43.09 | 3,153.23 / 49.85 | 4,752.57 / 49.65 | +1,599.34 / -0.20 | -0.2% / 103.0% |
| A Gemma 4 31B Q8_0 `dq398` | 4096/17, 4096 | 791.72 / 6.23 | 787.91 / 6.71 | 988.68 / 6.71 | +200.77 / +0.00 | -1.9% / 99.8% |
| A Gemma 4 31B Q8_0 `dq398` | 4096/17, 512 | 963.76 / 6.63 | 962.54 / 6.72 | 1,043.52 / 6.73 | +80.98 / +0.00 | -1.5% / - |
| A Gemma 4 31B UD-Q4_K_XL `da483` | 4096/17, 512 | 922.08 / 10.19 | 922.85 / 10.51 | 975.37 / 10.51 | +52.53 / -0.00 | 1.4% / 100.3% |
| A Gemma 4 31B UD-Q4_K_XL `gk497` | 4096/17, 512 | 922.08 / 10.19 | 922.85 / 10.51 | 968.84 / 10.45 | +45.99 / -0.06 | 1.6% / 122.2% |
| A Gemma 4 31B UD-Q4_K_XL `dk497` | 4096/17, 512 | 922.08 / 10.19 | 922.85 / 10.51 | 955.13 / 10.46 | +32.29 / -0.05 | 2.3% / 118.3% |
| A Gemma 4 31B UD-Q4_K_XL `dx497` | 4096/17, 512 | 922.08 / 10.19 | 922.85 / 10.51 | 983.93 / 10.47 | +61.08 / -0.04 | 1.2% / 115.7% |
| A Gemma 4 31B UD-Q4_K_XL `dp388` | 4096/33, 512 | 924.66 / 10.26 | 924.80 / 10.63 | 924.54 / 10.62 | -0.26 / -0.00 | - / 101.3% |
| A Gemma 4 31B UD-Q4_K_XL `np452` | 4096/33, 512 | 924.66 / 10.26 | 924.80 / 10.63 | 924.39 / 10.60 | -0.41 / -0.02 | - / 106.7% |
| A Gemma 4 31B UD-Q4_K_XL `nk452` | 4096/33, 512 | 924.66 / 10.26 | 924.80 / 10.63 | 924.74 / 10.63 | -0.06 / +0.00 | - / 99.7% |
| A Gemma 4 31B UD-Q4_K_XL `nw455` | 4096/33, 512 | 921.30 / 10.25 | 922.59 / 10.60 | 928.05 / 10.65 | +5.46 / +0.05 | - / 87.1% |
| A Gemma 4 31B UD-Q4_K_XL `nwk455` | 4096/33, 512 | 921.30 / 10.25 | 922.59 / 10.60 | 928.71 / 10.66 | +6.13 / +0.07 | - / 83.8% |
| A Gemma 4 31B Q8_0 `dp388` | 4096/33, 512 | 965.57 / 6.71 | 966.18 / 6.81 | 966.48 / 6.81 | +0.30 / -0.00 | - / - |
| A Gemma 4 31B Q8_0 `np452` | 4096/33, 512 | 965.57 / 6.71 | 966.18 / 6.81 | 966.47 / 6.81 | +0.28 / -0.00 | - / - |
| A Gemma 4 31B Q8_0 `nk452` | 4096/33, 512 | 965.57 / 6.71 | 966.18 / 6.81 | 967.79 / 6.82 | +1.61 / +0.00 | - / - |
| A Gemma 4 31B Q8_0 `nw455` | 4096/33, 512 | 966.04 / 6.71 | 967.12 / 6.81 | 972.45 / 6.82 | +5.33 / +0.01 | - / - |
| A Gemma 4 31B Q8_0 `nwk455` | 4096/33, 512 | 966.04 / 6.71 | 967.12 / 6.81 | 975.30 / 6.83 | +8.17 / +0.02 | - / - |
| A Gemma 4 31B Q8_0 `dn388` | 4096/17, 4096 | 789.98 / 6.21 | 786.57 / 6.70 | 844.50 / 6.70 | +57.93 / -0.00 | -6.2% / 100.8% |
| A Gemma 4 31B Q8_0 `qt555` | 4096/17, 4096 | 789.98 / 6.21 | 786.57 / 6.70 | 929.03 / 6.70 | +142.45 / -0.01 | -2.4% / 101.2% |
| A Gemma 4 31B Q8_0 `qm533` | 4096/17, 4096 | 789.98 / 6.21 | 786.57 / 6.70 | 1,046.51 / 6.70 | +259.93 / -0.01 | -1.3% / 101.2% |
| A Gemma 4 31B Q8_0 `qh555` | 4096/17, 4096 | 789.98 / 6.21 | 786.57 / 6.70 | 1,078.12 / 6.70 | +291.54 / -0.01 | -1.2% / 101.3% |
| A Gemma 4 31B Q8_0 `gg528` | 4096/17, 4096 | 791.86 / 6.22 | 791.53 / 6.71 | 1,154.73 / 6.71 | +363.20 / +0.00 | -0.1% / 99.4% |
| A Gemma 4 31B Q8_0 `gh555` | 4096/17, 4096 | 791.86 / 6.22 | 791.53 / 6.71 | 1,186.29 / 6.72 | +394.76 / +0.01 | -0.1% / 98.7% |
| B DeepSeek V4 IQ2_XXS `go538` | 8192/17, 512 | 506.74 / 18.46 | 506.79 / 18.64 | 679.77 / 18.64 | +172.98 / -0.00 | 0.0% / - |
| B DeepSeek V4 IQ2_XXS `rd554` | 8192/17, 512 | 506.74 / 18.46 | 506.79 / 18.64 | 682.62 / 18.66 | +175.83 / +0.02 | 0.0% / - |
| B Qwen3.8 IQ3_XXS `nj510` | 4096/33, 4096 | 1,303.25 / 32.99 | 1,416.02 / 34.28 | 1,659.42 / 34.76 | +243.40 / +0.48 | 31.7% / 72.9% |
| B Qwen3.8 IQ3_XXS `ri554` | 4096/33, 4096 | 1,303.25 / 32.99 | 1,416.02 / 34.28 | 1,665.33 / 34.76 | +249.32 / +0.48 | 31.1% / 72.9% |
| B Qwen4 35B Q8_0 `msc478` | 4096/33, 4096 | 2,581.18 / 51.36 | 2,924.25 / 52.81 | 4,770.65 / 52.57 | +1,846.40 / -0.24 | 15.7% / 119.8% |
| B Qwen4 35B Q8_0 `rw554` | 4096/33, 4096 | 2,581.18 / 51.36 | 2,924.25 / 52.81 | 4,812.26 / 52.66 | +1,888.00 / -0.15 | 15.4% / 111.6% |
| A Gemma 4 31B UD-Q4_K_XL `gv535` | 4096/17, 512 | 926.99 / 10.13 | 927.61 / 10.47 | 1,036.71 / 10.98 | +109.10 / +0.51 | 0.6% / 40.0% |
| A Gemma 4 31B UD-Q4_K_XL `sh553` | 4096/17, 512 | 926.99 / 10.13 | 927.61 / 10.47 | 1,045.99 / 10.99 | +118.38 / +0.52 | 0.5% / 39.5% |
| A Qwen3.8 IQ3_XXS `g355` | 4096/33, 4096 | 1,305.41 / 33.08 | 1,420.97 / 34.48 | 1,420.44 / 34.48 | -0.53 / -0.00 | 100.5% / 100.1% |
| A Qwen3.8 IQ3_XXS `uf495` | 4096/33, 4096 | 1,305.41 / 33.08 | 1,420.97 / 34.48 | 1,495.08 / 34.43 | +74.11 / -0.05 | 60.9% / 103.5% |
| A Qwen3.8 IQ3_XXS `wf495` | 4096/33, 4096 | 1,305.41 / 33.08 | 1,420.97 / 34.48 | 1,570.28 / 34.39 | +149.30 / -0.09 | 43.6% / 107.0% |
| A Qwen3.8 IQ3_XXS `gj510` | 4096/33, 4096 | 1,305.41 / 33.08 | 1,420.97 / 34.48 | 1,440.37 / 34.51 | +19.40 / +0.04 | 85.6% / 97.4% |
| A Qwen3.8 IQ3_XXS `ip489` | 4096/33, 4096 | 1,309.66 / 33.17 | 1,420.29 / 34.45 | 1,601.84 / 34.89 | +181.55 / +0.44 | 37.9% / 74.7% |
| A Qwen3.8 IQ3_XXS `nip502` | 4096/33, 4096 | 1,309.66 / 33.17 | 1,420.29 / 34.45 | 1,639.25 / 34.83 | +218.96 / +0.38 | 33.6% / 77.1% |
| A Qwen3.8 IQ3_XXS `j510` | 4096/33, 4096 | 1,309.66 / 33.17 | 1,420.29 / 34.45 | 1,627.18 / 34.92 | +206.89 / +0.47 | 34.8% / 73.2% |
| A Qwen3.8 IQ3_XXS `nj510` | 4096/33, 4096 | 1,309.66 / 33.17 | 1,420.29 / 34.45 | 1,668.52 / 34.94 | +248.23 / +0.49 | 30.8% / 72.3% |
| A Qwen3.8 IQ3_XXS `msnj510` | 4096/33, 4096 | 1,309.66 / 33.17 | 1,420.29 / 34.45 | 1,669.89 / 34.95 | +249.60 / +0.50 | 30.7% / 72.1% |
| A Qwen3.8 IQ3_XXS `nj510` | 4096/33, 4096 | 1,308.96 / 33.15 | 1,422.41 / 34.51 | 1,664.12 / 34.97 | +241.70 / +0.46 | 31.9% / 74.9% |
| A Qwen3.8 IQ3_XXS `nq540` | 4096/33, 4096 | 1,308.96 / 33.15 | 1,422.41 / 34.51 | 1,715.00 / 34.94 | +292.59 / +0.42 | 27.9% / 76.3% |
| B DeepSeek V4 IQ2_XXS `ic524` | 8192/17, 512 | 507.66 / 18.48 | 506.95 / 18.63 | 642.32 / 18.64 | +135.36 / +0.01 | -0.5% / - |
| B DeepSeek V4 IQ2_XXS `co538` | 8192/17, 512 | 507.66 / 18.48 | 506.95 / 18.63 | 661.07 / 18.64 | +154.12 / +0.01 | -0.5% / - |
| B DeepSeek V4 IQ2_XXS `io536` | 8192/17, 512 | 507.66 / 18.48 | 506.95 / 18.63 | 662.58 / 18.63 | +155.63 / +0.00 | -0.5% / - |
| B DeepSeek V4 IQ2_XXS `go538` | 8192/17, 512 | 507.66 / 18.48 | 506.95 / 18.63 | 677.59 / 18.67 | +170.63 / +0.04 | -0.4% / - |
| B DeepSeek V4 IQ2_XXS `ic524` | 8192/17, 512 | 503.81 / 18.40 | 507.15 / 18.63 | 642.48 / 18.65 | +135.33 / +0.02 | 2.4% / - |
| B DeepSeek V4 IQ2_XXS `ib536` | 8192/17, 512 | 503.81 / 18.40 | 507.15 / 18.63 | 657.13 / 18.64 | +149.98 / +0.01 | 2.2% / - |
| B DeepSeek V4 IQ2_XXS `io536` | 8192/17, 512 | 503.81 / 18.40 | 507.15 / 18.63 | 662.62 / 18.66 | +155.47 / +0.03 | 2.1% / - |
| A Gemma 4 31B UD-Q4_K_XL `fq527` | 4096/17, 512 | 924.58 / 10.02 | 922.95 / 10.35 | 1,031.81 / 10.36 | +108.87 / +0.01 | -1.5% / 98.1% |
| A Gemma 4 31B UD-Q4_K_XL `gv535` | 4096/17, 512 | 924.58 / 10.02 | 922.95 / 10.35 | 1,032.20 / 10.86 | +109.25 / +0.51 | -1.5% / 39.3% |
| A Gemma 4 31B UD-Q4_K_XL `dn388` | 4096/17, 512 | 921.59 / 10.00 | 923.84 / 10.34 | 944.38 / 10.34 | +20.54 / -0.00 | 9.9% / 100.7% |
| A Gemma 4 31B UD-Q4_K_XL `qk533` | 4096/17, 512 | 921.59 / 10.00 | 923.84 / 10.34 | 996.17 / 10.33 | +72.32 / -0.01 | 3.0% / 101.6% |
| A Gemma 4 31B UD-Q4_K_XL `fq527` | 4096/17, 512 | 921.59 / 10.00 | 923.84 / 10.34 | 1,031.87 / 10.35 | +108.03 / +0.01 | 2.0% / 98.1% |
| A Gemma 4 31B Q8_0 `dn388` | 4096/17, 4096 | 788.87 / 6.15 | 785.61 / 6.63 | 841.32 / 6.63 | +55.71 / -0.00 | -6.2% / 100.1% |
| A Gemma 4 31B Q8_0 `qm533` | 4096/17, 4096 | 788.87 / 6.15 | 785.61 / 6.63 | 1,044.23 / 6.64 | +258.62 / +0.00 | -1.3% / 99.3% |
| A Gemma 4 31B Q8_0 `gg528` | 4096/17, 4096 | 788.87 / 6.15 | 785.61 / 6.63 | 1,138.13 / 6.64 | +352.52 / +0.01 | -0.9% / 98.0% |
| A GLM 4.7 Flash MXFP4_MOE `gs533` | 4096/33, 4096 | 2,344.13 / 59.83 | 2,342.48 / 60.60 | 3,846.24 / 60.59 | +1,503.75 / -0.01 | -0.1% / - |
| A GLM 4.7 Flash MXFP4_MOE `gf526` | 4096/33, 4096 | 2,344.13 / 59.83 | 2,342.48 / 60.60 | 4,392.66 / 63.54 | +2,050.18 / +2.94 | -0.1% / 20.7% |
| A GLM 4.7 Flash MXFP4_MOE `mdsg413` | 4096/33, 4096 | 2,339.40 / 59.71 | 2,339.42 / 60.53 | 3,083.76 / 63.06 | +744.34 / +2.54 | 0.0% / 24.4% |
| A GLM 4.7 Flash MXFP4_MOE `gdq513` | 4096/33, 4096 | 2,339.40 / 59.71 | 2,339.42 / 60.53 | 3,196.70 / 63.12 | +857.28 / +2.60 | 0.0% / 23.9% |
| A GLM 4.7 Flash MXFP4_MOE `gf526` | 4096/33, 4096 | 2,339.40 / 59.71 | 2,339.42 / 60.53 | 4,385.91 / 63.38 | +2,046.49 / +2.86 | 0.0% / 22.3% |
| A Gemma 4 31B UD-Q4_K_XL `dx497` | 4096/17, 512 | 919.64 / 10.00 | 922.35 / 10.36 | 993.11 / 10.36 | +70.75 / +0.00 | 3.7% / 99.8% |
| A Gemma 4 31B UD-Q4_K_XL `fq527` | 4096/17, 512 | 919.64 / 10.00 | 922.35 / 10.36 | 1,029.96 / 10.36 | +107.61 / +0.00 | 2.5% / 98.8% |
| A Gemma 4 31B Q8_0 `dq409` | 4096/17, 4096 | 786.36 / 6.16 | 791.45 / 6.63 | 998.19 / 6.64 | +206.74 / +0.01 | 2.4% / 98.7% |
| A Gemma 4 31B Q8_0 `dx497` | 4096/17, 4096 | 786.36 / 6.16 | 791.45 / 6.63 | 994.32 / 6.64 | +202.87 / +0.01 | 2.5% / 98.9% |
| A Gemma 4 31B Q8_0 `gt528` | 4096/17, 4096 | 786.36 / 6.16 | 791.45 / 6.63 | 995.78 / 6.64 | +204.33 / +0.01 | 2.4% / 98.6% |
| A Gemma 4 31B Q8_0 `gg528` | 4096/17, 4096 | 786.36 / 6.16 | 791.45 / 6.63 | 1,147.68 / 6.64 | +356.23 / +0.01 | 1.4% / 98.9% |

## GB10 servers with drafting off

| Device, model and trial | pp/tg, microbatch | Upstream | Current | Trial | llmp | Trial - current | Captured |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B Qwen4 35B Q8_0 `c456` vs `3c1be7502` | 4096/33, 4096 | 2,395.10 / 50.98 | 2,661.24 / 51.70 | 4,203.54 / 51.39 | 4,488.01 / 49.57 | +1,542.30 / -0.30 | 14.7% / - |
| B Qwen4 35B Q8_0 `q447` vs `3c1be7502` | 4096/33, 4096 | 2,407.09 / 50.29 | 2,671.24 / 51.56 | 3,936.31 / 52.05 | 4,484.60 / 49.15 | +1,265.07 / +0.50 | 17.3% / 71.7% |
| B Qwen4 35B Q8_0 `w420` vs `3c1be7502` | 4096/33, 4096 | 2,380.81 / 50.52 | 2,669.53 / 51.57 | 3,720.89 / 51.70 | 4,479.40 / 48.29 | +1,051.36 / +0.13 | 21.5% / 88.9% |
| B Qwen4 35B Q8_0 `w420` vs `5d2c3dac4` | 4096/33, 4096 | 2,399.35 / 50.13 | 2,673.27 / 51.72 | 3,727.62 / 51.37 | 4,481.70 / 48.37 | +1,054.35 / -0.35 | 20.6% / - |
| B Qwen4 35B Q8_0 `x347` vs `5d2c3dac4` | 4096/33, 4096 | 2,411.40 / 49.58 | 2,687.04 / 51.57 | 3,594.06 / 51.73 | 4,482.24 / 48.66 | +907.02 / +0.16 | 23.3% / 92.6% |
| B Qwen4 35B Q8_0 `w420` vs `3c1be7502` | 4096/33, 512 | 1,705.60 / 49.46 | 1,812.19 / 52.06 | 1,934.05 / 51.92 | 2,157.92 / 50.33 | +121.86 / -0.14 | 46.7% / 105.6% |
| A Gemma 4 26B MXFP4_MOE `mg433` vs `3c1be7502` | 4096/129, 4096 | 3,060.90 / 48.30 | 3,066.64 / 57.05 | 5,188.54 / 57.14 | 4,761.82 / 59.54 | +2,121.89 / +0.08 | 0.3% / 99.0% |
| A Gemma 4 26B MXFP4_MOE `gm397` vs `3c1be7502` | 4096/17, 4096 | 3,057.63 / 47.38 | 3,057.10 / 56.83 | 5,123.81 / 56.30 | 4,716.31 / 61.50 | +2,066.71 / -0.53 | 0.0% / 105.9% |
| A Gemma 4 26B MXFP4_MOE `mg433` vs `3c1be7502` | 4096/17, 4096 | 3,060.67 / 48.37 | 3,072.59 / 56.04 | 5,204.45 / 56.49 | 4,704.65 / 62.90 | +2,131.87 / +0.45 | 0.6% / 94.5% |
| A Gemma 4 26B MXFP4_MOE `gm397` vs `5d2c3dac4` | 4096/33, 4096 | 3,055.33 / 47.84 | 3,057.65 / 56.38 | 5,083.92 / 56.57 | 4,688.04 / 59.60 | +2,026.28 / +0.20 | 0.1% / 97.7% |
| A Gemma 4 26B MXFP4_MOE `gm397` vs `3c1be7502` | 4096/33, 512 | 3,006.85 / 54.34 | 3,000.30 / 57.38 | 3,330.51 / 56.99 | 3,303.51 / 58.96 | +330.21 / -0.39 | -2.0% / 114.7% |
| A Gemma 4 26B MXFP4_MOE `gm397` vs `5d2c3dac4` | 4096/33, 512 | 2,977.50 / 53.40 | 2,983.78 / 55.30 | 3,300.74 / 55.59 | 3,254.96 / 57.86 | +316.97 / +0.29 | 1.9% / 86.7% |
| A Gemma 4 26B Q8_0 `mg433` vs `3c1be7502` | 4096/17, 4096 | 2,741.15 / 42.48 | 2,740.87 / 48.77 | 4,220.63 / 49.06 | 4,490.73 / 44.29 | +1,479.76 / +0.28 | 0.0% / 95.7% |
| A Gemma 4 26B Q8_0 `gm397` vs `5d2c3dac4` | 4096/17, 4096 | 2,732.21 / 41.60 | 2,720.40 / 48.45 | 4,143.60 / 48.14 | 4,445.81 / 43.78 | +1,423.20 / -0.32 | -0.8% / 104.8% |
| A Gemma 4 26B UD-Q4_K_M `mg433` vs `3c1be7502` | 4096/17, 4096 | 2,848.28 / 45.01 | 2,835.55 / 53.31 | 4,428.11 / 52.96 | 4,812.66 / 47.01 | +1,592.56 / -0.35 | -0.8% / 104.3% |
| A Gemma 4 26B UD-Q4_K_M `gm397` vs `5d2c3dac4` | 4096/17, 4096 | 2,844.27 / 44.40 | 2,841.40 / 52.20 | 4,368.00 / 51.93 | 4,779.97 / 47.79 | +1,526.60 / -0.26 | -0.2% / 103.5% |
| A Gemma 4 31B Q8_0 `dq409` vs `5d2c3dac4` | 4096/17, 4096 | 702.23 / 6.16 | 703.22 / 6.64 | 915.58 / 6.68 | 1,071.91 / 6.53 | +212.36 / +0.04 | 0.5% / 91.6% |
| A Gemma 4 31B Q8_0 `dq409` vs `5d2c3dac4` | 4096/17, 512 | 860.88 / 6.49 | 865.16 / 6.64 | 928.37 / 6.69 | 1,033.47 / 6.55 | +63.21 / +0.04 | 6.3% / - |
| A Gemma 4 31B UD-Q4_K_XL `dx497` vs `3c1be7502` | 4096/17, 512 | 838.23 / 10.04 | 836.24 / 10.42 | 895.79 / 10.45 | 1,027.17 / 10.91 | +59.55 / +0.03 | -3.5% / 93.1% |
| A Gemma 4 31B UD-Q4_K_XL `dq409` vs `5d2c3dac4` | 4096/17, 512 | 839.55 / 9.95 | 837.90 / 10.29 | 856.81 / 10.29 | 1,025.77 / 10.69 | +18.90 / +0.00 | - / 99.9% |
| B DeepSeek V4 IQ2_XXS `dk465` vs `3c1be7502` | 8192/17, 512 | 483.90 / 17.96 | 483.81 / 18.15 | 550.45 / 18.62 | 662.92 / 19.35 | +66.65 / +0.47 | -0.1% / 29.3% |
| B Qwen3.8 IQ3_XXS `ij434` vs `3c1be7502` | 4096/33, 4096 | 1,228.14 / 32.74 | 1,328.88 / 33.79 | 1,321.24 / 34.48 | 1,791.00 / 34.95 | -7.64 / +0.69 | 108.2% / 60.4% |
| B Qwen3.8 IQ3_XXS `ij434` vs `3c1be7502` | 4096/33, 512 | 961.19 / 32.45 | 1,005.34 / 33.91 | 1,082.08 / 34.19 | 1,111.66 / 35.08 | +76.74 / +0.28 | 36.5% / 84.1% |
| B Qwen3.8 IQ3_XXS `ir420` vs `3c1be7502` | 4096/33, 512 | 960.74 / 32.62 | 1,005.45 / 33.79 | 1,058.77 / 34.39 | 1,114.66 / 35.22 | +53.32 / +0.60 | 45.6% / 66.1% |
| A Inkling 2 Mini Q8_K_XL `im418` vs `3c1be7502` | 4096/33, 512 | 1,243.55 / 33.27 | 1,241.36 / 33.64 | 1,333.27 / 33.71 | 1,319.83 / 33.12 | +91.91 / +0.07 | -2.4% / - |

## Clef-2 decisions on GB10

On B we ran the full `ggml-org/Clef-2-GGUF` Q8_0 text model at `0f829642` (file SHA-256 starts with `3756a398`). llmp `3c1be7502` rejected this file at import with no complete normalization table. The GGUF declares `clef2`. llmp's GGUF decision loader in `src/import/decision_pipeline.cc` accepts `clef`. We have no direct llmp comparison for these weights.

One mirrored block used the six ordered requests from llmp's `docs/experiments/m35-p1-clef-decision/golden/clef_decision_golden.json` at `c252511d0` (llmpalooza contributors, Apache-2.0). Supply the question ID for each of three omitted instructions as llmp does. Use `/v1/systemone`, one slot, batch and microbatch 2048. Each visit warms up on one pass, then times two passes. The requests have 169, 258, 226, 440, 1274 and 142 input tokens. The two visits per build give 24 timed requests and 48 decisions. Latency is the mean wall time per request. Rates use total timed requests or decisions divided by total time.

| Build | Visit means, ms | Mean ms | Requests/s | Decisions/s | Decisions/s vs current |
| --- | ---: | ---: | ---: | ---: | ---: |
| Upstream | 271.73 / 265.98 | 268.86 | 3.719 | 7.439 | -0.87% |
| Current | 267.86 / 265.16 | 266.51 | 3.752 | 7.504 | +0.00% |
| `x347` | 257.03 / 254.25 | 255.64 | 3.912 | 7.823 | +4.25% |
| `w420` | 254.82 / 255.99 | 255.41 | 3.915 | 7.831 | +4.35% |

Every decision, probability, score and confidence value matched the first upstream response in all timed and warmup passes. The two trials were close. In a separate trace `x347` ran 80 routed expert and 80 HC preparation kernels on each request. The fused Gated DeltaNet prefill kernel never ran. This supports reusing the Qwen4 work on Clef-2. It does not isolate a benefit from the extra changes in `w420`.

## What accounts for the gains

These are comparisons inside one mirrored run. Repeated controls include overlapping work. A removal measures the effect in that combination, which can differ from the effect in isolation. In particular, replacing the dense kernel and changing its tile order are different comparisons.

| Change applied last | Microbatch | Comparison | Prefill before / after | Prefill % [blocks] | Decode % [blocks] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gemma 26B scale lookup | 4096 | `gm397` vs `gs425` | 5,055.87 / 5,774.16 | +14.21 [+14.08, +14.34] | +0.05 [+0.01, +0.10] |
| Gemma 26B attention and pipeline | 4096 | `gm397` vs `ga425` | 5,255.76 / 5,774.16 | +9.86 [+9.58, +10.15] | +0.03 [-0.28, +0.34] |
| Gemma 26B dense Q8_0 | 4096 | `gm397` vs `gd425` | 5,497.00 / 5,774.16 | +5.04 [+5.03, +5.06] | -0.07 [-0.27, +0.14] |
| Gemma 26B dense groups (0014 variant) | 4096 | `gw425` vs `gu425` | 5,702.24 / 5,744.29 | +0.74 [+0.57, +0.91] | -0.04 [-0.24, +0.16] |
| Gemma 26B dense replacement | 4096 | `gw425` vs `gm397` | 5,774.16 / 5,744.29 | -0.52 [-0.59, -0.44] | -0.10 [-0.12, -0.09] |
| Gemma 26B scale lookup | 512 | `gm397` vs `gs425` | 3,810.85 / 4,127.45 | +8.31 [+8.16, +8.46] | -0.05 [-0.16, +0.07] |
| Gemma 26B attention and pipeline | 512 | `gm397` vs `ga425` | 4,134.42 / 4,127.45 | -0.17 [-0.29, -0.05] | +0.02 [-0.08, +0.12] |
| Gemma 26B dense Q8_0 | 512 | `gm397` vs `gd425` | 4,101.94 / 4,127.45 | +0.62 [+0.43, +0.81] | -0.19 [-0.21, -0.17] |
| Gemma 26B dense groups (0014 variant) | 512 | `gw425` vs `gu425` | 4,138.37 / 4,129.83 | -0.21 [-0.49, +0.08] | +0.21 [-0.10, +0.52] |
| Gemma 26B dense replacement | 512 | `gw425` vs `gm397` | 4,127.45 / 4,129.83 | +0.06 [-0.01, +0.12] | +0.11 [+0.06, +0.15] |
| Gemma 26B native MXFP4 | 4096 | `gm397` vs `nn437` | 5,182.31 / 5,750.69 | +10.97 [+10.83, +11.11] | -0.21 [-0.35, -0.07] |
| Gemma 26B Q5_1 groups | 4096 | `gm397` vs `ng437` | 5,291.49 / 5,750.69 | +8.68 [+8.50, +8.86] | -0.18 [-0.25, -0.12] |
| Gemma 26B post-norm | 4096 | `gm397` vs `np437` | 5,465.92 / 5,750.69 | +5.21 [+5.17, +5.25] | -0.26 [-0.30, -0.22] |
| Gemma 26B shared packing | 4096 | `gm397` vs `nm437` | 5,620.73 / 5,750.69 | +2.31 [+2.27, +2.35] | -0.05 [-0.16, +0.07] |
| Gemma 26B native MXFP4 | 512 | `gm397` vs `nn437` | 3,942.93 / 4,121.51 | +4.53 [+4.17, +4.89] | +0.16 [+0.06, +0.25] |
| Gemma 26B grouping fallback | 512 | `gm397` vs `ng437` | 4,120.21 / 4,121.51 | +0.03 [-0.04, +0.10] | -0.16 [-0.19, -0.13] |
| Gemma 26B post-norm | 512 | `gm397` vs `np437` | 4,097.36 / 4,121.51 | +0.59 [+0.36, +0.82] | +0.04 [-0.17, +0.25] |
| Gemma 26B shared packing | 512 | `gm397` vs `nm437` | 4,067.89 / 4,121.51 | +1.32 [+1.21, +1.43] | -0.17 [-0.18, -0.15] |
| Gemma 26B MXFP4_MOE scale alone | 512 | `sc347` vs `g344` | 3,533.98 / 3,788.30 | +7.20 [+7.07, +7.32] | +0.83 [-0.47, +2.15] |
| Gemma 26B Q4_K_M scale alone | 4096 | `sc347` vs `g344` | 3,231.87 / 3,522.68 | +9.00 [+8.85, +9.15] | +0.19 [+0.15, +0.24] |
| Gemma 26B Q4_K_M grouping after scale | 4096 | `sg347` vs `sc347` | 3,522.68 / 4,078.20 | +15.77 [+15.73, +15.81] | -0.03 [-0.64, +0.59] |
| Gemma 26B Q4_K_M scale alone | 512 | `sc347` vs `g344` | 3,304.10 / 3,538.82 | +7.10 [+6.66, +7.55] | +0.16 [-0.06, +0.38] |
| Gemma 26B Q8_0 scale alone | 4096 | `sc347` vs `g344` | 3,148.72 / 3,411.46 | +8.34 [+8.31, +8.38] | +0.26 [+0.17, +0.34] |
| Gemma 26B Q8_0 grouping after scale | 4096 | `sg347` vs `sc347` | 3,411.46 / 3,985.30 | +16.82 [+16.54, +17.11] | -0.17 [-0.28, -0.05] |
| Gemma 26B Q8_0 scale alone | 512 | `sc347` vs `g344` | 2,712.83 / 2,867.78 | +5.71 [+5.59, +5.83] | +0.07 [-0.15, +0.29] |
| Gemma 26B mask alone | 4096 | `m403` vs `g344` | 3,496.71 / 3,537.94 | +1.18 [+1.15, +1.21] | -0.06 [-0.10, -0.01] |
| Gemma 26B mask on top | 4096 | `mg433` vs `gm397` | 5,756.10 / 5,877.78 | +2.11 [+1.91, +2.32] | +0.04 [-0.10, +0.18] |
| Gemma 31B mask alone | 4096 | `m403` vs `g344` | 786.12 / 789.71 | +0.46 [+0.22, +0.70] | -0.05 [-0.06, -0.04] |
| Gemma 31B mask on top | 4096 | `mq433` vs `dq409` | 988.08 / 989.63 | +0.16 [+0.14, +0.17] | -0.00 [-0.08, +0.07] |
| Gemma scale alone | 4096 | `sc347` vs `g344` | 3,514.47 / 3,843.57 | +9.36 [+9.31, +9.42] | -0.12 [-0.27, +0.04] |
| Gemma expert groups alone | 4096 | `gg347` vs `g344` | 3,514.47 / 3,953.91 | +12.50 [+12.43, +12.58] | -0.01 [-0.09, +0.07] |
| Gemma scale and groups | 4096 | `sg347` vs `g344` | 3,514.47 / 4,342.92 | +23.57 [+23.31, +23.84] | +0.06 [-0.11, +0.24] |
| Gemma native MXFP4 | 4096 | `nf347` vs `g344` | 3,514.47 / 3,765.43 | +7.14 [+7.12, +7.16] | -0.07 [-0.09, -0.06] |
| Gemma native, pack and scale | 4096 | `sf347` vs `g344` | 3,514.47 / 4,428.50 | +26.01 [+25.58, +26.44] | -0.04 [-0.37, +0.30] |
| Qwen4 hyperconnections | 4096 | `h347` vs `g344` | 2,923.89 / 3,420.47 | +16.98 [+16.77, +17.20] | -0.34 [-0.52, -0.16] |
| Qwen4 experts | 4096 | `e347` vs `g344` | 2,923.89 / 3,264.11 | +11.64 [+11.62, +11.65] | -0.10 [-0.29, +0.10] |
| Qwen4 with full down product | 4096 | `x347` vs `g344` | 2,923.89 / 3,893.95 | +33.18 [+33.11, +33.25] | -0.37 [-0.40, -0.35] |
| Qwen4 additional paths | 4096 | `w420` vs `x347` | 3,887.72 / 4,063.01 | +4.51 [+4.44, +4.58] | -0.22 [-0.25, -0.20] |
| Qwen4 additional paths | 512 | `w420` vs `x347` | 2,399.80 / 2,448.54 | +2.03 [+2.02, +2.04] | -0.03 [-0.27, +0.20] |
| Qwen4 BF16 projection fold | 4096 | `b447` vs `w420` | 4,066.36 / 4,184.18 | +2.90 [+2.68, +3.11] | +0.28 [+0.26, +0.30] |
| Qwen4 Q8 conversion and reuse | 4096 | `q447` vs `b447` | 4,184.18 / 4,319.03 | +3.22 [+3.07, +3.38] | -0.19 [-0.33, -0.04] |
| Qwen4 both projection changes | 4096 | `q447` vs `w420` | 4,066.36 / 4,319.03 | +6.21 [+6.15, +6.27] | +0.09 [-0.04, +0.23] |
| DeepSeek HC inputs | 512 | `dh399` vs `g344` | 507.55 / 523.06 | +3.06 [+2.69, +3.42] | -0.08 [-0.09, -0.06] |
| DeepSeek F16 queries | 512 | `dq399` vs `g344` | 507.55 / 510.76 | +0.63 [+0.47, +0.79] | -0.06 [-0.08, -0.03] |
| DeepSeek both | 512 | `db399` vs `g344` | 507.55 / 532.92 | +5.00 [+4.81, +5.19] | +0.03 [-0.02, +0.08] |
| DeepSeek 0019 on the recurrent base | 512 | `ia350` vs `g344` | 507.55 / 510.57 | +0.59 [+0.54, +0.65] | +0.16 [+0.13, +0.20] |
| DeepSeek 0031 | 512 | `il226` vs `g344` | 507.55 / 512.92 | +1.06 [+1.01, +1.11] | +0.24 [+0.17, +0.31] |
| DeepSeek both plus 0019 and 0031 | 512 | `dx399` vs `g344` | 507.55 / 540.94 | +6.58 [+6.53, +6.63] | +0.16 [+0.01, +0.30] |
| DeepSeek aliased K/V | 512 | `kv410` vs `kb410` | 506.75 / 511.03 | +0.84 [+0.81, +0.87] | +0.01 [-0.08, +0.10] |
| DeepSeek aliased K/V on top | 512 | `kx410` vs `dx399` | 540.94 / 530.70 | -1.89 [-1.92, -1.87] | +0.15 [-0.05, +0.34] |
| DeepSeek full SWA wide sparse keys | 512 | `kw414` vs `kc414` | 387.73 / 392.45 | +1.22 [+0.51, +1.93] | +0.04 [-0.02, +0.11] |
| DeepSeek full SWA IQ2 products | 512 | `ki414` vs `kc414` | 387.73 / 410.45 | +5.86 [+5.76, +5.96] | +0.35 [-0.18, +0.89] |
| DeepSeek full SWA wide keys after IQ2 | 512 | `kwg414` vs `ki414` | 410.45 / 412.20 | +0.43 [+0.17, +0.68] | +0.13 [-0.19, +0.46] |
| DeepSeek full SWA IQ2 after wide keys | 512 | `kwg414` vs `kw414` | 392.45 / 412.20 | +5.03 [+4.66, +5.41] | +0.45 [+0.18, +0.71] |
| Qwen3.8 IQ expert pair | 512 | `g355` vs `g344` | 1,157.99 / 1,225.79 | +5.86 [+5.84, +5.87] | -0.03 [-0.23, +0.17] |
| Qwen3.8 earlier HC input | 512 | `ih427` vs `i420` | 1,225.21 / 1,256.10 | +2.52 [+2.39, +2.65] | -1.06 [-1.13, -1.00] |
| Qwen3.8 routed vector products | 512 | `ir420` vs `i420` | 1,225.21 / 1,225.74 | +0.04 [-0.03, +0.12] | +1.86 [+1.84, +1.87] |
| Qwen3.8 earlier HC input on routed path | 512 | `ij434` vs `ir420` | 1,239.45 / 1,267.96 | +2.30 [+2.26, +2.34] | -0.70 [-0.78, -0.62] |
| Qwen3.8 routed path on earlier HC input | 512 | `ij434` vs `ih427` | 1,267.66 / 1,267.96 | +0.02 [-0.01, +0.06] | +2.00 [+1.80, +2.21] |
| Qwen3.8 earlier HC input on routed path | 4096 | `ij434` vs `ir420` | 1,412.69 / 1,412.84 | +0.01 [-0.11, +0.13] | -0.88 [-0.89, -0.86] |
| Qwen3.8 routed path on earlier HC input | 4096 | `ij434` vs `ih427` | 1,412.16 / 1,412.84 | +0.05 [-0.09, +0.19] | +1.96 [+1.88, +2.04] |
| Inkling Q8_K_XL core | 512 | `ic418` vs `g344` | 1,499.70 / 1,597.90 | +6.55 [+6.46, +6.63] | +0.05 [-0.01, +0.10] |
| Inkling Q8_K_XL gate | 512 | `ig418` vs `ic418` | 1,597.90 / 1,630.28 | +2.03 [+2.02, +2.03] | -0.03 [-0.08, +0.01] |
| Inkling Q8_K_XL mix, stores and expert paths | 512 | `im418` vs `ig418` | 1,630.28 / 1,631.82 | +0.09 [+0.09, +0.10] | -0.16 [-0.17, -0.16] |
| Inkling Q8_K_XL native groups | 512 | `in418` vs `im418` | 1,631.82 / 1,523.53 | -6.64 [-6.73, -6.54] | -0.03 [-0.09, +0.02] |
| Inkling IQ3_S core | 512 | `ic418` vs `g344` | 1,496.07 / 1,630.49 | +8.98 [+8.96, +9.01] | -0.07 [-0.19, +0.05] |
| Inkling IQ3_S gate | 512 | `ig418` vs `ic418` | 1,630.49 / 1,622.37 | -0.50 [-0.87, -0.13] | +0.00 [-0.03, +0.04] |
| Inkling IQ3_S mix, stores and expert paths | 512 | `im418` vs `ig418` | 1,622.37 / 1,674.35 | +3.20 [+2.12, +4.30] | -0.43 [-0.46, -0.39] |
| Qwen4 expert down in BF16 | 4096 | `e456` vs `w420` | 4,040.04 / 4,277.14 | +5.87 [+5.75, +5.98] | -0.21 [-0.36, -0.06] |
| Qwen4 residual in BF16 | 4096 | `r456` vs `w420` | 4,040.04 / 4,390.85 | +8.68 [+8.45, +8.92] | -0.09 [-0.21, +0.02] |
| Qwen4 both storage changes | 4096 | `c456` vs `w420` | 4,040.04 / 4,621.70 | +14.40 [+14.27, +14.52] | -0.21 [-0.45, +0.02] |
| Qwen4 expert down after projection fold | 4096 | `e478` vs `q447` | 4,312.43 / 4,520.94 | +4.84 [+4.79, +4.88] | +0.14 [+0.07, +0.20] |
| Qwen4 residual after projection and down | 4096 | `c478` vs `e478` | 4,520.94 / 4,759.66 | +5.28 [+5.10, +5.46] | -0.03 [-0.03, -0.02] |
| Qwen4 both storage changes after projection | 4096 | `c478` vs `q447` | 4,312.43 / 4,759.66 | +10.37 [+10.23, +10.52] | +0.11 [+0.03, +0.19] |
| DeepSeek IQ2 alone | 512 | `di465` vs `g344` | 507.89 / 541.98 | +6.71 [+6.39, +7.04] | -0.00 [-0.04, +0.03] |
| DeepSeek HC, queries, 0019 and 0031 | 512 | `dx465` vs `g344` | 507.89 / 541.94 | +6.70 [+6.64, +6.77] | +0.23 [+0.17, +0.28] |
| DeepSeek IQ2 on top | 512 | `dk465` vs `dx465` | 541.94 / 583.11 | +7.60 [+7.50, +7.69] | -0.00 [-0.16, +0.16] |
| Qwen3.8 Q6_K products | 4096 | `qd488` vs `ij434` | 1,408.82 / 1,406.12 | -0.19 [-0.29, -0.09] | +0.19 [+0.12, +0.26] |
| Qwen3.8 paired experts and IQ4_NL down | 4096 | `iw486` vs `ij434` | 1,408.82 / 1,557.11 | +10.53 [+10.27, +10.78] | +0.04 [-0.05, +0.13] |
| Qwen3.8 HC post and RMS norm | 4096 | `p487` vs `ij434` | 1,408.82 / 1,440.68 | +2.26 [+2.01, +2.51] | +0.13 [+0.12, +0.15] |
| Qwen3.8 HC wave and fold after post | 4096 | `w487` vs `p487` | 1,440.68 / 1,436.22 | -0.31 [-0.61, -0.01] | -0.07 [-0.10, -0.04] |
| Qwen3.8 Q6_K after experts | 4096 | `qdw488` vs `iw486` | 1,557.11 / 1,553.42 | -0.24 [-0.39, -0.08] | -0.11 [-0.40, +0.17] |
| Qwen3.8 HC post after experts | 4096 | `ip489` vs `iw486` | 1,557.11 / 1,594.98 | +2.43 [+2.31, +2.55] | -0.15 [-0.31, +0.01] |
| Qwen3.8 HC wave and fold after experts and post | 4096 | `iw489` vs `ip489` | 1,594.98 / 1,591.08 | -0.24 [-0.31, -0.18] | +0.44 [+0.33, +0.55] |
| Qwen3.8 Q6_K after experts and both HC changes | 4096 | `ix489` vs `iw489` | 1,591.08 / 1,588.60 | -0.16 [-0.34, +0.03] | -0.23 [-0.43, -0.02] |
| Qwen3.8 both HC changes after experts and Q6_K | 4096 | `ix489` vs `qdw488` | 1,553.42 / 1,588.60 | +2.26 [+2.17, +2.35] | +0.18 [+0.15, +0.21] |
| Gemma 26B Q4_K_M host mask on top | 4096 | `mg433` vs `gm397` | 4,834.28 / 4,911.11 | +1.59 [+1.53, +1.65] | -0.14 [-0.22, -0.05] |
| Gemma 26B Q8_0 host mask on top | 4096 | `mg433` vs `gm397` | 4,691.22 / 4,752.57 | +1.31 [+0.93, +1.69] | +0.10 [+0.01, +0.18] |
| 31B Q8_0 ordered attention | 4096 | `o347` vs `g344` | 787.91 / 837.95 | +6.35 [+6.23, +6.47] | -0.01 [-0.03, +0.01] |
| 31B Q8_0 direct packing | 4096 | `dn388` vs `g344` | 787.91 / 846.99 | +7.50 [+7.32, +7.68] | +0.04 [-0.03, +0.12] |
| 31B Q8_0 ordered attention and waves after packing | 4096 | `dq398` vs `dn388` | 846.99 / 988.68 | +16.73 [+16.24, +17.21] | -0.03 [-0.05, -0.01] |
| 31B Q8_0 ordered attention | 512 | `o347` vs `g344` | 962.54 / 963.20 | +0.07 [+0.01, +0.12] | -0.06 [-0.09, -0.02] |
| 31B Q8_0 direct packing | 512 | `dn388` vs `g344` | 962.54 / 1,002.40 | +4.14 [+4.14, +4.15] | -0.07 [-0.16, +0.01] |
| 31B Q8_0 ordered attention and waves after packing | 512 | `dq398` vs `dn388` | 1,002.40 / 1,043.52 | +4.10 [+4.01, +4.19] | +0.13 [+0.07, +0.19] |
| 31B Q4_K_XL Q4_K products alone | 512 | `gk497` vs `g344` | 922.85 / 968.84 | +4.98 [+4.19, +5.78] | -0.56 [-1.14, +0.03] |
| 31B Q4_K_XL attention on top | 512 | `da483` vs `dq409` | 943.77 / 975.37 | +3.35 [+2.96, +3.74] | -0.25 [-0.46, -0.04] |
| 31B Q4_K_XL Q4_K products on top | 512 | `dk497` vs `dq409` | 943.77 / 955.13 | +1.20 [+0.46, +1.95] | -0.72 [-1.43, -0.00] |
| 31B Q4_K_XL attention after Q4_K products | 512 | `dx497` vs `dk497` | 955.13 / 983.93 | +3.01 [+2.71, +3.32] | +0.06 [-0.00, +0.12] |
| 31B Q4_K_XL residual norm | 512 | `np452` vs `dp388` | 924.54 / 924.39 | -0.02 [-0.16, +0.13] | -0.17 [-0.20, -0.15] |
| 31B Q4_K_XL paired stores after norm | 512 | `nk452` vs `np452` | 924.39 / 924.74 | +0.04 [-0.18, +0.25] | +0.23 [+0.20, +0.26] |
| 31B Q4_K_XL wider residual norm | 512 | `nw455` vs `dp388` | 922.88 / 928.05 | +0.56 [+0.30, +0.82] | +0.42 [+0.28, +0.57] |
| 31B Q4_K_XL paired stores after wider norm | 512 | `nwk455` vs `nw455` | 928.05 / 928.71 | +0.07 [-0.19, +0.33] | +0.15 [+0.04, +0.25] |
| 31B Q8_0 residual norm | 512 | `np452` vs `dp388` | 966.48 / 966.47 | -0.00 [-0.08, +0.07] | +0.04 [-0.05, +0.14] |
| 31B Q8_0 paired stores after norm | 512 | `nk452` vs `np452` | 966.47 / 967.79 | +0.14 [-0.00, +0.28] | +0.05 [+0.01, +0.10] |
| 31B Q8_0 wider residual norm | 512 | `nw455` vs `dp388` | 965.30 / 972.45 | +0.74 [+0.50, +0.99] | +0.15 [+0.14, +0.17] |
| 31B Q8_0 paired stores after wider norm | 512 | `nwk455` vs `nw455` | 972.45 / 975.30 | +0.29 [+0.24, +0.34] | +0.08 [+0.01, +0.15] |
| Gemma 31B Q8_0 async tile after direct packing, no column grouping | 4096 | `qt555` vs `dn388` | 844.50 / 929.03 | +10.01 [+9.97, +10.05] | -0.03 [-0.10, +0.04] |
| Gemma 31B Q8_0 ordinary column grouping after async tile | 4096 | `qm533` vs `qt555` | 929.03 / 1,046.51 | +12.65 [+12.37, +12.93] | -0.00 [-0.04, +0.04] |
| Gemma 31B Q8_0 gate and up grouping after ordinary grouping | 4096 | `qh555` vs `qm533` | 1,046.51 / 1,078.12 | +3.02 [+2.52, +3.53] | -0.01 [-0.03, +0.01] |
| Gemma 31B Q8_0 gate and up grouping on the full stack | 4096 | `gh555` vs `gg528` | 1,154.73 / 1,186.29 | +2.73 [+2.12, +3.35] | +0.06 [+0.05, +0.07] |
| DeepSeek reuse of MMQ inputs across views | 512 | `rd554` vs `go538` | 679.77 / 682.62 | +0.42 [+0.22, +0.62] | +0.13 [+0.09, +0.17] |
| Qwen3.8 reuse of MMQ inputs after HC | 4096 | `ri554` vs `nj510` | 1,659.42 / 1,665.33 | +0.36 [+0.35, +0.37] | -0.00 [-0.04, +0.03] |
| Qwen4 reuse of MMQ inputs after HC | 4096 | `rw554` vs `msc478` | 4,770.65 / 4,812.26 | +0.87 [+0.44, +1.31] | +0.17 [+0.09, +0.25] |
| Gemma 31B Q4_K_XL reuse of packed inputs across projections | 512 | `sh553` vs `gv535` | 1,036.71 / 1,045.99 | +0.90 [+0.85, +0.94] | +0.10 [+0.03, +0.18] |
| Qwen3.8 expert pair, small tiles at 4096 | 4096 | `g355` vs `g344` | 1,420.97 / 1,420.44 | -0.04 [-0.14, +0.07] | -0.00 [-0.20, +0.20] |
| Qwen3.8 wide expert pair after small tiles | 4096 | `uf495` vs `g355` | 1,420.44 / 1,495.08 | +5.25 [+4.92, +5.59] | -0.13 [-0.31, +0.04] |
| Qwen3.8 IQ4_NL down after wide pair | 4096 | `wf495` vs `uf495` | 1,495.08 / 1,570.28 | +5.03 [+4.92, +5.14] | -0.13 [-0.14, -0.12] |
| Qwen3.8 wide expert pair with down | 4096 | `wf495` vs `g344` | 1,420.97 / 1,570.28 | +10.51 [+10.16, +10.85] | -0.26 [-0.28, -0.25] |
| Qwen3.8 joined reduction alone | 4096 | `gj510` vs `g344` | 1,420.97 / 1,440.37 | +1.37 [+1.31, +1.42] | +0.11 [+0.10, +0.12] |
| Qwen3.8 BF16 internal residual before joined reduction | 4096 | `nip502` vs `ip489` | 1,601.84 / 1,639.25 | +2.34 [+2.10, +2.57] | -0.16 [-0.29, -0.03] |
| Qwen3.8 joined reduction after post and wide experts | 4096 | `j510` vs `ip489` | 1,601.84 / 1,627.18 | +1.58 [+1.55, +1.62] | +0.10 [+0.03, +0.16] |
| Qwen3.8 joined reduction after BF16 residual | 4096 | `nj510` vs `nip502` | 1,639.25 / 1,668.52 | +1.79 [+1.38, +2.19] | +0.32 [+0.16, +0.47] |
| Qwen3.8 host mask shortcut on top | 4096 | `msnj510` vs `nj510` | 1,668.52 / 1,669.89 | +0.08 [-0.02, +0.19] | +0.02 [-0.13, +0.17] |
| Qwen3.8 BF16 expert down on GB10 A | 4096 | `nq540` vs `nj510` | 1,664.12 / 1,715.00 | +3.06 [+2.99, +3.13] | -0.09 [-0.10, -0.08] |
| DeepSeek fused Sinkhorn path after final row selection | 512 | `co538` vs `ic524` | 642.32 / 661.07 | +2.92 [+2.81, +3.03] | +0.01 [-0.11, +0.12] |
| DeepSeek fused Sinkhorn path after IQ2 launch and output layout changes | 512 | `go538` vs `io536` | 662.58 / 677.59 | +2.27 [+2.10, +2.43] | +0.21 [+0.19, +0.24] |
| DeepSeek IQ2 gate launch bound after splitting the pair | 512 | `ib536` vs `ic524` | 642.48 / 657.13 | +2.28 [+2.24, +2.32] | -0.04 [-0.06, -0.03] |
| DeepSeek output strides and rotary selection | 512 | `io536` vs `ib536` | 657.13 / 662.62 | +0.84 [+0.80, +0.87] | +0.12 [+0.02, +0.21] |
| Gemma 31B Q4_K_XL single-token gate and up MMA | 512 | `gv535` vs `fq527` | 1,031.81 / 1,032.20 | +0.04 [-0.06, +0.13] | +4.84 [+4.81, +4.88] |
| Gemma 31B Q4_K_XL direct packing alone | 512 | `dn388` vs `g344` | 923.84 / 944.38 | +2.22 [+2.22, +2.23] | -0.02 [-0.07, +0.03] |
| Gemma 31B Q4_K_XL paired projection after direct packing | 512 | `qk533` vs `dn388` | 944.38 / 996.17 | +5.48 [+5.44, +5.53] | -0.03 [-0.10, +0.04] |
| Gemma 31B Q4_K_XL rest of stack after paired projection | 512 | `fq527` vs `qk533` | 996.17 / 1,031.87 | +3.58 [+3.54, +3.62] | +0.12 [+0.09, +0.15] |
| Gemma 31B Q8_0 direct packing alone | 4096 | `dn388` vs `g344` | 785.61 / 841.32 | +7.09 [+6.99, +7.19] | -0.00 [-0.04, +0.03] |
| Gemma 31B Q8_0 grouped dense product after direct packing | 4096 | `qm533` vs `dn388` | 841.32 / 1,044.23 | +24.12 [+24.02, +24.21] | +0.05 [-0.00, +0.11] |
| Gemma 31B Q8_0 rest of stack after grouped product | 4096 | `gg528` vs `qm533` | 1,044.23 / 1,138.13 | +8.99 [+8.56, +9.43] | +0.10 [-0.01, +0.21] |
| GLM expansion with native attention alone | 4096 | `gs533` vs `g344` | 2,342.48 / 3,846.24 | +64.19 [+64.15, +64.24] | -0.01 [-0.06, +0.03] |
| GLM rest of stack after expansion with native attention | 4096 | `gf526` vs `gs533` | 3,846.24 / 4,392.66 | +14.21 [+14.01, +14.40] | +4.87 [+4.86, +4.87] |
| GLM native products and Q8 | 4096 | `gdq513` vs `mdsg413` | 3,083.76 / 3,196.70 | +3.66 [+3.60, +3.72] | +0.09 [+0.03, +0.16] |
| GLM expansion with native attention | 4096 | `gf526` vs `gdq513` | 3,196.70 / 4,385.91 | +37.20 [+37.04, +37.36] | +0.41 [+0.31, +0.51] |
| Gemma 31B Q4_K_XL paired projection with output packing | 512 | `fq527` vs `dx497` | 993.11 / 1,029.96 | +3.71 [+3.50, +3.92] | +0.03 [+0.02, +0.04] |
| Gemma 31B Q8_0 attention stack | 4096 | `dx497` vs `dq409` | 998.19 / 994.32 | -0.39 [-1.17, +0.40] | -0.01 [-0.05, +0.03] |
| Gemma 31B Q8_0 partial wave selection | 4096 | `gt528` vs `dx497` | 994.32 / 995.78 | +0.15 [+0.07, +0.22] | +0.02 [-0.02, +0.06] |
| Gemma 31B Q8_0 column groups | 4096 | `gg528` vs `gt528` | 995.78 / 1,147.68 | +15.25 [+14.90, +15.61] | -0.02 [-0.11, +0.07] |

- **Host masks.** `m403` fills the visible prefix of a causal F16 mask with zeros and the rest with negative infinity after checking the cache is dense and ordered. It skips sliding layers and complex layouts. `mg433` adds it to `gm397` and `mq433` adds it to `dq409`. The comparison isolates the binary change. We have no per-layer counter in the timed run.
- **Gemma 4 26B.** `gm397` combines native MXFP4, expert GEGLU and packing, scale lookup, grouped expert products, dense Q8_0, parallel post-normalization, pipelined ordered attention and shared packing. The old dense GEGLU path depends on a different dense kernel. With the 4096 microbatch each traced prompt had 29 native expert launches and 29 grouped Q5_1 down launches. Removing the scale change restored 59 scale kernels. With the alternate dense implementation, `gw425` used a grouped grid for all 110 selected Q8_0 launches. `gu425` kept the same 110 eligible products with grouping disabled. At 512 both used 280 ungrouped launches. The difference there measures fallback. This probes a fixed group size. The remaining 0014 choices need a separate comparison.
- **Scale lookup on 26B.** The standalone change gained 5.71% to 9.36% across three GGUF variants and both microbatch sizes on GB10. All five additional screens gave the same printed one-chunk perplexity as upstream. The 4096-token comparisons on Q4_K_M and Q8_0 also show the difference from grouping after scale lookup. Treat this as a sequence of changes, with one total for the group.
- **Gemma 4 26B removals.** In separate builds we removed one change at a time from `gm397`. At 4096, removing native MXFP4 (`nn437`) moved the 29 gate/up products back to grouped tiles, giving 58 grouped launches. Removing grouping (`ng437`) left 29 native products. Removing post-norm (`np437`) took 29 joined kernels out of the trace. Removing shared packing (`nm437`) raised Q8_1 packing launches from 147 to 202. At 512 grouping never ran, even in the full stack. The 0.03% difference is a fallback control. The native expert path still ran 232 times. These effects depend on the other changes in place, particularly the choice of dense product and microbatch.
- **Qwen4.** `h347` uses tiled hyperconnection (HC) projections and joined preparation. `e347` includes exact routed products and a repeated-ID correction. `x347` combines them with full-token HC down products. `w420` adds dense Q8_0 tiles, compact QSA lists, paired KV writes and floating-point decode changes. Its wide trace had 78 Q8 expert launches, 79 HC preparation launches, 60 Gated DeltaNet chunks and 121 async dense launches per prompt. At 512 the one-chunk raw NLL change against upstream was +0.00426 for `w420` and zero at logged precision for `x347`. Both matched upstream on the wide check.
- **Qwen4 projection fold.** `b447` reads the normalized BF16 input and applies the gates in the up product. `q447` extends that fold to Q8_0 up weights by converting them to BF16. In two separate server traces of 4096 tokens, `q447` ran 632 BF16 fold and zero old Q8 fold kernels per prompt. Its added prefill gain over `w420` in the fixed screen was 6.21%. In a 4096-token raw text check the NLL changes from upstream were +0.00070 and -0.00159 respectively. The intermediate precision changed. These checks cover one chunk.
- **Qwen4 storage.** Starting from `w420`, `e456` stores routed down products in BF16 for a joined reader. `r456` keeps four intermediate residual streams in BF16. It rounds before the local RMS operation, where llmp can use the unrounded value. `c456` does both. Prefill rose 5.87%, 8.68% and 14.40% respectively. The one-chunk NLL changes against upstream were -0.004872, -0.000865 and -0.007292. These are short checks on precision changes. Count only the measured combination. With the projection changes in `q447`, `e478` applies the expert policy and `c478` applies both storage policies. The latter reached 4759.66 tok/s, but perplexity rose from 7.9833 to 8.0079 (+0.003077 nats/token). The extra speed has a quality cost in this test.
- **Checking selection.** An initial trace check expected 39 joins and failed. There are 40 layers. The per-layer embedding at layer 1 breaks the first link and the last feed-forward output is cropped. Checking the actual order twice per build gave 79 mixes, 38 joins and 39 full-width expert down launches per 4092-token span. Of those down launches, 38 wrote compact outputs in `e456` and `c456`. The residual variants used 75 compact links. The resulting savings overlap the [donor precision controls](server-costs.md#qwen-prefill-precision).
- **Gemma 4 31B.** `dq398` combines ordered attention, direct Q8_1 packing and dense wave processing. `dq409` adds the compatible decode trials. The Q8_0 and Q4_K_XL results bound the combinations on their respective weights. The early `dk483` combination failed a short quality check with nonfinite perplexity. The added Q4_K product wrote F32 where a packed output was requested. The `dk497` trial declines that layout. `gk497` tests the Q4_K change on its own, `da483` tests the alternate F16 attention path and `dx497` combines both changes with `dq409`. Relative to upstream the short NLL changes were +0.052705 for `da483`, +0.016059 for `gk497`, -0.040296 for `dk497` and -0.029430 for `dx497`. Keep the speed estimates separate from quality. The changes are large and even their sign depends on the combination. The independent Q4_0 gate/up fusion has different eligibility and [confirmed losses](q4-projections.md).
- **DeepSeek V4 Flash.** `dx399` adds HC input preparation and F16 query propagation to 0019 and 0031. `kx410` adds dense K/V aliasing, which lowers throughput in that combination. These old-base arms omit the Gated DeltaNet fusion, which DeepSeek does not use. `tb139` alone was +0.08% prefill vs current. The raw 4096 check changed NLL by +0.00245 for HC alone, +0.00115 with F16 queries added and +0.00023 for `dx399`. On current, `di465` pairs the IQ2_XXS experts alone, `dx465` repeats the HC, query and attention combination and `dk465` runs them together without the K/V alias. Pairing alone saved 1.01 s per prompt and all changes together saved 2.08 s. Two `dk465` traces each show 688 paired launches over 43 layers, 645 for 512 rows and 43 for 508. Printed perplexity was 11.3608 for upstream, current and `di465`, and 11.3634 for `dx465` and `dk465`. Keep the separate full SWA case apart from these rates.
- **DeepSeek at 12288, full SWA.** `kc414` applies the combined stack with aliased K/V to the current fork. `kw414` gives 0003 precedence on eligible sparse tiles. `ki414` enables paired IQ2_XXS products. `kwg414` includes both. The trace on the latter showed 189 wide union launches, 21 narrow sparse launches and 843 alias launches per prefill. It also showed 1032 fused expert launches. The three overlap checks and seven IQ2 checks passed, but all four builds increased NLL by more than 0.002 on one 12288-token chunk. Hold this comparison for attribution only. The wider sparse path needs at least 10240 keys on the tested layout.
- **Qwen3.8 Flash Next.** `i420` adds Q8_0, compact attention lists, KV writes, vector reductions and routing controls to the IQ expert trial. `ir420` adds routed IQ decode. `ih427` moves the separate F32 HC injection earlier. `ij434` combines these two changes. Its 4096-token run at microbatch 512 has a prefill rate close to `ih427` and a decode rate close to `ir420`. The model has separate injection tensors, so Qwen4's merged HC path does not apply. A 512-token trace shows 47 low-bit expert launches. At microbatch 4096 `ij434` has none. `iw486` uses 64-column gate/up products, packs the SwiGLU result directly and runs 128-column IQ4_NL down products. Two traced prompts each show 46 IQ2_S pairs, one IQ3_S pair and 47 IQ4_NL down products. `ip489` retains these and combines HC post-processing, RMS normalization and scaling 92 times per prompt. The early trial reserves an extra 100 MiB for gate outputs at this shape. The old 1229.40 prefill number for `g355` was at depth 512. The expert down tensors here are IQ4_NL, so the Qwen4 IQ3_S down change below has no work.
- **Inkling 2 Mini.** Specifically use the supported loop architecture. `ic418` includes loop control, attention bias and short convolution. `ig418` adds a BF16 gate path. `im418` adds normalization during mixing, paired stores and eligible compact or grouped expert products. `in418` adds grouped native NVFP4. Even the Q8_K_XL file uses NVFP4 experts. The NLL change for `im418` on IQ3_S was +0.00658 at 1024 on B and +0.00015 at 4096. Treat output differences as open until checked on the full quality suite. On GB10 B llmp at `3c1be7502` imported the IQ3_S GGUF, then refused its quantized row layout before the first request. There is no matched rate for that file.

## Large IQ checkpoints on RTX

The RTX 3080 Ti and RTX 4080 SUPER runs use 4096 prompt tokens plus 33 outputs unless marked otherwise. KV is F16 except for rows marked Q8. The 26B and 31B Gemma variants are from `unsloth` revisions `c099eb48` and `c1ac76e9` respectively. Inkling IQ3_S is the GSQ-RCO checkpoint at `2b15984a`. Inkling IQ3_XXS uses the mainline layout at `8078d149`. The measured files contain supported GGUF tensor types. We found no distinct supported trellis type in this checkout. Do not infer one from an IQ or GSQ-RCO label.

| Device, model and trial | pp/tg, microbatch | Upstream | Current | Trial | Trial - current | Captured |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 12 GB Gemma 4 26B UD-IQ2_M `gi429` | 4096/33, 256 | 4,339.89 / 166.11 | 4,337.43 / 166.18 | 4,495.06 / 166.71 | +157.63 / +0.53 | -1.6% / - |
| 12 GB Gemma 4 26B UD-IQ3_S `gi429` | 4096/33, 256 | 4,052.79 / 155.63 | 4,051.65 / 155.61 | 4,186.58 / 155.60 | +134.93 / -0.01 | -0.9% / - |
| 12 GB Gemma 4 31B UD-IQ2_XXS `gi429` | 4096/33, 512 | 1,339.55 / 44.95 | 1,339.28 / 44.92 | 1,339.22 / 44.26 | -0.06 / -0.66 | - / - |
| 16 GB Gemma 4 26B UD-IQ3_S `gi429` | 4096/33, 512 | 4,969.40 / 131.91 | 4,986.21 / 135.49 | 5,077.56 / 140.81 | +91.35 / +5.32 | - / 40.2% |
| 16 GB Gemma 4 31B UD-IQ3_XXS `gi429` | 4096/33, 512 | 1,918.74 / 43.16 | 1,913.28 / 44.03 | 1,917.72 / 43.81 | +4.44 / -0.23 | - / - |
| 16 GB Gemma 4 31B UD-IQ2_M `gi429` | 4096/33, 512 | 1,701.58 / 45.82 | 1,699.94 / 46.94 | 1,699.89 / 46.65 | -0.05 / -0.29 | - / - |
| 12 GB Gemma 4 31B UD-IQ2_M `gi429` | 4096/33, 128 Q8 | 1,013.95 / 38.86 | 1,025.28 / 39.67 | 1,024.32 / 39.32 | -0.96 / -0.35 | - / - |
| 12 GB Inkling 2 Mini IQ3_S `im418` | 4096/33, 512 | 2,310.09 / 101.09 | 2,304.90 / 102.62 | 2,519.95 / 102.83 | +215.05 / +0.21 | -2.5% / - |
| 12 GB Inkling 2 Mini IQ3_XXS `im418` | 4096/33, 128 | 1,168.46 / 93.07 | 1,233.54 / 95.35 | 1,297.58 / 95.41 | +64.04 / +0.05 | 50.4% / 97.7% |
| 16 GB Inkling 2 Mini IQ3_S `im418` | 4096/33, 512 | 3,346.45 / 104.95 | 3,343.37 / 106.96 | 3,641.57 / 106.97 | +298.20 / +0.02 | -1.0% / - |
| 16 GB Inkling 2 Mini IQ3_XXS `im418` | 4096/33, 512 | 3,251.76 / 100.62 | 3,243.93 / 102.53 | 3,490.73 / 103.14 | +246.81 / +0.60 | -3.3% / 76.0% |
| 12 GB Qwen4 35B IQ2_S + ngram Q8_0 `w420` | 4096/33, 32 Q8 | 1,161.63 / 128.80 | 1,164.04 / 130.18 | 1,162.39 / 130.29 | -1.65 / +0.11 | - / - |
| 12 GB Qwen4 35B IQ2_S + ngram Q8_0 `wi435` | 4096/33, 32 Q8 | 1,161.63 / 128.80 | 1,164.04 / 130.18 | 1,164.95 / 133.70 | +0.91 / +3.52 | - / 28.2% |
| 16 GB Qwen4 35B IQ2_S + ngram Q8_0 `w420` | 4096/33, 256 | 3,381.84 / 132.83 | 3,531.04 / 133.97 | 3,472.83 / 133.97 | -58.22 / -0.00 | - / - |
| 16 GB Qwen4 35B IQ2_S + ngram Q8_0 `wi435` | 4096/33, 256 | 3,381.84 / 132.83 | 3,531.04 / 133.97 | 3,510.30 / 136.22 | -20.74 / +2.25 | 116.1% / - |
| 16 GB Qwen4 35B IQ3_XXS + ngram Q8_0 `w420` | 4096/33, 256 | 3,795.32 / 127.46 | 3,901.32 / 127.90 | 3,986.33 / 128.81 | +85.01 / +0.91 | - / - |
| 16 GB Qwen4 35B IQ3_XXS + ngram Q8_0 `wi435` | 4096/33, 256 | 3,795.32 / 127.46 | 3,901.32 / 127.90 | 3,975.72 / 121.82 | +74.39 / -6.08 | - / - |
| 16 GB Qwen4 35B IQ3_XXS + ngram Q8_0 `wi435` | 1024/256, 128 | 2,632.76 / 130.17 | 2,885.00 / 131.37 | 2,911.83 / 133.48 | +26.84 / +2.11 | - / - |
| 16 GB Qwen4 35B IQ3_XXS + ngram Q8_0 `v479` | 1024/256, 128 | 2,632.76 / 130.17 | 2,885.00 / 131.37 | 2,919.34 / 138.76 | +34.34 / +7.38 | - / 14.0% |
| 16 GB Qwen4 35B IQ3_XXS + ngram Q8_0 `wi435` | 4096/33, 256 | 3,368.27 / 120.46 | 3,595.37 / 121.00 | 3,713.13 / 122.29 | +117.76 / +1.29 | 65.9% / - |
| 16 GB Qwen4 35B IQ3_XXS + ngram Q8_0 `v479` | 4096/33, 256 | 3,368.27 / 120.46 | 3,595.37 / 121.00 | 3,646.98 / 126.94 | +51.61 / +5.94 | 81.5% / 8.3% |

The 31B model has dense layers. The next screens add GLU input packing on its own (`dp388`) or on top of `gi429` (`dg448`). A second comparison starts with `dp388` and adds two normalizations around the residual addition (`nw455`). `nc455` also changes the low-bit vector products. Results for the overlapping builds come from separate runs. Compare the two controls within each run.

| Device, model and trial | pp/tg, microbatch | Upstream | Current | Trial | Trial - current | Captured |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 12 GB Gemma 4 31B UD-IQ2_XXS `gi429` | 4096/33, 512 | 1,340.61 / 45.00 | 1,340.33 / 44.96 | 1,340.17 / 44.29 | -0.16 / -0.68 | - / - |
| 12 GB Gemma 4 31B UD-IQ2_XXS `dp388` | 4096/33, 512 | 1,340.61 / 45.00 | 1,340.33 / 44.96 | 1,359.93 / 44.97 | +19.60 / +0.00 | - / - |
| 12 GB Gemma 4 31B UD-IQ2_XXS `dg448` | 4096/33, 512 | 1,340.61 / 45.00 | 1,340.33 / 44.96 | 1,360.31 / 44.27 | +19.98 / -0.69 | - / - |
| 12 GB Gemma 4 31B UD-IQ2_XXS `dp388` | 4096/33, 512 | 1,336.71 / 44.75 | 1,337.53 / 44.75 | 1,356.61 / 44.60 | +19.08 / -0.15 | - / - |
| 12 GB Gemma 4 31B UD-IQ2_XXS `gv451` | 4096/33, 512 | 1,336.71 / 44.75 | 1,337.53 / 44.75 | 1,357.58 / 44.68 | +20.05 / -0.06 | - / - |
| 12 GB Gemma 4 31B UD-IQ2_XXS `nw455` | 4096/33, 512 | 1,336.71 / 44.75 | 1,337.53 / 44.75 | 1,369.77 / 45.46 | +32.24 / +0.71 | 2.5% / - |
| 12 GB Gemma 4 31B UD-IQ2_XXS `nc455` | 4096/33, 512 | 1,336.71 / 44.75 | 1,337.53 / 44.75 | 1,370.13 / 45.52 | +32.60 / +0.77 | 2.5% / - |
| 16 GB Gemma 4 31B UD-IQ2_M `gi429` | 4096/33, 512 | 1,721.20 / 46.47 | 1,724.87 / 47.65 | 1,720.35 / 47.45 | -4.52 / -0.20 | - / - |
| 16 GB Gemma 4 31B UD-IQ2_M `dp388` | 4096/33, 512 | 1,721.20 / 46.47 | 1,724.87 / 47.65 | 1,751.00 / 47.62 | +26.13 / -0.03 | - / 102.6% |
| 16 GB Gemma 4 31B UD-IQ2_M `dg448` | 4096/33, 512 | 1,721.20 / 46.47 | 1,724.87 / 47.65 | 1,750.08 / 47.35 | +25.21 / -0.30 | - / - |
| 16 GB Gemma 4 31B UD-IQ2_M `dp388` | 4096/33, 512 | 1,688.91 / 45.23 | 1,690.88 / 46.34 | 1,714.16 / 46.46 | +23.28 / +0.12 | - / 90.1% |
| 16 GB Gemma 4 31B UD-IQ2_M `gv451` | 4096/33, 512 | 1,688.91 / 45.23 | 1,690.88 / 46.34 | 1,716.59 / 46.40 | +25.71 / +0.06 | - / 94.9% |
| 16 GB Gemma 4 31B UD-IQ2_M `nw455` | 4096/33, 512 | 1,688.91 / 45.23 | 1,690.88 / 46.34 | 1,724.68 / 47.41 | +33.80 / +1.08 | - / 50.8% |
| 16 GB Gemma 4 31B UD-IQ2_M `nc455` | 4096/33, 512 | 1,688.91 / 45.23 | 1,690.88 / 46.34 | 1,721.79 / 47.32 | +30.91 / +0.98 | - / 53.0% |
| 16 GB Gemma 4 31B UD-IQ3_XXS `gi429` | 4096/33, 512 | 1,912.39 / 43.16 | 1,914.05 / 44.04 | 1,914.52 / 43.83 | +0.47 / -0.22 | - / - |
| 16 GB Gemma 4 31B UD-IQ3_XXS `dp388` | 4096/33, 512 | 1,912.39 / 43.16 | 1,914.05 / 44.04 | 1,941.87 / 44.01 | +27.82 / -0.04 | - / - |
| 16 GB Gemma 4 31B UD-IQ3_XXS `dg448` | 4096/33, 512 | 1,912.39 / 43.16 | 1,914.05 / 44.04 | 1,946.30 / 43.86 | +32.25 / -0.18 | - / - |
| 16 GB Gemma 4 31B UD-IQ3_XXS `dp388` | 4096/33, 512 | 1,888.20 / 42.26 | 1,891.83 / 43.32 | 1,922.24 / 43.17 | +30.41 / -0.14 | - / - |
| 16 GB Gemma 4 31B UD-IQ3_XXS `gv451` | 4096/33, 512 | 1,888.20 / 42.26 | 1,891.83 / 43.32 | 1,921.78 / 43.23 | +29.95 / -0.08 | - / 108.7% |
| 16 GB Gemma 4 31B UD-IQ3_XXS `nw455` | 4096/33, 512 | 1,888.20 / 42.26 | 1,891.83 / 43.32 | 1,923.97 / 43.94 | +32.14 / +0.63 | - / 62.8% |
| 16 GB Gemma 4 31B UD-IQ3_XXS `nc455` | 4096/33, 512 | 1,888.20 / 42.26 | 1,891.83 / 43.32 | 1,928.02 / 44.00 | +36.19 / +0.69 | - / 60.7% |

On the 3080 Ti the packed inputs alone helped prefill without the roughly 1.5% decode loss of `gi429`. The earlier residual trial required a normalization width no larger than 4096. The 31B inputs have 5376 columns. Raising that limit activated the path. Compare `nw455` against `nc455` before crediting vector pairing. The larger decode gain was already present with the normalization change.

## RTX servers with drafting off

| Device, model and trial | pp/tg, microbatch | Upstream | Current | Trial | llmp | Trial - current | Captured |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 GB Gemma 4 26B UD-IQ3_S `gi429` vs `3c1be7502` | 4096/129, 512 | 6,136.94 / 139.81 | 6,069.49 / 146.55 | 6,302.72 / 138.25 | 6,688.07 / 163.21 | +233.23 / -8.30 | -40.7% / - |
| 16 GB Gemma 4 26B UD-IQ3_S `gi429` vs `3c1be7502` | 4096/33, 512 | 6,096.32 / 139.12 | 6,114.03 / 145.93 | 6,223.69 / 148.08 | 6,745.23 / 161.66 | +109.66 / +2.14 | - / - |
| 16 GB Gemma 4 26B UD-IQ3_S `gi429` vs `5d2c3dac4` | 4096/33, 512 | 5,926.34 / 143.40 | 6,015.42 / 145.66 | 6,025.66 / 156.34 | 6,651.91 / 160.61 | +10.24 / +10.68 | - / 17.5% |
| 12 GB Gemma 4 26B UD-IQ2_M `gi429` vs `3c1be7502` | 4096/129, 256 | 3,358.94 / 147.05 | 3,365.08 / 144.13 | 3,452.79 / 148.44 | 4,419.74 / 173.48 | +87.71 / +4.31 | 6.5% / - |
| 12 GB Gemma 4 26B UD-IQ2_M `gi429` vs `3c1be7502` | 4096/33, 256 | 3,786.20 / 156.53 | 3,775.06 / 162.34 | 3,893.36 / 162.24 | 4,365.27 / 144.03 | +118.29 / -0.10 | -10.4% / 101.8% |
| 12 GB Gemma 4 26B UD-IQ2_M `gi429` vs `5d2c3dac4` | 4096/33, 256 | 3,786.15 / 161.63 | 3,786.68 / 161.52 | 3,880.07 / 164.08 | 4,520.18 / 140.86 | +93.39 / +2.55 | 0.6% / - |
| 16 GB Gemma 4 31B UD-IQ2_M `dg448` vs `3c1be7502` | 4096/33, 512 | 1,354.26 / 45.67 | 1,360.48 / 44.29 | 1,371.04 / 45.29 | 1,745.67 / 44.55 | +10.56 / +1.00 | - / - |
| 16 GB Gemma 4 31B UD-IQ2_M `gi429` vs `3c1be7502` | 4096/33, 512 | 1,375.20 / 45.73 | 1,382.57 / 41.73 | 1,373.02 / 46.73 | 1,755.82 / 45.74 | -9.55 / +5.01 | - / - |
| 16 GB Gemma 4 31B UD-IQ2_M `nw455` vs `3c1be7502` | 4096/33, 512 | 1,338.82 / 48.02 | 1,357.85 / 45.29 | 1,362.85 / 48.44 | 1,756.09 / 45.72 | +5.00 / +3.15 | - / - |
| 16 GB Gemma 4 31B UD-IQ2_M `gi429` vs `5d2c3dac4` | 4096/33, 512 | 1,381.97 / 45.45 | 1,381.40 / 47.36 | 1,389.62 / 43.36 | 1,763.36 / 45.56 | +8.22 / -4.00 | - / - |
| 16 GB Gemma 4 31B UD-IQ3_XXS `dg448` vs `3c1be7502` | 4096/33, 512 | 1,488.71 / 39.55 | 1,496.23 / 41.14 | 1,514.80 / 41.13 | 1,943.01 / 43.69 | +18.57 / -0.01 | - / 100.6% |
| 16 GB Gemma 4 31B UD-IQ3_XXS `gi429` vs `3c1be7502` | 4096/33, 512 | 1,501.08 / 40.61 | 1,499.85 / 42.74 | 1,484.38 / 43.35 | 1,956.45 / 44.14 | -15.46 / +0.62 | - / 77.5% |
| 16 GB Gemma 4 31B UD-IQ3_XXS `nc455` vs `3c1be7502` | 4096/33, 512 | 1,494.68 / 43.94 | 1,512.73 / 42.07 | 1,545.10 / 43.05 | 1,977.41 / 45.01 | +32.37 / +0.98 | 35.8% / - |
| 16 GB Gemma 4 31B UD-IQ3_XXS `nc455` vs `3c1be7502` | 4096/129, 512 | 1,475.98 / 41.22 | 1,492.18 / 41.79 | 1,498.42 / 43.51 | 1,939.20 / 44.50 | +6.24 / +1.72 | - / 25.0% |
| 16 GB Gemma 4 31B UD-IQ3_XXS `gi429` vs `5d2c3dac4` | 4096/33, 512 | 1,520.92 / 41.82 | 1,500.45 / 42.89 | 1,503.72 / 41.23 | 1,963.14 / 44.71 | +3.26 / -1.66 | - / - |
| 12 GB Gemma 4 31B UD-IQ2_XXS `dg448` vs `3c1be7502` | 4096/33, 512 | 1,187.49 / 45.36 | 1,187.82 / 45.06 | 1,203.64 / 44.13 | 1,360.72 / 44.97 | +15.82 / -0.93 | - / - |
| 12 GB Gemma 4 31B UD-IQ2_XXS `dp388` vs `3c1be7502` | 4096/33, 512 | 1,186.89 / 45.05 | 1,185.89 / 44.95 | 1,202.87 / 44.54 | 1,360.55 / 44.69 | +16.98 / -0.41 | - / - |
| 12 GB Gemma 4 31B UD-IQ2_XXS `gi429` vs `3c1be7502` | 4096/33, 512 | 1,186.84 / 44.06 | 1,186.65 / 45.20 | 1,189.53 / 43.87 | 1,362.81 / 44.92 | +2.88 / -1.33 | - / - |
| 12 GB Gemma 4 31B UD-IQ2_XXS `dp388` vs `3c1be7502` | 4096/129, 512 | 1,073.74 / 45.97 | 1,087.90 / 42.98 | 1,104.38 / 44.34 | 1,374.34 / 45.99 | +16.48 / +1.35 | - / - |
| 12 GB Gemma 4 31B UD-IQ2_XXS `gi429` vs `5d2c3dac4` | 4096/33, 512 | 1,191.63 / 44.72 | 1,188.91 / 45.33 | 1,188.27 / 44.05 | 1,376.48 / 44.62 | -0.64 / -1.27 | - / - |
| 16 GB Qwen4 35B IQ3_XXS + ngram Q8_0 `wi435` vs `3c1be7502` | 1024/256, 128 | 2,229.55 / 128.36 | 2,344.07 / 128.52 | 2,390.80 / 130.14 | 2,540.54 / 150.88 | +46.73 / +1.62 | 71.0% / - |
| 16 GB Qwen4 35B IQ3_XXS + ngram Q8_0 `v479` vs `3c1be7502` | 1024/256, 128 | 2,233.49 / 127.88 | 2,310.71 / 127.17 | 2,290.82 / 132.66 | 2,591.34 / 148.41 | -19.89 / +5.49 | 134.7% / -14.7% |

`gi429` includes eligible IQ2_S and IQ3_S routed products, dense long-K prefetch, expert grouping, scale folding and ordered attention. The 26B IQ3_S prefill increase on the 12 GB card also appeared with scale folding alone (+3.30%). Grouping alone gave -0.03%. On the 16 GB card, the scale-only change measured +3.06%. The 31B model lacks the routed expert work. The 16 GB IQ2_M server decode result was weaker than the fixed result. Keep both measurements.

The 12 GB Inkling IQ3_XXS run loaded 49/49 layers. The model occupied 10863 MiB on CUDA. F16 KV and compute used about 336 and 198 MiB at microbatch 128. At 256 and 512 compute allocation failed. On 16 GB the 512 run fit. Its separate NLL check was +0.00248, compared with -0.00237 at 128 on the 12 GB device. Both IQ3_S and IQ3_XXS reached llmp import but failed its quantized row layout check at startup on both RTX devices. There is no valid llmp rate for those runs.

Qwen4 `5ad37d06` pairs an IQ2_S main shard with its matching Q8_0 ngram shard. The 16 GB run placed 42/42 layers on GPU, using 11322 MiB for weights. The two native CPU mappings used 970 and 20752 MiB. Account for these host embeddings separately. `wi435` adds routed vector products and the row-tail guard to `w420`.
The other 16 GB Qwen4 checkpoint uses IQ3_XXS and a Q8_0 ngram shard. It placed 42/42 layers on GPU, with 13373 MiB of GPU weights and similar CPU mappings. The four servers completed the 1024/256 comparison. The longer 4096-token case fit the fork. The llmp attempts at that depth failed, including a Q8_0 KV attempt after warmup. Do not extrapolate the short server comparison to 4096.

The `wi435` build missed [30 IQ3_S expert down products per step](server-costs.md#qwen4-on-a-16-gb-rtx-4080-super). The `v479` trial adds llmp's grouped vector path for those products. Against `wi435`, fixed decode gained 3.95% at 1024 and 3.80% at 4096. At 4096 prefill fell 1.78% in that comparison. The two server runs each have their own controls. On the second run `v479` reached 132.66 decode tokens/s against 127.17 current and 148.41 in llmp. The routed checks passed 35/35 and one 4096-token chunk printed perplexity 8.0337 for all four fixed builds. The short quality check leaves earlier synthetic HC failures unresolved.

## Other workloads in the same queue

The following comparisons can change selection on a particular workload. We prioritize effects on the requested GB10 models, then large RTX checkpoints. Keep operator ceilings, media rates and scheduling latency in their native units. They have no independent additive token-rate credit.

| Device, model and trial | pp/tg, microbatch | Upstream | Current | Trial | Trial - current | Captured |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A GLM 4.7 Flash MXFP4_MOE `m382` | 4096/33, 4096 | 2,342.85 / 60.38 | 2,343.70 / 61.25 | 2,760.18 / 60.99 | +416.48 / -0.26 | 0.2% / - |
| A GLM 4.7 Flash MXFP4_MOE `md413` | 4096/33, 4096 | 2,342.85 / 60.38 | 2,343.70 / 61.25 | 2,913.53 / 61.06 | +569.83 / -0.19 | 0.1% / - |
| A GLM 4.7 Flash MXFP4_MOE `mds413` | 4096/33, 4096 | 2,342.85 / 60.38 | 2,343.70 / 61.25 | 2,905.74 / 63.95 | +562.04 / +2.70 | 0.1% / 24.4% |
| A GLM 4.7 Flash MXFP4_MOE `mdsg413` | 4096/33, 4096 | 2,342.85 / 60.38 | 2,343.70 / 61.25 | 3,081.59 / 63.79 | +737.89 / +2.54 | 0.1% / 25.6% |
| A GLM 4.7 Flash MXFP4_MOE `m382` | 4096/33, 512 | 2,413.89 / 60.19 | 2,409.25 / 60.97 | 2,409.04 / 60.86 | -0.21 / -0.11 | - / - |
| A GLM 4.7 Flash MXFP4_MOE `md413` | 4096/33, 512 | 2,413.89 / 60.19 | 2,409.25 / 60.97 | 2,517.97 / 60.88 | +108.72 / -0.09 | -4.5% / - |
| A GLM 4.7 Flash MXFP4_MOE `mds413` | 4096/33, 512 | 2,413.89 / 60.19 | 2,409.25 / 60.97 | 2,522.71 / 63.67 | +113.46 / +2.70 | -4.3% / 22.3% |
| A GLM 4.7 Flash MXFP4_MOE `mdsg413` | 4096/33, 512 | 2,413.89 / 60.19 | 2,409.25 / 60.97 | 2,519.24 / 63.84 | +109.99 / +2.87 | -4.4% / 21.3% |

**GLM 4.7 Flash.** `m382` uses the causal whole-tile schedule from 0026. `md413` adds the dense K/V specialization from 0018. `mds413` adds split-KV decode and `mdsg413` adds expert grouping. At the 4096 microbatch the dense specialization ran on 47 layers with a grid of 1280 blocks and no stream-K fixup. At 512 the 376 prefill launches retained the fixup. This combination is a strong lead for GLM. The scheduling and dense K/V changes use the same attention work.

## Packed embeddings and audio

EmbeddingGemma 2 BF16 used the same text corpus and weights (`a1b5107d`) throughout. Compare documents/s on the same group of documents, with flash attention enabled. `r347` adds range attention. `ec411` includes that work, vector casts, per-layer views and GeGLU. Each visit timed eight passes. Every check and timed output matched upstream byte for byte. GB10 and 3080 Ti also passed the trace checks. The last column converts only the additional documents/s from current to combined into input tokens/s.

| Device | Document lengths | Upstream | Current | Range | Combined | Combined vs current % [blocks] | Remaining tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GB10 A | 2 x 2048 | 14.29 | 18.06 | 21.30 | 22.08 | +22.23 [+21.31, +23.16] | +8,224.1 |
| GB10 A | 511, 512, 513, 514 | 74.42 | 84.50 | 95.11 | 97.81 | +15.74 [+15.61, +15.87] | +6,817.0 |
| GB10 A | 32 x 28 | 1,702.84 | 1,723.29 | 1,823.38 | 1,863.28 | +8.12 [+7.08, +9.18] | +3,919.6 |
| RTX 3080 Ti | 2 x 2048 | 18.01 | 26.51 | 33.01 | 34.42 | +29.83 [+28.97, +30.71] | +16,197.0 |
| RTX 3080 Ti | 511, 512, 513, 514 | 98.54 | 120.01 | 146.09 | 153.32 | +27.75 [+27.64, +27.86] | +17,067.6 |
| RTX 3080 Ti | 32 x 28 | 1,924.30 | 2,033.26 | 2,126.51 | 2,212.29 | +8.80 [+8.54, +9.07] | +5,012.6 |
| RTX 4080 SUPER | 2 x 2048 | 24.08 | 35.22 | 43.30 | 44.68 | +26.86 [+26.65, +27.06] | +19,370.9 |
| RTX 4080 SUPER | 511, 512, 513, 514 | 139.25 | 170.24 | 189.26 | 196.41 | +15.37 [+12.91, +17.89] | +13,411.9 |
| RTX 4080 SUPER | 32 x 28 | 2,798.61 | 2,893.62 | 3,084.30 | 3,200.43 | +10.60 [+6.46, +14.91] | +8,590.8 |

**Kokoro.** On the Garden utterance on GB10, replacing the stock transpose convolutions (`trc270`) with the tiled version (`trt270`) reduced the reported synthesis time from 1.45 to 1.03 s. That is 0.690 to 0.971 utterances/s. Including process overhead, the rate went from 0.486 to 0.610. The competing `trp270` took 1.10 s. All 48 WAV hashes matched. The remaining SnakeAlpha and affine normalization work shares that vocoder. It has no measured additional gain yet. Keep [Gemma audio](gemma-audio.md), which has landed, separate from these synthesis rates. Qwen3-TTS still has an unresolved depthwise rounding difference.

## Request completion

For [scheduling](scheduling.md) rank by mean send-to-last-token time including queueing. These older Qwen3-1.7B Q8_0 runs used four slots with fixed placement and F16 KV. `sn273` is the ordinary scheduler on `3faaf76b9`. `sw262` separates prompt and decode work. `sw327` limits deferral to one wave. The numbers in each pair are control / trial. Equal prompts use separate KV. Mixed prompts below use shared KV. Throughput counts prompt and output tokens together.

| Device | Group | Trial | Blocks | Mean completion ms | Group tokens/s | Longest gap ms | Exact outputs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GB10 A | Equal C4 | `sw262` | 12 | 2,483.92 / 2,392.35 | 6,585.53 / 6,954.92 | 179.83 / 862.26 | 45/96 |
| GB10 A | Mixed C4 | `sw262` | 4 | 766.75 / 772.06 | 5,855.01 / 5,970.64 | 167.68 / 329.52 | 20/32 |
| GB10 A | Equal C4 | `sw327` | 4 | 2,479.08 / 2,419.78 | 6,603.21 / 6,780.98 | 181.78 / 182.03 | 11/32 |
| GB10 A | Mixed C4 | `sw327` | 4 | 768.05 / 778.25 | 5,853.96 / 5,849.09 | 140.40 / 180.84 | 17/32 |
| RTX 4080 SUPER | Equal C4 | `sw262` | 4 | 1,167.09 / 1,123.22 | 14,009.27 / 14,799.97 | 88.30 / 413.25 | 13/32 |
| RTX 4080 SUPER | Mixed C4 | `sw262` | 4 | 388.93 / 394.74 | 11,540.33 / 11,663.53 | 79.60 / 165.66 | 17/32 |
| RTX 4080 SUPER | Equal C4 | `sw327` | 4 | 1,177.44 / 1,139.23 | 13,880.01 / 14,389.22 | 88.43 / 89.55 | 16/32 |
| RTX 4080 SUPER | Mixed C4 | `sw327` | 4 | 397.72 / 409.30 | 11,344.40 / 11,095.58 | 80.55 / 87.14 | 14/32 |

Separate waves shortened completion for all four positions on the GB10 equal group, from 1.53% for the earliest responder to 5.32% for the last. Limiting deferral reduced the streaming penalty, but mixed completion and throughput went backwards on the 4080 SUPER. Greedy differences need a quality check. Treat both variants as held under D-025. Slot placement affects staggered groups. Cancellation timing remains a secondary result. These workloads do not estimate a gain on top of the new CUDA combinations.

## Decode at one, two and four requests

These are fixed batches with a separate prompt per sequence. Each rate is the aggregate across the group. Dividing by the request count gives the rate per sequence. The number of prompts and the output count are fixed within a row. The [server timing controls](server-costs.md#greedy-decode-without-drafting) include work outside the GPU batch.

| Device, model and trial | pp/tg, microbatch | Requests | Upstream | Current | Trial | Trial - current | Captured |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B Qwen4 35B Q8_0 `w420` | 4096/33, 512 | C1 | 2,112.03 / 51.21 | 2,281.67 / 53.01 | 2,470.71 / 52.93 | +189.03 / -0.08 | 47.3% / 104.5% |
| B Qwen4 35B Q8_0 `w420` | 4096/33, 512 | C2 | 2,093.58 / 81.56 | 2,266.21 / 82.75 | 2,453.79 / 81.80 | +187.57 / -0.95 | 47.9% / - |
| B Qwen4 35B Q8_0 `w420` | 4096/33, 512 | C4 | 2,089.91 / 129.71 | 2,250.29 / 129.82 | 2,447.59 / 129.14 | +197.30 / -0.68 | 44.8% / - |
| B Qwen3.8 IQ3_XXS `ij434` | 4096/33, 512 | C1 | 1,099.58 / 33.09 | 1,163.84 / 34.31 | 1,264.15 / 34.77 | +100.31 / +0.46 | 39.0% / 72.5% |
| B Qwen3.8 IQ3_XXS `ij434` | 4096/33, 512 | C2 | 1,096.78 / 58.60 | 1,163.09 / 59.01 | 1,262.80 / 60.55 | +99.71 / +1.54 | 39.9% / 21.3% |
| B Qwen3.8 IQ3_XXS `ij434` | 4096/33, 512 | C4 | 1,095.90 / 93.31 | 1,161.97 / 93.64 | 1,263.15 / 93.11 | +101.19 / -0.53 | 39.5% / - |
| A Gemma 4 26B MXFP4_MOE `gm397` | 4096/33, 4096 | C1 | 3,501.05 / 48.08 | 3,503.99 / 57.09 | 5,748.05 / 56.91 | +2,244.06 / -0.18 | 0.1% / 102.1% |
| A Gemma 4 26B MXFP4_MOE `gm397` | 4096/33, 4096 | C2 | 3,561.56 / 72.20 | 3,559.85 / 73.14 | 5,913.75 / 72.95 | +2,353.90 / -0.19 | -0.1% / - |
| A Gemma 4 26B MXFP4_MOE `gm397` | 4096/33, 4096 | C4 | 3,596.21 / 101.32 | 3,594.43 / 102.38 | 6,001.91 / 102.16 | +2,407.48 / -0.22 | -0.1% / - |
| A Gemma 4 26B MXFP4_MOE `gm397` | 4096/33, 512 | C1 | 3,535.00 / 54.65 | 3,524.44 / 56.98 | 4,077.53 / 57.06 | +553.10 / +0.08 | -1.9% / 96.6% |
| A Gemma 4 26B MXFP4_MOE `gm397` | 4096/33, 512 | C2 | 3,528.67 / 88.04 | 3,528.59 / 89.33 | 4,090.08 / 89.59 | +561.49 / +0.26 | 0.0% / - |
| A Gemma 4 26B MXFP4_MOE `gm397` | 4096/33, 512 | C4 | 3,541.81 / 135.95 | 3,536.87 / 138.28 | 4,112.95 / 138.32 | +576.09 / +0.03 | -0.9% / - |
| A Qwen3.5 4B Q8_0 `dq409` | 4096/33, 4096 | C1 | 5,139.37 / 47.76 | 6,259.06 / 48.40 | 6,950.99 / 48.38 | +691.93 / -0.02 | 61.8% / - |
| A Qwen3.5 4B Q8_0 `dq409` | 4096/33, 4096 | C2 | 5,193.12 / 89.85 | 6,375.29 / 89.82 | 7,061.60 / 89.89 | +686.31 / +0.07 | 63.3% / - |
| A Qwen3.5 4B Q8_0 `dq409` | 4096/33, 4096 | C4 | 5,218.80 / 163.72 | 6,437.47 / 164.07 | 7,126.46 / 164.39 | +688.98 / +0.32 | 63.9% / - |
| A Gemma 4 E2B Q4_K_M `dq409` | 4096/49, 512 | C1 | 26,216.44 / 110.68 | 25,986.36 / 117.68 | 26,992.47 / 117.70 | +1,006.11 / +0.02 | -29.6% / 99.7% |
| A Gemma 4 E2B Q4_K_M `dq409` | 4096/49, 512 | C2 | 26,673.08 / 204.25 | 26,641.60 / 226.09 | 27,572.25 / 226.58 | +930.65 / +0.50 | -3.5% / 97.8% |
| A Gemma 4 E2B Q4_K_M `dq409` | 4096/49, 512 | C4 | 26,887.89 / 367.91 | 26,830.92 / 397.78 | 27,870.89 / 400.10 | +1,039.97 / +2.32 | -5.8% / 92.8% |
| A Qwen3 1.7B Q8_0 `dq409` | 4096/49, 512 | C1 | 13,616.24 / 95.59 | 13,601.55 / 97.69 | 15,322.83 / 97.76 | +1,721.28 / +0.07 | -0.9% / 96.9% |
| A Qwen3 1.7B Q8_0 `dq409` | 4096/49, 512 | C2 | 13,778.62 / 153.81 | 13,733.60 / 153.49 | 15,450.75 / 154.48 | +1,717.15 / +0.99 | -2.7% / - |
| A Qwen3 1.7B Q8_0 `dq409` | 4096/49, 512 | C4 | 13,803.02 / 230.99 | 13,808.19 / 231.07 | 15,527.67 / 231.10 | +1,719.48 / +0.03 | 0.3% / - |
| A Qwen3 8B Q4_0 `df409` | 4096/33, 512 | C1 | 3,647.66 / 44.34 | 3,634.36 / 45.24 | 4,465.07 / 43.58 | +830.71 / -1.66 | -1.6% / - |
| A Qwen3 8B Q4_0 `df409` | 4096/33, 512 | C2 | 3,652.97 / 76.66 | 3,636.36 / 78.57 | 4,470.52 / 76.38 | +834.16 / -2.18 | -2.0% / - |
| A Qwen3 8B Q4_0 `df409` | 4096/33, 512 | C4 | 3,641.15 / 127.02 | 3,661.16 / 130.03 | 4,463.34 / 126.26 | +802.18 / -3.77 | 2.4% / - |

## Other prefill and decode controls

| Device, model and trial | pp/tg, microbatch | Upstream | Current | Trial | Trial - current | Captured |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A Qwen3 1.7B Q8_0 `dn388` | 4096/49, 4096 | 12,948.67 / 95.48 | 12,938.11 / 97.29 | 13,887.01 / 97.40 | +948.90 / +0.11 | -1.1% / - |
| A Qwen3 1.7B Q8_0 `dn388` | 4096/49, 512 | 13,600.64 / 95.46 | 13,641.93 / 97.35 | 14,679.73 / 97.55 | +1,037.80 / +0.20 | 3.8% / 90.4% |
| A Qwen3 8B Q4_0 `dp388` | 4096/33, 4096 | 3,224.65 / 44.60 | 3,240.12 / 45.51 | 3,383.91 / 45.51 | +143.79 / -0.00 | 9.7% / - |
| A Qwen3 8B Q4_0 `dp388` | 4096/33, 512 | 3,668.57 / 44.55 | 3,683.20 / 45.46 | 3,815.42 / 45.47 | +132.23 / +0.01 | 10.0% / 99.0% |
| A Qwen3 1.7B Q8_0 `dm406` | 4096/49, 4096 | 12,904.32 / 95.51 | 12,858.82 / 97.50 | 15,140.93 / 97.56 | +2,282.11 / +0.06 | -2.0% / 96.9% |
| A Qwen3.5 4B Q8_0 `dm406` | 4096/49, 4096 | 5,113.23 / 47.70 | 6,309.34 / 48.25 | 6,994.45 / 48.26 | +685.11 / +0.01 | 63.6% / - |
| A llama31-8b-nvfp4 `low415` | 4096/49, 512 | 6,478.02 / 42.73 | 6,456.40 / 42.86 | 6,401.82 / 43.04 | -54.58 / +0.18 | - / - |
| A TriLM_1.1B_Unpacked-tq1_0 `low415` | 1024/49, 512 | 37.69 / 31.80 | 12,053.32 / 317.91 | 8,994.31 / 314.75 | -3,059.01 / -3.16 | 134.2% / 101.1% |
| A TriLM_1.1B_Unpacked-tq2_0 `low415` | 1024/49, 512 | 54.15 / 42.92 | 12,798.45 / 296.11 | 11,250.43 / 293.26 | -1,548.02 / -2.85 | 113.8% / 101.1% |
| 16 GB llama31-8b-nvfp4 `low415` | 4096/49, 512 | 6,847.38 / 104.25 | 6,775.61 / 105.65 | 7,097.36 / 107.34 | +321.74 / +1.70 | -28.7% / - |
| 16 GB TriLM_1.1B_Unpacked-tq1_0 `low415` | 1024/49, 512 | 40.90 / 17.90 | 15,117.89 / 553.11 | 17,156.11 / 555.50 | +2,038.22 / +2.39 | 88.1% / 99.6% |
| 16 GB TriLM_1.1B_Unpacked-tq2_0 `low415` | 1024/49, 512 | 100.08 / 24.75 | 16,381.73 / 553.31 | 20,301.51 / 551.21 | +3,919.78 / -2.10 | 80.6% / 100.4% |

`dn388` packs the output directly for the next product. `dp388` prepares GLU inputs. `dm406` adds a host mask shortcut to `dq398`. Keep the effect of the mask separate from the whole combination. `low415` tests NVFP4 staging, vector loads and batched SwiGLU alongside the ternary prefill trial, paired stores and residual normalization. At 1024 tokens the combination lost prefill speed on both ternary formats on GB10 and improved it on the 4080 SUPER. The TQ2_0 run on A was interrupted in the final upstream visit. We retained all eleven complete visits, checked the input manifest and recovered only the missing visit. The very slow upstream rates include CPU work.

## Limits of this ranking

**Replay.** The workstation archive under `~/fast-p1` keeps raw measurements and build recipes outside Git. `report430/README.md` gives the offline replay for these tables and [server costs](server-costs.md). Use the host, build, prompt and output counts, concurrency, microbatch and KV format to find the matching row in `report430/matched.tsv`. `policy551/README.md` describes how to compare the two engines' choices and how to check which paths actually ran. The checkout alone does not contain these inputs.

For example, the Qwen3.8 comparison on B used `bash gap521/run.sh time nnnext head439-nn-ij434-4096 0` for the first server block. The fixed-batch input reuse comparison used `bash rate529/run.sh time ri554 0`. Each repeated with block 1. The server harness fixes the prompt token IDs. The fixed run uses `batch75/quick.py` with `llama-batched-bench`. These commands identify archived runs with prepared inputs. Use fresh output directories for new work. Run builds and checks as described in [measurements](measurements.md), with a separate GPU timing allocation per short block.

The archive lacks nine earlier GB10 B comparisons under their original names. They cover Qwen4 attention selection at two widths, DeepSeek down products at two widths, Qwen3.8 expert pairing, joined reduction and residual storage, and the Qwen4 and Qwen3.8 host masks. The replay identifies these in `report430/newdata.log`. Some choices have since been measured under different controls. Missing observations receive no speed credit.

These screens prioritize the next comparison. They cannot establish a speed or quality verdict. Verify that a candidate really ran, isolate shared work, and check the [production gates](workflow.md#the-loop) on the chosen change. Keep all losing cells. Compare llmp on the same model and cache policy before treating a missing improvement as work for a later phase.

## Phase 2 closing matrix (GB10 A, GB10 B, RTX 3080 Ti, CPU)

Single-HEAD two-block mirrored ABBA closing matrix comparing upstream `master` (`a10292098`), `fast` (`b0878493e`, all 5 Phase 2 slices landed: `5bc39dd32`, `5d173fa71`, `290af4715`, `f219a1533`, `b0878493e`), and `llmp` (`85c074541`, Phase 2 enabled). Raw logs are archived outside git under `spark:~/fast-p2/closing-a/`, `spark-b:~/fast-p2/closing-b/`, and `/home/pmeenan/fast-p2/closing-rtx/`.

### GB10 A (`spark`, 14 panels, 176 visits)

| Model | Panel | `master` tok/s | `fast` tok/s | `llmp` tok/s | `fast` vs `master` | `fast` vs `llmp` | Notes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Gemma 4 26B MXFP4 | History (`A1`, no-thinking) | 39.3 | **108.8** | 101.6 | 2.768x | 1.071x | 20/20 exact (`master` ngram 70.7) |
| Gemma 4 26B MXFP4 | MTP C1 (`B1`) | 66.3 | **75.4** | 70.3 | 1.137x | 1.073x | |
| Gemma 4 26B MXFP4 | MTP C1 sampled (`B1s`) | 64.3 | **75.4** | 60.3 | 1.172x | 1.250x | temp 0.7, top_p 0.95 |
| Gemma 4 26B MXFP4 | MTP C4 (`B4`) | 111.2 | **127.2** | 109.5 | 1.144x | 1.161x | |
| Gemma 4 26B MXFP4 | Hybrid (`A1hy`, no-thinking) | 62.9 | **112.1** | 108.6 | 1.783x | 1.032x | 20/20 exact |
| Gemma 4 26B MXFP4 | Prefix C1 / C4 | 20.0 / 15.5 | **24.3 / 30.8** | 14.2 / 13.5 | 1.218x / 1.987x | 1.669x / 2.210x | C4 conc 7.60x vs `master` (16/16) |
| Gemma 4 26B MXFP4 | Tools + JSON (`D1`) | 51.8 | **54.2** | 53.9 | 1.071x | +0.6% tok/s | 12/12 functional PASS |
| Qwen3.8 27B Q4_K_M | DFlash2 C1 / C4 | 23.8 / 42.3 | 27.0 / 40.2 | **30.9 / 49.5** | 1.134x / 0.951x | 0.872x / 0.812x | `llmp` has higher DFlash2 acceptance (52-53% vs 39%) |
| Qwen3.8 27B Q4_K_M | Hybrid (`A1hy`, no-thinking) | 24.0 | 43.7 | **44.9** | 1.818x | 0.973x | 20/20 exact |
| Gemma 4 31B Q4_K_XL | History (`A1`, no-thinking) | 8.1 | **33.7** | 29.7 | 4.176x | 1.136x | 20/20 exact (`master` ngram 21.5) |
| Gemma 4 31B Q4_K_XL | Prefix C1 / C4 | 4.8 / 3.9 | **5.7 / 7.4** | 3.1 / 3.0 | 1.197x / 1.877x | 1.746x / 2.338x | C4 conc 7.16x vs `master` (16/16) |

### GB10 B (`spark-b`, 12 panels)

| Model | Panel | `master` tok/s | `fast` tok/s | `llmp` tok/s | `fast` vs `master` | `fast` vs `llmp` | Notes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Qwen4 35B Q8_0 | History (`A1`, no-thinking) | 36.36 | **93.59** | 79.18 | 2.574x | 1.182x | 20/20 exact (`master` ngram 50.38) |
| Qwen4 35B Q8_0 | MTP3 C1 / C4 | 55.29 / 93.00 | 58.36 / **101.88** | **60.77** / 79.17 | 1.056x / 1.095x | 0.960x / 1.287x | |
| Qwen4 35B Q8_0 | Prefix C1 / C4 | 18.19 / 13.63 | **24.13 / 30.90** | 14.08 / 13.05 | 1.327x / 2.267x | 1.714x / 2.368x | C4 conc 8.95x vs `master` |
| Qwen4 35B Q8_0 | Tools + JSON (`D1`) | 45.52 | **48.11** | 45.53 | 1.057x | 1.057x | 2048-tok functional PASS |
| Qwen3.8 Flash Next IQ3_XXS | History (`A1`, no-thinking) | 22.23 | 48.29 | **48.81** | 2.173x | 0.989x | 20/20 exact (`master` ngram 31.84) |
| Qwen3.8 Flash Next IQ3_XXS | Prefix C1 / C4 | 10.31 / 7.38 | **12.97 / 17.06** | 6.52 / 6.07 | 1.258x / 2.312x | 1.989x / 2.811x | |
| DeepSeek V4 Flash IQ2_XXS | History (`A1`, no-thinking) | 12.83 | **29.98** | Failed (4/4) | 2.337x | - | 20/20 exact; `llmp` `compressed_kv` error |
| DeepSeek V4 Flash IQ2_XXS | DSpark C1 / C4 | 22.85 / 33.24 | **25.43 / 37.43** | 25.25 / 32.68 | 1.113x / 1.126x | 1.007x / 1.145x | |

### Workstation (RTX 3080 Ti and CPU `--device none`, 200 visits)

| Device and model | Panel | `master` ms | `fast` ms | `llmp` ms | `fast` vs `master` | `fast` vs `llmp` | Notes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| RTX Gemma 4 E2B Q4_K_M | History (`A1`, no-thinking) | 3,244.2 | **1,154.0** | 1,183.8 | 2.811x | 1.026x | 20/20 exact (554.6 tok/s) |
| RTX Gemma 4 E2B Q4_K_M | MTP C1 (`mtp` / `hybrid`) | 864.7 | **705.8 / 717.0** | 792.2 / 767.8 | 1.225x / 1.206x | 1.122x / 1.071x | |
| RTX Gemma 4 E2B Q4_K_M | MTP C4 (`mtp` / `hybrid`) | 978.1 | **901.9 / 894.0** | 981.4 / 1,065.9 | 1.084x / 1.094x | 1.088x / 1.192x | |
| RTX Gemma 4 E2B Q4_K_M | Prefix C1 / C4 | 1,724.3 / 2,814.2 | **1,633.1 / 1,886.1** | 2,465.7 / 3,655.7 | 1.056x / 1.492x | 1.510x / 1.938x | C4 conc 4.32x vs `master` (16/16) |
| RTX Gemma 4 E2B Q4_K_M | Tools/JSON/mixed C2 (`D2`) | 1,639.5 | **1,492.1** | 2,064.3 | 1.099x | 1.383x | D1 functional PASS |
| RTX Gemma 4 26B IQ2_M | History (`A1`, no-thinking) | 7,173.3 | **3,759.0** | 5,028.1 | 1.908x | 1.338x | 20/20 exact (170.3 tok/s) |
| RTX Gemma 4 26B IQ2_M | MTP C1 | 1,807.5 | **1,590.8** | Budget fail | 1.136x | - | `llmp` HTTP 500 |
| RTX Gemma 4 31B IQ2_XXS | History (`A1`, no-thinking) | 24,648.0 | **11,293.6** | 16,753.2 | 2.182x | 1.483x | 20/20 exact (56.7 tok/s) |
| RTX Gemma 4 31B IQ2_XXS | Prefix C1 | 16,395.8 | **13,132.4** | 37,828.7 | 1.249x | 2.880x | 28/32 exact |
| CPU (`--device none`) E2B | History (`A1`, no-thinking) | 30,208.7 | **22,444.4** | - | 1.345x | - | 20/20 exact |
| CPU (`--device none`) E2B | Prefix C2 (`shared_branches_conc`) | 22,130.5 | **2,537.8** | - | 8.734x | - | 8/8 exact, 2/2 branch reuse |

## Phase 2.5 closing summary (GB10 A, GB10 B, RTX 3080 Ti, RTX 4080 SUPER)

Phase 2.5 closed at `b2cb5b3ce` (16 Pass 1 slices + 4 Pass 2 fixes). All 12/12 `llama-perplexity` NLL checks across GB10 A (`4/4` at `7f277490d`), GB10 B (`2/2` at `3d5f542a0`), and RTX 3080 Ti (`6/6` at `f1e21933a`) passed the D-019 gate (`<= +0.001` nats/tok), and `GGML_SCHED_DEBUG_REALLOC=2` passed with 0 reallocs across GB10 A (`gemma-4-26B-MXFP4`), GB10 B (`Qwen3.8-Flash-Next`), and RTX 3080 Ti (`gemma-4-26B-UD-IQ2_M`, `gemma-4-E2B`, `Qwen3-8B`).

### GB10 A (`spark`, `sm_121a`, quiet `--gpu` 2-block ABBA vs Phase 2.5 base `516e169c5`)

| Model | Workload | `516e169c5` (t/s) | `fast` (t/s) | Delta | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| `gemma-4-12b-it-qat-q4_0` | `pp512 / pp2048 / pp4096` | `2474.0 / 2315.5 / 2160.4` | **`2700.0 / 2617.6 / 2597.7`** | **+9.1% / +13.0% / +20.2%** | `pp4096` at `3d5f542a0` (`tg128` flat `-0.05%`; NLL `-0.015259` on high-PPL raw wikitext-2 `774.9 -> 763.2`, improved on 20/20 chunks) |
| `Qwen_Qwen3-8B-Q4_0` | `pp512 / pp2048 / pp4096` | `3890.3 / 3690.6 / 3376.7` | **`4351.4 / 4197.2 / 4046.5`** | **+11.9% / +13.7% / +19.8%** | `7f277490d` (`tg128` flat, NLL `-0.000201`) |
| `gemma-4-26B-A4B-it-MXFP4_MOE` | `pp512 / pp2048 / tg128` | `3858.4 / 3806.1 / 61.66` | **`3850.1 / 3834.3 / 61.60`** | `-0.21% /` **`+0.74%`** `/ -0.10%` | `b2cb5b3ce` (NLL `+0.000000`, `GGML_SCHED_DEBUG_REALLOC=2` 0 reallocs; cleared `-1.04%` dip) |
| `gemma-4-E2B-it-Q4_K_M` | NLL (20 chunks, `ub=512`) | `144.2282` PPL | `144.2282` PPL | `+0.000000` NLL | `7f277490d` (exact match, 4th GB10 A NLL check) |
| `Kokoro` TTS | 4 prompts | baseline | **1.181x** | **+18.1% avg** | Up to **+25.7%** (`garden`), 4/4 byte-exact WAV hashes (`955a2472d`) |

### GB10 B (`spark-b`, `sm_121a`, quiet `--gpu` 2-block ABBA at `3d5f542a0` vs `516e169c5`)

| Model | Workload | `516e169c5` (t/s) | `3d5f542a0` (t/s) | Delta | NLL delta (10 chunks) |
| --- | --- | ---: | ---: | ---: | ---: |
| `Qwen3.8-Flash-Next-UD-IQ3_XXS` | `pp4096 (ub=4096)` | `1771.17` | **`1866.16`** | **+5.36%** | `+0.000000` (10/10 exact) |
| `Qwen3.8-Flash-Next-UD-IQ3_XXS` | `tg64 C1 / C4 (ub=512)` | `35.45 / 98.11` | **`36.08 / 99.96`** | **+1.79% / +1.89%** | |
| `Qwen4-35B-A3B-UD-Q4_K_XL` | `pp4096 (ub=4096)` | `3491.46` | **`3690.77`** | **+5.71%** | `+0.000000` (10/10 exact) |
| `Qwen4-35B-A3B-UD-Q4_K_XL` | `tg64 C1 / C4 (ub=512)` | `60.54 / 166.57` | **`62.12 / 169.64`** | **+2.62% / +1.84%** | |

### RTX 3080 Ti (`sm_86`, 2-block ABBA vs upstream `master` `a10292098` & NLL sweep)

| Model | Workload | `master` (t/s) | `fast` (t/s) | Delta | NLL delta (20 chunks, `f1e21933a`) |
| --- | --- | ---: | ---: | ---: | ---: |
| `gemma-4-E2B-it-Q4_K_M` | `pp512 / pp1024 / pp2048 / pp4096` | `27709 / 30421 / 31477 / 31079` | **`28569 / 32065 / 34416 / 34237`** | **+3.1% / +5.4% / +9.3% / +10.2%** | `+0.000263` (speed at `266acda4c`, `GGML_SCHED_DEBUG_REALLOC=2` 0 reallocs) |
| `gemma-4-E2B-it-Q4_K_M` | `tg128 C1 / C4` (`llama-server` vs `b0878493e`) | `263.3 / 671.8` (`246.9 / 572.1`) | **`285.6 / 829.1`** (**`264.3 / 588.6`**) | **+8.5% / +23.4%** (**+7.1% / +2.9%**) | |
| `gemma-4-26B-A4B-it-UD-IQ2_M` | `pp2048 / tg128 C1 / C4` | `5653.1 / 170.4 / 388.1` | **`5951.8 / 174.4 / 402.3`** | **+5.3% / +2.4% / +3.7%** | (speed at `e63602158`) |
| `llama31-8b-nvfp4` | `pp2048 / tg128` | `4394.1 / 132.7` | **`4790.4 / 136.7`** | **+9.0% / +3.0%** | `-0.000030` (speed at `e63602158`) |
| `Inkling-2-Mini-GSQ-RCO-IQ3_S` | `pp1024 / tg64` | `2541.8 / 107.6` | **`2616.2 / 108.8`** | **+2.9% / +1.1%** | `-0.000295` (speed at `e63602158`) |
| `Nemotron-Nano-9B-v2-Q4_K_M` | `pp2048 / tg64` | `4217.8 / 113.4` | **`4291.5 / 115.0`** | **+1.7% / +1.4%** | `+0.000354` (speed at `266acda4c`) |
| `LFM2.5-8B-A1B-Q4_K_M` | `pp1024 / tg64` | `15758.0 / 445.3` | **`15908.0 / 477.4`** | **+1.0% / +7.2%** | `-0.000251` (speed at `e63602158`) |
| `Qwen_Qwen3-8B-Q4_0` | `pp4096 / tg64` (`akvgroup` `q8_0` KV) | `5443.8 / 136.6` | **`5475.7 / 136.5`** | **+0.6% / -0.1%** | `+0.000413` (speed at `e63602158`) |

### RTX 4080 SUPER (`wsl`, `sm_89`, per-slice 2-3 block ABBA vs slice parent)

| Model | Workload | Delta | Notes |
| --- | --- | ---: | --- |
| `Inkling-2-Mini-GSQ-RCO-IQ3_S` | `pp1024 / pp4096 / pp8192` | **+3.95% / +3.30% / +2.64%** | `inkgate + inkbias` (`cap2k` vs `ee0699691`), NLL `-0.000649` |
| `Inkling-2-Mini-GSQ-RCO-IQ3_S` | `tg C2 / C4` | **+1.37% / +1.80%** | `vrouted` vs `c2d4a35f4` |
| `gemma-4-E2B-it-Q4_K_M` | `tg C1` (`depth=4096`) | **+2.33%** | `v4k` vs `ee0699691` |
| `Qwen_Qwen3-8B-Q4_0` | `FLASH_ATTN_EXT` `gqa=4/8` | **-23.0% to -34.5% latency** | `fa2-gqa` (`0fed7bd50` vs `f1e21933a`) |
