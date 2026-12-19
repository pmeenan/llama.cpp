# Performance Optimizations in (fast)llama.cpp

I've been porting the performance work from my experimental (personal) inference engine ([llmp](https://github.com/pmeenan/llmp)) into PR's for llama.cpp but the process for landing all of the separate optimizations is going to take....a LONG while (at least if the first PR is representative). This is a fork that holds a collection of all of the optimizations already landed (on the `fast` branch specifically).

Every optimization here had to earn its keep in paired A/B benchmarks against upstream `master` (`a10292098`, b13278) and pass a strict perplexity/NLL quality gate (`<= +0.001` nats/token, or byte-exact where lossless). If a kernel didn't actually speed up real models on real hardware - or if it regressed another card - it got gated by device capability or dropped entirely. That means it should be a "pure win" for performance with no tradeoff in quality (we actually fixed a few calculation errors in the original kernels so some of the models will have improved quality).

It should work as a drop-in replacement with all of the optimizations enabled by default. A good chunk of them are specific to Nvidia hardware (and the DGX Spark in particular) but some of them span architectures.

## The Big Picture

Most of the gains come from four areas: custom CUDA matrix-multiply and MoE kernels, smarter FlashAttention and quantized KV cache handling, server-side prompt caching and async scheduling, and speculative decoding (which works on CPU too, not just NVIDIA GPUs).

Here's the headline view across a mix of MoE and dense models:

![(fast)llama.cpp headline prefill, reply, and multi-turn speedups vs upstream llama.cpp](./images/headline-wins.png "Real-world speedups on popular MoE and dense models against upstream llama.cpp (b13278)")

Here's the full breakdown for single-request workloads against upstream `master` (with speculative drafting turned OFF, so this is pure execution speed):

| Model & Quant | Hardware | Prompt / Output | Prefill vs Upstream | Total Reply Speedup | Notes |
| --- | --- | --- | ---: | ---: | --- |
| **GLM 4.7 Flash** (`MXFP4_MOE`) | GB10 (DGX Spark) | 4096 / 33 | **+85.2%** | **+57.4%** (2,319 -> 1,473 ms) | Native MXFP4 + expanded MLA + FA2 |
| **Gemma 4 26B-A4B** (`MXFP4_MOE`) | GB10 (DGX Spark) | 4096 / 17 | **+71.7%** | **+56.8%** (1,693 -> 1,080 ms) | Native MXFP4 + grouped experts + GEGLU pack |
| **Qwen4 35B-A3B** (`Q8_0`) | GB10 (DGX Spark) | 4096 / 33 | **+70.5%** | **+45.2%** (2,340 -> 1,611 ms) | Async Q8_0 + fused HC/GDN + MoE overlap |
| **Gemma 4 31B** (`Q8_0`) | GB10 (DGX Spark) | 4096 / 17 | **+55.5%** | **+36.3%** (8,461 -> 6,208 ms) | Async Q8_0 MMA + range attention |
| **Qwen3.8 Flash Next** (`IQ3_XXS`) | GB10 (DGX Spark) | 4096 / 33 | **+44.2%** (+5.4% in P2.5) | **+33.3%** (4,316 -> 3,239 ms) | Paired low-bit experts + histogram routing |
| **DeepSeek V4 Flash** (`IQ2_XXS`) | GB10 (DGX Spark) | 8192 / 17 | **+34.7%** | **+32.2%** (17,814 -> 13,479 ms) | Paired IQ2/Q2_K + sparse D512 + Sinkhorn |
| **Gemma 4 12B QAT** (`Q4_0`) | GB10 (DGX Spark) | 4096 / - | **+20.2%** (vs P2.5 base) | - | IGPU async INT8 MMA for Q4_0 |
| **Gemma 4 E2B** (`Q4_K_M`) | RTX 3080 Ti | 4096 / 128 | **+10.2%** | **+8.5% C1 / +23.4% C4** decode | Warp K-quant decode + final-layer skip + relay |
| **Llama 3.1 8B** (`NVFP4`) | RTX 3080 Ti | 2048 / 128 | **+9.0%** | **+3.0% C1 / +19.1% C4** (1024 ctx) decode | Vectorized NVFP4 loads + folded scales |
| **Gemma 4 31B** (`IQ2_XXS`) | RTX 3080 Ti | 4096 / 129 | **+7.9%** | **+1.6%** (plain) / **2.18x** (multi-turn) | Fits 31B on 12 GB + async checkpoints |
| **Gemma 4 26B-A4B** (`IQ2_M`) | RTX 3080 Ti | 4096 / 129 | **+5.3% to +9.5%** | **+2.4% C1 / +3.7% C4** decode | Async checkpoints + graph cache + MoE decode |
| **TriLM 1.1B** (`TQ1_0`) | RTX 3080 Ti / GB10 | 1024 / 64 | **88x - 113x** | **11x - 26x** decode | Moved ternary matmuls from CPU to CUDA |

And with the Phase 2 cache and speculative decoding features (which run on BOTH CUDA and CPU and are enabled by default), the numbers jump again on multi-turn chat, coding, and concurrent traffic:

| Feature & Model | Hardware | Workload | Speedup vs Upstream |
| --- | --- | --- | ---: |
| **History Drafting** (on by default) - Qwen4 35B (`Q8_0`) | GB10 | Multi-turn / editing (lossless) | **2.57x** (36.4 -> 93.6 tok/s) |
| **History Drafting** - Qwen3.8 Flash Next (`IQ3_XXS`) | GB10 | Multi-turn / editing (lossless) | **2.17x** (22.2 -> 48.3 tok/s) |
| **History Drafting** - DeepSeek V4 Flash (`IQ2_XXS`) | GB10 | Multi-turn / editing (lossless) | **2.34x** (12.8 -> 30.0 tok/s) |
| **History Drafting** - Gemma 4 31B (`IQ2_XXS`) | RTX 3080 Ti | Multi-turn / editing (lossless) | **2.18x** (26.0 -> 56.7 tok/s) |
| **History Drafting** - Gemma 4 31B (`Q4_K_XL`) | GB10 | Multi-turn / editing (lossless) | **4.18x** (8.1 -> 33.7 tok/s) |
| **History Drafting** - Gemma 4 26B (`MXFP4`) | GB10 | Multi-turn / editing (lossless) | **2.77x** (39.3 -> 108.8 tok/s) |
| **History Drafting** - Gemma 4 E2B (`Q4_K_M`) | RTX 3080 Ti | Multi-turn / editing (lossless) | **2.81x** (197 -> 555 tok/s) |
| **Concurrent Shared Prefix** (4 requests) - Qwen4 35B (`Q8_0`) | GB10 | Shared system/doc prefix | **2.27x** overall (**8.95x** on shared branch) |
| **Concurrent Shared Prefix** (4 requests) - Gemma 4 26B (`MXFP4`) | GB10 | Shared system/doc prefix | **1.99x** overall (**7.60x** on shared branch) |
| **Concurrent Shared Prefix** (2 requests) - Gemma 4 E2B (`Q4_K_M`) | CPU (`--device none`) | Shared system/doc prefix | **8.73x** on shared branch |
| **Adaptive DFlash2 + History Hybrid** - Qwen3.8 27B (`DFlash2`) | GB10 | Multi-turn + general | **1.82x** (24.0 -> 43.7 tok/s) |

All of the raw paired measurements, confidence intervals, and NLL checks live in [throughput.md](throughput.md), [wins.md](wins.md), and [port-ledger.md](port-ledger.md) if you want to check the receipts.

## Kernel Optimizations

This is where the bulk of the raw prefill speedup comes from, especially on NVIDIA GB10 (DGX Spark) and on heavily quantized MoE models. Almost everything here is CUDA-only for now and gated by queried hardware capabilities (never by GPU marketing name).

### Async INT8 MMA Kernels and Fused GLU Packing

Upstream's generic `MMQ` kernels do a great job across a huge matrix of types, but on newer NVIDIA GPUs (especially integrated Blackwell like GB10 with its memory bandwidth profile) you leave a lot of prefill speed on the table without `cp.async` pipelining and activation reuse. Here's how fusing gate/up projections with direct `Q8_1` packing cuts out those extra VRAM round-trips:

![Fused Gate/Up and direct Q8_1 packing vs 4 separate VRAM round-trips](./images/kernel-fused-glu.png "Skipping intermediate VRAM trips by fusing Gate/Up, GEGLU, and Q8_1 packing in registers and shared memory")

* **Dense and routed async INT8 MMA (`Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q4_0`/`Q4_1`)**: Multi-stage `cp.async` pipelines with L2-friendly grouped tile ordering. The `Q4_0`/`Q4_1`, routed `Q4_K`, and `Q5_K`/`Q6_K` async paths are gated to integrated GPUs (GB10) because they actually regressed on discrete RTX 3080 Ti due to shared-memory occupancy limits (1 block/SM).
  * **Impact**: **+20.2%** prefill on `Q4_0` models (Gemma 4 12B QAT and Qwen3-8B on GB10), and a major chunk of the **+55% to +70%** prefill gains on Gemma 4 31B and Qwen4 35B `Q8_0`.
  * **Applies to**: GB10 (all types above), RTX Ampere+ (`Q8_0` and dense `Q6_K` fallback).
* **Direct GLU-to-Q8_1 packing and shared activation packs**: For dense and routed FFN blocks, the fused gate/up projection computes SiLU/GEGLU and packs the result directly into `Q8_1` for the down projection instead of writing F32 to global memory and running a separate quantize pass. Sibling dense projections also share a single `Q8_1` activation conversion via scratch memory.
  * **Impact**: **+6% to +8%** prefill on dense Qwen3 and Gemma models, plus fewer kernel launches per layer.
  * **Applies to**: Dense and MoE transformer models on CUDA (Ampere+).
* **Low-bit paired MoE experts (`IQ2_XXS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `Q2_K` down)**: Interleaves gate and up rows in a single MMQ tile, packs SwiGLU directly into `Q8_1` for private `IQ4_NL` down projections, and adds a specialized routed `Q2_K` down kernel (adapted from Entrpi/ds4).
  * **Impact**: Major driver of the **+35% to +44%** prefill gains on DeepSeek V4 Flash (`IQ2_XXS`) and Qwen3.8 Flash Next (`IQ3_XXS`) on GB10, and **+5% to +10%** on near-capacity IQ2/IQ3 models on 12 GB / 16 GB RTX cards.
  * **Applies to**: Low-bit IQ MoE checkpoints on CUDA (Ampere+).

### Native MXFP4 and NVFP4 Paths

* **Native MXFP4 MoE tiles with merged GEGLU**: Gathers broadcast or per-slot activations directly into native MXFP4 tensor-core products, fuses GEGLU, and reuses the expert routing map for the down projection.
  * **Impact**: Combined with expert column grouping and scale lookup, pushed Gemma 4 26B `MXFP4_MOE` prefill up **+71.7%** on GB10.
  * **Applies to**: `MXFP4_MOE` models (Gemma 4 26B, GLM 4.7 Flash, GPT-OSS) on Blackwell (GB10 / SM120+).
* **NVFP4 register scale conversion, scale folding, and vectorized tile loads**: On Ampere and Ada GPUs that don't have native FP8 hardware conversion, unpacking E4M3 scales in registers and folding the scalar output scale into the MMVQ store removes hundreds of tiny scaling kernel launches per token (224 launches removed per step on Llama 3.1 8B). On prefill, vectorized `float4`/`int4` shared-memory tile loads sped up the INT8 MMA path, and Blackwell gets a native grouped NVFP4 MoE kernel (without needing CUTLASS).
  * **Impact**: **+9.0%** prefill and **+3.0% C1 / +19.1% C4** decode on Llama 3.1 8B NVFP4 on RTX 3080 Ti (and up to **+57%** C4 decode on Qwen3.5 4B NVFP4).
  * **Applies to**: `NVFP4` models on RTX Ampere/Ada and Blackwell.

### MoE Routing, Column Grouping and Dual-Stream Overlap

* **Expert column grouping (`0016`)**: Reorders routed expert tiles into whole-tile waves when batch size is large enough (`J >= 64`) so L2 cache hits go way up.
  * **Impact**: **+12%** prefill on Gemma 4 26B at microbatch 4096 on GB10 (automatically stays off at smaller microbatches where it doesn't help).
  * **Applies to**: MoE models during prefill on CUDA.
* **Histogram-based MoE routing (`mm_ids_helper_hist`)**: Replaces an `O(n_experts * n_tokens * top_k)` global memory scan with a single-block 512-thread shared-memory histogram, prefix scan, and scatter (`O(n_tokens * top_k)`).
  * **Impact**: **7.0x** faster routing op (`588 -> 84 us`), translating to **+4.5%** `pp4096` and **+10.2%** batched `pp512 x C4` on Qwen3.8 Flash Next (and **+0.8%** on Qwen4 35B).
  * **Applies to**: Large-expert-count MoE models (16 to 2,048 experts) on CUDA.
* **Dual-stream shared + routed MoE overlap**: Many modern MoE architectures (Qwen4, Qwen3.8) run a dense shared expert alongside the routed experts. Inside CUDA graphs, the fork now detects independent shared and routed branches and runs them concurrently on two streams during decode.
  * **Impact**: **+2.3% to +3.5%** C1 decode and **+1.6% to +1.9%** C4 decode on Qwen3.8 Flash Next and Qwen4 35B on GB10 (achieving ~91% real overlap across 47 of 48 layers).
  * **Applies to**: Hybrid shared+routed MoE models with CUDA graphs enabled.

### Decode Vector Products and Native Ternary (`TQ1_0` / `TQ2_0`)

* **PDL constant-weight prefetch in MMVQ**: Uses Hopper/Blackwell Programmatic Dependent Launch (PDL) to prefetch immutable weight blocks before the dependent kernel barrier and signal completion early.
  * **Impact**: **+6.0% C1 / +10.7% C2** decode on Gemma 4 E2B on GB10. Automatically falls back on pre-Hopper GPUs.
  * **Applies to**: Dense models on Hopper and Blackwell GPUs.
* **Discrete-GPU independent-warp K-quant decode + hoisted multi-token MoE decode**: For small batches (`n = 1..3`) on discrete RTX cards, independent-warp `Q4_K`/`Q5_K`/`Q6_K` dense decode (with fused GLU) improves occupancy without touching `n = 4` (which stays on Ampere INT8 MMA). For routed MoE decode (`n = 2..4`), hoisting weight decoding across tokens (`mmvq_moe_dot_multi`) unpacks each weight block once across activations for 16 quant types.
  * **Impact**: **+2.3% to +5.6%** C1/C2 decode on Gemma 4 E2B (RTX 3080 Ti / 4080 SUPER) and **+1.4% to +1.8%** C2/C4 decode on Inkling-2-Mini `IQ3_S`.
  * **Applies to**: Discrete RTX GPUs (`v4k`) and all CUDA GPUs (`vrouted`).
* **On-device dense ternary (`TQ1_0` / `TQ2_0`)**: Upstream evaluated ternary matrices on the CPU. Moving them to CUDA with direct packed-weight decode for short inputs and on-device conversion for cuBLAS prefill changes them from unusable to fast:

![On-device CUDA TQ1_0 and TQ2_0 ternary execution vs upstream CPU fallback](./images/ternary-cuda.png "Keeping 1.58-bit ternary weights in VRAM instead of bouncing 168 matrices through the CPU")

  * **Impact**: **88x - 113x** faster prefill and **11x - 26x** faster decode on TriLM 1.1B (`TQ1_0`) across GB10 and RTX 3080 Ti.
  * **Applies to**: Ternary `TQ1_0` and `TQ2_0` models on CUDA.

### Architecture-Specific Fusions (The Rest of the Kernel Stack)

A bunch of newer model families have bespoke non-standard blocks that burn launch overhead if you execute them op-by-op. We fused the heaviest ones:

* **Gated DeltaNet 16-token fused prefill** (Qwen3.5, Qwen4, Clef): Fuses convolution, gates, 16-token chunked recurrence, and output norm into one MMA kernel. **+21.7%** prefill on Qwen3.5-4B on GB10, **+5.5%** on RTX 3080 Ti, **+8.7%** on RTX 4080 SUPER.
* **Hyperconnection (HC) and Sinkhorn fusions** (Qwen4, Qwen3.8, DeepSeek V4): Fuses 4-stream HC fold, post-norm, and Sinkhorn corridor ops, carrying private intermediate residuals in BF16 where safe. Also adds a parallel post-norm fusion for Gemma 4.
* **Mamba-2, LFM2, and Inkling 2**: Vectorized `d_state=128` Mamba-2 scan and tiled conv-state prefill (**+2.9% to +5.5%** prefill on Nemotron-Nano-9B-v2), fused 3-tap gated short-conv for LFM2 (**+1.6% to +7.2%** decode on LFM2.5-8B-A1B), and a tiled 64x64 loop-control gate + factored relative-position FlashAttention for Inkling 2 (**+2.6% to +4.0%** prefill on RTX 4080 SUPER).
* **Direct F16->F32 cuBLAS output**: Avoids extra conversion passes on devices where FP32 accumulation runs at full rate (`prefer_fp32_acc`: GB10 and Ampere+ workstation RTX/Quadro cards, explicitly excluding consumer GeForce cards where F32-acc runs at half rate).

## Attention and KV Cache Optimizations

Attention and KV cache traffic dominate long-context prompts and multi-user decode. These changes cut wasted work on masked tiles, fix quantization accuracy, and shrink KV write overhead:

![Skipping masked attention tiles and warps vs upstream scanning masked tiles](./images/attention-skip-masked.png "Skipping fully masked sliding-window and causal attention tiles instead of scoring and discarding them")

* **Native FlashAttention-2 prefill, range-trimmed stream-K, and smart GQA routing**: Adds native MMA FlashAttention-2 prefill and a range-trimmed stream-K path that skips fully masked K/V blocks on causal and packed batches. On discrete RTX GPUs, we also route power-of-2 GQA (`gqa = 2, 4, 8, 16`) back to ggml's GQA-grouped MMA kernel (which has 0% padding waste) instead of ungrouped FA2.
  * **Impact**: Cuts `FLASH_ATTN_EXT` latency by **23% to 35%** on RTX 3080 Ti / 4080 SUPER for power-of-2 GQA (**+1.9% to +2.8%** full-model prefill on Qwen3-8B and Gemma 4 E2B), and pairs with expanded MLA to drive the **+85%** prefill gain on GLM 4.7 Flash on GB10.
  * **Applies to**: All FlashAttention models on CUDA (Ampere+).
* **Vector attention masked-key skipping and mask reuse**: On sliding-window and causal decode, the vector FlashAttention kernel now skips entire fully-masked warps and reuses the lane mask from the warp vote instead of re-reading it.
  * **Impact**: **+8.8%** (GB10) and **+11.1%** (RTX 3080 Ti) single-request decode on Gemma 4 E2B (`Q8_0` KV, 8192 context), scaling up to **+23.6% / +31.6%** at C4 concurrency. Even on fully-visible attention, mask reuse adds ~5-7% at 16K context.
  * **Applies to**: All models using quantized KV or vector FlashAttention on CUDA, biggest wins on sliding-window models (Gemma 4, etc.).
* **F32 queries for `Q4_0` vector attention**: Keeps queries in F32 and unpacks adjacent `Q4_0` K/V bytes in registers instead of the biased integer offset path.
  * **Impact**: Both faster (**+1.6%** GB10, **+4.2% C1 / +12.7% C4** RTX 3080 Ti on Qwen3 `Q4_0` KV) AND dramatically more accurate (relative RMS error dropped from `0.0131` down to `3e-7`).
  * **Applies to**: Any model running with `Q4_0` KV cache on CUDA.
* **Expanded MLA prefill and split-KV MLA decode**: Reconstructs prompt K/V from the F16 latent cache for DeepSeek2 / GLM 4.7 Flash prefill (keeping early MXFP4 layers absorbed for numerical stability and using lossless BF16 for `wk_b`), while splitting the latent cache across thread blocks during decode.
  * **Impact**: Closed the prefill gap on GLM 4.7 Flash (**+85.2%** combined prefill on GB10) and improved single-request MLA decode.
  * **Applies to**: DeepSeek2 and GLM 4.7 Flash MLA architectures on CUDA.
* **Register-K Lightning Indexer and wide sparse D512 attention**: Keeps Q resident and 16 F16 keys per warp in registers for DeepSeek V4's Lightning Indexer, and processes 8 D512 queries per sparse attention tile.
  * **Impact**: **2.8x to 3.3x** faster Lightning Indexer op on GB10.
  * **Applies to**: DeepSeek V4 Flash on CUDA (Turing+).
* **One-warp quantized KV writes and fused RoPE + QK-norm + KV store**: Quantizes `Q8_0` and `Q4_0` KV blocks with one warp per block and fuses `ROPE + VIEW + SET_ROWS` (and 5-op `RMS_NORM + MUL + ROPE + VIEW + SET_ROWS` for QK-norm models) directly into the quantized KV store, covering NORMAL, NEOX, MROPE, IMROPE, and YaRN.
  * **Impact**: **4.7x to 6.5x** faster `SET_ROWS` store op (**+2.5% to +3.7%** full-model prefill on Qwen3 with `Q8_0` KV) while matching serial output bytes.
  * **Applies to**: Models using `Q8_0` or `Q4_0` KV caches on CUDA.

## Cache and Server Scheduling Optimizations

A surprising amount of wall-clock latency in `llama-server` has nothing to do with GPU math - it's synchronous host copies, redundant prefill work, allocator churn, and the CPU waiting around between decode steps. Most of these wins apply to **every backend**, including CPU.

Here's how overlapping checkpoint copies and host-GPU decode relay clears the blocking stalls out of the critical path:

![Before and after timeline of async checkpoint staging and host-GPU decode relay](./images/async-scheduling.png "Overlapping checkpoint copies and CPU detokenization with active GPU execution")

* **Concurrent shared-prefix reuse and non-destructive prompt cache**: Upstream's prompt cache would destructively pop entries on load, and if 4 requests arrived at once with the same system prompt or document, only 1 of them reused the prefix while the other 3 re-prefilled from scratch. The fork makes cache loads non-destructive (clone + LRU), retains branch points, gates cold checkpoints properly, and adds three-path concurrent prefix sharing (warm-slot divergence save, busy-peer snapshot, and cold leader/follower waiting with cancellation promotion).
  * **Impact**: Concurrent prefix reuse jumped from **1/4 to 4/4** across the board. Total throughput at C4 improved **1.5x to 2.3x** across GB10 and RTX, with the concurrent shared-branch phase speeding up **4.3x to 9.0x** on GPU and **8.7x** on CPU (`--device none`).
  * **Applies to**: `llama-server` on ALL backends (CUDA, CPU, Metal, Vulkan, etc.).
* **Async pinned-slab prompt checkpoint staging**: Instead of stalling the response while copying large recurrent/KV checkpoints to host RAM, `llama-server` captures checkpoints into reusable pinned host slabs (up to 2 GiB) and copies them into ordinary checkpoint storage in the background during token generation.
  * **Impact**: Cut reply latency by **100 to 545 ms** per request on large near-capacity RTX 3080 Ti and 4080 SUPER models (Gemma 4 26B/31B IQ2/IQ3).
  * **Applies to**: `llama-server` with prompt caching on CUDA.
* **Async host-GPU steady-state decode relay**: In steady-state generation, `llama-server` now submits step `t+1` to the GPU asynchronously before doing step `t`'s detokenization and SSE streaming on the CPU, skipping the per-step queue futex round-trip on relayed steps.
  * **Impact**: Cut the dead gap between GPU steps from `266 us` down to `170 us` (within `3.5 us` of raw `llama-bench`), giving a clean **+1.6% to +1.9%** decode speedup across 8/8 tested server configs with zero CUDA types in server code.
  * **Applies to**: `llama-server` on GPU-offloaded backends.
* **Final-layer state-only skip on zero-output prompt chunks**: When prefilling a long prompt across multiple microbatches, intermediate chunks produce zero logits - nobody is going to read the final layer's attention, FFN, or LM head output. For Gemma 4 (including trailing KV-shared layers), Qwen3.5, Qwen4, DeepSeek2, and DeepSeek4, those intermediate chunks now only compute the state writes they actually need.
  * **Impact**: **+1.4% to +7.1%** prefill speedup (e.g., **+7.1%** on Gemma 4 E2B, **+5.1%** on DeepSeek V4, **+2.7%** on GLM) with exact greedy output parity.
  * **Applies to**: Multi-chunk prefill on ALL backends.
* **4-slot LRU graph allocation cache and CUDA graph shape keys**: Generalizes `ggml_gallocr` to cache up to 4 allocation plans (active + 3 alt slots) and tags CUDA graph keys for single-row vs multi-row shapes (re-instantiating when kernel signatures change instead of hitting a slow `cudaGraphExecUpdate` carveout).
  * **Impact**: **Zero** compute buffer reallocations (`GGML_SCHED_DEBUG_REALLOC=2`) across mixed prefill/decode/verify shapes, and recovered **+5.3%** RTX 3080 Ti decode speed on Gemma 4 26B `IQ2_M` right after a short checkpoint tail.
  * **Applies to**: Allocation cache on ALL backends, graph key fix on CUDA.

## Speculative Decoding and Grammar Sampling

This is the single biggest decode multiplier for interactive coding, editing, and multi-turn chat, and again it's host-side so **every backend** gets it. Here's how the shared history ring, optional learned drafters, and runtime auto-tuning fit together:

![Smart speculative drafting pipeline combining history n-gram ring, learned drafter, and runtime auto-width dial](./images/history-speculation.png "Combining the default-on history n-gram ring with learned drafters and a runtime cost gate / width dial")

* **History and cross-request n-gram speculator (on by default)**: Indexes per-slot token history (4-to-8-gram hash chains with backward extension up to 32 tokens and unanimous-continuation consensus) plus a bounded cross-request ring (`--spec-cross-history-size`, 44 MiB default, set to `0` to disable cross-request sharing). Because every drafted token is verified by the target model, greedy output is lossless. Pass `--spec-type none` if you ever want to disable it.
  * **Impact**: **2.2x to 4.2x** faster than plain decoding on multi-turn/editing workloads across GB10 and RTX (**+21% to +37%** faster than upstream's `ngram-cache`), and **2.15x** decode (**1.35x** wall) on CPU (`--device none`).
  * **Applies to**: ALL models and ALL backends.
* **Adaptive drafter width and concurrency speed policy**: Dynamically tunes how many draft tokens to propose per wave based on observed acceptance profiles and active batch concurrency, and raises the default `n_max` ceiling to 7 for parallel block drafters (`DFlash`, `DFlash2`, `DSpark`, `LiliCorr`) while keeping autoregressive drafters at 3.
  * **Impact**: **+34.3%** on Qwen3.8 27B DFlash2 C1 (**+16.6%** at C4), and **+8.0% to +11.3%** on Gemma 4 26B MTP (greedy and sampled) on GB10.
  * **Applies to**: Models with MTP, DFlash/DFlash2, DSpark, or auxiliary drafters on ALL backends.
* **Cost-gated drafter + history arbitration and suffix chaining**: Lets you combine a learned drafter with `history` (`--spec-type draft-mtp,history` or `draft-dflash2,history`). A cost model decides when a strong history match should preempt the learned drafter, and chains history suffixes onto the end of learned drafts.
  * **Impact**: **+44% to +53%** over the learned drafter alone on repetitive/editing workloads (Gemma 4 26B MTP jumped from 76.7 to 116.0 tok/s, RTX Gemma 4 E2B from 377 to 577 tok/s) while staying near parity on fresh prompts.
  * **Applies to**: Models with learned drafters on ALL backends.
* **GPU backend sampling fast path for grammars and tool calls (auto-enabled on GPU)**: Previously, attaching a JSON schema or tool-call grammar forced `llama-server` to disable `--backend-sampling` and pull full vocab logits back to the CPU on every step. The fork adds per-sequence raw-logits readback (keeping CUDA graphs intact) and validates the GPU's greedy argmax against the active grammar in O(1), only falling back to the CPU grammar sampler when a token actually gets rejected. Backend sampling is now enabled automatically whenever the output device is a GPU (and turns off cleanly on CPU-only or tensor-split runs, or with `--no-backend-sampling`).
  * **Impact**: **+5.0% to +9.9%** faster decode on tool-calling (`grammar_lazy`) and JSON schema workloads across RTX 3080 Ti and GB10.
  * **Applies to**: `llama-server` with tools/grammars on GPU backends (and safe automatic fallback on CPU).

## Embeddings, Audio and Speech

Not everything is text generation - a few targeted fixes gave big wins on encoders and TTS too:

![Embeddings, Kokoro TTS, and Gemma 4 Audio speedups with byte-exact output](./images/media-speech-wins.png "Speedups across EmbeddingGemma 2, Kokoro TTS, and Gemma 4 Audio with byte-exact output")

* **Range-filled encoder masks and stream-K masked-tile skipping**: Replaces O(N^2) host token-pair mask checks with contiguous visible-range fills for no-cache encoders and skips masked K/V blocks on the GPU.
  * **Impact**: **+27.2%** (GB10) and **+53.7%** (RTX 3080 Ti) on packed EmbeddingGemma 2 BF16 documents (byte-exact output).
  * **Applies to**: Bidirectional/no-cache embedding encoders (host mask change helps ALL backends, stream-K skip on CUDA).
* **Polyphase implicit-GEMM `conv_transpose_1d`**: Replaces stock transposed 1D convolutions with a tiled 64x128 implicit-GEMM CUDA kernel.
  * **Impact**: **+18.1%** average end-to-end speedup on Kokoro TTS on GB10 (up to **+25.7%** on longer utterances), with byte-exact WAV hashes.
  * **Applies to**: Speech/vocoder models using `CONV_TRANSPOSE_1D` (Kokoro, etc.) on CUDA.
* **Gemma 4 audio relative windows and vectorized casts**: Reads overlapping audio windows via views instead of copying (removing 96 CUDA launches and 36 device copies per audio segment for **+4.0% to +4.4%** faster encoding) and vectorizes `F32 <-> F16/BF16` casts (`float4 <-> half2/bfloat162`) used heavily in vision/audio projectors.
  * **Applies to**: Gemma 4 audio/vision projectors and multimodal encoders on CUDA.

## What's Next?

CUDA coverage (Phases 1 and 2.5) and the portable cache/speculation stack (Phase 2) are in place. Next up is Phase 3 - bringing the kernel-level wins that make sense to other backends (Metal, WebGPU, etc.) - alongside continuing to peel off clean, self-contained PRs to upstream into `ggml-org/llama.cpp`.

If you try the `fast` branch and hit a regression, a broken model, or a weird edge case on your hardware, please file an issue!
