# CUDA graph reuse and concurrent decode

Keep llama.cpp's graph submission, cache keys and batch limits. Separating the graphs used for prompt and decode avoided recapture on repeated requests. That saved too little time to justify another copy of the graph metadata. The traces also show that concurrent requests already share products, but several projections in the same layer still pack the same input separately.

These are phase 1 experiments. The [measurement setup](measurements.md) pins Qwen3-1.7B Q8_0 (Q), Gemma 4 E2B IT Q4_K_M (G) and Qwen4-35B-A3B Q8_0 (W). Use F16 KV, FlashAttention and batch / microbatch 2048 / 512 unless specified. RTX means the RTX 3080 Ti. The llmp reference was `02315a7c5`. Source paths for llmp below are relative to its `src/` at `c80403980`. No llmp code was copied.

## Launches

llmp submits work directly under a request lease, keys reusable plans by shape and can prewarm decode widths one through four. See `engine/paged_node_requests.cc`, `execution/step_shape.h`, `engine/step_runs.cc` and `runtime/llm_execution.cc`.

Use the [Nsight Systems captures](measurements.md#attribution) of unmodified llama.cpp `a10292098` at 4096 prompt tokens. Match the thread ID of each CUDA graph launch to the enclosing model call. In eight warmed Q and G requests with 33 outputs, all 640 launches including prefill ran on that thread. Each request had one eager decode step, one step capturing the two or three graph chunks, and 30 replay steps. The matching llmp requests issued 32 graph launches each and their one-output controls issued none.

| GPU | Model | Chunks per replay | Replay ms | Launch to first kernel us | Between chunks us | Sync to next call us |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| GB10 | Q | 2 | 10.417 | 87.7 | 2.34 | 229.7 |
| GB10 | G | 3 | 8.983 | 115.8 | 4.82 | 380.8 |
| GB10 | W | 11 | 19.853 | 91.7 | 24.43 | 333.1 |
| RTX | Q | 2 | 4.049 | 201.4 | 2.26 | 407.4 |
| RTX | G | 3 | 4.446 | 249.7 | 4.29 | 590.3 |

Average the medians of two warmed requests per row. W used 17 outputs. Replay spans entry to the model call through the next synchronization. It includes launch latency and gaps between chunks. Sum only positive gaps between the last kernel of one chunk and the first of the next. The time after synchronization includes sampling and server work. Use untraced runs for throughput.

In all five cells the next launch returned at least 759 us before the preceding chunk finished on the GPU. There is little idle time to recover by increasing the default 512 nodes per chunk.

## Reusing decode graphs across prompts

The CUDA cache uses the first graph node as a key. In `src/llama-context.cpp`, the existing two arenas separate batches with and without outputs. Try two alternatives on `f2d44588c` (runtime of `116e95386`).

- With two arenas, separate batches requesting every row from those requesting fewer rows.
- With three arenas, use one for batches without outputs. For the others, separate one token per unique sequence from the remaining batches.

With three arenas, all 32 decode steps replayed in each of eight warmed RTX requests across Q and G at 1024 and 4096. The following untraced runs used four ABBA blocks, 17 outputs on RTX alternating the two depths and 65 on GB10 at 4096 alone. Each cell gives trial / previous throughput at 4096 with its paired 95% interval.

| GPU | Model | Arenas | Prefill | Decode |
| --- | --- | ---: | --- | --- |
| GB10 | Q | 2 | 0.99852 [0.99181, 1.00527] | 1.00247 [0.99646, 1.00851] |
| GB10 | Q | 3 | 1.00386 [0.99682, 1.01095] | 1.00050 [0.99298, 1.00807] |
| RTX | Q | 2 | 0.99810 [0.99415, 1.00206] | 0.99190 [0.96199, 1.02275] |
| RTX | Q | 3 | 0.99962 [0.99904, 1.00020] | 1.01000 [0.99430, 1.02594] |
| RTX | G | 2 | 0.99850 [0.99326, 1.00375] | 1.00505 [1.00060, 1.00952] |
| RTX | G | 3 | 0.99744 [0.99099, 1.00394] | 0.99926 [0.98966, 1.00896] |

Neither trial establishes a 1% model gain with a lower bound above parity. The two-arena rule improved RTX G decode by 0.5%. Its RTX Q decode interval still includes losses greater than 2%. These runs leave cold prewarming and changes of KV extent open.

## What the server already shares

llmp combines compatible segments and tracks product ownership in `engine/wave_composer.cc` and `planner/owner_products.cc`. llama.cpp groups tokens in `src/llama-batch.cpp`. To check what reached the GPU, trace the fork through `cd0fd208b` with four available slots, CPU sampling and 17 outputs. Send C1, C2 and C4 independent prompts of 1024 tokens. Repeat C2 and C4 with lengths 1024, 1061, 1106 and 1187, using the first two at C2. Run each group twice after warmup.

All 40 groups had the requested lengths and zero prefix hits. The most common decode call in each group issued one copy matching a full logit matrix at the active width. The main attention count stayed at 28 for Q and 35 for G. Count the quantized matrix product launches in that same call.

| GPU | Model | C1 | C2 | C4 |
| --- | --- | --- | --- | --- |
| GB10 | Q | 169 MMVQ | 197 few-row MMQ | 197 few-row MMQ |
| GB10 | G | 171 MMVQ | 136 MMVQ + 70 few-row MMQ | 136 MMVQ + 70 few-row MMQ |
| RTX | Q | 169 MMVQ | 197 MMVQ | 197 MMVQ |
| RTX | G | 171 MMVQ | 206 MMVQ | 136 MMVQ + 70 few-row MMQ |

MMVQ template widths match the number of sequences. At C1, 83 Q and 35 G calls used fused MMVQ. At C2 and C4 none did. On GB10 Q, each of 54 C2 and 48 C4 replays packed the inputs 197 times. Median summed time for the K and V input packs was 126.8 / 161.7 us at C2 / C4. The second pack of each gate and up pair added 34.4 / 34.2 us. These durations can overlap. Test sharing the packed input between sibling projections when their layouts, precision, lifetime and stream agree.

For scale, the same code on G gave the following [decode rates](measurements.md#decode-concurrency) at 4096, in aggregate tokens/s with per-sequence means in parentheses. These are control arms. Fixed batches used 128 synchronized steps. The server used simultaneous requests with 129 outputs.

| GPU | Fixed C1 | Fixed C2 | Fixed C4 | Server C2 | Server C4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| GB10 | 110.96 | 204.65 (102.33) | 368.80 (92.20) | 191.73 (95.87) | 325.03 (81.26) |
| RTX | 251.61 | 465.85 (232.93) | 642.88 (160.72) | 407.74 (203.87) | 546.92 (136.73) |

## Prompt size

llmp sizes prefill chunks from expert geometry, context and memory budgets in `runtime/model_settings.cc`. On the [baseline](measurements.md#attribution), changing 2048 / 512 to 4096 / 4096 raised W prefill on GB10 from 1697 to 2408 tokens/s at 4096. The same change cut G prefill by 31.3% on GB10 and 34.1% on RTX. G decode also fell by 5.5% and 5.2% respectively. Retain the configured limits and measure wider routed products separately, including the cost of checkpoints.
