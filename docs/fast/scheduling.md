# Server scheduling on Qwen3

Separate decode waves will go through qualification next. With four 4096-token prompts and separate KV streams, time to the last token per request fell 3.57% on GB10 and 4.18% on RTX 3080 Ti. Prompt ordering alone made this workload slower. These are two-block screens with automatic slot assignment. No server change has landed.

## Builds and workload

The [two scheduling rules](port-ledger.md#server-request-scheduling) come from llmp `35f8df7b4`, `src/scheduler/cohort_schedule.{h,cc}` and `src/runtime/service_cohort.cc`. The owner's code is MIT on port under D-006. Each trial changed the slot loop in `llama-server` while using the same CUDA library as its control. The control (`sn273`) rebuilt the stock scheduler with the fork's `3faaf76b9` libraries. These runs isolate scheduling. A comparison of each candidate with unmodified upstream `a10292098` remains due.

- Ordering (`so262`) fills prompts with the fewest rows left first, accounting for prefix reuse and waiting time.
- Waves (`sw262`) can defer a ready decode while the batch takes prompt rows. It gives a waiting generation priority at the 60-second bound or after an empty deferred batch. The trial uses elapsed time in the server. llmp accounts for calibrated work.
- Both (`sb262`) combines the rules.

On `spark-c4e2` (GB10) and `linux` (RTX 3080 Ti), the scratch commands `srv273/extend.sh` and `srv273/measure.sh` ran `serve263/serve.py` with Qwen3-1.7B Q8_0, F16 KV, four slots (explicit `-np 4`), batch 2048, microbatch 512 and streamed greedy completions. Each arm ran twice per ABBA block, with one group per case per visit. All cases disabled prompt reuse (`cache_prompt=false`). The table uses separate KV streams.

- Equal prompts use 4096 inputs and 65 outputs each.
- Mixed groups submit one 4096-token prompt first, then 128-token prompts. Each generates 33 tokens.
- Staggered groups start with 512-token prompts generating 160 tokens each. After 32 tokens per active request a 4096-token prompt joins for 17 outputs.
- In the repeated-arrival case three lanes send 128-token prompts while a 4096-token prompt waits. Each generates nine tokens. The number of short requests depends on when the long request finishes.
- The cancellation case interrupts a generation and a prompt in progress. The replacement request has 512 inputs and 17 outputs.

## Time to finish a request

Each cell gives control / trial in ms and the change in elapsed time. Negative means faster. Each comparison has its own control. The analysis (`slot312/latency.py`) subtracts the client's send time from its last token timestamp for each completed request, averages within a visit and compares the means over visits. Rows for a specific request class include just that class.

| GPU | Workload | Ordering | Waves | Both |
| --- | --- | --- | --- | --- |
| GB10 | Equal C1 | 998.79 / 1001.85 (+0.31%) | 997.79 / 1000.82 (+0.30%) | 1000.09 / 1001.91 (+0.18%) |
| GB10 | Equal C2 | 1648.40 / 1521.66 (-7.69%) | 1525.57 / 1493.65 (-2.09%) | 1531.10 / 1499.16 (-2.09%) |
| GB10 | Equal C4 | 2480.69 / 2516.35 (+1.44%) | 2489.59 / 2400.60 (-3.57%) | 2487.03 / 2400.31 (-3.49%) |
| GB10 | Mixed C2 | 823.27 / 782.04 (-5.01%) | 776.99 / 773.16 (-0.49%) | 781.17 / 780.50 (-0.09%) |
| GB10 | Mixed C4 | 944.07 / 955.91 (+1.25%) | 945.19 / 931.85 (-1.41%) | 944.19 / 948.11 (+0.42%) |
| GB10 | Mixed C4 short | 946.65 / 952.73 (+0.64%) | 947.70 / 931.65 (-1.69%) | 946.79 / 947.99 (+0.13%) |
| GB10 | Mixed C4 long | 936.32 / 965.44 (+3.11%) | 937.65 / 932.44 (-0.56%) | 936.40 / 948.48 (+1.29%) |
| GB10 | Staggered C2 | 1259.93 / 1232.21 (-2.20%) | 1236.22 / 1200.89 (-2.86%) | 1238.31 / 1200.33 (-3.07%) |
| GB10 | Staggered C4 | 1899.22 / 2373.75 (+24.99%, slots differ) | 1899.71 / 1857.64 (-2.21%) | 1897.01 / 1861.17 (-1.89%) |
| GB10 | Staggered C4 active | 2306.61 / 2934.94 (+27.24%) | 2307.17 / 2271.39 (-1.55%) | 2303.41 / 2275.25 (-1.22%) |
| GB10 | Staggered C4 new | 677.02 / 690.17 (+1.94%) | 677.33 / 616.38 (-9.00%) | 677.83 / 618.94 (-8.69%) |
| GB10 | Repeated arrivals, long | 568.58 / 559.35 (-1.62%) | 563.68 / 465.86 (-17.35%) | 559.36 / 468.54 (-16.24%) |
| GB10 | After cancellation, new | 466.86 / 536.18 (+14.85%) | 469.91 / 530.61 (+12.92%) | 470.07 / 530.25 (+12.80%) |
| RTX | Equal C1 | 473.81 / 482.56 (+1.85%) | 474.36 / 474.48 (+0.02%) | 473.67 / 474.67 (+0.21%) |
| RTX | Equal C2 | 836.99 / 839.07 (+0.25%) | 830.84 / 769.32 (-7.40%) | 829.23 / 778.02 (-6.18%) |
| RTX | Equal C4 | 1358.19 / 1367.05 (+0.65%) | 1365.71 / 1308.67 (-4.18%) | 1362.97 / 1305.17 (-4.24%) |
| RTX | Mixed C2 | 422.98 / 462.51 (+9.35%) | 422.60 / 396.81 (-6.10%) | 419.97 / 410.01 (-2.37%) |
| RTX | Mixed C4 | 464.14 / 474.68 (+2.27%) | 469.64 / 458.96 (-2.27%) | 464.15 / 464.01 (-0.03%) |
| RTX | Mixed C4 short | 465.29 / 473.07 (+1.67%) | 471.37 / 458.81 (-2.67%) | 465.10 / 463.86 (-0.27%) |
| RTX | Mixed C4 long | 460.71 / 479.49 (+4.08%) | 464.45 / 459.43 (-1.08%) | 461.29 / 464.49 (+0.69%) |
| RTX | Staggered C2 | 592.40 / 604.78 (+2.09%) | 597.10 / 572.35 (-4.14%) | 595.46 / 570.40 (-4.21%) |
| RTX | Staggered C4 | 916.91 / 1242.44 (+35.50%, slots differ) | 925.67 / 903.99 (-2.34%) | 930.27 / 894.53 (-3.84%) |
| RTX | Staggered C4 active | 1100.56 / 1533.52 (+39.34%) | 1112.51 / 1092.94 (-1.76%) | 1118.88 / 1080.02 (-3.47%) |
| RTX | Staggered C4 new | 365.95 / 369.20 (+0.89%) | 365.16 / 337.14 (-7.67%) | 364.45 / 338.05 (-7.24%) |
| RTX | Repeated arrivals, long | 338.36 / 338.07 (-0.08%) | 342.97 / 277.93 (-18.97%) | 340.98 / 279.52 (-18.03%) |
| RTX | After cancellation, new | 268.25 / 277.80 (+3.56%) | 236.97 / 282.42 (+19.18%) | 272.29 / 300.28 (+10.28%) |

With waves alone at equal C4, the slowest request fell from 2531.83 to 2401.05 ms on GB10 and 1383.15 to 1309.28 ms on RTX. Group throughput including inputs and outputs rose from 6572 to 6931 tokens/s and from 12031 to 12709 tokens/s respectively.

## Limits

- Automatic slot count enables a shared KV cache. The separate-stream split described in [RE-007](rough-edges.md#re-007) does not apply there. With shared KV, waves alone changed staggered C4 mean completion time by -0.43% on GB10 and -0.89% on RTX. Mixed C4 changed by -0.08% and +0.08% respectively. These first shared-cache screens did not include equal C4.
- [Nonconsecutive slot IDs](rough-edges.md#re-007) can force extra microbatches at C2 and before a staggered arrival. Only the ordering trial got nonconsecutive slots for the initial active requests in staggered C4. The apparent 24.99% and 35.50% losses include this placement effect. All four slots participate in equal C4.
- The repeated-arrival test finished the long request in under 0.7 seconds and never exercised the 60-second bound.
- At C1 on GB10, all three trials took longer in both blocks. With waves the two changes were +0.22% and +0.39%. Keep the single-request control in qualification.
- For equal C4 with separate waves the change in mean completion time ranged from -4.08% to -3.06% across the two GB10 blocks and from -4.62% to -3.73% on RTX. Neither range is a confidence interval.
- The longest gap between streamed tokens in a group rose from about 179 to 817 ms on GB10 and 124 to 586 ms on RTX with waves alone at equal C4. Report this tradeoff under [D-025](decisions.md).
- The replacement delays after cancellation have no clear cause. On GB10 the ordering trial alone rose 14.85%, and the two wave-only blocks ranged from -1.59% to +32.44%. On RTX the control for waves took 236.97 ms compared with 268.25 and 272.29 ms in the other comparisons.
- Greedy outputs sometimes differed. A separate Qwen3-8B Q4_0 test with two slots also showed differences between runs of one binary. Compare quality on fixed targets and check progress, slot reuse and cancellation before accepting a change.
