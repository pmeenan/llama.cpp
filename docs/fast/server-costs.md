# Phase 1 server costs

A combined kernel build can still trail llmp on cold requests. We missed work on both sides of the GPU kernels. The fork splits prompts and saves rollback state. llmp can pass a greedy token to the next step on device even with its history drafter off. The two servers also differ in queue time, sampling and, on some models, intermediate precision. Check these against the [same workload](throughput.md) before crediting a kernel or assigning the gap to phase 2.

Start with the default server for comparisons to llmp. The [execution rules](execution-rules.md) explain how the two runtimes choose different work. The controls below test these differences. The first section gives the most recent results for the large gaps. Later sections include earlier builds and diagnostics. Use each control with its own baseline. The [speed and quality gates](measurements.md#verdict) are unchanged.

## Testing the largest gaps

Start from the [paired server times](throughput.md#remaining-gaps-to-llmp). The controls here use the same GGUF bytes, KV type, context, batch limits and prompts. Match each build against llmp with history prediction and speculation disabled. Split the cost of the first output from the rest of the reply. A gap between traces is a lead. Only changes inside the same timed comparison get credit.

For the short controls, each visit starts a fresh server, warms the same depth, then sends two cold requests. The first requests one output, the second the stated number of outputs. Both have distinct first tokens. The fork uses full GPU offload, flash attention and direct I/O. Scripts check the input hashes under a shared allocation before timing. The full reply time runs from the client sending the second request to its completion. Decode uses the difference between requests and includes any queue difference. Rates are geometric means. Durations in this section use arithmetic means, so differences along a sequence add up to the measured gap. Brackets give the minimum and maximum of two mirrored block differences. If any visit has a first response longer than the full reply, keep both durations and omit the derived decode rate for that build.

The first attempt on DeepSeek stopped on the first visit before it recorded client times. The server logged 20335 ms for one output and 15674 ms for 17. The interval from prompt token 4096 through 6144 took 8.46 s on the first request and 3.69 s on the second. The cause is unknown. The original script required a positive difference and stopped before the other builds ran. The complete block used the separate durations as described above.

**GB10 A. Gemma 4 31B Q4_K_XL, 4096 / 17 adding single-token GLU to the paired prefill trial.**

| Build or control | Prompt / decode t/s | First ms | Rest ms | Reply ms | First minus llmp ms [blocks] | Reply minus llmp ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dx497` | 899.73 / 10.32 | 4,552.5 | 1,550.7 | 6,103.2 | +569.0 [+566.9, +571.2] | +641.3 |
| `fq527` | 928.55 / 10.29 | 4,411.2 | 1,554.7 | 5,965.9 | +427.7 [+424.3, +431.2] | +504.0 |
| `gv535` | 928.67 / 10.82 | 4,410.6 | 1,478.4 | 5,889.0 | +427.1 [+417.3, +437.0] | +427.0 |
| `gv535-off` | 1,029.59 / 10.75 | 3,978.3 | 1,488.6 | 5,466.8 | -5.2 [-15.4, +5.0] | +4.9 |
| `llmp` | 1,028.25 / 10.82 | 3,983.5 | 1,478.5 | 5,462.0 | +0.0 [+0.0, +0.0] | +0.0 |

The llmp server reported mean queue times of 37.5 ms for one output and 15.8 ms for the full reply. Their difference contributes -21.8 ms to its remaining time.

**GB10 B. DeepSeek V4 Flash, 8192 / 17 with microbatch 512.**

| Build or control | Prompt / decode t/s | First ms | Rest ms | Reply ms | First minus llmp ms [blocks] | Reply minus llmp ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dk465` | 550.92 / 18.55 | 14,869.6 | 862.8 | 15,732.4 | +2,525.5 [+2,493.4, +2,557.5] | +2,598.2 |
| `dk465-off` | 553.23 / 18.56 | 14,807.8 | 862.1 | 15,669.9 | +2,463.6 [+2,455.9, +2,471.4] | +2,535.6 |
| `kd507` | 559.87 / 18.45 | 14,632.0 | 867.5 | 15,499.5 | +2,287.8 [+2,275.9, +2,299.8] | +2,365.3 |
| `kr507` | 557.30 / 18.30 | 14,699.4 | 874.5 | 15,574.0 | +2,355.3 [+2,345.0, +2,365.5] | +2,439.8 |
| `llmp` | 663.63 / 20.25 | 12,344.2 | 790.1 | 13,134.2 | +0.0 [+0.0, +0.0] | +0.0 |

The llmp server reported mean queue times of 0.0 ms for one output and 32.2 ms for the full reply. Their difference contributes +32.2 ms to its remaining time.

**GB10 B. DeepSeek V4 Flash with the gate launch change, strided output and fused HC.**

| Build or control | Prompt / decode t/s | First ms | Rest ms | Reply ms | First minus llmp ms [blocks] | Reply minus llmp ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dk465` | 550.80 / 18.40 | 14,873.0 | 869.9 | 15,742.9 | +2,466.3 [+2,374.2, +2,558.3] | +2,605.3 |
| `ic524` | 610.73 / 18.52 | 13,413.4 | 864.1 | 14,277.5 | +1,006.7 [+924.3, +1,089.1] | +1,139.9 |
| `go538` | 641.42 / 18.28 | 12,771.7 | 875.4 | 13,647.1 | +365.0 [+263.1, +467.0] | +509.6 |
| `go538-off` | 646.15 / 17.29 | 12,678.1 | 928.4 | 13,606.5 | +271.4 [+189.7, +353.1] | +468.9 |
| `llmp` | 660.32 / 22.29 | 12,406.7 | 730.9 | 13,137.6 | +0.0 [+0.0, +0.0] | +0.0 |

The llmp server reported mean queue times of 0.0 ms for one output and 34.0 ms for the full reply. Their difference contributes +34.0 ms to its remaining time.

**GB10 B. Qwen3.8 Flash Next with BF16 expert output consumed in the shared reduction.**

| Build or control | Prompt / decode t/s | First ms | Rest ms | Reply ms | First minus llmp ms [blocks] | Reply minus llmp ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ij434` | 1,315.63 / 34.12 | 3,113.3 | 938.0 | 4,051.3 | +819.7 [+815.3, +824.2] | +833.3 |
| `nj510` | 1,565.86 / 34.16 | 2,615.8 | 936.7 | 3,552.5 | +322.2 [+321.6, +322.9] | +334.5 |
| `nq540` | 1,613.17 / 34.26 | 2,539.1 | 934.1 | 3,473.2 | +245.5 [+244.0, +247.0] | +255.1 |
| `nq540-off` | 1,652.03 / 34.36 | 2,479.4 | 931.5 | 3,410.9 | +185.8 [+180.8, +190.8] | +192.8 |
| `llmp` | 1,785.85 / 34.62 | 2,293.6 | 924.4 | 3,218.0 | +0.0 [+0.0, +0.0] | +0.0 |

The llmp server reported mean queue times of 0.2 ms for one output and 29.5 ms for the full reply. Their difference contributes +29.2 ms to its remaining time.

**GB10 B. DeepSeek with the separate gate, the down projection and final layer selection, same request.**

| Build or control | Prompt / decode t/s | First ms | Rest ms | Reply ms | First minus llmp ms [blocks] | Reply minus llmp ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dk465` | 548.09 / 18.40 | 14,946.7 | 870.2 | 15,816.9 | +2,593.1 [+2,537.6, +2,648.6] | +2,648.6 |
| `ws523` | 566.18 / 18.87 | 14,469.4 | 849.6 | 15,319.1 | +2,115.8 [+2,044.2, +2,187.4] | +2,150.7 |
| `is524` | 589.03 / 18.15 | 13,907.6 | 881.8 | 14,789.4 | +1,554.0 [+1,541.6, +1,566.4] | +1,621.0 |
| `id524` | 600.78 / 18.19 | 13,635.6 | 879.8 | 14,515.4 | +1,281.9 [+1,262.1, +1,301.8] | +1,347.0 |
| `ic524` | 609.98 / 18.42 | 13,430.0 | 868.8 | 14,298.8 | +1,076.4 [+1,058.1, +1,094.6] | +1,130.4 |
| `llmp` | 663.13 / 19.64 | 12,353.6 | 814.8 | 13,168.4 | +0.0 [+0.0, +0.0] | +0.0 |

The llmp server reported mean queue times of 0.0 ms for one output and 38.8 ms for the full reply. Their difference contributes +38.8 ms to its remaining time.

**GB10 B. Qwen3.8 Flash Next, 4096 / 33 with microbatch 4096.**

| Build or control | Prompt / decode t/s | First ms | Rest ms | Reply ms | First minus llmp ms [blocks] | Reply minus llmp ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ij434` | 1,319.83 / 34.41 | 3,103.4 | 930.1 | 4,033.5 | +817.4 [+811.9, +822.9] | +837.5 |
| `ip489` | 1,510.24 / 34.45 | 2,712.2 | 928.9 | 3,641.1 | +426.1 [+426.0, +426.3] | +445.1 |
| `nip502` | 1,550.15 / 34.26 | 2,642.3 | 934.2 | 3,576.5 | +356.3 [+345.5, +367.1] | +380.5 |
| `j510` | 1,535.59 / 34.54 | 2,667.4 | 926.4 | 3,593.8 | +381.4 [+371.6, +391.1] | +397.8 |
| `nj510` | 1,570.07 / 34.69 | 2,608.8 | 922.5 | 3,531.3 | +322.8 [+317.0, +328.5] | +335.3 |
| `nj510-off` | 1,607.57 / 34.41 | 2,548.0 | 930.0 | 3,477.9 | +261.9 [+259.2, +264.6] | +282.0 |
| `llmp` | 1,791.74 / 35.17 | 2,286.1 | 909.9 | 3,196.0 | +0.0 [+0.0, +0.0] | +0.0 |

The llmp server reported mean queue times of 0.0 ms for one output and 29.2 ms for the full reply. Their difference contributes +29.2 ms to its remaining time.

**GB10 A. Gemma 4 31B Q4_K_XL, 4096 / 17 with microbatch 512.**

| Build or control | Prompt / decode t/s | First ms | Rest ms | Reply ms | First minus llmp ms [blocks] | Reply minus llmp ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dx497` | 896.16 / 10.24 | 4,570.6 | 1,563.0 | 6,133.6 | +579.0 [+571.5, +586.5] | +659.4 |
| `dx497-off` | 991.42 / 10.23 | 4,131.4 | 1,563.8 | 5,695.3 | +139.8 [+135.9, +143.7] | +221.0 |
| `llmp` | 1,026.15 / 10.79 | 3,991.6 | 1,482.6 | 5,474.2 | +0.0 [+0.0, +0.0] | +0.0 |
| `llmp-no-fa` | 968.08 / 10.90 | 4,231.1 | 1,467.9 | 5,698.9 | +239.4 [+232.3, +246.5] | +224.7 |

The llmp server reported mean queue times of 36.8 ms for one output and 15.2 ms for the full reply. Their difference contributes -21.5 ms to its remaining time.

**GB10 A. Gemma 4 31B Q8_0, 4096 / 17 with microbatch 4096.**

| Build or control | Prompt / decode t/s | First ms | Rest ms | Reply ms | First minus llmp ms [blocks] | Reply minus llmp ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dq409` | 921.06 / 6.67 | 4,447.1 | 2,397.3 | 6,844.3 | +627.2 [+622.8, +631.6] | +573.8 |
| `dq409-off` | 1,000.70 / 6.64 | 4,093.3 | 2,409.6 | 6,502.9 | +273.4 [+249.7, +297.0] | +232.4 |
| `llmp` | 1,072.30 / 6.53 | 3,819.9 | 2,450.7 | 6,270.5 | +0.0 [+0.0, +0.0] | +0.0 |
| `llmp-no-fa` | 1,022.85 / 6.54 | 4,004.5 | 2,447.2 | 6,451.8 | +184.7 [+181.1, +188.2] | +181.2 |

The llmp server reported mean queue times of 0.0 ms for one output and 35.2 ms for the full reply. Their difference contributes +35.2 ms to its remaining time.

**GB10 A. Gemma 4 31B Q4_K_XL, 4096 / 17 with direct Q4_K packing at microbatch 512.**

| Build or control | Prompt / decode t/s | First ms | Rest ms | Reply ms | First minus llmp ms [blocks] | Reply minus llmp ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dx497` | 895.80 / 10.29 | 4,572.5 | 1,554.2 | 6,126.7 | +584.3 [+570.1, +598.4] | +652.7 |
| `dx497-off` | 991.39 / 10.31 | 4,131.6 | 1,552.2 | 5,683.7 | +143.4 [+132.6, +154.1] | +209.8 |
| `fq527` | 923.85 / 10.32 | 4,433.6 | 1,550.1 | 5,983.7 | +445.4 [+444.5, +446.3] | +509.7 |
| `fq527-off` | 1,026.87 / 10.25 | 3,988.8 | 1,561.1 | 5,550.0 | +0.6 [-0.8, +2.1] | +76.0 |
| `llmp` | 1,027.03 / 10.77 | 3,988.2 | 1,485.8 | 5,474.0 | +0.0 [+0.0, +0.0] | +0.0 |

The llmp server reported mean queue times of 36.8 ms for one output and 16.8 ms for the full reply. Their difference contributes -20.0 ms to its remaining time.

**GB10 A. Gemma 4 31B Q8_0, 4096 / 17 with Q8 dispatch changes at microbatch 4096.**

| Build or control | Prompt / decode t/s | First ms | Rest ms | Reply ms | First minus llmp ms [blocks] | Reply minus llmp ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dq409` | 925.37 / 6.65 | 4,426.4 | 2,404.6 | 6,831.0 | +600.6 [+581.1, +620.0] | +555.3 |
| `dq409-off` | 992.13 / 6.62 | 4,128.8 | 2,418.3 | 6,547.1 | +303.0 [+278.7, +327.2] | +271.4 |
| `dx497` | 924.32 / 6.63 | 4,431.5 | 2,412.2 | 6,843.6 | +605.7 [+605.3, +606.1] | +567.9 |
| `gt528` | 925.86 / 6.65 | 4,424.0 | 2,407.1 | 6,831.1 | +598.2 [+586.1, +610.3] | +555.4 |
| `gg528` | 1,042.04 / 6.63 | 3,930.8 | 2,412.4 | 6,343.2 | +105.0 [+96.1, +114.0] | +67.5 |
| `gg528-off` | 1,139.86 / 6.56 | 3,593.5 | 2,439.7 | 6,033.2 | -232.3 [-263.0, -201.6] | -242.5 |
| `llmp` | 1,070.63 / 6.53 | 3,825.8 | 2,449.9 | 6,275.7 | +0.0 [+0.0, +0.0] | +0.0 |

The llmp server reported mean queue times of 0.0 ms for one output and 34.8 ms for the full reply. Their difference contributes +34.8 ms to its remaining time.

**GB10 A. GLM 4.7 Flash, 4096 / 33 with microbatch 4096.**

| Build or control | Prompt / decode t/s | First ms | Rest ms | Reply ms | First minus llmp ms [blocks] | Reply minus llmp ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `mdsg413` | 3,063.34 / 62.24 | 1,337.1 | 514.2 | 1,851.3 | +362.7 [+356.5, +369.0] | +341.7 |
| `gn513` | 3,069.84 / 62.12 | 1,334.3 | 515.2 | 1,849.4 | +359.9 [+356.7, +363.1] | +339.9 |
| `gnd513` | 3,077.67 / 62.25 | 1,330.9 | 514.0 | 1,844.9 | +356.5 [+348.9, +364.1] | +335.4 |
| `gnq513` | 3,159.32 / 62.27 | 1,296.5 | 513.9 | 1,810.4 | +322.1 [+318.6, +325.6] | +300.8 |
| `gdq513` | 3,156.14 / 61.98 | 1,297.8 | 516.3 | 1,814.1 | +323.4 [+322.5, +324.3] | +304.5 |
| `llmp` | 4,203.67 / 59.80 | 974.4 | 535.2 | 1,509.6 | +0.0 [+0.0, +0.0] | +0.0 |
| `llmp-fp4` | 4,130.65 / 59.07 | 991.6 | 541.8 | 1,533.4 | +17.2 [+12.4, +22.1] | +23.8 |
| `llmp-q8_1` | 3,724.75 / 59.29 | 1,099.7 | 539.7 | 1,639.4 | +125.3 [+117.6, +133.0] | +129.8 |
| `llmp-absorbed` | 2,656.08 / 59.09 | 1,542.1 | 541.7 | 2,083.8 | +567.7 [+564.5, +571.0] | +574.3 |
| `llmp-absorbed-fp4` | 2,643.54 / 58.90 | 1,549.5 | 543.4 | 2,092.8 | +575.1 [+568.8, +581.3] | +583.3 |

The llmp server reported mean queue times of 0.0 ms for one output and 34.2 ms for the full reply. Their difference contributes +34.2 ms to its remaining time.

**GB10 A. GLM with expanded prompt keys and values, same request.**

| Build or control | Prompt / decode t/s | First ms | Rest ms | Reply ms | First minus llmp ms [blocks] | Reply minus llmp ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `mdsg413` | 3,056.19 / 61.63 | 1,340.2 | 519.2 | 1,859.4 | +360.2 [+356.2, +364.1] | +331.5 |
| `ge522` | 2,400.46 / 62.20 | 1,706.3 | 514.5 | 2,220.8 | +726.3 [+723.1, +729.4] | +692.9 |
| `gdq513` | 3,154.94 / 61.79 | 1,298.3 | 517.9 | 1,816.2 | +318.2 [+315.3, +321.2] | +288.3 |
| `geq522` | 2,457.47 / 62.52 | 1,666.8 | 511.9 | 2,178.6 | +686.7 [+686.4, +687.0] | +650.7 |
| `llmp` | 4,179.36 / 58.41 | 980.1 | 547.8 | 1,527.9 | +0.0 [+0.0, +0.0] | +0.0 |

The llmp server reported mean queue times of 0.0 ms for one output and 40.8 ms for the full reply. Their difference contributes +40.8 ms to its remaining time.

**GB10 A. GLM with expanded keys and the native FA2 kernel, same request.**

| Build or control | Prompt / decode t/s | First ms | Rest ms | Reply ms | First minus llmp ms [blocks] | Reply minus llmp ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `mdsg413` | 3,053.38 / 61.48 | 1,341.5 | 520.5 | 1,862.0 | +363.1 [+357.6, +368.7] | +340.1 |
| `gdq513` | 3,141.77 / 61.61 | 1,303.7 | 519.4 | 1,823.2 | +325.4 [+321.9, +328.8] | +301.3 |
| `geq522` | 2,457.50 / 62.24 | 1,666.7 | 514.2 | 2,181.0 | +688.4 [+685.0, +691.7] | +659.1 |
| `gf526` | 4,310.50 / 62.37 | 950.3 | 513.1 | 1,463.4 | -28.1 [-33.3, -23.0] | -58.5 |
| `llmp` | 4,186.46 / 58.88 | 978.4 | 543.5 | 1,521.9 | +0.0 [+0.0, +0.0] | +0.0 |

The llmp server reported mean queue times of 0.0 ms for one output and 35.5 ms for the full reply. Their difference contributes +35.5 ms to its remaining time.

**GB10 B. Qwen4 35B, 4096 / 33 with microbatch 4096.**

| Build or control | Prompt / decode t/s | First ms | Rest ms | Reply ms | First minus llmp ms [blocks] | Reply minus llmp ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `w420` | 3,715.80 / 52.06 | 1,102.3 | 614.7 | 1,717.0 | +187.6 [+187.2, +187.9] | +158.2 |
| `c456` | 4,178.68 / 52.09 | 980.2 | 614.3 | 1,594.6 | +65.5 [+60.6, +70.3] | +35.7 |
| `c478` | 4,325.39 / 52.04 | 947.0 | 614.9 | 1,561.9 | +32.2 [+28.5, +35.9] | +3.0 |
| `msc478` | 4,319.27 / 51.80 | 948.3 | 617.8 | 1,566.1 | +33.5 [+33.0, +34.1] | +7.3 |
| `msc478-off` | 4,492.11 / 51.94 | 911.8 | 616.1 | 1,528.0 | -2.9 [-5.4, -0.5] | -30.9 |
| `llmp` | 4,477.63 / 49.69 | 914.8 | 644.1 | 1,558.8 | +0.0 [+0.0, +0.0] | +0.0 |

The llmp server reported mean queue times of 0.0 ms for one output and 25.8 ms for the full reply. Their difference contributes +25.8 ms to its remaining time.

**GB10 A. Gemma 4 31B Q4_K_XL, same-run controls with gv535 at microbatch 512.**

| Build or control | Prompt / decode t/s | First ms | Rest ms | Reply ms | First minus llmp ms [blocks] | Reply minus llmp ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `upstream` | 838.04 / 10.10 | 4,887.7 | 1,584.1 | 6,471.8 | +909.3 [+905.8, +912.7] | +1,027.0 |
| `fork` | 837.59 / 10.48 | 4,890.2 | 1,527.4 | 6,417.7 | +911.8 [+898.8, +924.9] | +972.9 |
| `gv535` | 927.97 / 10.93 | 4,413.9 | 1,463.4 | 5,877.4 | +435.5 [+430.5, +440.6] | +432.6 |
| `llmp` | 1,029.57 / 10.91 | 3,978.4 | 1,466.4 | 5,444.8 | +0.0 [+0.0, +0.0] | +0.0 |

The llmp server reported mean queue times of 44.2 ms for one output and 20.0 ms for the full reply. Their difference contributes -24.2 ms to its remaining time.

An arm ending in `-off` sets the fork's checkpoint count to zero. Omitting a save can change the size and number of prompt batches. The comparison measures the complete policy, including its batch boundaries. It cannot establish a safe alternative. The `llmp` row always means ordinary no-draft llmp. Other llmp rows vary a single policy or the stated combination for diagnosis.

**GLM 4.7 Flash and latent attention.** On the same 4096-token prompt with a 4096-token microbatch, the fork kept a compressed latent representation through attention. The donor expanded the keys and values first. The fork's `mdsg413` trial optimizes the absorbed form. The donor chooses between both forms by shape and workspace in `src/components/mla.cc` at `ExpandedGroup`. This is a separate choice from processing fewer causal tiles.

The two one-output captures per engine below cover the whole request. Each activity appears in one group. The attention row includes 47 D576/V512 launches in the fork or 47 D256 FA2 launches in llmp. The surrounding work starts with Q and latent KV input projections. It ends before the attention output projection. It includes casts, cache reads and writes, rotary position work, matrix products, and copies in that span. The fork projects values back after attention. The donor expands the keys and values before it. Expert time includes grouped products, their packing and the activation. The signed correction removes time counted more than once on concurrent streams. Time outside recorded device work includes launch gaps and host activity. Tracing changed the wall gap. Use only the untraced controls to estimate end-to-end savings.

In the untraced controls the initial fork first response took 362.7 ms longer. Native MXFP4 gate and up in `gn513` and down in `gnd513` together saved 6.2 ms. Adding dense Q8 tiles in `gdq513` saved another 33.1 ms. On llmp, changing MXFP8 activation packing to FP4 alone cost 17.2 ms. Forcing absorbed attention cost 567.7 ms with MXFP8 and 557.8 ms with FP4. These are alternatives within llmp. They show why activation format alone cannot explain this gap. They do not measure a transferable speedup.


| Trace group | Combined ms | llmp ms | Combined minus llmp ms |
| --- | ---: | ---: | ---: |
| Attention kernel | 361.83 | 104.98 | +256.85 |
| Surrounding projections, layout and transfers | 351.97 | 324.11 | +27.86 |
| Expert products and preparation | 321.07 | 329.18 | -8.11 |
| Other matrix products and packing | 163.85 | 168.77 | -4.92 |
| Reduction, normalization and elementwise work | 104.82 | 88.17 | +16.66 |
| Other device activity | 10.82 | 21.78 | -10.96 |
| Overlap correction | -1.09 | -1.09 | +0.00 |
| Outside device work | 25.74 | 82.23 | -56.49 |
| Traced request | 1,339.00 | 1,118.11 | +220.89 |

The combined build spent about 285 ms more across the two attention rows. Total expert time was already close, even though the two runtimes chose different activation encodings. The 512-token microbatch needs its own comparison. Expanding the first chunk is different from expanding a growing history for each chunk.

**DeepSeek V4 Flash on GB10, 8192 tokens at microbatch 512.** The two traced first responses in each runtime give the following breakdown. The expert gate and up row covers 688 IQ2_XXS paired calls with 16-column tiles in `dk465`. In llmp it covers 673 gate products and 673 up products with SwiGLU, both using 64-column tiles. The down row covers 688 Q2_K products against 673 direct products. The dense row groups Q8 products, their packing and fixups with the donor's output projection and packing. Treat the groups together because the two graphs put work in different kernels.

| Trace group | Combined ms | llmp ms | Combined minus llmp ms |
| --- | ---: | ---: | ---: |
| Expert gate and up | 5,771.59 | 4,635.01 | +1,136.57 |
| Attention, mask indices and fixup | 1,587.47 | 960.64 | +626.83 |
| Expert down | 3,015.59 | 2,703.62 | +311.97 |
| Casts, copies and concatenation | 297.30 | 30.61 | +266.69 |
| Other rotations, norms and elementwise work | 209.45 | 69.06 | +140.39 |
| Hyperconnections | 790.99 | 649.26 | +141.72 |
| Dense products, output projection and packing | 2,088.62 | 2,319.70 | -231.07 |
| Vector and few-row products | 59.23 | 0.00 | +59.23 |
| Indexer scores, transform and compression kernels | 85.98 | 112.78 | -26.81 |
| Row access, routing and sorting | 80.03 | 88.38 | -8.35 |
| Library products | 292.57 | 229.32 | +63.25 |
| Expert reduction | 175.65 | 197.53 | -21.87 |
| Query head normalization and rotation | 278.98 | 288.27 | -9.29 |
| Other device activity | 44.78 | 20.77 | +24.01 |
| Overlap correction | -43.37 | -23.33 | -20.04 |
| Outside device work | 162.83 | 87.01 | +75.82 |
| Traced request | 14,897.68 | 12,368.62 | +2,529.05 |

The fork ran 688 long attention calls and 43 calls for the four-token checkpoint tail. All used dense attention. All 673 llmp calls used its sparse specialization. Separate F32 copies and F32 to F16 conversion contribute to the layout row. llmp folds some of that work into output projection and its packing. The difference of 15 long calls is consistent with skipping the final layer's output work on the first 15 chunks that produce no logits. The count difference contributes to the times in multiple rows. There is no extra credit for it. The `wt523` screen changes only the column choice for eligible paired IQ2_XXS work. The `sp523` screen passes a visible-key bound and selects the sparse mask reader when the key range is at least twice that bound. The `ws523` screen combines both changes.

**Gemma 4 31B with Q4_K_XL and microbatch 512.** The normal first response gap was 579.0 ms. Turning off checkpoints changed it by -439.2 ms. This leaves +139.8 ms for the first response and +81.2 ms for the rest of the reply. Separately, disabling FA2 in llmp cost 239.4 ms on the first response. This does not assign that much time to attention in the fork.

The `dx497` build already runs its native prefill kernel for 480 attention calls in each traced prompt. Its remaining 60 calls use the ordinary four-token tail. Compare the earlier `dq409` [kernel breakdown](#where-the-time-went) on its own baseline. The 54.5% checkpoint share in that comparison belongs to a different build.

**Gemma 4 31B with Q8_0 and microbatch 4096.** The normal first response gap was 627.2 ms. Turning off checkpoints changed it by -353.8 ms. This leaves +273.4 ms for the first response and -41.0 ms for the rest of the reply. Separately, disabling FA2 in llmp cost 184.7 ms on the first response. This does not assign that much time to attention in the fork.

**DeepSeek controls.** On `dk465` the first response took 2,525.5 ms longer than llmp. Turning off checkpoints recovered 61.8 ms. The two alternative down projections (`kd507` and `kr507`) with checkpoints still enabled recovered 237.6 and 170.2 ms respectively. Only the larger saving counts toward the best measured build in this comparison. Neither option changes the paired gate and up tiles or the attention reader.

**DeepSeek V4 Flash, same prompt with the expert paths from llmp.** In this run the starting first response took +2,593.1 ms longer than llmp. The first step (`ws523`) changed two things together. The gate and up product covered 64 columns per tile instead of 16. Sparse attention used the mask to skip groups of invisible keys. That saved +477.3 ms. The next step (`is524`) kept that width, ran the gate separately and combined up with the clamped activation and wrote F32 values using `src/kernels/ggml/mul_mat_q_glu.cu`. It saved +561.8 ms more. Adding the Q2_K down projection in `id524` saved another +272.0 ms. Its saving overlaps the earlier `kd507` result.

The last step (`ic524`) moved output selection in the final layer ahead of the feed-forward network. llmp also skips the last expert block on steps with no requested output. On the final step [the fork keeps one routed row and llmp keeps 512](execution-rules.md#which-rows-reach-the-experts). Earlier layers still process the entire input. It saved +205.6 ms. The remaining gap was +1,076.4 ms to first response and +1,130.4 ms over the full reply. Only these same-run changes add up. All five fork builds saved checkpoints.

**Qwen3.8 Flash Next, 4096-token microbatch.** The extra IQ expert path and combined hyperconnection normalization (`ip489`) cut 391.3 ms from the first-response gap. When added alone on that build, BF16 internal residuals (`nip502`) saved 69.8 ms and the shared branch reduction (`j510`) saved 44.8 ms. Together they saved 103.4 ms. The extra reduction saved 33.5 ms with BF16 residuals already enabled. The order matters.

On `nj510`, the remaining first-output gap of 322.8 ms with checkpoints fell to 261.9 ms without them. This excludes checkpointing as the main cause here. The BF16 trial rounds before normalization and the reduction still reads F32 down products. These are screening changes that can alter model outputs.

**Qwen4 35B at microbatch 4096.** Times here are changes in ms. Negative means faster. Against `w420` the first response changed by -122.1 with both BF16 intermediate stores in `c456`. Adding the projection changes in `c478` changed it by -33.3 more. These policies change rounding. In a separate 4096-token quality screen `c478` increased NLL by 0.003077 nats per token.

Using the host mask shortcut in `msc478` on the same CUDA build changed the first response by +1.3 ms.

Against llmp, `msc478` took +33.5 ms to first output and +7.3 ms to finish, expressed as differences. With checkpointing disabled those differences were -2.9 and -30.9 ms. Changing the checkpoint policy can also change the shape of the last prompt batch.

**DeepSeek after matching the gate launch and the HC projection.** Starting from `ic524`, `go538` changes the two-block launch bound for the IQ2_XXS gate (0021), uses the strided output projection and rotary path, and combines residual stream mixing with normalization and the small projection. Against `ic524` the first response changed by -641.7 ms and the whole reply by -630.4 ms. Negative means faster. Against llmp the remaining gaps were +365.0 and +509.6 ms. With saves disabled they were +271.4 and +468.9 ms. This is one combined comparison. The separate fixed-batch ablations test which changes contribute.

**Interpreting the remaining DeepSeek time.** Keep all four llmp visits. The single-output requests took 12,320 to 12,625 ms, but the 17-output requests took 13,117 to 13,150 ms. Subtraction gives 511 to 825 ms for the other 16 tokens. The reply gap is observable. Its split between prefill and decode is sensitive to the separate single-output measurement. Do not use this split as the cost of the decode kernels.

**Qwen3.8 Flash Next after matching expert output storage.** In `nq540` the wide IQ4_NL down product can store BF16 for a joined reader. The comparison keeps the earlier BF16 residual and wide products in both builds. Against `nj510` the first response changed by -76.7 ms and the whole reply by -79.4 ms. Negative means faster. Against llmp the remaining gaps with saves were +245.5 and +255.1 ms. With saves disabled they were +185.8 and +192.8 ms. This storage policy changes arithmetic precision.

**Expanded GLM control.** The initial fork expansion (`ge522`) added 366.1 ms to the first response. Adding the same expansion to the faster product stack (`geq522` vs `gdq513`) added 368.5 ms. Both expand the whole prompt, reading the latent cache back, decoding weights, converting projected keys and values to half precision, and repeating the rotary key channels. The donor's faster expanded path does not carry over simply by changing the attention dimensions.

**GLM with expansion and native attention together.** The large cost of expanding in the fork came from the attention kernel chosen for the expanded shape. Both captures below have 47 D256 layers, the same `gdq513` projection stack and the same prompt. The first uses ordinary CUDA attention. The second adds the FA2 kernel from the Gemma trial. The attention row includes the mask pass and any fixup. All surrounding work through the input to the output projection stays in the next row, including weight decoding and converting both products. The last row includes host time. These traces were collected separately from timing and can shift with concurrent activity. They locate the difference. Use the paired server screen to measure what it saved.


| GB10 A, first response | Ordinary geq522 ms | Its llmp ms | Native gf526 ms | Its llmp ms |
| --- | ---: | ---: | ---: | ---: |
| Attention kernel and mask | 848.93 | 101.92 | 132.12 | 101.95 |
| Surrounding projection and layout | 219.62 | 305.65 | 217.15 | 306.44 |
| Expert products and activation | 312.93 | 306.82 | 309.15 | 307.09 |
| Dense products and packing | 144.34 | 154.02 | 144.37 | 154.17 |
| Elementwise, reductions and remaining device work | 119.02 | 105.21 | 117.64 | 104.24 |
| Overlap correction | -1.19 | -0.96 | -1.07 | -1.04 |
| Outside device work | 25.94 | 10.11 | 26.08 | 9.97 |
| Traced request | 1,669.59 | 982.76 | 945.45 | 982.83 |

On untraced requests, `gf526` saved 716.5 ms over `geq522` and 391.3 ms over `mdsg413` before the first token. Its complete reply difference from llmp was -58.5 ms. These changes overlap. Use only the second saving when starting from `mdsg413`. This is a different calculation order. Earlier expansion and FA2 tests had numerical differences. No quality verdict follows from this screen.

**Gemma 4 31B with saves disabled in the fork.** Both left columns compare Q4_K_XL at microbatch 512. Both right columns compare Q8_0 at 4096. The captures use one generated token. The fork keeps packed output for the next matrix product. On Q4_K_XL it still chose ordinary MMQ for 432 paired Q4_K gate and up products, while llmp used the dedicated kernel. On Q8_0 it used ordinary MMQ on 110 launches with 1024 or 4096 output tiles, although it selected the specialized kernel for larger products. Both geometries have a short final wave on the GB10. Keep these rows distinct from their other products. The packing row includes separate stream-K fixups. Normalization includes broadcast and rotary work. The Gemma Q8_0 attention kernels are already close at this width, even though disabling FA2 inside llmp makes llmp slower.


| GB10 A, first response | Q4_K_XL dx497 ms | Its llmp ms | Q8_0 dq409 ms | Its llmp ms |
| --- | ---: | ---: | ---: | ---: |
| Selected Q4_K pairs or Q8_0 grids | 1,411.46 | 1,284.97 | 421.45 | 336.53 |
| Other Q4_K or Q8_0 | 1,169.68 | 1,117.43 | 2,812.30 | 2,776.37 |
| Q5_K and Q6_K | 911.01 | 927.54 | 0.00 | 0.00 |
| Activation packing and fixup | 132.24 | 97.37 | 175.07 | 146.44 |
| Attention and mask | 263.13 | 229.71 | 221.07 | 207.50 |
| Normalization and other elementwise work | 261.67 | 319.58 | 387.05 | 336.67 |
| KV writes | 42.63 | 33.14 | 50.62 | 51.49 |
| Other device work | 8.02 | 16.94 | 11.41 | 21.55 |
| Overlap correction | -14.76 | -12.91 | -1.85 | -1.59 |
| Outside device work | 23.36 | 50.22 | 49.06 | 21.69 |
| Traced request | 4,208.43 | 4,063.99 | 4,126.19 | 3,896.64 |

**Gemma tile changes.** The Q4_K screen keeps the gate and up product together and packs its output directly from the specialized kernel. The Q8_0 screen first tries the `dx497` stack. Then `gt528` admits a short final wave when overall occupancy by tiles is at least 90%. Finally `gg528` groups columns in eights for ordinary unsplit products when more than eight column tiles divide evenly into such groups. Grouping also affects large products that already used the specialized kernel. These are separate no-save captures, each with its own llmp control. The changes to the selected products help explain the time differences. Read the timed comparisons above for the overall effects.


| GB10 A, first response | Q4_K_XL fq527 ms | Its llmp ms | Q8_0 gg528 ms | Its llmp ms |
| --- | ---: | ---: | ---: | ---: |
| Selected Q4_K pairs or Q8_0 grids | 1,243.70 | 1,279.20 | 272.90 | 330.48 |
| Other Q4_K or Q8_0 | 1,164.04 | 1,113.50 | 2,391.17 | 2,721.77 |
| Other device activity and overlap | 1,595.12 | 1,613.87 | 841.50 | 761.95 |
| Outside device work | 22.84 | 56.60 | 49.40 | 21.72 |
| Traced request | 4,025.70 | 4,063.18 | 3,554.97 | 3,835.92 |

For Q4_K_XL the timed comparison with saves enabled recovered 138.8 ms of the 584.3 ms first-response gap. The remaining complete reply difference was +509.7 ms. Disabling saves on `fq527` changed its first-response time by -444.8 ms, leaving +0.6 ms to llmp. This last step diagnoses the save policy and has no production credit.

For Q8_0 the timed comparison with saves enabled recovered 495.5 ms of the 600.6 ms first-response gap. The remaining complete reply difference was +67.5 ms. Disabling saves on `gg528` changed its first-response time by -337.3 ms, leaving -232.3 ms to llmp. This last step diagnoses the save policy and has no production credit.

**Gemma 4 31B Q4_K_XL with wide decode products.** Starting from `dx497`, `fq527` saved 137.3 ms over the full reply. On top of that, `gv535` enabled the existing MMA path for dense one-token Q4_K and Q5_K gate and up pairs with at least 4096 rows and at most six passes of 2048 inputs each. This implements the wide-product choice in llmp `src/kernels/ggml/llmp_ops.cc` and `vecq.cu`. It saved another 77.0 ms. Keeping saves enabled left a gap of 427.0 ms. Turning off saves recovered 422.1 ms of that and left +4.9 ms. The last step includes changes in batch shape and host work. The fork must still retain rollback state.

**Gemma 4 31B Q4_K_XL on GB10, after the first output.** For a 4096-token prompt at microbatch 512 we measured 16 decode steps between the first token selection or logit readback and the last GPU operation. Each trace column is a mean across two requests. At every step both servers ran 54 Q4_K and six Q5_K gate and up pairs with 21,504 rows. The earlier `dq409` build only enabled the tensor-core vector path for four to eight tokens. Its one-token launches used `mul_mat_vec_q` with one row per block. The no-draft llmp run used `VecQMmaKernel` with 16 rows per block. The output width, template types and launch counts distinguish those pairs from the down projections.


| Trace group over 16 steps, ms | Earlier dq409 | Its llmp | New gv535 | Its llmp |
| --- | ---: | ---: | ---: | ---: |
| Gate and up | 611.96 | 540.80 | 547.66 | 561.67 |
| Other vector products and packing | 853.14 | 871.20 | 859.47 | 900.69 |
| Attention and fixup | 105.83 | 88.44 | 105.27 | 92.35 |
| Copies and memory fills | 0.63 | 0.10 | 0.62 | 0.10 |
| All other device work | 46.33 | 37.36 | 62.53 | 38.07 |
| Overlap correction | -85.57 | -49.06 | -107.87 | -49.96 |
| Gaps between device operations | 12.00 | 37.82 | 12.80 | 40.74 |
| Traced interval | 1,544.32 | 1,526.67 | 1,480.48 | 1,583.67 |

The later capture checks that `gv535` actually used MMA for all 960 pairs. The two captures used different fork builds and visits. Only the paired `fq527` versus `gv535` run in the [matched results](#testing-the-largest-gaps) measures the effect of changing one-token selection. Its ordinary decode estimate includes the error from subtracting two requests. The [fixed comparisons](throughput.md#what-accounts-for-the-gains) measure generation separately.

**Remaining DeepSeek V4 Flash time on GB10 after the additional ports.** These are two further one-output traces per runtime. Use the unprofiled comparisons above for the gap. Each GPU activity contributes once. A fused operation can move work between rows. The correction subtracts concurrent time. The time outside GPU activity includes profiler overhead.


| Operation | ic524 ms | llmp ms | Difference ms |
| --- | ---: | ---: | ---: |
| IQ2_XXS gate | 3,006.36 | 2,312.96 | +693.40 |
| HC and normalization | 928.58 | 659.22 | +269.36 |
| Copies, casts and layout | 295.03 | 30.43 | +264.60 |
| Few-row products | 59.33 | 0.00 | +59.33 |
| Other elementwise work and rotation | 126.90 | 71.37 | +55.53 |
| Other device work | 39.55 | 21.14 | +18.41 |
| Expert reduction | 207.65 | 203.33 | +4.32 |
| Row access and routing | 80.54 | 87.68 | -7.14 |
| Query normalization and rotation | 277.91 | 293.57 | -15.66 |
| Expert down | 2,671.44 | 2,688.23 | -16.80 |
| Indexing and compression | 87.27 | 109.69 | -22.42 |
| Up projection and clamped activation | 2,328.16 | 2,353.78 | -25.61 |
| Library products | 183.26 | 226.56 | -43.30 |
| Attention and mask work | 863.74 | 958.48 | -94.74 |
| Dense projections and packing | 2,089.26 | 2,330.10 | -240.84 |
| Overlap correction | -44.76 | -22.60 | -22.16 |
| Outside device work | 159.26 | 84.69 | +74.56 |
| Traced first response | 13,359.50 | 12,408.65 | +950.84 |

The fork now runs 672 long gate and up pairs and 672 dedicated down projections. It only needs the last layer's final output after the final checkpoint boundary. Both runtimes use width 64 and sparse attention. Both gate products launch 256 threads per block. The gate in ic524 uses 254 registers per thread with a zero-byte stack frame. The llmp kernel uses the two-block launch bound in 0021 and compiles with 128 registers per thread and a 40-byte frame. The figures come from cuobjdump on the same binaries. They suggest a scheduling difference but do not tell us how many blocks ran concurrently. The HC row here includes the fork's separate mixing projection and its conversion, and the adjacent normalization after the input reduction. The reduction row includes the addition of the shared branch before HC. These operations are inside larger kernels in llmp. This is a regrouping of device time. Do not add it to the breakdown for the earlier build.

## Saving state during prefill

The server can save state on completion requests with active sliding-window attention (SWA) or limited rollback. See `tools/server/server-context.cpp` at `do_checkpoint` and `create_checkpoint`. A cold prompt with `cache_prompt=false` and `--cache-ram 0` still takes this path. The default `--ctx-checkpoints` is 32. The server breaks a prompt with four plus one microbatch left and again with four left, subject to batch and history constraints. At batch 2048 and microbatch 512 a 4096-token cold prompt is submitted as 2048, 1532, 512 and 4. At 4096/4096 it becomes 4092 and 4. Fixed-batch runs omit this server work.

Change only `--ctx-checkpoints` to zero on the same combined binary. Match against llmp in the same run. Each visit starts a server, warms it with a distinct prompt and times one output and then a longer response on separate cold prompts. Rotate the three arms and mirror them in each of two blocks, four visits to each. Use F16 KV and one slot. The prompt has 4096 tokens unless the table says otherwise. Batch is 2048 up to microbatch 512 and 4096 at 4096. Match llmp's prefill chunk to the microbatch. Check `history_rows = 0`, `speculation=false`, no drafted tokens and zero cached tokens in the llmp logs. The arms use the same prompt IDs at each position in the comparison.

Prefill is the prompt length divided by one-output wall time, using geometric means. Time saved is default minus off. Residual is off minus llmp, so a negative residual means the control finished earlier. The share of the gap uses elapsed times. Brackets show the two block differences.

| Device, model and trial | Microbatch | Default t/s | Off t/s | llmp t/s | Saved ms [blocks] | Residual ms | Gap removed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GB10 B Qwen3.8 Flash Next IQ3_XXS `ij434` | 4096 | 1,320.32 | 1,348.14 | 1,790.35 | 64.0 [+59.1 to +68.9] | +750.4 | 7.9% |
| GB10 B Qwen4 35B Q8_0 `w420` | 4096 | 3,722.60 | 3,871.36 | 4,469.82 | 42.3 [+40.3 to +44.3] | +141.7 | 23.0% |
| GB10 A 31B Q4_K_XL `dq409` | 512 | 858.32 | 942.84 | 1,027.36 | 427.8 [+423.5 to +432.0] | +357.4 | 54.5% |
| GB10 A 31B Q8_0 `dq409` | 512 | 933.73 | 1,047.93 | 1,039.77 | 478.1 [+468.1 to +488.1] | -30.7 | all and more |
| GB10 A 26B Q4_K_M `gm397` | 4096 | 4,370.20 | 4,742.92 | 4,783.28 | 73.7 [+71.5 to +75.9] | +7.3 | 91.0% |
| GB10 A 26B Q8_0 `gm397` | 4096 | 4,156.99 | 4,536.64 | 4,459.41 | 82.5 [+81.4 to +83.5] | -15.6 | all and more |
| GB10 A 26B MXFP4_MOE `gm397` | 4096 | 5,096.22 | 5,602.83 | 4,775.74 | 72.7 [+70.9 to +74.4] | -126.6 | - |
| GB10 A Qwen3.5 4B Q8_0 `dq409` | 4096 | 6,589.76 | 6,948.71 | 7,539.37 | 32.1 [+28.5 to +35.7] | +46.2 | 41.0% |
| 3080 Ti 31B IQ2_XXS `gi429` | 512 | 1,180.49 | 1,339.61 | 1,362.53 | 412.1 [+388.0 to +436.3] | +51.4 | 88.9% |
| 3080 Ti 26B IQ2_M `gi429` | 256 | 3,889.50 | 4,285.65 | 4,355.23 | 97.3 [+97.0 to +97.7] | +15.3 | 86.4% |
| 4080 SUPER 31B IQ2_M `gi429` | 512 | 1,383.44 | 1,712.12 | 1,760.61 | 568.4 [+562.7 to +574.1] | +65.9 | 89.6% |
| 4080 SUPER 31B IQ3_XXS `gi429` | 512 | 1,518.43 | 1,906.40 | 1,957.50 | 549.0 [+526.5 to +571.7] | +56.1 | 90.7% |
| 4080 SUPER 26B IQ3_S `gi429` | 512 | 6,243.08 | 7,755.39 | 6,721.51 | 127.9 [+118.5 to +137.5] | -81.2 | all and more |

One output and a full request measure different things. The following wall times include the queue and response. Turning saves off can also change the generated sequence.

| Device and model | Outputs | Default ms | Off ms | llmp ms | llmp build |
| --- | ---: | ---: | ---: | ---: | ---: |
| GB10 B Qwen3.8 Flash Next IQ3_XXS | 33 | 4,034.0 | 3,969.6 | 3,207.0 | `3c1be7502` |
| GB10 B Qwen4 35B Q8_0 | 33 | 1,718.9 | 1,679.5 | 1,581.5 | `5d2c3dac4` |
| GB10 A 31B Q4_K_XL | 17 | 6,325.7 | 5,905.1 | 5,480.1 | `5d2c3dac4` |
| GB10 A 31B Q8_0 | 17 | 6,789.2 | 6,327.8 | 6,369.1 | `5d2c3dac4` |
| GB10 A 26B Q4_K_M | 17 | 1,241.7 | 1,174.4 | 1,194.1 | `5d2c3dac4` |
| GB10 A 26B Q8_0 | 17 | 1,316.6 | 1,238.5 | 1,277.3 | `5d2c3dac4` |
| GB10 A 26B MXFP4_MOE | 33 | 1,375.1 | 1,305.0 | 1,418.2 | `5d2c3dac4` |
| GB10 A Qwen3.5 4B Q8_0 | 33 | 1,300.9 | 1,267.1 | 1,237.2 | `5d2c3dac4` |
| 3080 Ti 31B IQ2_XXS | 33 | 4,171.9 | 3,782.7 | 3,711.1 | `5d2c3dac4` |
| 3080 Ti 26B IQ2_M | 33 | 1,253.5 | 1,158.8 | 1,149.6 | `5d2c3dac4` |
| 4080 SUPER 31B IQ2_M | 33 | 3,623.2 | 3,089.0 | 3,032.5 | `5d2c3dac4` |
| 4080 SUPER 31B IQ3_XXS | 33 | 3,471.3 | 2,901.9 | 2,809.2 | `5d2c3dac4` |
| 4080 SUPER 26B IQ3_S | 33 | 891.7 | 752.1 | 804.8 | `5d2c3dac4` |

## Qwen prefill precision

The initial Qwen4 trial kept two large intermediate buffers in F32. llmp can keep four internal hyperconnection (HC) residual streams in BF16 while doing the arithmetic in F32. It can also write each routed expert's down projection in BF16 when only the combine operation reads it. Both reduce memory traffic. See `hc_bf16_residual` and `bf16_moe_down` in llmp's `src/planner/fusions.cc` and `src/kernels/ggml/lower.cc`. The earlier trial of BF16 expert output alone left the HC storage choice unresolved.

We varied llmp itself using the same prompts as the checkpoint comparison on each device. Each row uses four visits in two mirrored blocks. The ordinary and F32 state rows compare with ordinary llmp. The policy control enables the diagnostic planner options without disabling a pattern. Use this control for the next four rows. The last row also changes the recurrent state to F32. The debug plans ran separately. Counts are occurrences in the printed plans, including duplicates. The time column is the client time for one output in ms. Brackets show the two block differences from control.

| Device and model | llmp setting | Time ms | Change ms [blocks] | Prefill t/s | Full request ms | Plan counts, down / HC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GB10 B Qwen4 35B Q8_0 | Ordinary | 915.92 | - | 4,472.01 | 1,575.28 | 80 / 312 |
| GB10 B Qwen4 35B Q8_0 | F32 state | 914.22 | -1.70 [-4.01, +0.60] | 4,480.34 | 1,580.20 | - |
| GB10 B Qwen4 35B Q8_0 | Policy control | 914.47 | -1.45 [-1.93, -0.98] | 4,479.11 | 1,570.71 | 80 / 312 |
| GB10 B Qwen4 35B Q8_0 | Disable BF16 expert output | 966.25 | +51.79 [+47.76, +55.82] | 4,239.05 | 1,624.47 | 0 / 312 |
| GB10 B Qwen4 35B Q8_0 | Disable BF16 HC residual | 973.28 | +58.82 [+58.10, +59.53] | 4,208.43 | 1,633.44 | 80 / 0 |
| GB10 B Qwen4 35B Q8_0 | Disable both | 1,022.81 | +108.35 [+107.05, +109.65] | 4,004.65 | 1,675.95 | 0 / 0 |
| GB10 B Qwen4 35B Q8_0 | Disable both and use F32 state | 1,022.06 | +107.60 [+106.53, +108.66] | 4,007.57 | 1,687.67 | - |
| GB10 A Qwen3.5 4B Q8_0 | Ordinary | 544.22 | - | 7,526.31 | 1,249.27 | - |
| GB10 A Qwen3.5 4B Q8_0 | F32 state | 544.19 | -0.03 [-1.64, +1.57] | 7,526.73 | 1,257.09 | - |

On Qwen4 the two storage changes together saved 108.35 ms in llmp. Compare the measured pair directly with its policy control. Disabling both plus changing the recurrent state gave 1022.06 ms. For context, the combined fork without saves took 1058.03 ms in the separate comparison. The roughly 36 ms left between these controls includes other implementation differences and run variation. This comparison bounds the investigation. It cannot establish the gain or the quality of a fork port.
**Recurrent state during decode.** The llmp setting `recurrent_state_encoding` also changes work on the following tokens. For each visit subtract the one-output time from the 33-output time first, then take geometric means of those differences. This is a server estimate for the other 32 outputs, including request variability. A positive change means F32 took longer. The brackets give the range of changes across two blocks. Both pairs use llmp `5d2c3dac4` with drafting disabled.


| GB10 and model | Default ms | F32 ms | Change ms [blocks] | Change % |
| --- | ---: | ---: | ---: | ---: |
| GB10 B Qwen4 35B Q8_0 | 659.31 | 665.98 | +6.67 [+4.10, +9.22] | +1.01 |
| GB10 A Qwen3.5 4B Q8_0 | 705.05 | 712.88 | +7.84 [+4.21, +11.50] | +1.11 |

This control changed little in prefill. For Qwen4 the extra 6.67 ms for 32 outputs is of the same order as the [update kernel time difference](execution-rules.md#what-overlaps-during-decode). The intervention includes any changes in how the engine reads and writes state. It does not isolate kernel arithmetic. Do not subtract it again from the reply gap or apply it to Qwen3.8.

## Where the time went

We traced the same prompts in separate Nsight Systems sessions. Each row averages two one-output requests per arm. Transfers are CUDA device-to-host copies. A mapped kernel can also write host memory. Pin time is CPU time in CUDA host registration and release outside recorded GPU work. GPU idle includes all waits in that request span, including this part of pin time. Kernel time sums durations and can include overlap. Do not sum the columns or substitute profiled rates for the timing runs.

`common_prompt_checkpoint::update_tgt` sizes a fresh host buffer. `llama_state_seq_get_data_ext` waits for queued work before the save. The CUDA batch-copy path in `ggml/src/ggml-cuda/batch-copy.cu` then registers the host span, transfers the state, synchronizes and releases the mapping. On both RTX cards the full 31B checkpoints accounted for 1600 MiB of extra transfers on each 4096-token request. The remaining 1 MiB is the vocabulary output. The 26B cases transferred 400 MiB extra.

| Device and model | MiB default / off | Pin ms default / off | Copy ms default / off | GPU idle ms default / off | Kernel ms default / off / llmp |
| --- | ---: | ---: | ---: | ---: | ---: |
| GB10 B Qwen3.8 Flash Next IQ3_XXS | 113.5 / 0.9 | 16.3 / 0.0 | 2.1 / 0.0 | 58.3 / 37.2 | 3,038.7 / 2,997.0 / 2,264.7 |
| GB10 B Qwen4 35B Q8_0 | 64.0 / 0.9 | 9.2 / 0.0 | 1.2 / 0.0 | 41.7 / 32.6 | 1,064.0 / 1,030.1 / 924.7 |
| GB10 A 31B Q4_K_XL | 1,601.0 / 1.0 | 233.1 / 0.0 | 30.2 / 0.0 | 326.0 / 26.9 | 4,383.9 / 4,302.1 / 3,896.8 |
| GB10 A 26B MXFP4_MOE | 201.0 / 1.0 | 31.4 / 0.0 | 3.8 / 0.0 | 89.4 / 47.8 | 716.2 / 681.0 / 825.3 |
| GB10 A Qwen3.5 4B Q8_0 | 51.2 / 0.9 | 7.9 / 0.0 | 1.0 / 0.0 | 34.8 / 24.4 | 584.7 / 562.2 / 534.8 |
| 3080 Ti 31B IQ2_XXS | 1,601.0 / 1.0 | 264.6 / 0.0 | 64.6 / 0.0 | 351.4 / 23.2 | 3,060.3 / 3,036.5 / 2,929.8 |
| 3080 Ti 26B IQ2_M | 401.0 / 1.0 | 62.1 / 0.0 | 16.2 / 0.0 | 110.5 / 30.7 | 933.9 / 933.3 / 871.7 |
| 4080 SUPER 31B IQ2_M | 1,601.0 / 1.0 | 375.2 / 0.0 | 67.7 / 0.0 | 505.0 / 39.3 | 2,380.6 / 2,345.3 / 2,284.2 |
| 4080 SUPER 31B IQ3_XXS | 1,601.0 / 1.0 | 344.0 / 0.0 | 67.3 / 0.1 | 477.4 / 37.0 | 2,121.9 / 2,101.7 / 2,042.5 |
| 4080 SUPER 26B IQ3_S | 401.0 / 1.0 | 100.3 / 0.0 | 17.4 / 0.0 | 169.3 / 30.5 | 503.5 / 492.5 / 580.1 |

On Qwen3.5, changing llmp's recurrent state to F32 moved the one-output request by just -0.03 ms. On the separate traces the fork with saves off spent an extra 18.9 ms idle on the GPU and an extra 27.8 ms busy. Look at the elementwise adds and the chunked recurrent path before changing the state format. The measurements leave a prefill gap even with no checkpoint overhead.

**GB10 A, Gemma 4 31B Q4_K_XL.** In the earlier `dq409` trial a large gap survived the checkpoint control. The later [paired comparison](#testing-the-largest-gaps) uses `gv535`. The following times in ms sum GPU kernel durations for a 4096-token prompt with one output. Each column averages two traced requests. Products and attention include their separate reduction kernels on the fork. llmp can combine steps differently. These sums locate the remaining work. They can overlap with copies or other kernels and cannot predict a change in wall time.

| Work | Fork with checkpoints off | llmp | Extra kernel ms in fork |
| --- | ---: | ---: | ---: |
| Matrix products | 3,454.2 | 3,215.1 | +239.1 |
| Attention | 402.4 | 227.9 | +174.5 |
| Q8_1 packing | 125.9 | 99.8 | +26.0 |
| Other | 319.6 | 354.0 | -34.3 |
| Total | 4,302.1 | 3,896.8 | +405.3 |

The fork ran 400 attention calls at head width 256 and 80 at width 512. llmp used Forward and ForwardSplitD. Quantized matrix products span Q4_K, Q5_K and Q6_K. A trial that changes only Q4_K cannot claim the whole difference.

**GB10 B, Qwen3.8 Flash Next IQ3_XXS.** The initial `ij434` combination took 750 ms longer than llmp on a 4096-token prompt at microbatch 4096 with fork checkpoints off. See the [later controls](#testing-the-largest-gaps) for the effect of the new expert and HC paths. The kernel sums differ by 732 ms. We grouped both one-output traces by kernel symbol and the quantized product types in the template arguments. Each launch belongs to a single row. The numbers describe how each runtime implemented the prompt. Fused work can move between rows. For example, llmp's paired up kernel also gates and packs the result, while the fork launches separate operations.

| Operation | Launches fork / llmp | `ij434` off, ms | llmp, ms | Difference, ms |
| --- | ---: | ---: | ---: | ---: |
| IQ4_NL down | 47 / 48 | 413.6 | 224.5 | +189.1 |
| Standalone gating and broadcast | 202 / 37 | 122.2 | 1.4 | +120.9 |
| HC kernels and standalone RMS norm | 304 / 284 | 428.2 | 318.6 | +109.6 |
| IQ2_S and IQ3_S gate and up | 94 / 96 | 597.5 | 525.8 | +71.7 |
| Standalone Q8_1 packing | 583 / 445 | 258.9 | 189.4 | +69.5 |
| Expert IDs and reduction | 189 / 144 | 172.6 | 103.7 | +68.9 |
| Q6_K | 200 / 201 | 461.5 | 409.8 | +51.7 |
| Q8_0 tiles | 242 / 245 | 206.6 | 156.3 | +50.3 |
| Gated DeltaNet | 36 / 36 | 83.0 | 66.5 | +16.5 |
| Library matrix products | 238 / 240 | 115.3 | 106.3 | +9.0 |
| Attention, QSA and indexer | 24 / 48 | 57.7 | 98.0 | -40.3 |
| Other kernels | 1036 / 669 | 79.8 | 64.4 | +15.4 |
| Total | 3195 / 2493 | 2,997.0 | 2,264.7 | +732.3 |

The GGUF label hid a mix of types. The fork ran 92 IQ2_S and two IQ3_S products at tile width 80 and 47 IQ4_NL down products at width 80. llmp ran 48 gate products at width 64, 48 paired up products and 48 dedicated IQ4_NL down kernels. The last layer can use a different route in the fork. Counts differ across runtimes, so the comparison covers each full prompt. The HC group includes all `rms_norm_f32` calls in the fork. Other norms and projections can be part of other kernels. QSA is sparse attention. These costs motivate [combined trials](throughput.md#what-accounts-for-the-gains) and give no independent speed credit.

**Which Q6_K products account for the difference?** Split the Q6_K totals above by grid and fusion signature. Both sides use 128 by 128 tiles for the wide ordinary products. A grid of 640 blocks at 4096 tokens is 32 column tiles by 20 row tiles, which gives 2560 output rows. The [separate graph check](execution-rules.md#completed-plan-examples) on this checkpoint gives the same count of products by weight shape. It identifies 36 recurrent output and 12 attention output projections with 6144 inputs and 2560 outputs. The 512-output case uses a different grid in the fork. Count a fused gate and up once.


| Q6_K input / output rows | Launches fork / llmp | Fork ms | llmp ms | Difference ms |
| --- | ---: | ---: | ---: | ---: |
| 6144 / 2560 | 48 / 48 | 139.67 | 109.33 | +30.33 |
| 2560 / 10240 | 35 / 35 | 146.59 | 134.32 | +12.27 |
| 2560 / 6144 | 35 / 35 | 86.27 | 80.51 | +5.76 |
| 2560 / 12288 | 12 / 12 | 60.26 | 55.15 | +5.11 |
| 2560 / 512 | 24 / 24 | 4.86 | 5.33 | -0.47 |
| 2560 / 640 paired | 46 / 47 | 23.85 | 25.12 | -1.28 |

The 48 output products account for 30.33 ms of the 51.73 ms difference. The earlier `qd488` trial changes ordinary Q6_K products as a group. It skips fused gates, which already took slightly less total time in the fork on one fewer call. The [three Q6_K screens](throughput.md#what-accounts-for-the-gains) found no prefill gain from that trial. A narrower comparison would hold the other products fixed and check whether the 6144-input reader actually runs. This timing difference bounds the value of matching the donor time in that capture. It gives no new credit in the combined result.

## When llmp saves state

There are three distinct events in llmp. These source paths refer to `3c1be7502`.

- A literal token array in `src/runtime/service_cohort.cc` gives the runtime zero for both the stable turn boundary and the shared prefix boundary. There is no turn or shared-prefix capture for that request. The live slot still holds state.
- A rendered chat in `src/runtime/llm.cc` can have both boundaries. With checkpointing enabled, `src/runtime/llm_prompt.cc` can stop prefill at a reusable prefix or a stable turn. It avoids taking a shared checkpoint it already has. The shared save covers the occupied state at that prefix. A turn save settles pending work and selects live ranges that further generation can overwrite. See `MutableCheckpointRanges` in `src/engine/slot_lifecycle.cc`.
- Spilling a conversation for restart has a separate persistence path. A worker in `src/runtime/state_keeper.h` handles restart records. In our one-slot tests the final conversation spilled as the server shut down.

Capture itself overlaps some work. `CheckpointFile::CaptureWriteBehind` in `src/engine/checkpoint_file.cc` uses up to two staging windows. It can hash and write the previous range while copying the next one. A single window serializes the transfers and writes. Capture waits for the final write before prefill continues. The fork has no equivalent overlap in the measured save path.

These traces separate copies inside the four raw requests from copies after the last response. The intervening gaps had no device-to-host traffic. llmp reported a spill at shutdown. The post-response bytes do not count toward the request times.

| Device and model | llmp build | Bytes for one / multiple outputs | After last response, MiB |
| --- | ---: | ---: | ---: |
| GB10 B Qwen4 35B Q8_0 | `5d2c3dac4` | 4 / 132 | 182.0 |
| GB10 A 26B MXFP4_MOE | `5d2c3dac4` | 4 / 260 | 500.0 |
| GB10 A Qwen3.5 4B Q8_0 | `5d2c3dac4` | 4 / 260 | 178.0 |
| 3080 Ti 31B IQ2_XXS | `3c1be7502` | 4 / 260 | 1,560.0 |
| 3080 Ti 26B IQ2_M | `3c1be7502` | 4 / 260 | 400.0 |

To exercise reuse we sent the same four chat requests to the trial and llmp. A system message supplied 38 station readings and the user supplied 88 more. We then continued with the answer 4 and another question, repeated the continuation, and changed the user message under the same system message. We requested greedy output with thinking disabled and a limit of eight generated tokens. Drafting stayed off. This is a check of what the servers save and restore. The two templates can differ and the first request includes cold startup work. These traces do not compare chat speed.

| Device, model and trial | Chat input tokens, llmp vs fork | Reused tokens, llmp | Reused tokens, fork | First chat MiB, llmp / fork | Equal replies |
| --- | ---: | ---: | ---: | ---: | ---: |
| GB10 B Qwen4 35B Q8_0 `w420` | 2032 / 2056 / 2056 / 652 | 0 / 2033 / 2051 / 0 | 0 / 2033 / 2052 / 626 | 46.7 / 128.1 | 4/4 |
| GB10 A 26B MXFP4_MOE `gm397` | 2020 / 2042 / 2042 / 640 | 0 / 2013 / 2035 / 612 | 0 / 2016 / 2041 / 611 | 620.7 / 321.5 | 4/4 |
| GB10 A Qwen3.5 4B Q8_0 `dq409` | 2020 / 2042 / 2042 / 640 | 0 / 2013 / 2035 / 612 | 0 / 2016 / 2038 / 612 | 95.2 / 102.4 | 4/4 |
| 3080 Ti 31B IQ2_XXS `dg448` | 2020 / 2042 / 2042 / 640 | 0 / 2013 / 2035 / 612 | 0 / 2016 / 2041 / 611 | 1,882.7 / 2,081.1 | 4/4 |
| 3080 Ti 26B IQ2_M `gi429` | 2020 / 2042 / 2042 / 640 | 0 / 2013 / 2035 / 612 | 0 / 2016 / 2041 / 611 | 470.7 / 521.5 | 4/4 |

On both 3080 Ti checkpoints llmp identified the two continuation hits as turn checkpoints and the last hit as a shared prefix. The 31B run copied 1882.7 MiB to the host inside the first chat request. The first turn file occupied about 1203 MiB. Total traffic also includes the separate prefix save and other copies. The 31B raw one-output request transferred only four bytes inside the request on the same llmp build. A proposal to reduce the fork's save cost must preserve reuse and rollback.

## Preparing the buffer earlier

A scratch timing probe changes when the host buffer is prepared. The first test compares the default, ordinary copies after mapped registration declines, touching one byte per host page before waiting for the GPU, and disabling checkpoints. The second test replaces the fallback arm with registration of the destination before that wait. This lets host memory work overlap the preceding GPU work. It keeps the same prompt splits, serialized state and rollback path. The idea follows llmp's prefill lookahead in `src/engine/prefill_lookahead.h` and pinned transfers in `src/engine/slot_lifecycle.cc` at `3c1be7502`. These are local probes. No llmp code was copied.

Use four visits to each arm in two mirrored blocks. Rates are prefill tokens/s. Compare within a row. An extra nine-output request after the first pair changes one token after a shared prefix. Check that the server restores the checkpoint, count reused tokens, and compare all nine output sequences with the default binary. Differences on the cold prompts can follow from changed prompt boundaries.

| Device, model and trial | Default | Fallback | Touch | Pin early | Off | Reused tokens | Changed sequences, touch / early / off |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GB10 A 26B MXFP4_MOE `gm397` | 5,108.5 | 5,073.8 | 5,243.7 | - | 5,621.2 | 4093 | 0 / - / 5 |
| GB10 A Qwen3.5 4B Q8_0 `dq409` | 6,626.0 | 4,269.9 | 6,656.2 | - | 6,984.9 | 4092 | 0 / - / 1 |
| 3080 Ti 31B IQ2_XXS `gi429` | 1,189.0 | 1,125.1 | 1,246.1 | - | 1,334.8 | 3579 | 0 / - / 4 |
| 3080 Ti 26B IQ2_M `gi429` | 3,882.6 | 3,706.5 | 4,056.4 | - | 4,287.3 | 3835 | 0 / - / 3 |
| 4080 SUPER 31B IQ2_M `gi429` | 1,363.6 | 1,364.9 | 1,497.8 | - | 1,708.4 | 3579 | 0 / - / 2 |
| 4080 SUPER 31B IQ3_XXS `gi429` | 1,514.9 | 1,482.1 | 1,618.8 | - | 1,909.3 | 3579 | 0 / - / 1 |
| 4080 SUPER 26B IQ3_S `gi429` | 6,120.3 | 5,939.9 | 6,611.3 | - | 7,783.7 | 3579 | 0 / - / 5 |
| GB10 A 26B MXFP4_MOE `gm397` | 5,117.0 | - | 5,258.2 | 5,307.6 | 5,625.3 | 4093 | 0 / 0 / 5 |
| GB10 A Qwen3.5 4B Q8_0 `dq409` | 6,620.6 | - | 6,700.9 | 6,691.0 | 6,985.3 | 4092 | 0 / 0 / 1 |
| 3080 Ti 31B IQ2_XXS `dg448` | 1,200.3 | - | 1,265.4 | 1,287.5 | 1,353.4 | 3579 | 0 / 0 / 4 |
| 3080 Ti 26B IQ2_M `gi429` | 3,875.1 | - | 4,033.5 | 4,094.5 | 4,283.8 | 3835 | 0 / 0 / 3 |
| 4080 SUPER 31B IQ2_M `dg448` | 1,382.5 | - | 1,484.1 | 1,568.8 | 1,713.5 | 3579 | 0 / 0 / 2 |
| 4080 SUPER 31B IQ3_XXS `dg448` | 1,515.7 | - | 1,602.0 | 1,701.3 | 1,916.4 | 3579 | 0 / 0 / 1 |
| 4080 SUPER 26B IQ3_S `gi429` | 6,115.6 | - | 6,336.7 | 6,939.4 | 7,681.9 | 3579 | 0 / 0 / 5 |

This measures preparation on a cold text request. It does not qualify an allocator, memory limits, multiple slots, partial offload or rollback across different cache layouts. Never count the checkpoint-off time as a deliverable gain.

## Checkpoint work between turns

The server needs the state at a specific token, before processing the next batch. Recurrent updates and sliding windows can overwrite it. Delaying the first read of that live state until after generation would save the wrong state. We tried moving other work past the response.

- **Prepare.** After a response, register empty host buffers for the next request using the sizes just observed. Hand a ready buffer to the normal save and release the registration after use. If one is missing or too small, the server takes the ordinary path. This needs no second copy of the checkpoint. The first request starts without a pool.
- **Host.** Save to pinned host buffers at the normal boundary. After the response, copy the bytes to pageable memory and release the staging slots. A synchronous control makes the same second copy during the request.
- **Device.** Copy the tensors to separate device memory at the boundary. After the response, transfer the frozen data to the host. This avoids holding live state across generation but needs free device memory. We reserve this test for GB10.

These are scratch experiments on one slot. The first uses the server's own checkpoint vectors. The copy experiments keep process-local references for the life of the server. They cannot be exported or used to test saving a slot to disk. None changes how the fork handles requests by default.

For each method we checked a separate untimed visit against a synchronous snapshot at the same boundary. Each retained visit had matching bytes on that check, the same output tokens and cache counts as the control, and a successful restore. A timing visit starts a new server, sends a cold 4096-token warmup, a second prompt for one output and a third for the requested outputs. After the third response the client sends a changed prompt for nine outputs. It keeps the prefix through the selected save and forces rollback. The two lead-in requests allow buffer preparation to finish. This isolates the cost on a returning turn.

All times below are in ms. A slash separates the ordinary server on the same trial build from the experiment. Reply is the third request, averaged over four visits in two mirrored blocks. Work is the mean background time after that response. Pair is the third request through the end of the fourth, less the planned pause. Each pause has two matched visits. For Host and Device the client waits for the frozen copy to finish if the pause is too short. Prepare permits immediate entry. The wait includes signaling and any delay in the server. Only compare within a row. Variation across prompts and runs also affects the two columns.

| Device, model and trial | Method | Staging MiB | First request | Reply | Work | Pair, no pause | Pair, 250 ms pause | Reused |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GB10 B Qwen4 35B Q8_0 `w420` | Prepare | 63 | 1,600.6 / 1,600.8 | 1,714.1 / 1,709.9 | 9.3 | 1,931.3 / 1,923.8 | 1,933.0 / 1,919.8 | 4092 |
| GB10 B Qwen4 35B Q8_0 `w420` | Host | 63 | 1,600.1 / 1,592.7 | 1,713.5 / 1,706.0 | 11.9 | 1,927.4 / 1,924.9 | 1,933.6 / 1,912.0 | 4092 |
| GB10 B Qwen4 35B Q8_0 `w420` | Device | 63 | 1,600.1 / 1,591.7 | 1,713.5 / 1,704.7 | 161.0 | 1,927.4 / 1,961.6 | 1,933.6 / 2,040.3 | 4092 |
| GB10 A 26B MXFP4_MOE `gm397` | Prepare | 400 | 1,610.3 / 1,610.4 | 1,790.2 / 1,727.6 | 61.2 | 2,223.0 / 2,159.7 | 2,220.6 / 2,096.8 | 3579 |
| GB10 A 26B MXFP4_MOE `gm397` | Host | 400 | 1,613.2 / 1,551.1 | 1,795.1 / 1,715.3 | 74.9 | 2,233.2 / 2,150.5 | 2,227.5 / 2,076.1 | 3579 |
| GB10 A 26B MXFP4_MOE `gm397` | Device | 400 | 1,613.2 / 1,553.3 | 1,795.1 / 1,720.7 | 79.7 | 2,233.2 / 2,175.2 | 2,227.5 / 2,088.9 | 3579 |
| GB10 A Qwen3.5 4B Q8_0 `dq409` | Prepare | 50 | 938.6 / 937.5 | 1,277.9 / 1,271.1 | 8.7 | 1,486.6 / 1,477.5 | 1,487.8 / 1,474.0 | 4092 |
| GB10 A Qwen3.5 4B Q8_0 `dq409` | Host | 50 | 941.8 / 931.4 | 1,281.6 / 1,268.4 | 10.3 | 1,491.8 / 1,477.4 | 1,491.2 / 1,469.6 | 4092 |
| GB10 A Qwen3.5 4B Q8_0 `dq409` | Device | 50 | 941.8 / 932.3 | 1,281.6 / 1,271.3 | 344.8 | 1,491.8 / 1,733.9 | 1,491.2 / 1,651.8 | 4092 |
| 3080 Ti 26B IQ2_M `gi429` | Prepare | 400 | 1,424.1 / 1,411.8 | 1,398.0 / 1,263.0 | 152.8 | 1,737.0 / 1,646.4 | 1,795.2 / 1,503.2 | 3835 |
| 3080 Ti 26B IQ2_M `gi429` | Host | 400 | 1,435.5 / 1,383.6 | 1,390.6 / 1,232.5 | 218.4 | 1,807.6 / 1,652.4 | 1,745.3 / 1,436.2 | 3835 |
| 3080 Ti 31B IQ2_XXS `dg448` | Prepare | 1,600 | 3,970.5 / 3,978.6 | 4,354.3 / 3,985.2 | 476.0 | 5,692.5 / 5,345.9 | 5,675.2 / 5,080.4 | 3579 |
| 3080 Ti 31B IQ2_XXS `dg448` | Host | 1,600 | 4,071.9 / 3,846.2 | 4,455.6 / 3,892.7 | 845.3 | 5,590.7 / 5,541.5 | 6,090.2 / 5,336.8 | 3579 |
| 4080 SUPER 26B IQ3_S `gi429` | Prepare | 400 | 865.6 / 857.7 | 885.8 / 808.6 | 72.0 | 1,159.9 / 1,106.0 | 1,179.4 / 1,015.5 | 3579 |
| 4080 SUPER 26B IQ3_S `gi429` | Host | 400 | 873.9 / 821.1 | 901.1 / 783.7 | 110.1 | 1,208.5 / 1,100.6 | 1,197.5 / 1,001.8 | 3579 |
| 4080 SUPER 31B IQ2_M `dg448` | Prepare | 1,600 | 3,316.3 / 3,309.9 | 3,634.8 / 3,228.3 | 409.3 | 4,758.4 / 4,396.6 | 4,708.0 / 4,127.1 | 3579 |
| 4080 SUPER 31B IQ2_M `dg448` | Host | 1,600 | 3,358.6 / 3,080.4 | 3,637.5 / 3,163.5 | 612.0 | 4,694.7 / 4,459.7 | 4,686.5 / 4,253.4 | 3579 |
| 4080 SUPER 31B IQ3_XXS `dg448` | Prepare | 1,600 | 3,018.5 / 3,119.3 | 3,452.7 / 3,031.0 | 406.7 | 4,501.2 / 4,147.0 | 4,583.3 / 3,951.4 | 3579 |
| 4080 SUPER 31B IQ3_XXS `dg448` | Host | 1,600 | 3,109.9 / 2,877.3 | 3,465.2 / 2,959.3 | 623.7 | 4,531.9 / 4,238.2 | 4,509.9 / 4,067.5 | 3579 |

Staging is the largest prepared pool observed at a turn boundary, the allocated pinned pool or the maximum pending device payload. It excludes the checkpoint itself and the server's other allocations. A 250 ms pause can hide at most 250 ms of a pending copy. Do not interpret the difference between the two pair columns as a measurement of the work hidden. The prompts also differ.

| Device and model | Same host copy before / after reply, ms to reply | Remaining wait, 0 / 250 ms pause | Background work ms |
| --- | ---: | ---: | ---: |
| GB10 B Qwen4 35B Q8_0 | 1,711.6 / 1,706.0 | 13.4 / 0.2 | 11.9 |
| GB10 A 26B MXFP4_MOE | 1,792.0 / 1,715.3 | 75.8 / 0.2 | 74.9 |
| GB10 A Qwen3.5 4B Q8_0 | 1,277.9 / 1,268.4 | 10.7 / 0.2 | 10.3 |
| 3080 Ti 26B IQ2_M | 1,419.8 / 1,232.5 | 217.6 / 0.1 | 218.4 |
| 3080 Ti 31B IQ2_XXS | 4,740.0 / 3,892.7 | 841.4 / 601.6 | 845.3 |
| 4080 SUPER 26B IQ3_S | 903.1 / 783.7 | 112.1 / 0.3 | 110.1 |
| 4080 SUPER 31B IQ2_M | 3,812.6 / 3,163.5 | 591.4 / 385.5 | 612.0 |
| 4080 SUPER 31B IQ3_XXS | 3,621.7 / 2,959.3 | 582.2 / 418.2 | 623.7 |

For the 3080 Ti with Gemma 4 31B IQ2_XXS, moving the second copy left about 845 ms of background work. With no pause, the two-turn mean improved by just 49 ms despite a 563 ms reduction in reply time. On the 26B IQ2_M model the worker needed about 218 ms. This makes the size of the snapshot as important as the length of the idle period.
On GB10 A with Gemma 4 26B MXFP4_MOE at microbatch 4096, the branch reused 4093 tokens directly from the live cache. The control made four saves and no restore. We excluded both attempts from this rollback comparison. A completed save alone cannot establish that restoring a deferred checkpoint works.

## Consecutive chat turns

We also ran the four [structured messages](#when-llmp-saves-state) from a fresh server. The first turn has no prior opportunity to prepare a buffer. Each arm used the same messages, reply content, finish reasons and reported token counts. The four-turn time runs from the first send to the last response. It subtracts the three planned pauses and keeps any additional wait. Each pause used two mirrored visits. Idle only waits 20 ms after a response, then checks for an incoming request before preparing each empty buffer. A registration already in flight can overlap the next request. A branch can use a surviving prefix without restoring a saved snapshot.

| Device and model | Method | First reply | Four turns, no pause | Four turns, 250 ms pauses | Restores per visit | Matched saves per check |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GB10 B Qwen4 35B Q8_0 | Prepare | 999.1 / 1,001.1 | 1,439.3 / 1,451.0 | 1,435.6 / 1,392.1 | 2 | 8 |
| GB10 B Qwen4 35B Q8_0 | Host | 999.1 / 980.6 | 1,439.3 / 1,433.1 | 1,435.6 / 1,357.7 | 2 | 8 |
| GB10 B Qwen4 35B Q8_0 | Device | 999.1 / 984.7 | 1,439.3 / 3,855.4 | 1,435.6 / 3,054.3 | 2 | 8 |
| GB10 B Qwen4 35B Q8_0 | Idle only | 1,002.6 / 1,002.9 | 1,442.9 / 1,443.1 | 1,443.1 / 1,391.4 | 2 | 8 |
| GB10 A 26B MXFP4_MOE | Prepare | 747.4 / 746.0 | 1,277.3 / 1,343.5 | 1,279.4 / 1,153.5 | 1 | 9 |
| GB10 A 26B MXFP4_MOE | Host | 747.4 / 697.5 | 1,277.3 / 1,354.6 | 1,279.4 / 1,132.4 | 1 | 9 |
| GB10 A 26B MXFP4_MOE | Device | 747.4 / 703.7 | 1,277.3 / 1,281.5 | 1,279.4 / 1,037.6 | 1 | 9 |
| GB10 A Qwen3.5 4B Q8_0 | Prepare | 361.2 / 360.3 | 665.6 / 675.3 | 672.6 / 627.4 | 3 | 8 |
| GB10 A Qwen3.5 4B Q8_0 | Host | 361.2 / 344.3 | 665.6 / 662.1 | 672.6 / 600.6 | 3 | 8 |
| GB10 A Qwen3.5 4B Q8_0 | Device | 361.2 / 347.9 | 665.6 / 2,185.3 | 672.6 / 1,899.6 | 3 | 8 |
| GB10 A 26B MXFP4_MOE | Idle only | 749.7 / 747.3 | 1,277.9 / 1,272.0 | 1,277.2 / 1,157.1 | 1 | 9 |
| 3080 Ti 31B IQ2_XXS | Prepare | 2,099.4 / 2,106.3 | 3,802.2 / 4,204.4 | 3,766.6 / 3,450.4 | 1 | 10 |
| 3080 Ti 31B IQ2_XXS | Host | 2,099.4 / 1,822.8 | 3,802.2 / 4,548.7 | 3,766.6 / 3,893.9 | 1 | 10 |
| 3080 Ti 26B IQ2_M | Prepare | 747.5 / 773.9 | 1,322.2 / 1,444.9 | 1,195.5 / 1,111.6 | 1 | 10 |
| 3080 Ti 26B IQ2_M | Host | 747.5 / 662.2 | 1,322.2 / 1,492.5 | 1,195.5 / 984.0 | 1 | 10 |
| 3080 Ti 31B IQ2_XXS | Idle only | 2,021.4 / 2,016.9 | 3,482.9 / 3,536.3 | 3,493.8 / 3,110.7 | 1 | 10 |
| 3080 Ti 26B IQ2_M | Idle only | 677.1 / 679.4 | 1,091.3 / 1,118.4 | 1,096.3 / 957.1 | 1 | 10 |
| 4080 SUPER 31B IQ3_XXS | Prepare | 1,720.9 / 1,787.2 | 3,490.7 / 4,083.3 | 3,690.9 / 3,590.5 | 1 | 10 |
| 4080 SUPER 31B IQ3_XXS | Host | 1,720.9 / 1,548.7 | 3,490.7 / 4,253.9 | 3,690.9 / 3,604.5 | 1 | 10 |
| 4080 SUPER 26B IQ3_S | Prepare | 578.3 / 571.2 | 1,058.2 / 1,214.6 | 1,141.9 / 877.8 | 1 | 10 |
| 4080 SUPER 26B IQ3_S | Host | 578.3 / 476.6 | 1,058.2 / 1,139.4 | 1,141.9 / 774.4 | 1 | 10 |
| 4080 SUPER 31B IQ3_XXS | Idle only | 1,716.5 / 1,708.6 | 3,581.4 / 3,651.8 | 3,631.6 / 3,138.8 | 1 | 10 |
| 4080 SUPER 26B IQ3_S | Idle only | 552.3 / 565.9 | 1,114.2 / 1,127.0 | 1,079.4 / 853.3 | 1 | 10 |

We repeated the chat with a 50 ms pause to catch preparation already in progress and a one-second pause to allow more work between turns. The same four messages and checks apply.

| Device and model | Method | First reply | Four turns, 50 ms pauses | Four turns, 1 s pauses | Restores per visit | Matched saves per check |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GB10 B Qwen4 35B Q8_0 | Idle only | 1,002.7 / 1,001.3 | 1,441.6 / 1,393.9 | 1,440.4 / 1,392.9 | 2 | 8 |
| GB10 B Qwen4 35B Q8_0 | Host | 1,002.7 / 984.3 | 1,441.6 / 1,359.8 | 1,440.4 / 1,359.1 | 2 | 8 |
| GB10 A 26B MXFP4_MOE | Idle only | 747.2 / 747.6 | 1,273.7 / 1,217.7 | 1,275.4 / 1,157.2 | 1 | 9 |
| GB10 A 26B MXFP4_MOE | Host | 747.2 / 698.2 | 1,273.7 / 1,204.9 | 1,275.4 / 1,133.6 | 1 | 9 |
| 3080 Ti 31B IQ2_XXS | Idle only | 2,004.6 / 2,024.4 | 3,453.2 / 3,600.7 | 3,515.2 / 2,944.2 | 1 | 10 |
| 3080 Ti 31B IQ2_XXS | Host | 2,004.6 / 1,724.9 | 3,453.2 / 3,863.2 | 3,515.2 / 2,544.3 | 1 | 10 |
| 3080 Ti 26B IQ2_M | Idle only | 678.0 / 682.5 | 1,089.2 / 1,132.9 | 1,088.7 / 955.5 | 1 | 10 |
| 3080 Ti 26B IQ2_M | Host | 678.0 / 607.2 | 1,089.2 / 1,091.0 | 1,088.7 / 840.9 | 1 | 10 |
| 4080 SUPER 31B IQ3_XXS | Idle only | 1,796.6 / 1,788.2 | 3,699.5 / 3,867.5 | 3,943.7 / 2,801.2 | 1 | 10 |
| 4080 SUPER 31B IQ3_XXS | Host | 1,796.6 / 1,493.0 | 3,699.5 / 3,964.9 | 3,943.7 / 2,401.5 | 1 | 10 |
| 4080 SUPER 26B IQ3_S | Idle only | 568.3 / 576.9 | 1,101.6 / 1,104.7 | 1,142.8 / 880.7 | 1 | 10 |
| 4080 SUPER 26B IQ3_S | Host | 568.3 / 489.0 | 1,101.6 / 1,009.1 | 1,142.8 / 751.4 | 1 | 10 |

On GB10 A with 250 ms pauses, the device snapshot reduced the four-turn wait from 1,279.4 to 1,037.6 ms on Gemma 4 26B. It increased the wait from 672.6 to 1,899.6 ms on Qwen3.5. The latter spent 481.9 ms on average finishing the first snapshot. The device experiment allocates and frees a buffer for each snapshot. Its times include that overhead. The host and device methods must each be compared with the same model's control.

## Copying recurrent state in ranges

We checked why the device snapshot delayed some chats even with 250 ms between turns. Repeat the four messages on GB10 and change how the worker transfers the frozen ranges to the host after the reply. Serial copies one range at a time to ordinary memory. Pinned also registers the destination for the transfer. Queued uses the same registration and issues all ranges for one save on one stream before waiting once. The next message waits for all saves from the preceding turn to finish. No change to rollback points, requested content or the early copy on device.

Times are in ms. Wait is elapsed time to the fourth reply less the three planned pauses. As above, one mirrored block covers each pause. The last three columns break down the transfers after the first reply, averaged over all four visits. Pin includes registration and release. Other includes freeing device storage. The number of ranges and the total payload describe this first turn.

| Device, model and trial | Method | Wait, no pause | Wait, 250 ms | First turn ranges / MiB | Pin | Transfer | Other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GB10 A 26B MXFP4_MOE `gm397` | Ordinary server | 1,270.4 | 1,280.7 | - | - | - | - |
| GB10 A 26B MXFP4_MOE `gm397` | Serial | 1,273.7 | 1,048.7 | 100 / 319.5 | - | 63.71 | 3.71 |
| GB10 A 26B MXFP4_MOE `gm397` | Pinned | 1,264.9 | 1,043.1 | 100 / 319.5 | 52.57 | 7.09 | 3.95 |
| GB10 A 26B MXFP4_MOE `gm397` | Queued | 1,256.7 | 1,043.7 | 100 / 319.5 | 51.58 | 6.32 | 4.01 |
| GB10 A Qwen3.5 4B Q8_0 `dq409` | Ordinary server | 667.1 | 667.8 | - | - | - | - |
| GB10 A Qwen3.5 4B Q8_0 `dq409` | Serial | 2,875.4 | 2,367.7 | 96 / 100.5 | - | 772.96 | 1.49 |
| GB10 A Qwen3.5 4B Q8_0 `dq409` | Pinned | 672.9 | 609.5 | 96 / 100.5 | 17.21 | 2.45 | 1.62 |
| GB10 A Qwen3.5 4B Q8_0 `dq409` | Queued | 666.1 | 602.4 | 96 / 100.5 | 16.25 | 2.12 | 1.50 |

All arms restored state and matched the ordinary server's messages, token counts and checkpoint sizes. An untimed pass compared every frozen snapshot with a synchronous save. These figures include the worker and the cost of waiting for it. They do not estimate a background transfer on a busy server.

## Combined server with a pause

Each server had the same 250 ms pause between distinct raw prompts, including after warmup. No prompt tokens were reused. The time for the pause is outside the request. The trial column includes the kernel changes. Prepared adds next-buffer preparation on that same build. All five arms ran twice per block in two mirrored blocks. Rates are geometric means in prefill / decode tokens per second. Prepared and trial output tokens matched on all requests. Hits count prepared saves during the two timed prompts. These numbers describe a returning client with idle time.

| Device, model and trial | Outputs | Upstream | Current | Trial | Prepared | llmp | Hits | Prepared - current |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GB10 B Qwen4 35B Q8_0 `w420` | 33 | 2,400.29 / 50.39 | 2,681.35 / 51.97 | 3,736.32 / 51.83 | 3,760.83 / 51.85 | 4,300.56 / 55.07 | 8/8 | +1,079.48 / -0.12 |
| GB10 A 26B MXFP4_MOE `gm397` | 33 | 3,072.56 / 48.01 | 3,059.21 / 57.19 | 5,109.65 / 56.79 | 5,316.06 / 56.86 | 4,902.38 / 58.63 | 8/8 | +2,256.84 / -0.33 |
| 3080 Ti 31B IQ2_XXS `nc455` | 33 | 1,168.93 / 45.73 | 1,168.26 / 45.60 | 1,194.91 / 45.82 | 1,289.71 / 46.17 | 1,365.04 / 48.85 | 16/16 | +121.45 / +0.56 |
| 3080 Ti 26B IQ2_M `gi429` | 33 | 3,741.00 / 154.81 | 3,741.78 / 150.89 | 3,842.82 / 154.91 | 4,100.09 / 158.07 | 4,296.79 / 200.43 | 16/16 | +358.31 / +7.18 |
| 4080 SUPER 31B IQ2_M `nw455` | 33 | 1,362.89 / 45.87 | 1,370.22 / 44.29 | 1,389.33 / 44.99 | 1,545.01 / 48.56 | 1,741.18 / 46.83 | 16/16 | +174.78 / +4.27 |
| 4080 SUPER 31B IQ3_XXS `nc455` | 33 | 1,491.80 / 43.01 | 1,501.56 / 42.74 | 1,516.68 / 43.80 | 1,718.09 / 44.03 | 1,958.13 / 45.02 | 16/16 | +216.54 / +1.29 |
| 4080 SUPER 26B IQ3_S `gi429` | 33 | 6,003.83 / 143.35 | 5,902.47 / 167.76 | 6,236.08 / 125.84 | 7,086.35 / 142.61 | 6,599.70 / 167.28 | 16/16 | +1,183.88 / -25.15 |

| Device and model | llmp build | Full reply ms, trial / prepared / llmp | Prepared prefill % vs trial [blocks] | Prepared decode % vs trial [blocks] |
| --- | ---: | ---: | ---: | ---: |
| GB10 B Qwen4 35B Q8_0 | `5d2c3dac4` | 1,713.7 / 1,706.2 / 1,533.6 | +0.66 [+0.54, +0.77] | +0.05 [-0.90, +1.00] |
| GB10 A 26B MXFP4_MOE | `5d2c3dac4` | 1,365.1 / 1,333.3 / 1,381.3 | +4.04 [+3.96, +4.12] | +0.13 [-0.04, +0.30] |
| 3080 Ti 31B IQ2_XXS | `3c1be7502` | 4,126.4 / 3,869.1 / 3,655.7 | +7.93 [+7.79, +8.08] | +0.76 [+0.28, +1.23] |
| 3080 Ti 26B IQ2_M | `3c1be7502` | 1,273.1 / 1,201.5 / 1,113.3 | +6.69 [+6.10, +7.29] | +2.04 [+1.97, +2.11] |
| 4080 SUPER 31B IQ2_M | `3c1be7502` | 3,659.8 / 3,310.5 / 3,035.8 | +11.21 [+11.08, +11.33] | +7.92 [+6.54, +9.33] |
| 4080 SUPER 31B IQ3_XXS | `3c1be7502` | 3,431.8 / 3,111.0 / 2,802.6 | +13.28 [+13.21, +13.35] | +0.52 [+0.24, +0.80] |
| 4080 SUPER 26B IQ3_S | `3c1be7502` | 912.0 / 802.4 / 812.0 | +13.63 [+12.98, +14.29] | +13.33 [+10.98, +15.72] |

Decode here divides the additional output count by the difference between two request durations. Even an idle client can see different queue waits on these requests. The last column subtracts the logged queue time from each llmp request before differencing, as a sensitivity check only. Keep the observed client timings above. For a direct interval see [streamed decode](#greedy-decode-without-drafting).

| Device and model | llmp queue ms, one / long | llmp derived decode | Less queue, tokens/s |
| --- | ---: | ---: | ---: |
| GB10 B Qwen4 35B Q8_0 | 35.0 / 0.0 | 55.07 | 51.94 |
| GB10 A 26B MXFP4_MOE | 0.0 / 0.0 | 58.63 | 58.63 |
| 3080 Ti 31B IQ2_XXS | 31.2 / 0.0 | 48.85 | 46.63 |
| 3080 Ti 26B IQ2_M | 44.2 / 15.2 | 200.43 | 169.33 |
| 4080 SUPER 31B IQ2_M | 8.0 / 0.0 | 46.83 | 46.29 |
| 4080 SUPER 31B IQ3_XXS | 4.0 / 0.0 | 45.02 | 44.77 |
| 4080 SUPER 26B IQ3_S | 7.0 / 0.0 | 167.28 | 161.37 |

The next comparison before any production decision must account for multiple clients, overlapping GPU work, pressure on pinned memory, changing snapshot sizes and ordinary slot persistence. Drop unused preparation when the slot is idle. Treat a return without a pause as a real workload.

## A four-turn exchange with one second between turns

We ran the same structured requests in two mirrored blocks, four visits per configuration. Each visit starts a server, warms it with a separate 4096-token prompt and waits one second before the first message. We time the first send through the last reply, subtracting just the three planned seconds. A late copy that delays the next send counts. The column for idle preparation waits 20 ms before preparing an empty buffer and checks for new work between allocations. The deferred host copy still saves the live state at the correct token.

The combined build, idle preparation and deferred copy returned identical messages, finish reasons and usage on every turn. The llmp runs had zero history calls and zero drafted tokens. llmp's reusable chat state and the fork's local rollback checkpoints serve different purposes. The totals compare the client experience, including each server's actual reuse policy. They cannot isolate checkpoint speed between engines.

| Device and trial | Upstream ms | Fork ms | Combined ms | Idle prep ms | Deferred host ms | llmp ms | Deferred saving vs combined by block, ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GB10 B Qwen4 35B Q8_0 `w420` | 1,451.0 | 1,370.5 | 1,232.8 | 1,175.0 | 1,148.1 | 1,875.1 | +82.8 / +86.6 |
| GB10 A 26B MXFP4_MOE `gm397` | 1,197.5 | 1,190.2 | 1,133.4 | 1,005.7 | 914.9 | 1,601.1 | +221.2 / +215.9 |
| 3080 Ti 31B IQ2_XXS `nc455` | 3,475.8 | 3,485.1 | 3,462.6 | 2,726.6 | 2,234.9 | 5,966.2 | +1,228.1 / +1,227.2 |
| 3080 Ti 26B IQ2_M `gi429` | 1,086.9 | 1,062.3 | 1,037.4 | 861.5 | 723.1 | 1,813.5 | +350.1 / +278.5 |
| 4080 SUPER 31B IQ3_XXS `nc455` | 3,802.5 | 3,752.5 | 3,619.7 | 2,447.8 | 1,950.7 | 8,034.3 | +1,524.3 / +1,813.8 |
| 4080 SUPER 26B IQ3_S `gi429` | 1,098.8 | 1,080.0 | 1,069.8 | 760.1 | 604.2 | 2,174.1 | +467.5 / +463.7 |

Each sequence asks a question, continues the conversation, repeats the second request and branches from the same system text. We compare returned text after trimming surrounding whitespace. Reuse counts below exclude the first, uncached request. The two engines can use different templates or stop at different lengths.

| Device and model | Server | Prompt tokens by turn | Output tokens by turn | Reused tokens, turns 2-4 | Same text as combined, out of 4 | Turn times, ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GB10 B Qwen4 35B Q8_0 | combined | 2032 / 2056 / 2056 / 652 | 2 / 2 / 2 / 3 | 2033 / 2052 / 626 | 4 | 792.0 / 184.2 / 75.4 / 180.4 |
| GB10 B Qwen4 35B Q8_0 | Deferred host | 2032 / 2056 / 2056 / 652 | 2 / 2 / 2 / 3 | 2033 / 2052 / 626 | 4 | 768.0 / 165.0 / 65.3 / 149.3 |
| GB10 B Qwen4 35B Q8_0 | llmp | 2032 / 2056 / 2056 / 652 | 2 / 2 / 2 / 3 | 2033 / 2051 / 0 | 4 | 829.0 / 461.2 / 95.5 / 487.8 |
| GB10 A 26B MXFP4_MOE | combined | 2020 / 2042 / 2042 / 640 | 2 / 2 / 2 / 3 | 2016 / 2041 / 611 | 4 | 616.1 / 220.8 / 73.2 / 222.8 |
| GB10 A 26B MXFP4_MOE | Deferred host | 2020 / 2042 / 2042 / 640 | 2 / 2 / 2 / 3 | 2016 / 2041 / 611 | 4 | 559.4 / 173.8 / 42.5 / 138.8 |
| GB10 A 26B MXFP4_MOE | llmp | 2020 / 2042 / 2042 / 640 | 2 / 2 / 2 / 3 | 2013 / 2035 / 612 | 4 | 798.4 / 354.7 / 132.2 / 314.5 |
| 3080 Ti 31B IQ2_XXS | combined | 2020 / 2042 / 2042 / 640 | 3 / 2 / 2 / 4 | 2016 / 2041 / 611 | 4 | 2,027.8 / 617.2 / 207.0 / 610.2 |
| 3080 Ti 31B IQ2_XXS | Deferred host | 2020 / 2042 / 2042 / 640 | 3 / 2 / 2 / 4 | 2016 / 2041 / 611 | 4 | 1,638.9 / 236.3 / 86.1 / 273.4 |
| 3080 Ti 31B IQ2_XXS | llmp | 2020 / 2042 / 2042 / 640 | 3 / 2 / 2 / 4 | 2013 / 2035 / 612 | 4 | 3,032.1 / 1,515.1 / 496.4 / 922.1 |
| 3080 Ti 26B IQ2_M | combined | 2020 / 2042 / 2042 / 640 | 2 / 2 / 2 / 3 | 2016 / 2041 / 611 | 4 | 621.8 / 179.9 / 64.7 / 170.6 |
| 3080 Ti 26B IQ2_M | Deferred host | 2020 / 2042 / 2042 / 640 | 2 / 2 / 2 / 3 | 2016 / 2041 / 611 | 4 | 526.1 / 78.0 / 29.8 / 88.7 |
| 3080 Ti 26B IQ2_M | llmp | 2020 / 2042 / 2042 / 640 | 2 / 2 / 2 / 3 | 2013 / 2035 / 612 | 4 | 945.0 / 380.7 / 124.4 / 363.0 |
| 4080 SUPER 31B IQ3_XXS | combined | 2020 / 2042 / 2042 / 640 | 2 / 2 / 2 / 3 | 2016 / 2041 / 611 | 4 | 1,713.3 / 906.4 / 335.6 / 664.0 |
| 4080 SUPER 31B IQ3_XXS | Deferred host | 2020 / 2042 / 2042 / 640 | 2 / 2 / 2 / 3 | 2016 / 2041 / 611 | 4 | 1,288.6 / 234.3 / 82.5 / 299.9 |
| 4080 SUPER 31B IQ3_XXS | llmp | 2020 / 2042 / 2042 / 640 | 2 / 2 / 2 / 3 | 2013 / 2035 / 612 | 4 | 2,674.7 / 3,366.1 / 677.8 / 1,315.2 |
| 4080 SUPER 26B IQ3_S | combined | 2020 / 2042 / 2042 / 640 | 2 / 2 / 2 / 3 | 2016 / 2041 / 611 | 4 | 470.9 / 257.8 / 93.6 / 247.0 |
| 4080 SUPER 26B IQ3_S | Deferred host | 2020 / 2042 / 2042 / 640 | 2 / 2 / 2 / 3 | 2016 / 2041 / 611 | 4 | 354.9 / 78.8 / 28.1 / 142.0 |
| 4080 SUPER 26B IQ3_S | llmp | 2020 / 2042 / 2042 / 640 | 2 / 2 / 2 / 3 | 2013 / 2035 / 612 | 4 | 921.2 / 398.2 / 205.9 / 648.2 |

Each turn time covers send to reply. The four-turn total also includes late sends. The longest delay above the one-second pause before the first send was 0.6 ms, outside that total. None of the methods changes the chat template.

On 3080 Ti 26B IQ2_M, llmp refused a 4096-token warmup because it had insufficient state capacity. It generated no tokens. We kept all 19 completed visits, waited for free GPU memory and resumed from the missing visit. The blocks span that interruption.

On 4080 SUPER 31B IQ3_XXS, the four llmp visits took 5,634.5, 16,396.2, 5,034.3, 5,072.3 ms. We kept the longest visit in the mean. The median was 5,353.4 ms.

On 4080 SUPER 26B IQ3_S, the four llmp visits took 1,672.6, 3,765.3, 1,705.5, 1,552.9 ms. We kept the longest visit in the mean. The median was 1,689.1 ms.

## When the next turn arrives early

We repeated the same four chat messages from a fresh server, without warmup. After saving the live state to pinned host memory, let one worker copy it to ordinary memory. The blocked arm waits for that copy after every reply. The concurrent arm starts the copy after the reply and lets the next turn run. The pipeline starts each copy as soon as the snapshot is ready, even during the current request. Both concurrent trials still wait for data if a restore needs it or all staging buffers are busy.

One mirrored block per pause gives two visits per arm. The client time runs from first send to fourth reply, less exactly three planned pauses. The last column gives work left after the last reply with no pause. It stays outside the total. Staging is the peak allocated pinned pool. The experiment also retains pageable checkpoints. These short runs use one slot, local references and fixed memory limits. They do not test a long conversation or a durable cache.

| Device and trial | Host copy | Staging MiB | No pause, ms | 250 ms, ms | 1 s, ms | After final reply, ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GB10 A 26B MXFP4_MOE `gm397` | Default | 0 | 1,263.7 | 1,261.4 | 1,267.0 | 0.0 |
| GB10 A 26B MXFP4_MOE `gm397` | Blocked | 600 | 1,340.2 | 1,134.6 | 1,126.9 | 69.0 |
| GB10 A 26B MXFP4_MOE `gm397` | Concurrent | 800 | 1,240.3 | 1,135.4 | 1,130.3 | 80.8 |
| GB10 A 26B MXFP4_MOE `gm397` | Pipeline | 720 | 1,175.9 | 1,146.3 | 1,116.6 | 68.1 |
| 3080 Ti 31B IQ2_XXS `dg448` | Default | 0 | 3,384.3 | 3,470.9 | 3,414.2 | 0.0 |
| 3080 Ti 31B IQ2_XXS `dg448` | Blocked | 2,400 | 3,969.9 | 3,210.1 | 2,518.0 | 399.3 |
| 3080 Ti 31B IQ2_XXS `dg448` | Concurrent | 3,200 | 3,188.7 | 2,633.2 | 2,535.6 | 484.6 |
| 3080 Ti 31B IQ2_XXS `dg448` | Pipeline | 3,200 | 3,039.1 | 2,620.3 | 2,666.5 | 482.0 |
| 3080 Ti 26B IQ2_M `gi429` | Default | 0 | 1,085.6 | 1,099.4 | 1,098.0 | 0.0 |
| 3080 Ti 26B IQ2_M `gi429` | Blocked | 600 | 1,210.2 | 853.4 | 857.6 | 102.0 |
| 3080 Ti 26B IQ2_M `gi429` | Concurrent | 800 | 1,003.8 | 840.0 | 863.3 | 124.2 |
| 3080 Ti 26B IQ2_M `gi429` | Pipeline | 800 | 944.2 | 887.6 | 875.5 | 124.5 |
| 4080 SUPER 31B IQ3_XXS `dg448` | Default | 0 | 3,690.2 | 3,624.0 | 4,061.3 | 0.0 |
| 4080 SUPER 31B IQ3_XXS `dg448` | Blocked | 2,400 | 4,008.8 | 3,231.6 | 2,507.1 | 622.9 |
| 4080 SUPER 31B IQ3_XXS `dg448` | Concurrent | 3,200 | 3,328.9 | 2,792.2 | 2,483.8 | 691.9 |
| 4080 SUPER 31B IQ3_XXS `dg448` | Pipeline | 3,200 | 3,023.3 | 2,499.3 | 2,533.6 | 698.7 |
| 4080 SUPER 26B IQ3_S `gi429` | Default | 0 | 1,126.1 | 1,126.0 | 1,141.8 | 0.0 |
| 4080 SUPER 26B IQ3_S `gi429` | Blocked | 600 | 1,158.1 | 769.6 | 791.4 | 102.7 |
| 4080 SUPER 26B IQ3_S `gi429` | Concurrent | 800 | 942.8 | 800.3 | 803.1 | 128.1 |
| 4080 SUPER 26B IQ3_S `gi429` | Pipeline | 800 | 953.8 | 816.5 | 811.6 | 123.2 |

Each method returned the same messages, finish reasons, usage counts and save and restore sizes. A separate untimed visit to each experimental arm compared every saved byte with ordinary serialization.

| Device and model | Saves / restores per visit | Saved MiB | Concurrent copies still pending at the next send, no pause / 250 ms / 1 s | Pipeline copies still pending, same pauses |
| --- | ---: | ---: | ---: | ---: |
| GB10 A 26B MXFP4_MOE | 9 / 1 | 1,482.7 | 6.0 / 0.0 / 0.0 | 4.0 / 0.0 / 0.0 |
| 3080 Ti 31B IQ2_XXS | 10 / 1 | 6,730.6 | 7.0 / 5.0 / 0.0 | 5.0 / 2.0 / 0.0 |
| 3080 Ti 26B IQ2_M | 10 / 1 | 1,682.7 | 7.0 / 0.0 / 0.0 | 5.0 / 0.0 / 0.0 |
| 4080 SUPER 31B IQ3_XXS | 10 / 1 | 6,730.6 | 7.0 / 5.0 / 0.0 | 5.0 / 2.5 / 0.0 |
| 4080 SUPER 26B IQ3_S | 10 / 1 | 1,682.7 | 7.0 / 0.0 / 0.0 | 5.0 / 0.0 / 0.0 |

Pending counts are means over the two visits. They count copies from each of the first three turns that completed after the next send. Some had yet to start. A long pause can hide copying while a fast tool call exposes it. Choosing a policy requires both cases. The combined throughput tables still use ordinary checkpoint handling.

## Two conversations at once

On the 3080 Ti we also sent two four-turn chats to fixed slots on one server. Both clients started each round together. The second used East and West for North and South. Each slot had 2304 positions, F16 KV, prompt reuse and up to eight response tokens. Each visit used a fresh server. After both replies the clients paused for the time shown. Concurrent started the copies after both replies. Pipeline could start at each save.

Each row covers one mirrored block, with two visits per method. Mean and longest are the individual request times across both clients. Four rounds runs from the first send until both clients have their last reply, less the three planned pauses. Drain measures the remaining work after those replies. Staging is peak pinned memory, in addition to the retained host copies.

| Trial | Pause, ms | Method | Mean, ms | Longest, ms | Four rounds, ms | Drain, ms | Staging MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GB10 B Qwen4 35B Q8_0 `w420` | 0 | Default | 555.7 | 1,629.8 | 2,223.8 | 0.1 | 0 |
| GB10 B Qwen4 35B Q8_0 `w420` | 0 | Concurrent | 553.3 | 1,633.3 | 2,214.5 | 49.0 | 442 |
| GB10 B Qwen4 35B Q8_0 `w420` | 0 | Pipeline | 555.4 | 1,851.9 | 2,229.0 | 0.7 | 252 |
| GB10 B Qwen4 35B Q8_0 `w420` | 250 | Default | 566.7 | 1,628.3 | 2,275.9 | 0.1 | 0 |
| GB10 B Qwen4 35B Q8_0 `w420` | 250 | Concurrent | 527.2 | 1,638.7 | 2,110.9 | 47.7 | 379 |
| GB10 B Qwen4 35B Q8_0 `w420` | 250 | Pipeline | 570.5 | 1,848.5 | 2,301.2 | 0.7 | 252 |
| GB10 B Qwen4 35B Q8_0 `w420` | 1000 | Default | 602.3 | 1,872.4 | 2,428.6 | 0.3 | 0 |
| GB10 B Qwen4 35B Q8_0 `w420` | 1000 | Concurrent | 528.6 | 1,635.6 | 2,116.0 | 48.0 | 379 |
| GB10 B Qwen4 35B Q8_0 `w420` | 1000 | Pipeline | 570.3 | 1,844.4 | 2,299.7 | 0.7 | 252 |
| GB10 A 26B MXFP4_MOE `gm397` | 0 | Default | 519.4 | 1,238.7 | 2,079.2 | 0.3 | 0 |
| GB10 A 26B MXFP4_MOE `gm397` | 0 | Concurrent | 564.4 | 1,337.6 | 2,268.7 | 178.1 | 1,600 |
| GB10 A 26B MXFP4_MOE `gm397` | 0 | Pipeline | 525.6 | 1,356.3 | 2,103.8 | 180.4 | 1,439 |
| GB10 A 26B MXFP4_MOE `gm397` | 250 | Default | 520.2 | 1,246.0 | 2,084.5 | 0.3 | 0 |
| GB10 A 26B MXFP4_MOE `gm397` | 250 | Concurrent | 479.8 | 1,258.2 | 1,926.4 | 134.8 | 1,200 |
| GB10 A 26B MXFP4_MOE `gm397` | 250 | Pipeline | 494.9 | 1,353.4 | 1,987.7 | 73.1 | 1,000 |
| GB10 A 26B MXFP4_MOE `gm397` | 1000 | Default | 528.8 | 1,239.4 | 2,123.0 | 0.1 | 0 |
| GB10 A 26B MXFP4_MOE `gm397` | 1000 | Concurrent | 484.7 | 1,313.4 | 1,946.4 | 132.9 | 1,200 |
| GB10 A 26B MXFP4_MOE `gm397` | 1000 | Pipeline | 483.9 | 1,352.4 | 1,937.7 | 83.0 | 1,000 |
| 3080 Ti 26B IQ2_M `gi429` | 0 | Default | 483.8 | 1,221.6 | 1,948.7 | 0.0 | 0 |
| 3080 Ti 26B IQ2_M `gi429` | 0 | Concurrent | 495.4 | 1,253.4 | 1,997.8 | 264.3 | 1,600 |
| 3080 Ti 26B IQ2_M `gi429` | 0 | Pipeline | 437.9 | 1,201.6 | 1,765.9 | 265.8 | 1,439 |
| 3080 Ti 26B IQ2_M `gi429` | 250 | Default | 505.3 | 1,251.3 | 2,036.2 | 0.0 | 0 |
| 3080 Ti 26B IQ2_M `gi429` | 250 | Concurrent | 403.1 | 1,219.8 | 1,627.0 | 199.1 | 1,200 |
| 3080 Ti 26B IQ2_M `gi429` | 250 | Pipeline | 403.8 | 1,188.5 | 1,633.7 | 66.9 | 800 |
| 3080 Ti 26B IQ2_M `gi429` | 1000 | Default | 508.4 | 1,290.1 | 2,048.7 | 0.0 | 0 |
| 3080 Ti 26B IQ2_M `gi429` | 1000 | Concurrent | 409.2 | 1,241.2 | 1,650.9 | 196.8 | 1,200 |
| 3080 Ti 26B IQ2_M `gi429` | 1000 | Pipeline | 412.1 | 1,223.0 | 1,663.7 | 61.0 | 800 |

The 26B trial reproduced both conversations, token counts, 20 saves and two restores on every visit. Each timing variant also passed a separate byte check. At zero pause the pipeline cut mean request time, while waiting until both replies to start copying made requests slower. Both variants helped with a 250 ms pause. The last copies still occupy memory and can contend with new work.

On 31B IQ2_XXS (`dg448`) we stopped before timing. The second slot returned `L9` or `9` on turn two. All 20 saves passed the separate byte comparison and there were two restores. Six further visits with ordinary checkpoint timing alone reproduced both answers. They varied the relative send time for turn two by zero or 20 ms in either direction. This leaves two-slot output stability unresolved. It does not establish a copy defect.

## Greedy decode without drafting

The fork normally brings logits to the CPU. llmp's `src/engine/step_transaction.cc` and `src/runtime/service_cohort.cc` can relay a selected greedy token and launch the next decode graph while the host handles the prior result. This uses the actual token. There is no proposed continuation or verification pass. Check `GuardAndRelayKernel` and `pipelined_hits` separately from the sampling and graph-reuse rows.

The server benchmark derives decode time by subtracting the one-output request from the longer request. Queue time and prefill variation can enter that difference with either sign. For example, on GB10 A with Gemma 4 26B MXFP4_MOE at microbatch 4096 the two llmp requests averaged 35.25 and 18.50 ms of queue time. This reduced the derived 32-step interval by 16.75 ms. llmp service time alone differed by 553.50 ms, versus 568.67 ms in the fork's decode timer. These internal timers cover different work. Keep the original wall comparison.

For an independent control, time first to last nonempty streamed text on the client. Use one 4096-token prompt per visit after warmup. The table reports durations in ms, averaged over four visits per method. Try the default sampler, a temperature-only chain at zero, and the same chain with backend sampling enabled. The llmp control adds an unmatched text stop sequence to reduce pipelining. It also changes stop processing and buffering. Hit counts include warmup. This comparison cannot assign all savings to GPU handoff.

| Device, model and trial | Outputs | Default | Temp only | Device | llmp | llmp stop | Hits plain / stop | Changed texts with stop |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GB10 A 26B MXFP4_MOE `gm397` | 33 | 572.83 | 573.58 | 572.50 | 554.13 | 556.10 | 44 / 13 | 0 |
| GB10 A Qwen3.5 4B Q8_0 `dq409` | 33 | 681.65 | 684.92 | 678.52 | 663.96 | 663.22 | 44 / 13 | 0 |
| 3080 Ti 31B IQ2_XXS `gi429` | 33 | 724.58 | 727.50 | 718.15 | 688.30 | 698.84 | 44 / 13 | 0 |
| 3080 Ti 26B IQ2_M `gi429` | 33 | 200.15 | 202.75 | 193.80 | 197.31 | 210.07 | 44 / 13 | 3 |
| 3080 Ti Qwen3 1.7B Q8_0 `dq409` | 49 | 191.14 | 193.58 | 186.48 | 184.82 | 199.64 | 60 / 13 | 0 |
| 3080 Ti E2B Q4_K_M `dq409` | 97 | 408.84 | 417.98 | 387.98 | 384.88 | 384.64 | 0 / 0 | 0 |
| 4080 SUPER 31B IQ2_M `gi429` | 33 | 698.26 | 704.69 | 685.18 | 687.53 | 697.62 | 44 / 13 | 0 |
| 4080 SUPER 31B IQ3_XXS `gi429` | 33 | 754.67 | 759.75 | 741.24 | 714.80 | 723.18 | 44 / 13 | 0 |
| 4080 SUPER 31B IQ3_XXS `nc455` | 129 | 2,908.82 | 2,922.63 | 2,851.40 | 2,822.42 | 2,867.60 | 140 / 13 | 0 |
| 4080 SUPER 26B IQ3_S `gi429` | 129 | 873.97 | 885.21 | 846.25 | 774.15 | 798.86 | 140 / 13 | 1 |
| 4080 SUPER 26B IQ3_S `gi429` | 33 | 224.24 | 226.29 | 216.84 | 196.14 | 202.97 | 44 / 13 | 0 |

A separate trace checks host traffic and GPU busy time between the first and last output markers. Markers are the final logit soft cap or full-logit copy in the fork and the device argmax in llmp. Their exact boundaries differ. Busy time is the union of recorded device activity across the interval. Each row averages two requests. Transfers are in bytes.

| Device and model | Steps | Host bytes fork / llmp | llmp relays | GPU busy ms fork / llmp |
| --- | ---: | ---: | ---: | ---: |
| GB10 B Qwen4 35B Q8_0 | 32 | 31,784,960 / 128 | 0.0 | 623.87 / 624.71 |
| GB10 A 26B MXFP4_MOE | 32 | 33,554,432 / 252 | 32.0 | 557.97 / 561.75 |
| GB10 A Qwen3.5 4B Q8_0 | 32 | 31,784,960 / 252 | 32.0 | 665.82 / 669.42 |
| 3080 Ti 31B IQ2_XXS | 32 | 33,554,432 / 252 | 32.0 | 720.57 / 685.60 |
| 3080 Ti 26B IQ2_M | 32 | 33,554,432 / 252 | 32.0 | 188.14 / 192.76 |
| 4080 SUPER 31B IQ2_M | 32 | 33,554,432 / 252 | 32.0 | 667.41 / 693.57 |
| 4080 SUPER 31B IQ3_XXS | 32 | 33,554,432 / 252 | 32.0 | 719.40 / 718.48 |
| 4080 SUPER 26B IQ3_S | 32 | 33,554,432 / 252 | 32.0 | 197.99 / 198.46 |

The 3080 Ti 31B IQ2_XXS trace leaves a device-side gap even after excluding idle time. Over 32 steps, quantized vector products took 571.5 ms in the fork and 556.0 ms across llmp's three vector routes. Attention including reduction took 85.5 vs 70.8 ms. Separate activation packing cost 6.3 vs 17.0 ms. Normalization and packing overlap with other products, so the individual differences cannot be added as independent opportunities.

Two further CUPTI traces on the 4080 SUPER use 4096 input tokens and 129 outputs. In each of the two complete decode intervals per build, the trial copied 128 MiB of logits and llmp copied 1020 bytes and used 128 relays. The table compares mean GPU busy time across those 128 steps with the first-to-last client interval from separate runs without tracing. Times are in ms. The client run with a device sampler keeps the same kernels for model evaluation.

| Model and trial | GPU trial | GPU llmp | Client default | Client device | Client llmp | Client llmp stop |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 26B IQ3_S `gi429` | 789.03 | 785.48 | 873.97 | 846.25 | 774.15 | 798.86 |
| 31B IQ3_XXS `nc455` | 2,783.40 | 2,841.82 | 2,908.82 | 2,851.40 | 2,822.42 | 2,867.60 |

The trial and llmp have very similar GPU busy time on the 26B workload. The trial used less GPU time than llmp on 31B. A longer wait on the client does not imply a slower matrix product. The trace changes submission timing, so subtracting these two columns across separate runs would not measure host overhead.

A separate CUPTI run traced the same streaming requests with default and device sampling and two llmp settings. Each column covers two prompts, excluding warmup and the first output. Kernel time is the union of all CUDA kernel intervals, in ms per prompt. Copies and idle gaps are excluded. The last column counts client text changes with the llmp stop string on those two prompts. Trace overhead affects launch timing, so use the untraced client measurements above for speed.

| 4080 SUPER | Steps | Default | Device | llmp | llmp stop | Bytes to host per step, default / device | Prompts with changed token IDs on device | Changed texts with stop |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 26B IQ3_S | 128 | 797.8 | 803.3 | 802.7 | 799.1 | 1,048,576 / 12 | 0/2 | 2/2 |
| 31B IQ3_XXS | 128 | 2,837.9 | 2,846.9 | 2,906.7 | 2,901.7 | 1,048,576 / 12 | 0/2 | 0/2 |
| Qwen4 IQ3_XXS | 255 | 1,737.3 | 1,751.1 | 1,709.2 | 1,707.0 | 993,280 / 12 | 0/2 | 0/2 |

With the temperature-only device chain the fork launches two argmax kernels and returns three four-byte values at each step. The unmatched stop string disables early launch on Gemma after warmup. It still runs the device relay. On Qwen4 neither llmp setting launches ahead. The stop control can also change the output, which limits attribution.

## Qwen4 on a 16 GB RTX 4080 SUPER

The IQ3_XXS checkpoint combines several weight types. The earlier combined build missed the IQ3_S down products for eight selected experts in 30 layers per step. Trial `v479` enables the grouped vector kernel for these single-column products. The separate 18 IQ3_S products per step already use another path. This comparison uses 1024 input tokens, 256 outputs, microbatch 128 and F16 KV. Longer runs did not fit in both servers.

The one-output control for `wi435` took 443.6 ms by default, 384.1 ms with checkpoints disabled and 400.8 ms in llmp. Decode rates were 128.00, 128.21 and 149.02 tokens/s. Checkpoint work explains the short prompt delay. Removing it leaves the decode gap.

| Trial | Default ms | Temp only | Device | llmp | llmp stop | Hits plain / stop |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `wi435` | 1,979.9 | 2,010.8 | 1,931.1 | 1,796.6 | 1,790.2 | 0 / 0 |
| `v479` | 1,918.5 | 1,932.4 | 1,863.7 | 1,801.3 | 1,800.1 | 0 / 0 |

These are client delivery spans from first to last output as above. The following CUPTI traces count the 255 steps between the first and last full-logit copy or device argmax. They measure time on the GPU in separate runs, with tracing overhead.

| Build | Blocks per expert | IQ3_S down ms | All GPU busy ms | Bytes to host |
| --- | ---: | ---: | ---: | ---: |
| Current | 2048 | 155.3 | 1,845.2 | 253286400 |
| `wi435` | 2048 | 156.2 | 1,823.8 | 253286400 |
| `v479` | 256 | 81.6 | 1,746.6 | 253286400 |
| `llmp` | 256 | 90.6 | 1,700.8 | 1020 |

The smaller grid reduced the measured time in these products. Full logits still travel to the host on every step under the default sampler. The fork and llmp differ in the rest of their device work and how they deliver tokens. The remaining gap cannot be assigned to the copy alone.

## Preparing checkpoints and sampling on the same request

Does the combined server still trail llmp if we also prepare the next host buffer during a 250 ms pause and sample on the GPU? We ran seven configurations in each mirrored block, with the same input tokens and output counts. Each row below includes one warmup and two timed requests per visit over four visits. The timed requests have different first tokens and empty caches. The pause after each response gives the server time to prepare storage. Only measured request time enters the rates. The save still happens at the ordinary rollback point.

The columns show **prefill / decode tokens per second**. Kernels is the trial on its own. Prepare adds empty host buffers registered between requests. Sample uses the existing temperature-only chain at zero with backend sampling enabled. Both runs these changes together in a single visit. Only the final column uses llmp. Drafting stayed off throughout.

| Device, model and trial | Input/output, microbatch | Upstream | Current | Kernels | Prepare | Sample | Both | llmp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GB10 B Qwen4 35B Q8_0 `c456` | 4096/33, 4096 | 2,405.6 / 50.42 | 2,669.5 / 52.17 | 4,194.5 / 52.18 | 4,245.1 / 52.21 | 4,174.4 / 52.60 | 4,217.2 / 52.48 | 4,299.5 / 55.96 |
| GB10 B Qwen4 35B Q8_0 `q447` | 4096/33, 4096 | 2,404.2 / 50.80 | 2,676.3 / 51.85 | 3,927.6 / 52.42 | 3,960.9 / 52.37 | 3,906.8 / 52.42 | 3,950.0 / 52.54 | 4,302.2 / 56.33 |
| GB10 A 26B MXFP4_MOE `mg433` | 4096/17, 4096 | 3,053.0 / 47.91 | 3,052.3 / 56.48 | 5,188.4 / 56.42 | 5,381.6 / 56.52 | 5,164.2 / 56.97 | 5,386.9 / 56.85 | 4,908.6 / 57.63 |
| 3080 Ti 31B IQ2_XXS `dp388` | 4096/33, 512 | 1,179.4 / 44.73 | 1,178.5 / 45.29 | 1,192.1 / 45.37 | 1,290.0 / 45.59 | 1,195.6 / 44.91 | 1,289.0 / 45.80 | 1,353.5 / 47.67 |
| 3080 Ti 26B IQ2_M `gi429` | 4096/33, 256 | 3,698.6 / 164.23 | 3,686.0 / 167.70 | 3,813.8 / 163.07 | 4,094.3 / 154.05 | 3,829.2 / 166.66 | 4,073.9 / 162.37 | 4,292.6 / 176.27 |
| 4080 SUPER 31B IQ2_M `nw455` | 4096/33, 512 | 1,346.0 / 44.91 | 1,344.3 / 45.89 | 1,360.7 / 46.65 | 1,530.8 / 48.22 | 1,357.5 / 48.86 | 1,547.5 / 47.43 | 1,742.8 / 45.77 |
| 4080 SUPER 31B IQ3_XXS `nc455` | 4096/33, 512 | 1,488.1 / 38.62 | 1,480.1 / 41.84 | 1,505.5 / 43.22 | 1,719.2 / 42.80 | 1,505.2 / 45.86 | 1,713.6 / 45.35 | 1,957.1 / 45.35 |
| 4080 SUPER 26B IQ3_S `gi429` | 4096/33, 512 | 6,022.0 / 140.70 | 6,015.3 / 143.02 | 6,104.2 / 146.67 | 7,035.7 / 143.83 | 6,058.6 / 142.66 | 6,959.5 / 149.03 | 6,596.3 / 169.73 |
| 4080 SUPER Qwen4 35B IQ3_XXS + ngram Q8_0 at 1024 tokens `v479` | 1024/256, 128 | 2,229.0 / 127.35 | 2,344.8 / 126.54 | 2,323.0 / 134.11 | 2,513.1 / 133.55 | 2,309.7 / 137.63 | 2,412.3 / 137.42 | 2,512.1 / 150.29 |

The next table gives the actual time in ms to finish the longer request. The last two columns check how often the prepared buffer was used after warmup and whether switching sampler chains changed the tokens. The latter includes warmup. Preparing a buffer alone left all three token sequences unchanged on every visit.

| Device, model and trial | Upstream | Current | Kernels | Prepare | Sample | Both | llmp | Buffers used | Changed sequences |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GB10 B Qwen4 35B Q8_0 `c456` (33 outputs) | 2,337.4 | 2,147.8 | 1,589.8 | 1,577.7 | 1,589.6 | 1,581.0 | 1,524.6 | 16/16 | 0/12 |
| GB10 B Qwen4 35B Q8_0 `q447` (33 outputs) | 2,333.6 | 2,147.7 | 1,653.4 | 1,645.2 | 1,658.9 | 1,646.0 | 1,520.2 | 16/16 | 0/12 |
| GB10 A 26B MXFP4_MOE `mg433` (17 outputs) | 1,675.6 | 1,625.2 | 1,073.1 | 1,044.2 | 1,074.0 | 1,041.8 | 1,112.1 | 16/16 | 0/12 |
| 3080 Ti 31B IQ2_XXS `dp388` (33 outputs) | 4,188.3 | 4,182.3 | 4,141.5 | 3,877.3 | 4,138.4 | 3,876.4 | 3,697.6 | 32/32 | 0/12 |
| 3080 Ti 26B IQ2_M `gi429` (33 outputs) | 1,302.5 | 1,302.1 | 1,270.3 | 1,208.3 | 1,261.7 | 1,202.7 | 1,135.8 | 32/32 | 0/12 |
| 4080 SUPER 31B IQ2_M `nw455` (33 outputs) | 3,756.5 | 3,744.4 | 3,696.4 | 3,340.3 | 3,672.4 | 3,321.6 | 3,049.4 | 32/32 | 0/12 |
| 4080 SUPER 31B IQ3_XXS `nc455` (33 outputs) | 3,583.0 | 3,532.6 | 3,463.6 | 3,130.7 | 3,422.2 | 3,096.0 | 2,798.5 | 32/32 | 0/12 |
| 4080 SUPER 26B IQ3_S `gi429` (33 outputs) | 908.6 | 905.5 | 889.9 | 804.8 | 902.7 | 803.3 | 809.6 | 32/32 | 0/12 |
| 4080 SUPER Qwen4 35B IQ3_XXS + ngram Q8_0 at 1024 tokens `v479` (256 outputs) | 2,461.9 | 2,452.0 | 2,342.3 | 2,316.9 | 2,296.2 | 2,280.3 | 2,104.5 | 32/32 | 0/12 |

On the 4080 SUPER, the combined changes bring the Gemma 4 26B response close to llmp's time on this workload. They still leave a gap on Qwen4. The short Qwen4 comparison and the longer Gemma comparison use different prompt lengths and output counts. An immediate following turn can interrupt preparation or compete with it, as the chat controls show.

On the 4080 SUPER we also checked for redundant sampling work. The temperature-only chain launched two argmax kernels and made three four-byte device-to-host copies per generated token. A scratch change to use one greedy selection reduced these to one launch and one copy. The following times in ms are geometric means of four visits in two mirrored blocks. The shorter chain provided no consistent saving. This test still returned the next token through the host.

| Model and trial | Pause ms | Sample | Single selection | Prepare and sample | Prepare and single selection |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4080 SUPER 26B IQ3_S `gi429` | 0 | 879.1 | 911.6 | 861.5 | 862.1 |
| 4080 SUPER 26B IQ3_S `gi429` | 250 | 889.9 | 899.3 | 804.5 | 810.1 |
| 4080 SUPER Qwen4 35B IQ3_XXS + ngram Q8_0 at 1024 tokens `v479` | 0 | 2,295.9 | 2,333.7 | 2,276.6 | 2,316.0 |
| 4080 SUPER Qwen4 35B IQ3_XXS + ngram Q8_0 at 1024 tokens `v479` | 250 | 2,318.7 | 2,368.4 | 2,294.1 | 2,335.8 |

## Copying a frozen checkpoint after the reply

A second seven-way comparison keeps the 250 ms pause and the same rollback point. The server captures an immutable copy in pinned host memory before generation can change the state. A worker then copies it into ordinary host memory for retention. In **After**, that worker starts when the client receives the answer. In **During**, it can start when the checkpoint is captured. **After and sample** combines After with GPU sampling. The other columns are controls within this run.

These are cold requests. The pause is outside request time. The next request can overlap a copy. Each rate is prefill / decode tokens per second from the actual combined run. The two blocks contain four visits per configuration. A separate verification visit checked each copied snapshot against a synchronous save.

| Device, model and trial | Input/output, microbatch | Upstream | Current | Kernels | After | During | After and sample | llmp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GB10 B Qwen4 35B Q8_0 `c456` | 4096/33, 4096 | 2,394.8 / 51.00 | 2,664.6 / 51.83 | 4,201.2 / 52.39 | 4,260.2 / 51.80 | 4,249.4 / 52.19 | 4,225.9 / 52.33 | 4,311.7 / 55.46 |
| GB10 B Qwen4 35B Q8_0 `q447` | 4096/33, 4096 | 2,392.8 / 51.11 | 2,672.2 / 52.24 | 3,935.8 / 52.15 | 3,978.5 / 52.09 | 3,967.0 / 52.32 | 3,953.5 / 52.70 | 4,300.7 / 56.31 |
| GB10 A 26B MXFP4_MOE `mg433` | 4096/17, 4096 | 3,057.4 / 48.01 | 3,037.5 / 55.80 | 5,178.4 / 56.69 | 5,472.5 / 54.87 | 5,395.6 / 55.14 | 5,456.5 / 56.24 | 4,901.6 / 57.55 |
| 3080 Ti 31B IQ2_XXS `dp388` | 4096/33, 512 | 1,178.9 / 44.23 | 1,179.5 / 44.74 | 1,191.8 / 45.28 | 1,314.4 / 44.90 | 1,304.5 / 46.40 | 1,313.3 / 45.24 | 1,350.8 / 47.87 |
| 3080 Ti 31B IQ2_XXS `dp388` | 4096/129, 512 | 1,161.4 / 44.58 | 1,177.4 / 44.47 | 1,191.1 / 44.55 | 1,308.0 / 44.56 | 1,310.3 / 44.60 | 1,307.9 / 45.05 | 1,355.8 / 46.90 |
| 3080 Ti 26B IQ2_M `gi429` | 4096/129, 256 | 3,421.4 / 141.32 | 3,370.8 / 142.32 | 3,487.1 / 147.20 | 4,067.9 / 144.25 | 4,051.7 / 145.92 | 4,030.6 / 161.61 | 4,299.9 / 173.81 |
| 3080 Ti 26B IQ2_M `gi429` | 4096/33, 256 | 3,704.0 / 169.87 | 3,699.7 / 169.59 | 3,818.0 / 159.94 | 4,159.9 / 159.75 | 4,099.7 / 173.26 | 4,128.8 / 162.32 | 4,305.1 / 172.79 |
| 4080 SUPER 31B IQ2_M `nw455` | 4096/33, 512 | 1,345.6 / 46.60 | 1,336.7 / 48.05 | 1,363.3 / 47.41 | 1,664.9 / 46.69 | 1,662.3 / 47.14 | 1,658.5 / 48.37 | 1,748.3 / 46.84 |
| 4080 SUPER 31B IQ3_XXS `nc455` | 4096/33, 512 | 1,489.6 / 42.51 | 1,484.5 / 43.67 | 1,513.4 / 43.18 | 1,869.0 / 44.17 | 1,866.6 / 44.38 | 1,867.6 / 44.71 | 1,966.8 / 44.69 |
| 4080 SUPER 31B IQ3_XXS `nc455` | 4096/129, 512 | 1,463.0 / 41.37 | 1,461.7 / 42.41 | 1,485.6 / 42.98 | 1,830.9 / 43.09 | 1,834.6 / 43.28 | 1,833.0 / 43.63 | 1,935.8 / 44.37 |
| 4080 SUPER 26B IQ3_S `gi429` | 4096/129, 512 | 5,864.3 / 140.72 | 5,881.8 / 147.31 | 6,114.4 / 142.20 | 7,221.6 / 144.08 | 7,235.1 / 143.14 | 7,153.9 / 150.05 | 6,577.0 / 163.35 |
| 4080 SUPER 26B IQ3_S `gi429` | 4096/33, 512 | 5,981.3 / 152.33 | 6,114.6 / 139.19 | 6,134.4 / 146.20 | 7,288.4 / 140.54 | 7,286.6 / 145.92 | 7,189.3 / 147.36 | 6,659.8 / 171.75 |
| 4080 SUPER Qwen4 35B IQ3_XXS + ngram Q8_0 at 1024 tokens `v479` | 1024/256, 128 | 2,177.8 / 127.08 | 2,300.3 / 126.60 | 2,292.1 / 131.27 | 2,423.9 / 132.18 | 2,479.7 / 132.48 | 2,431.2 / 136.66 | 2,559.1 / 148.02 |

The next table gives time to the full reply in ms. Changed sequences compares After and sample against Kernels, including warmup. Both capture schedules kept the same tokens as Kernels with the default sampler.

| Device, model and trial | Upstream | Current | Kernels | After | During | After and sample | llmp | Changed sequences |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GB10 B Qwen4 35B Q8_0 `c456` (33 outputs) | 2,337.8 | 2,154.6 | 1,585.8 | 1,579.3 | 1,577.0 | 1,580.8 | 1,527.0 | 0/12 |
| GB10 B Qwen4 35B Q8_0 `q447` (33 outputs) | 2,338.0 | 2,145.4 | 1,654.4 | 1,643.9 | 1,644.1 | 1,643.3 | 1,520.8 | 0/12 |
| GB10 A 26B MXFP4_MOE `mg433` (17 outputs) | 1,673.0 | 1,635.2 | 1,073.2 | 1,040.2 | 1,049.3 | 1,035.2 | 1,113.7 | 0/12 |
| 3080 Ti 31B IQ2_XXS `dp388` (33 outputs) | 4,197.9 | 4,187.9 | 4,143.7 | 3,828.9 | 3,829.7 | 3,826.2 | 3,701.0 | 0/12 |
| 3080 Ti 31B IQ2_XXS `dp388` (129 outputs) | 6,398.5 | 6,357.1 | 6,312.1 | 6,003.9 | 5,995.8 | 5,972.8 | 5,750.4 | 0/12 |
| 3080 Ti 26B IQ2_M `gi429` (129 outputs) | 2,103.6 | 2,114.6 | 2,044.5 | 1,894.3 | 1,888.2 | 1,808.3 | 1,689.1 | 0/12 |
| 3080 Ti 26B IQ2_M `gi429` (33 outputs) | 1,294.4 | 1,295.9 | 1,272.9 | 1,185.1 | 1,183.9 | 1,189.3 | 1,136.7 | 0/12 |
| 4080 SUPER 31B IQ2_M `nw455` (33 outputs) | 3,730.7 | 3,730.7 | 3,679.6 | 3,145.6 | 3,142.9 | 3,131.4 | 3,026.0 | 0/12 |
| 4080 SUPER 31B IQ3_XXS `nc455` (33 outputs) | 3,505.2 | 3,492.0 | 3,449.0 | 2,916.1 | 2,915.4 | 2,908.8 | 2,798.8 | 0/12 |
| 4080 SUPER 31B IQ3_XXS `nc455` (129 outputs) | 5,894.0 | 5,820.3 | 5,735.1 | 5,207.8 | 5,190.0 | 5,168.6 | 5,001.0 | 0/12 |
| 4080 SUPER 26B IQ3_S `gi429` (129 outputs) | 1,608.6 | 1,565.5 | 1,570.3 | 1,455.6 | 1,460.4 | 1,425.6 | 1,406.5 | 0/12 |
| 4080 SUPER 26B IQ3_S `gi429` (33 outputs) | 896.0 | 901.3 | 889.8 | 789.9 | 781.5 | 786.9 | 801.4 | 0/12 |
| 4080 SUPER Qwen4 35B IQ3_XXS + ngram Q8_0 at 1024 tokens `v479` (256 outputs) | 2,477.0 | 2,459.8 | 2,389.3 | 2,351.7 | 2,338.0 | 2,287.2 | 2,122.9 | 0/12 |

The worker can still be busy after the response. For each schedule, we give the mean ms left after the long reply and the count of copies still running at the next request, out of eight transitions including the warmup in each visit. Pinned memory is the largest observed pool allocation in MiB. Byte checks count verified saves in both copy schedules combined.

| Device, model and trial | After ms | During ms | After and sample ms | Overlaps in that order | Peak pinned MiB | Byte checks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GB10 B Qwen4 35B Q8_0 `c456` (33 outputs) | 12.4 | 0.0 | 12.3 | 0 / 0 / 0 | 63.1 | 6 |
| GB10 B Qwen4 35B Q8_0 `q447` (33 outputs) | 12.1 | 0.0 | 17.2 | 0 / 0 / 0 | 63.1 | 6 |
| GB10 A 26B MXFP4_MOE `mg433` (17 outputs) | 38.6 | 0.0 | 39.4 | 0 / 0 / 0 | 200.0 | 6 |
| 3080 Ti 31B IQ2_XXS `dp388` (33 outputs) | 430.2 | 0.0 | 429.3 | 8 / 0 / 8 | 1,600.0 | 12 |
| 3080 Ti 31B IQ2_XXS `dp388` (129 outputs) | 504.3 | 0.0 | 466.3 | 8 / 0 / 8 | 1,600.0 | 12 |
| 3080 Ti 26B IQ2_M `gi429` (129 outputs) | 229.3 | 0.0 | 208.0 | 0 / 0 / 0 | 400.0 | 12 |
| 3080 Ti 26B IQ2_M `gi429` (33 outputs) | 110.0 | 0.0 | 113.4 | 0 / 0 / 0 | 400.0 | 12 |
| 4080 SUPER 31B IQ2_M `nw455` (33 outputs) | 681.0 | 0.0 | 654.1 | 8 / 0 / 8 | 1,600.0 | 12 |
| 4080 SUPER 31B IQ3_XXS `nc455` (33 outputs) | 636.5 | 0.0 | 664.7 | 8 / 2 / 8 | 1,600.0 | 12 |
| 4080 SUPER 31B IQ3_XXS `nc455` (129 outputs) | 690.4 | 0.0 | 680.6 | 8 / 0 / 8 | 1,600.0 | 12 |
| 4080 SUPER 26B IQ3_S `gi429` (129 outputs) | 160.5 | 0.0 | 157.6 | 0 / 0 / 0 | 400.0 | 12 |
| 4080 SUPER 26B IQ3_S `gi429` (33 outputs) | 152.9 | 0.0 | 157.4 | 0 / 0 / 0 | 400.0 | 12 |
| 4080 SUPER Qwen4 35B IQ3_XXS + ngram Q8_0 at 1024 tokens `v479` (256 outputs) | 51.1 | 0.0 | 51.8 | 0 / 0 / 0 | 126.2 | 12 |

On the 4080 SUPER with 31B IQ3_XXS and 33 outputs, the mean remaining copy time after the long reply fell from 636.5 ms to 0.0 ms when the worker started at capture. That also reduced overlaps from 8 to 2 out of eight transitions. These transitions follow the shorter requests in each visit. The long reply ends the visit, so its remaining work is a separate measure.
For the 31B IQ2_XXS with 33 outputs on the 3080 Ti the retention copy took longer than the pause in all eight After transitions. Starting it during the request finished it before all eight following requests, with nearly the same response time. This makes overlap worth testing before a fixed delay. The extra pinned memory, throughput under load and behavior when a request needs the pending state still matter. The chat and rollback screens above exercise separate parts of that problem.

## Separating the save from earlier GPU work

A timer around the state call can charge the checkpoint for prompt work already queued on the GPU. To measure the two separately, we added an explicit `llama_synchronize` immediately before the call that saves to a pinned buffer. Both variants release the copy worker after the reply. The barrier is a diagnostic. It changes neither the selected boundary nor the state bytes.

These are four visits per arm in two mirrored blocks on the same combined binary, with 250 ms between requests. Use the arithmetic mean of the one-output times in ms. The first five columns give complete response times. **Off** removes the saves and changes prompt batching. **Wait** is time spent in the explicit barrier. **Save** is the remaining state-call time including the transfer, after the barrier. Both are already included in the barrier response time.

| Device, model and trial | Ordinary | Pinned | Barrier | Off | llmp | State call, no barrier | Wait | Save | Off token changes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3080 Ti 31B IQ2_XXS `dp388` | 3,411.4 | 3,119.5 | 3,117.1 | 3,027.2 | 3,024.5 | 509.9 | 444.6 | 64.9 | 7/12 |
| 3080 Ti 26B IQ2_M `gi429` | 1,067.0 | 985.9 | 985.0 | 966.3 | 953.9 | 101.8 | 85.6 | 16.3 | 7/12 |
| 4080 SUPER 31B IQ2_M `nw455` | 3,028.2 | 2,475.9 | 2,473.0 | 2,383.1 | 2,350.2 | 448.6 | 382.3 | 66.3 | 6/12 |
| 4080 SUPER 31B IQ3_XXS `nc455` | 2,759.9 | 2,222.0 | 2,219.4 | 2,127.2 | 2,108.6 | 407.1 | 341.9 | 66.5 | 1/12 |
| 4080 SUPER 26B IQ3_S `gi429` | 670.7 | 566.2 | 562.2 | 534.4 | 618.1 | 108.3 | 91.6 | 17.0 | 8/12 |

All three checkpoint-preserving variants returned the same token IDs. The last column counts the warmups and requests whose tokens changed when checkpoints were disabled, out of twelve. We checked both pinned variants against synchronous saves in an untimed visit. The remaining difference between Pinned and Off can include earlier prompt boundaries, work to prepare state and the copy itself. The state-call time cannot be added to that difference.

## Separating checkpoint timing, sampling and kernels

Use the same current fork for each of three independent changes. After freezes the state at the original boundary and starts the pinned transfer after the reply. Parallel starts the transfer as soon as the state is frozen. Sample changes only greedy sampling to the temperature-only device path. Kernels is the trial without server changes. Full runs that trial with Parallel and device sampling. The two copy schedules use the same buffers, so their difference isolates when the transfer starts. Compared with Current they also change allocation and how bytes are retained.

These are cold requests with 250 ms between them, two mirrored blocks and four timed visits per arm. Times are geometric means in ms for the complete response. The final column shows the two block differences between Current and Full in ms saved. Keep the short and long replies separate.

| Device, model, trial and input/output, microbatch | Upstream | Current | After | Parallel | Sample | Kernels | Full | llmp | Saved by block |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3080 Ti 31B IQ2_XXS `dp388` 4096/129, 512 | 6,333.6 | 6,326.5 | 6,030.3 | 6,031.7 | 6,301.1 | 6,278.3 | 5,960.4 | 5,716.5 | +360.9 / +371.4 |
| 3080 Ti 26B IQ2_M `gi429` 4096/129, 256 | 1,890.6 | 1,887.2 | 1,817.1 | 1,817.9 | 1,858.5 | 1,849.8 | 1,743.5 | 1,658.2 | +145.0 / +142.4 |
| 4080 SUPER 31B IQ3_XXS `nc455` 4096/129, 512 | 5,771.5 | 5,721.5 | 5,176.5 | 5,179.9 | 5,649.8 | 5,624.0 | 5,061.6 | 4,922.6 | +644.5 / +675.3 |
| 4080 SUPER 26B IQ3_S `gi429` 4096/129, 512 | 1,601.1 | 1,553.7 | 1,467.1 | 1,450.1 | 1,531.7 | 1,546.6 | 1,420.7 | 1,387.9 | +126.3 / +139.7 |
| 4080 SUPER Qwen4 35B IQ3_XXS + ngram Q8_0 at 1024 tokens `v479` 1024/256, 128 | 2,462.1 | 2,464.9 | 2,411.1 | 2,388.9 | 2,373.4 | 2,340.7 | 2,271.0 | 2,217.7 | +155.7 / +232.5 |

For each copy schedule the next table shows mean ms of work still to finish when the long reply arrived, then the number of times out of eight that a copy was still running at the next request. The two preceding replies in each visit have at most 16 tokens. The last two columns count changed output sequences out of twelve per comparison including warmups. Every untimed byte comparison passed. The two copy schedules on Current also reproduced its tokens in all timed visits.

| Device, model, trial and input/output, microbatch | After | Parallel | Full | Peak stage MiB | Checks | Sample vs current | Full vs kernels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3080 Ti 31B IQ2_XXS `dp388` 4096/129, 512 | 463.2 / 8 | 0.0 / 0 | 0.0 / 0 | 1,600.0 | 18 | 0 | 0 |
| 3080 Ti 26B IQ2_M `gi429` 4096/129, 256 | 121.9 / 0 | 0.0 / 0 | 0.0 / 0 | 400.0 | 18 | 0 | 0 |
| 4080 SUPER 31B IQ3_XXS `nc455` 4096/129, 512 | 676.4 / 8 | 0.0 / 3 | 0.0 / 4 | 1,600.0 | 18 | 0 | 0 |
| 4080 SUPER 26B IQ3_S `gi429` 4096/129, 512 | 170.2 / 0 | 0.0 / 0 | 0.0 / 0 | 400.0 | 18 | 0 | 0 |
| 4080 SUPER Qwen4 35B IQ3_XXS + ngram Q8_0 at 1024 tokens `v479` 1024/256, 128 | 53.0 / 0 | 0.0 / 0 | 0.0 / 0 | 126.2 | 18 | 0 | 0 |

Each cold request has a distinct prefix. The server can start the next request without using the retained state. These timings expose contention and pending work, not the wait for a restore. The separate [consecutive turns](#consecutive-chat-turns) check reuses saved state. Last-token latency alone cannot establish that the next turn is free.

On the 3080 Ti three attempts encountered another CUDA job during untimed verification. We kept the partial records and stopped before timing. The replacement checks for foreign compute processes at intervals of about 450 ms. Earlier long-reply baseline runs overlapped host compilation, with no simultaneous GPU work observed. Treat them as screens.

## Four consecutive questions with the real replies

Ask about four stations in sequence. Each request appends the preceding assistant response and a new question to the same conversation. We use the same messages up to that reply, temperature zero, thinking off, an eight-token limit and one slot. We check the full history sent at every step. Each visit starts a new server and includes its first chat. The timer excludes process startup and shutdown. Some first-request work, including model loading in llmp, can still fall inside it.

Times in ms run from the first send to the last complete response, less three planned pauses. Zero means send the next message as soon as the previous reply arrives. Use one mirrored block per pause, two visits per arm. The last two fork arms buffer the normal checkpoint in pinned memory. After starts the retention copy after the reply. Parallel starts at capture. No request waits for an artificial drain between turns. The llmp column uses its normal file-backed state with both drafting settings off. These are application times. The two servers differ in prompt rendering, rollback points, storage and durability.


| Model and kernel trial | Pause | Upstream | Current | Kernels | After | Parallel | llmp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3080 Ti 31B IQ2_XXS `dp388` | 0 | 3,928.4 | 3,964.5 | 3,911.1 | 3,580.9 | 3,488.8 | 9,101.7 |
| 3080 Ti 31B IQ2_XXS `dp388` | 250 | 3,984.2 | 3,953.9 | 3,940.5 | 3,026.1 | 2,991.9 | 9,121.3 |
| 3080 Ti 26B IQ2_M `gi429` | 0 | 1,226.0 | 1,245.8 | 1,204.6 | 1,097.9 | 1,074.5 | 4,013.6 |
| 3080 Ti 26B IQ2_M `gi429` | 250 | 1,261.7 | 1,261.9 | 1,231.2 | 899.2 | 921.4 | 4,023.0 |
| 4080 SUPER 31B IQ3_XXS `nc455` | 0 | 4,786.2 | 4,740.4 | 4,636.7 | 4,066.7 | 3,876.8 | 13,038.7 |
| 4080 SUPER 31B IQ3_XXS `nc455` | 250 | 4,707.5 | 4,970.1 | 4,757.5 | 3,479.1 | 3,199.1 | 16,388.1 |
| 4080 SUPER 26B IQ3_S `gi429` | 0 | 1,298.2 | 1,305.4 | 1,341.1 | 1,064.7 | 1,039.8 | 5,089.9 |
| 4080 SUPER 26B IQ3_S `gi429` | 250 | 1,402.3 | 1,386.9 | 1,404.3 | 819.3 | 851.4 | 6,228.3 |

The four reply strings and token counts matched across all six arms on each device and checkpoint. All four reported readings were correct. For the three arms on the same kernel build, outputs, token counts, reuse, save sizes and restores must agree. Both copy policies passed a separate byte-for-byte comparison with ordinary serialization.

The next table excludes the first response and its input. It measures the three follow-ups from the end of the first reply, less the same pauses. The last two columns give mean time still needed for retention after the last reply and maximum pinned staging allocation across the two visits. In both columns the pair is After / Parallel. The client sees the earlier finish even when the server still has work to do.


| Device and model | Pause | Kernels | After | Parallel | llmp | Pending ms | Staging MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3080 Ti 31B IQ2_XXS `dp388` | 0 | 1,933.7 | 1,872.0 | 1,586.0 | 4,654.5 | 748.0 / 712.2 | 3,200 / 3,200 |
| 3080 Ti 31B IQ2_XXS `dp388` | 250 | 1,958.8 | 1,310.1 | 1,093.3 | 4,693.3 | 726.9 / 554.8 | 3,200 / 3,200 |
| 3080 Ti 26B IQ2_M `gi429` | 0 | 532.2 | 494.8 | 424.8 | 1,223.6 | 183.4 / 187.9 | 800 / 800 |
| 3080 Ti 26B IQ2_M `gi429` | 250 | 562.9 | 286.5 | 269.5 | 1,289.8 | 171.7 / 96.6 | 600 / 600 |
| 4080 SUPER 31B IQ3_XXS `nc455` | 0 | 2,870.9 | 2,529.0 | 2,122.1 | 4,697.5 | 1,137.7 / 1,156.6 | 3,200 / 3,200 |
| 4080 SUPER 31B IQ3_XXS `nc455` | 250 | 2,882.2 | 1,969.2 | 1,467.4 | 10,069.1 | 1,149.7 / 1,239.6 | 3,200 / 3,200 |
| 4080 SUPER 26B IQ3_S `gi429` | 0 | 785.7 | 584.3 | 528.6 | 1,149.1 | 256.4 / 265.1 | 800 / 800 |
| 4080 SUPER 26B IQ3_S `gi429` | 250 | 814.0 | 330.4 | 331.0 | 2,223.1 | 220.6 / 156.4 | 600 / 600 |

A separate test measures llmp with and without the turn save (the donor's `LLMP_DIAGNOSTIC_SKIP_TURN_CHECKPOINTS=1`). Both use the same local filesystem, a fresh private directory per visit, no drafting, four questions, a 250 ms pause and two mirrored blocks in opposite orders. All four answers and token counts agree. Default llmp saves four turn files and reuses over 2,000 tokens on each follow-up. With the diagnostic it saves none and reuses zero. The first reply isolates the effect of enabling the save before any reuse. The remaining replies include the trade between reading and saving state and recomputing the prompt. The no-save runs never enter the speed comparison.


| Device and model | Four files MiB | First reply ms, normal / skip | Three follow-ups ms, normal / skip | All four ms, normal / skip | Saved ms by block |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3080 Ti 31B IQ2_XXS | 4,879.6 | 4,493.9 / 3,016.2 | 4,736.4 / 4,887.0 | 9,230.3 / 7,903.2 | +1,388.0 / +1,266.2 |
| 4080 SUPER 31B IQ3_XXS | 4,880.1 | 7,293.9 / 4,562.3 | 12,638.9 / 3,417.7 | 19,932.8 / 7,980.1 | +9,222.7 / +14,682.7 |

One extra instrumented chat per host kept llmp's default policy. Time the direct reads, writes and data syncs on files in its spill directory. Intersect the union of those intervals with each request. Count only bytes from calls wholly inside the request. These times include waits and may overlap other activity. The first request may include other spill files. They are diagnostic observations, with large differences between native Linux and the WSL filesystem. They do not predict savings for the fork's in-memory copies.


| Device and model | Request | Response ms | Spill I/O ms | Read MiB | Written MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3080 Ti 31B IQ2_XXS | First | 4,398.3 | 1,245.2 | 0.0 | 1,882.7 |
| 3080 Ti 31B IQ2_XXS | Mean follow-up | 1,595.1 | 1,133.8 | 1,214.2 | 1,225.6 |
| 4080 SUPER 31B IQ3_XXS | First | 12,687.4 | 7,088.2 | 0.0 | 1,882.7 |
| 4080 SUPER 31B IQ3_XXS | Mean follow-up | 4,940.1 | 4,093.5 | 1,214.3 | 1,225.8 |


## First and last output on large IQ models

A separate check uses a streamed reply to measure first-to-last text time within a single cold request. Use the same model, batch sizes, prompt token count, 250 ms pause and device sampler as the combined server above. The fork keeps the nonblocking checkpoint copy. Both runtimes first run a warmup and two cold requests for one and many outputs, then a new cold streamed request of the same length. The schedule has two mirrored blocks and four visits per engine. Only corresponding requests share prompt bytes between engines. Text chunks can contain different numbers of tokens. The last column includes time from the last text to request completion. Positive values mean the fork took longer.


| GPU and model | Prompt / outputs | One vs many, derived rest ms | Stream first ms | Stream first to last ms | Stream finalization ms | Stream total ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3080 Ti, 31B IQ2_XXS | 4096 / 129 | +99.1 | +123.2 | +84.5 | -0.7 | +206.9 |
| 4080 SUPER, 31B IQ3_XXS | 4096 / 129 | +33.2 | +120.5 | +39.4 | -0.9 | +159.0 |
| 4080 SUPER, Qwen4 IQ3_XXS | 1024 / 256 | +158.0 | +53.7 | +60.8 | -1.2 | +113.3 |

On Qwen4, subtracting one cold request from another gave a 158.0 ms decode gap. From the first text to the last within one reply the gap was 60.8 ms. The two measurements assign different amounts of time to prefill. The llmp single-output request averaged 446.8 ms, compared with 367.7 ms to first text when streaming. This difference includes queueing, request history and output length. Do not attribute the full subtraction result to the decoder.

**Device timeline for Gemma 4 31B.** Each column compares two full 129-output replies from each engine. Split each traced request at the end of its first token selection on the GPU. The fork has two argmax kernels per output, llmp has one. Each remaining segment covers 128 decode steps and 7680 attention layers. Vector products include packing and joined normalization. Attention includes mask processing and partition reduction. The transfer row includes both directions. Include time without recorded device activity and subtract overlapping device intervals once.


| Difference in ms | 3080 Ti first | 3080 Ti rest | 4080 SUPER first | 4080 SUPER rest |
| --- | ---: | ---: | ---: | ---: |
| Matrix products and packing | -7.59 | +0.00 | +21.01 | +0.00 |
| Vector products and packing | +25.82 | -18.50 | +21.33 | -40.79 |
| Attention | +49.93 | +54.59 | +12.15 | -14.25 |
| Normalization, elementwise ops, stores and sampling | +32.96 | +70.73 | -1.32 | -0.98 |
| Transfers and fills | +78.53 | +1.15 | +69.02 | +1.74 |
| Other GPU work | -0.25 | +0.06 | -0.26 | +0.08 |
| Overlap correction | -0.06 | -0.95 | -0.05 | +0.08 |
| Device busy | +179.34 | +107.09 | +121.88 | -54.11 |
| No recorded device activity | +25.24 | -231.13 | -6.38 | -214.91 |
| Total under profiler | +204.59 | -124.04 | +115.50 | -269.01 |

The 3080 Ti spent more time in decode attention and normalization on the fork. Both GPUs ran 6400 D256 and 1280 D512 grouped split-K attention launches in llmp. The 3080 Ti fork used MMA for all 7680, while the 4080 SUPER fork used vector attention for D256 and already had a combined residual normalization. The 4080 SUPER took less total device time for the rest of the request than llmp. Raw kernel times alone do not account for the client delay.

The fork transfers 1600 MiB to host during each traced reply. The two copies start during prefill, so only their portion on the critical path can affect completion. Device idle time under profiling was over 200 ms longer on llmp during decode on both GPUs. The profiler changes the timing order. Do not subtract traced kernel savings from unprofiled wall time or count any of the traced differences twice. The 3080 Ti trace shared the workstation CPU with a build.

**Qwen4 35B IQ3_XXS on the 4080 SUPER.** For each of the two 256-output requests, split at the first GPU token selection as above. The fork spent -72.3 ms relative to llmp when summing every device operation in the remaining 255 steps. Accounting for simultaneous work makes the difference in GPU busy time +43.1 ms. llmp overlapped 115.4 ms across two streams, including 91.4 ms of routing concurrent with MultiDot, MultiDotGlu or Prepare. There was no cross-stream overlap in the fork. The region in `src/components/moe.cc` branches after normalization and joins before the sum. It runs without speculation. This is a reason to screen parallel experts, not a measured speedup from a port. The two streams can compete for GPU resources.

**Separating checkpoint costs and additional kernels on Gemma 4 31B.** Repeat the 4096 / 129 streaming workload with four builds or settings, changing their order in the second block. Both kernel trials use greedy device sampling and start the transfer of the frozen checkpoint during the response. The last fork control disables checkpoints entirely. It still uses the extra kernels. Compare each with the same no-draft llmp in that run. Times are in ms. The last column includes the interval between the last text and the end of the request.


| GPU and quant | Trial | First minus llmp | First to last minus llmp | Reply minus llmp [blocks] |
| --- | ---: | ---: | ---: | ---: |
| 3080 Ti IQ2_XXS | dp388 | +118.4 | +82.7 | +200.3 [+192.0, +208.7] |
| 3080 Ti IQ2_XXS | nw455 | +102.5 | +30.5 | +132.3 [+128.1, +136.4] |
| 3080 Ti IQ2_XXS | nw455 without saves | -1.1 | +37.3 | +35.5 [+32.9, +38.1] |
| 4080 SUPER IQ3_XXS | dp388 | +118.6 | +71.2 | +188.9 [+178.6, +199.2] |
| 4080 SUPER IQ3_XXS | nc455 | +108.0 | +27.7 | +134.7 [+126.9, +142.5] |
| 4080 SUPER IQ3_XXS | nc455 without saves | +15.6 | +23.9 | +38.5 [+35.6, +41.3] |

On the 3080 Ti IQ2_XXS run, llmp averaged 5,759.9 ms to completion. Adding `nw455` saved +68.1 ms. Disabling checkpoint work after that saved +96.8 ms. Across four streamed replies, 0 text hashes differed between the two kernel trials and 3 changed with saves disabled.

On the 4080 SUPER IQ3_XXS run, llmp averaged 4,890.4 ms to completion. Adding `nc455` saved +54.2 ms. Disabling checkpoint work after that saved +96.3 ms. Across four streamed replies, 0 text hashes differed between the two kernel trials and 2 changed with saves disabled.

The extra kernels include joined residual normalization on both hosts. The 4080 SUPER trial also changes vector dispatch. These are combined effects. Turning off saves changes the prompt split too. It cannot be used as a measure of memory copy time alone.

**Gemma 4 26B-A4B under the same checkpoint controls.** Both RTX devices use the same `gi429` kernel trial throughout on their respective weights, GPU greedy selection, 4096 input tokens, 129 outputs and the same 250 ms pause as above. The 3080 Ti uses microbatch 256 and the 4080 SUPER uses 512. Each visit ends in a single stream. The first two modes save checkpoints. In the second mode, the GPU retains two snapshots totaling about 400 MiB for that request while the copy can overlap generation. The last mode disables checkpoint creation. It is a diagnostic. The time after the last text is included in reply time. The last column counts streams with different generated text from llmp.


| GPU and quant | Save policy | First text gap ms | First to last gap ms | Reply minus llmp ms [blocks] | Different text |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3080 Ti, IQ2_M | Ordinary | +135.8 | +22.9 | +157.9 [+156.8, +158.9] | 4/4 |
| 3080 Ti, IQ2_M | Parallel transfer | +73.6 | +23.6 | +96.4 [+91.7, +101.0] | 4/4 |
| 3080 Ti, IQ2_M | No saves | +42.1 | +24.8 | +66.1 [+63.2, +69.0] | 4/4 |
| 4080 SUPER, IQ3_S | Ordinary | +68.9 | +73.1 | +140.9 [+140.9, +140.9] | 4/4 |
| 4080 SUPER, IQ3_S | Parallel transfer | -44.0 | +67.8 | +22.8 [+14.2, +31.4] | 4/4 |
| 4080 SUPER, IQ3_S | No saves | -78.0 | +78.7 | -0.3 [-4.3, +3.7] | 4/4 |

- 3080 Ti, IQ2_M. Relative to ordinary saves, parallel transfer saved 61.5 ms per reply. Turning saves off entirely changed reply time by -30.3 ms from there. With saves off, +24.8 ms of the remaining difference is between first and last text.
- 4080 SUPER, IQ3_S. Relative to ordinary saves, parallel transfer saved 118.1 ms per reply. Turning saves off entirely changed reply time by -23.1 ms from there. With saves off, +78.7 ms of the remaining difference is between first and last text.

**Checking whether that overlap also matters on GB10.** The earlier GB10 comparisons use the same prompts and output counts between engines within each row. Here the fork runs ordinary host sampling. Start after its first full vocabulary download or llmp's first GPU token selection. Stop at the final recorded device event in the request. Show the mean GPU busy time for the remaining steps in two traces per build. The final columns split off simultaneous work in llmp. For each new activity count only the interval already covered by the preceding activity that ends latest. Attribute it to prefetch if either of those activities is `L2PrefetchKernel`. Count concurrent work on different streams only. This procedure counts time once even when three activities overlap. The fork has no cross-stream overlap in these intervals. The compared llmp graphs spend most of their overlap on prefetch. Do not transfer the 4080 SUPER branch result to the GB10.


| GB10 model and trial | Decode steps | Fork busy ms | llmp busy ms | llmp overlap ms | Of which prefetch ms | Other overlap ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B Qwen4 35B Q8_0 `w420` | 32 | 623.87 | 624.71 | 26.18 | 25.37 | 0.81 |
| B Qwen3.8 Flash Next IQ3_XXS `ij434` | 32 | 925.66 | 885.17 | 14.89 | 12.53 | 2.35 |
| B DeepSeek V4 Flash IQ2_XXS `dk465` | 16 | 848.15 | 772.18 | 19.73 | 19.51 | 0.22 |
| A Gemma 4 26B MXFP4_MOE `gm397` | 32 | 557.97 | 561.75 | 44.94 | 44.78 | 0.16 |
| A GLM 4.7 Flash MXFP4_MOE `mdsg413` | 32 | 512.91 | 534.56 | 98.64 | 98.16 | 0.47 |
| A Gemma 4 31B Q4_K_XL `dq409` | 16 | 1,532.32 | 1,488.84 | 0.00 | 0.00 | 0.00 |
| A Qwen3.5 4B Q8_0 `dq409` | 32 | 665.82 | 669.42 | 19.52 | 18.66 | 0.86 |

**Gemma 4 26B MXFP4_MOE on GB10 A, 128 decode steps.** The original 4096 / 129 comparison gave `mg433` a faster prompt but slower generation. This follow-up times one cold, streamed reply per visit after warmup. Four visits per arm use the same prompts, checkpoint policy and model. The middle two rows use just the temperature sampler at zero. The last row uses llmp without drafting. Times are in ms.


| Sampler | First text | First to last | Reply | Reply minus llmp [blocks] | Changed text vs ordinary |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary CPU chain | 797.5 | 2,279.9 | 3,077.5 | +23.1 [+19.5, +26.7] | 0/4 |
| CPU greedy | 795.0 | 2,286.9 | 3,082.1 | +27.6 [+26.7, +28.6] | 0/4 |
| GPU greedy | 796.8 | 2,260.3 | 3,057.4 | +2.9 [+2.5, +3.4] | 0/4 |
| llmp greedy | 870.2 | 2,183.5 | 3,054.4 | +0.0 [+0.0, +0.0] | 4/4 |

In two separate traces per engine, the GPU was busy for 2237.0 ms after the first logits return on the ordinary fork and 2227.4 ms after the first greedy selection in llmp. Concurrent kernels with L2 prefetch accounted for 189.8 of 191.6 ms of measured overlap in llmp. The trace changes the time between launches. Use the untraced visits for the sampling effect.

A second run adds a stop string that never matches. This can suppress early launch in llmp but also changes stop checking and streaming. Compare the two llmp rows within this run. The fork entries keep ordinary checkpoint behavior. All four builds use the same generation length.


| Mode | First text ms | First to last ms | Reply ms | Reply minus llmp ms [blocks] | Changed text vs llmp |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary CPU chain | 787.1 | 2,258.6 | 3,045.9 | +5.8 [+2.9, +8.7] | 4/4 |
| GPU greedy | 786.6 | 2,241.4 | 3,028.1 | -12.0 [-13.1, -10.9] | 4/4 |
| llmp | 872.1 | 2,167.5 | 3,040.1 | +0.0 [+0.0, +0.0] | 0/4 |
| llmp with stop | 872.4 | 2,149.3 | 3,023.2 | -16.9 [-20.7, -13.2] | 0/4 |

Greedy selection on the device saved 17.3 ms on the fork. That leaves 73.8 ms between first and last text relative to llmp, with different generated text on these prompts. In the llmp stop control the output text was identical and the interval was 18.2 ms shorter. The two blocks agree on the direction. This control does not establish a saving from early launch on this workload. The remaining difference within the stream is unresolved.

## Waiting between decode steps

Trace the same prompts and binaries with Nsight Systems in graph mode. This treats each CUDA graph as one interval. Expanding every node as above can substantially slow execution. The captures are separate diagnostics. Neither set replaces client timings. The fork uses the combined kernels, GPU sampling and parallel checkpoint transfer. Both sides use greedy generation without a drafter.

Look only at the last 127 steps on Gemma and the last 254 on Qwen4. Omit the prompt, first decode transition and end of response. Check the graph count and all kernels outside graphs. On Qwen4, remove llmp's eight 128-token prefill graphs, also seen in the one-output control. Its decode suffix includes 506 small gather kernels outside graphs (under 3 ms total). There are no other standalone kernels in any of these suffixes. Separate time in graphs, gaps between parts of one step and gaps from the last graph of a step to the next step's first graph. The three differences in ms sum to the total interval difference before rounding. Positive means the fork took longer. Average two long replies on each runtime. These runs are unstreamed.


| GPU and model | Graphs per step, combined / llmp | In graphs | Inside step gaps | Between steps | Suffix total | Next step submitted early, combined / llmp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3080 Ti Gemma 26B IQ2_M | 5 / 1 | -2.9 | +1.4 | +19.2 | +17.7 | 0 / 252 of 252 |
| 4080 SUPER Gemma 26B IQ3_S | 5 / 1 | +36.1 | +1.5 | +18.3 | +55.9 | 0 / 252 of 252 |
| 3080 Ti Gemma 31B IQ2_XXS | 5 / 1 | +25.4 | +1.6 | +41.0 | +68.0 | 0 / 252 of 252 |
| 4080 SUPER Gemma 31B IQ3_XXS | 5 / 1 | -32.6 | +1.6 | +27.3 | -3.7 | 0 / 252 of 252 |
| 4080 SUPER Qwen4 35B | 11 / 1 | -391.1 | +9.8 | -34.7 | -416.1 | 0 / 0 of 506 |

Match CUDA API correlation IDs to device intervals. Count an early submission when the host enters the first graph launch of the next step before the previous step's last graph ends on the GPU. The delay includes copies, host decisions and driver work. Calling the API early does not guarantee a continuous GPU workload. The donor can hand the selected token to the next step on device (`src/engine/step_transaction.cc`, `TryPrelaunchPipelined`). These gaps size a possible scheduling opportunity. They do not establish what a port would recover.

All measured Gemma steps after the transition show llmp entering the next launch before the previous step ends. The fork enters it after that boundary. On 31B IQ2_XXS the difference in between-step gaps alone was 41 ms. On 31B IQ3_XXS, the fork's graphs ran faster in this capture, offsetting the gap cost. The Qwen4 control shows no early submission on either side. Its profiled result reverses the unprofiled client difference. Do not ascribe the remaining Qwen4 difference to the same launch policy or count these times on top of the unprofiled results.

The captures are in `graphs549/{rtx-m2,rtx-g31}` and `results/ada26/graphs549/{ada-m3,ada-d3,ada-w3}`. `report430/graphs549.py` matches the graph-mode CUDA and NVTX intervals, call IDs, inputs and executable checksums to the node-mode trials. CPU and GPU time correlation differed by up to 225 ns on a WSL launch. All early or late classifications are separated from zero by more than 50 us.

**Check the profiling effect.** Use a separate run without Nsight. Pass the same request to each server, with a warmup, a one-output and a long control before the streamed reply. Mirror the order over four pairs, with a 250 ms pause between requests. Time the response on the client. A small probe logs host timestamps for graph launches and stream waits in the fork. In llmp it counts incomplete GPU event queries and timestamps event submissions and successful queries. Leave failed polls untimed. These are server calls observed in different implementations. They do not give equivalent device-time intervals.


| GPU and model | First text gap ms | First to last gap ms [pairs] | Reply gap ms | llmp incomplete queries per reply |
| --- | ---: | ---: | ---: | ---: |
| 4080 SUPER Qwen4 35B | +101.6 | +64.8 [+57.8, +79.8] | +165.2 | 1,793,435 |
| 3080 Ti Gemma 31B IQ2_XXS | +149.6 | +74.7 [+38.6, +89.4] | +223.4 | 58,580 |

On Qwen4 the host probe gives the same direction as the earlier 60.8 ms streaming measurement. The query count covers the last 254 steps. Recording every call can perturb this workload. No trace-based time correction has been applied to the client measurements. On Gemma the counter covers 127 steps. Pending events can overlap across successive steps. Do not treat the count as a direct measure of idle time.

See `host550/rtx-g31` and `results/ada26/host550/ada-w3`, `host550/clk.c` and `report430/marks550.py`. The donor queries live in `src/providers/cuda/cuda_device_execution.cc`.
