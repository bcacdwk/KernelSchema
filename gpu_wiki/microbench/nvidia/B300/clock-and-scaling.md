# B300 · 负载、时钟和参与 SM 数怎样改变观测结果？

比较整卡与局部 SM 时先选相同的操作和计时窗。板功耗、SM 时钟与 event 算力各有独立的观测量。 [B300 九项规格](../../../hardware/nvidia/B300_hardware_datasheet.md) · [Wiki 入口](../../../README.md)

GPU2 的 steady_thermal 探针在纯 MMA、10 s 窗下的一次记录为 1.904 GHz、596 W、45 °C，同一行的 SMI SM 时钟为 2,032 MHz。固定 SM 数、热身和采样窗后再比较两种时钟。[该次读数](#v-b4112218f90e) · [活跃 SM 与持续工作](#effective-clock)

<a id="clock-power"></a>

### 时钟与功耗工况

<details>
<summary>测量工况</summary>

本表各工况的共同条件：contaminated=False；GPU=[GPU2]；probe=steady_thermal_probe。

**T1xT2**

固定条件：["clock64/cudaEvent","smi -lms200"]；measured；steady_thermal；cell=T1xT2；clock=[clock64/cudaEvent, smi -lms200]。

共同值：clk_sm_smi_mhz = 2032.0 MHz。

| 操作数、并发及工作集 | f_eff_ghz (GHz) | power_w (W) | temp_c (°C) | 授权查询 |
| --- | --- | --- | --- | --- |
| <a id="v-b4112218f90e"></a>load=mma_pure；tensor_duty=1.0；time_s=10.0 | 1.904 | 596.0 | 45.0 | `get c:steady_thermal/0003f084` |
| <a id="v-d51bcf98226d"></a>load=mma_pure；tensor_duty=1.0；time_s=0.1 | 1.9048 | 241.7 | 35.0 | `get c:steady_thermal/1956b684` |
| <a id="v-e078ca6acb73"></a>load=duty090；tensor_duty=1.0；time_s=10.0 | 1.9048 | 597.8 | 47.0 | `get c:steady_thermal/1adaa40e` |
| <a id="v-cf6f81b94bf7"></a>load=mma_pure；tensor_duty=1.0；time_s=0.1 | 1.9012 | 249.4 | 34.0 | `get c:steady_thermal/1b31413b` |
| <a id="v-75336c1fad63"></a>load=duty015；tensor_duty=0.03；time_s=1.0 | 1.9048 | 243.5 | 36.0 | `get c:steady_thermal/2304e197` |
| <a id="v-254b457f3e80"></a>load=duty030；tensor_duty=0.18；time_s=10.0 | 1.9047 | 444.4 | 42.0 | `get c:steady_thermal/24e408ae` |
| <a id="v-c6f24f07a944"></a>load=mem_pure；tensor_duty=0.0；time_s=10.0 | 2.0324 | 295.4 | 38.0 | `get c:steady_thermal/253c5d8b` |
| <a id="v-c11f3cb99e06"></a>load=mma_pure；tensor_duty=1.0；time_s=300.0 | 1.9048 | 599.4 | 48.0 | `get c:steady_thermal/28b9a2dc` |
| <a id="v-acdac04e8640"></a>load=duty090；tensor_duty=1.0；time_s=60.0 | 1.9049 | 598.7 | 48.0 | `get c:steady_thermal/31c26ce3` |
| <a id="v-431d6c7621c3"></a>load=duty015；tensor_duty=0.03；time_s=10.0 | 1.9049 | 429.5 | 42.0 | `get c:steady_thermal/34b1188f` |
| <a id="v-035aa3dc8d6a"></a>load=duty030；tensor_duty=0.18；time_s=0.1 | 1.9043 | 243.5 | 37.0 | `get c:steady_thermal/350581eb` |
| <a id="v-3040c6885252"></a>load=mma_pure；tensor_duty=1.0；time_s=60.0 | 1.9016 | 602.2 | 46.0 | `get c:steady_thermal/35f036ef` |
| <a id="v-995efc5531ae"></a>load=mma_pure；tensor_duty=1.0；time_s=60.0 | 1.9048 | 599.2 | 47.0 | `get c:steady_thermal/4878ef2c` |
| <a id="v-f17152fbdf59"></a>load=mem_pure；tensor_duty=0.0；time_s=1.0 | 2.0324 | 263.3 | 38.0 | `get c:steady_thermal/4a39231a` |
| <a id="v-0446d53a84d6"></a>load=duty060；tensor_duty=0.699；time_s=10.0 | 1.9047 | 529.5 | 45.0 | `get c:steady_thermal/57460927` |
| <a id="v-f8ddb3dfe5a3"></a>load=duty030；tensor_duty=0.18；time_s=1.0 | 1.9048 | 243.5 | 37.0 | `get c:steady_thermal/5b3ad80e` |
| <a id="v-d872ebb484c3"></a>load=fma_pure；tensor_duty=0.0；time_s=0.1 | 2.0309 | 242.7 | 35.0 | `get c:steady_thermal/6b2f5dba` |
| <a id="v-dc068d2ccab7"></a>load=duty015；tensor_duty=0.03；time_s=0.1 | 1.9048 | 243.5 | 36.0 | `get c:steady_thermal/7b0a7fb4` |
| <a id="v-400ee0bb451b"></a>load=duty060；tensor_duty=0.699；time_s=0.1 | 1.9046 | 243.5 | 37.0 | `get c:steady_thermal/85ef129f` |
| <a id="v-4e1d24c8f979"></a>load=duty060；tensor_duty=0.699；time_s=1.0 | 1.9048 | 310.2 | 41.0 | `get c:steady_thermal/869dcf21` |
| <a id="v-27a69ed0d215"></a>load=mma_pure；tensor_duty=1.0；time_s=1.0 | 1.9049 | 300.2 | 40.0 | `get c:steady_thermal/87a7081f` |
| <a id="v-297fa77f84cf"></a>load=mem_pure；tensor_duty=0.0；time_s=0.1 | 2.0322 | 244.8 | 38.0 | `get c:steady_thermal/8a23b220` |
| <a id="v-7f6e9afc1402"></a>load=fma_pure；tensor_duty=0.0；time_s=60.0 | 2.0309 | 449.2 | 43.0 | `get c:steady_thermal/8df923b9` |
| <a id="v-875625e9c65d"></a>load=duty015；tensor_duty=0.03；time_s=60.0 | 1.9049 | 434.6 | 42.0 | `get c:steady_thermal/9717452c` |
| <a id="v-117aa777548b"></a>load=duty060；tensor_duty=0.699；time_s=60.0 | 1.9044 | 532.5 | 45.0 | `get c:steady_thermal/9759061f` |
| <a id="v-b41baaaf2522"></a>load=mem_pure；tensor_duty=0.0；time_s=60.0 | 2.0324 | 294.5 | 37.0 | `get c:steady_thermal/a54c8c6d` |
| <a id="v-821d6c695d9c"></a>load=mma_pure；tensor_duty=1.0；time_s=1.0 | 1.9009 | 312.6 | 39.0 | `get c:steady_thermal/bad36b73` |
| <a id="v-a7cf603aa86b"></a>load=duty030；tensor_duty=0.18；time_s=60.0 | 1.9049 | 442.5 | 43.0 | `get c:steady_thermal/c6b8e204` |
| <a id="v-693a6d4a420d"></a>load=fma_pure；tensor_duty=0.0；time_s=10.0 | 2.0309 | 447.6 | 42.0 | `get c:steady_thermal/cdd1997a` |
| <a id="v-438e60723320"></a>load=mma_pure；tensor_duty=1.0；time_s=10.0 | 1.9016 | 600.0 | 44.0 | `get c:steady_thermal/e4f8773a` |
| <a id="v-782dd04f1904"></a>load=duty090；tensor_duty=1.0；time_s=0.1 | 1.9048 | 243.8 | 37.0 | `get c:steady_thermal/ec20b75c` |
| <a id="v-05f753b275b9"></a>load=fma_pure；tensor_duty=0.0；time_s=1.0 | 2.0308 | 242.8 | 35.0 | `get c:steady_thermal/ec4d6aec` |
| <a id="v-3e5047932833"></a>load=fma_pure；tensor_duty=0.0；time_s=1.0 | 2.0236 | 354.3 | 37.0 | `get c:steady_thermal/ed89d91e` |
| <a id="v-d870049e29cf"></a>load=fma_pure；tensor_duty=0.0；time_s=0.1 | 2.0236 | 248.3 | 32.0 | `get c:steady_thermal/ee6b2c94` |
| <a id="v-8e6e4dbeda29"></a>load=fma_pure；tensor_duty=0.0；time_s=10.0 | 2.0237 | 455.6 | 39.0 | `get c:steady_thermal/f81a21ad` |
| <a id="v-42effd2e1d72"></a>load=duty090；tensor_duty=1.0；time_s=1.0 | 1.9049 | 365.6 | 44.0 | `get c:steady_thermal/ff96e020` |

**steady**

固定条件：未列计时窗；measured；steady_thermal；cell=steady；time_s=steady。

| 操作数、并发及工作集 | f_eff_steady_ghz (GHz) | f_eff_short_ghz (GHz) | temp_steady_c (°C) | power_steady_w (W) | tau_thermal_s (s) | 授权查询 |
| --- | --- | --- | --- | --- | --- | --- |
| <a id="v-d5077c94cfc6"></a>load=mem_pure；tensor_duty=0.0；dur_s=60.5 | 2.0324 | 2.0322 | 36.9 | 289.6 | — | `get c:steady_thermal/3b748968` · [未报告字段](#missing-553d25377ef3) |
| <a id="v-f9c051268652"></a>load=fma_pure；tensor_duty=0.0；dur_s=120.1 | 2.0309 | 2.0309 | 42.6 | 437.8 | 18.3 | `get c:steady_thermal/70144b41` |
| <a id="v-872eb7ad44ab"></a>load=duty015；tensor_duty=0.03；dur_s=60.4 | 1.9049 | 1.9048 | 41.4 | 415.8 | 5.2 | `get c:steady_thermal/865ec8b8` |
| <a id="v-eb743f422132"></a>load=duty090；tensor_duty=1.0；dur_s=60.2 | 1.9049 | 1.9048 | 47.0 | 564.3 | 28.8 | `get c:steady_thermal/a03052a5` |
| <a id="v-fe1bdf816675"></a>load=mma_pure；tensor_duty=1.0；dur_s=60.1 | 1.9016 | 1.9012 | 44.9 | 568.0 | 20.1 | `get c:steady_thermal/ad38a851` |
| <a id="v-c9fcde3a84f4"></a>load=duty060；tensor_duty=0.699；dur_s=60.3 | 1.9045 | 1.9046 | 44.3 | 499.1 | 17.4 | `get c:steady_thermal/b5303c6f` |
| <a id="v-aa33d7dc3361"></a>load=fma_pure；tensor_duty=0.0；dur_s=30.0 | 2.0236 | 2.0236 | 38.9 | 424.2 | 11.3 | `get c:steady_thermal/b7f94f2a` |
| <a id="v-a9245d99acf9"></a>load=duty030；tensor_duty=0.18；dur_s=60.1 | 1.9048 | 1.9043 | 41.7 | 420.2 | 17.1 | `get c:steady_thermal/c0bb81da` |
| <a id="v-ce5b927b4a9d"></a>load=mma_pure；tensor_duty=1.0；dur_s=300.2 | 1.9047 | 1.9048 | 47.5 | 583.1 | 39.4 | `get c:steady_thermal/ebfa80f7` |

</details>

**哪些字段在所选工况缺测**

| 操作 | 这些工况未给的字段 | 对应工况数 |
| --- | --- | --- |
| <a id="missing-553d25377ef3"></a>steady_thermal | tau_thermal_s 为 null | 1 |

<a id="effective-clock"></a>

### 活跃 SM 数与有效时钟

<details>
<summary>设备规模与持续工作</summary>

[Moral 数据包](https://github.com/Antoniomv7/gb300-microbench/blob/b6d72b970142dbed778212e25b1e73cb0abf3a38/data/study-20261021T202311Z.tar.gz)

| 对象与配置 | 原统计量及值 | 计时、分母及证据 | 原件 |
| --- | --- | --- | --- |
| <a id="v-0080c7403877"></a>umma_1sm · active_sms=1，work_units=1，scale=isolated | mean_temperature_c 48.214815 °C | 作者全设备/隔离 event；loop 与 SM 采样时钟分列 · 传感器窗或 event | `analysis/umma_device_scaling.csv:2` |
| <a id="v-dfdee03256a5"></a>umma_1sm · active_sms=1，work_units=1，scale=isolated | mean_tflops 15.501544 TFLOPS | 作者全设备/隔离 event；loop 与 SM 采样时钟分列 · 传感器窗或 event | `analysis/umma_device_scaling.csv:2` |
| <a id="v-ab25be04af90"></a>umma_1sm · active_sms=1，work_units=1，scale=isolated | mean_kernel_time_ms 17.316709 ms | 作者全设备/隔离 event；loop 与 SM 采样时钟分列 · 传感器窗或 event | `analysis/umma_device_scaling.csv:2` |
| <a id="v-5a5fa55d9d56"></a>umma_1sm · active_sms=1，work_units=1，scale=isolated | mean_effective_sm_clock_mhz 1916.987440 MHz | 作者全设备/隔离 event；loop 与 SM 采样时钟分列 · 传感器窗或 event | `analysis/umma_device_scaling.csv:2` |
| <a id="v-7c40f23bcd1c"></a>umma_1sm · active_sms=1，work_units=1，scale=isolated | mean_tflops_per_sm 15.501544 TFLOPS/SM | 作者全设备/隔离 event；loop 与 SM 采样时钟分列 · 传感器窗或 event | `analysis/umma_device_scaling.csv:2` |
| <a id="v-2c76d1cfa218"></a>umma_1sm · active_sms=1，work_units=1，scale=isolated | smi_mean_sm_clock_mhz 2032.000000 MHz | 作者全设备/隔离 event；loop 与 SM 采样时钟分列 · 传感器窗或 event | `analysis/umma_device_scaling.csv:2` |
| <a id="v-ffd80352ad0f"></a>umma_1sm · active_sms=1，work_units=1，scale=isolated | mean_loop_flops_per_cycle_sm 8098.076596 FLOP/cycle/SM | 作者全设备/隔离 event；loop 与 SM 采样时钟分列 · 传感器窗或 event | `analysis/umma_device_scaling.csv:2` |
| <a id="v-d4dfdf3fc83e"></a>umma_1sm · active_sms=1，work_units=1，scale=isolated | mean_loop_total_tflops 15.523911 TFLOPS | 作者全设备/隔离 event；loop 与 SM 采样时钟分列 · 传感器窗或 event | `analysis/umma_device_scaling.csv:2` |
| <a id="v-c654ddccda90"></a>umma_1sm · active_sms=148，work_units=148，scale=device_scale | mean_temperature_c 65.909091 °C | 作者全设备/隔离 event；loop 与 SM 采样时钟分列 · 传感器窗或 event | `analysis/umma_device_scaling.csv:3` |
| <a id="v-ce567a25ff7b"></a>umma_1sm · active_sms=148，work_units=148，scale=device_scale | mean_tflops 2108.574292 TFLOPS | 作者全设备/隔离 event；loop 与 SM 采样时钟分列 · 传感器窗或 event | `analysis/umma_device_scaling.csv:3` |
| <a id="v-ac106956e3e7"></a>umma_1sm · active_sms=148，work_units=148，scale=device_scale | mean_kernel_time_ms 18.841419 ms | 作者全设备/隔离 event；loop 与 SM 采样时钟分列 · 传感器窗或 event | `analysis/umma_device_scaling.csv:3` |
| <a id="v-ae5332b26fc0"></a>umma_1sm · active_sms=148，work_units=148，scale=device_scale | mean_effective_sm_clock_mhz 1766.893242 MHz | 作者全设备/隔离 event；loop 与 SM 采样时钟分列 · 传感器窗或 event | `analysis/umma_device_scaling.csv:3` |
| <a id="v-1c3de4869d54"></a>umma_1sm · active_sms=148，work_units=148，scale=device_scale | mean_tflops_per_sm 14.247124 TFLOPS/SM | 作者全设备/隔离 event；loop 与 SM 采样时钟分列 · 传感器窗或 event | `analysis/umma_device_scaling.csv:3` |
| <a id="v-64dedb3a5992"></a>umma_1sm · active_sms=148，work_units=148，scale=device_scale | smi_mean_sm_clock_mhz 1906.765152 MHz | 作者全设备/隔离 event；loop 与 SM 采样时钟分列 · 传感器窗或 event | `analysis/umma_device_scaling.csv:3` |
| <a id="v-be38a13aecc0"></a>umma_1sm · active_sms=148，work_units=148，scale=device_scale | mean_loop_flops_per_cycle_sm 8097.756112 FLOP/cycle/SM | 作者全设备/隔离 event；loop 与 SM 采样时钟分列 · 传感器窗或 event | `analysis/umma_device_scaling.csv:3` |
| <a id="v-fe56bd47d5a2"></a>umma_1sm · active_sms=148，work_units=148，scale=device_scale | mean_loop_total_tflops 2112.024414 TFLOPS | 作者全设备/隔离 event；loop 与 SM 采样时钟分列 · 传感器窗或 event | `analysis/umma_device_scaling.csv:3` |
| <a id="v-3aa23bd67915"></a>umma_2sm · active_sms=2，work_units=1，scale=isolated | mean_temperature_c 48.939394 °C | 作者全设备/隔离 event；loop 与 SM 采样时钟分列 · 传感器窗或 event | `analysis/umma_device_scaling.csv:4` |
| <a id="v-1ff877bda7da"></a>umma_2sm · active_sms=2，work_units=1，scale=isolated | mean_tflops 30.747125 TFLOPS | 作者全设备/隔离 event；loop 与 SM 采样时钟分列 · 传感器窗或 event | `analysis/umma_device_scaling.csv:4` |
| <a id="v-58aab011be9f"></a>umma_2sm · active_sms=2，work_units=1，scale=isolated | mean_kernel_time_ms 17.460869 ms | 作者全设备/隔离 event；loop 与 SM 采样时钟分列 · 传感器窗或 event | `analysis/umma_device_scaling.csv:4` |
| <a id="v-b2e35ecc8a2c"></a>umma_2sm · active_sms=2，work_units=1，scale=isolated | mean_effective_sm_clock_mhz 1916.912615 MHz | 作者全设备/隔离 event；loop 与 SM 采样时钟分列 · 传感器窗或 event | `analysis/umma_device_scaling.csv:4` |
| <a id="v-2bac4621a29a"></a>umma_2sm · active_sms=2，work_units=1，scale=isolated | mean_tflops_per_sm 15.373562 TFLOPS/SM | 作者全设备/隔离 event；loop 与 SM 采样时钟分列 · 传感器窗或 event | `analysis/umma_device_scaling.csv:4` |
| <a id="v-3bc39952cde8"></a>umma_2sm · active_sms=2，work_units=1，scale=isolated | smi_mean_sm_clock_mhz 2032.000000 MHz | 作者全设备/隔离 event；loop 与 SM 采样时钟分列 · 传感器窗或 event | `analysis/umma_device_scaling.csv:4` |
| <a id="v-e86c516467e0"></a>umma_2sm · active_sms=2，work_units=1，scale=isolated | mean_loop_flops_per_cycle_sm 8032.136030 FLOP/cycle/SM | 作者全设备/隔离 event；loop 与 SM 采样时钟分列 · 传感器窗或 event | `analysis/umma_device_scaling.csv:4` |
| <a id="v-aeacdc5ac7ea"></a>umma_2sm · active_sms=2，work_units=1，scale=isolated | mean_loop_total_tflops 30.793806 TFLOPS | 作者全设备/隔离 event；loop 与 SM 采样时钟分列 · 传感器窗或 event | `analysis/umma_device_scaling.csv:4` |
| <a id="v-4e89b785a5ac"></a>umma_2sm · active_sms=148，work_units=74，scale=device_scale | mean_temperature_c 66.618687 °C | 作者全设备/隔离 event；loop 与 SM 采样时钟分列 · 传感器窗或 event | `analysis/umma_device_scaling.csv:5` |
| <a id="v-8484c513be7e"></a>umma_2sm · active_sms=148，work_units=74，scale=device_scale | mean_tflops 2102.743555 TFLOPS | 作者全设备/隔离 event；loop 与 SM 采样时钟分列 · 传感器窗或 event | `analysis/umma_device_scaling.csv:5` |
| <a id="v-7660d21e9643"></a>umma_2sm · active_sms=148，work_units=74，scale=device_scale | mean_kernel_time_ms 18.893626 ms | 作者全设备/隔离 event；loop 与 SM 采样时钟分列 · 传感器窗或 event | `analysis/umma_device_scaling.csv:5` |
| <a id="v-d0bd7398f063"></a>umma_2sm · active_sms=148，work_units=74，scale=device_scale | mean_effective_sm_clock_mhz 1776.411565 MHz | 作者全设备/隔离 event；loop 与 SM 采样时钟分列 · 传感器窗或 event | `analysis/umma_device_scaling.csv:5` |
| <a id="v-fd90658ac1c7"></a>umma_2sm · active_sms=148，work_units=74，scale=device_scale | mean_tflops_per_sm 14.207727 TFLOPS/SM | 作者全设备/隔离 event；loop 与 SM 采样时钟分列 · 传感器窗或 event | `analysis/umma_device_scaling.csv:5` |
| <a id="v-f13473225ba9"></a>umma_2sm · active_sms=148，work_units=74，scale=device_scale | smi_mean_sm_clock_mhz 1920.646465 MHz | 作者全设备/隔离 event；loop 与 SM 采样时钟分列 · 传感器窗或 event | `analysis/umma_device_scaling.csv:5` |
| <a id="v-24c98f7bcd47"></a>umma_2sm · active_sms=148，work_units=74，scale=device_scale | mean_loop_flops_per_cycle_sm 8028.442856 FLOP/cycle/SM | 作者全设备/隔离 event；loop 与 SM 采样时钟分列 · 传感器窗或 event | `analysis/umma_device_scaling.csv:5` |
| <a id="v-14dbc2ca0d26"></a>umma_2sm · active_sms=148，work_units=74，scale=device_scale | mean_loop_total_tflops 2105.987075 TFLOPS | 作者全设备/隔离 event；loop 与 SM 采样时钟分列 · 传感器窗或 event | `analysis/umma_device_scaling.csv:5` |
| <a id="v-cc8fa494d023"></a>umma_1sm | mean_power_w 1095.545416 W | 10 s 预热，约 30 s 传感器窗；单独功耗 campaign · warmup_ms=10000，duration_ms=30000 · 传感器窗或 event | `analysis/umma_power.csv:2` |
| <a id="v-357f17c6e6a1"></a>umma_1sm | mean_sustained_tflops 2102.002628 TFLOPS | 10 s 预热，约 30 s 传感器窗；单独功耗 campaign · warmup_ms=10000，duration_ms=30000 · 传感器窗或 event | `analysis/umma_power.csv:2` |
| <a id="v-2762c0ffb858"></a>umma_1sm | mean_sm_clock_mhz 1901.768066 MHz | 10 s 预热，约 30 s 传感器窗；单独功耗 campaign · warmup_ms=10000，duration_ms=30000 · 传感器窗或 event | `analysis/umma_power.csv:2` |
| <a id="v-0aaafe4b5de2"></a>umma_1sm | mean_temperature_c 66.632512 °C | 10 s 预热，约 30 s 传感器窗；单独功耗 campaign · warmup_ms=10000，duration_ms=30000 · 传感器窗或 event | `analysis/umma_power.csv:2` |
| <a id="v-cca8abcf784f"></a>umma_1sm | minimum_gpu_duty_fraction 0.999515 fraction | 10 s 预热，约 30 s 传感器窗；单独功耗 campaign · warmup_ms=10000，duration_ms=30000 · 传感器窗或 event | `analysis/umma_power.csv:2` |
| <a id="v-cdeb5561dfb5"></a>umma_2sm | mean_power_w 1091.374057 W | 10 s 预热，约 30 s 传感器窗；单独功耗 campaign · warmup_ms=10000，duration_ms=30000 · 传感器窗或 event | `analysis/umma_power.csv:3` |
| <a id="v-737c4c1e80f5"></a>umma_2sm | mean_sustained_tflops 2100.580827 TFLOPS | 10 s 预热，约 30 s 传感器窗；单独功耗 campaign · warmup_ms=10000，duration_ms=30000 · 传感器窗或 event | `analysis/umma_power.csv:3` |
| <a id="v-c760a412dc2b"></a>umma_2sm | mean_sm_clock_mhz 1919.279685 MHz | 10 s 预热，约 30 s 传感器窗；单独功耗 campaign · warmup_ms=10000，duration_ms=30000 · 传感器窗或 event | `analysis/umma_power.csv:3` |
| <a id="v-089ced016cb4"></a>umma_2sm | mean_temperature_c 64.119933 °C | 10 s 预热，约 30 s 传感器窗；单独功耗 campaign · warmup_ms=10000，duration_ms=30000 · 传感器窗或 event | `analysis/umma_power.csv:3` |
| <a id="v-183b6b19dfb0"></a>umma_2sm | minimum_gpu_duty_fraction 0.999508 fraction | 10 s 预热，约 30 s 传感器窗；单独功耗 campaign · warmup_ms=10000，duration_ms=30000 · 传感器窗或 event | `analysis/umma_power.csv:3` |

</details>

**原件的适用条件**

| 可作的判断 | 原设备、单位或仍缺的证据 | 原件定位 |
| --- | --- | --- |
| <a id="v-2b3b2986fcd1"></a>mean_sm_clock_mhz 1901.768066 MHz | umma_1sm，三组板功耗遥测窗，10 s warm-up + 30 s; observed average board 1095.545416 W, 66.632512 °C; limit 1100 W &#124; 同实验板功率与 SM clock；访存探针没有热稳态匹配 | [发布者原件](https://github.com/Antoniomv7/gb300-microbench/tree/b6d72b970142dbed778212e25b1e73cb0abf3a38) runs/study-20261021T202311Z/analysis/umma_power.csv L2 mean_sm_clock_mhz |
| <a id="v-a96a52cafa68"></a>mean_sm_clock_mhz 1919.279685 MHz | umma_2sm，三组板功耗遥测窗，10 s warm-up + 30 s; observed average board 1091.374057 W, 64.119933 °C; limit 1100 W &#124; 同实验板功率与 SM clock；访存探针没有热稳态匹配 | [发布者原件](https://github.com/Antoniomv7/gb300-microbench/tree/b6d72b970142dbed778212e25b1e73cb0abf3a38) runs/study-20261021T202311Z/analysis/umma_power.csv L3 mean_sm_clock_mhz |

<a id="gpu-gates"></a>

### 采集环境和同机干扰

<details>
<summary>测量工况</summary>

固定条件：未列计时窗；环境门禁日志，仅回引。

| 原操作、窗口与状态 | 操作数、并发及工作集 | 所测量与读数 | 授权查询 |
| --- | --- | --- | --- |
| <a id="v-5d32820c38c7"></a>async_occupancy_gpu_log<br>采集 clean=False。只判断本次采集环境。 | environment_gate=idx=2，clean=False | 源格只有状态、执行旁证或探针返回量 | `get c:async_occupancy_gpu_log/036bfb51` |
| <a id="v-c6f8c5c9e2c9"></a>async_occupancy_gpu_log<br>采集 clean=True。只判断本次采集环境。 | environment_gate=idx=2，clean=True | 源格只有状态、执行旁证或探针返回量 | `get c:async_occupancy_gpu_log/08924f95` |
| <a id="v-783d95fc6ed3"></a>async_occupancy_gpu_log<br>采集 clean=True。只判断本次采集环境。 | environment_gate=idx=2，clean=True | 源格只有状态、执行旁证或探针返回量 | `get c:async_occupancy_gpu_log/0b120721` |
| <a id="v-30d88776810f"></a>async_occupancy_gpu_log<br>采集 clean=True。只判断本次采集环境。 | environment_gate=idx=2，clean=True | 源格只有状态、执行旁证或探针返回量 | `get c:async_occupancy_gpu_log/0d5bbccf` |
| <a id="v-ded4d9e8a42f"></a>async_occupancy_gpu_log<br>采集 clean=True。只判断本次采集环境。 | environment_gate=idx=2，clean=True | 源格只有状态、执行旁证或探针返回量 | `get c:async_occupancy_gpu_log/0edc50ba` |
| <a id="v-1bfde14b0c69"></a>async_occupancy_gpu_log<br>采集 clean=True。只判断本次采集环境。 | environment_gate=idx=2，clean=True | 源格只有状态、执行旁证或探针返回量 | `get c:async_occupancy_gpu_log/1121bcba` |
| <a id="v-5ffcd88f4aa9"></a>async_occupancy_gpu_log<br>采集 clean=False。只判断本次采集环境。 | environment_gate=idx=2，clean=False | 源格只有状态、执行旁证或探针返回量 | `get c:async_occupancy_gpu_log/12b77489` |
| <a id="v-b099c9abc5cf"></a>async_occupancy_gpu_log<br>采集 clean=True。只判断本次采集环境。 | environment_gate=idx=2，clean=True | 源格只有状态、执行旁证或探针返回量 | `get c:async_occupancy_gpu_log/13a41f7e` |
| <a id="v-662ed432f85f"></a>async_occupancy_gpu_log<br>采集 clean=False。只判断本次采集环境。 | environment_gate=idx=2，clean=False | 源格只有状态、执行旁证或探针返回量 | `get c:async_occupancy_gpu_log/168f23f3` |
| <a id="v-aea2b65bf6cc"></a>async_occupancy_gpu_log<br>采集 clean=False。只判断本次采集环境。 | environment_gate=idx=2，clean=False | 源格只有状态、执行旁证或探针返回量 | `get c:async_occupancy_gpu_log/1823fa6f` |
| <a id="v-ad313ed4932c"></a>async_occupancy_gpu_log<br>采集 clean=True。只判断本次采集环境。 | environment_gate=idx=2，clean=True | 源格只有状态、执行旁证或探针返回量 | `get c:async_occupancy_gpu_log/18c221e9` |
| <a id="v-752219dba409"></a>async_occupancy_gpu_log<br>采集 clean=False。只判断本次采集环境。 | environment_gate=idx=2，clean=False | 源格只有状态、执行旁证或探针返回量 | `get c:async_occupancy_gpu_log/19abba14` |
| <a id="v-b9b2f2b9c924"></a>async_occupancy_gpu_log<br>采集 clean=True。只判断本次采集环境。 | environment_gate=idx=2，clean=True | 源格只有状态、执行旁证或探针返回量 | `get c:async_occupancy_gpu_log/19f56007` |
| <a id="v-5e9123231705"></a>async_occupancy_gpu_log<br>采集 clean=False。只判断本次采集环境。 | environment_gate=idx=2，clean=False | 源格只有状态、执行旁证或探针返回量 | `get c:async_occupancy_gpu_log/1a342fbe` |
| <a id="v-9463e40f2775"></a>async_occupancy_gpu_log<br>采集 clean=True。只判断本次采集环境。 | environment_gate=idx=2，clean=True | 源格只有状态、执行旁证或探针返回量 | `get c:async_occupancy_gpu_log/1e124474` |
| <a id="v-7cb19abcb02f"></a>async_occupancy_gpu_log<br>采集 clean=False。只判断本次采集环境。 | environment_gate=idx=2，clean=False | 源格只有状态、执行旁证或探针返回量 | `get c:async_occupancy_gpu_log/23dcd2ce` |
| <a id="v-0776339c8a37"></a>async_occupancy_gpu_log<br>采集 clean=True。只判断本次采集环境。 | environment_gate=idx=2，clean=True | 源格只有状态、执行旁证或探针返回量 | `get c:async_occupancy_gpu_log/251d59c4` |
| <a id="v-f82a7cdb3421"></a>async_occupancy_gpu_log<br>采集 clean=False。只判断本次采集环境。 | environment_gate=idx=2，clean=False | 源格只有状态、执行旁证或探针返回量 | `get c:async_occupancy_gpu_log/28732149` |
| <a id="v-bb16df318933"></a>async_occupancy_gpu_log<br>采集 clean=True。只判断本次采集环境。 | environment_gate=idx=2，clean=True | 源格只有状态、执行旁证或探针返回量 | `get c:async_occupancy_gpu_log/28d2b6cd` |
| <a id="v-cbea03b9dcd5"></a>async_occupancy_gpu_log<br>采集 clean=True。只判断本次采集环境。 | environment_gate=idx=2，clean=True | 源格只有状态、执行旁证或探针返回量 | `get c:async_occupancy_gpu_log/2a09abb4` |
| <a id="v-6ce8248af2bd"></a>async_occupancy_gpu_log<br>采集 clean=True。只判断本次采集环境。 | environment_gate=idx=2，clean=True | 源格只有状态、执行旁证或探针返回量 | `get c:async_occupancy_gpu_log/2a7ce1c1` |
| <a id="v-81d726df6bcf"></a>async_occupancy_gpu_log<br>采集 clean=True。只判断本次采集环境。 | environment_gate=idx=2，clean=True | 源格只有状态、执行旁证或探针返回量 | `get c:async_occupancy_gpu_log/333c55e5` |
| <a id="v-c9f6d2a4d959"></a>async_occupancy_gpu_log<br>采集 clean=True。只判断本次采集环境。 | environment_gate=idx=2，clean=True | 源格只有状态、执行旁证或探针返回量 | `get c:async_occupancy_gpu_log/4e172681` |
| <a id="v-2e77173618b3"></a>async_occupancy_gpu_log<br>采集 clean=True。只判断本次采集环境。 | environment_gate=idx=2，clean=True | 源格只有状态、执行旁证或探针返回量 | `get c:async_occupancy_gpu_log/62a407d0` |
| <a id="v-d5fd763d930a"></a>async_occupancy_gpu_log<br>采集 clean=True。只判断本次采集环境。 | environment_gate=idx=2，clean=True | 源格只有状态、执行旁证或探针返回量 | `get c:async_occupancy_gpu_log/a60e6d20` |
| <a id="v-6dc77d0c7821"></a>async_occupancy_gpu_log<br>采集 clean=True。只判断本次采集环境。 | environment_gate=idx=2，clean=True | 源格只有状态、执行旁证或探针返回量 | `get c:async_occupancy_gpu_log/a923aa6f` |
| <a id="v-f0c93c13754e"></a>async_occupancy_gpu_log<br>采集 clean=True。只判断本次采集环境。 | environment_gate=idx=2，clean=True | 源格只有状态、执行旁证或探针返回量 | `get c:async_occupancy_gpu_log/ac80a674` |
| <a id="v-61cd1d17dcbf"></a>async_occupancy_gpu_log<br>采集 clean=True。只判断本次采集环境。 | environment_gate=idx=2，clean=True | 源格只有状态、执行旁证或探针返回量 | `get c:async_occupancy_gpu_log/be556de7` |
| <a id="v-834d8b2a9615"></a>async_occupancy_gpu_log<br>采集 clean=True。只判断本次采集环境。 | environment_gate=idx=2，clean=True | 源格只有状态、执行旁证或探针返回量 | `get c:async_occupancy_gpu_log/bfa6969c` |
| <a id="v-363aa67f57fa"></a>async_occupancy_gpu_log<br>采集 clean=True。只判断本次采集环境。 | environment_gate=idx=2，clean=True | 源格只有状态、执行旁证或探针返回量 | `get c:async_occupancy_gpu_log/dbc559fc` |
| <a id="v-38234fab3046"></a>async_occupancy_gpu_log<br>采集 clean=True。只判断本次采集环境。 | environment_gate=idx=2，clean=True | 源格只有状态、执行旁证或探针返回量 | `get c:async_occupancy_gpu_log/e940e0e5` |
| <a id="v-5f643b50747d"></a>async_occupancy_gpu_log<br>采集 clean=True。只判断本次采集环境。 | environment_gate=idx=2，clean=True | 源格只有状态、执行旁证或探针返回量 | `get c:async_occupancy_gpu_log/f6c408dc` |

</details>

<details>
<summary>测量工况</summary>

固定条件：未列计时窗；环境门禁日志，仅回引；采集 clean=原格未给。只判断本次采集环境。。

| 原操作、窗口与状态 | 操作数、并发及工作集 | 所测量与读数 | 授权查询 |
| --- | --- | --- | --- |
| <a id="v-13845b0c58b4"></a>sched5_gpu_log | environment_gate=event=transition，verdict=BUSY | 源格只有状态、执行旁证或探针返回量 | `get c:sched5_gpu_log/1f52b868` |
| <a id="v-57b8504046c7"></a>sched5_gpu_log | event=transition；verdict=CLEAN；note=他人进程退出 | 源格只有状态、执行旁证或探针返回量 | `get c:sched5_gpu_log/7a461484` |
| <a id="v-98392fd5217a"></a>sched5_gpu_log | environment_gate=event=gate，verdict=BUSY | 源格只有状态、执行旁证或探针返回量 | `get c:sched5_gpu_log/7a63cd03` |
| <a id="v-1d69e625f34f"></a>sched5_gpu_log | event=transition；verdict=CLEAN | 源格只有状态、执行旁证或探针返回量 | `get c:sched5_gpu_log/7b1c2dc5` |
| <a id="v-2c6389b2eca5"></a>sched256k+carveout | event=gate_abort；probe=sched256k+carveout；verdict=PRE-BUSY；action=aborted | 源格只有状态、执行旁证或探针返回量 | `get c:sched5_gpu_log/7b581c21` |
| <a id="v-0d2dfad0cd8c"></a>sched5_gpu_log | environment_gate=event=session_start，verdict=BUSY | 源格只有状态、执行旁证或探针返回量 | `get c:sched5_gpu_log/8489107f` |
| <a id="v-b526a43019e3"></a>sched5_gpu_log | environment_gate=event=gate，verdict=BUSY | 源格只有状态、执行旁证或探针返回量 | `get c:sched5_gpu_log/88738bb8` |
| <a id="v-cc8053b6543f"></a>sched5_gpu_log | environment_gate=event=run，verdict=KEEP | 源格只有状态、执行旁证或探针返回量 | `get c:sched5_gpu_log/9ba3be69` |
| <a id="v-8c25f16238f9"></a>sched5_gpu_log | event=transition；verdict=BUSY | 源格只有状态、执行旁证或探针返回量 | `get c:sched5_gpu_log/e4c03af7` |
| <a id="v-0232345ec210"></a>sched5_gpu_log | environment_gate=event=run，verdict=DISCARD | 源格只有状态、执行旁证或探针返回量 | `get c:sched5_gpu_log/e9938924` |
| <a id="v-42925e9433b5"></a>sched5_gpu_log | environment_gate=event=transition，verdict=BUSY | 源格只有状态、执行旁证或探针返回量 | `get c:sched5_gpu_log/ec0d260b` |
| <a id="v-7a8d72ff4340"></a>sched5_gpu_log | event=transition；verdict=CLEAN | 源格只有状态、执行旁证或探针返回量 | `get c:sched5_gpu_log/f35b7f20` |

</details>

<details>
<summary>测量工况</summary>

固定条件：未列计时窗；环境门禁日志，仅回引；采集 clean=原格未给。只判断本次采集环境。；steady_thermal_gpu_log。

| 操作数、并发及工作集 | 所测量与读数 | 授权查询 |
| --- | --- | --- |
| <a id="v-6bf76f5881d2"></a>contaminated=False；environment_gate=cfg=duty060，contaminated=False，n_gate_polls=8 | 源格只有状态、执行旁证或探针返回量 | `get c:steady_thermal_gpu_log/0de603c1` |
| <a id="v-403ab541e502"></a>contaminated=False；environment_gate=cfg=duty015，contaminated=False，n_gate_polls=8 | 源格只有状态、执行旁证或探针返回量 | `get c:steady_thermal_gpu_log/114d7f95` |
| <a id="v-881ab2d6fbb9"></a>contaminated=False；environment_gate=cfg=fma_pure，contaminated=False，n_gate_polls=4 | 源格只有状态、执行旁证或探针返回量 | `get c:steady_thermal_gpu_log/737a3091` |
| <a id="v-d55bdd6b17db"></a>contaminated=False；environment_gate=cfg=mem_pure，contaminated=False，n_gate_polls=8 | 源格只有状态、执行旁证或探针返回量 | `get c:steady_thermal_gpu_log/79650fa7` |
| <a id="v-fd4644c5e864"></a>contaminated=False；environment_gate=cfg=duty090，contaminated=False，n_gate_polls=8 | 源格只有状态、执行旁证或探针返回量 | `get c:steady_thermal_gpu_log/a38de922` |
| <a id="v-c245025f9596"></a>contaminated=False；environment_gate=cfg=mma_pure，contaminated=False，n_gate_polls=8 | 源格只有状态、执行旁证或探针返回量 | `get c:steady_thermal_gpu_log/a79b4270` |
| <a id="v-b38c0e8b592e"></a>contaminated=False；environment_gate=cfg=mma_pure，contaminated=False，n_gate_polls=37 | 源格只有状态、执行旁证或探针返回量 | `get c:steady_thermal_gpu_log/d4524bdc` |
| <a id="v-59257c3aa7ff"></a>contaminated=False；environment_gate=cfg=duty030，contaminated=False，n_gate_polls=8 | 源格只有状态、执行旁证或探针返回量 | `get c:steady_thermal_gpu_log/d4dbecb0` |
| <a id="v-4629e972961d"></a>contaminated=False；environment_gate=cfg=fma_pure，contaminated=False，n_gate_polls=15 | 源格只有状态、执行旁证或探针返回量 | `get c:steady_thermal_gpu_log/e8a51f78` |
| <a id="v-674e92ab0a06"></a>contaminated=True；environment_gate=cfg=mma_pure，contaminated=True，n_gate_polls=37 | 源格只有状态、执行旁证或探针返回量 | `get c:steady_thermal_gpu_log/ec013d33` |

</details>

<a id="details-power-thermal"></a>

### 功耗、稳态和温度 · [卡型概览](../../../hardware/nvidia/B300_hardware_datasheet.md#power-thermal)

<a id="reading-power"></a>

HGX 的 1,100 W 为可配置单卡 TDP。Moral 同机两种 BF16 UMMA 工作负载在 10 s 预热后的 30 s 窗口报 1,095.545416 与 1,091.374057 W。其三个 campaign 各保留遥测窗口。DGX 系统额定供电为 14.5 kW（母排）或 15.1 kW（PSU），标准 10 RU 系统为风冷。 旧稿把液冷写成普遍要求，DGX 风冷构成反例。对特定 L20D 部署仍需现场交付规格。

**固定测量或模型曲线的逐点值**

单位、来源与测量轴：原 unit 未列；下标为返回顺序，物理轴未列 · unknown。

| 确切原字段 | 返回下标 → 原值 | 回查一个实见点 |
| --- | --- | --- |
| <a id="v-4f37cb9c81ff"></a>`steady_thermal.by_load.duty015.items` | 0→1.9048，1→1.9048，2→1.9049，3→1.9049 | `get q:arch/steady_thermal.by_load.duty015.items[0]` · `q:arch/steady_thermal.by_load.duty015.items` + 表内方括号下标 |
| <a id="v-2139e09f8733"></a>`steady_thermal.by_load.duty030.items` | 0→1.9043，1→1.9048，2→1.9047，3→1.9049 | `get q:arch/steady_thermal.by_load.duty030.items[0]` · `q:arch/steady_thermal.by_load.duty030.items` + 表内方括号下标 |
| <a id="v-db6967befd05"></a>`steady_thermal.by_load.duty060.items` | 0→1.9046，1→1.9048，2→1.9047，3→1.9044 | `get q:arch/steady_thermal.by_load.duty060.items[0]` · `q:arch/steady_thermal.by_load.duty060.items` + 表内方括号下标 |
| <a id="v-61eff26db990"></a>`steady_thermal.by_load.duty090.items` | 0→1.9048，1→1.9049，2→1.9048，3→1.9049 | `get q:arch/steady_thermal.by_load.duty090.items[0]` · `q:arch/steady_thermal.by_load.duty090.items` + 表内方括号下标 |
| <a id="v-741c750fb471"></a>`steady_thermal.by_load.fma_pure.items` | 0→2.0309，1→2.0308，2→2.0309，3→2.0309 | `get q:arch/steady_thermal.by_load.fma_pure.items[0]` · `q:arch/steady_thermal.by_load.fma_pure.items` + 表内方括号下标 |
| <a id="v-f41e9a7e7889"></a>`steady_thermal.by_load.mem_pure.items` | 0→2.0322，1→2.0324，2→2.0324，3→2.0324 | `get q:arch/steady_thermal.by_load.mem_pure.items[0]` · `q:arch/steady_thermal.by_load.mem_pure.items` + 表内方括号下标 |
| <a id="v-8901bc52689c"></a>`steady_thermal.by_load.mma_pure.items` | 0→1.9048，1→1.9049，2→1.904，3→1.9048，4→1.9048 | `get q:arch/steady_thermal.by_load.mma_pure.items[0]` · `q:arch/steady_thermal.by_load.mma_pure.items` + 表内方括号下标 |

**参数选择**

| ATH 字段与授权查询 | 量、单位及状态 | 原条件与窗口 |
| --- | --- | --- |
| <a id="v-9e7b4b132caa"></a>`get q:arch/clocks.cudacore_ghz` | 2.028 GHz measured | dimensions=[2.028 GHz] |
| <a id="v-191353ad4fbe"></a>`get q:arch/clocks.nominal_ghz` | 2.032 measured | — |
| <a id="v-998927a45b51"></a>`get q:arch/clocks.tensor_ghz` | 1.902 GHz measured | dimensions=[1.902 GHz] |

**参数选择**

| ATH 字段与授权查询 | 量、单位及状态 | 原条件与窗口 |
| --- | --- | --- |
| <a id="v-7786ca8e3053"></a>`get q:arch/steady_thermal.cross_gpu.todo` | [gpu0, gpu1, gpu3, gpu4, gpu6, gpu7] unknown | — |

**参数选择**

| ATH 字段与授权查询 | 量、单位及状态 |
| --- | --- |
| <a id="v-3d257c1f9f8e"></a>`get q:code/facts._build_b300.clocks%2Ecudacore_ghz` | 2.028 unknown；代码/跨架构表 |
| <a id="v-189634220658"></a>`get q:code/facts._build_b300.clocks%2Enominal_ghz` | 2.032 unknown；代码/跨架构表 |
| <a id="v-6de28f6bcb3e"></a>`get q:code/facts._build_b300.clocks%2Etensor_ghz` | 1.902 unknown；代码/跨架构表 |

<details>
<summary>条件、模型字段与读数</summary>

| ATH 字段与授权查询 | 量、单位及状态 | 原条件与窗口 |
| --- | --- | --- |
| <a id="v-40e52eb5f41a"></a>`get q:l2/gpu.sm_clock_domain.frequency_mhz` | 2028 measured | [clock64] |
| <a id="v-fa8f26c5d60e"></a>`get q:l2/gpu.sm_clock_domain.nominal_max_boost_mhz` | 2032 measured | — |
| <a id="v-111a5de1bfd6"></a>`get q:l2/gpu.sm_clock_domain.scope` | SM 的整数、FP32、LSU、SFU 和张量执行采用共享的 SM 时钟。负载会改变有效频率。 unknown | — |
| <a id="v-00632d9dcab5"></a>`get q:l2/gpu.sm_clock_domain.sustained_under_fma_mhz` | 2028 measured | — |
| <a id="v-9dd7d8aa9480"></a>`get q:l2/gpu.sm_clock_domain.sustained_under_mma_mhz` | 1902 measured | — |
| <a id="v-d6a617a1f356"></a>`get q:l2/gpu.tc_clock_domain.frequency_mhz` | 1902 measured | [clock64] |
| <a id="v-3fca8b6ef243"></a>`get q:l2/gpu.tc_clock_domain.nominal_max_boost_mhz` | 2032 measured | — |
| <a id="v-7c673b3f587b"></a>`get q:l2/gpu.tc_clock_domain.scope` | 该条按 MMA 引起的 SM DVFS 降频解释张量有效时钟。时钟拓扑与不同负载下观察到的 GHz 分开写。 unknown | — |
| <a id="v-b6069db63d51"></a>`get q:l2/gpu.tc_clock_domain.separate_from_sm_clock` | false measured | — |

</details>

**历史规格**

**B300**

| 参数 | 原列名、数值及口径 | 适用范围与固定来源 |
| --- | --- | --- |
| <a id="v-542bfe628751"></a>TDP | Value = Up to 1,100 W (architecture-analysis value; verify the deployed platform) | NVIDIA B300 Data Center GPU (GB300 / sm_103) / Memory Specifications · [hardware_specs_b300.md L41](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L41) |
| <a id="v-9b71c437f21b"></a>Cooling | Value = Liquid-cooled | NVIDIA B300 Data Center GPU (GB300 / sm_103) / Memory Specifications；历史液冷断言遇到 DGX B300 的 10 RU 风冷系统，对应板型须另证。 规格或系统对照见 H20。 · [hardware_specs_b300.md L43](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L43) |
| <a id="v-2f52983b5da2"></a>TDP | B300 (GB300 / sm_103) = Up to 1,100 W (provisional) | B300 vs B200 Key Differences · [hardware_specs_b300.md L79](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L79) |
| <a id="v-d291e4478199"></a>Cooling | B300 (GB300 / sm_103) = Liquid-cooled | B300 vs B200 Key Differences · [hardware_specs_b300.md L80](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/blackwell-ultra/hardware-specs/hardware_specs_b300.md?plain=1#L80) |

<details>
<summary>采集实例或工作负载</summary>

[Moral 数据包](https://github.com/Antoniomv7/gb300-microbench/blob/b6d72b970142dbed778212e25b1e73cb0abf3a38/data/study-20261021T202311Z.tar.gz)

Moral 的 `campaign-1/ncu/00_ldgsts_s2_bif16.ncu-rep`，同名 CSV 第 3 行，列号从 1 计。 Moral 的 00_ldgsts_s2_bif16 报告；NCU 2025.4.0.0。 34/34 同一研究机报告、原 CSV 与重导入一致；设备级字段

| NCU 设备字段 | 报告值 | CSV 列 |
| --- | --- | --- |
| <a id="v-62503e14710a"></a>device__attribute_clock_rate | 2032000.00 CSV 单位行为空；kHz（设备属性） | 26 |
| <a id="v-1d271c487ccd"></a>device__attribute_max_gpu_frequency_khz | 2032000.00 CSV 单位行为空；kHz（设备属性） | 85 |
| <a id="v-3a2f5f477f92"></a>device__attribute_max_mem_frequency_khz | 3996000.00 CSV 单位行为空；kHz（设备属性） | 91 |
| <a id="v-a36bd5e8406c"></a>device__attribute_memory_clock_rate | 3996000.00 CSV 单位行为空；kHz（设备属性） | 145 |

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="v-72661fda1fbd"></a>mean_power_w | 1095.545416 W | Moral 的 00_ldgsts_s2_bif16 报告；NCU 2025.4.0.0。 umma_1sm；全卡 sustained；预热 10000 ms，采样 30000 ms，三 campaign，power limit 1100 W。 | `analysis/umma_power.csv:2#mean_power_w` |
| <a id="v-ca0ad469eae7"></a>mean_sm_clock_mhz | 1901.768066 MHz | Moral 的 00_ldgsts_s2_bif16 报告；NCU 2025.4.0.0。 umma_1sm；全卡 sustained；预热 10000 ms，采样 30000 ms，三 campaign，power limit 1100 W。 | `analysis/umma_power.csv:2#mean_sm_clock_mhz` |
| <a id="v-fef60d6c880c"></a>mean_temperature_c | 66.632512 °C | Moral 的 00_ldgsts_s2_bif16 报告；NCU 2025.4.0.0。 umma_1sm；全卡 sustained；预热 10000 ms，采样 30000 ms，三 campaign，power limit 1100 W。 | `analysis/umma_power.csv:2#mean_temperature_c` |
| <a id="v-2f6d51b9ece5"></a>mean_sustained_tflops | 2102.002628 TFLOP/s | Moral 的 00_ldgsts_s2_bif16 报告；NCU 2025.4.0.0。 umma_1sm；全卡 sustained；预热 10000 ms，采样 30000 ms，三 campaign，power limit 1100 W。 | `analysis/umma_power.csv:2#mean_sustained_tflops` |
| <a id="v-de5cf6ade4d1"></a>minimum_gpu_duty_fraction | 0.999515 fraction | Moral 的 00_ldgsts_s2_bif16 报告；NCU 2025.4.0.0。 umma_1sm；全卡 sustained；预热 10000 ms，采样 30000 ms，三 campaign，power limit 1100 W。 | `analysis/umma_power.csv:2#minimum_gpu_duty_fraction` |
| <a id="v-ae0eeb0db85e"></a>mean_power_w | 1091.374057 W | Moral 的 00_ldgsts_s2_bif16 报告；NCU 2025.4.0.0。 umma_2sm；全卡 sustained；预热 10000 ms，采样 30000 ms，三 campaign，power limit 1100 W。 | `analysis/umma_power.csv:3#mean_power_w` |
| <a id="v-02368bee7800"></a>mean_sm_clock_mhz | 1919.279685 MHz | Moral 的 00_ldgsts_s2_bif16 报告；NCU 2025.4.0.0。 umma_2sm；全卡 sustained；预热 10000 ms，采样 30000 ms，三 campaign，power limit 1100 W。 | `analysis/umma_power.csv:3#mean_sm_clock_mhz` |
| <a id="v-eb8a0d20f9e9"></a>mean_temperature_c | 64.119933 °C | Moral 的 00_ldgsts_s2_bif16 报告；NCU 2025.4.0.0。 umma_2sm；全卡 sustained；预热 10000 ms，采样 30000 ms，三 campaign，power limit 1100 W。 | `analysis/umma_power.csv:3#mean_temperature_c` |
| <a id="v-974d5ba37a13"></a>mean_sustained_tflops | 2100.580827 TFLOP/s | Moral 的 00_ldgsts_s2_bif16 报告；NCU 2025.4.0.0。 umma_2sm；全卡 sustained；预热 10000 ms，采样 30000 ms，三 campaign，power limit 1100 W。 | `analysis/umma_power.csv:3#mean_sustained_tflops` |
| <a id="v-31fca0615fc0"></a>minimum_gpu_duty_fraction | 0.999508 fraction | Moral 的 00_ldgsts_s2_bif16 报告；NCU 2025.4.0.0。 umma_2sm；全卡 sustained；预热 10000 ms，采样 30000 ms，三 campaign，power limit 1100 W。 | `analysis/umma_power.csv:3#minimum_gpu_duty_fraction` |

</details>

**ATH 实例与模型**

适用范围：ATH B300 / sm_103 系列；原机/编译版本只取该键明示内容。
