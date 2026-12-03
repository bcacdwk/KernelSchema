# fp8_scaled_grouped_gemm：事实去向

R1 修订 root/wide 四处指引及 Version 6/3，此后正文未改。指引落在 dispatch.scope（采样驻留/限制）和两条 selected_for；完整 selector 见下表。

| 原事实 | 当前落点 |
| --- | --- |
| 双完整引擎、共享Contract、无from、when重叠 | 两份 plan 与 designs；root非自动兜底，engine2只属wide局部臂。 |
| 整块写回、dual、bstream、abox、诊断 | 新五条与 fp8gg_umma.cu 同名分支；双issuer的通知1→2、整块环4→3与staging、框降级的字节预告同时调整。 |
| 调用/缓存 | solution.py::Model.forward/fp8umma_run：检查(1,128,128)/MN，忽略mma_sm/backend/alignment；weakref仅六对象身份，graph仅指针/尺寸，复用不得set_/resize_。selector按(indptr,G,m,n,k)缓存，原位改indptr会陈旧选路，设备仍每次建调度表。 |
| 失败/平台 | D2H或同步失败回0；主map失败1002/shared不足1003。graph失败先禁图再direct，engine2 direct失败永久回1。架构/流/全局缓存绑定device0，不支持跨设备切换。 |
| 数值/未展开 | 后置scale不同结合序，有限scale相乘可溢出，零载荷亦可inf*0→NaN；atol.01/rtol.05/零失配缺比较公式，相对基准Source only。非Blackwell fp8gg_bm64独立mma.sync/cp.async未展开。冻结kb均偶数，奇数K尾不在域内。 |

selector（fp8gg_umma.cu::sched_policy）：共同前提n%256=0、ne>0、nSM>0，items256=mtiles*(n/256)；以下任一命中先选1，否则0，再以kb≤20且2*mtiles≥3*ne升2。n整除仅必要条件。

| kb | items256 | mtiles |
| --- | --- | --- |
| ≥32 | ≥4*nSM | ≥4*ne |
| 32..48 | 2*items256≥5*nSM | ≥ne |
| ≥16 | ≥8*nSM | ≥2*ne |
| 8..12 | ≥10*nSM | ≥ne |
| ≥16 | ≥8*nSM | =ne |
| 8..20 | ≥4*nSM | ≥2*ne |

驻留：performance/ncu/0.csv–9.csv各5次，动态shared为232448/230400/214016B，driver另1024B，每SM上限233472B，shared occupancy limit均1；仅支持该采样构建一CTA驻留上限，不保证其他设备/构建/调用。该事实仍在scope，四处正文指引未悬空。

