# E21102 H100 shared 与 SHFL 混合归约

SHFL 的 warp 内交换和 shared 的跨 warp 交换应按同一热循环测。每 SM 每周期处理的字节、单一 warp 等依赖值的 cycles，以及归约需交换的轮数，分别决定吞吐上界、结果可用时间与总工作量。

**混合热循环中如何区分每 SM 服务率与每个 warp 的等待？**

<a id="reduction-hierarchy"></a>

## 归约为何先在低层级合并，再跨 CTA 交换？

作者在 Hopper 的说明中给 shared 约 10–20 ns、L2 约 150–200 ns、DRAM 约 400 ns，和整卡 shared 约 20–30 TB/s、L2 约 5–10 TB/s、HBM3 标称 3.35 TB/s。 这些是教学估计，原段未给逐级指针链的工作集和计时窗。 具体 softmax 提供 cluster 内 DSMEM 的 CTA 间交换，128-bit 连续访问一次承载 4 个 FP32 或 8 个 BF16。 实际每 CTA 的 SMEM 上限、cluster 大小与占用率须由设备与 kernel 的 launch 查询。

<a id="hadamard"></a>

## H100 上减少一次 shared 交换，为何整核反而慢？

H100 SXM，M=16,384、N=32,768、BF16，动态 shared 每 CTA 132 KB，使各方案均为 1 CTA/SM。 每行按 EPT（每线程元素数）的真实时窗比较。

| EPT | 线程/CTA、寄存器/线程 | 平均活跃 warp / 上限 | 有效 S | DRAM 峰值占比、GB/s | long_scoreboard、mio_throttle |
| --- | --- | --- | --- | --- | --- |
| 32 | 1024、63 | 30.1 / 32 | 3 (no tail-direct) | 75%、2512 | 19.5%、19.9% |
| 64 | 512、128 | 14.9 / 16 | 2 (tail-direct on) | 63%、2102 | 35.6%、7.6% |
| 128 | 256、159 | 7.8 / 8 | 2 (tail-direct on) | 63%、2156 | 44.4%、5.2% |

在另一组 GPU 7 的测量中，torch.clone 的 BF16、FP32 有效带宽为 3,003、3,029 GB/s，即 89.6%、90.4% 的 3,350 GB/s 单向 HBM 峰值。 默认 EPT=32 的 Hadamard 分别为 2,530、3,005 GB/s，约为对应 clone 的 84.2%、99.2%，每行每 SM 多 1.08、0.09 µs。

重测 EPT=32/64/128、清理 JIT cache 后，BF16 各为 2,529/2,006/2,147 GB/s，每行每 SM 超出 clone 的时间为 1.07/2.85/2.28 µs，FP32 为 3,005/2,998/2,982 GB/s，差 0.08/0.11/0.17 µs。 此时 BF16 的 EPT=64 未通过 tail-direct 条件，用 S=3，较早主动关闭 tail 时得 2,002 GB/s，原先开启 tail 的 2,102 GB/s 则属旧窗。 将 BF16 copy_vecsize 改为 4 的另一次实验是 2,486 对基线 2,519 GB/s。 作者规划的 persistent CTA 加 cp.async 预取目标 ≥2,900 GB/s 仍是改造目标。

<a id="warp-mix"></a>

## H100 / SM90 · 共享内存与 warp shuffle

QuACK 首版把设备标为 **H100 / SM90**，256 threads、50,000 次迭代。 满 warp 的 `uint4` shared 操作每 lane 16 B，共 512 实传 B。 四条满 warp 的 32-bit SHFL 按每条 32 × 4 B，以 512 useful B 计。 混合表把这两部分相加再除以最慢 CTA 的热循环时钟，因此其中只有一部分是 SMEM 流量。

| 访问模式 | 实测 | 如何读分母 |
| --- | --- | --- |
| 独立 conflict-free SMEM read / write | 各约 128 B/clk/SM | 统计 shared 读或写的实传字节。 |
| 独立 `SHFL.BFLY.B32` | 约 1.00 warp-inst/clk/SM，折 128 useful B/clk/SM | 用 32 lanes × 4 B 把寄存器间传值折成 useful bytes。 |
| 每步 1 个 SMEM read + 4 条 SHFL | 约 120 total useful B/clk/SM，observed/additive 约 1.06 | 混跑时间除以按两种单测吞吐预测的时间之和。 |
| 每步 1 个 SMEM write + 4 条 SHFL | 约 122 total useful B/clk/SM，observed/additive 约 1.05 | 同一测试改读为写。 |

在该指令配比下，两类操作共用的时间接近分别执行所需的时间之和。 结果能帮助估算这一软件排程，具体争用哪个物理端口仍是作者解释。 源报告未给 H100 的 PCIe/SXM 板型。 B300 的成对记录测的是 FP32 最大归约配 shared load/store，分母定义相通，设备、指令和数值各自保存。

QuACK 首版唯一具名的 H100 / SM90 实验在 L35 说明混合组的复现，紧随的 SHFL 小节列出原数。 读组约 120 B/clk/SM、观察时长除两个独立执行时长之和约 1.06。 写组约 122、1.05。 字节合计把实际 SMEM 传送与 SHFL 的 useful bytes 按作者计法相加。 首版 L24、35、37、42–43。 b2330 与锁版 0735c7 的 逐字一致。 未给 H100 PCIe/SXM，仍保留 H100 层级。

**实验设置与作者报告**

| 对象或问题 | 数值或结论 | 设备、方法与输入 |
| --- | --- | --- |
| SHFL.BFLY.B32 | 1.00 warp-inst/clk/SM | H100 / SM90 · 1 CTA/SM，256 threads，50,000 iterations，16 interleaved steps/iteration，clock64 热循环，以最慢 CTA 的 cycles 为分母，uint4/active lane，独立 SMEM 为实传字节，SHFL 32-bit×32 为 useful，REDUX 折算 input。 paired 的 r4 每 step 四条归约。 · 作者独立/混跑吞吐，无依赖延迟 |
| SHFL.BFLY.B32 | 128 useful B/clk/SM | H100 / SM90 · 1 CTA/SM，256 threads，50,000 iterations，16 interleaved steps/iteration，clock64 热循环，以最慢 CTA 的 cycles 为分母，uint4/active lane，独立 SMEM 为实传字节，SHFL 32-bit×32 为 useful，REDUX 折算 input。 paired 的 r4 每 step 四条归约。 · 作者独立/混跑吞吐，无依赖延迟 |
| REDUX.SUM.S32 | 0.50 warp-inst/clk/SM | H100 / SM90 · 1 CTA/SM，256 threads，50,000 iterations，16 interleaved steps/iteration，clock64 热循环，以最慢 CTA 的 cycles 为分母，uint4/active lane，独立 SMEM 为实传字节，SHFL 32-bit×32 为 useful，REDUX 折算 input。 paired 的 r4 每 step 四条归约。 · 作者独立/混跑吞吐，无依赖延迟 |
| SMEM read + 4 shuffle | ~120 total useful B/clk/SM | H100 / SM90（首版具名，板型未细分） · 1 CTA/SM，256 threads，50,000 iterations，16 interleaved steps/iteration，clock64 热循环，以最慢 CTA 的 cycles 为分母，uint4/active lane，独立 SMEM 为实传字节，SHFL 32-bit×32 为 useful，REDUX 折算 input。 paired 的 r4 每 step 四条归约。 小节未明示此次混跑卡型。 ,451–485,500–509,1051–1071，待核·卡型 · 作者独立/混跑吞吐，无依赖延迟 |
| SMEM read + 4 shuffle, observed/additive | ~1.06 ratio | H100 / SM90（首版具名，板型未细分） · 1 CTA/SM，256 threads，50,000 iterations，16 interleaved steps/iteration，clock64 热循环，以最慢 CTA 的 cycles 为分母，uint4/active lane，独立 SMEM 为实传字节，SHFL 32-bit×32 为 useful，REDUX 折算 input。 paired 的 r4 每 step 四条归约。 小节未明示此次混跑卡型。 ,451–485,500–509,1051–1071，待核·卡型 · 作者独立/混跑吞吐，无依赖延迟 |
| SMEM write + 4 shuffle | ~122 total useful B/clk/SM | H100 / SM90（首版具名，板型未细分） · 1 CTA/SM，256 threads，50,000 iterations，16 interleaved steps/iteration，clock64 热循环，以最慢 CTA 的 cycles 为分母，uint4/active lane，独立 SMEM 为实传字节，SHFL 32-bit×32 为 useful，REDUX 折算 input。 paired 的 r4 每 step 四条归约。 小节未明示此次混跑卡型。 ,451–485,500–509,1051–1071，待核·卡型 · 作者独立/混跑吞吐，无依赖延迟 |
| SMEM write + 4 shuffle, observed/additive | ~1.05 ratio | H100 / SM90（首版具名，板型未细分） · 1 CTA/SM，256 threads，50,000 iterations，16 interleaved steps/iteration，clock64 热循环，以最慢 CTA 的 cycles 为分母，uint4/active lane，独立 SMEM 为实传字节，SHFL 32-bit×32 为 useful，REDUX 折算 input。 paired 的 r4 每 step 四条归约。 小节未明示此次混跑卡型。 ,451–485,500–509,1051–1071，待核·卡型 · 作者独立/混跑吞吐，无依赖延迟 |
| REDUX.SUM.S32 reciprocal throughput | ~2 clocks/warp inst | H100 / SM90 · 1 CTA/SM，256 threads，50,000 iterations，16 interleaved steps/iteration，clock64 热循环，以最慢 CTA 的 cycles 为分母，uint4/active lane，独立 SMEM 为实传字节，SHFL 32-bit×32 为 useful，REDUX 折算 input。 paired 的 r4 每 step 四条归约。 ,451–485,500–509,1051–1071，合并到同表 · 作者独立/混跑吞吐，无依赖延迟 |
| SMEM read + REDUX r4, observed/perfect-overlap | ~1.0 ratio | H100 / SM90 · 1 CTA/SM，256 threads，50,000 iterations，16 interleaved steps/iteration，clock64 热循环，以最慢 CTA 的 cycles 为分母，uint4/active lane，独立 SMEM 为实传字节，SHFL 32-bit×32 为 useful，REDUX 折算 input。 paired 的 r4 每 step 四条归约。 · 作者独立/混跑吞吐，无依赖延迟 |
| SMEM write + REDUX r4, observed/perfect-overlap | ~1.2–1.25 ratio | H100 / SM90 · 1 CTA/SM，256 threads，50,000 iterations，16 interleaved steps/iteration，clock64 热循环，以最慢 CTA 的 cycles 为分母，uint4/active lane，独立 SMEM 为实传字节，SHFL 32-bit×32 为 useful，REDUX 折算 input。 paired 的 r4 每 step 四条归约。 · 作者独立/混跑吞吐，无依赖延迟 |

<a id="quack-mixed-reduction"></a>

## 混合发射时归约是否完全占用 shared 的服务时间？

H100 / SM90 的独立 REDUX.SUM.S32 约 0.50 warp-inst/clk/SM。 作者的成对循环显示它与无 bank conflict 的 shared 读大多重叠，与 shared 写有部分干扰。 这些比例来自每 SM 一 CTA 的 clock64 热循环，按最慢 CTA 的周期归一。 成对循环的竞争不能直接给相依 warp 指令的周期数。

<a id="quack-service-compare"></a>

## 同一热循环该选哪种 B/clk/SM？

H100/SM90 的独立无冲突 shared 读和写均报 128 B/clk/SM，是实搬的 shared 字节。 SHFL.BFLY.B32 报 1.00 warp-inst/clk/SM，乘 32 lanes×4 B 得 128 useful B/clk/SM，是寄存器间交换。 REDUX.SUM.S32 报 0.50 warp-inst/clk/SM。 B300/SM103a 的 CREDUX.MAX.F32 另报 1.70–1.71 warp-inst/clk/SM，217–218 是 input B/clk/SM。

## 相关实验与规格

[H100 未注明板型时的 shared 容量与在途预算](../../../hardware/nvidia/E10004-h100-hardware-specifications.md) · [warp 归约、shuffle 与投票](../b300/arithmetic/E20001-warp-reduction-latency-and-throughput.md#credux-max-f32)
