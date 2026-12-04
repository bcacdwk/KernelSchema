# E21103 H100 带宽口径、spill 与主机拷贝

有效带宽=(读取的有用字节+写出的有用字节)/秒/10⁹。1 GB 读、1 GB 写、1 ms 得 2000 GB/s。spill 引入的本地内存访问、实际 DRAM 字节和主机 PCIe 的传输时间，都需要各自的计数或端点。

**怎样比较算法读写、DRAM 字节与 PCIe 端到端传输？**

<a id="block-store"></a>

## 同一 2 KiB tile 的十种写入次序

QuACK 在 H100 80GB HBM3 上测 streaming global store，8192 次迭代、3 次热身、5 次取中位，缓冲区参数 `1G`，不做显式初始化。每 CTA 的 128 个线程各写 16 B，且 128 个地址是一段连续的 2048 B 的置换。下表每对数依次为 **32 B sector 数/128 B line 数**。CTA 列对整个 tile 取并集。warp 列先在每个 warp 去重，再对 4 个 warp 求和。八线程列在相邻八线程内去重，再对 16 个小组求和。后两列允许同一条 line 或 sector 在不同组各计一次。

| 置换 | CTA 并集 | warp 计数之和 | 八线程计数之和 | 中位 ms | 请求 GB/s |
| --- | --- | --- | --- | ---: | ---: |
| identity | 64/16 | 64/16 | 64/16 | 2.839 | 3120 |
| unit8_interleave | 64/16 | 64/16 | 64/16 | 2.941 | 3012 |
| lane_reverse | 64/16 | 64/16 | 64/16 | 2.842 | 3117 |
| block_reverse | 64/16 | 64/16 | 64/16 | 2.833 | 3127 |
| split_halves | 64/16 | 64/32 | 64/32 | 2.839 | 3120 |
| two_line_striped | 64/16 | 64/32 | 64/32 | 2.931 | 3022 |
| sector_striped（别名 pair_contiguous） | 64/16 | 64/64 | 64/64 | 3.057 | 2898 |
| affine17 | 64/16 | 96/64 | 128/128 | 4.312 | 2054 |
| bit_reverse | 64/16 | 128/64 | 128/128 | 4.854 | 1825 |
| warp_interleave | 64/16 | 128/64 | 128/64 | 6.025 | 1470 |

identity 的相邻八线程写一条 line。sector_striped 虽让相邻线程对写满一个 sector，但相邻八线程跨四条 line，耗时增加约 8%。affine17 的槽号为 `(17*thread) % 128`，使每个 warp 重复涉及其他 warp 的部分 sector。把脚本的对应计数与表比较即可检验映射。时间和 GB/s 来自真机，按发出的 16 B/lane 和实测时间换算。原环境缺读取 DRAM 计数器的权限。[Python 地址枚举](../../../examples/memory/warp_addresses.py) · [H100 每 warp 的读、写对照](E21101-warp-address-sectors-and-shared-memory-banks.md#half-line-regions)

<a id="clone"></a>

## torch.clone 的读加写有效带宽

设备、方法及输入：H100 SXM · M=16384、N=32768，CUDA_VISIBLE_DEVICES=7，QUACK_CACHE_ENABLED=0，do_bench warmup=10、rep=100。表中读写逻辑字节之和除以整核时间，百分比以 3.35 TB/s 为分母。

**实验设置与作者报告**

| 对象或问题 | 数值或结论 |
| --- | --- |
| torch.clone / bf16 / read+write | 3003 GB/s |
| torch.clone / bf16 / share of 3.35 TB/s model | 89.6 % |
| torch.clone / fp32 / read+write | 3029 GB/s |
| torch.clone / fp32 / share of 3.35 TB/s model | 90.4 % |

<a id="logical-and-dram-bytes"></a>

## Softmax 的逻辑字节与 DRAM 流量

实验机为单张 H100 80 GB HBM3，CPU 为 Xeon Platinum 8468。 原 NCU 图的 FP32 softmax 有 16,384 行、每行 131,072 元素，cluster 为 4 CTA，每 CTA 256 线程，每条向量访问取 128 bit。 作者在此窗报 3.01 TB/s，按 3.35 TB/s 硬件峰值约 89.7%。 PyTorch 2.7.1 对照给行最大值与指数和、最终输出多一次全局读取，每两个逻辑操作字节需要搬三个，模型带宽约 2.0 对 3.0 TB/s。

另一个归约轴 262k 的 FP32 softmax 对照给 3.01 与 1.89 TB/s。 Liger 在 32k→65k 时约从 3.0 降至 2.0 TB/s，作者据 NCU 和 SASS 怀疑寄存器溢出，未给逐项因果对照。

<a id="byte-denominator"></a>

## 用哪一种带宽分子解释读写循环？

按逻辑输入与输出计算有效带宽时，用 (读有用字节+写有用字节)/耗时秒/10⁹ 得十进制 GB/s。 例如整张 1 GB 输入读一次并写 1 GB，持续 1 ms，得到 2,000 GB/s。 读写齐计、只读负载和原始 DRAM 计数必须各给其分子与窗口，出现缓存命中时模型带宽可与 DRAM 计数显著不同。

<a id="register-pressure"></a>

## 每线程寄存器与活跃 warp

作者的 Hopper 层级表给每线程至多 255 个寄存器，实际可驻留 warp 还受每 SM 总配额和分配粒度约束。

<a id="address-spaces"></a>

## 源程序的可见范围与实际访存路径

历史教材把寄存器写作线程私有、shared 写作 block 内共享、L1 按 SM 自动缓存、L2 供设备访问，全局数据由应用管理。 local 同样是线程私有寻址，底层由设备内存承载、可经缓存，constant 对设备只读且同地址访问可广播，texture 的缓存路径利于局部性。 教材举的寄存器约 1 cycle、最多 255 个/线程、shared 约 5 cycles 和 64–228 KB/SM、global 约 400–800 cycles、local 512 KB/thread、constant 64 KB 均未绑定设备与工况。 H100 热循环或缓存层级问题应使用实验设备的计时或设备字段。

<a id="spills"></a>

## 怎么区分占用率与寄存器 spilling？

教材以每 SM 通常 64K 个 32 位寄存器说明预算。 更多每线程寄存器可能降低活跃 warp，强行压低上限又可能把活值写入 local。 --maxrregcount 和 __launch_bounds__ 对编译资源选择产生约束，结果应同时记录实际寄存器、spill load/store、常驻 CTA 数和同输入时长。 相依指令等待可由同线程的其他独立指令（ILP）或其他就绪 warp（TLP）覆盖，分别用链数和活跃 warp 控制变量。

<a id="shared-staging"></a>

## 什么时候值得搬到 shared？

同一 CTA 的多线程重复用一份数据时可复用一次搬入，需要转置的访问可由连续地址搬入、在片上重排，线程之间传递读写结果时，消费者读取前须满足参与线程范围内的同步。 每种安排应同时核实际全局事务、同步时间和新增的每 CTA shared 占用。

<a id="local-and-constant"></a>

## 私有数组和常量表的延迟

动态索引的线程私有数组、无法装入寄存器的大结构，以及编译器溢出都可能使用 local 空间。 设备内存提供后备存储，命中 L1/L2 时不能把每个 local load 一律按 DRAM 延迟计。 constant 的典型 64 KB 地址空间对设备代码只读，同一 warp 各 lane 取相同常量地址时可广播，分歧地址会拆为多个请求。 校验时区分源代码变量的作用域、编译结果以及 cache 命中层。

<a id="host-transfer"></a>

## PCIe 传输与整段壁钟

旧教材以约 16 GB/s 的 PCIe 对照设备带宽，未给代际、宽度或方向。 中间结果留在 GPU 可以省去往返，判断是否有收益要把转存、计算和同步分别计时。 page-locked host buffer 可作异步拷贝源或目的，大量固定内存会占用不能换出的系统页。 将数据分块，每条 stream 内按 H2D、依赖 kernel、D2H 排序，再用不同 stream 让独立块重叠。 以事件或时间线确认实际重叠程度，记录 copy engine、方向和整段 wall。

## 相关实验与规格

[H100 未注明板型时的 shared 容量与在途预算](../../../hardware/nvidia/E10004-h100-hardware-specifications.md)
