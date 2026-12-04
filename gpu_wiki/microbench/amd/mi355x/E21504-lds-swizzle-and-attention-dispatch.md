# E21504 MI355X 的 LDS swizzle 与 attention 采集

MI355X 的 16×128 tile 将 pair=(row>>1)&7，perm=pair XOR (((pair>>1) XOR (pair>>2))&1)，列坐标异或 perm<<4。row=2、col=48 映至 32，再异或同一 mask 得 48。判断冲突还需同一 wave 的地址与指令宽度。

**如何还原行相关 XOR 并用同形状 D256 作性能对照？**

<a id="lds-xor"></a>

## 每一行怎样用 XOR 重排列号？

对同一 row，pair=(row>>1)&7、perm=pair XOR (((pair>>1) XOR (pair>>2))&1)，mask=perm<<4。 设 row=2，则 mask=16，col=48 映射为 32，对该 row 再异或一次 16 即恢复 48。 16×128 tile 的这个换址公式可复算，要断言无冲突仍需 wave 内地址、指令宽度及实际 bank 组织。

<a id="gqa-dispatch"></a>

## CDNA4 的 GQA D256 报告使用了哪种硬件和参考？

作者章首页写 MI355X/gfx950、256 CU、8 XCD、160 KB LDS/CU、8 TB/s HBM、2.5 PFLOP/s dense BF16 Matrix，以 aiter CK 的 flash_attn_varlen_func（BlockFmhaPipelineQRKSVS）为基线。 数字属于这份 2026-04-28 环境描述，它没有给此投影的独立计数器样本或工具生产版本。

<a id="dispatch-selection"></a>

## 选择同一次 dispatch 与采集工具

在 MI355X/gfx950 上将 D256 基线和修改版分别装入相同的 GQA 测试程序，固定 batch、序列长、Q/KV 头数、精度、mask 和随机种子。以下命令中的 `gqa_bench` 指读者自己的可执行文件，可在其后追加相应输入参数。

```sh
rocprofv3 --kernel-trace --output-format csv -d trace-mi355x -- ./gqa_bench
```

从 kernel trace 取目标 GPU/队列上同一输入的 dispatch，按 kernel 名、顺序、grid 和 workgroup 大小配对。先排除编译、拷贝和 warmup，再用同一组迭代的起止时间统计 P50。

<a id="roofline"></a>

## 算术强度与 CU 利用率

用算法有效 FLOP / 最低读写字节得到算术强度。按本案例的 dense BF16 Matrix 2.5 PFLOP/s、HBM 8 TB/s，折点约 312.5 FLOP/B。这个预算只适用于同一组精度和峰值假设。有 mask、变长或重读 KV 时，记清采用的有效长度、重复流量及计时范围，再与可比的实测时间对照。

<a id="instruction-trace"></a>

## 按 dispatch 和 ISA 分摊采样

可先在 CPU 上把 16 行、每行 128 列全部代入同一个 mask，检查物理列是否形成一一映射、再异或是否恢复逻辑列。

```sh
python3 - <<'PYTHON'
for row in range(16):
    pair = (row >> 1) & 7
    mask = (pair ^ (((pair >> 1) ^ (pair >> 2)) & 1)) << 4
    physical = [col ^ mask for col in range(128)]
    assert sorted(physical) == list(range(128))
    assert [col ^ mask for col in physical] == list(range(128))
print("16 rows, 2048 coordinates verified")
PYTHON
```

若要判断 bank 冲突，还要取同一条 LDS 指令在一个 wave 内的活动 lane、每 lane 的字节地址和访问宽度，按该指令的硬件服务粒度和 gfx950 的 bank 组织分析。重排可逆仅验证没有重叠或漏列。

<a id="validation"></a>

## 固定形状的正确性与计时检查

对 D256 实验只改变列 swizzle，令生产和消费都采用同一映射。先比 CK 参考与输出，覆盖不同 row、tile 第一列和最后一列；再用相同输入复测两次 dispatch 序列。把额外地址计算、每块 LDS、VGPR、workgroup 数和 kernel P50 分项记录，才能区分地址变换成本、驻留变化与访存收益。

<a id="historical-comparisons"></a>

## 同次基线、版本和计时分母

下列历史标题包含独立数字、分母或容易误读的结论。 保留作者的版本标签和单位，回同节的测试输入、正确性与对照方法解释。

载明 MI355X/gfx950 的作者配置或优化阈值。 保留工作负载与比较器，Triton/FlyDSL/Gluon 本身沿前端边界，百分比不作卡规格。

| 实现与限制 |
| --- |
| When utilization reaches 90% or no further optimization is possible |
| 5. K DMA placement affects performance by 7-11% |
| Core Technique 1: LLVM O=3 Monkey-Patch (42% Speedup) |
| Core Technique 3: 4-LDS Double Buffering + Barrier 3 Removal (30% Speedup) |
| Final Results: 10-15% faster than aiter CK |
| 1. K DMA after GEMM1 (+7-11%) |
| 2. V Double-Buffering (+1%) |
| 3. Tile-Grouped Block Ordering for L3 KV Reuse (+3-5%) |
| PMC Counters (shape 0, 22.7ms) |
| ⭐ Narrow Tile ds_write_b16 Fix (Measured +6-13%) |

## 相关实验与规格

[MI355X 的硬件规格与适用条件](../../../hardware/amd/E10020-mi355x-hardware-specifications.md)
