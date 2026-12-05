# AMD Instinct 微基准与算子测量

| 入口 | 收录编号 | 读者问题 | 关键词或条件 |
| --- | --- | --- | --- |
| [MI300X](mi300x/README.md) | E21501–21502 | 怎样匹配 ATT 的一条指令与 dispatch，或还原 MFMA 分片？ | gfx942、rocprofv3、CK tile |
| [MI308X](mi308x/README.md) | E21503 | 为何同一 dispatch 的 LDS 冲突百分比和时间占比不同？ | 位压缩 mask、P50、墙钟 |
| [MI355X](mi355x/README.md) | E21504 | 怎样验证 LDS 的行相关 XOR 和 D256 attention 性能？ | gfx950、16×128 tile |

[MI355X 上 lane 0/12 与 0/4 的两种 bank 判定](mi355x/E21504-lds-swizzle-and-attention-dispatch.md#ds-read-b128-phases)按 CDNA4 的 16-lane 服务相检查。
