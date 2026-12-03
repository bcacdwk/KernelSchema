# A/R4 精炼事实去向

本轮只删重复说明和来源前缀，四例14条与A9的62条变体名称、kind、at、关键路由及组合条件保留；原逐条映射继续使用 [R3 crosswalk](../A_R3_fact_crosswalk.json)。原plan、PNG及历史facts/证据不改。本记录为作者自审，待R5独立验收。

| 删减处 | 仍可访问的事实落点 |
| --- | --- |
| 四例重复导航/来源 | 各scope保留facts入口及root固定Source；FA4 prefill的S5/smax32仍在selected_for，decode的精确门表仍由condition指向A_R3_templates.md。GDN通知/归还、M含义和QSA仅构造可用未删。 |
| GEMM、GDN conv、MLA expanded重复文件名前缀 | scope明确符号分别来自固定Source的kernels.cu、solution.py、solution.py；各basis保留原符号及证据限制。GEMM共享条件、249/217–219全部组合轴、GDN融合/两提交边界保留。 |
| GEMM七设计/本地区域、KDA并列无from、GDN共享stride概述 | 实有designs、各plan的META_DATA.Dispatch与三个DESIGN区域；R3 compression及各算子facts保留关系，机器检查重新核effective/from。 |
| MLA expanded的tiny、sink/LSE、概率乘256/上限448复述 | 未改root的DESIGN.Math_reshape：Unquantized FP32 path for rows of at most 32 keys、E4M3 weights with a 2^8 pre-scale（p_scale_log2=8）、Outputs, sinks and log2 LSE；448上限见mla_expanded_fp8.md的“内部算法分支与未交付方案”。MODE1未交付、侧流/缓冲隔离、不可Graph仍留scope。 |
| MLA NVFP4构造/forward概述 | facts/mla_nvfp4.md原范围与入口链、root的CONTRACT.Algorithm_requirement及REALIZATION；scope仍限prepared、cake/cc10.3、workspace，保留容量/偏移拒绝和采样限制。 |
| MoE单rank/swiglu复述 | root共享Contract与facts/bf16_fused_moe.md；scope仍明确多rank等排除及BF16 clamp/FP32 Contract差异。 |
| scope中的“Contract不缩小”、差额不能当基线及字段规范复述 | common的统一约束；KDA短token拒绝、FMHA失败回退/未交付及其他调用、数值、证据限制留在原索引。 |

公共文档将序列化布局/API事务细节集中到Template tools说明；硬预算200/6、480/8、600/24及12条/10000软提示不变。CLI仅合并诊断文档组装；索引canonical删两行重复注释。公共测试及fixture未删改。

复验命令为 `python3 -B schema_discussion/dispatch_format_20261203/manual_migration/A_R4_check.py`：复用R3的历史恢复、严格raw、保值预览与只读CLI检查，另实跑Template全单测；输出本轮身份和简要测量，不改写R3记录。没有新增功能或修复既有算法缺口；上述既有边界不因离线通过而消失。
