# A / R2 交接

作者：本轮主代理，未委派。八份索引经 `apply_patch` 写入规范化结果并删除对应旧 MD；人工迁移与所列离线检查完成，独立验收待绑定。未修改公共导航、Extract、B 包、封存基线或正式目录规范；本轮无需 Template 代码修复，R1 API 无变更，也未发现影响 B 的接口问题。

## 文件与事实复核

| 当前索引 | plan / 旧变体→新记录 | 本项复核 | A 事实记录 |
| --- | --- | --- | --- |
| [FA4 prefill](../../../schema_template/examples/fa4_prefill/dispatch.yaml) | 3 / 7→7 | 多基线择一替代；四组实际组合明确；CLC 仍为未展开独立候选；数学区实际继承 root | [facts](facts/A_R2_template_fa4_prefill.md) |
| [FA4 decode](../../../schema_template/examples/fa4_decode/dispatch.yaml) | 4 / 4→4 | Q1 分别搭配 cluster 或 direct；空 split、PageIndex 风险与 native 探测阈值保留；q1_global 实际继承数学区 | [facts](facts/A_R2_template_fa4_decode.md) |
| [GDN prefill](../../../schema_template/examples/gdn_prefill/dispatch.yaml) | 1 / 2→2 | 单序列联合 ready、取消 empty 后的推进保证、三次同 barrier 通知与防套圈；M128 的 qk 在 bmat 写后归还 | [facts](facts/A_R2_template_gdn_prefill.md) |
| [QSA prefill](../../../schema_template/examples/qsa_prefill/dispatch.yaml) | 1 / 1→1 | 双槽只为构造器可用；固定 host 默认三槽，无运行时分流或双槽实测推断 | [facts](facts/A_R2_template_qsa_prefill.md) |
| [bf16_nvfp4_gemm](../../../schema_wiki/aka-cuda-operators-20261030/operators/gemm/dense/bf16_nvfp4_gemm/dispatch.yaml) | 7 / 15→15 | 七设计共同调用、图白名单、scratch 复用/失败、PDL 与数值限制保留；SM 偏移的 auto 可达性消歧；无 from | [facts](facts/bf16_nvfp4_gemm.md) |
| [gdn_conv_mtp_bf16_state_bf16](../../../schema_wiki/aka-cuda-operators-20261030/operators/linear_attention/gdn_conv_mtp_bf16_state_bf16/dispatch.yaml) | 3 / 6→6 | conv×gdn 独立组合及融合例外、flags 自复位与 fence 风险；out 三基线分别替代，保留平方均值系数差别；融合数学区 from root | [facts](facts/gdn_conv_mtp_bf16_state_bf16.md) |
| [mla_expanded_fp8](../../../schema_wiki/aka-cuda-operators-20261030/operators/mla/mla_expanded_fp8/dispatch.yaml) | 1 / 4→4 | scatter/degenerate/static 三门及共享环周期释放；侧流预就绪、前调用完成、无并发/切设备、不可整图捕获；MODE1 未展开 | [facts](facts/mla_expanded_fp8.md) |
| [mla_nvfp4](../../../schema_wiki/aka-cuda-operators-20261030/operators/mla/mla_nvfp4/dispatch.yaml) | 1 / 2→2 | root 仅 uniform；balanced 跨 piece Q/O 归还、stage/phase 连续、BF16 partial 舍入点及 workspace/int32 拒绝保留 | [facts](facts/mla_nvfp4.md) |

Template 四例九份 plan、九张 PNG，以及 Wiki 四项十二份 plan 均保持 raw/Version；三份本地 receipt 原字节保留，MLA expanded 的归档 receipt 固定可追溯。开工身份见 [A_R2_preimages.json](A_R2_preimages.json)，固定源码逐项身份见 facts，额外报告与 shape 身份见 [A_R2_evidence.json](A_R2_evidence.json)。详细原范围和旧表事实保存在对应 facts，当前 scope 明确给出必要落点，未复制第二套任务树。

其他产品改动：Template [README](../../../schema_template/README.md)、[工具说明](../../../schema_template/tools/README.md)、[四例总索引](../../../schema_template/examples/README.md)和四例各自 README；更新新建/交付索引名、精确 plan/index 分类、十节点计数、原值/预览区别、任务快照、共同暂存/漂移/回滚与软预算的实际说明。旧 MD 仅在历史说明和 legacy fixture 中保留，没有新建 MD 指令。

四份手工 current（首项新增，后三项接替）分别为：

- [bf16_nvfp4_gemm current](../../../schema_wiki/aka-cuda-operators-20261030/operators/gemm/dense/bf16_nvfp4_gemm/.extraction/current.json)
- [gdn_conv_mtp_bf16_state_bf16 current](../../../schema_wiki/aka-cuda-operators-20261030/operators/linear_attention/gdn_conv_mtp_bf16_state_bf16/.extraction/current.json)
- [mla_expanded_fp8 current](../../../schema_wiki/aka-cuda-operators-20261030/operators/mla/mla_expanded_fp8/.extraction/current.json)
- [mla_nvfp4 current](../../../schema_wiki/aka-cuda-operators-20261030/operators/mla/mla_nvfp4/.extraction/current.json)

均使用 R1 容器，`basis=manual_dispatch_yaml_migration`、`runner_p6_receipt=false`，绑定实际 plan/index 哈希、plan Version、基线、原 current/receipt 固定身份、作者事实、检查日志与规则代码；独立验收明确待绑定。files 不含自身哈希。

## 实测与检查

原值与规范化预览分别统计，完整字段分布、最大路径、软提示路径见 [A_R2_measurements.json](A_R2_measurements.json)，逐字段记录见 [A_R2_checks.json](A_R2_checks.json)。单位为解码 Unicode 码点与 `splitlines()`，含动态键及每次引用使用，未按物理 YAML 折行计数。

| 项目 | 总字符 | 最大字段 | 最大单条 |
| --- | ---: | ---: | ---: |
| FA4 prefill | 6641 | 687 | 930 |
| FA4 decode | 5798 | 691 | 1088 |
| GDN prefill | 2983 | 629 | 1298 |
| QSA prefill | 988 | 227 | 484 |
| bf16_nvfp4_gemm | 18324 | 1052 | 1668 |
| GDN conv MTP | 7496 | 734 | 1114 |
| MLA expanded FP8 | 4779 | 1625 | 831 |
| MLA NVFP4 | 7589 | 4819 | 1476 |

合计 21 plan、41 条记录、277 个有效对象引用，全部 checked、无 unresolved。四例共 16410 字符，Wiki 四项共 38188 字符。共有 23 个字段/单条触发字符或逻辑行软提示；GEMM 另超过 12 条与 10000 总字符提示。R2 不冻结硬阈值、不截断事实；R3 仍须结合全部 18 Wiki 校准，不能将本表当最终硬预算。

实际执行：

```sh
python -B -m unittest discover -s schema_template/tools/tests -t schema_template -v
python -B schema_discussion/dispatch_format_20261203/manual_migration/A_R2_check.py
```

第二条检查脚本调用第一条 Template 单测，并以 `tools.schema.read_task_snapshot / validate_task_snapshot` 检查八个最终任务；本轮单测实际执行一次，162 项通过。八项 CLI 均为 `check_yaml.py <对应root.yaml> --read-only`，Wiki 另加 `--skip-hardware`，全部退出 0。三项文字消歧后单独重跑了对应原值/预览与 CLI，最终记录已替换为新字节结果；无代码变化，无须重复单测。每次只读前后核原字节不变，索引解码值保值、规范化幂等、全任务零规范化差异；legacy fixture 保持原字节。

最终四份 current 与事实/日志/规则绑定及单字符篡改的内存反例见 [A_R2_manifest_check.json](A_R2_manifest_check.json)。这是作者的本包核对，既不是 R5 独立审阅，也不是全局 final_manifest。

Extract CLI、Extract 测试集、模型、P1–P6、runner、实际恢复/发布及 GPU 均未运行。Wiki 跳过硬件部分；原有硬件占位、同步风险、调用限制、采样边界和近似误差缺口继续有效。
