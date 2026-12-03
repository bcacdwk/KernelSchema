# R3-B 交接

主代理直接以 apply_patch 写作，无下级代理。新四稿齐时已直接通知 Arendt 可测22份；本包9项的索引、facts、current均已完成，未代写A。当前字节与规则/检查器身份见 [B_R3_checks.json](B_R3_checks.json)，全18装配另见 [B_R3_assembly.json](B_R3_assembly.json)。

| 范围 | 修改与结果 |
| --- | --- |
| B9 / 24 plan | R3四项fmha_fp8_per_token_head、mla_absorbed_fp8、fp8_scaled_fused_moe、paged_indexed_latent_fp8手工迁移；旧五项整体压缩；单一dispatch.yaml，74条差额（旧63条中的GDN/实验组在前轮展开）。完整机制回到plan，选择限定/关联/证据界见facts。 |
| 格式/预算 | 使用tools.schema的可读canonical，按A冻结200/480/600字符与6/8/24逻辑行硬限检查；B9均通过，不借物理折行绕限。12条/10000总量仍为软提示。 |
| Design | Template发现MD/YAML索引；输入同时复制/比较plan和index。近邻允许Wiki硬件占位并记录hardware_checked=false，新候选仍完整检查。权限、候选收取与交付只写YAML，拒双索引与dispatch.yml。 |
| Optimize | 同样兼读/复制，keep/repair保留原索引，revise仅新写YAML；比较解析后的Design/Realization/节点选路，索引格式/序列化/导航或版本变化本身不算优化。 |
| Implement | 沿Template读取；补上复制前后索引哈希与源字节漂移检查，index不入effective/from节点；仅离线读取回归。 |
| Workflow | 引用发现通过Template分类，给目录内任意文件时固定完整目录摘要；双入口拒绝。支持从其他cwd使用绝对脚本路径。 |
| Extract尾项 | 未扩大生产修改：审阅/继续使用前轮纯逻辑白名单；移除真实Wiki/pending/哈希与9/24的长期断言，保留独立legacy/state fixture及17项覆盖。R1/R2日志移入本目录，历史状态只用于迁移记录。 |
| 文档导航 | 根README、DESIGN/OPTIMIZE/IMPLEMENT及相关模块README/写作提示同步；Wiki为全18项的index/current/facts导航。 |

实际执行的检查：

```sh
python -B schema_discussion/dispatch_format_20261203/manual_migration/check_b_r3.py
python -B schema_discussion/dispatch_format_20261203/manual_migration/check_b_r3.py --assembly
git diff --check
```

第一条记录9个算子的严格原值/对象、canonical保值与零差异、Template CLI只读前后相等；每项CLI均带 `--read-only --skip-hardware`。并执行两个显式模块：Extract17项及消费者10项，共27项通过。消费者白名单封堵main/execute/模型调用/Workflow调度及子进程；Extract白名单另封堵全部runner函数、阶段推进、AgentCLI、发布和review-eval。未运行其他消费者业务测试或Extract测试集discover。全部有关Python文件另以ast.parse检查语法，不执行模块。

B9共130个稳定对象引用，均已解析，无unresolved；解码字段文本合计26050码点，普通字段最大120、scope最大285、单条含键最大387，分别低于200/480/600硬限。

历史核对从固定提交复算93文件与45证据文件；12本地receipt、6归档receipt及26占位目录保持，46 plan原字节不变。仅Grouped的R1授权四处指引/Version6与3保留，R3未改任何plan。正文单字符篡改在内存中使manifest失配；旧批准不继承为新版。

待独立验证：R4精炼若改字节须更新对应current；R5需由未参与写作的审阅者核事实压缩、组合条件与源码证据界，并绑定最终规则和所有字节。A的全22项测量/预算测试由A交接，本记录不冒充其独立复核。最终final_manifest按计划后轮装配。

Extract CLI/main/runner/AgentCLI、任何P阶段、review-eval、模型或fake transport、消费者业务阶段、实际恢复/发布及GPU均未运行。人工迁移与离线检查不建立全域数值或性能保证。
