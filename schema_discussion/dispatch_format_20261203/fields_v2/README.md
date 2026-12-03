# 字段同步 v2：A 作者自检

本轮仅将四模板、十八 Wiki 索引和共享规则切换至 v2。状态为作者自检，独立后验审阅待进行；旧 R5、旧 current、旧 final_manifest 只认证各自历史字节。本页是本轮 A 的唯一证据入口。

正式规则见 [common](../../../schema_docs/0.common.md#选择条件与索引)，共享 API 见 [tools](../../../schema_template/tools/README.md#只读-python-api)。映射为 `designs→plans、kind→change_kind、at→affected_objects、delta→changes、condition→applies_when、basis→supported_by`；`scope、summary、selected_for、variants` 保留。仅固定层级改名，动态名称、对象、来源、解码值、必填/枚举和预算不变。

- `read_task_snapshot / loads_dispatch / read_dispatch` 原始保值，读不等于验收。`DispatchIndex.schema_version` 标识词汇，`format` 仍为 yaml/legacy_md。
- `validate_dispatch_structure / validate_dispatch_index / validate_task_snapshot` 默认严格 v2；`allow_legacy=True` 仅显式只读旧完整任务，结果标明 schema_version/read_only。混用始终拒绝，未来节点须 v2。
- `dispatch_plan_entries` 提供校验后的原值映射，B 无需另造解析器；`require_current_dispatch` 是新写结构/预算门禁，不能替代完整对象/from 验证。
- `normalize_dispatch / normalize_directory` 拒绝旧索引；CLI 旧任务须 `--read-only --legacy-read-only`，不规范化或写回 plan/索引。现行严格快照通过和规范化预览分别核对。

[checks.json](checks.json) 记录本轮实际运行的正规 Template 单测、4+18 次只读 CLI、原始 v2、旧完整只读、精确保值、预算和幂等结果。只有 Wiki 使用 skip-hardware。9+48 plan、9 PNG、12 本地旧 receipt 不动；未运行 Extract 任意阶段/CLI/runner/fake、模型、GPU 或其他业务流程。

[manifest.json](manifest.json) 给出本次产品、证据及前像 SHA256。前像是 `/tmp/dispatch-fields-v2-pre-dujnt9hy` 的实际工作树，包括未提交文件，不以 Git HEAD 冒充。`verify.py` 只读复核新清单，并以固定键逆变换、current 内明确标记的历史字段及小型 `preimage.patch` 在临时目录重建 A 范围 208 份旧文件。总前像清单有 376 文件；B 的最终字节按作者交接合流，A 仅核摘要，不重建或执行 B。

B 最后修正已恢复 vector_add 的 scope 前像；两条要求仅留 Task，两个 README 只链接 Task。manifest 的 `B_author_handoff` 保留最终 42 路径、作者报告和该次受封堵的只读校验摘要；此前 34 项离线测试与 74 份 AST 检查是修正前一轮结果，未冒称此次重跑。Task/root/tiled 字节不变，B 也未运行业务流程。B 自检与 A 自检均待新的独立后验审阅。

引用方向是 checks→产品字节、current→checks、manifest→current/证据；checks 不绑定 current，manifest 不哈希自身，current 不反指 manifest。旧 acceptance 仅存于 historical_v1 字段；现行 acceptance 明确为 author_self_check、independent_review=pending，不继承旧 R5 批准。

复核：`python3 -B schema_discussion/dispatch_format_20261203/fields_v2/verify.py`。正规回归命令：`python3 -B -m unittest discover -s schema_template/tools/tests -t schema_template`。只读 CLI 为 `python3 -B schema_template/check_yaml.py <task>/root.yaml --read-only`，Wiki 再加 `--skip-hardware`。

限制：工具不证明 selector 事实或数值/性能。既有 selected_for 中部分 selector 旁带采样说明，本轮精确保值未移动这些历史句子；现行写作规则已禁止以 Task 要求或样本充当实现选路。是否需要后续编辑由后验审阅裁定。本轮仅 A 范围，不为 B 的离线测试背书。
