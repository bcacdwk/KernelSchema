# 提交与证据

按 output-schema 返回一个 schema_extract.proposal.v1 JSON，原样回传本次 attempt_id。summary 给出简短非空的语义结论；文件摘要、实际差异和调用身份由 Runner 生成，不另写回执文件。若 invocation.feedback 带有前次调用或回执补正诊断，先核对当前 workspace 与已保存产物，补齐或修正未完成项；缺失的判断与证据须由本角色亲自核实，事实不支持原决定时改选本次允许的决定。

证据由你亲读并选择相对 path、line_start、line_end、quote_offset 和解释语义的 note；源码另选 category。行号从 1 开始，source_evidence 与 artifact_evidence 均选支持判断的必要原文范围；Runner 从该范围的 quote_offset（0 基字符偏移）起截取最多 320 字符生成实际引文，偏移与范围须使截取出的引文非空且包含所支持的声明或定义。不要回传 sha256、source_id 或 quote。conclusions/issues/framework_candidates 的 evidence 索引本次 source_evidence，不挪用旧回执索引。

complete/approve 覆盖 required_conclusions 与 required_evidence；按 required_evidence_locators 为每类选择至少一个允许入口，再补必要调用链。implementation 对应任务 entrypoint；同一文件承担 host 等多个类别时仍须分别核实和登记，不能抵消 implementation。reviewer 的各种决策均提供实际阅读的源码证据，artifact_evidence 覆盖 required_artifact_evidence；P5 的每条 from 链还须覆盖当前引用、各中间引用和实际定义的 raw 行。展开视图及规范化预览的位置不是证据。

四项 document_* 结论由当前 artifact_evidence 支持，所需文件均已覆盖时 evidence 可为 []；P6 的 directory 结论在最终文件集合与所选集合一致、目录有效且逐文件引用齐全时也可如此。其他阶段结论仍引用支持其语义的源码证据。

revise/blocked 的纯文档问题可用 kind=submission_format 或 schema_conformance，scope 写出当前文件名及具体位置，由该文件的 artifact_evidence 支持，issue.evidence 可为 []。源码缺口、转录、计算、数值和选择问题及 reopen 仍须相关源码依据，不用无关源码充当纯文档缺陷锚点。blocked/reopen 还须给出非空 recovery_condition。

P2/P4 的普通或维护 reviewer 独立认可当前选择或安排后，approve 的 plan 原样回传 plan_draft；需改变时按本阶段职责退修或返回，说明待改判断。P6 修改给出 revision_scope，affected_nodes 包含范围内的完整节点及实际受影响者（单修索引时可为空）；目录使用 {path: "dispatch.yaml", fields: ["*"]}。worker 原样保留授权 revision_scope，approve 的 affected_nodes 覆盖已复核的 pending_rechecks。具体可写字段见阶段页。

framework_candidates 只填写 id、scope、summary、evidence。id 由小写字母数字组成的词以单个 - 或 _ 连接，同一根因沿用原 ID；scope 定位规则或工具，summary 写清问题、可复查反例、最小建议及不改的影响。reviewer 仅将独立核实的项写入此数组，沿用候选 ID 并使用本次证据；未确认项在 conclusions 说明理由。候选不改变当前 schema 语义或写权限。

checks 仅记亲自执行的命令及退出码；未执行时填 []，在 checks_note 说明交 Runner 检查。handoff 简短保留已定事项、理由、入口、新事实去向和缺口，不复制正文；是否必需及字符/非空行限额按 invocation.handoff_requirement，本次 schema description 使用同一要求。其余无必要交接时可为空。
