# dispatch.yaml 人工迁移记录

记录2026-12-03原址迁移；18项/48 plan从 [Wiki](../../../schema_wiki/README.md) 导航，当前字节由各目录 current.json 绑定。Grouped四处指引/Version在R1修订为6/3，其余46份plan原样。

- [baseline.json](baseline.json)：固定历史提交的93文件、45证据文件、26占位目录；只读封存，不重算覆盖。
- [facts](facts/)：人工事实对应，old_fact指baseline固定的旧MD；短源码名沿各plan.META_DATA.Source所在candidate，其余证据相对同算子。详细机制留在plan，事实对应不授予运行或独立验收批准。
- [B_R1_offline_history.json](B_R1_offline_history.json)、[B_R2_offline_history.json](B_R2_offline_history.json)：原日志保留。R1日志从Grouped facts中分离，R2日志从产品tests移入，旧哈希/软预算/9项24份/pending只描述当时状态。
- [A_R3_handoff.md](A_R3_handoff.md)、[B_R3_handoff.md](B_R3_handoff.md)：R3分包交接；B的当期检查/装配记录保留，不认证R4字节。
- [B_R4_handoff.md](B_R4_handoff.md)、[B_R4_checks.json](B_R4_checks.json)：R4 删减与修复前的检查记录。最终 B 规则及 30 项白名单结果见 [R5 修复检查](B_R5_repair_checks.json)。
- [R5-A](acceptance/review_a.md) 与 [R5-B](acceptance/review_b.md) 已通过装配前的独立审阅，R5-B-01 已关闭。18 份 current 分别绑定本包报告；[最终清单](acceptance/final_manifest.json)汇总装配字节，装配后的清单与导航另交只读复核。

作者离线检查（复用R3脚本）：

```sh
python -B schema_discussion/dispatch_format_20261203/manual_migration/check_b_r3.py
python -B schema_discussion/dispatch_format_20261203/manual_migration/check_b_r3.py --assembly
```

脚本只输出记录，不写产品；固定集合断言仅用于本次迁移。长期覆盖用两个显式fixture白名单：

```sh
python -B -m unittest -v schema_extract.tools.tests.test_dispatch_offline
python -B -m unittest -v schema_workflow.tools.tests.test_dispatch_offline
```

它们封堵模型、业务阶段与子进程，只测试文件、权限、比较、状态和冻结身份逻辑；legacy MD在独立fixture中保留。未运行Extract测试集discover、Extract CLI/main/runner/AgentCLI/P1–P6/review-eval、消费者业务阶段、真实或fake业务流程、实际恢复/发布或GPU。
