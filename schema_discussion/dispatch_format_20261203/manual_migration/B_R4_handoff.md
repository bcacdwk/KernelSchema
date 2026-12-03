# R4-B 交接

本轮由主代理直接 apply_patch 写作，无委派。仅改B的产品、B9索引/facts/current和B检查记录；未编辑A、baseline、历史封存记录或原receipt。实测与逐文件前后哈希见 [B_R4_checks.json](B_R4_checks.json)。

| 现有内容 | 文件数 | 净减Unicode码点 |
| --- | ---: | ---: |
| 顶部/模块说明、提示与Wiki导航 | 16 | 2448 |
| Extract/消费者实现与白名单 | 8 | 1231 |
| B9索引 | 9 | 226 |
| B9 facts | 9 | 1464 |

上述内容合计净减5369码点，代码净减19行。另有2份现有审计说明/脚本净增1247码点，现有文件合计净减4122；current重新绑定与本轮新增的本交接、检查JSON不计入删减。检查JSON仅汇总预算，未再抄逐字段测量，约57KB（R3约175KB）。

重复目录规则改引common；删除Template已保证的重复分类/保留名/缺索引检查、重复导入、未用变量/参数及相应硬编码比较文本。两个白名单仍为17+10项，未删功能反例、旧MD或冻结协议fixture；新增身份清单覆盖实际使用的两份fixture。

B9只精炼scope，designs/variants的解析值逐项比对不变：24 plan、74条差额、130个对象引用保持。Grouped selector/失败回退、masked写回互斥与可组合关系、GDN通知/槽归还及来源缺陷均保留。facts只删公共前言/尾注，逐事实对应与细节保留；本轮未发现新增迁移功能缺口。

B9索引物理码点33895→33669，解码字段26050→25826。全22项当前76311码点，相对R3的77245减少934，其中B减226、A并行减708；不将A变动计作本作者修改。硬限保持字段200/6、scope480/8、单条600/24；B实测最大分别120/1、269/1、387/13。

实际执行：

```sh
python -B schema_discussion/dispatch_format_20261203/manual_migration/check_b_r3.py
python -B schema_discussion/dispatch_format_20261203/manual_migration/check_b_r3.py --assembly
git diff --check
```

最终B9严格raw/对象检查通过，canonical零差异且保值幂等；9次Template CLI均为 `--read-only --skip-hardware`，前后字节相等。Extract17项、消费者10项显式白名单共27项通过；25份B Python文件仅作AST语法检查，最后两处修改另核。规则/代码/fixture共127文件身份复核一致，摘要为 `f463e0c1bbaa5fb167ce29c25b08878fe6109ff1628ae56ed866150b55e57c7b`。

历史93文件与45证据从固定提交复算；12本地receipt、6归档receipt、26占位目录及46份无需修订的plan保持原字节。R4未改任何plan，Grouped继续6/3。更新B9 current后，全18 current与48 plan＋18单索引、版本及导航匹配；内存正文单字符篡改失配。B9事实/检查引用哈希一致，独立验收明确**待绑定**。装配结果不写入被current引用的检查JSON，避免哈希环；未创建final_manifest。

R5由本轮B作者装配B9与唯一 `acceptance/final_manifest.json`，本轮不先签。一次装配顺序：先固定产品/规则/离线结果及两份独立审阅记录；审阅记录绑定产品身份，不反向绑定随后生成的current或final；A作者完成A9清单后，本作者生成B9清单，再生成排除自身的final，审阅者只读核查。需改字节则回到对应作者与独立复核，不就地追填成循环。

最终全集由baseline迁移集合、18任务快照、A/B规则与检查清单及引用闭包核对：66产物、18 current、导航/说明/提示、规则/代码/相关测试与fixture、baseline/facts/离线记录、两份独立审阅及所引本仓证据；冻结历史以commit/path/SHA追溯，不能只沿本轮diff列文件。最终集合和审阅绑定留R5核实。

Extract CLI/runner/AgentCLI、P1–P6、模型或fake业务流程、发布/review-eval、恢复、GPU及Extract tests discover均未执行，消费者也未执行业务阶段。人工迁移和离线检查不建立全域数值/性能保证。
