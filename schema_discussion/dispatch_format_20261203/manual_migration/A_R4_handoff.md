# A/R4 精炼交接

直接apply_patch、未委派，仅精炼A公共、四例及A9；未写B、基线、历史证据、原plan或PNG。当前仍待R5独立验收，本轮是作者复验。

**实际删减。** 四例+A9索引43350→42642 Unicode字符，减少708（1.63%）；UTF-8减少1132字节。六份公共文件（common、Template及tools/示例总README、check_yaml.py、task_index.py）另净减805字符。总产品文字净减1513字符，不把新检查记录算作产品删减。删除scope重复概述、统一同文件来源前缀、压缩公共实现说明；CLI合并重复诊断文档组装，canonical删两行重复注释。未删测试或fixture，也未增加产品基础设施。

四例14条、A9的62条变体全部保留，designs/variant键集、kind和at未改；关键路由、组合/条件、联动、数值与证据边界不变。逐项删减去向见 [facts](facts/A_R4_refinement.md)。高密度scope余下内容承担调用、并发、数值及证据限制，不再为字数去除。A13当前普通字段最大185、scope最大354、单条最大482字符；硬限仍200/6、480/8、600/24，12条/10000仍软。

**验证。** [本轮检查](A_R4_checks.json)记录真实命令、输出、规则身份和逐项测量；166项Template单测通过，包含预算恰限/+1、alias/merge/折行、软条数/总量、10/11、双索引、对象歧义/继承/future、保值幂等、漂移、symlink及中断回滚。四例+A9严格raw、预览及只读CLI全部通过，canonical零差异，Wiki显式skip-hardware，前后字节一致。全22观察值76311含并行B精炼，不算作本轮A贡献，也不认证B。

A24与模板9份plan及PNG不变；固定93历史摘要、45证据、12原receipt及26占位复核通过。九份current均重新绑定实际plan/index哈希、Version、facts、R4规则/检查身份及166项测试结果；不沿用R3离线记录，不绑定尚不存在的review_a。[清单复核](A_R4_manifest_check.json)通过，逐项在内存拒绝正文加字节、Version变化、集合缺项、旧R3正文哈希、旧规则身份及旧检查记录六类反例（9×6），不修改产品来制造反例。当前不包含自身哈希，原current/receipt/归档历史链保留。

**缺口。** 未发现需要补功能的新增Template缺口。既有产品缺口仍明确：KDA selector为真但total_tokens<32会被engine拒绝；MXFP8的非arch mma.sync split有漏行/脏workspace缺陷；BF16 FMHA的tc失败回退m_tile64未交付；MLA NVFP4 balanced可能因容量/偏移拒绝。其他采样、误差界和同步限制继续留索引/facts。这些没有通过删测试或改Contract处理，本轮不修功能。

**可复用装配流程（由原产品作者在R5执行）。**

1. 需要重新验证时，从仓库根运行 `python3 -B schema_discussion/dispatch_format_20261203/manual_migration/A_R4_check.py`。它只输出JSON，复用既有R3只读核查并实际执行Template单测；审阅输出后用apply_patch写新的轮次记录，不覆盖已封存R3/R4证据。正文、规则或测试变化须用新记录及身份，不能只更新current的hash。
2. 独立审阅者检查最终产品/规则，写 `acceptance/review_a.md`。原产品作者确认其结论明确、所审A13正文和规则哈希仍匹配，才计算review_a当前SHA256；若有变化，先退回修复/重验。文件存在本身不等于通过。
3. 原产品作者用apply_patch装配A9 current：保留历史链、manual_dispatch_yaml_migration、runner_p6_receipt=false及未运行标志；以实际检查结果重建files、版本、facts与offline_checks引用，再在acceptance.independent_review绑定review_a路径/SHA256和实际审阅主体/结论，明确清单尚待复核。仅装配引用且产品/规则/检查记录均未变时，可复用对应有效离线结果。
4. 对九项重新核集合、正文/规则/记录哈希、Version、facts及历史链，重复篡改失配反例；把current实际字节交独立审阅者复核。全局final_manifest由B指定原作者单写并排除自身，A不另建全局摘要。不得以作者装配或本轮166项通过代替独立验收。

未运行Extract CLI/测试、模型、P1–P6、Runner、实际恢复/发布或GPU；未建立全域数值/性能保证。
