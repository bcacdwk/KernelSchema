**A 路：dispatch.yaml 对正式规则与模板工具的影响（2026-12-03）**

仅评估，不实施迁移。下文 `D=schema_docs/0.common.md`、`T=schema_template/tools`、`E=schema_template/examples`；行号为本轮源码位置。未读取入口 Markdown、extract、wiki、其他模块或旧报告；遵守适用 AGENTS，未启动子代理。

**结论与规则边界**

- 可以复用严格 YAML 解析、字符/逻辑行计数、结构校验积木、诊断定位和保值格式化；需要新增目录结构及预算配置、跨文件登记/对象校验，并调整文件枚举与 CLI 快照。只换扩展名不可行。
- 保持“目录记录决定，完整 plan 保存具体方案”：`when`、参数、版本仍以节点为准；目录不提供隐式优先级、不补全 Design、不自动应用变体；完整设计含 root 至多 10 份，目录不占名额（`D:108,138,148,176,182,186,194`）。
- 必改 `D:140,152` 的文件规则/最小格式，并在 `D:59,61,67,223` 明确：目录固定键用唯一拼写、正文保持中文、无注释、空可选项省略；plan 的英文正文规则及 `META_DATA.Dispatch` 不随目录改名而改变。第 1–6 篇未检出 `dispatch.md/Dispatch` 字面引用。

**真实计数与格式行为**

- `T/text_policy.py:123` 使用 `len(decoded_string)` 与 `len(decoded_string.splitlines())`：数 Unicode 码点，非字节、词数、视觉宽度或 token；“中”“😀”各 1，组合字符 `é` 为 2。
- 不 trim：引号内首尾空白、保留换行都占字符；`"a\n"` 为 2 字符/1 行，`"a\n\nb\n"` 为 5/3，空字符串为 0/0（结构规则另拒空）。内空行计数，最后单个换行不另加空行；`\u2028` 等也分逻辑行。
- 物理折行由 YAML 先解码：`|-` 中两行“中/文”得到 `中\n文`（3/2），`>-` 得到 `中 文`（3/1）；`|/|+` 的保留尾换行照实际值计数。缩进、引号、冒号和映射排版不算字段文字。
- 流式 `{a: 中, b: 文}` 写一行或两行，都是两个 1/1 字符串；不是“整个映射一逻辑行”。现行预算按路径选字符串，列表逐项计，未配置路径/容器没有自动总预算（`T/text_policy.py:108,261`）。
- 现行硬预算例：Name 50/1、Describe 150/1、Thesis 300/2、Dispatch.when 500/5、Math 1000/10；超限为 error，句号/可省引号为 warning；这些数值来自代码，**均不是现行目录预算**（`T/text_policy.py:34,283,288,298`）。
- 严格 API 检查原始定义；默认 CLI 先生成规范化候选，再检候选预算，`--read-only` 也是预览候选，standalone 不先规范化。句号整理可能影响计数，不能把 CLI 结果称为原字节预算（`T/schema.py:75,150`；`schema_template/check_yaml.py:291`）。
- `T/yaml_source.py:686,728` 已拒显式重复键、重复 `<<`、非字符串键、多文档、递归 alias；merge 的显式覆盖合法，`<<: [A,B]` 由 A 优先。未知键须由 `T/rules/values.py:80` 的 `record` 拒绝，解析器本身不认识业务字段。
- `T/yaml_format.py:418,582,654` 已有两空格缩进、上下文引号、alias/merge 保留、回读等值与幂等检查；拒绝丢弃注释。其 width 为无穷，不按屏幕宽度折行，也不压缩长正文；目录必须配置自己的字段顺序/布局和 prose 路径，不能直接套 plan 的路径表。

**旧 Markdown 已有能力与新增责任**

- `T/rules/dispatch.py:88` 已检查必需且非空的“范围/完整设计”、重复已知章节、三列表头、设计列登记全部节点、失效本地 YAML 链接、变体类型及每条直接基线；支持引用式链接、片段及跳过代码示例（已有测试 `T/tests/test_dispatch.py:11`）。
- 它没有逐字段预算，也不验证摘要/关系单元格、三个变体信息项是否齐全、对象存在性或机制价值。内存反例“空摘要/关系 + 变体只有 root 链接”仍通过；YAML 的字段必填/类型/未知键检查属于新增能力，不能归功于旧校验。
- 新增跨文档检查应比较完整设计键集合与当前 plan 集合，并在每个基线自己的有效上下文核对对象；多基线不是单父继承。数学语义、联动充分性、组合相容、来源事实及“局部还是整体”仍需审阅，格式合法不能证明这些事项（`D:126,132,182`）。

**模块/API 改动面**

| 位置 | 必改或可沿用 |
| --- | --- |
| `T/design_resolution.py:118` 的 task_files；`T/rules/values.py:63` 的 node_id | 当前枚举所有同目录 yaml/yml，且 dispatch 是合法节点名。新增目录发现函数，plan 枚举精确排除目录；建议仅接受 dispatch.yaml，将 dispatch 设为目录保留名，禁止作为设计节点，并拒绝 dispatch.yml/双扩展名。旧 dispatch 设计须报冲突，不能静默漏掉；内存节点/from 入口也须拒绝保留名。 |
| `T/schema.py:51` 的 validate_dispatch；`T/rules/dispatch.py:88` 的 validate | 从 Markdown 文本改为目录 Document + 节点集合/有效上下文；新增结构、预算、集合与引用校验。保留独立检查层，不把目录塞进 validate_documents 的 plan 映射。 |
| `T/schema.py:112,136`；`schema_template/check_yaml.py:270,320` | 普通文件入口检查整个任务，包括单 root 的目录；更新目录加载、输出与错误定位。传 dispatch.yaml 要明确路由到目录检查或提示选择 root，不能落入 graph/show-effective 的节点查找。 |
| `schema_template/check_yaml.py:61,97` | _unchanged 当前再次枚举全部 YAML；必须与发现规则统一。把目录字节/哈希纳入任务快照与写前竞争检查；若格式化目录，加入暂存、回读和回滚事务，不能只改 task_files。 |
| `T/text_policy.py:261`；`T/normalization.py:56,1015`；`T/yaml_format.py:131` | 复用计数和保值框架，新增目录 profile。现有字段拼写/类型补引号、prose 和语义绑定都依赖 plan 路径；目录不能直接调用整套 plan normalizer。 |
| `T/schema.py:75,150`；`T/design_resolution.py:53,156` | plan 的 validate_documents、from 解析和 standalone 可保留职责；standalone 只读一个自足 plan，不要求目录/同级文件，禁止 from。目录不进入 effective_task、图节点或设计依赖身份。 |
| `T/tests/support.py:89,96,108`；`T/tests/test_cli.py:131,155` | 合成索引生成、删除/格式化枚举、minimal fixture 与 CLI 断言需适配；四份示例目录需另行转换和校准，九份 plan 内容没有因扩展名变化而必改的理由。 |

跨文件引用可从 `T/rules/symbols.py:393,410` 提取对象解析积木；现有 Item 解析器嵌在 realization 中，且容许未解析语义目标，不是可直接调用的严格目录对象 API。优先核对明确登记对象，区分 missing/ambiguous/unresolved。
`ResolvedTask.effective_task` 只展开 Design；补入 root Contract 要用 `effective_document(node)`（`T/design_resolution.py:53,259`）。预算仍检查 raw 定义一次，不对 from 展开的副本重复计费。
plan 自动改名会影响目录对象引用：只对有明确绑定的引用同步规范化并一起发布；无法证明时给诊断。格式化不推断 prose 中的改名、组合关系或覆盖域，也不自动重写 `when`。

**足够小的压模草案（建议，非现行规则）**

- 顶层仅 `scope`、`designs` 必填，`variants?` 有实际变体才填；任务名从 root 获取，不新增目录版本/plan 身份。scope 说明收录边界、缺口和未展开独立候选的名称、机制、范围/出处、取舍，明确未交付完整 schema。scope 必填是少改现行语义的选项；若以后允许省略，缺省不能推导全域覆盖或 root 兜底。
- `designs` 为节点 ID → `{summary, relation?}`：summary 必填，合写具体机制与保留理由；有实际借鉴/组合关系才填 relation，root 的 Contract 归属由规则表达；节点键集合必须恰好覆盖当前完整集合。未单列 selected_for 时，已知完整节点的实际选路短摘要及固定版本选择器定位放在对应 summary；不照抄 when，不用验证样本替代选路事实，未知不编造。
- `variants` 为非空列表；每项必填 `name, kind, baselines, delta, conditions`；kind 仅“参数/局部/组合”。name 是可辨认条目名，不是新 plan ID；delta 合写差异和必要联动，conditions 合写适用条件、依据及缺口。
- baselines 为“完整节点 ID → 非空既有对象引用列表”，如 `{root: [DESIGN.Tile_pipeline::MAIN.Role.SOFTMAX], packed_persistent: [DESIGN.Tile_pipeline::MAIN.Role.SOFTMAX]}`；不写行号/列表下标，允许唯一 Rewrite 名。共同差额只写一次，各基线对象区别及“或/组合”条件在 delta/conditions 说明；组合仍直接列完整基线，条目次序不产生 patch 顺序。
- 固定结构均拒未知键；所有上述文本非空，正文只收单字符串，不能用无限字符串列表绕过字段预算；可选字段无内容就省略。暂不增加通用 notes、任意嵌套变体树或另一套表达式语言。

**四例实测与候选预算**

以下计数是旧 Markdown 正文代理值：去栏目标签及首尾空白，保留代码/链接标记、内部缩进与换行；不是转换后 YAML 的测量结果。delta/conditions 各列取该例最大字符数。

| 例子与关键位置 | 完整设计/变体 | scope 字符/行 | 最大 delta / conditions |
| --- | --- | --- | --- |
| `E/fa4_prefill/dispatch.md:19,33,39,57` | 3 / 7 | 725/3 | 198 / 299 |
| `E/fa4_decode/dispatch.md:22,34,40` | 4 / 4 | 730/5 | 352 / 273 |
| `E/gdn_prefill/dispatch.md:17,21,25` | 1 / 2 | 612/3 | 693 / 385 |
| `E/qsa_prefill/dispatch.md:15` | 1 / 1 | 231/1 | 165 / 255 |

prefill 有 2–3 基线的共同变化；decode 的 launcher 有 4 基线，Q1 组合是 cluster/direct 两种搭配，不能把并列引用解释为全部同时组合。GDN 的两段联动必须保留；QSA 是单基线局部变化。两处 Math_reshape from=root 分别在 `E/fa4_prefill/packed_persistent.yaml:11`、`E/fa4_decode/q1_global.yaml:11`，对象检查须覆盖继承内容。

主代理跨样本交接（本路未另读 wiki）：按四例/18 个 wiki 的 `## 完整设计` 逐条取“具体机制与保留理由”单元格，去首尾空白、保留行内标记，9/9 和 48/48 均唯一解析；模板字符数中位 64、0/9 超 150，wiki 中位 604.5、48/48 超 150、45/48 超 300。这只是旧 MD 文本，不能当作新 YAML 预算测量。

| 建议字段硬上限（字符/逻辑行） | 依据与限制 |
| --- | --- |
| scope 1000/10；summary 150/2；relation 150/2 | scope 已测最大 730/5、模板摘要最大 91；summary 150/2 先作试点，不自动截断，须按转换后含选路信息的字段重新校准；关系预算仅参照现行短说明量级，仍须单独校准。 |
| variant.name 50/1；节点 ID 50/1 | name 参照现行 Name；节点 ID 沿用现行标识符规则。 |
| delta 1000/10；conditions 500/5 | 四例最大 693/2、385/1；分别借用现行 Math、when 的预算量级，保留 GDN 协议与来源信息，不硬塞进 150 字。 |
| 每个对象引用 300/1；每条变体合计 2000 字符 | 引用参照现行 Item 的 300 字符（现行 Item 允许 2 行）；总量是新增候选，旧三信息项最大合计 1178，结构化全限定引用增量尚未测，不能据此宣称足够。 |

建议先转换四例于内存试跑，输出逐字段最大值、分布、溢出位置及人工精简后的信息保留情况，再冻结上述硬值；试跑期候选预算只提示，现行 plan 硬限继续生效。不能为过线删必要联动/证据，也不能把待补数据当作已满足预算。
冻结后字段上限与单条总量均为硬错误；单条总量累计文本叶值及动态基线键，alias/merge 按每个展开使用处计，不按唯一锚去重。基线数受当前 ≤10 节点约束，对象列表非空且去重，禁止拆成多条重复决定绕过总量。
条目数/全目录总量先用软提示：候选阈值 variants>12 或目录语义文本>10000 字符，提示合并重复、核查隐藏整体方案；这两个值只用于试跑筛查，未获样本充分性证明。工具容量上限不能替代这些编辑预算。

**给 B 路的接口边界与最小验收**

- 建议纯接口 `check_dispatch(document, files, resolved) -> list[Diagnostic]`；加载由 `yaml_source.load`，结构由目录 record，预算由共享 budget_message，文件/对象关系由独立适配器负责；`schema.validate_dispatch` 保留 I/O 包装。缺少 resolved 时仅作局部检查并明确标注，不宣称完成跨文档验证。
- 任务快照明确分开 plan documents 与 index Document/hash；格式化返回候选字符串/诊断，CLI 负责写入。B 提供实际转换后的字段值、对象绑定及溢出数据；不从 P2/P4 临时文件推定正式字段、文件名、序列化格式或必填性。
- 最小正例：单 root + 必填两字段；多基线共享 delta；引用 from 继承对象；一个组合含条件明确的替代搭配。配对反例：漏设计/多登记、缺直接基线、对象不存在/歧义、重复/未知键、空可选字段、kind=整体。
- 计数边界：中文/emoji/组合字符、保留空白，`|-/|+/>-` 与流式换行等值；字段恰好上限通过、多 1 字符或 1 逻辑行失败；各字段分别合格但条目合计超限仍失败，alias 复用不能规避总量。
- 集成边界：10 个 plan + 目录通过、11 个失败；保留名/dispatch.yml 冲突；从子节点普通检查发现坏目录，standalone 不读坏同级；目录变化触发写前核对，graph 不选中目录；格式化保值且幂等，失败无部分发布。

本轮只读验证：既有 dispatch 单测 6/6；四例共 9 份 plan 经 read_directory + validate_documents（结构、文本预算、from、关联）通过，四份 Markdown 索引通过，13 个源文件前后 SHA-256 一致；未调用会检查外部仓库的 validate_local_repositories。另用内存探针核实计数/折行、merge/重复键/未知键、枚举冲突、旧检查缺口和格式化等值/幂等；没有改测试或实施迁移。
