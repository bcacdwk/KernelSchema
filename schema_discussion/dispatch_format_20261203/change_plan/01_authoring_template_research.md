# A 路：作者规则、顶部入口与 Template 修改设计研究

本稿是候选设计与实施依赖研究，不是正式最终计划；讨论 README、两份 yaml_impact 报告均不是用户决议。本轮仅调查指定范围，不启动子代理，不修改既有报告、规则、工具或示例。
定位缩写：`D=schema_docs/0.common.md`，`T=schema_template/tools`，`C=schema_template/check_yaml.py`，`E=schema_template/examples`，`R=schema_discussion/dispatch_format_20261203`；下文 `路径:行` 均以当前工作树为准。
`R/README.md:33` 候选为可选 scope、文件名键、具名 variants；`R/yaml_impact/01_docs_template.md:46` 则建议必填 scope、ID 键、列表 variants 与合并 conditions，`:69` 的预算也是候选；`R/yaml_impact/02_extract_wiki.md:18` 的字段交接同样未定案，不能任选一份当既定合同。
本轮复验：`PYTHONPATH=schema_template python3 -B -m unittest tools.tests.test_dispatch -q` 为 6/6；`read_directory + validate_documents` 检查四例九 plan、旧目录检查四份 MD 均通过，13 个源文件 SHA-256 不变；四例 normalize_directory 均无候选改写。未做 CLI 全链路、源码证据重审或 GPU 验证。

**建议交给裁决的最小正式 schema（以下均以采用 YAML 为前提）**
| 位置 | 建议形式、必填性与边界 |
| --- | --- |
| 顶层 | 仅 `designs` 始终必填；`scope? / variants?` 无内容省略。scope 有排除项、未展开独立候选或影响使用的边界时必须写；省略不表示全域覆盖或 root 兜底（区别于现行 `D:152` 的必需范围）。 |
| designs | 实际文件名（含 `.yaml/.yml`）→ `{summary, selected_for?}`；summary 必填，合写机制与保留理由；真实关系有用时写入该句，不另设必填 relation/parent。最终键集合精确等于当前完整 plan 文件集合。 |
| variants | 中文名称→非空记录，必填 `kind / at / delta / condition / basis`；kind 仅参数、局部、组合；delta 包含差异及必要联动。名称是阅读标题，不是 plan ID；不用列表 name 字段重复登记标题。 |
| at | 当前完整文件名→非空、去重的稳定对象引用列表；沿用既有 `owner::name` 写法，可用唯一 Rewrite 名，禁止行号/列表序号。例 `DESIGN.Tile_pipeline::ATTENTION.MMA`，语法依据 `schema_docs/6.realization.md:81`；不再发明定位表达式。 |
| condition / basis | 每条变体均必填非空字符串，保留 `D:178` 的条件与依据义务；basis 可以是固定来源，也可以是具体推导与待验证判断，不强求实验或编造引用。源码选择、成立条件、已测覆盖分别说清；不用空占位补齐字段。 |
多基线直接并列在 at，共同差额只写一次；condition 说清是替代搭配还是同时组合，不从映射顺序推导。每个对象在其基线的 effective_document 中核对；组合不能充当下一条基线，目录不补齐 Design、不应用 patch（`D:182`、`:184`、`T/design_resolution.py:53`）。
`when` 及其缺省语义仍以节点为准（`D:51`、`:148`）；selected_for 仅在有已核对的真实选路时写“判别轴→去向＋固定 selector 定位”，无实选事实就省略。复杂阈值回指原 selector，不搬进 when、不重写成执行规则、不以样本倒推阈值（`R/README.md:25`）。
只在 common 定义目录语言例外：固定英文键、中文条目名/正文、无注释、可选空项省略、拒未知键；plan 的英文与字段规则照旧。目录不新增 version/status/priority/default/notes，也不另建 JSON Schema、自动选路器或 MD 镜像（`D:59`、`:63`、`:67`、`:223`）。

QSA 真实事实的可读性试写：依据 `E/qsa_prefill/dispatch.md:5`、`:17`、`:19`，对象实在 `E/qsa_prefill/root.yaml:254`、`:356`；固定依据沿用原目录，未重新核验 kernel 源码。
```yaml
scope: 单 stream 串行 eager；workspace 无跨流隔离，Graph 重放不推进 host ticket base
designs:
  root.yaml: {summary: 行块 hash union、双半 softmax 与 ticket 持久调度；三槽 TMEM S/P 别名及跨工作 KV/Q 流水}
variants:
  两槽分数环:
    kind: 局部
    at: {root.yaml: [DESIGN.Tile_pipeline::ATTENTION.MMA, DESIGN.Tile_pipeline::ATTENTION.Storage.accumulator]}
    delta: QK 领先 PV 由两片降至一片；S/P 别名槽由三变二，Y 起始列前移；双槽 KV、双 softmax WG 与 ticket 协议不变
    condition: 构造器 s_stages=2；当前 host 固定 s_stages=3，无运行时分流
    basis: KernelSchema@3d64ad35900a0e6a66d6f93da34108fbceba0daf:kernel_wiki/aka-four-problems-20261019/qsa_prefill/aka_solution/qwen38_core_qsa_cutedsl/qsa_kernel.py::QSAForward._mma_role
```
本轮严格 YAML 解析成功：10 个非空物理行、564 个去空白字符、527 个语义字符（含动态键）；原 MD 为 12/841。新目录 checker 尚不存在，这不是新格式验收，也不能把精简收益全归于 YAML。
删去的 step-15/CP rank、空 union 与初始终止票复述分别由 `E/qsa_prefill/root.yaml:25`、`:35`、`:93`、`:365` 承接；迁移须逐事实记录去向。读者应直接辨认“可构造两槽、host 仍选三槽”，而非仅看行数减少。

**作者文档与顶部入口的 actual 改动**
`D:140`、`:152` 收口文件身份、最小格式与旧读边界，`:178`、`:182` 对齐条件/依据和对象定位；保留设计划分、十份上限、共享与 when 的语义。DOC 1–6 已检索无 dispatch/when 字面依赖；沿用 DOC6 Item 定位规则，当前无需随扩展名修改六篇。
`README.md:55` 更新现行任务目录入口并指向 common；`:131` 描述的是既有 Wiki 成品，不能机械改称全为 YAML，应保留旧 MD 事实或写清新旧状态。其余原理、模型命令与模块能力不扩写。
`DESIGN_SCHEMA.md:63`、`OPTIMIZE_SCHEMA.md:25`、`:89`、`IMPLEMENT_SCHEMA.md:11` 只调整创建/读取目录的名称和链接；操作与语义继续指向 Template/common，不复制字段表、预算或迁移协议。其他无扩展名的 root/dispatch 表述无需强改。
`schema_template/README.md:17`、`:45`、`:47`、`:64`、`:68` 更新创建、任务文件枚举、检查和交付；`T/README.md:24`、`:37`、`:51`、`:65` 更新 API/快照契约。示例总索引与各例 README 的实际链接同步，保留已有图参数和来源边界。
`schema_template/starter.yaml:1` 是未完成 plan 骨架，无目录字段，建议零改动；按 common 在旁边创建目录即可，不嵌入 root、不增加空 variants/占位 scope 或新派生 starter。AGENTS 是指令，不列入 write-set；顶部 EXTRACT_SCHEMA.md 完全归 B。

| 工具责任 | 必要改动与不应扩大之处 |
| --- | --- |
| 文件分类 | `T/design_resolution.py:118` 与 `T/rules/values.py:63` 当前把全部 YAML 当 plan，dispatch 也可作 ID。统一发现 plan 与 index，精确预留 dispatch.yaml，拒 dispatch.yml/同名设计冲突；不能静默吞旧 dispatch plan，也不能按 dispatch* 或“没有 META_DATA”排除坏文件。目录不占十份名额。 |
| API / 快照 | `T/schema.py:51`、`:75`、`:112` 拆为 plan documents 与 index Document/原始 hash；新增纯目录检查＋I/O 包装，结构/集合/对象诊断有文件与字段位置。validate_documents/resolve_documents 仍只接 plan，不暗中过滤误传目录；完整目录 API 才组装两者。 |
| 稳定对象 | 提取 `T/rules/symbols.py:393`、`:410` 的定位积木，但其 `:463`、`:491` 容许 unresolved，不能直接当严格目录检查。登记目标不存在/歧义须失败，未结构化语义目标明确交审阅，不把形式合法当对象已证实；不为转换而往 plan 造对象。 |
| 规范化 | `T/normalization.py:56`、`:1015` 和 `T/yaml_format.py:131`、`:654` 增目录 profile，复用严格解析、保值、alias/merge 与幂等核对；不直接套 plan 字段/名称表。只对已绑定的 at 引用同步确定改名，与 plan 一起提交；不改写证据路径、自由正文或 when。 |
| CLI 写回 | `C:61`、`:97`、`:115`、`:320` 的枚举、候选、暂存/回读/回滚与写前复核均纳入 index 原始字节，返回的设计身份/hash仍只含实际设计来源。保留无变化不写、symlink 拒改、并发不覆盖；安全格式修正仍可先于预算/普通语义错误，不能承诺所有失败都零写入。 |
| 特殊入口 | 推荐 CLI/API 的 plan 文件入口显式拒绝 dispatch.yaml，提示传 root；避免 `C:272`、`:293` 把 index 当 graph/show-effective 节点。`T/schema.py:150` 的 standalone 继续只查自足 plan、不读坏同级目录；effective view 不携带 index，也不改变原 when/版本/来源身份。 |
| 旧读 / 单权威 | 保留 `T/rules/dispatch.py:88` 的 MD 只读分支；同一任务有且仅有一个 index，双格式报错，不靠优先级静默选择。新任务单写 YAML，旧 MD 不自动转换或重签；新协议与旧运行识别由 B 的可信运行身份协调，索引自身不另存协议状态。 |
| 测试与 fixture | `T/tests/support.py:87`、`:90`、`:99`、`:110` 的造索引、删除/格式化枚举必须同步分类；最小 fixture、dispatch/schema/design_resolution/normalization/yaml/CLI 测试覆盖两种单索引及反例，不能只把旧断言里的后缀换掉。 |

**字符、逻辑行与总量怎样校准**
`T/text_policy.py:123` 实际为 `len(解码字符串)` 与 `len(splitlines())`：计 Unicode 码点、保留空白，非字节/词/token；组合字符可占多码点。`|-` 留换行、`>-` 折叠为空格，flow 排版不改变字段逻辑行，不能用物理折行规避字符限。
复用 budget_message、增目录路径配置；先取旧 A 报告 `:69–76` 的 scope 1000/10、summary 150/2、delta 1000/10、单条 2000 等作软试跑点，绝非批准硬值。拆出的 condition/basis、selected_for 与全限定对象长引用须重新测，不直接继承旧合并 conditions 的 500/5。
单条/全目录累计文本叶子和动态名称、文件名键；不计 YAML 标记/固定键，alias/merge 按每个使用处展开计。字段与单条总量同时检查，防拆列表/复制条目绕限；总目录 10000、变体 12 仅可作候选编辑提示，工具容量限制另算。
校准顺序：固定事实清单→四例完整试转→测逐字段分布、最大值、超限路径和总量→人工删重复并复核事实去向→重测→再冻结硬限；同时记录去空白字符/非空物理行以比较读量，两种口径不混。严格 API 查原值，CLI/read-only 查规范化候选（`T/schema.py:75`、`C:302`）。
四例只覆盖 9 plan/14 变体；通用硬限还需 B 交长单 root、多设计和复杂 selector 的实际转写统计，不能用旧 MD 代理值推断。必需联动/证据装不下时回到预算或表达裁决，不截断、不藏 scope/notes、不以压缩解除交付要求。

| 四例转换的事实验收 | 必须保留的差异与定位 |
| --- | --- |
| FA4 Prefill：3 plan / 7 条 | CLC 仍是未展开独立候选，非局部记录；2–3 基线共享 delta 及已知组合不做笛卡尔积（`E/fa4_prefill/dispatch.md:7`、`:33`、`:39`、`:57`）。 |
| FA4 Decode：4 / 4 | Q1+cluster 或 Q1+direct 是两种搭配；四基线 launcher、compact 的输出/读槽联动与真实选路都保留，探测 1e-2 不变成 Contract 容差（`E/fa4_decode/dispatch.md:26`、`:31`、`:36`、`:44`）。 |
| GDN：1 / 2 | B=1 的通知/覆写链、M128 延后归还 qk 与公开入口固定 M64 必留，不能因叫参数就删协议（`E/gdn_prefill/dispatch.md:21`、`:22`、`:28`、`:29`）。 |
| QSA：1 / 1 | 保留三槽主实例、两槽构造器局部变化、串行/Graph 边界；不产生 selected_for 或运行时 selector（`E/qsa_prefill/dispatch.md:5`、`:18`、`:19`）。 |
九份 plan、版本、when、from、PNG 预期逐字节不动；两处继承对象必须测：`E/fa4_prefill/packed_persistent.yaml:11`、`E/fa4_decode/q1_global.yaml:11`。若转换发现正文真缺陷，单列待修，不靠本轮顺手重写掩盖迁移差异。

**候选实施编排：三轮 xhigh → 一轮 high 删除精炼 → 一轮 xhigh 独立验收；R1–R3 在集成候选分支推进，发布另设依赖门槛。**
| 轮次 | 输入 → 输出、可复验门槛 | A 范围 write-set |
| --- | --- | --- |
| R1 xhigh：工具先行 | 输入已裁定字段/文件身份与 B 接口；完成分类、双读、对象检查、目录格式化/事务与软预算，旧 MD 四例继续原样通过，新 YAML 用合成 fixture 跑全 API/CLI；不切默认作者入口。 | `T` 实现/测试/fixture、`C`、`T/README.md`；对外签名由一个负责人集成。 |
| R2 xhigh：规则与四例一起切 | 依赖 R1 工具闭合；common、创建/阅读说明、四例目录及链接同轮落地，以既定事实表逐条转写并提交字段实测。每例一次替换唯一 index，末态 9 plan/14 条、无 MD/YAML 共存，全部新样本可被 R1 工具检查。 | D、四份顶部 MD、Template/示例 README、四份目录替换、配套 fixture/helper；starter 与九 plan 不动。 |
| R3 xhigh：校准与集成收口 | 输入 R2 统计及 B 新协议/阶段样本；冻结经裁定硬预算、同轮修正超限目录，完成 B 调用回归与旧读反例。四例及边界测试全过才进入删除轮；缺长样本不宣告通用预算或发布完成。 | `T/text_policy.py`、目录规则/测试、必要 API/CLI 修正、四目录精简、操作文档；新增语义须回裁决。 |
| R4 high：删除精炼 | 输入 R3 通过快照；删重复规则、过渡说明、无调用适配和重复 fixture，复跑受影响测试与事实清单。不得删旧 MD 读支持、必需证据或改变预算语义；发现功能缺口退回实施修复。 | A 所属文档/工具/测试/目录的已批准改动；不借精炼改 B 文件。 |
| R5 xhigh：独立验收 | 新 reviewer 在固定快照复跑维护套件、四例只读检查、事实盲读与 hash/差异核对，产出命令/结果/失败定位；验收人只读，不边改边自证，通过后由主代理决定发布。 | 无产品 write-set，仅验收记录；失败交实施者修复后重验受影响项。 |
并行边界：R1 的 A 工具与 B 自有调用适配可在签名冻结后并行；R2 的 A 文档/四例与 B 阶段提示/fixture 可并行；R3 各自修自有文件后串行集成。A 内可按四例目录拆写，D、T、C、公共 fixture/helper、总索引必须单写者；不能一人转换例子、另一人同时改定位语法或预算。
轮末一致性：R1 工具先接受新旧单索引，旧案例/作者入口不变；R2 才原子合入新规则与全四例，候选预算仍提示；R3 硬限和所需样本修正同批通过。不得先把 dispatch.md 改名交给旧 glob，也不得先硬化预算、留下一轮再修例子。
给 B 的接口建议：目录纯检查输入 index Document、plan 文件映射、resolved、可信 expected/complete 节点集合与 draft/final 上下文，输出诊断及 checked/unresolved 信息；默认 final 闭合集合。draft 可登记未来设计摘要，但 at 只能绑定已完整基线，不能把文件存在或未报错当批准。
与 B 必须协调的冲突：本稿采用文件名键而其旧建议采用 ID，适配必须显式核对 stem/扩展名唯一性；selected/writing_plan 仍由 B 回执管理。旧 MD 私有解析依赖在 B 切换前保留；阶段完整性、权限、manifest/receipt/cache 身份归 B（依据 `R/yaml_impact/02_extract_wiki.md:29`、`:32`、`:34`、`:39`），不在目录另造状态机。
已知 Design/Optimize/Workflow 硬编码仅登记为主代理的发布依赖，依据 `R/README.md:82`，本路未展开其实现或建议越界 write-set。工具与顶部入口切换不能单独证明下游已支持；旧 Wiki/原证据保持原样由 B 验收。

复验基准：维护命令 `python3 -B -m unittest discover -s schema_template/tools/tests -t schema_template -v`；四例分别对 root 执行 `python3 -B schema_template/check_yaml.py <root> --read-only`，记录退出码/预览差异；常规检查与 strict API 均须覆盖新目录，standalone 独立验证。
最小正反例组：无额外边界的单 root 省 scope 成功；缺/多登记、双索引、dispatch.yml/保留名失败，合法 dispatch 前缀节点、10+目录成功/11失败；重复/未知键、空可选值、坏 kind、无直接基线、歧义/不存在对象失败；继承目标成功、替代组合不被误作全组合。
预算与写入组：字符/逻辑行恰限及 +1、中文/emoji/组合字符、`|- / |+ / >-`、alias 重用、字段均合格但条目超总量；格式化回读等值且二次无改动、read-only 字节/mtime 不变、目录并发漂移和写中断回滚、图/effective 不计目录。
人工验收用同一事实清单盲读：找齐 plan，区分可用/实选/已测，定位每条基线、必要联动、未展开候选与来源缺口；逐事实给保留/合并/回指位置，既不只看合法 YAML，也不只比较字数。只改 index 时设计 raw/effective 身份应稳定，任务 artifact hash 必然改变。
裁决归属：用户/主代理先定是否迁移、scope 条件必填、字段拆合/文件名键及旧协议适用范围；主代理定 A/B 共享接口、跨模块发布门槛与预算冻结证据。工程可自行处理分类实现、profile/事务复用、诊断与测试组织；改变表达义务、删关键事实或新增语言不能当工程细节。
本次唯一新增 `schema_discussion/dispatch_format_20261203/change_plan/01_authoring_template_research.md`；取舍是先完整工具、再规则与四例、后校准收口。建议优先裁决 scope 与 condition/basis 的必填性、文件名键及新旧协议边界，随后再定硬预算。
