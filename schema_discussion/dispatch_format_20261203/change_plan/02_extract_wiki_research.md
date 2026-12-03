Extract 方法与 Wiki 迁移研究 B（2026-12-03；条件性建议，非最终执行计划）

范围与记号：基线 `ef24b7f`；仅研究 `EXTRACT_SCHEMA.md`、`schema_extract`、`schema_wiki` 及指定讨论。`E=schema_extract/tools`，`P=schema_extract/prompt`，`W=schema_wiki/aka-cuda-operators-20261030/operators`，`R=schema_discussion/dispatch_format_20261203`，`G=W/gemm/grouped/fp8_scaled_grouped_gemm`；下列缩写均为仓库相对路径。
首要结论：若采用 YAML，应先建立“目录 artifact ≠ 完整设计”的共同接口，再打通六阶段、维护恢复与发布，最后才切新运行和 Wiki 导航；只改流程说明不能运行。旧成品与冻结运行应保持自身协议，新版另有批准主体。现有实现按后缀枚举设计并固定发布 `dispatch.md`（`E/artifacts.py:257`、`E/runner.py:327`）。
既有建议仍待选择：`R/README.md:33` 倾向可省 scope、文件名键和 selected_for；`R/yaml_impact/01_docs_template.md:46` 提出必填 scope、ID 键和另一套变体字段；`:69` 的预算也是候选。`R/yaml_impact/02_extract_wiki.md:62` 的迁移路线不是用户授权。本稿不替 A 定字段，也不把 YAML、全量迁移或硬字数上限视为已定。

**方法与运行边界应怎样一起落地**
方法保留“有界调查→选具体代表→完成 root→落实目录及写作安排→逐节点独立写审→全算子终审”；变化重点是 P2/P4 把调查依据、未来计划与正式差额分开，P5 通过交接传新事实，P6 核对去向并删重复，不增阶段、不强造父子树（`EXTRACT_SCHEMA.md:11`、`P/phases/05_branch.md:29`、`P/phases/06_final.md:17`）。
文案写集应连成一套：`EXTRACT_SCHEMA.md:18` 的交付与冻结边界，`schema_extract/README.md:94`、`:136` 的角色/维护，`E/README.md:52`、`:100` 的事务/发布，以及阶段页、REVIEW、角色和 response/check/recovery 等实际装配提示；格式规则仍引用 A 的 common，不在各页复制另一份字段规范。
运行最小单元包括分类、阶段检查、权限与规范化、证据、维护回流、发布。目录进入完整 manifest/hash，却必须排除设计计数、selected、from 图、设计规范化、checked_nodes、design_sources；精确保留目录名，不能把 dispatch* 都排除（`E/artifacts.py:224`、`:642`、`:920`；`E/publication.py:75`）。
目录整文件授权不等于设计字段授权：P2/P4 可写，P5 与 reviewer 只读，P6 按 revision_scope；目录改字节不能被算作名为 dispatch 的 affected node。保留原稿→规范化副本→权限检查→严格重读→独立审阅事务（`E/artifacts.py:474`、`:536`；`E/receipts.py:575`；`P/operations/response.md:13`）。
维护不能留到上线后补：P2 回流只复制 root+目录，selected 收缩会删除未入选 YAML，P1 同步也扫描 YAML；三处都须先改分类并回归。维护仅限未交付 run 的已选 P1–P5，不代替 P6；export 只交付原批准字节，不负责转换（`E/maintenance.py:99`、`:307`、`:350`；`E/publication.py:51`）。
新协议绑定新 rules/executor 身份和可信目录类型；旧 run 沿用冻结的 MD、输入锁、checkpoint 与回执，不补写格式字段、不原地迁移。prompt/Template/格式语义变更不能包装成 repair-runtime（`E/snapshots.py:23`、`:149`、`:210`；`schema_extract/README.md:122`）。
旧运行兼容必须实测入口：当前 `frozen_run_invocation` 先执行 verify_execution，之后 CLI 才跳转旧执行器；直接升全局 STATE_FORMAT 可能在跳转前拒绝旧 run。建议保留旧协议分派能力，必要时使用原冻结入口；新能力按冻结身份识别，不能仅靠文件后缀猜测（`E/runtime.py:66`、`:110`、`:162`；`E/cli.py:222`）。
切换闸门：A 的最终/局部校验接口、B 的全链路回归和真实试点通过后，才让新规则下新建 run 默认单写 YAML；旧规则仍单写 MD。P1 尚无目录是正常阶段状态，最终缺目录或双格式须拒绝。回退是停止创建新版 run、保留其诊断，旧 run 无需全局暂停。
恢复仍核对真实 exit、session/nonce、调用结清与 fence，保留次数和合法未批准稿；不得借 retry、回执补正或缓存把旧批准变成新批准。P2/P4 批准的是选择/安排，P6 才绑定全部文件，目录文案变化也不能无差别抹掉上游责任（`schema_extract/README.md:120`；`P/operations/receipt_repair.md:3`；`E/artifacts.py:739`）。

**root + future 的贯穿实例：future 取真实的 wide**
以 FP8 Grouped GEMM 的 `umma_gemm<0>` 为 root，`umma_wide<4,32768,0>` 为 wide；这里只借真实实例说明新流程，不声称现有成品曾按新协议运行。两份 Design 均本地定义、范围重叠；engine 2 是 wide 的局部变化（`W/gemm/grouped/fp8_scaled_grouped_gemm/dispatch.md:9`）。下表用 ID 表集合，最终键法交 A/B 接口定稿。
| 环节 | 目录、文件与可信决定 | 放行及交接 |
| --- | --- | --- |
| P2 | 只有 root.yaml 和新目录，目录辨认 root/wide；proposal.plan 为 `{id:root,instance:umma_gemm<0>}`、`{id:wide,instance:umma_wide<4,32768,0>}`。 | wide 尚无文件，root 也尚未完整；不伪造对象/共享。未来 engine 2 线索留既有 evidence/handoff，审选择而非未来定义（`P/phases/02_dispatch_draft.md:20`、`:40`）。 |
| P3→P4 | P3 完成并审过 root；P4 仍只有 root 实体，只写目录，plan 为 `[{id:wide,wait_for:[root]}]`，不得更换 P2 实例。 | 正式变体只绑定完整基线；wide 的 EPILOGUE 尚无定义，engine 2 仍是待落实线索。wait_for 只管首次派发，不证明 from（`P/phases/04_dispatch_plan.md:18`、`:33`）。 |
| P5 | Runner 建 wide，worker 只写 wide.yaml；目录只读。实际本地 Design 写审完成，记录 engine 2 的环深、写回联动、selector 与失败回退证据。 | 独立审有效全文后才能作为真实基线；本例不人为增加 from。另用 GDN 的真实 Math_reshape.from=root 覆盖共享路径（`P/phases/05_branch.md:19`、`:52`；`W/linear_attention/gdn_conv_mtp_bf16_state_bf16/fused_single_launch.yaml:11`）。 |
| P6 | 新 reviewer 先读最终两份设计和目录，再反查交接；必要时授权 worker 将 engine 2 绑定 wide 的真实 EPILOGUE/Storage，随后再审。 | 目录集合=selected=实有完整设计；无仅计划对象。保留 engine 2→1 回退、原选路与 when 的区别，新目录哈希进入新 P6/proof（`P/phases/06_final.md:7`、`:18`、`:31`；`G/dispatch.md:38`）。 |
P2 无 proposal 的预览仍返回 awaiting_proposal、raw_passed=false；不能从目录反推已选集合。P4 检查完整 root，P5 检查本节点及实际来源，P6 才闭合全目录；文件存在不等于完整批准，单 root 也不能跳过 P4/P6（`E/reading.py:60`；`E/artifacts.py:679`；`E/tests/test_stage_flow.py:210`）。
因此新增接口须能表达“已选但尚无实体”和“有 raw 但尚未完整”，这些状态来自可信 invocation/批准，不增目录内可自行漂移的 pending/status 或第二本调度账。

**Wiki 实况、路径与证据政策**
只读复算：18 个成品=48 YAML+18 dispatch.md，另有 26 个 .gitkeep 占位目录；本地 12 receipt、15 current，两者覆盖有交叠。15 current 的 49 项文件全部匹配；原 receipt 的 45 项有 9 算子/11 文件已变，符合已有修订分层，不能重算旧回执消除差异（`schema_wiki/README.md:16`、`:37`；`R/yaml_impact/02_extract_wiki.md:47`）。
本轮补核 current 中指向 schema_wiki/schema_discussion 的 75 处 path+sha256、共 45 个唯一固定证据文件，全部匹配，含旧报告未核的 6 份归档 receipt。15 current 均为 runner_p6_receipt=false；这只复核字节，不重新批准旧报告的语义（代表 `W/fmha/fmha_mxfp8_qkv/.extraction/current.json:28`、`:56`）。
新增迁移约束：48 份 YAML 中有 2 份、共 4 处正文写明参见 dispatch.md：Grouped GEMM 的 `G/root.yaml:8`、`:323`，`G/wide.yaml:9`、`:254`。新目录若只留 YAML 索引，不能保证全部新副本的设计字节也不变；须在新副本修正真实去向、按内容规则更新 Version 并重审，或暂缓该项。旧目录仍逐字节保留（`E/artifacts.py:532`）。

| 可行选项（均未获用户裁定） | 实施含义与取舍 |
| --- | --- |
| 18 旧成品不改 | 保留现有路径、导航和证据；新任务按新协议另出成品，维护旧 MD 只读能力。成本最低，但长期存在两种阅读入口。 |
| 分批发布新版本，推荐 | 先试单 root、Grouped GEMM 的选路/回退、GDN 的真实 from、masked GEMM 的长单 root；逐算子通过后才在入口提升，未通过项继续旧版。7 设计的 BF16 NVFP4 GEMM 可作扩量门槛；不承诺首批覆盖 18 项。 |
| 18 项一次全部发布新版本 | 仍须逐项转换、核事实/路径/新证据，全部达标后一次切导航；不能用批量改名代替验收。成本与集中失败面最大，且 Grouped 两份设计的修订必须纳入审阅。 |
路径建议而非既定政策：旧 `schema_wiki/<C>` 固定；试点放 `schema_discussion/dispatch_format_20261203/pilots/<edition>/<C>`，正式新版本放 `schema_wiki/releases/<edition>/<C>`，C 为 catalog 的 paths.readme 父路径。批量 `--output-root` 已按 C 镜像，单项可显式 --output，无需改 catalog（`E/monitor.py:662`）。
这些叶目录必须新建且原先不存在；26 个含 .gitkeep 的目录也不是可直接发布的空目标。不能为迁移顺手清空原成品或占位；新版本父目录解决冲突，发布仍用 no-replace（`E/runner.py:83`；`E/publication.py:20`；`E/tests/test_current_delivery.py:55`）。
`schema_wiki/README.md` 建议每算子显示一个推荐正式入口、格式/版本、设计数和证据类型，并保留旧版直链；另列“试点候选，未正式验收”，不计入正式收录数。按算子去重，不能把新旧版本相加成 36 项；提升导航以新证据完成为前提，旧 MD 锚点继续有效（现入口 `schema_wiki/README.md:3`、`:18`）。
纯迁移路线需补一个明确的有限转换/发布入口及测试：只读旧成品→另建候选→核对事实去向与新副本差异→独立审阅→新清单→不覆盖发布。可沿用 current 的有限验收方式并保持 false，但这是新增能力，当前 CLI 没有“导入旧稿只跑 P6”的通路（`E/runtime.py:110`）。
若政策要求新版必须有 Runner P6，则用固定来源新建 run，走现有完整 P1–P6；不得将旧 receipt/current 注入状态，也不得 maintain 已交付 run。重新提取不保证新设计副本与旧版逐字节相同；旧产物不动。原 run 的 export 只能复制其原批准版（`schema_extract/README.md:56`、`:136`；`E/publication.py:59`）。
新证据至少绑定旧目录/原 receipt 或 current 的路径与哈希、新完整文件集合、转换及节点修订范围、规则/检查器身份、独立审阅主体与日志、未复验限制。纯迁移的新 current 明说非 Runner P6；只有真实新 run 才生成新 receipt，不把旧 receipt 复制成新版本批准（`W/linear_attention/gdn_conv_mtp_bf16_state_bf16/.extraction/current.json:152`、`:194`）。
未修改的设计副本应保持 raw/Version 和实际共享语义；仅因目录改名不批量升版本。两份含旧文件指引的修订另列精确差异。目录与整体交付哈希必变；新批准不能继承旧 P6 的完整文件主体（`E/artifacts.py:739`；`E/publication.py:71`）。
改变目录深度后须重验导航和证据路径；新证据宜继续 repository_root 基准，源码仍指原固定 ref/文件/对象，不随工作树漂移，不能机械搬旧相对链接。关键事实若只在过程材料，先落实到新成品或可访问固定依据，再删重复（`W/fmha/fmha_mxfp8_qkv/.extraction/current.json:3`、`:9`；`P/phases/06_final.md:17`）。
发布失败保留候选和旧正式入口；新版已发布但撤回推荐时只改入口指向并记录原因，保留两版证据。不得覆盖新旧成品来“回滚成功”，也不把验证失败版本留作默认正式入口。

**与 A 的接口、并行和强依赖**
A 负责其范围内的正式字段/预算、严格解析与诊断、设计枚举排除、对象绑定和保值格式化接口；先共同消除 scope/键法/selected_for/变体结构的候选分歧。B 不另造 schema 或复制 parser（候选接口 `R/yaml_impact/01_docs_template.md:80`）。
B 负责由可信阶段、proposal/selected、完整批准集合组装局部检查上下文。A 的接口应分开结构检查与最终集合/对象绑定，或显式接受受信 planned 集合；普通最终检查默认严格，不能让 worker 在 YAML 自报 partial 豁免缺失（`E/artifacts.py:430`、`:679`）。
共同返回约定至少区分目录 Document/hash 与 plan documents、registered/planned/missing、checked/excluded、raw 与 preview；未提供 resolved 的局部检查不宣称对象已验证。目录不进入来源图，但完整目录身份必须包含它；standalone/review-eval 的调用也要适配（`E/standalone.py:28`；`E/reading.py:60`）。
可并行：A 定规范/Template API，B 准备真实 Wiki 事实表、阶段/权限负例和文案草稿；各自测试留在各自目录，B 独占 EXTRACT_SCHEMA.md、Extract 与 Wiki 的修改。接口敲定后交付同一小样本，避免两方独立猜字段。
强依赖：A 的目录分类/校验先于 B 的最终检查和规范化接入；B 的合法阶段候选先于新 prompt 启用；冻结身份、恢复、发布门禁先于任何新正式 Wiki 入口。交接必须带 API/规则身份、正反 fixture、实际新字段预算测量及尚未实现项，旧 MD 字数不能充当新预算结果。

**五轮工作的容量与交接映射（政策确认后的研究建议）**
| 轮次 | B 侧写集与交付重点 | 离开本轮前的检验/交接 |
| --- | --- | --- |
| 1：xhigh | 与 A 锁定接口；`E/artifacts.py`、`E/reading.py` 及必要统一分类/协议模块，新增或扩展目录/阶段测试；方法与提示先形成同协议草稿。 | 接口样本可重复：root+future 早期可检查，最终缺 future 拒绝；10 设计+目录计 10、11 失败，保留名/双目录/坏对象失败。把可信阶段上下文交第 2 轮（现测试 `E/tests/test_artifact_transactions.py:457`）。 |
| 2：xhigh | 接通 `E/stages.py`、`receipts.py`、`store.py`、`runner.py`、`maintenance.py`、`publication.py` 与必要冻结/恢复入口；同步最小运行提示，适配 standalone/review-eval。 | 用两种协议跑事务、P5、维护回流/selected 收缩、取消恢复、发布冲突及中断重放；测旧 CLI 分派、新旧证据不可混用、目录不获设计权限。交付可用的全链路，先不切默认入口（`E/tests/test_current_delivery.py:26`、`:330`）。 |
| 3：xhigh | 完整对齐 EXTRACT_SCHEMA、Extract 两层 README/REVIEW、阶段/角色/操作提示；按所选 Wiki 政策制作隔离试点、新证据与导航候选；若选纯迁移，可新增 `E/migrate_dispatch.py` 与 `E/tests/test_dispatch_migration.py`（候选写集）。 | 试点覆盖单 root、有 P5、真实 from 与长目录；Grouped 的四处旧文件指引逐项核去向。交付候选清单/固定证据、真实运行日志与预算读数；不因这一轮结束就把 18 项全部提升。 |
| 4：high 删除精炼 | 仅删本次新改内容中的重复文案、无用适配/重复判断，写集限制为前 3 轮实际 diff。 | 不改字段语义、权限、失败门禁、关键联动/来源限制和已封存证据；不删除旧协议支撑和关键负例。说明每项删减由哪处唯一内容承接，重跑受影响检查。 |
| 5：xhigh 独立验收 | 新审阅者依据最终规则、代码、raw 和固定来源验收；只新增验收记录，缺陷返给原责任方修后重验。 | 覆盖下列质量门槛及两种协议；最终新主体/日志与入口一致，未获用户选择的发布政策不得自行执行。离线机器回归与真实模型/P6 证据分别结论（`E/README.md:118`）。 |
顺序不能压成“先改所有说明，最后统一改脚本”：第 1 轮接口是第 2 轮依赖，第 2 轮闭环是第 3 轮真实试点依赖；文案研究、事实清单和测试准备可以提前并行，不同时落同一文件。
high 轮若改变规则、提示或候选字节，须据最终版本重新冻结并补足相应运行/审阅证据；第 3 轮 P6 仍只证明它当时的冻结主体，不能拿来批准第 4 轮的新字节。已封存回执不改签（`E/snapshots.py:23`、`:149`；`E/store.py:519`）。

**能复验的质量与失败门槛**
机器回归入口沿用 `python3 -B -m unittest discover -s schema_extract/tools/tests -v`，按现有测试约定隔离真实 CLI；在已有 `test_artifact_transactions`、`test_prompt_materials`、`test_stage_flow`、`test_maintenance_receipts`、`test_current_delivery` 中增加双协议分支，不能只是把旧 MD fixture 全换成 YAML（`E/README.md:120`）。
核心配对试验：同一 root+future 快照在 P2/P4 通过且 future 列入 planned/missing，P6 必失败；P5 真实完成并审过 future、P6 对齐记录后通过；P2 无 proposal 仍不得 raw_passed。另测单 root 的 P4/P6 与实际 from 多来源（`E/tests/test_prompt_materials.py:79`；`E/tests/test_stage_flow.py:210`、`:234`）。
失败组至少含：双格式目录、11 份完整设计、未来对象冒充已定义、P5/reviewer 写目录、P6 越权改 root、维护误删目录、旧 P6/缓存认新字节、旧运行新协议热切、.gitkeep/异内容目标覆盖；失败不采纳候选、不覆盖输出，旧 checkpoint/批准证据原样保留，重放不得重复登记发布。
语义门用 Grouped GEMM 同一事实清单独立盲读：须答对“2 个完整设计；engine 0→root/1→wide；n%256 只是必要条件；engine 2 是 wide 局部变化；2 启动失败→1；非 Blackwell 分支未收录”六项，并给出基线/证据落点；转换事实表须全部有去处，缺失/矛盾为 0（`G/dispatch.md:9`、`:11`、`:22`、`:38`）。
对照负例只改候选：把 n%256 写成充分选路、删 2→1、把 engine 2 当完整节点、或保留指向不存在 dispatch.md 的正文。即使 YAML 结构通过，独立语义/导航验收仍须拒绝；字符数与重复量用于比较，不靠压掉必要事实过预算。
旧版保护可复算：集合为 18 目录的 66 正文+12 receipt+15 current，共 93 文件；按仓库相对路径→文件 SHA256 排序，取 `SHA256(json.dumps(map,sort_keys=True,separators=(',',':')).encode())`，本轮值为 `1d7bd635e8ce218970a11adb0eea3bfd16f1d78f147e500bf8ffce54de53de6c`。迁移/精炼后应保持，原 receipt 的 11 项差异亦保留。
重新核 current 的 75 处固定证据指针，检查新入口/新清单精确覆盖新文件、新 index 在 proof.files 而不在 design_sources/checked_nodes；凡新设计副本改字节，单列原因/Version/重审范围。审后篡改一字、混旧 receipt 或删除所依赖证据，都不能被当作当前批准。
“能运行”至少有最终冻结版本的真实六阶段试点证据，并以有 P5 的任务覆盖阶段交接；离线 fake CLI 只证明机器链路，review-eval 只评合成标量任务，均不替代真实抽取/P6。未执行者明确未验证；不新增 GPU 验收要求（`schema_extract/README.md:166`；`EXTRACT_SCHEMA.md:48`）。

**真需用户裁决与可自行处理的事项**
需裁决 1：是否正式采用 YAML，还是先保留 MD 做同事实 A/B 试读；前述实施链路以采用 YAML 为条件，既有候选字段和预算不自动生效。
需裁决 2：18 旧成品不改、分批或一次全量；是否接受旧路径永久稳定、新版独立目录、逐项提升 Wiki 默认入口。推荐分批异地发布，试点与正式清楚分开。
需裁决 3：纯转换版能否以独立有限审阅+新 current（明确非 P6）正式收录，还是必须重新完整 Extract 并取得 Runner P6。前者应新增有限迁移能力，后者成本包含 P1–P6；二者不能用措辞或改标记互相替代。
可自行决定：在选定政策内由 A/B 定接口细节、模块拆分、版本目录具体名称、样本顺序和测试组织；合法修订新副本的定位文本、版本与证据按已定规则完成，不逐项索要确认。全程保留旧语义/字节/证据，不扩展到其他模块。
本轮实际完成源码/提示/测试阅读、Wiki 文件与 SHA256/固定证据核对、旧索引指引检索；未运行测试套件、抽取、模型或发布，也未制作转换成品。只新建本研究稿。
