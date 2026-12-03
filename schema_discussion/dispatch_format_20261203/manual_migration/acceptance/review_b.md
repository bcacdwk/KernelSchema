# R5-B 独立审阅（2026-12-03）

结论：**R5-B-01 已关闭；允许原作者按计划装配。** 原反例在最终 Design/Workflow 上恢复普通材料语义，有索引的任务仍严格拒错。独立复跑封堵白名单 30/30、B9 raw/对象与 9 次只读 CLI，并复算全局产品、历史和最终 127 个规则文件的身份，未发现新的 B 侧阻断。放行只针对下表绑定的字节，不认证装配后的 18 份 current 或唯一 final_manifest，不代替 R5-A 的内容审阅。

审阅者为本会话 R5-B，之前未参与产出，无委派。已读 04_implementation_plan 和 B_R4_handoff；产品、清单、历史及来源均只读，仓库唯一写入为本文（apply_patch）。临时目录仅用于隔离的文件/状态 fixture。未执行 Extract CLI/main、runner.run 或其他 runner 函数、阶段推进、P1–P6 业务流程、AgentCLI、review-eval、模型、GPU、真实或 fake 业务流程、恢复/发布、端到端或整体 discover。白名单中的 Design.discover 仅访问其显式隔离的空 CHECKOUT 和单个合成参考目录。

**初验失败历史：R5-B-01（当时阻塞，修复后关闭）**

R4 缺陷字节的位置：Design runner:854（调用在 860），Workflow:95（调用在 105）；分别影响 Design 879/884 的材料发现和 Workflow 115 的 input_paths。初验独立复跑的 27 项白名单全部通过，但遗漏了下列反例，因此当时拒绝装配。

一个普通参考目录可以包含 root.yaml 与 tune-config.yaml，同时没有 dispatch.yaml、dispatch.md 或 dispatch.yml。R4 实现仅见 root 就调用 Template.discover_task，后者把 tune-config.yaml 当作 plan 并因连字符拒绝。Design 抛 SchemaError，Workflow 转为 needs_input 的 Problem，导致本应按普通参考材料读取的输入无法进入后续读取。给出目录或目录内文件均复现。这里使用了真实最小 root fixture；失败与 root 正文是否合法无关。

固定历史提交 ef24b7f7b793cc5954e1bc14d65620f6ee82119d 的 Workflow 同名纯函数返回 None；旧 Design.discover 同样先要求 root 与 dispatch.md 同时存在，缺索引时进入普通材料 closure。因此这是本次引入的发现回归，不是原有 Schema 格式校验错误。未为证明影响运行整体 discover 或业务入口。

当时退回的修复条件是：无索引标志时保持普通材料分类；不能以忽略孤立 dispatch.yml、MD/YAML 双入口或已识别任务中的坏 plan 来消除报错。

实际执行的最小离线复现：

```sh
python -B - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
from schema_design.tools import runner as d
from schema_workflow import workflow as w
from schema_workflow.tools.tests import test_dispatch_offline as guards
guards.setUpModule()
try:
 with TemporaryDirectory() as tmp:
  p=Path(tmp); (p/'root.yaml').write_bytes(Path('schema_template/tools/tests/fixtures/minimal/root.yaml').read_bytes()); (p/'tune-config.yaml').write_text('tile: 128\n')
  for label,fn in [('Design',d.schema_reference_directory),('Workflow',w.schema_reference_directory)]:
   for entry in (p,p/'tune-config.yaml'):
    try: print(label,entry.name,repr(fn(entry)))
    except Exception as exc: print(label,entry.name,type(exc).__name__,str(exc).split(': ',1)[-1])
finally: guards.tearDownModule()
PY
```

修复前输出：四次调用分别为 Design SchemaError / Workflow Problem，均为 `expected a lowercase node ID matching its filename`。修复后重放相同 root 字节与 `tile: 128\n`，两个发现函数分别接收目录和配置文件，四次均为 `None`。执行期间消费者 main/execute/native_call/Run.call、Workflow 实例、Implement invoke、Popen/os.system 都由已审白名单封堵。

**修复复验：普通材料与真索引**

[Design runner:859](../../../../schema_design/tools/runner.py#L859) 和 [Workflow:101](../../../../schema_workflow/workflow.py#L101) 在 root 存在时先用 `lexists` 检查三个精确标志名，未命中就返回；命中才调用 `discover_task(require_index=True)`。下面是本审阅者另建的封堵 stdin fixture，不是从作者结果抄录的测试数：16 种布局、116 次「读取函数 × 入参」断言。合法/非法文件名的发现判断与正文是否可交付分开验证。

| 输入 | 最终实测 |
| --- | --- |
| 原反例；root-only；无索引但同时有两种 root 后缀、`dispatch_more.yaml`、隐藏名和索引备份 | 用一旦调用即失败的哨兵封住 Template 分类，两个发现函数均返回 `None`。原反例的 Design `Inputs.closure` 给目录只固定 root＋配置，给文件只固定该文件，逐字节一致；Workflow `input_paths` 原样保留所给路径。 |
| 有 root 的 MD 或 YAML 单入口；合法 `dispatch_more.yaml`；`README.md`/`dispatch.yaml.bak` 邻居 | 两个函数均识别任务目录，Workflow 固定该目录。备份不是第二索引，合法前缀不是保留名。 |
| root＋孤立 `dispatch.yml`；双入口；MD/YAML 各自配坏 plan；双 root 后缀；已识别任务内 `.dispatch.yaml` | 两个发现函数均拒绝，区分别名、双入口、重复节点及非法节点 ID；Workflow 均为 `Problem(reason='needs_input')`，未降级成材料。 |
| 父目录有 root，但 `dispatch.yaml` 是目录、`dispatch.md` 是悬空链接，或别名 `dispatch.yml` 是悬空链接 | 给出父目录/root 均拒绝；前两种不是任务文件，后一种仍是禁用别名。不存在的目标不能令标志被忽略。 |

另建了含真实有效 `from` 的 `dispatch_more.yaml` 与唯一 YAML 索引：发现正确，Design、Optimize、Implement 的离线读取均成功。仅把 `variants.at` 的 `DESIGN.Work_schedule::MAIN` 改为不存在的 `DESIGN.Work_schedule::missing_from_product` 后，发现仍识别同一目录，但三种严格读取均以 `unknown stable object` 拒绝。这验证的是实际对象门，不只是文件名。初验的旧 MD 半成品、路径 ID 与冻结兼容限制仍按下文处理，并非本次修复扩大了承诺。

**本轮绑定的稳定身份**

以下标为「最终」者才是本次放行的规则身份；R4 身份仅解释历史拒绝。摘要口径均为 SHA256；映射摘要为 `SHA256(json.dumps(path_to_sha256, sort_keys=True, separators=(',', ':')).encode())`，路径相对仓库根。

| 主体 | SHA256 / 映射摘要 |
| --- | --- |
| 04_implementation_plan.md | cc413c032e53869824a25d6aa9f80f419e6521b74b7d52201e2093552d26a91b |
| B_R4_handoff.md | 46358821446f821665af66521f6659c39527b9512bd8e642b3c534e2bc698cad |
| [baseline.json](../baseline.json) 文件 | e270f2fdff4b142fb2ec481df4fa1000880abe7167c47a2e40de73446bdd2c0e |
| [B_R4_checks.json](../B_R4_checks.json)，修复前检查记录 | 5d46fe46b1ca7248c78b980dd02d98cc9a7d2f1ccae928f7b2c442e07c9f98be |
| R4 的 127 文件映射（历史，不可用于装配新代码） | f463e0c1bbaa5fb167ce29c25b08878fe6109ff1628ae56ed866150b55e57c7b |
| [B_R5_repair_checks.json](../B_R5_repair_checks.json)，最终 B 待验检查记录原字节 | 4135f91ba507785cab9a8d9fd62b3037e7bdbc1433cc287fbf468690326e819f |
| 最终 `rules_and_code.files`：127 规则/代码/fixture 逐文件实算 | c0574d120b3964bc26b8fff9fd055107b41a9a2139492ce01b3df60f8dd291a8 |
| 最终 B9 产品映射（24 plan＋9 索引） | ac461516716161125a3edc4ca55016e5d28d1ccc7d0f240512074c9bf24185e9 |
| 最终 B9 九份算子 facts 映射 | 8cf3d65f4b387783f7a648ac60db7054541ac2b7902ff94e451ab6d16c30cbc1 |
| 全 18 项的 48 plan＋18 dispatch.yaml（66 文件） | cbc04948b2480327f40d519093edcc96da844828cdbf74e7ecfa27d06eeced83 |
| 全 18 项对应 facts 文件 | 725173ac364c4c0d2799dce8d5e9a63bec0997d3bb5b2904a5e7233df3662834 |
| schema_wiki/README.md | 356be984dd9b8a00d6be4e1766188275d3b8586cc5373e39fe997f6c8da0dfbf |
| 最终 schema_design/tools/runner.py（R4：57d2b86555b4d8a40a7b6dbd5de63992602c32b8fa582eeb0f4576ec1d96808a） | fe771c5fca77a3a693ead98c9393b04d9da2899ee3924704f4c7d9cf0de1b525 |
| 最终 schema_workflow/workflow.py（R4：947d075a943e514fd3db47f34b23a27d7d74856d954e384718f300f32c7305bf） | b7aedaf6b682797b0a8ab80446ed1c634d543e88d5e4b2ea6728b9bed458186f |
| 最终 schema_workflow/tools/tests/test_dispatch_offline.py（R4：a333fd8ea0cabd1a058981d74ee905a9f3f7c90518e114b139b60536ef72c327） | 67781f09f940a48bb980c041f728f9552b30620a6e05ee50e5c8f3b1c6efff62 |

独立按规则目录、入口、测试与最小 fixture 枚举得到 127 个路径；与 R4/R5 两份清单同集，逐个读取工作树，恰为表中三文件变化，另 124 个哈希不变（含 Extract 冻结、阶段、回执、发布代码）。B9 的 33 个产品与九份事实在两份记录和磁盘之间均一致。全局 66 文件从 baseline 的 18 个旧 dispatch.md 父目录另行导出。R5 记录反向只追到固定的 R4 检查与 baseline，不含自己、审阅、活的 current 或 final 的身份；baseline 的旧 current 仅按固定提交追溯。检查 JSON 用来定位字节，不用其中的 `raw_passed`、测试日志或作者判断代替独立实测。

current 和 final_manifest **不属于本文的产品批准主体**。只读核得装配前 18 份 current 的 files/Version/导航一致：B9 均为「待绑定」，指向本表的修复检查文件 SHA、最终 127 摘要和各自 facts；A9 为「待独立验收」。未认证这些待绑定清单，更未认证装配字节。此时 final_manifest 不存在；本文不反向绑定随后引用本文的 current/final。

**Extract 实际接入与权限**

| 检查面 | 独立证据与判断 |
| --- | --- |
| 分类与阶段读取 | artifacts.task_layout 使用 Template 精确名称分类；_yaml_files、_snapshot 排除索引。prompts.py:189 的 P2 reviewer 从 plan_draft 取 selected，其他从 selected_designs 取；checked_nodes 来自 effective_nodes。reading.py:33/39/57 传实际集合，P2 worker 无 proposal 的预览始终 awaiting_proposal/raw_passed=false。这里读实现，不调用 reading.stage_check 或 runner。 |
| future 与完整对象 | P1 可无目录；P2 不因 root 已有 DESIGN 或传入 checked_nodes 就把它当完整变体基线。P3/P4 默认只准已严格完成对象；P4 接可信完成 branch 后可验证其真实 from 全文；P5 解析实际依赖而非 writing_plan.wait_for。P6 严格要求 designs＝selected＝实际完整集合。缺对象、同一对象的两种别名重复、未来基线、缺文件及额外文件均被拒。 |
| 写权限 | stages.stage_files/writable_files → Store.prepare 的 writable_files → AgentCLI/后端权限链；P2 root＋索引，P3 root，P4 索引，P5 自节点且索引只读，reviewer 无写权限。artifacts._file_scope/_validate_scope 独立限制落盘差异；P6 索引只能 fields=['*']，root 修订返回上游，索引无 Version。 |
| 维护与剪枝 | maintenance.prepare_workspace/merge_upstream、Store.prune_selected 保留权威索引并按 selected 删除 plan；P1 同步元数据仅处理 plan。runner._final_inputs 使用 final_artifact_names，设计数/checked_nodes/from/design_sources 均不含索引。P4/P6 索引编辑不会被后缀误归为节点编辑。 |
| receipt 与 subject | receipts.required_artifact_evidence：P1 plans，P2/P4 root＋当前索引，P6 所有最终文件；P5 按实际完整来源。P2/P4 approval_projection 是选择/写作安排，不冒充最终字节批准；P6 subject 是完整 raw manifest。独立篡改索引后，P2 subject 不变但 raw_manifest 改变，P6 subject 必变。 |
| 冻结新旧协议 | STATE_FORMAT 仍为 run.v2。Store.load 和 runtime.verify_execution 在接管前校验 artifact_protocol 与 frozen capabilities；新协议要求匹配 Template task_index，旧协议缺该 capability 时原样放行至旧冻结实现。executor_repairs._target 禁止用 repair-runtime 跨协议转换。 |
| frozen invocation 与 no-replace | 补充 fixture 用固定提交真实旧 runtime/store/__init__/entry 字节、当前新字节，手工构造数据锁；未 stub verify_snapshot、verify_bindings 或 _executor，Store.load→frozen_run_invocation 真实只读校验通过，返回 -B/冻结入口/PYTHONPATH；执行器摘要或冻结字节漂移均拒绝。只构造命令，未执行。publication.rename_new 的 AST 与固定历史提交相同（Linux renameat2 flag=1 / Darwin flag=4），publish 仍绑定当前 P6 reviewer/checkpoint、执行门和控制事务后调用它；未执行 rename 或发布。 |

阶段边界补充：新 API 的 legacy MD 最终只读校验通过，但旧 MD 的“branch.yaml（仅计划）无链接”在新版 P2/P4 下失败（要求 branch 链接），YAML future 则按可信声明处理。这不是本轮对旧运行的恢复承诺：旧运行经验证后使用自己的旧 parser/阶段代码。不能把“最终 MD 可读”夸大为新版阶段函数对所有旧半成品通用。

路径反例补充：直接给 stages.stage_files('P5', node_entry={'id':'../branch'}) 会返回 '../branch.yaml'；历史实现也直接拼接该 ID。实际 P2 validate_plan 拒绝斜线/父路径，消费者 candidate_name 也拒绝相对逃逸、绝对路径和子目录，所以本轮没有据此声称新的可达权限绕过。dispatch_more.yaml 合法；dispatch.yml、.dispatch.yaml 拒绝；README.md/dispatch.yaml.bak 在 Template 分类中被忽略，但 Extract artifact_inventory 对非产物仍拒绝。R5-B-01 专门区分普通材料发现与已经识别的严格任务，不能靠放宽后者修复。

**消费者离线验收**

Design/Optimize Inputs.schema 读取单索引 TaskSnapshot，将 plan＋索引一起复制并核原始哈希、成员集合及复制后的字节；索引在复制过程中漂移会失败。Design 邻居参考明确 hardware_checked=false，Optimize 和正式交付仍要求对应硬件规则，不把 Wiki skip-hardware 变成消费者普遍豁免。

新候选权限为限定目录直接 *.yaml/*.yml 的 Write/Edit；dispatch.md 无写授权。dispatch.yml 虽能匹配粗粒度原生通配符，candidate_name/交付严格门会拒绝，不能交付为索引别名。accept_files 要求唯一 dispatch.yaml 和完整 plan，拒旧 MD、新旧双入口、缺索引、保留名冲突；normalize 使用 artifact_files/artifact_hashes，旧输入和候选原文件保持原字节。

Implement.schema_view 在原位置校验有效全文/来源，再复制整树，比较 plan＋索引 manifest 和原快照；继承图不把索引当 provider。Workflow 完整引用按目录固定，索引变化改变 digest。MD/YAML/双入口、继承读取、复制漂移、候选权限、交付及实质比较均在最终 13 项消费者白名单重验；普通材料分类另见独立反例复验。此结论只覆盖离线文件消费，不是消费者业务运行结果。

Optimize.substantively_changed 比较解析后的有效 DESIGN、REALIZATION 和 Dispatch 中除 id 外的路由内容。MD→YAML、排版及 Version-only 改动返回 false；独立更改 when 返回 true，设备工作内容变化也返回 true。keep/repair 原样保留输入的分支已静态核对，未启动消费者业务阶段。

**B9 事实与 raw 产物**

表中“旧→新”是旧正式变体标题数与新记录数，分拆 GDN/未交付实验不是新增完整方案；全部 24 plan 的有效对象检查通过，共 74 条记录、130 个对象引用，9 次 CLI 退出 0，原值严格通过、canonical 差异为 0、保值幂等且检查前后产品字节相同。Wiki CLI 全部显式 --read-only --skip-hardware。

| 算子 | plan / 旧→新 / 对象 | 独立核对的关键事实落点 |
| --- | --- | --- |
| fp8_scaled_grouped_gemm | 2 / 5→5 / 7 | 两个 designs/selected_for、五条 variants、facts 六行 selector 表。n%256 仅必要条件，0→root/1→wide/2为 wide 局部臂；D2H/同步失败回0，图失败先 direct，2 direct 失败永久回1。四处正文新指引与 Version 6/3 对应 scope 的采样驻留限制。 |
| fp8_mxfp4_grouped_gemm_masked | 1 / 15→15 / 15 | 输出写回代理与累加器条目及 facts guard 段：DINTER/TJEB 自动关、EDR 自带 store 优先、J0LB 与 TMA_STORE 可组合；MCAST 自身 guard 与 DROUTE guard 分属。PKELECT 65→3、到达者/发布同步，LDGSF 删除 landing/等待，未与独立 cg2 方案混淆。 |
| gdn_prefill_bf16_state_bf16 | 2 / 4→12 / 22 | 三槽环的初始化/相位/两chunk预发/退休复用同时变化；VTT64/KSPLIT、GQA 与分段组合、KQTMA/PRE0/perm 条件均有落点。scope/facts 保留 nullable 元数据、无 copyback、跨流隔离及 stage0 最终写回缺退休等待的原源码问题。 |
| nvfp4_fused_moe | 3 / 5→8 / 18 | R 是容量；97/99 与 81/57/44/23 正交，灰区 real_tiles 门与 fin4/8/16 分开；WS3 733/738 无回退、MEGA ticket 复用、零前缀动态重扫、四类默认关闭实验均保留。 |
| dual_cache_latent_bf16 | 4 / 8→8 / 17 | cfg2 是 forced，auto 满波不回 cfg2；tc/packing、split、probe 双流相容关系不冒充 when 交集。facts 保留 tc bar_land/tmem_base_s/ukey 重叠、workspace 界与两种零权重保护。 |
| fmha_fp8_per_token_head | 3 / 9→9 / 16 | own/merged/驱动门、rows=64 与 split1、两基线 COMBINE、自身 BM、W8/F8Q 互斥、D256 fold 联动有落点。root/cfg9/2/cfg39 无 fixed 计时、domain 套件未提供、RT2P 注记与短序列回退均保留。 |
| mla_absorbed_fp8 | 3 / 5→5 / 11 | HILO 减产品不减预留、完整 GraphKey 与固定录制流、slab/CTA 目标硬界有落点。by_ws=0/when 空隙、simt 无 GPU 验收、PERSIST 独立与诊断臂排除有明确记录。 |
| fp8_scaled_fused_moe | 3 / 11→11 / 22 | wmode 分带、路由两种前缀互斥、G1/G2 领取、ds-major/FIN 联动保留；Rvalid 与 R 的缓存门分清；ZEL 有限输入界、三链 QDQ 差别、S 链普通启动及未测域见 facts/原 plan。 |
| paged_indexed_latent_fp8 | 3 / 1→1 / 2 | split 优先/cluster/单CTA 顺序，tail 双基线、字节预告及 k_empty 联动保留；八角色与 TMEM 半区差异、非split零tile屏障缺陷及split一致跳空均有落点。20/20 采样不升级为全域证明。 |

逐项对照固定历史旧 MD、当前 YAML、各 facts 和未改正文；Grouped/masked/GDN 的关键判断另直接查固定来源代码，不仅采信 facts。B9 其余 plan 保持旧字节，未借迁移修复已有源码/数值/硬件缺口。A 包 62 条旧记录在本轮只核全局集合、事实文件和身份，不替代 R5-A 的独立内容验收。

重点来源三个文件的当前字节已与 plan.Source 的固定提交 24d2b3d3ca9d4907c4e7efd9607cf78cfb1a52b2 比较相等：

| 来源（相对 kernel_wiki/aka-cuda-operators-20261030/operators） | SHA256 |
| --- | --- |
| gemm/grouped/fp8_scaled_grouped_gemm/candidate/fp8gg_umma.cu | 6489014fba41d624c943b4eb9934e41f909c7cf676fa32515b5b1561321a5fd5 |
| gemm/grouped_masked/fp8_mxfp4_grouped_gemm_masked/candidate/kernel.cu | ad9108507308e694c7f18c6be57659fc310a5a805bd582da6d5997433cf8e2c1 |
| linear_attention/gdn_prefill_bf16_state_bf16/candidate/gdn_kernel.cu | 1817841153fb05dae9acf9f9a9700d00aea67d9de2d40a4c00c90e924f994191 |

另解析 Grouped performance/ncu/0.csv–9.csv，各五条记录：动态 shared 为 232448/230400/214016，driver 1024，SM 上限 233472，shared occupancy limit 均 1。这只支持已采样构建的一 CTA 上限。上述三个源码＋十个 CSV 的仓库相对路径→SHA 映射摘要为 617562540d815b171ecc7006f2f8b69fcf038f9a97c0fa1cc4c46b414b582e05。未重测 GPU。

**历史全局和最终产物核**

从固定提交独立 git show 复算 93 前像与 45 个唯一证据，摘要分别为 1d7bd635e8ce218970a11adb0eea3bfd16f1d78f147e500bf8ffce54de53de6c、09ff7adf718b8320c60ce557d8e4fc50106b479e31a1750aed62e4c0a1db60a3。旧正式变体按“### 名称（参数/局部/组合）”复数为 125；不能把其他三级标题也算入（那会误得 127）。

12 本地 receipt 的 45 个登记主体独立复算仍为 9 算子/11 文件既有差异；15 旧 current 的 49 个登记主体仍 49/49 匹配。这些历史状态不签成新版批准。六份归档 receipt 可恢复且当前原字节不变；45 证据的工作树字节一致，包括历史全局 W2_SUBJECT.json/W2_REVIEW.json。26 个占位目录逐文件集合/哈希相等。

当前核得恰为 18 YAML 单索引、48 plan、18 manual current，无同目录 MD/yml 第二入口；12 原 receipt 不变；46 plan raw/Version 不变，只有 Grouped root 5→6、wide 2→3 的四处指引修改。全部 current.files/Version 与实物相等，索引无伪造 Version，baseline/事实/离线记录的 B9 引用哈希相等，导航逐项到索引/current/facts。内存给 root 正文追加一个字符后即与 current 登记失配。此项核对只说明检查时的清单一致性。

后续唯一 final_manifest 仍须覆盖 66 产品、18 装配后的 current、全部导航/说明/提示、规则代码和相关测试/fixture、baseline/facts/离线证据（含 R5 修复检查及其 R4 来源）、两份独立审阅及实际引用闭包，并排除自身；历史文件按 commit/path/SHA 追溯。127 是 B 检查身份，不是 final 的全集。不得仅取本轮 diff，也不得将旧全局 W2 记录重签为新认证。这一步由原作者装配后只读复核。

**实际命令与离线结果**

- 阅读与历史比较：rg/rg --files、sed/cat、git diff，以及 `git show ef24b7f7b793cc5954e1bc14d65620f6ee82119d:<path>`；固定来源三个文件使用上述 24d2b3d3… 完整提交。没有执行源码。
- 修复前同一显式 unittest 命令为 27/27（3.880s）。修复后重新审读两模块 `setUpModule`、白名单各用例及 `load_tests`；在仓库外的私有临时目录执行 `TMPDIR="$slot" PYTHONDONTWRITEBYTECODE=1 python -B -m unittest -v schema_extract.tools.tests.test_dispatch_offline schema_workflow.tools.tests.test_dispatch_offline`（`slot=$(mktemp -d /dev/shm/r5b-review.XXXXXXXX)`，结束后清理）：**30/30，4.410s**，Extract 17＋消费者 13。所有业务/子进程封堵保持；Design 的发现测试只在空 CHECKOUT＋显式单目录。没有运行 test discover。作者记录的首次 git 探测被子进程哨兵拦下，只是其 fixture 环境历史，不计作本次通过或产品缺陷。
- `TMPDIR=/dev/shm python -B -`：另建上表 16 个布局并启用消费者 guards；逐读者、逐入口断言返回值/异常类型和原因；再用完整继承任务验证有效对象与缺对象的三种读取结果。独立验证过程中，首次自编复制 fixture 未建输出父目录，纠正临时目录后全量重跑；未放宽守卫、未改产品。
- B9 独立原字节/对象/规范化/CLI：初验与修复后各做一遍。最终按九个算子名与磁盘单入口定位，对照 R5 的每个产品哈希、Version、对象数与 facts，逐项执行 `python -B schema_template/check_yaml.py <算子>/root.yaml --read-only --skip-hardware`。9/9 退出 0，检查前后哈希相等，24 plan/74 记录/130 引用，canonical 零差异、保值幂等。未以 CLI 预览代替 raw 校验。
- 初验另做的 stdin fixture：可信阶段/未来集合、缺失与等价重复对象、MD 半成品、路径/保留名、Optimize when 变化；结果见上文。新旧冻结 fixture 真实快照验证通过、身份/字节篡改失败，no-replace AST 与固定历史相同；旧 runtime SHA 为 9053c599b0cde2c91f9ba4f9884901a9f7cecf822ea89a699220012da2c4f863，新为 c59127b1474f5aa11f7599e9aa6dd7c211ea4a30daff1d9327910d6b42136e0e；冻结命令未执行。这些 Extract 实现字节此次未变，未把初验的扩展 fixture 冒充修复后重跑。
- 修复后另用 `python -B -`、`git show <固定提交>:<路径>`、`git diff -U0` 重算：历史 93/45、旧 18/48/125（B63/A62）、历史 receipt 差异及旧 current 匹配数、12 本地＋6 归档 receipt、26 占位、仅两份获准 plan 升级。用导航各行的实际链接和设计数核 18 任务；三个固定源码和十份既有 CSV 再核字节与采样量，仍是上列 13 文件映射。清单探查区分 A 作者自审的 `records` 与 B 的 `record`，不将 A 形状不同误判为缺记录。
- `git diff --check`：退出 0。
- 仅在上述原始反例、真索引反例、30 项封堵与独立字节核查全部通过后更新本文。规则/产品复算不以作者的检查程序或 `--assembly` 作判据。

<details>
<summary>B9 可复验的只读命令（另有原始磁盘哈希与全局集合核对）</summary>

```sh
python -B - <<'PY'
from pathlib import Path
import json, subprocess, hashlib, sys
from schema_template.tools import schema
m=Path('schema_discussion/dispatch_format_20261203/manual_migration'); b=json.loads((m/'B_R5_repair_checks.json').read_text()); rows=[]
for op in b['operators']:
 p=Path(op['directory']); s=schema.read_task_snapshot(p); before=s.artifact_manifest(); v=schema.validate_task_snapshot(s,skip_hardware=True)
 schema.validate_local_repositories(s.files,s.documents,skip_hardware=True)
 n=schema.normalize_directory(p,skip_hardware=True); assert not n.candidates; assert not v.dispatch.unresolved
 canon=schema.normalize_dispatch(s.index); assert canon.source==s.index.source and canon.document.value==s.index.document.value and schema.normalize_dispatch(canon).source==canon.source
 cmd=[sys.executable,'-B','schema_template/check_yaml.py',str(p/'root.yaml'),'--read-only','--skip-hardware']
 run=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT); assert run.returncode==0,run.stdout.decode()
 assert schema.read_task_snapshot(p).artifact_manifest()==before
 rows.append({'operator':p.name,'plans':len(s.files),'variants':len(s.index.document.value.get('variants',{})),'objects':len(v.dispatch.checked_objects),'raw':True,'canonical_differences':0,'read_only':True,'cli':run.returncode,'stdout_sha256':hashlib.sha256(run.stdout).hexdigest()})
print(json.dumps(rows,ensure_ascii=False,indent=2))
PY
```

</details>

**交回原作者装配。** B 侧无未关闭阻断。按计划先固定两份独立审阅，再由各原写者装配 current，最后由指定写者生成排除自身的唯一 final_manifest。装配后另行只读核对实际字节、两份审阅引用和完整引用闭包；若稳定主体变动，需重新审阅，不能沿用本放行。本文没有装配、签发 current/final，也不构成实际 Extract 恢复、发布或 GPU 验证。
