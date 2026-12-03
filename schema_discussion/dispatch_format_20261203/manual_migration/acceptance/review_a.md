# R5-A 独立验收（装配前）

结论：**通过本次 A 范围的人工迁移与离线验收，允许原产品作者装配引用本报告的 A9 current。** 未发现本轮迁移的阻断缺陷，无需退回修复。本结论绑定下列最终正文、规则/代码与事实身份；任一绑定改变须重验。最终 current、全局导航及 final_manifest 的装配尚未验收，须在装配后另行只读复核。

审阅主体：本会话 R5-A 独立审阅者，此前未参与 R1–R4 产出；本次未委派、未修改产品/清单。依据为正式 `change_plan/04_implementation_plan.md`、`manual_migration/A_R4_handoff.md` 和实际工作树字节，日期 2026-12-03 UTC。唯一仓库写入为通过 apply_patch 创建本报告；离线故障注入只作用于自动清理的临时目录或内存副本。

**验收范围与身份**

下表每项均实际运行严格 raw、规范化预览和只读 CLI；均成功，预览无候选差异，解码值/测量一致且幂等，前后文件字节一致。四例不跳硬件，A9 全部显式跳硬件。合计 33 plan、76 条变体、169 个有效对象引用；四例 9 plan/14 变体、A9 24 plan/62 变体。

目录摘要算法：将该目录**直接子文件**中的 `.yaml/.yml/.png` 及 `README.md/dispatch.md` 组成「仓库相对路径→原始文件字节 SHA256」映射，以 `json.dumps(mapping, sort_keys=True, separators=(',', ':')).encode()` 再取 SHA256；本次13目录均无dispatch.md，将它列入集合规则以捕获后续新增双入口。不含 .extraction、current、验收报告或 final_manifest。下面的数量与摘要同时约束集合及内容。

| 目录 | plan/变体/对象 | 摘要文件数 | 目录摘要 SHA256 |
| --- | ---: | ---: | --- |
| `schema_template/examples/fa4_prefill` | 3/7/21 | 8 | `4a4f6de0fc8a60860cda702e0997e5c19a192a3d392944d7c831ebf8b17582d6` |
| `schema_template/examples/fa4_decode` | 4/4/14 | 10 | `b6f1c4d08b559f4ddfa9a60063326803b2fb26c51d643e1f4ec9a3248c98bcf5` |
| `schema_template/examples/gdn_prefill` | 1/2/3 | 4 | `58630ebcada27aec377d2b12c87879f0720a22b35462486c550138fa0b2e7aa2` |
| `schema_template/examples/qsa_prefill` | 1/1/2 | 4 | `ca73af1c024248b977fc1019a34fb37a944577033d5965765255cd2ab6094598` |
| `schema_wiki/aka-cuda-operators-20261030/operators/gemm/dense/bf16_nvfp4_gemm` | 7/15/36 | 8 | `82c31cb56d7e138ce4a5e2ce087534d8cd791f606f3541b1e475e18dee1c48a9` |
| `schema_wiki/aka-cuda-operators-20261030/operators/linear_attention/gdn_conv_mtp_bf16_state_bf16` | 3/6/12 | 4 | `f48f105c5d7ac0c0a6ce1dc83ac48f4a007dad9217611e5ea24f0a709e643b2c` |
| `schema_wiki/aka-cuda-operators-20261030/operators/mla/mla_expanded_fp8` | 1/4/6 | 2 | `53c045d18fdea2838896582ec397f57c34e83d01b3504fcd658c2e1627ee09e4` |
| `schema_wiki/aka-cuda-operators-20261030/operators/mla/mla_nvfp4` | 1/2/5 | 2 | `80c54d257fdd6bb86321d3362838a369bf56e0f081ab1345846c631eb873261a` |
| `schema_wiki/aka-cuda-operators-20261030/operators/fmha/fmha_bf16` | 4/8/20 | 5 | `e0c5271533012deeb50621631699b4e7f903d7627e8d85857ceb4b31ae16964d` |
| `schema_wiki/aka-cuda-operators-20261030/operators/fmha/fmha_mxfp8_qkv` | 3/12/24 | 4 | `a238e7c8651134cf4dfe7bc863179eb9f3e19ba72ef66f188380f05c27693c36` |
| `schema_wiki/aka-cuda-operators-20261030/operators/linear_attention/kda_raw_prefill_state_bf16` | 2/3/4 | 3 | `06064c671961b7d9b294f321f64fbb380febb109df05517222901ad7a6592eca` |
| `schema_wiki/aka-cuda-operators-20261030/operators/moe/bf16_fused_moe` | 1/3/7 | 2 | `8d2b7862263f22b1d01f682cb5d4305c38ab2f28e6f4669d04466be89d8db11d` |
| `schema_wiki/aka-cuda-operators-20261030/operators/sparse_attention/paged_latent_mxfp8_nvfp4` | 2/9/15 | 3 | `86e8bf78b9634fa6c831cd5a293dceb4943f449e41eb346c37590a0d4d333b1c` |

上述最终正文共 **59 文件**（33 plan、13 dispatch、9 PNG、4 示例 README），合并同口径摘要：
`390be1ff3555bfc614fef419382c67ae0729022a4ae89b3122b0460e40905de0`。

公共规则/代码共 **63 文件**，同口径摘要：
`2402070779c64c34352538b79fe1935df062fa03029ca4adf75ffd6768843587`。
范围为 `schema_docs/*.md`、`schema_template/check_yaml.py`、`starter.yaml`、`tools/requirements.txt`、Template 树所有 README、`tools/**/*.py`（含测试）、`tools/tests/fixtures/**` 全部文件；精确可重算代码见末尾。主要入口单文件身份：

| 路径 | 原始字节 SHA256 |
| --- | --- |
| `schema_docs/0.common.md` | `be610d846bcdd7ad06e145b76139ded5d55682e19dcd2292fd4c08b3630c4f23` |
| `schema_template/tools/task_index.py` | `4d5843f9dd3b277d955cbcf2f45c84eb3604907bd064d0246a364f4504403b10` |
| `schema_template/tools/schema.py` | `91ee89ccc5a83bc0705a2e29635cbd90ef29f1a31ebee2bc87a173c00eb36122` |
| `schema_template/check_yaml.py` | `ef4c426039cd4acfce0f81f5431bf54027f668d79723c1fbaa7c47cc4c5f866a` |
| `schema_template/tools/normalization.py` | `5c003524fe2b208d7b0f13199c825a68db5cff4364d7e134a3c34edd35325912` |
| `schema_template/tools/design_resolution.py` | `31ed883470e0fe4242fde905da5f0445b6ed7bc72e6b0675541feb62d905f2e1` |

事实及交接/检查依据共 **27 文件**，同口径摘要：
`11ac3a0c38cb34d504ae7a804db364d94f3d67a5b5251af255e81650cdcc0316`。
包含本包/四例 facts、正式计划、baseline、事实映射、固定源身份及 R3/R4 已封存记录；集合构造见末尾。R4 检查记录 `manual_migration/A_R4_checks.json` 的 SHA256 为 `d39041d1d00aa7b0b2ac1f5b36441dd7bc23e56f19b0981b26c16e134e23e97a`；它的 57 文件规则摘要 `ddfc4ac971cb17ae22b16392ea537fd00878135e4452b618d9d4698763b3a637` 已逐文件复算匹配。本报告另外绑定 DOC1–6、starter 和依赖声明，故 63 文件摘要与其不同。R4 记录仍是作者记录，以下结论来自本次独立读取和重跑。

**公共契约、API 与事务**

- `schema_docs/0.common.md` 是唯一正式目录规范；Template/示例说明引用它，工具文档描述 API。DOC1–6、starter 与固定历史提交字节相同。本次未把目录索引改造成完整设计或可执行补丁。
- 分类只排除精确索引名；`dispatch_fast.yaml` 仍计 plan。MD/YAML 双入口、`dispatch.yml`、同 ID 双后缀及保留 ID/from 失败。含 root 的 10 plan 合法、11 失败，索引进入 artifact/hash 而不进入 plan/selected/from/有效图/standalone 节点。
- 严格快照不隐式修复；规范化计划保留原 artifact_hashes，候选自身有另外的源身份。有效对象沿实际区域 provider/完整 from 链和 root Contract 解析；不存在、同名歧义、列表序号及等价重复引用均失败。旧 MD 只读兼容，不冒称对象机器验收。
- 默认最终集合精确；可信 StageDeclaration 的 complete 与文件存在分离。P2 现存但未完成的 root 不得被计为 checked；未来文件进入 unresolved，不能作正式变体基线。complete 节点的实际 from 依赖不能通过阶段声明移除。此处仅调用 Template 的阶段声明数据/API，没有执行 P1–P6。
- 源恢复、保值规范化、写回/严格回读和批准原字节的身份分离；对文本空白、尾换行、Unicode、alias/merge 的解码值保留且幂等。写回暂存/逐次漂移检查、异常与中断回滚、symlink 拒绝和外部新改动保护均有本次执行证据。

预算硬限仍为普通字段 200 字符/6 逻辑行、scope 480/8、单条 600/24；动态名称、文件名键、at 引用逐次累计，固定结构键不计。四例+A9 实测最大值分别为 **185/1、354/1、482/14**。R3 的 22 任务校准记录与现行硬限相符；另对当前四例+全部18 Wiki 做了 22/22 结构及预算检查，此项不替代 B 包内容验收。12 条/10000 总量仍是软提示。

**实际命令与结果**

命令均从仓库根执行，Python 使用 `-B`，未运行作者的 A_R4_check 主程序来代替独立检查。

| 命令/入口 | 本次结果 |
| --- | --- |
| `PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover -s schema_template/tools/tests -t schema_template -q` | 166 tests，38.815s，退出 0 |
| `python3 -B schema_template/check_yaml.py <上表目录>/root.yaml --read-only`；Wiki 追加 `--skip-hardware` | 13/13 退出 0；无规范化候选，目录递归文件前后 SHA256 相同 |
| `PYTHONDONTWRITEBYTECODE=1 python3 -B -`，内联严格快照审计 | 对13项独立调用 read_task_snapshot → validate_task_snapshot；另 normalize_directory → TaskSnapshot → validate_task_snapshot；核值、预算、幂等与原始摘要。33 plan 和9 PNG 与固定提交逐字节一致 |
| `PYTHONDONTWRITEBYTECODE=1 python3 -B -`，内联 `IndependentR5` unittest 类 | 新增于内存的8个测试方法，1.364s，退出0；具体输入和断言见下表，没有安装测试文件 |
| `python3 -B -`，独立历史/清单/来源/摘要脚本 | 固定93、45证据、12 receipt、26占位、15旧current、A9当前清单、24 plan来源及91处嵌套引用匹配；72个清单负例均识别 |
| `git show <完整提交>:<仓库相对路径>`，配合 `rg -n`、`sed -n`、JSON读取 | 只读核对旧索引、源码 selector/资源边、采样报告及事实去向；没有导入或执行算子模型 |

现有166项包括保留名/10与11、缺项/未知字段、对象歧义/等价重复、继承/future、软硬预算、规范化、读回漂移、替换后 KeyboardInterrupt 回滚及 symlink。独立8项专门补充组合情形，不以重述这些测试替代探针：

| 独立方法 | 最小输入/操作与观察 |
| --- | --- |
| `test_ambiguous_yaml` | 重复 summary、显式 bool/null/.nan、自定义 tag、递归 alias、双文档、未知 priority/status、文末/行尾注释及未引用的冒号歧义共12类均拒绝。含“#”的引号中文是数据；merge 后显式 summary 覆盖合法且规范化保值 |
| `test_budget_both_sides_unicode_and_aggregate` | 普通字段199/200/201、scope479/480/481，以中文+emoji+尾空格计码点；U+2028 分隔的5/6/7与7/8/9逻辑行；单条599/600/601字符和23/24/25行。恰限与−1通过、+1失败；201字符动态变体名也失败 |
| `test_alias_usage_counted_in_entries_and_total` | 一个570正文字符的 variant 被18个 merge 复用，实际19条/20个含design累计项；独立算式核对动态键、kind、文件名、对象和正文总量逐使用计入。超过10000仅提示，未被当硬失败或按anchor只算一次 |
| `test_raw_is_not_normalized_preview` | 临时root的 Version 从整数1改成字符串“1”：严格raw失败；显式预览通过，原hash与候选hash不同且原artifact_hashes保留；CLI只读返回1、原文件不动。预览成功没有认证原值 |
| `test_actual_region_provider_not_nominal_ancestor` | root→mid→leaf，mid另定义“Intermediate copy”，leaf数学实际from root而其他区经mid；leaf能引用root的Copy，不能借名义祖先引用mid的独有对象。把mid从complete移除也失败 |
| `test_incomplete_present_root_is_not_certified` | 现存root仅写自报status，可信P2选择root+later且complete为空：checked为空、二者unresolved、resolved为空；默认最终严格失败。以patch禁止Path.read_bytes后纯快照调用仍成功，证实没有偷读/暗修 |
| `test_drift_after_first_write_rolls_back_only_ours` | 临时两plan+index待规范化，在第一次真实原子替换后注入外部dispatch改写；下一轮检查以source changed中断。本次plan写入回滚，外部索引逐字保留，暂存文件清净 |
| `test_late_alias_membership_rejected_before_write` | 规范化取快照后新增dispatch.yml，写入前因文件集合漂移中断；root未改、外部新别名未被删除 |

这些测试使用 Template 合成最小任务和临时目录，不属于 Extract fake backend/阶段流程。故障注入只覆盖离线事务路径。

**最终索引的源事实审阅**

逐读13个最终索引、facts、固定旧索引及重点源码定位，核对76条旧事实去向，不以标题数量代替内容。四例固定源码为 `3d64ad35900a0e6a66d6f93da34108fbceba0daf`；A9 沿各 plan Source 的 `484902855fe7be82a74fe7c394503d1d7d222dbb` 或 `24d2b3d3ca9d4907c4e7efd9607cf78cfb1a52b2`。15个 Source 定位及其hash已重新核对。还对这些 Source 所在实现树的 .py/.cu/.cuh/.h/.hpp/.cpp 文件与 A_R2_evidence 所列材料逐字节比较固定提交，共151个(commit,path)身份匹配；只是读取源码，不执行模型。

| 对象 | 独立核对的关键事实及边界 |
| --- | --- |
| FA4 prefill | root/persistent共享rescale按两个有效基线分别替代；三基线K/V加载差额、四组替代搭配与同时应用的局部差额分清。interface.py 的B1波数、B2..4四波/dominance门、B4/总Q16384共享alpha及98304 dual门保留；真实Math_reshape from root。CLC默认关闭且改变领取退出，仍为未展开独立候选 |
| FA4 decode | 四完整设计及Q1双WG与cluster/direct择一组合；`_select_policy/_compile_kernel`、compact serial跳空槽和launcher首次探测/稳态缓存边界保留。探测1e-2与Contract容差分开；普通global空槽/PageIndex顺序限制没有删除 |
| GDN prefill | `solution.py::Model.forward` 固定value_rows_override=64；M128只是内部可用。实读 `compute_group_0_pair` 的qk0/qk1释放边：M64读入寄存器后归还，M128在加权bmat写出及fence后归还。B1三通知合并、末次同发ubar/udec、ks/u/s防套圈与槽覆写联动仍可定位 |
| QSA prefill | QSAForward默认s_stages=3；operator构造未传两槽，`_mma_role` 仅在显式构造时ahead2→1，S/P别名和y起点联动。没有把可构造写成host实选或两槽实测；串行eager、ticket base和空union限制保留 |
| bf16_nvfp4_gemm | 七设计/15差额、无from。独立对照launch_mm优先顺序、sk_pick硬编码148和M64/N8192/K2560的sk2见证；小M的128≤SM≤192归纳及两侧偏移没有被抹掉。共同流序、v20图白名单/key/epoch、scratch失败路线、flag零初态/自复位、cfg驱动PDL而enable_pdl惰性均落facts/plan。CERTIFIED_BEST采样通过没有被当作某个launch的绑定；源码mismatch0/等价主张不等于逐位或全域证明 |
| gdn_conv_mtp | conv_vec/vec分别选路，caller在vec3且convTotal≤160建立flags，gdn_launch再判conv_vec；融合不是普遍驻留保证。root/fused与warp_row的RMS系数不同；state降宽与整体warp归约、out基址未检、arrival缺CTA聚合、缓存并发限制保留。固定样本NCU归属与domain无kernel归属分开 |
| mla_expanded_fp8 | MODE0公开入口与不可达MODE1独立候选区分；scatter改三槽并head-major、degenerate只改表序、item_count*2≤SM*3独立决定静态grid。读表/侧流就绪、共享host缓冲和跨调用完成隔离未被“同流”替代 |
| mla_nvfp4 | `build_work_plan` 的8192 auto边界、balanced的多piece/连续phase与输出槽联动真实；runtime有workspace与int32偏移检查。passed_sampled、144项采样没有扩大为全域容量/误差保证 |
| fmha_bf16 | 四设计与Model._plan/fmha_tc_run实选链；split输出形成、FUSE计数零态/归零与中断后果、host splits_ub和设备active区别保留。d64组合可达见证是推导，十例没有覆盖；tc失败后的m_tile64缺口没有伪装已交付 |
| fmha_mxfp8_qkv | plan_geometry的tc构建能力、fused/split、GSPLIT/KSPLIT、scan融合优先及PSK/combine联动保留。源码非arch的gm_grid=qtiles128与qph=64/G不匹配可漏行并读脏workspace，scope与组合condition明确承认 |
| KDA | 源码engine谓词与root的total_tokens≥32额外限制分离；selector真但T<32会被beta TMA校验拒绝。chain自然序、不支持开启状态间接；排序0仅可用、source采样未逐例标支路，没有伪造覆盖 |
| BF16 MoE | 唯一kernel模板/九特化/resolver同族；expected+sqrt(expected)选block_m，8/96只是容量对齐候选，240可达但无冻结样本。config_5/例6与T1536/H2048/I768/E128一致；非可表示clamp的BF16取界差异没有改成FP32语义 |
| paged_latent_mxfp8_nvfp4 | tc→use64→cfg32优先顺序、runtime nsm、split预算及融合常驻强门与跨调用计数归零保留；tc即使split1仍partial→combine，root直写不能通用套用。NCU6/10及0/1/3/9性能例外、缺失机制A/B/最终题目回执、source-only/unknown误差边界均明确 |

既有算子限制，包括 KDA小T拒绝、MXFP8非arch split缺陷、BF16 FMHA缺失回退设计、MLA NVFP4容量/偏移拒绝，以及上述并发/误差/采样限制，均不改写为本次新增修复需求。本次通过不为这些机制补造正确性或性能保证。

**历史链、清单与主防篡改反例**

历史基准始终是 `ef24b7f7b793cc5954e1bc14d65620f6ee82119d`，没有用漂移的HEAD替代。独立复算93前像得到
`1d7bd635e8ce218970a11adb0eea3bfd16f1d78f147e500bf8ffce54de53de6c`；
45份证据在固定提交与工作树相同（含六归档receipt的保留链），12份原receipt与26占位目录文件集/字节不变。15份旧current登记49/49匹配；原receipt的9算子/11文件差异重新复算成立，未重签消除。

九份装配前current的 plan/index精确集合、SHA256、Version、24份Source/source_file_sha256、baseline、事实、检查记录、规则身份和历史current/receipt引用均匹配。目录不带Version，files不含自身；人工迁移basis、runner_p6_receipt=false、待独立验收状态及全部未运行标志真实。递归核对91处path/hash引用均成功。这里检查的是现有人工清单，不代表后来引用本报告的current已通过装配复核。

对每个算子，独立比较器对**真实字节重新求hash**，然后在内存分别制造8类负例：dispatch追加换行（语义不变）、root追加空格、伪造Version、缺dispatch、将dispatch.yaml换名dispatch.md、移回R3正文hash、旧/错规则身份、旧R3检查记录hash。**9×8=72全部失配**。特别是“仍能解析/预览仍等价”的空白改动也不能继承批准。这些是摘要/集合/身份门的反例，不声称运行了消费者或发布门禁。

从开始记录到报告落笔前，`schema_docs`、`schema_template`、Wiki operators及本次讨论目录（排除acceptance和缓存）的270文件集合/原始SHA256完全一致。

**可重算绑定**

以下仅复算身份，不运行模型、Extract或阶段。应从仓库根以 `python3 -B -` 执行。后续装配current不会改变这些集合；本报告不记录将引用它的最终current或final_manifest摘要，因而没有哈希环。

```python
from pathlib import Path
import hashlib, json

M = Path("schema_discussion/dispatch_format_20261203/manual_migration")
R = json.loads((M / "A_R4_checks.json").read_text())
assert hashlib.sha256((M / "A_R4_checks.json").read_bytes()).hexdigest() == (
    "d39041d1d00aa7b0b2ac1f5b36441dd7bc23e56f19b0981b26c16e134e23e97a"
)
def digest(paths):
    m = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    return len(m), hashlib.sha256(
        json.dumps(m, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()

body = {p for r in R["results"] for p in Path(r["directory"]).iterdir()
        if p.is_file() and (p.suffix in (".yaml", ".yml", ".png")
                            or p.name in ("README.md", "dispatch.md"))}
rules = {Path("schema_template/check_yaml.py"),
         Path("schema_template/starter.yaml"),
         Path("schema_template/tools/requirements.txt"),
         *Path("schema_docs").glob("*.md"),
         *Path("schema_template").rglob("README.md"),
         *Path("schema_template/tools").rglob("*.py"),
         *(p for p in Path("schema_template/tools/tests/fixtures").rglob("*")
           if p.is_file())}
facts = {Path(f["path"]) for r in R["results"] for f in r["facts"]}
facts.update(M / n for n in (
    "baseline.json", "A_R3_fact_crosswalk.json", "A_R3_entry_sources.json",
    "A_R2_evidence.json", "A_R4_checks.json", "A_R4_manifest_check.json",
    "A_R4_handoff.md", "A_R3_check.py", "A_R4_check.py",
    "A_R3_measurements.json"))
facts.add(Path("schema_discussion/dispatch_format_20261203/change_plan/"
               "04_implementation_plan.md"))
assert digest(body) == (59, "390be1ff3555bfc614fef419382c67ae0729022a4ae89b3122b0460e40905de0")
assert digest(rules) == (63, "2402070779c64c34352538b79fe1935df062fa03029ca4adf75ffd6768843587")
assert digest(facts) == (27, "11ac3a0c38cb34d504ae7a804db364d94f3d67a5b5251af255e81650cdcc0316")
print("R5-A bound bytes match")
```

**未运行项与装配许可**

未运行 Extract CLI/main/runner、P1–P6、review-eval、Extract测试发现、fake阶段流程、模型、GPU、实际运行恢复或发布；也未重新生成正式PNG或为算子补做数值/性能实验。Template单元测试中的合成图/事务检查是离线测试。B包内容/消费者验收由其独立审阅负责，本报告不代签。

允许原作者在上述身份仍匹配时装配A9 current并绑定本报告实际SHA256。装配应保留历史链、人工迁移性质、未运行项和诚实状态；随后再交独立审阅者核对current、导航与唯一全局final_manifest。本报告的“通过”止于所列最终正文/规则及本次离线证据，**不提前声称最终装配已验收**。

