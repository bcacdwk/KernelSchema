# Dispatch 清理后验 · 2026-12-03

[原 R5 final](manual_migration/acceptance/final_manifest.json)（SHA-256 `a31625761a29940b83a79578fde45639589d22eb0aa6a10376e9727db55e5a88`）绑定迁移装配当时的字节。清理后，18 份 `current.json`、66 个 Wiki 产品（18 索引、48 plan）、两份独立源报告及旧 receipt 逐字节未动；原批准不延伸到变更后的规则或测试，不改签。清理前的工作树并不等于固定 Git 提交。

A/B 交接共 34 条产品与测试路径：29 改、3 增、2 删。旧清单内 19 条（A 7、B 12；18 改、1 删），清单外 15 条（A 7、B 8）。C 只改讨论导航、两处旧 demo 的入口和本附录；47 份 Git 在册的历史 `dispatch.md` 保留，ignored 的执行快照另计。并行的 GPU `wiki/` 及其迁移材料不计入本次差异。

**本次验证范围。** A：Template 离线 166 项、消费者白名单 13 项；[公开 vector_add](../../schema_workflow/examples/vector_add/schema/dispatch.yaml) 新增 YAML 索引，`root.yaml` / `tiled.yaml` 与固定 Git 相同，raw 及两个只读入口通过（不跳硬件校验），规范化零差异、值与 `from` 提供方核对通过。006 历史接受的是 `root` / `multi_tile`，原 Task、回包和计时不变，没有重跑。B：Extract 17 项与同一消费者 13 项白名单、33 项隔离纯函数检查；普通 fixture 只做 AST / 快照或隔离读校验，未运行完整测试类。独立复核通过 14 项 Template 及 AST / 006 范围，最后的 `test_cli_recovery.py` 状态 fixture 也通过新、旧协议及混用的正反例。这里没有真实或 fake Extract、业务、模型、GPU、发布或恢复的回归结论。

**路径差异。** 下表为仓库相对路径的原始字节 SHA-256；`—` 表示路径不存在。旧清单成员及各批准集合以原 final 的分区为准，不在此重列。

### R5 已绑定

| 路径 | 清理前 | 清理后 | 旧字节来源 |
| --- | --- | --- | --- |
| `schema_template/tools/rules/dispatch.py` | `255dd017a211946fd56d06ee037c52b8d3a63b8e417e74e8e49be014270b8853` | `f6a160e49367e7cc48430186c0678b4cce8d6d0dadf061c42ab5924d9faf78df` | Git |
| `schema_template/tools/tests/fixtures/minimal/dispatch.md` | `e4a2c616bf1615dc73d7cc68e02b2ee52db1de3fbd9319a1584a6814cdcf0394` | — | 移动 |
| `schema_template/tools/tests/support.py` | `b475022823308e6977a6345f7d179e145f89a55702634ab1cca68751a99eb92e` | `5098ca5d7149f1b1fd9490cb2d4a396d9b64bbf3605480e8e4126a5d2b49c75e` | Git |
| `schema_template/tools/tests/test_cli.py` | `6942b5316dc9e84d81775d24203fb666ff7daf13c7375bf3a3af6391b2ac44f5` | `009897010b7ee321dc4d6e33446a6f94dd493be7dd4b56de027555615565a2a0` | Git |
| `schema_template/tools/tests/test_dispatch.py` | `235b20b76fe00ebcf5fcb15123ce566b4e8915b063b6451913469c2f197020da` | `8f4b8b408b2c99ddc5eff5d904091a3fff6f278d328c7ce1252af5607dd6d679` | Git |
| `schema_template/tools/tests/test_dispatch_yaml.py` | `4669aed34a13b0768f18cd8e05aff709952a6fa595323131fb309a78ce94c460` | `d83c46557d0d79d9376f94007ba38d08561f0f3067e5379ceb90e88970c7f51b` | 补丁 |
| `schema_workflow/tools/tests/test_dispatch_offline.py` | `67781f09f940a48bb980c041f728f9552b30620a6e05ee50e5c8f3b1c6efff62` | `070a1f46f74fbb98682ee54e9c54ac3a224eda671bbafeba167aecf9233bf170` | 补丁 |
| `DESIGN_SCHEMA.md` | `7199adcb3c4b60c664f8c5588971346e5306c8e2a3dff6393c46a3f81279d575` | `febf1834d4b623ab3e9d843fa2ef6cd479adb1b990aa316d3fee6f54bcab8ddc` | 补丁 |
| `IMPLEMENT_SCHEMA.md` | `b94cc6406b834465ffcefffdf34743905628dc066dc01f1a9fe9aecaa88c5976` | `89bd1004ff751e468ac382630ab7f436113a273f25d8759e222b68beeca736b3` | 补丁 |
| `OPTIMIZE_SCHEMA.md` | `dbb45e44d2986c633228705deaf31dc740b7ab9c5012c044467750f2c059889b` | `9227ff4502ed6f23f7751940c55a7a4fe5d504dc1abf4b6209ad3e88e57a0083` | 补丁 |
| `README.md` | `0fe9136415336c83330d45c4d6c95a4b2a3d716ad629a3832289299e86cf8401` | `fe992574f8c062442a41328cb9ea49f686190778d256c9bfbe57a7a5ea0e604b` | 补丁 |
| `schema_design/prompt/design.md` | `5cfa95894d6996edba40d8a2a76e6e02d02cdedd9b766d7976dd6195402d579b` | `d6925e69bc4e299bf03933b763e68c26851d0167ab9991b766c55b8be7646b12` | 补丁 |
| `schema_design/tools/runner.py` | `fe771c5fca77a3a693ead98c9393b04d9da2899ee3924704f4c7d9cf0de1b525` | `9f70144633fc4421c11edcb5eae1511b271f793bbc7cb4f2e1897cd34df2b480` | 补丁 |
| `schema_extract/prompt/phases/02_dispatch_draft.md` | `81a4f0dc3eee6f6f0b66e7065a2b6acde8142e511987f03e810083a140a24ee4` | `8880742413c9f2a45109444cee69674ebaeb7d7ac43c721655faa993ebce1de1` | 补丁 |
| `schema_extract/tools/README.md` | `3056048cdc95fee0eee9f94c8698f4a5a22b35c06a479cbc096c0e3bfde02bf1` | `8ab96e0b4947a808257c2ee8990f4987f1ce04455eefe335dbeb3fdb507f6554` | 补丁 |
| `schema_extract/tools/tests/test_dispatch_offline.py` | `aaf6893ba8b340c84bef28d8808543f766850518690fdb4bac80816f3ef09d5a` | `8a246c7017a0008045164a51b8d4654ac9c9e4ee702d94af44de311c7f9bafaf` | 补丁 |
| `schema_optimize/prompt/optimize.md` | `8d3b2e79d0c161ecade61e0ded47e6a7703e14bbdc7ff3feba711863a0fe5bfb` | `44865d874f87751a0ee8c8e402be0a5b084ff314f28b4ca3bd18ff6d83657d10` | 补丁 |
| `schema_optimize/tools/runner.py` | `b0e05c6a3f219fe8f49a85172aad61fad750b010a1a3332a6ff65fc8a999d82f` | `0531e226340c699c594dc584e8aa391ad33f0c682bad6ded4db52f7eb320ce73` | 补丁 |
| `schema_optimize/tools/tests/test_optimize.py` | `9f5aba2d3ff71717848510d8417528c067750ff0e96e4e148c6fba5c45d908be` | `152b5239e9f867195eaee1597c5b2a95e97b1331ffb687595c5298baad09c679` | 补丁 |

### 清理新增范围（原 R5 未绑定）

| 路径 | 清理前 | 清理后 | 旧字节来源 |
| --- | --- | --- | --- |
| `schema_template/tools/tests/fixtures/legacy/index.md` | — | `e4a2c616bf1615dc73d7cc68e02b2ee52db1de3fbd9319a1584a6814cdcf0394` | 无 |
| `schema_template/tools/tests/fixtures/minimal/dispatch.yaml` | — | `1e9ab215de0814c67205d7eb95f9aac86ed719855b9778922c9a860ab7afea26` | 无 |
| `schema_workflow/examples/vector_add/README.md` | `9b5583ea00b0926a3bc063cb908dea36a56021af2ce5069f023a73f3f6c04ab8` | `931b27ef9775cb4eb2a736163aa7786c7fbcfba92c50488a01b202ecfdb69b45` | Git |
| `schema_workflow/examples/vector_add/schema/dispatch.md` | `f402d307cae844a5838ff482d842751745d3993ddfb5eb679d84a2dc7d06e246` | — | Git |
| `schema_workflow/examples/vector_add/schema/dispatch.yaml` | — | `84d048bedb2e9bc1fa84a9f1638eed4afd0af01c78bb92c872751609a99f7b3a` | 无 |
| `schema_workflow/examples/vector_add/task.md` | `66849a023eb509b1d6b75af3194a777cf6234fb927786d74bbf6e56441bbec4e` | `7f85be458cf85dd91d3658347e9df87556e12ca058a717e5e03b27c8190e6d8f` | Git |
| `schema_workflow/tools/tests/test_workflow.py` | `7b2828f984e849717b9c0cc12e5163f28d4aa1c808d1e31fe748f35f669610ea` | `d3c6872fbb5213ca25bf1264d4670fdc65920852abbfd1b94bed21aa02b68fe1` | Git |
| `schema_extract/tools/tests/test_artifact_transactions.py` | `0dc85444d32c31b807d79a95a014f7b1178ff617b693365b73cd6d18b20e9ce1` | `f629a1b0e7a621328675cfa328d3dd20980da913e1bcfe26087551e9702df55d` | Git |
| `schema_extract/tools/tests/test_cli_recovery.py` | `f835ba0c6bbd6cff3a44bc300bb1d13da5f76a15bda7a9d28b1757c786ccbe2d` | `7a60eaa7d3745eaae9f8bc34fbb5a8fd50447b377b8981602acc8bef27c4f192` | Git |
| `schema_extract/tools/tests/test_current_returns.py` | `9ebe3f00129ce67e121cb1924f49be13a1c75cad59006460dda7bfa468d6e26c` | `827cf64fa1de47576bd5019b715caf7ddcf7de4fcd335300a6d2455c7225e9a9` | Git |
| `schema_extract/tools/tests/test_issue_evidence.py` | `aff65e4d31f5c6f7bb12987035af2540496ac3e4d9dc2e4340665125f63a5fc9` | `11138e32a7ef655caa6caeb59bc5bc45de2bb2e0a2e65f2c16398e4644447cb1` | Git |
| `schema_extract/tools/tests/test_maintenance_receipts.py` | `8742384f6ea9ae448cb64e260f157d8604d3c5b068942df34814774becc9837d` | `f3064b193c2979b78725d12a0adbb1d7c174b0456c8c45d989974c15789696f4` | Git |
| `schema_extract/tools/tests/test_proposals.py` | `21241f20941defe6facbc74e9218d9c94a856280d9e5d55b6ef04c6d7de1a3ea` | `02a2c29babed48eecc8afd974ceb2fcfbcf3b047b66ae389f745a5ec79f5364d` | Git |
| `schema_extract/tools/tests/test_stage_flow.py` | `f83220eaec10cb441d2df97185afb5bab29db5dc710569ac3a441610b6c078bc` | `bd85f9bc96c363de457f4d3707e8dbaa1d1e23de2e7dea1f3ffc1c79b1b0f2c9` | Git |
| `schema_extract/tools/tests/test_standalone.py` | `759ed9f71e9ec4509ccac71b9a7acc943bcfef5d54115e483c066b671a858ab0` | `3d26220d0a19f1b6790d8a3917581c1e0fda957d7cb27afacf8783cffdb30088` | Git |

### 离线复算

在含本次清理字节的仓库根运行。仅在空临时目录重建 19 个旧绑定：4 个读固定 Git `ef24b7f7b793cc5954e1bc14d65620f6ee82119d`，1 个取移动后的同字节 fixture，14 个从清理后字节正向应用[逆向补丁](cleanup_to_r5.patch)（不加 `-R`）。已在只装入清理后文件的临时仓库核验全部 34 条路径；383 个装配路径和扩展后的 733 个工作树路径均复现原 final 的集合摘要，无需旧工作树备份。

```python
from hashlib import sha256
from pathlib import Path
from subprocess import check_output, run
from tempfile import TemporaryDirectory
import json
import re

def digest(data):
    return sha256(data).hexdigest()

def file_sha(path):
    return digest(path.read_bytes()) if path.exists() else '—'

base = Path('schema_discussion/dispatch_format_20261203')
final = base / 'manual_migration/acceptance/final_manifest.json'
patch = (base / 'cleanup_to_r5.patch').resolve()
assert file_sha(final) == 'a31625761a29940b83a79578fde45639589d22eb0aa6a10376e9727db55e5a88'
assert file_sha(patch) == '8596120de2b020d476bf15a2f264cd0ed607c0d5f7c38c671882281e8c250173'
record = json.loads(final.read_bytes())
assembly = {name: sha for part in record['assembly_files']['partitions'] for name, sha in part['files'].items()}
union = {ref.split(':', 1)[1]: sha for part in record['fixed_git']['partitions'] if 'matches_worktree' in part['sets'] for ref, sha in part['files'].items()} | assembly
rows = re.findall(r'^\| `([^`]+)` \| `?([0-9a-f]{64}|—)`? \| `?([0-9a-f]{64}|—)`? \| (Git|移动|补丁|无) \|$', (base / 'cleanup.md').read_text(encoding='utf-8'), re.M)
assert len(rows) == len({name for name, *_ in rows}) == 34
changed = {name for name, *_ in rows if name in union}
assert len(changed) == 19 and changed == {name for name, sha in union.items() if file_sha(Path(name)) != sha}
with TemporaryDirectory() as directory:
    tree = Path(directory)
    for name, before, after, source in rows:
        path = Path(name)
        assert file_sha(path) == after and before != after, name
        if name in changed:
            assert union[name] == before, name
        if source == '无':
            assert before == '—'
            continue
        if source == 'Git':
            data = check_output(['git', 'cat-file', 'blob', record['history']['commit'] + ':' + name])
        elif source == '移动':
            data = Path('schema_template/tools/tests/fixtures/legacy/index.md').read_bytes()
        else:
            data = path.read_bytes()
        if source != '补丁':
            assert digest(data) == before, name
        if name in changed:
            target = tree / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    run(['git', 'apply', '--unidiff-zero', str(patch)], cwd=tree, check=True)
    for label, expected in [('assembly_files', assembly), ('worktree_union', union)]:
        actual = {name: file_sha(tree / name if name in changed else Path(name)) for name in expected}
        assert actual == expected, label
        packed = json.dumps(actual, sort_keys=True, separators=(',', ':')).encode()
        assert {'count': len(actual), 'sha256': digest(packed)} == record['inventory'][label]
        print(label, len(actual), digest(packed))
```
