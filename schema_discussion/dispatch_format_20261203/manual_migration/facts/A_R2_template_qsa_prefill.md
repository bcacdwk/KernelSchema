# A / R2：qsa_prefill 事实复核

作者：本轮主代理，未委派。人工自审与离线检查不代替独立验收；独立验收待绑定。

当前入口：[qsa_prefill](../../../../schema_template/examples/qsa_prefill/dispatch.yaml)。1 份 plan、1 条旧变体一一保留；所有 plan raw/Version 与 PNG 原字节不变。

历史来源：`ef24b7f7b793cc5954e1bc14d65620f6ee82119d:schema_template/examples/qsa_prefill/dispatch.md`，SHA256 `b1cc63657556e1ff3a3e97d92e003332b4c60fb67bf5f9c41a7db04853ca7efc`。用 `git show <commit>:<path>` 恢复；历史索引不是当前入口。

## 本项复核

一条差额保留 S/P 三槽到两槽、ahead=1、y列前移；KV双槽和ticket不变。构造器可用不等于host实选或已测，串行eager、空union与初始终止票、跨流和Graph限制保留。

## 逐条事实去向

旧标题到当前 variants 同名键一一对应；差额正文保留，条件与依据分开。at 经完整有效文档核对，不以源码行号或名义父设计替代对象。

### 两槽分数环

- 去向：`variants[两槽分数环]` 的 `局部` 记录；必要联动在 delta，适用边界在 condition，固定证据在 basis。
- 旧对象语义：[root](../../../../schema_template/examples/qsa_prefill/root.yaml) 的 `ATTENTION.MMA` 与 `accumulator`。
- 旧条件/依据核对入口：`QSAForward._mma_role` 在 `s_stages == 2` 时切换 `ahead=1`；当前 host 固定实例化默认三槽（`s_stages=3`），无运行时分流。来源：`KernelSchema@3d64ad35900a0e6a66d6f93da34108fbceba0daf:kernel_wiki/aka-four-problems-20261019/qsa_prefill/aka_solution/qwen38_core_qsa_cutedsl/qsa_kernel.py`。

## 原范围事实

以下保留固定前像的完整范围事实，供当前 scope/selected_for 追溯；与当前正文及本项消歧说明一起读取。不是另一套任务索引或旧批准延续。

收录固定 BF16 FIT v3（`fc30f74`）的行块预处理与持久主 kernel，限定单一当前 stream 上的串行 eager 调用。共享 Contract 取自 step-15 的两个 CP rank 拟合选择规律；空 union 不在输入有效域内，但动态取票仍可能使部分已启动 CTA 领到初始终止票而无实际工作。缓存 workspace 不提供跨 stream 隔离，CUDA Graph 捕获重放不推进 host ticket `base`。

## 完整设计事实去向

旧机制与关系细节保留于未改正文；当前 designs 的 summary 只概括机制与保留理由。原表逐项复核如下：

| 设计 | 具体机制与保留理由 | 关系 |
| --- | --- | --- |
| [root](../../../../schema_template/examples/qsa_prefill/root.yaml) | 行块 hash union、双列半 softmax、TMEM S/P 别名、ticket 动态分配及跨工作 KV/Q 流水；保留完整输入到输出与缓存生命周期 | 阅读入口，保存唯一 Contract |

## 固定源码身份

读取源码而未导入或执行模型；以下源码工作树字节已与 META_DATA.Source 固定提交比较。

```json
{
  "kernel_wiki/aka-four-problems-20261019/qsa_prefill/aka_solution/qwen38_core_qsa_cutedsl/__init__.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "1078bbd7409fb572da9aba0fc04d95046ef4a1e24fe26bb1d9c1a6cb0c7b91e2"
  },
  "kernel_wiki/aka-four-problems-20261019/qsa_prefill/aka_solution/qwen38_core_qsa_cutedsl/operator.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "7974691ae47738ed6d572a0f9d998d6f5d75e9100e17cb76bbbe970172246073"
  },
  "kernel_wiki/aka-four-problems-20261019/qsa_prefill/aka_solution/qwen38_core_qsa_cutedsl/qsa_kernel.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "f5232531709cea8de34e90a0aa578e8e3d580feddf31ab20cdab63361de80b8c"
  },
  "kernel_wiki/aka-four-problems-20261019/qsa_prefill/aka_solution/qwen38_core_qsa_cutedsl/qsa_preprocess.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "7dc7f3f54d19a37fb99068d95b9017885fefaede9ab01406badf65f1c2acd66a"
  },
  "kernel_wiki/aka-four-problems-20261019/qsa_prefill/aka_solution/solution.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "cc2235ba38eda1a1ca8f74d681e6f7bf28b910fc666fea1a705f100e94c93f66"
  }
}
```

## 离线检查绑定

实际命令、规则/代码身份、原值及预览测量、CLI原日志及哈希见 [A_R2_checks.json](../A_R2_checks.json) 中本项记录；总计与软提示见 [A_R2_measurements.json](../A_R2_measurements.json)。current 引用本事实文件和最终检查记录的哈希，不包含自身哈希。

未运行 Extract CLI、模型、P1–P6、runner、恢复/发布或 GPU；保留既有采样与调用限制，不建立全域数值或性能保证。
