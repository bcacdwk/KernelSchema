# A / R2：fa4_decode 事实复核

作者：本轮主代理，未委派。人工自审与离线检查不代替独立验收；独立验收待绑定。

当前入口：[fa4_decode](../../../../schema_template/examples/fa4_decode/dispatch.yaml)。4 份 plan、4 条旧变体一一保留；所有 plan raw/Version 与 PNG 原字节不变。

历史来源：`ef24b7f7b793cc5954e1bc14d65620f6ee82119d:schema_template/examples/fa4_decode/dispatch.md`，SHA256 `d51d7ee33863cee08cb31aaa51248774d15c9cd2e774fa6dd1afcea49a402473`。用 `git show <commit>:<path>` 恢复；历史索引不是当前入口。

## 本项复核

四条差额逐条保留。Q1 组合为两组选一；q1_global 的数学区确实继承 root。普通 global 空槽、PageIndex 预取覆写风险及稳态调用限制保留 scope；首次调用探测不得改写 Contract。

## 逐条事实去向

旧标题到当前 variants 同名键一一对应；差额正文保留，条件与依据分开。at 经完整有效文档核对，不以源码行号或名义父设计替代对象。

### split 数与 host 条件

- 去向：`variants[split 数与 host 条件]` 的 `参数` 记录；必要联动在 delta，适用边界在 condition，固定证据在 basis。
- 旧对象语义：[root](../../../../schema_template/examples/fa4_decode/root.yaml)、[q1_global](../../../../schema_template/examples/fa4_decode/q1_global.yaml) 的 `splitcount/worksplit`、`PARTIAL`、partial workspace 与 `COMBINE`；[q4_cluster](../../../../schema_template/examples/fa4_decode/q4_cluster.yaml) 的成员数与 `clusterreceive`。
- 旧条件/依据核对入口：host `_select_policy:78–224`，combine `:495–555`。记 `C=ceil(L/256)`、`mass=B*ceil(Q/2)`、`E=64*P`、`skew=(2*E<B*L)`：`C<=1` 选 direct；Q1 按长序列小批、非 skew 平均长度、skew 长链、`B=9..17` 中长带在 global 与 cluster 间选择；Q4 按 `L<=2048`、`2048<L<24576`、长序列 wave/skew 带选择。各代表 YAML 的 `when` 仅取上述门控的简洁真实子域。

### compact Q4 请求内 split

- 去向：`variants[compact Q4 请求内 split]` 的 `局部` 记录；必要联动在 delta，适用边界在 condition，固定证据在 basis。
- 旧对象语义：[root](../../../../schema_template/examples/fa4_decode/root.yaml) 的 `worksplit/stripe`、`PARTIAL.Decomposition`、`mpartial/lpartial/opartial` 与 `COMBINE.MAIN`。
- 旧条件/依据核对入口：host `:730–747`（Q4 kernel、`L >= 24576`，满足 `S=8, B=10..12` 或 `S=32, B=10..17, P > ceil(L/64)+16*(B-1)`，且 `B < 12` 或 `P < B*ceil(L/64)`）；paged `:1078–1103`；combine `:531–555`。

### Q1 的 cluster 与 direct

- 去向：`variants[Q1 的 cluster 与 direct]` 的 `组合` 记录；必要联动在 delta，适用边界在 condition，固定证据在 basis。
- 旧对象语义：[q1_global](../../../../schema_template/examples/fa4_decode/q1_global.yaml) 的 `SOFTMAXEVEN/SOFTMAXODD`、`maximum`、`p_hi/p_lo`、`exponentialsum`，以及 [q4_cluster](../../../../schema_template/examples/fa4_decode/q4_cluster.yaml) 的 cluster 统计/zero_done/output 或 [q4_direct](../../../../schema_template/examples/fa4_decode/q4_direct.yaml) 的单块 normalization/output。
- 旧条件/依据核对入口：host `_compile_kernel:269–290` 与 `_select_policy` 实际启用这两组搭配（如 cluster 对应 `B=1, L=17845, S=16`，direct 对应 `B=1, L=64, S=1`）；paged `:621–681,1568–1579,1726–1790`。

### 首次调用与 native launcher

- 去向：`variants[首次调用与 native launcher]` 的 `局部` 记录；必要联动在 delta，适用边界在 condition，固定证据在 basis。
- 旧对象语义：[root](../../../../schema_template/examples/fa4_decode/root.yaml)、[q1_global](../../../../schema_template/examples/fa4_decode/q1_global.yaml)、[q4_cluster](../../../../schema_template/examples/fa4_decode/q4_cluster.yaml)、[q4_direct](../../../../schema_template/examples/fa4_decode/q4_direct.yaml) 的提交、out 和 workspace；global 同时包含 `PARTIAL/COMBINE`。
- 旧条件/依据核对入口：host `:474–583,652–843`（分段探测见 `:556–562`）。stream capture 下不建立 native launcher，沿用原 kernel 路径运行；`1e-2` 仅为 launcher 探测阈值，不是 Contract 容差。

## 原范围事实

以下保留固定前像的完整范围事实，供当前 scope/selected_for 追溯；与当前正文及本项消歧说明一起读取。不是另一套任务索引或旧批准延续。

固定来源：`KernelSchema@3d64ad35900a0e6a66d6f93da34108fbceba0daf:kernel_wiki/aka-four-problems-20261019/fa4_decode/aka_solution`（v55）。下文 host 指 `qoder_greenfield_decode_attention/operator.py`，paged 指 `gqa_decode_paged.py`，combine 指 `gqa_decode.py`；不混用 44 题主批次的相近实现。

唯一共享 Contract 保存在 `root.yaml`：`B=1..17`，`Q in {1,4}`，`Q <= L_b <= 131072`，16/1 heads、`D=256`、`page=64`、FP8 E4M3FN 输入与 BF16 原位输出；完整 ABI、`None` 参数和误差判据以 YAML 为准。源码支持但题目未启用的 E5M2、其他页/头/tile、sink、LSE 与 BLASST 不在本目录范围。

四份完整 YAML 均限定已建立 native launcher、相同张量对象/签名/线程与当前设备、非 stream capture 的稳态调用，`root` 不默认覆盖其余 host 分支。源码限制：普通（非 compact）global combine 会读取空 split 未覆写的 `opartial` 槽，跨布局复用 workspace 时不保证旧值有限；PageIndex 下一组预取早于 V-turn 等待，同槽覆写晚于 V 捕获未获证明（见[案例 README](../../../../schema_template/examples/fa4_decode/README.md)）。

## 完整设计事实去向

旧机制与关系细节保留于未改正文；当前 designs 的 summary 只概括机制与保留理由。原表逐项复核如下：

| 设计 | 具体机制与保留理由 | 关系 |
| --- | --- | --- |
| [root](../../../../schema_template/examples/fa4_decode/root.yaml) | Q4、S9、单 softmax WG；独立 CTA 物化 FP32 O/M/L，独立 query-head combine | 阅读入口，保存唯一 Contract |
| [q4_cluster](../../../../schema_template/examples/fa4_decode/q4_cluster.yaml) | Q4、S16；cluster 蝶形 max/sum，zero_done，BF16 contribution reduce-add | 独立完整定义 |
| [q4_direct](../../../../schema_template/examples/fa4_decode/q4_direct.yaml) | Q4、S1；CTA 内归一化并直接输出，保留 N1 空 parity | 独立完整定义 |
| [q1_global](../../../../schema_template/examples/fa4_decode/q1_global.yaml) | Q1、S16；两个 softmax WG 交替 maximum mutex，分别生产 L parity | Math_reshape 整区引用 root，其余本地定义 |

## 固定源码身份

读取源码而未导入或执行模型；以下源码工作树字节已与 META_DATA.Source 固定提交比较。

```json
{
  "kernel_wiki/aka-four-problems-20261019/fa4_decode/aka_solution/qoder_greenfield_decode_attention/__init__.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "1078bbd7409fb572da9aba0fc04d95046ef4a1e24fe26bb1d9c1a6cb0c7b91e2"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_decode/aka_solution/qoder_greenfield_decode_attention/gqa_decode.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "999172d4360eeb12fec0062552e04928ad30b846ac3d5e782dc220c0e98d555f"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_decode/aka_solution/qoder_greenfield_decode_attention/gqa_decode_paged.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "ec930c32758ea4f34e2df9fefa2de90f3ef345dc11fa66948fef74ae016fbe92"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_decode/aka_solution/qoder_greenfield_decode_attention/mask.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "ba4932b443234fdc1a0f5cfd805025adcd9b1c4aa3d805006b2d3188092bfcd5"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_decode/aka_solution/qoder_greenfield_decode_attention/operator.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "248cf0b8552435fb714bbc544b43203647cece357b577600e5e58f4447b2d1c7"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_decode/aka_solution/solution.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "4f9859587e4b3f3736bc77c0555767967ffd83f867069f277dd65a6ef78d65da"
  }
}
```

## 离线检查绑定

实际命令、规则/代码身份、原值及预览测量、CLI原日志及哈希见 [A_R2_checks.json](../A_R2_checks.json) 中本项记录；总计与软提示见 [A_R2_measurements.json](../A_R2_measurements.json)。current 引用本事实文件和最终检查记录的哈希，不包含自身哈希。

未运行 Extract CLI、模型、P1–P6、runner、恢复/发布或 GPU；保留既有采样与调用限制，不建立全域数值或性能保证。
