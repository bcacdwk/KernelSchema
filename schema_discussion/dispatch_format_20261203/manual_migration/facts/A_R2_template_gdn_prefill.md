# A / R2：gdn_prefill 事实复核

作者：本轮主代理，未委派。人工自审与离线检查不代替独立验收；独立验收待绑定。

当前入口：[gdn_prefill](../../../../schema_template/examples/gdn_prefill/dispatch.yaml)。1 份 plan、2 条旧变体一一保留；所有 plan raw/Version 与 PNG 原字节不变。

历史来源：`ef24b7f7b793cc5954e1bc14d65620f6ee82119d:schema_template/examples/gdn_prefill/dispatch.md`，SHA256 `fb9d56b2f742e9adda9b1aef95c0e0cf23139116115c018f5c40e4d67c177d2d`。用 `git show <commit>:<path>` 恢复；历史索引不是当前入口。

## 本项复核

两条差额保留联合 ready、取消 empty-stage 后的四块前瞻/store:o 推进、MMA1 三次同 barrier 通知及防套圈；M128 的 qk 必须在 bmat 写出后归还，不能只改维度。descriptor 在途风险与跨流缺互斥照留。

## 逐条事实去向

旧标题到当前 variants 同名键一一对应；差额正文保留，条件与依据分开。at 经完整有效文档核对，不以源码行号或名义父设计替代对象。

### 单序列输入与通知

- 去向：`variants[单序列输入与通知]` 的 `局部` 记录；必要联动在 delta，适用边界在 condition，固定证据在 basis。
- 旧对象语义：[root](../../../../schema_template/examples/gdn_prefill/root.yaml) 的 `GDN.LOAD`、`GDN.SCALAROUTPUT`、`GDN.RECURRENCE`、`GDN.MMA1` 和 `gatering/betaring`。
- 旧条件/依据核对入口：同源 `gdn_prefill.py:get_gdn_launch_metadata` 与 `gated_delta_net_chunked.py:load_gate_beta_tma_warp/compute_group_0_pair/mma_cg1_chunk/compute_group_1_chunk`。仅当 `B=1` 且 `T%128==0` 时关闭标量尾块 predicate（`T%64==0` 但非 128 倍数时仍含一个全 padding 合成块）。`use_static_scale` 检查 Python `scale == key_dim**-0.5`，与 `input.py` 的 `1/math.sqrt(key_dim)` 差 1 ULP binary64（转 FP32 相同）。zero 与 continuation 模式均加载显式初态。

### Value 行块大小

- 去向：`variants[Value 行块大小]` 的 `参数` 记录；必要联动在 delta，适用边界在 condition，固定证据在 basis。
- 旧对象语义：[root](../../../../schema_template/examples/gdn_prefill/root.yaml) 的 `GDN.Decomposition.Partition.value_dim`、`GDN.Mapping`、`GDN.kring`、`GDN.RECURRENCE`、`GDN.INVERSE`。
- 旧条件/依据核对入口：同源 `gdn_prefill.py:get_gdn_launch_metadata` 与 `gated_delta_net_chunked.py:_setup_attributes/compute_group_0_pair/compute_group_1_chunk`。M128 仅为内部可传参路径，公开 `Model.forward` 固定选用 M64。

## 原范围事实

以下保留固定前像的完整范围事实，供当前 scope/selected_for 追溯；与当前正文及本项消歧说明一起读取。不是另一套任务索引或旧批准延续。

记 `B=batch_count`、`T=total_tokens`。唯一共享 Contract 定义固定 BF16/FP32 的 packed-varlen GDN 核心计算：`B=1..16`，总 `T <= 16384`，每条序列非空。完整 YAML（`root.yaml`）收录 `B > 1` 方案；`B=1` 的同机制局部变化与内部 M128 参数见下文。固定来源为 `KernelSchema@3d64ad35900a0e6a66d6f93da34108fbceba0daf:kernel_wiki/aka-four-problems-20261019/gdn_prefill/aka_solution`，公开入口 `solution.py:Model.forward` 固定选用 M64。

M64 与 M128 区分每 CTA 承担的 value/state 行数，两者的 token chunk 长度均为 64。公开接口要求显式 FP32 初态与终态，不支持 `None` 初态、省略终态、其他 dtype、checkpoint 或 state pool。源码限制：多序列更新 TMA descriptor 相对旧在途读取的顺序保证尚未确立，按设备缓存的 descriptor workspace 无并发或跨流互斥（见 `root.yaml` 的 `GDN.LOAD` 与 `REALIZATION`）。

## 完整设计事实去向

旧机制与关系细节保留于未改正文；当前 designs 的 summary 只概括机制与保留理由。原表逐项复核如下：

| 设计 | 具体机制与保留理由 | 关系 |
| --- | --- | --- |
| [root](../../../../schema_template/examples/gdn_prefill/root.yaml) | 每个持久 CTA 保留一份序列头的 64 行状态；双 MMA issuer 配合成对 inverse、chunk 递推与同 chunk 输出，动态 descriptor 隔离序列尾部 | 阅读入口，保存唯一 Contract |

## 固定源码身份

读取源码而未导入或执行模型；以下源码工作树字节已与 META_DATA.Source 固定提交比较。

```json
{
  "kernel_wiki/aka-four-problems-20261019/gdn_prefill/aka_solution/build_solution.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "32a082f5f9fee4eabdf7154893718af134c89b7452e35b237393e696b97b293f"
  },
  "kernel_wiki/aka-four-problems-20261019/gdn_prefill/aka_solution/gated_delta_net_chunked.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "e5a4dbf4befd15dfbd776aa82064cdf350c2b6ce25d268a8a3245a999a93248f"
  },
  "kernel_wiki/aka-four-problems-20261019/gdn_prefill/aka_solution/gated_delta_net_tile_scheduler.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "fadc66f067f66223b0817ac5f35bd8f7c6ed68e29e44fa27c1e0bc5953cb0feb"
  },
  "kernel_wiki/aka-four-problems-20261019/gdn_prefill/aka_solution/gdn_prefill.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "6e861d61e52de2300035f42e6124e1aa85c45990045c52a7769273c62373f9ab"
  },
  "kernel_wiki/aka-four-problems-20261019/gdn_prefill/aka_solution/solution.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "e216c76d8c434233cba9042be79500438a522da13cc42090281cc138ae427c69"
  }
}
```

## 离线检查绑定

实际命令、规则/代码身份、原值及预览测量、CLI原日志及哈希见 [A_R2_checks.json](../A_R2_checks.json) 中本项记录；总计与软提示见 [A_R2_measurements.json](../A_R2_measurements.json)。current 引用本事实文件和最终检查记录的哈希，不包含自身哈希。

未运行 Extract CLI、模型、P1–P6、runner、恢复/发布或 GPU；保留既有采样与调用限制，不建立全域数值或性能保证。
