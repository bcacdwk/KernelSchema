# A / R2：mla_expanded_fp8 事实复核

作者：本轮主代理，未委派。人工自审与离线检查不代替独立验收；独立验收待绑定。

当前入口：[mla_expanded_fp8](../../../../schema_wiki/aka-cuda-operators-20261030/operators/mla/mla_expanded_fp8/dispatch.yaml)。1 份 plan、4 条旧变体一一保留；所有 plan raw/Version 与 PNG 原字节不变。

历史来源：`ef24b7f7b793cc5954e1bc14d65620f6ee82119d:schema_wiki/aka-cuda-operators-20261030/operators/mla/mla_expanded_fp8/dispatch.md`，SHA256 `35d6ed680f97a90a1928c5ee21e6577a0e86d10f4c8840fd1dc3f470b12de44d`。用 `git show <commit>:<path>` 恢复；历史索引不是当前入口。

## 本项复核

四条逐条保留三门组合与环释放周期联动。MODE1为不可达独立候选；侧流元数据预就绪、前调用完成、禁止并发host/device切换及不可整图捕获均在scope保留；tiny/256缩放/sink/LSE不误拆设计。

## 逐条事实去向

旧标题到当前 variants 同名键一一对应；差额正文保留，条件与依据分开。at 经完整有效文档核对，不以源码行号或名义父设计替代对象。

### K/V 共享内存环深 3

- 去向：`variants[K/V 共享内存环深 3]` 的 `局部` 记录；必要联动在 delta，适用边界在 condition，固定证据在 basis。
- 旧对象语义：[root](../../../../schema_wiki/aka-cuda-operators-20261030/operators/mla/mla_expanded_fp8/root.yaml) 的 `Tile_pipeline::MAIN`（`k_ring/v_ring`、`ISSUER.release:kv_slot`、`LOADER.load:kv_tile` 与 `await:kv_slot`）及 `REALIZATION` 的动态 smem 请求与周期匹配释放 `Forbid` 条目。
- 旧条件/依据核对入口：scatter 门 `min(kv_heads * batch_count, sm_count) * max(kv_len) * 320 * 4 > l2_bytes * 3` 命中时选用（`solution.py:1711–1717,2019–2021`）。

### item 表序改回 head-major

- 去向：`variants[item 表序改回 head-major]` 的 `参数` 记录；必要联动在 delta，适用边界在 condition，固定证据在 basis。
- 旧对象语义：[root](../../../../schema_wiki/aka-cuda-operators-20261030/operators/mla/mla_expanded_fp8/root.yaml) 的 `Work_schedule::MAIN.Schedule.Strategy`（按 `kv_tile_count` 降序稳定 LPT 排序）。
- 旧条件/依据核对入口：degenerate 门（任一 `q_len(b) < 128`）或 scatter 门任一命中即启用（`solution.py:1855–1866`）。

### 静态网格：一 CTA 一 item

- 去向：`variants[静态网格：一 CTA 一 item]` 的 `局部` 记录；必要联动在 delta，适用边界在 condition，固定证据在 basis。
- 旧对象语义：[root](../../../../schema_wiki/aka-cuda-operators-20261030/operators/mla/mla_expanded_fp8/root.yaml) 的 `Work_schedule::MAIN.Schedule.Worker_assignment`（`Refill.atomic_queue`）、`Tile_pipeline::MAIN`（`Role.QUEUE`、`geo_slot`、`LOADER` 跨 item 动作及各角色 `await:queue_end`）与 `REALIZATION` 的队列初态条目。
- 旧条件/依据核对入口：`item_count * 2 <= sm_count * 3` 时选用（`solution.py:2008–2009`）。

### scatter、degenerate 与静态网格的门控组合

- 去向：`variants[scatter、degenerate 与静态网格的门控组合]` 的 `组合` 记录；必要联动在 delta，适用边界在 condition，固定证据在 basis。
- 旧对象语义：[root](../../../../schema_wiki/aka-cuda-operators-20261030/operators/mla/mla_expanded_fp8/root.yaml) 及上述三项变化。
- 旧条件/依据核对入口：三个 launch 谓词的正交组合，不引入新的片上角色或跨核阶段。

## 原范围事实

以下保留固定前像的完整范围事实，供当前 scope/selected_for 追溯；与当前正文及本项消歧说明一起读取。不是另一套任务索引或旧批准延续。

本目录仅含一份完整设计 [root](../../../../schema_wiki/aka-cuda-operators-20261030/operators/mla/mla_expanded_fp8/root.yaml)，保存唯一共享 Contract，三个 Design 区域全部本地定义，无其他 YAML 或整区 `from` 引用。固定来源为 `KernelSchema@24d2b3d3ca9d4907c4e7efd9607cf78cfb1a52b2:kernel_wiki/aka-cuda-operators-20261030/operators/mla/mla_expanded_fp8/candidate/solution.py`。

**入口与运行期门控。** `Model.forward` 恒以模块常量 `_PV_MODE = 0` 启动单个融合模板 `mla_fp8_kernel<0, KVST>`，无跨核归并。工作单元为 `item = (请求 b, 128 行 q_tile, head h)`，共 `item_count = tiles_total * heads`，KV 按 128 键分块（causal 右下对齐）。Host 在每次启动前分别计算三道可相交的门控（`solution.py:1690–1717,1855–1866,2008–2024`）：
- **scatter 门**：`min(kv_heads * batch_count, sm_count) * max(kv_len) * 320 * 4 > l2_bytes * 3` 命中时，同时选择 `KVST = 3`（`<0, 3>`）与跳过 LPT 的 head-major 表序；否则选 `KVST = 4`（`<0, 4>`）。
- **degenerate 门**：任一请求 `q_len(b) < 128` 时关闭 LPT，保留 head-major 表序。
- **网格门**：`item_count * 2 <= sm_count * 3` 时选静态网格（`grid = item_count`，一 CTA 一 item，无队列补领），否则选持久领取网格（`grid = sm_count`）。两种网格共用同一模板族，`KVST` 仍由 scatter 门独立决定。

**内部算法分支与未交付方案。** 单 KV tile 且 `q_len(b) <= 32` 的 tiny 单元走未量化权重 FP32 累加路径，可选 `attention_sinks` 重归一与 log2 空间 LSE 均属 `MODE0` 内部机制；源码概率实际按 $2^8 = 256$ 缩放（`kLog2_448 = 8.0f`，448 仅为 E4M3 上限余量）。**MODE1**（`_PV_MODE = 1`：独立 `v16_prep_kernel` 将 V 转为跨核 workspace FP16、FP16 概率、锁死 `KVST = 3`）是源码中存在但从冻结入口不可达的独立研究方案，未交付完整 schema。非冻结 4D/自建输出分支、域内恒关闭的左窗（`window_left = -1`）及死代码不构成设计。

**必需调用限制。**
- **侧流元数据就绪**：每次 `forward` 在非阻塞侧流异步 DtoH 拷贝 `seq_lens`、`cum_seq_lens_q`、`cum_seq_lens_kv` 并同步侧流以构建上传 `ItemGeo` 表；侧流对调用者主流无输入等待事件，三个元数据张量在侧流拷贝发出前必须已就绪（`root.yaml:644–645`）。
- **跨调用隔离**：静态 pinned 缓冲、设备 `ItemGeo` 表、队列字、事件及首次查询缓存的 `sm_count/l2_bytes` 跨调用共享；复用前前次调用必须已完成（仅在同一主流排队不能阻止侧流覆盖在读设备表），且无并发 host entry 或设备切换（`root.yaml:647–648`）。
- **不可整图捕获**：每次调用均执行 host 几何解析与侧流同步，不能对整次调用做 CUDA Graph 捕获。既有样本不证明完整动态域误差上界。

## 完整设计事实去向

旧机制与关系细节保留于未改正文；当前 designs 的 summary 只概括机制与保留理由。原表逐项复核如下：

| 设计 | 具体机制与保留理由 | 关系 |
| --- | --- | --- |
| [root](../../../../schema_wiki/aka-cuda-operators-20261030/operators/mla/mla_expanded_fp8/root.yaml) | `MODE0`（`mla_fp8_kernel<0, 4>`）持久领取方案，`sm_count` 个 384 线程（12 warp）CTA。Host 构建按 `kv_tile_count` 降序稳定 LPT 排序的 `ItemGeo` 表，CTA 先执行预分配首项再经 `Refill.atomic_queue` 原子补领（末次领取自复位队列字为 0），`LOADER` 跨 item 预取下一 `q_tile`；QK 分 `[0,128)` SW128 与 `[128,192)` SW64 两段共 6 个 `k32` 步覆盖 192 通道，3 槽 TMEM `score_prob` 环与 128 列 `o_slot` 占满 512 列，概率按 256 缩放量化为 E4M3 写回同槽供 4 步 FP8 PV 消费，`CORRECTION` 重标定 `o_run`；epilogue（含 tiny 未量化 FP32 分支）归一化、折入可选 sink 后原位写 BF16 `out` 与可选 log2 `lse`。 | 阅读入口，保存唯一 Contract，三区本地定义；`when` 要求 `item_count * 2 > sm_count * 3`、非 scatter、各 `q_len(b) >= 128`、正 `sm_count/l2_bytes` 及上述调用隔离条件。 |

## 固定源码身份

报告与 shape 文件的固定提交/SHA256 另见 [A_R2_evidence.json](../A_R2_evidence.json)；保持侧流/跨调用前提与动态域未证明的限制。

读取源码而未导入或执行模型；以下源码工作树字节已与 META_DATA.Source 固定提交比较。

```json
{
  "kernel_wiki/aka-cuda-operators-20261030/operators/mla/mla_expanded_fp8/candidate/solution.py": {
    "commit": "24d2b3d3ca9d4907c4e7efd9607cf78cfb1a52b2",
    "sha256": "78cb2427001cd23d296e907f40f28c9743ba46471eb17ee80a38d584bf45dff8"
  }
}
```

## 离线检查绑定

实际命令、规则/代码身份、原值及预览测量、CLI原日志及哈希见 [A_R2_checks.json](../A_R2_checks.json) 中本项记录；总计与软提示见 [A_R2_measurements.json](../A_R2_measurements.json)。current 引用本事实文件和最终检查记录的哈希，不包含自身哈希。

未运行 Extract CLI、模型、P1–P6、runner、恢复/发布或 GPU；保留既有采样与调用限制，不建立全域数值或性能保证。
