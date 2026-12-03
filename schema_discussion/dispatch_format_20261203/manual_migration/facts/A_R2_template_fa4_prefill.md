# A / R2：fa4_prefill 事实复核

作者：本轮主代理，未委派。人工自审与离线检查不代替独立验收；独立验收待绑定。

当前入口：[fa4_prefill](../../../../schema_template/examples/fa4_prefill/dispatch.yaml)。3 份 plan、7 条旧变体一一保留；所有 plan raw/Version 与 PNG 原字节不变。

历史来源：`ef24b7f7b793cc5954e1bc14d65620f6ee82119d:schema_template/examples/fa4_prefill/dispatch.md`，SHA256 `726f8d949b13ee8cbcbf345ea846ffecc5b7949cef5f95697cb2ce29ea8e619d`。用 `git show <commit>:<path>` 恢复；历史索引不是当前入口。

## 本项复核

逐条保留七条差额；多基线是替代主线，组合列明四组实际搭配。CLC 默认关闭且改变 scheduler warp、取消与提前保位、领取及退出，留 scope 为未展开独立方案。packed_persistent 的 Math_reshape 实际 from=root；stream/online 引用按 effective 核对。

## 逐条事实去向

旧标题到当前 variants 同名键一一对应；差额正文保留，条件与依据分开。at 经完整有效文档核对，不以源码行号或名义父设计替代对象。

### 单工作矩形网格

- 去向：`variants[单工作矩形网格]` 的 `局部` 记录；必要联动在 delta，适用边界在 condition，固定证据在 basis。
- 旧对象语义：[root](../../../../schema_template/examples/fa4_prefill/root.yaml) 的 `MAIN.Decomposition`、`MAIN.Schedule`、`requestmap`。
- 旧条件/依据核对入口：kernel `:650–672,1669–1810`。域内例如 `B=1, Q=1024, KV=131072` 在 148 SM 上走 unsplit/static/dual；源码中 `B > 16` 的触发分支不在公开域内。

### Persistent 请求映射

- 去向：`variants[Persistent 请求映射]` 的 `局部` 记录；必要联动在 delta，适用边界在 condition，固定证据在 basis。
- 旧对象语义：[packed_persistent](../../../../schema_template/examples/fa4_prefill/packed_persistent.yaml) 的 `MAIN.Schedule`、`requestmap`、各 role 的 `load:work`。
- 旧条件/依据核对入口：kernel `:1170–1263,1577–1662`（排序实际受 `request_count <= 4` 控制，已保存的 `flatten_varlen_lpt` 属性未参与该分支）。host 默认在 `B > 4` 启用 persistence；`B=1` 另需 `ceil(Q/8) > SM + floor(SM/2)`；`B=2..4` 需至少四波且满足 dominance bound `<= 0.3`、near-pinned 或 tight bound `<= 0.60`（`KV <= 8*Q`）之一，公式见 `interface.py:951–965,1212–1287`。

### K/V 加载分工

- 去向：`variants[K/V 加载分工]` 的 `局部` 记录；必要联动在 delta，适用边界在 condition，固定证据在 basis。
- 旧对象语义：[root](../../../../schema_template/examples/fa4_prefill/root.yaml)、[packed_persistent](../../../../schema_template/examples/fa4_prefill/packed_persistent.yaml) 的 `LOAD_QK/LOAD_V`、`keyring/valuering`、`MMA`；[split_kv](../../../../schema_template/examples/fa4_prefill/split_kv.yaml) 的 `ATTENTION.LOAD/MMA`。
- 旧条件/依据核对入口：默认 `B > 1` 或对齐后 `KV >= 98304` 选 dual，其余选 joint（`interface.py:973–982`，kernel `:1327–1390,1511–1523,2116–2261,2620–2807`）。`split_kv` 切到 dual 时可放宽 `B`，partial 与 combine 交接链不变。

### 共享 rescale

- 去向：`variants[共享 rescale]` 的 `局部` 记录；必要联动在 delta，适用边界在 condition，固定证据在 basis。
- 旧对象语义：[root](../../../../schema_template/examples/fa4_prefill/root.yaml)、[packed_persistent](../../../../schema_template/examples/fa4_prefill/packed_persistent.yaml) 的 `scoreprobability.stats`、`SOFTMAX`、`CORRECTION`。
- 旧条件/依据核对入口：默认仅在 `B=4`、总 `Q=16384` 的 flattened 路径启用（`interface.py:966–972`，kernel `:3523–3587,3644–3651,3694–3759`）。

### Split 数与归并容量

- 去向：`variants[Split 数与归并容量]` 的 `参数` 记录；必要联动在 delta，适用边界在 condition，固定证据在 basis。
- 旧对象语义：[split_kv](../../../../schema_template/examples/fa4_prefill/split_kv.yaml) 的 `ssplit`、`ATTENTION` partition、`partialo/partiallse`、`COMBINE` reduction 和环。
- 旧条件/依据核对入口：`interface.py:_hd256_split_heuristic:562–606` 要求机器未填满、总宽至少 16 个 KV 块且每路至少 2 块，并受 24 MB `partialo` 预算与最多 64 路限制。

### 数值、环与传输细项

- 去向：`variants[数值、环与传输细项]` 的 `局部` 记录；必要联动在 delta，适用边界在 condition，固定证据在 basis。
- 旧对象语义：[root](../../../../schema_template/examples/fa4_prefill/root.yaml)、[packed_persistent](../../../../schema_template/examples/fa4_prefill/packed_persistent.yaml)、[split_kv](../../../../schema_template/examples/fa4_prefill/split_kv.yaml) 的 `stream/online`、KV rings、`SOFTMAX/CORRECTION`、输出 stage。
- 旧条件/依据核对入口：均为源码开发开关；三份完整 YAML 固定采用 native `exp2`、`ldred`、`offset=tau=4`、四槽 KV、条件 correction、合并写出与提前释放、`page=64` TMA。

### 已有决定的组合

- 去向：`variants[已有决定的组合]` 的 `组合` 记录；必要联动在 delta，适用边界在 condition，固定证据在 basis。
- 旧对象语义：[root](../../../../schema_template/examples/fa4_prefill/root.yaml)、[packed_persistent](../../../../schema_template/examples/fa4_prefill/packed_persistent.yaml)、[split_kv](../../../../schema_template/examples/fa4_prefill/split_kv.yaml) 及以上对应对象。
- 旧条件/依据核对入口：遵循上述各条 host 门控与接口约束。

## 原范围事实

以下保留固定前像的完整范围事实，供当前 scope/selected_for 追溯；与当前正文及本项消歧说明一起读取。不是另一套任务索引或旧批准延续。

固定来源：`KernelSchema@3d64ad35900a0e6a66d6f93da34108fbceba0daf:kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution`（v37 延续实现，v43 包标签；下文文件名相对 `flash_attn/cute/`，kernel 指 `sm100_hd256_2cta_fmha_forward.py`），目标设备为 L20D/SM103（148 SM）。共享 Contract 在 `root.yaml`：FP8 E4M3FN Q/K/V、16/1 heads、`head_dim=256`、`page=64`、右对齐 causal、BF16 原位输出，公开域 `B=1..16`、总 `Q <= 16384`、`KV <= 131072`。任务入口 `solution.py` 直接调用 `_flash_attn_fwd`（不经过 `flash_attn_varlen_func` 的 `_hd256_fastpath`）；各节点不设隐式优先级。

源码限制：空 split 仅写 `-inf` LSE、不写 `partialo`，`COMBINE` 可预取未写槽但仅累加正权重项；native fast `exp2/log/division` 无独立误差界。默认关闭的 CLC（`persist_mode=4`）引入专用 scheduler warp 与待启动 cluster 取消/提前保位，改变主领取与退出协议，本目录未展开其完整设计；unpacked GQA、非 `page=64` 与未打包的 v53 不在范围内。

## 完整设计事实去向

旧机制与关系细节保留于未改正文；当前 designs 的 summary 只概括机制与保留理由。原表逐项复核如下：

| 设计 | 具体机制与保留理由 | 关系 |
| --- | --- | --- |
| [root](../../../../schema_template/examples/fa4_prefill/root.yaml) | Compact static，按请求 KV 长度降序映射，每 CTA pair 一份 query 工作；双 K/V producer，直接 BF16 输出 | 阅读入口，保存唯一 Contract |
| [packed_persistent](../../../../schema_template/examples/fa4_prefill/packed_persistent.yaml) | Compact stride；请求表只建一次，四步二分；环跨工作连续，下一 Q 可与旧输出重叠 | Math_reshape 整区引用 root，其余本地定义 |
| [split_kv](../../../../schema_template/examples/fa4_prefill/split_kv.yaml) | 固定五路 KV（`ssplit=5, smax=32`）、joint load、FP32 partial O/LSE、独立 combine；空 split 只写 LSE | 独立完整定义 |

## 固定源码身份

读取源码而未导入或执行模型；以下源码工作树字节已与 META_DATA.Source 固定提交比较。

```json
{
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/flash_attn/__init__.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "7bb5d32aa568af62fd3598b91d9370e315111675e759ea15ecb3294047772abe"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/flash_attn/cute/__init__.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "50713012c3a5e8045f368672342aea6eeeb3b3ce0968cb5639b1f158b9499487"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/flash_attn/cute/ampere_helpers.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "cadac170a7da379e27c36d044360480d710cfa88d082dad2b9decd58e4847111"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/flash_attn/cute/barrier.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "767af807aa7521b8d15ee6c9534f4745a7ad2224b0da2b816cc49ccb9ea6c119"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/flash_attn/cute/bench_utils.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "5bd0302c4cd4cd2c3b7e8b1d01eb49d546475d06897678f5543ea2e0172aae84"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/flash_attn/cute/benchmark.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "43bb07eb55d46a402abab8c50984eb39d4cf8f19a11ad79cd0291919614a9101"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/flash_attn/cute/benchmark_flash_attention_fp8.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "7677c981bc5c9f997f8e1a82eacb2e4498ba55a6c6acccdb96196ec2c24ae193"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/flash_attn/cute/blackwell_helpers.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "134679d00bdc93a10b69611269782911812bc0c19f0d30eb472e1d21dd3dc423"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/flash_attn/cute/block_info.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "9f140eaa9e528dc1c35e25da1de2cc43dbc20747d5187f8c1fc2c60c8644fba8"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/flash_attn/cute/block_sparse_utils.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "a353493df5110929c7027f53160eeced2b1a9449c3958a038463cbd375e0f522"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/flash_attn/cute/block_sparsity.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "9331cb2abd4be4da87a74c0839b665d5f914ac6f51cb97491e97b26199668ac9"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/flash_attn/cute/cache_utils.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "ded91c4f65ea434386eacf200cbcc9f1c604ad8b9b7dcbbe80e3264d794c00df"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/flash_attn/cute/compute_block_sparsity.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "88a668f6a418f4bae08c810426d0fd6a43834f7c7cf8653599a62f5c46a4e92c"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/flash_attn/cute/copy_utils.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "0f563eeeb6654602d1541f7202b7b88386c4dbdbd24ad6b0825834d65e508c09"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/flash_attn/cute/cute_dsl_ptxas.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "21f0674c9f5a99d7c339092e49d5822d387b0a4673888becff1ac073cb5ac619"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/flash_attn/cute/cute_dsl_utils.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "a1586f6bb88bb6b815108059ee07219eb406a90eb86e7b71391c0a489ee6c2a7"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/flash_attn/cute/fa_logging.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "bc71edfa4b1cb7af64b78def09e790ff4c6fe64ab4fcf8e3d9699f44e8d3c0a0"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/flash_attn/cute/fast_math.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "7e5f822bf4d0ba36967558f3ae9a1408b410cb726c31222cd61703569d1be738"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/flash_attn/cute/flash_bwd.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "6557ddf254ade74776b478fb434c8ad99a479f8d6fac1a075ac6b0c5b717216f"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/flash_attn/cute/flash_bwd_mla_dk_sm100.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "e58d8901301594bdf6cd0d7558a34f3f4d7bccb4d567dbe8df143be64e9ccf5f"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/flash_attn/cute/flash_bwd_mla_dq_dqv_sm100.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "84546f26b52ce6cd2887e12711dc26f777ab35d0b9451cf3a7629e6c5c8c358e"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/flash_attn/cute/flash_bwd_mla_sm100.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "bea2f0dcddfff7f247a902e50629d44c07f2c461fcc2f16b50ee0a10ac13d8ba"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/flash_attn/cute/flash_bwd_postprocess.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "24cfdce0d51bf438671cc56b6989529d56c05de38551d5be27e8512349e03123"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/flash_attn/cute/flash_bwd_preprocess.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "792c69e1abfe31a842be23747e2fcfd36750bc4816cb40b58e398a1fef0f4346"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/flash_attn/cute/flash_bwd_sm100.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "19fbab30e06fdd44d9203f295fd346b512e3011ac156c6672da6a9dd607c6162"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/flash_attn/cute/flash_bwd_sm120.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "ad2d802c97dbf654fd03724bcfa91702b18acec8518e5dd4a33f137ba238bf7d"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/flash_attn/cute/flash_bwd_sm90.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "c463e6df71c86af96d8e3d417c53c33926138b65d19b1c9bcf62bcc7d4199c87"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/flash_attn/cute/flash_fwd.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "7c50c12e46209270f47a2f687ea00788eb58026c9d13324fbe4382cf6426029d"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/flash_attn/cute/flash_fwd_combine.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "9b90f83bf404dcb864a757b4ae303542fb4f4e2f138181e0d6ea62e7a1f6735c"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/flash_attn/cute/flash_fwd_mla_sm100.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "dfe4838b5789f78a7d5d182f3cf258ad2865d542b01216480737cd6670fba78d"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/flash_attn/cute/flash_fwd_sm100.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "b49d2c16f8c7664b50f759d5fcc39e8e5b8c1c43fff60c22dd9900c27bac2c4f"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/flash_attn/cute/flash_fwd_sm120.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "abd017add69914e46f0fcfc017ad51c3d07d79fd87d15f969036ddd82bcc7da2"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/flash_attn/cute/flash_fwd_sm90.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "6bc1abcb9e8d99f818308c9f33a82d1e60bf8854a9a4a2c6b57a17b37c9205f7"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/flash_attn/cute/interface.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "ea4f355699c8aea4cc8a893ed1679c3b8b880d3ca298117d637a016a08e4540d"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/flash_attn/cute/mask.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "0d4118320bdec89cd807e30109ab8d3fa9e5427898fd9fb168a345769b0ec4d5"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/flash_attn/cute/mma_sm100_desc.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "ac6ec28b2f1a4b797c391a7807b88f83b430452d418262c3dfa7b0f3516e39f9"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/flash_attn/cute/named_barrier.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "1f80f96b690a2888ee1301d377665db6e9dd74b402f80eaa867d38f7294d813b"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/flash_attn/cute/pack_gqa.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "82ad3a7c44ab4d7b0cffc248aebfedeeadacade8ae2eabb231fddf343e8755cd"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/flash_attn/cute/paged_kv.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "4a06dd2f0159b7aaa0c8e9168d559dcde842aa5633873770796113bd65534d3e"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/flash_attn/cute/pipeline.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "849bce91c72be0a5c7458979e10c8290f45e05253a83600e30fb9540c61ed56a"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/flash_attn/cute/seqlen_info.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "640d2433702635d68d4f0b94e9fa2d6b81da48b7f62056270b1b1fd480c72f30"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/flash_attn/cute/sm100_hd256_2cta_fmha_backward.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "08d65e70c90fcd1927337a2dce42962c9759f66152255135c43073b02df7d07a"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/flash_attn/cute/sm100_hd256_2cta_fmha_backward_dkdvkernel.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "12e35f40100fc5104e9f0df5879b7925640711bf09d670e05eb7843bcb56257a"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/flash_attn/cute/sm100_hd256_2cta_fmha_backward_dqkernel.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "e25aafd560a4990472eb6856cce4efb2e57aa8c8e0863c989a3fd5b32136fe7c"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/flash_attn/cute/sm100_hd256_2cta_fmha_forward.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "64d9715dd199f4c843533f365b5a702305805702900f40bf541035fa64d885f1"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/flash_attn/cute/sm90_config_search.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "bd0ed6094e9fc48de587098f9b05bccbdd5f450b70d3500759a48b5d436cff9c"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/flash_attn/cute/softmax.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "827540f2a2bc1eb9c85a2216fde6e53d39a57df9514aca520de98591fe263233"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/flash_attn/cute/testing.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "a225f5c8925991547beeb9fdb708ec63650d051a4fb3496ae7b1002c3f01057f"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/flash_attn/cute/tile_scheduler.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "8560e961ebccb0e9b9474113784df888202df1666ee527c05dc5cdcdf1871eee"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/flash_attn/cute/topk_gather_kv.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "5897ca804286568310d8bfec219355cacc73b907a805fdbce69a31adbf481460"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/flash_attn/cute/utils.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "70d1e3f089f308047d7ca8abb3612bb0815fb4126960611a15be8e86fd7d38d9"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/quack/__init__.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "afd9df215054df8a7382510b942ca3f106b01a38054ba36b73969dfc475ace2d"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/quack/activation.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "608b0b1e941ab80a241b6aff57d4e86671739020e597724a5382214c2b0af07c"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/quack/compile_utils.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "a89de84ec0e56c089d76b247b443bb2cf615aa7fecfa778d7e2c3efcabdf5d95"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/quack/copy_utils.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "f9981d32bb04dd65517aa69cd4292c57efc17d67bba7e798f265c953dcd74547"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/quack/cute_dsl_utils.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "e23042dfbc2baa0254ff66371c555b8b8eab40191a75edfeca63dc1c8c406109"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/quack/layout_utils.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "3199dc3f55f346183e3d284f6da98f4394eaf14f28b7616d147e6e49ec896194"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/quack/rounding.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "8c8e9f3ffa828d2321f6cf0fb633c361f4cfb36d340b7c71f732a5975865a1d5"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/quack/sm90_utils.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "41a2d9dcc2e5a7d74a383f95c1d8719aa12cb4f76af0254668dc1f7dbc2ca4dc"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/quack/utils.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "fc5b08b1c8dac663928ff83a7eb87880b801ea2b8867a7b711e18dba729606ec"
  },
  "kernel_wiki/aka-four-problems-20261019/fa4_prefill/aka_solution/solution.py": {
    "commit": "3d64ad35900a0e6a66d6f93da34108fbceba0daf",
    "sha256": "3cc52e747c956df415525bf597ea9dbc4d1a9ccb196500eea465dbaca35abadc"
  }
}
```

## 离线检查绑定

实际命令、规则/代码身份、原值及预览测量、CLI原日志及哈希见 [A_R2_checks.json](../A_R2_checks.json) 中本项记录；总计与软提示见 [A_R2_measurements.json](../A_R2_measurements.json)。current 引用本事实文件和最终检查记录的哈希，不包含自身哈希。

未运行 Extract CLI、模型、P1–P6、runner、恢复/发布或 GPU；保留既有采样与调用限制，不建立全域数值或性能保证。
