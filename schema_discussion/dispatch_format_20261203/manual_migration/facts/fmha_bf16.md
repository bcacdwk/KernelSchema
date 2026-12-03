# A/R3：fmha_bf16 事实去向（作者自审，待独立验收）

手读旧 dispatch.md 的范围、四设计和八条变体后迁移。历史正文可用 `git show ef24b7f7b793cc5954e1bc14d65620f6ee82119d:schema_wiki/aka-cuda-operators-20261030/operators/fmha/fmha_bf16/dispatch.md` 逐字恢复；哈希见 ../baseline.json。源码短名均相对四份 plan 的 META_DATA.Source 同一固定 candidate 目录（484902855fe7be82a74fe7c394503d1d7d222dbb）。plan 的 raw/Version 不变。

旧范围中的共享数学、M-packing、base-2 softmax/sinks、三种输出形成与角色/存储清单由各完整 plan 承载。索引不再复制这些段落。以下旧索引独有事实保留在这里，scope 只提示边界：

- solution.py::Model.forward 快路径要求 out、HND，七个扩展参数为 None；其余由 _forward_slow 抛错，无回退计算。dtype、连续 int32 索引、末轴单位步长、2 的幂 page_size、heads%kv_heads、out/lse 形状及 return_lse 均校验。
- Model._plan 只读 shape/标志且缓存，不读设备张量；tiles_ub 带 batch_count slack，map_tile 重算真实 tile 后丢弃空 tile。workspace_buffer 不用，_ws/_cnt 自持；batch_size/enable_pdl 惰性，cum_seq_lens_kv 仅身份 pin。
- tc 库要求 capability≥10.0；构建/初始化/ABI 失败转 mma.sync（m_tile64 prefill 尚未交付）。ext slot 打包参数及函数指针；跨库 combine 注册 _c_in_c 使一次 host 调用发两次 kernel；图默认关闭，tier 缓存按对象与指针双检，只缓存启动结构。
- 未展开：main8 在无 tensormap 或实验 knob 下可达；MC2/DH2_MC2 与 TC2 默认关闭且需登记 cluster；DTA 默认关闭且源码报告变慢；NH4 被 bit29 抢先；TLSEL 被 NH1/CSPLIT 抢先；tail-split 关闭；QKFIRST/QKEARLY、wave dephase、PGDEEP/E2E、PACK2_RMAX、DEC_*、chunk_target、TILES_EST、WS_WSYNC 等关闭实验及其源码否决结论仍见固定旧文「已研究但未完整展开的独立方案」。默认开启的流水线宏是 plan 内部决定，不另列变体。
- 固定十例已人工对过内核名/grid，不是全域枚举；测量机器 148 SM，不可填入占位 Hardware_specification。tensormap 编码失败是否实发无样本；若 main8 成为实际需求须补完整设计。

| 旧条目 | 新索引差额与必要条件 | 详细事实落点 |
| --- | --- | --- |
| DH2 双 M 半区 | 同名；双半区、线程/TMEM/驻留、窗口排除 | fmha_tc.cu::fmha_tc_main8ws、fmha_tc_run；旧同名节保留 133760B、grid 和 c1/c7 比率。窗口 sweep 的 1–2 bf16 ulp 与 6.4% lse ulp 漂移不能升格逐位保证 |
| grid 映射与 tile 序 | 同名；交换/折叠仅 tc，域内不触发 | fmha_tc.cu::grid_pos；旧推导 total_m≤262144，三种 m_tile 的 tiles_ub 上界 2080/1056/16416，mma 无反转；causal 反转与非 causal 回退的 A/B 仅源码转述 |
| tile 几何与占用参数 | 同名；TMEM/smem/驻留及 d64 NT 门 | fmha_tc_smem/fmha_tc_init/fmha_tc_run；旧同名节完整容量公式及十例实例表；decode STAGES=4/3/3、d256 8 warp/NDV2 在 mma_sync_decode plan |
| decode 的内核内 fused 归并 | 同名；fence→计数→获胜归并→清零 | fmha_kernel.cu::combine_tile；_cnt 只在新建/扩容/换设备时 zeros，至少4096槽。restore 不覆盖；中断留下脏计数会提前归并或永不写输出。FUSE 独立模板避免非fuse寄存器溢出 |
| 不切分时的直接写回 | 同名；替代两个 split 基线，host splits_ub 判定 | 各 plan 的 epilogue/数学；移除 partial/Handoff/PDL/_ws。设备 active=1 但 host>1 仍写 partial，只有关闭的 tail-split 例外 |
| split 策略取值 | 同名；保留两种 floor 及空 channel slice | solution.py::Model._plan；固定旧同名节完整 want/caps/wavefill/combine_z 公式，MAXI=4 而非注释8。十例 split/grid 可复算，tc floor 生效分支无样本；decode 用例2保留1280 |
| KV 搬运方式互换 | 同名；只修改 mma decode 搬运及等待证明 | fmha_kernel.cu::fmha_main；两组/每stage commit（空也闭），wait深度2，同布局；短KV门与b5计时仅源码转述，四个固定decode均TMA |
| 非 specialized prefill 加 split-KV | 同名；两个完整基线同时组合 | _plan/fmha_tc_run；旧见证 B1/q512/kv8192/h8/kvh2/d64/causal 推出 splits9、chunk881，十例未覆盖，不能记已测 |

四设计的 selected_for 只保留实际 selector 定位；可达见证与实测区别不改变任何 when。此记录与固定旧文共同保全细节，不重写旧证据。
