# A/R3：fmha_mxfp8_qkv 事实去向（作者自审，待独立验收）

手读旧范围、三设计、十二条变体。旧文：`git show ef24b7f7b793cc5954e1bc14d65620f6ee82119d:schema_wiki/aka-cuda-operators-20261030/operators/fmha/fmha_mxfp8_qkv/dispatch.md`；哈希见 ../baseline.json。源码短名相对 plan META_DATA.Source 的固定 candidate（24d2b3d3ca9d4907c4e7efd9607cf78cfb1a52b2）；plan 不改。

三个 plan 全区本地定义，无 from。完整流水线的 tile、数学与精确 when 留在 plan；索引只定位其机制差异。编译顺序 arch a→arch→auto，compile 缓存 tcg_available，加载二进制而非输入决定能否 tcgen05。准备期固定 scale/causal/window，逐调用 scale_softmax 被忽略；workspace 查询与 forward 同用 plan_geometry，缺失/不足静默回 fused。图第二次同键侧流捕获/调用流重放，键含指针、stride、几何、mask、scale、split/map/workspace；失败直接启动，只缓存结构。域外 scalar、关闭实验宏及 Phase E 死分支不列完整方案。采样不能证明全动态域误差或外部比较公式。

| 旧条目→新同名条目 | 必要联动/防误用 | 详细来源 |
| --- | --- | --- |
| head_dim=256 fused 形式 | KSPLIT2/TMA、跨组max/den、512列/1CTA、bias1、SF_AHEAD/MIDPIPE | fmha_tcg.cuh 的 fused 实例；旧节含 o_tmem[128,384)、scale超前3组/3槽、K/SFB_V3槽 |
| D=128 key-split 流水形式 | ≤1波且gspan<8，cp.async/4槽/第二score、O移位 | fmha_mxfp8_qkv.cu::plan_geometry；旧节含S1[128,256)、O[256,384)、QK提前/PV延后 |
| D=128 group-split 形式 | gspan≥8优先；奇偶整组、den顺序交接与PV退休依赖 | fmha_tcg.cuh GSPLIT；3槽K/2槽V、128线程屏障、mbar_ms/mbar_den，末态交接 |
| K/V cp.async 降级 | 替代root/split；同布局，等待改变，D128 fused关闭DPV | fmha_mxfp8_qkv.cu::encode_tile_map；8槽descriptor缓存，base/stride/extent键，边界src-size0 |
| CTA 派发序 lpt | 0/1/2/3双射；group-split恒0，其他按slots和mask | fmha_mxfp8_qkv.cu fused派发；旧节保留pair-class head rank反转细节 |
| 编译期 tile 与概率开关 | QK64关闭使O回寄存器；P转smem补fence/barrier，GSPLIT禁止 | fmha_tcg.cuh；默认四宏全1，偏置拆乘与运行期bias开关保留 |
| 填充跳过行序 PSK | split专有、死warp跳算但保留同步、D128关闭partial转置 | split plan既有GMAX/SPLIT；旧节精确query-major行公式 |
| 融合 scan 变体 | 撤SCAN/scan_wait，加part_m/off_pm，末split唯一写m_tail，FWGT | fmha_mxfp8_qkv.cu scan分支；优先于两遍，D256/mma禁用 |
| 两遍 scan 与块尺寸 | segmax→scan两启动，跳读不跳写；flat block细分 | fmha_segmax_kernel/fmha_scan_kernel；旧节16组/段、256线程及PDL位置 |
| GMAX 循环、partial 写出与 combine 形态 | 非空≥8组才流水；FP32写出/PSK联动；wide改变加法树 | fmha_tcg.cuh GMAX；旧节gm_nsplit夹取、BF16 partial超容差关闭、narrow128/wide512上限 |
| head_dim=256 split-KV 与三轴相容组合 | 同时组合root/split；GMAX256列/SPLIT512列；无融合scan，combine仍按门 | plan_geometry按1CTA/SM及1.25裕度；D128的scan/PSK/combine三轴相容且仍各自受门控 |
| mma.sync 的 head_dim=256 与 split-KV 组合 | D256 fused容量翻倍；split有已知漏行缺陷，不据采样认证 | fmha_tc_kernel；D256 smem225344B、每线程128个FP32；非arch两种D均gm_grid=qtiles128与qph=64/G不匹配，qtiles128*qph<Sq时bm头尾未写，scan读脏workspace |

全部十二条事实仍可沿同名节恢复；索引 scope 明示已知漏行与代表子域，不能把候选可编译、selector实选和已测混成一个结论。
