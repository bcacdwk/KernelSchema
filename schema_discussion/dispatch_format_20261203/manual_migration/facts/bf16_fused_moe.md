# A/R3：bf16_fused_moe 事实去向（作者自审，待独立验收）

手读旧范围、唯一完整设计、三参数记录。历史：`git show ef24b7f7b793cc5954e1bc14d65620f6ee82119d:schema_wiki/aka-cuda-operators-20261030/operators/moe/bf16_fused_moe/dispatch.md`；哈希见../baseline.json。短源码名相对 root META_DATA.Source 的 candidate（484902855fe7be82a74fe7c394503d1d7d222dbb）。root raw/Version不改。

单rank、swiglu、shared/stats None、fast_math False及几何域留在Contract。Model.forward转发17参数，launch校验/None clamp转inf后按arch_major10选唯一kernel模板，其余拒绝。22个NTTP查9特化，miss由resolver同模板JIT，浮点按IEEE位编码；TMA descriptor线程本地缓存。grid=SM数−2（偶数，预编译146）、512线程、cluster2、独占SM/TMEM、堆零初态与清理恢复在root；单次非cooperative launch、host不启PDL，kernel钩子惰性。

域外能力不扩张本任务：多rank NVLink map、shared专家多任务段、situ仅尺寸API接受而forward拒绝、fast_math快速指数/倒数、stats更新、debug整堆memset。完整固定细节在旧范围同名列表，索引只提示排除。九个特化均同模板，结构性唯一方案的依据为kernel.cuh唯一global、solution.py唯一tag、launch.cu唯一arch分支。root身份config_5（c1920/H2048/I768/E128/block_m128），冻结例6/shape_cases经expected96、covered≈105.8实到并采样通过。

| 旧条目 | 新索引必要联动 | 固定细节去向 |
| --- | --- | --- |
| token 分块 block_m 与联动 | block/store/stages、UMMA/TMEM、ring/lap一起变化；8/96不由启发式选择 | dispatch.cuh::get_mega_moe_config；旧同名节保留store8/16/32/40、TMEM幂二对齐、full/empty目标、候选全集1920对齐。冻结例覆盖16/32/64/128/192；240仅推导+resolver，无冻结例：covered∈(192,240]∪(384,480]，域内上限≈534.6排除第三段，E256仅首段 |
| 模型几何与堆容量 H/I/E/c | FC1/2 cluster与kb、mask位宽、pull/combine、ring及调度计数联动 | dispatch.cuh与kernel_helpers.cuh；旧节列四几何、c=1920*ceil(T/1920)，H7168 pull3584/4块、combine2块；mask≤64。E256每lane8专家，清理步长仍SM−1只变上界；四几何warmup上限恒2，寄存器96/88/160不变。c7680无内嵌特化走resolver；代表采样仍见原PRECISION/shape_cases |
| 激活数值特化 clamp/alpha/beta | 仅FC1 constexpr，无容量/调度联动；BF16 clamp偏差不能写成FP32语义 | kernel.cuh FC1 epilogue；alpha乘sigmoid输入、beta加up、clamp对BF16化gate/up/L取界。L非BF16可表示时偏差可达一量化步，后经激活/路由权重；config6的L7可表示，例2未触发偏差，其他非可表示L未实测 |

source-only容差保持原义。实例采样不是全域保证；目录不复制root的整条mega-kernel流水线。
