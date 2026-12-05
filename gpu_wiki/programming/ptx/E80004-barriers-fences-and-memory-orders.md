# E80004　mbarrier、fence、atom 和 cluster 同步

mbarrier 的 arrival count 与事务字节分别计数。先初始化与参与者数对应的 barrier，再按该阶段协议登记 expected bytes；到达次数和事务都满足才能等待指定 phase 的完成。下一轮复用需更新 parity，跨 CTA 要用合法 cluster 地址及对应 scope。

适用条件为 PTX，运行条件含 CTA/cluster 作用域、阶段和参与者；按 PTX 版本。

[PTX ISA 的内存一致性模型与指令规范](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)

<a id="contract"></a>

## 输入和验证

fence.proxy.async 解决通用与异步代理访问的可见性，bar.sync 让指定 CTA 参与线程会合，acquire/release 原子约束匹配发布与观察。三者的对象和范围不同。先写出 producer 与 consumer 各自访问哪块内存、由谁交付，才能选对等待。

<a id="mbarrier"></a>

## 同一个 barrier 对象为什么下一轮仍可能没准备好

mbarrier.init 给期望 arrival 数；arrive 与 expect_tx 分别改变线程到达与待完成事务的记账，arrive.expect_tx 可在一次操作中同时登记。消费者要等本 phase 的条件，test_wait/try_wait 返回的谓词或 token/parity 属于该轮，phase 轮转后必须更新。cluster-shared 与 CTA-shared 指向的 barrier 所有者可能不同。fence 建立选中 scope/proxy 的内存次序，不会自动替一个缺席的线程 arrive。[proxy fence 和 barrier 各自建立的顺序](#synchronization)

<a id="detail-3"></a>

## 从 SM80 到 SM100，哪些操作从寄存器依赖变成显式 barrier

SM80 cp.async 输送 shared、等组后可用 warp MMA；SM90 TMA 用 transaction barrier，WGMMA 的四 warp 在 commit/wait 后使用寄存器输出。SM100 由 elected thread 发 tcgen05.mma，D 在 TMEM，CTA pair/collector、scale 与稀疏 metadata 取对应指令。变大 tile 可提高复用也会加强量化/尾波。低精度、稀疏峰值和不同卡执行率应各用自己型号/格式的分母；单 CTA 驻留不能被称为强扩展本身。

<a id="detail-4"></a>

## 同步范围、执行者与资源

| CCCL 包装族 | 签名选择/完成条件 | 这版实际记录的 ISA 与目标 gate |
| --- | --- | --- |
| `barrier_cluster` | cluster barrier 将到达与等待拆开；带 relaxed、release 或 acquire 形式按具体签名核存储顺序 | 7.8：`barrier.cluster.arrive` 对应 sm_90；8.0：`barrier.cluster.arrive.release` 对应 sm_90 |
| `clusterlaunchcontrol` | try_cancel 请求取消未发起的 cluster，并用 mbarrier 跟踪完成；取得返回记录后 query 成功状态与三维 CTA id | 8.6：`clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128` 对应 sm_100；8.6：`clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.multicast::cluster::all.b128` 对应 sm_100a、sm_110a |
| `elect_sync` | 参与的 active warp lanes 选出一名 leader；参与 mask 与 predicate 决定哪一 lane 发单线程指令 | ISA 8.0；sm_90 |
| `fence` | 按指定 memory ordering 与 scope 排序 memory operations | 6.0：`fence.sc.cta` 对应 sm_70；7.8：`fence.sc.cluster` 对应 sm_90；8.6：`fence.acquire.cta` 对应 sm_90 |
| `fence_mbarrier_init` | 使 cluster 范围的 mbarrier 初始化具备相应可见性，和 phase wait 分开 | ISA 8.0；sm_90 |
| `fence_proxy_alias` | 给 alias proxy 间访问建立顺序 | ISA 7.5；sm_70 |
| `fence_proxy_async` | 给 generic 与 async proxy 的访问建立次序，按 state space 取变体 | ISA 8.0；sm_90 |
| `fence_proxy_async_generic_sync_restrict` | 限制到指定 shared 作用域与 generic/async 两代理方向 | ISA 8.6；sm_90 |
| `fence_proxy_tensormap_generic` | 在 tensormap 与 generic proxy 间建立较新 descriptor 的可见性，依 acquire/release 形式 | ISA 8.3；sm_90 |
| `fence_sync_restrict` | 将 fence 的同步作用限制到指定空间/作用域 | ISA 8.6；sm_90 |
| `getctarank` | 从所属 cluster 的 shared 地址求对应 CTA rank | ISA 7.8；sm_90 |
| `mbarrier_arrive` | 向当前 phase 到达，并依具体语法返回 state 或通知 | 7.0：`mbarrier.arrive.shared.b64` 对应 sm_80；7.8：`mbarrier.arrive.shared::cta.b64` 对应 sm_90；8.0：`mbarrier.arrive.release.cta.shared::cta.b64` 对应 sm_90；8.6：`mbarrier.arrive.relaxed.cta.shared::cta.b64` 对应 sm_90 |
| `mbarrier_arrive_expect_tx` | 同一次到达登记预计完成的 transaction bytes；以后由 complete_tx 与到达计数共同推进 phase | 8.0：`mbarrier.arrive.expect_tx.release.cta.shared::cta.b64` 对应 sm_90；8.6：`mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64` 对应 sm_90 |
| `mbarrier_arrive_no_complete` | 到达但不得使该 phase 完成；调用者须保证计数条件 | ISA 7.0；sm_80 |
| `mbarrier_expect_tx` | 给 barrier 的当前 phase 增加预计的 transaction 计数 | ISA 8.0；sm_90 |
| `mbarrier_init` | 在 shared 位置以 expected arrivals 初始化 barrier | ISA 7.0；sm_80 |
| `mbarrier_inval` | 使 barrier 对象失效以便再利用这块存储；先完成在飞使用 | ISA 7.0；sm_80 |
| `mbarrier_test_wait` | 用 state token 测试对应 phase 是否完成 | 7.0：`mbarrier.test_wait.shared.b64` 对应 sm_80；8.0：`mbarrier.test_wait.acquire.cta.shared::cta.b64` 对应 sm_90；8.6：`mbarrier.test_wait.relaxed.cta.shared::cta.b64` 对应 sm_90 |
| `mbarrier_try_wait` | 用 state token 尝试等待，返回谓词；调用者按返回值判断是否完成 | 7.8：`mbarrier.try_wait.shared::cta.b64` 对应 sm_90；8.0：`mbarrier.try_wait.acquire.cta.shared::cta.b64` 对应 sm_90；8.6：`mbarrier.try_wait.relaxed.cta.shared::cta.b64` 对应 sm_90 |
| `mbarrier_try_wait_parity` | 按 phase parity 尝试等待；某些重载可带 suspend hint | 7.8：`mbarrier.try_wait.parity.shared::cta.b64` 对应 sm_90；8.0：`mbarrier.try_wait.parity.acquire.cta.shared::cta.b64` 对应 sm_90；8.6：`mbarrier.try_wait.parity.relaxed.cta.shared::cta.b64` 对应 sm_90 |
| `setmaxnreg` | warpgroup 集体调整寄存器额度；inc/dec 影响其余 warpgroup 可分配量 | ISA 8.0；sm_90a / sm_100a / sm_100f / sm_103a / sm_103f / sm_110a / sm_110f / sm_120a / sm_120f / sm_121a / sm_121f |

<a id="setmaxnreg"></a>

## 载入、存储和标量操作

| CCCL 包装族 | 签名选择/完成条件 | 这版实际记录的 ISA 与目标 gate |
| --- | --- | --- |
| `bfind` | 为整数输入查找最高有效的非符号位；shiftamt 选项改变输出所表达的位置 | ISA 2.0；sm_50 |
| `bmsk` | 由起始位与宽度构造位掩码；wrap/clamp 边界按 PTX 变体 | ISA 7.6；sm_70 |
| `exit` | 终止调用线程；集体操作所需参与者应在退出前完成协议 | ISA 1.0；sm_50 |
| `get_sreg` | 读取具名 PTX special register；返回类型和是否另有 target 声明依该 register 的 wrapper | 1.0：`clock` 对应 ；1.3：`laneid` 对应 ；2.0：`tid.x` 对应 ；2.0：`nwarpid` 对应 sm_35；3.0：`gridid` 对应 ；3.1：`globaltimer` 对应 sm_35；4.1：`total_smem_size` 对应 sm_35；5.0：`clock_hi` 对应 sm_35；7.8：`is_explicit_cluster` 对应 sm_90；8.0：`current_graph_exec` 对应 sm_50；8.1：`aggr_smem_size` 对应 sm_90 |
| `ld` | 显式 load 的地址空间、缓存与内存序选项随 overload；类型尺寸不同须取对应指针与返回值 | 1.0：`ld.global.b8` 对应 sm_50；7.4：`ld.global.L1::evict_first.b8` 对应 sm_70；7.4：`ld.global.L2::256B.b8` 对应 sm_80；8.3：`ld.global.b128` 对应 sm_70；8.3：`ld.global.L2::256B.b128` 对应 sm_80；8.8：`ld.global.v4.b64` 对应 sm_100 |
| `prmt` | 按 selector 从两个输入选择字节并排列，特殊 mode 对 selector 有不同解释 | ISA 2.0；sm_50 |
| `shl` | 按位宽和 shift amount 向左移位 | ISA 1.0；sm_50 |
| `shr` | 右移时按元素有/无符号选择算术或逻辑填充 | ISA 1.0；sm_50 |
| `st` | 显式 store 按地址空间、策略、大小写入；cache hint 不提供额外正确性同步 | 1.0：`st.global.b8` 对应 sm_50；7.4：`st.global.L1::evict_first.b8` 对应 sm_70；7.4：`st.global.L2::cache_hint.b8` 对应 sm_80；8.3：`st.global.b128` 对应 sm_70；8.3：`st.global.L2::cache_hint.b128` 对应 sm_80；8.8：`st.global.v4.b64` 对应 sm_100 |
| `trap` | 执行设备 trap，在相应 launch 的错误状态中诊断 | ISA 1.0；sm_50 |

<a id="detail-6"></a>

## 搬运、缓存与归约

| CCCL 包装族 | 签名选择/完成条件 | 这版实际记录的 ISA 与目标 gate |
| --- | --- | --- |
| `cp_async_bulk` | bulk 异步复制由源/目空间决定 completion 机制；global 入 shared 指定 shared barrier，反向按 bulk group 追踪。 global→shared 先登记 transaction bytes 再由 mbarrier 确认数据就绪；shared→global 的 bulk_group 由发起线程提交/等待 | 8.0：`cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes` 对应 sm_90；8.6：`cp.async.bulk.global.shared::cta.bulk_group.cp_mask` 对应 sm_100；8.6：`cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes` 对应 sm_90；9.2：`cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.ignore_oob` 对应 sm_90 |
| `cp_async_bulk_commit_group` | 提交当前线程此前未提交的 bulk-group 操作 | ISA 8.0；sm_90 |
| `cp_async_bulk_multicast` | 按 cluster CTA mask 复制至各目标 CTA 同一 shared 偏移。 跨 CTA 等待前确保目标 shared 块已经存在；mask 是 CTA rank 集合，不是 warp lane 掩码 | ISA 8.0；sm_90a、sm_100a、sm_110a |
| `cp_async_bulk_tensor` | 用 tensor map 与具名维数的坐标访问 tensor tile；方向决定 mbarrier/组完成 | 8.0：`cp.async.bulk.tensor.1d.shared::cluster.global.tile.mbarrier::complete_tx::bytes` 对应 sm_90；8.6：`cp.async.bulk.tensor.1d.shared::cta.global.tile.mbarrier::complete_tx::bytes.cta_group::1` 对应 sm_100a、sm_100f、sm_103a、sm_103f、sm_110a、sm_110f；8.6：`cp.async.bulk.tensor.1d.shared::cta.global.tile.mbarrier::complete_tx::bytes` 对应 sm_90 |
| `cp_async_bulk_tensor_gather_scatter` | gather4/scatter4 以特定模式的坐标向量和 2D tensor map 取/写多个条带，按方向和目标选择包装 | 8.6：`cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes` 对应 sm_100；8.6：`cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes.cta_group::1` 对应 sm_100a、sm_100f、sm_103a、sm_103f、sm_110a、sm_110f |
| `cp_async_bulk_tensor_multicast` | TMA tensor multicast 同时需要 descriptor、逻辑坐标和目的 CTA 掩码 | 8.0：`cp.async.bulk.tensor.1d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster.cta_group::1` 对应 sm_100a、sm_100f、sm_103a、sm_103f、sm_110a、sm_110f；8.0：`cp.async.bulk.tensor.1d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster` 对应 sm_90a / sm_100a / sm_100f / sm_103a / sm_103f / sm_110a / sm_110f |
| `cp_async_bulk_wait_group` | 等待在飞 bulk-group 数降至立即数上限，read 版只要求相应读取完成 | ISA 8.0；sm_90 |
| `cp_async_mbarrier_arrive` | 把此前 cp.async 的完成与 barrier 到达关联；noinc 形式预设到达记账 | ISA 7.0；sm_80 |
| `cp_async_mbarrier_arrive_noinc` | noinc 关联此前 cp.async 与已预留的 barrier arrival；初始化计数须匹配 | ISA 7.0；sm_80 |
| `cp_reduce_async_bulk` | 对异步 bulk 数据做指定归约；类型与操作以及完成机制由 overload 决定 | ISA 8.0；sm_90 |
| `cp_reduce_async_bulk_bf16` | BF16/bf16x2 bulk 归约必须按实际指令的归约运算与元素表示匹配 | ISA 8.0；sm_90 |
| `cp_reduce_async_bulk_f16` | F16/f16x2 bulk 归约须核 packed 布局、归约 op 与类型 | ISA 8.0；sm_90 |
| `cp_reduce_async_bulk_tensor` | 按 tensor map 指定的 tile 做异步 reduction store，类型、归约 op 与 completion 各有变体 | ISA 8.0；sm_90 |
| `multimem_ld_reduce` | 从 multimem 地址对应的多处存储加载并按 op 归约为一个值 | ISA 8.1；sm_90 |
| `multimem_red` | 对 multimem 地址所关联的各位置执行指定 reduction，不返回旧值 | ISA 8.1；sm_90 |
| `multimem_st` | 将相同数据写入该 multimem 地址关联的各存储位置 | ISA 8.1；sm_90 |
| `red_async` | 异步 reduction 更新远端 shared 地址，按所选类型、算子、barrier 完成 | ISA 8.1；sm_90 |
| `st_async` | 异步 cluster-shared store 与具名 shared mbarrier 完成机制配对 | ISA 8.1；sm_90 |
| `st_bulk` | 以立即/指令约束的值批量写指定范围，核地址空间、字节数及对齐 | ISA 8.6；sm_100 |
| `tensormap_cp_fenceproxy` | 拷贝 tensor-map descriptor 并执行 tensor-map proxy fence；核 src/目的地址空间和 scope | ISA 8.3；sm_90 |
| `tensormap_replace` | 按字段替换 tensor map 的地址、尺寸、stride 等，无关字段不改；新描述符的可见性另需协议 | 8.3：`tensormap.replace.tile.global_address.global.b1024.b64` 对应 sm_90a / sm_100a / sm_100f / sm_103a / sm_103f / sm_110a / sm_110f / sm_120a / sm_120f / sm_121a / sm_121f；8.6：`tensormap.replace.tile.swizzle_atomicity.global.b1024.b32` 对应 sm_100a / sm_100f / sm_103a / sm_103f / sm_110a / sm_110f / sm_120a / sm_120f / sm_121a / sm_121f |

<a id="typed-modifiers"></a>

## wrapper 名相同，哪个修饰符仍会被拒绝

编译器先按地址空间、形参和 tag 选重载，再检查 cta_group、scope、kind、sem 或 reduce op 的枚举。

<a id="operands"></a>

## 怎样核一条完整的拼写

先分 mnemonic、操作数类型、宽度、修饰符和地址空间。warp redux 的 f32 列 min/max；整数 add 是另一种形式。add.rn.f32x2 对两个 lane 分别加法。把可用的单精度变体改写成 max.f32x2，在四版测试的精确输入上均因类型被拒。

<a id="memory"></a>

## 搬运完成后谁可以读取

线性 cp.async.bulk 从 global 到 shared 以 mbarrier complete_tx::bytes 跟踪完成。反向 shared 到 global 的 bulk group 用发起线程的 commit/wait。tensor 形式还要核 tensorMap、坐标、方向、目的 CTA rank 及 mask。

<a id="synchronization"></a>

## 为什么 proxy fence 与 barrier 需要分别核

fence.proxy.tensormap::generic.release.gpu 处理 tensor-map 与 generic proxy 的排序，.gpu 给作用域。mbarrier phase 还要核 pending arrivals 与 transaction bytes 都满足，parity 属当前 phase；CTA/cluster 的线程会合需自己的参与约束。

<a id="detail-11"></a>

## 为何 =f、h 和多个输出必须与 IR 类型逐项配对

模板按输出在前、输入在后编号。r 通常承接 32 位整数，l 为 64 位，h 为 16 位，f/d 分别为 FP32/FP64；= 表示输出，相同操作数用相应匹配约束。以 i16 bitcast 保留 BF16/FP16 位型；两个及以上返回用对应的 LLVM literal struct 并逐项 extract，再转回 DSL 类型。地址宽度按地址空间/转换后的实际表示选择，不能给所有 shared 地址指定同一约束。例如 MMA 的四个输出为 $0…$3，A 的 $4…$7、B 的 $8/$9、C 的 $10…$13 随后。位型虽相同，输入/输出数仍需和 IR struct 匹配。

<a id="detail-12"></a>

## 什么情况下 inline asm 必须标记 side effects

已有精确 NVVM op 时可让后端保留其语义。自定义原子、屏障、写内存、读取随时间变化的状态，即使返回值未用也须留下操作。纯寄存器计算按真实读取和返回建模；错误标成无副作用可能使优化器删除、合并或移动操作。has_side_effects 本身不能代替内存序、scope 或同步。

<a id="detail-13"></a>

## CAS、mbarrier 和向量原子的三个反例怎样识别

比较 CAS 返回值与预期值是否位相同，要按整数位型处理 NaN；浮点不等式可能让成功更新后继续自旋。try_wait 返回假应重试或走安全分支，不能直接读取结果。v4.f32 按目标和 global 地址条件验证，向量 add 的原子性按元素。f16 的 .noftz、状态空间与实际 PTX 版/目标分别核；使用具体指令不能仅由源码注释推断最终 SASS。

<a id="detail-14"></a>

## 如何从历史 inline-PTX 文件索引区分手写和后端生成

该示例按 bitcast/half2、带 rn/rz/rm/rp 的数学、CAS、mbarrier、MMA、量化解码分类。ldmatrix/stmatrix 有 NVVM 封装，来源表的文件名不能证明用了 asm。SM120 的 NVFP4 序列还需核载入 packing、scale operand、具体 MMA 形式与 SM120 的正式汇编支持；只保留作者索引的行归为来源。旧 SM120 示例将 A/B 的 4-bit 元素打包进 u32，用 u32 承载 scale operand，调用 mma.sync.aligned.kind::mxf4nvf4 的具体形式。相邻 SM100 用 tcgen05；NVVM 是否已有封装须按发行版核。

<a id="detail-15"></a>

## bar.sync 与 mbarrier 初始化使用同一种计数吗

bar.sync/bar.arrive/bar.red 使用 CTA 内具名 barrier ID（0…15），count 指同一阶段的预期参与线程数。bar.red 可对谓词作 AND/OR 或计数。用同一 ID 的 arrive 和 sync 时要约定相同的参与总数；该示例一个写 64、另一个写 128 不能作为正确生产消费协议。mbarrier.init 另在共享的 64-bit 对象中设到达数，phase 还可追踪异步 transaction 字节。

<a id="detail-16"></a>

## expect_tx(4096) 后还需要显式 arrive 吗

expect_tx 只增加本 phase 待完成字节；arrive.expect_tx 同时完成本参与者的一次到达。TMA complete_tx::bytes 抵消实际已传字节。所有期望到达和字节两项都完成，旧 phase 才结束。用返回 token 的 try_wait/test_wait 或 parity 形式时要传匹配的 token/奇偶，失败需重试才可读 shared。cp.async.wait_group 1 针对已提交 copy group，不是等任意 mbarrier 的手段。

<a id="detail-17"></a>

## CTA 栅栏、proxy fence 与异步 copy group 如何区分

membar.cta/gl/sys 或相应 scope 的 fence 建立内存次序，不能独自等待另一个 warp 的计算结束。通用代理在 shared 的写交给异步代理时用匹配的 fence.proxy.async；tensormap 更新要按其 release/acquire 形式。普通 cp.async.ca 可复制 4/8/16 B，.cg 仅 16 B；commit_group 后 wait_group N。bulk G2S 可用 mbarrier transaction，bulk S2G 用 bulk group，方向改变完成协议。

<a id="detail-18"></a>

## CUDA/PTX 中如何核 CTA/warp 参与者和 barrier phase

CTA __syncthreads 的参与线程要达成一致，warpgroup 专用分支不能独占一个全 CTA barrier。named barrier 的 ID 与预计人数均须一致；16 个 ID 的范围 0–15。elect.sync 在给定 warp 的活动 lane 中选一，不保证 lane 0，一个 CTA 只想要一名 issuer 时还须限制到一 warp。复用 mbarrier 跟踪 phase/parity 并核 try_wait 结果；单次 try_wait 可返回未完成。mapa 得到同 cluster 远端 shared 地址后依 PTX 空间/范围使用。CUDA C 的 half、nv_bfloat16、int、uchar 与 shared alignas 各描述表示或对象对齐，单看 dtype 不产生 barrier 或地址映射。

<a id="detail-19"></a>

## CUDA PTX wrapper 的限定参数

| wrapper | 实参 | 准入枚举 |
| --- | --- | --- |
| `cp_async_bulk_tensor` | `__cta_group` | cta_group_1, cta_group_2 |
| `cp_async_bulk_tensor_tile_gather4` | `__cta_group` | cta_group_1, cta_group_2 |
| `fence` | `__scope` | scope_cta, scope_cluster, scope_gpu, scope_sys |
| `fence` | `__scope` | scope_cta, scope_gpu, scope_sys |
| `fence_proxy_async` | `__space` | space_global, space_cluster, space_shared |
| `fence_proxy_tensormap_generic` | `__scope` | scope_cta, scope_cluster, scope_gpu, scope_sys |
| `mbarrier_expect_tx` | `__scope` | scope_cta, scope_cluster |
| `mbarrier_test_wait` | `__scope` | scope_cta, scope_cluster |
| `mbarrier_test_wait_parity` | `__scope` | scope_cta, scope_cluster |
| `mbarrier_try_wait` | `__scope` | scope_cta, scope_cluster |
| `mbarrier_try_wait_parity` | `__scope` | scope_cta, scope_cluster |
| `multimem_ld_reduce` | `__scope` | scope_cta, scope_cluster, scope_gpu, scope_sys |
| `multimem_ld_reduce` | `__sem` | sem_relaxed, sem_acquire |
| `multimem_red` | `__scope` | scope_cta, scope_cluster, scope_gpu, scope_sys |
| `multimem_red` | `__sem` | sem_relaxed, sem_release |
| `multimem_st` | `__scope` | scope_cta, scope_cluster, scope_gpu, scope_sys |
| `multimem_st` | `__sem` | sem_relaxed, sem_release |
| `tcgen05_alloc` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_commit` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_commit_multicast` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_cp_128x128b` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_cp_128x128b_b8x16_b4x16_p64` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_cp_128x128b_b8x16_b6x16_p32` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_cp_128x256b` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_cp_128x256b_b8x16_b4x16_p64` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_cp_128x256b_b8x16_b6x16_p32` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_cp_32x128b_warpx4` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_cp_32x128b_warpx4_b8x16_b4x16_p64` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_cp_32x128b_warpx4_b8x16_b6x16_p32` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_cp_4x256b` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_cp_4x256b_b8x16_b4x16_p64` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_cp_4x256b_b8x16_b6x16_p32` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_cp_64x128b_warpx2_01_23` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_cp_64x128b_warpx2_01_23_b8x16_b4x16_p64` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_cp_64x128b_warpx2_01_23_b8x16_b6x16_p32` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_cp_64x128b_warpx2_02_13` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_cp_64x128b_warpx2_02_13_b8x16_b4x16_p64` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_cp_64x128b_warpx2_02_13_b8x16_b6x16_p32` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_dealloc` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_mma` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_mma` | `__kind` | kind_f16, kind_tf32 |
| `tcgen05_mma` | `__kind` | kind_f16, kind_tf32, kind_f8f6f4, kind_i8 |
| `tcgen05_mma_block_scale_block16` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_mma_block_scale_block16_collector_a_discard` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_mma_block_scale_block16_collector_a_fill` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_mma_block_scale_block16_collector_a_lastuse` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_mma_block_scale_block16_collector_a_use` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_mma_block_scale_block16_tmem_a` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_mma_block_scale_block16_tmem_a_collector_a_discard` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_mma_block_scale_block16_tmem_a_collector_a_fill` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_mma_block_scale_block16_tmem_a_collector_a_lastuse` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_mma_block_scale_block16_tmem_a_collector_a_use` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_mma_block_scale_block32` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_mma_block_scale_block32` | `__kind` | kind_mxf8f6f4, kind_mxf4, kind_mxf4nvf4 |
| `tcgen05_mma_block_scale_block32_collector_a_discard` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_mma_block_scale_block32_collector_a_discard` | `__kind` | kind_mxf8f6f4, kind_mxf4, kind_mxf4nvf4 |
| `tcgen05_mma_block_scale_block32_collector_a_fill` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_mma_block_scale_block32_collector_a_fill` | `__kind` | kind_mxf8f6f4, kind_mxf4, kind_mxf4nvf4 |
| `tcgen05_mma_block_scale_block32_collector_a_lastuse` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_mma_block_scale_block32_collector_a_lastuse` | `__kind` | kind_mxf8f6f4, kind_mxf4, kind_mxf4nvf4 |
| `tcgen05_mma_block_scale_block32_collector_a_use` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_mma_block_scale_block32_collector_a_use` | `__kind` | kind_mxf8f6f4, kind_mxf4, kind_mxf4nvf4 |
| `tcgen05_mma_block_scale_block32_tmem_a` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_mma_block_scale_block32_tmem_a` | `__kind` | kind_mxf8f6f4, kind_mxf4, kind_mxf4nvf4 |
| `tcgen05_mma_block_scale_block32_tmem_a_collector_a_discard` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_mma_block_scale_block32_tmem_a_collector_a_discard` | `__kind` | kind_mxf8f6f4, kind_mxf4, kind_mxf4nvf4 |
| `tcgen05_mma_block_scale_block32_tmem_a_collector_a_fill` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_mma_block_scale_block32_tmem_a_collector_a_fill` | `__kind` | kind_mxf8f6f4, kind_mxf4, kind_mxf4nvf4 |
| `tcgen05_mma_block_scale_block32_tmem_a_collector_a_lastuse` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_mma_block_scale_block32_tmem_a_collector_a_lastuse` | `__kind` | kind_mxf8f6f4, kind_mxf4, kind_mxf4nvf4 |
| `tcgen05_mma_block_scale_block32_tmem_a_collector_a_use` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_mma_block_scale_block32_tmem_a_collector_a_use` | `__kind` | kind_mxf8f6f4, kind_mxf4, kind_mxf4nvf4 |
| `tcgen05_mma_block_scale_vec_1x` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_mma_block_scale_vec_1x_collector_a_discard` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_mma_block_scale_vec_1x_collector_a_fill` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_mma_block_scale_vec_1x_collector_a_lastuse` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_mma_block_scale_vec_1x_collector_a_use` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_mma_block_scale_vec_1x_tmem_a` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_mma_block_scale_vec_1x_tmem_a_collector_a_discard` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_mma_block_scale_vec_1x_tmem_a_collector_a_fill` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_mma_block_scale_vec_1x_tmem_a_collector_a_lastuse` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_mma_block_scale_vec_1x_tmem_a_collector_a_use` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_mma_block_scale_vec_2_tmem_a` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_mma_block_scale_vec_2_tmem_a` | `__kind` | kind_mxf4, kind_mxf4nvf4 |
| `tcgen05_mma_block_scale_vec_2_tmem_a_collector_a_discard` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_mma_block_scale_vec_2_tmem_a_collector_a_discard` | `__kind` | kind_mxf4, kind_mxf4nvf4 |
| `tcgen05_mma_block_scale_vec_2_tmem_a_collector_a_fill` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_mma_block_scale_vec_2_tmem_a_collector_a_fill` | `__kind` | kind_mxf4, kind_mxf4nvf4 |
| `tcgen05_mma_block_scale_vec_2_tmem_a_collector_a_lastuse` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_mma_block_scale_vec_2_tmem_a_collector_a_lastuse` | `__kind` | kind_mxf4, kind_mxf4nvf4 |
| `tcgen05_mma_block_scale_vec_2_tmem_a_collector_a_use` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_mma_block_scale_vec_2_tmem_a_collector_a_use` | `__kind` | kind_mxf4, kind_mxf4nvf4 |
| `tcgen05_mma_block_scale_vec_2x` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_mma_block_scale_vec_2x` | `__kind` | kind_mxf4, kind_mxf4nvf4 |
| `tcgen05_mma_block_scale_vec_2x_collector_a_discard` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_mma_block_scale_vec_2x_collector_a_discard` | `__kind` | kind_mxf4, kind_mxf4nvf4 |
| `tcgen05_mma_block_scale_vec_2x_collector_a_fill` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_mma_block_scale_vec_2x_collector_a_fill` | `__kind` | kind_mxf4, kind_mxf4nvf4 |
| `tcgen05_mma_block_scale_vec_2x_collector_a_lastuse` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_mma_block_scale_vec_2x_collector_a_lastuse` | `__kind` | kind_mxf4, kind_mxf4nvf4 |
| `tcgen05_mma_block_scale_vec_2x_collector_a_use` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_mma_block_scale_vec_2x_collector_a_use` | `__kind` | kind_mxf4, kind_mxf4nvf4 |
| `tcgen05_mma_block_scale_vec_4x` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_mma_block_scale_vec_4x_collector_a_discard` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_mma_block_scale_vec_4x_collector_a_fill` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_mma_block_scale_vec_4x_collector_a_lastuse` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_mma_block_scale_vec_4x_collector_a_use` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_mma_block_scale_vec_4x_tmem_a` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_mma_block_scale_vec_4x_tmem_a_collector_a_discard` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_mma_block_scale_vec_4x_tmem_a_collector_a_fill` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_mma_block_scale_vec_4x_tmem_a_collector_a_lastuse` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_mma_block_scale_vec_4x_tmem_a_collector_a_use` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_mma_tmem_a` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_mma_tmem_a` | `__kind` | kind_f16, kind_tf32 |
| `tcgen05_mma_tmem_a` | `__kind` | kind_f16, kind_tf32, kind_f8f6f4, kind_i8 |
| `tcgen05_mma_ws_collector_b0_discard` | `__kind` | kind_f16, kind_tf32, kind_f8f6f4, kind_i8 |
| `tcgen05_mma_ws_collector_b0_fill` | `__kind` | kind_f16, kind_tf32, kind_f8f6f4, kind_i8 |
| `tcgen05_mma_ws_collector_b0_lastuse` | `__kind` | kind_f16, kind_tf32, kind_f8f6f4, kind_i8 |
| `tcgen05_mma_ws_collector_b0_use` | `__kind` | kind_f16, kind_tf32, kind_f8f6f4, kind_i8 |
| `tcgen05_mma_ws_collector_b1_discard` | `__kind` | kind_f16, kind_tf32, kind_f8f6f4, kind_i8 |
| `tcgen05_mma_ws_collector_b1_fill` | `__kind` | kind_f16, kind_tf32, kind_f8f6f4, kind_i8 |
| `tcgen05_mma_ws_collector_b1_lastuse` | `__kind` | kind_f16, kind_tf32, kind_f8f6f4, kind_i8 |
| `tcgen05_mma_ws_collector_b1_use` | `__kind` | kind_f16, kind_tf32, kind_f8f6f4, kind_i8 |
| `tcgen05_mma_ws_collector_b2_discard` | `__kind` | kind_f16, kind_tf32, kind_f8f6f4, kind_i8 |
| `tcgen05_mma_ws_collector_b2_fill` | `__kind` | kind_f16, kind_tf32, kind_f8f6f4, kind_i8 |
| `tcgen05_mma_ws_collector_b2_lastuse` | `__kind` | kind_f16, kind_tf32, kind_f8f6f4, kind_i8 |
| `tcgen05_mma_ws_collector_b2_use` | `__kind` | kind_f16, kind_tf32, kind_f8f6f4, kind_i8 |
| `tcgen05_mma_ws_collector_b3_discard` | `__kind` | kind_f16, kind_tf32, kind_f8f6f4, kind_i8 |
| `tcgen05_mma_ws_collector_b3_fill` | `__kind` | kind_f16, kind_tf32, kind_f8f6f4, kind_i8 |
| `tcgen05_mma_ws_collector_b3_lastuse` | `__kind` | kind_f16, kind_tf32, kind_f8f6f4, kind_i8 |
| `tcgen05_mma_ws_collector_b3_use` | `__kind` | kind_f16, kind_tf32, kind_f8f6f4, kind_i8 |
| `tcgen05_mma_ws_tmem_a_collector_b0_discard` | `__kind` | kind_f16, kind_tf32, kind_f8f6f4, kind_i8 |
| `tcgen05_mma_ws_tmem_a_collector_b0_fill` | `__kind` | kind_f16, kind_tf32, kind_f8f6f4, kind_i8 |
| `tcgen05_mma_ws_tmem_a_collector_b0_lastuse` | `__kind` | kind_f16, kind_tf32, kind_f8f6f4, kind_i8 |
| `tcgen05_mma_ws_tmem_a_collector_b0_use` | `__kind` | kind_f16, kind_tf32, kind_f8f6f4, kind_i8 |
| `tcgen05_mma_ws_tmem_a_collector_b1_discard` | `__kind` | kind_f16, kind_tf32, kind_f8f6f4, kind_i8 |
| `tcgen05_mma_ws_tmem_a_collector_b1_fill` | `__kind` | kind_f16, kind_tf32, kind_f8f6f4, kind_i8 |
| `tcgen05_mma_ws_tmem_a_collector_b1_lastuse` | `__kind` | kind_f16, kind_tf32, kind_f8f6f4, kind_i8 |
| `tcgen05_mma_ws_tmem_a_collector_b1_use` | `__kind` | kind_f16, kind_tf32, kind_f8f6f4, kind_i8 |
| `tcgen05_mma_ws_tmem_a_collector_b2_discard` | `__kind` | kind_f16, kind_tf32, kind_f8f6f4, kind_i8 |
| `tcgen05_mma_ws_tmem_a_collector_b2_fill` | `__kind` | kind_f16, kind_tf32, kind_f8f6f4, kind_i8 |
| `tcgen05_mma_ws_tmem_a_collector_b2_lastuse` | `__kind` | kind_f16, kind_tf32, kind_f8f6f4, kind_i8 |
| `tcgen05_mma_ws_tmem_a_collector_b2_use` | `__kind` | kind_f16, kind_tf32, kind_f8f6f4, kind_i8 |
| `tcgen05_mma_ws_tmem_a_collector_b3_discard` | `__kind` | kind_f16, kind_tf32, kind_f8f6f4, kind_i8 |
| `tcgen05_mma_ws_tmem_a_collector_b3_fill` | `__kind` | kind_f16, kind_tf32, kind_f8f6f4, kind_i8 |
| `tcgen05_mma_ws_tmem_a_collector_b3_lastuse` | `__kind` | kind_f16, kind_tf32, kind_f8f6f4, kind_i8 |
| `tcgen05_mma_ws_tmem_a_collector_b3_use` | `__kind` | kind_f16, kind_tf32, kind_f8f6f4, kind_i8 |
| `tcgen05_relinquish_alloc_permit` | `__cta_group` | cta_group_1, cta_group_2 |
| `tcgen05_shift_down` | `__cta_group` | cta_group_1, cta_group_2 |
| `tensormap_cp_fenceproxy` | `__scope` | scope_cta, scope_cluster, scope_gpu, scope_sys |

<a id="multimem-code-and-address"></a>

## multimem 的两个地址怎样建立，实际是哪两条机器指令


每条 `multimem.ld_reduce.global.add.v4.f16x2` 或 `.bf16x2` 将各参与存储位置的 8 个半精度元素逐元素相加，返回四个 32 位字。对应的 `multimem.st.global.v4.*` 把这四个字的相同内容写给输出多播地址的所有成员。输入和输出各须是覆盖该 16 B 向量的有效、自然对齐的 multimem 地址。在所属设备、互连和驱动支持 multicast 的前提下，NCCL `1933fdd6` 的 NVLS 路径向一组 multicast 对象加设备，将每个成员的本地 backing 绑定到同一组范围，另行 reserve / map 对象句柄并设置 VA 访问权限。ordinary unicast VA 用于该成员的本地访问。把普通 cudaMalloc 指针强转为 64 位只改变形参表示，缺少这组映射。[注册、rank 与完成条件](../cuda-cpp/E50015-nccl-counts-registration-and-completion.md#contract)

| PTX 9.1 / CUDA 13.1.115，同一个入口中的相对 PC | sm_80 | sm_90 与 sm_103 |
| --- | --- | --- |
| `multicast_half8`，v4.f16x2 | ld_reduce、st 均因目标低于 sm_90 被拒 | 0x20 `LDGMC.E.ADD.F16x8.RN.STRONG.SYS`；0x50 `STG.E.128` |
| `multicast_bfloat8`，v4.bf16x2 | 同上 | 0x20 `LDGMC.E.ADD.BF16x8.RN.STRONG.SYS`；0x50 `STG.E.128` |

FlashInfer `0cb2bc9b` 的 copy atom 选择器只收 half 或 bfloat16 且向量长度 N=8；其设备代码宏要求 `__CUDA_ARCH__≥900` 且 CUDA 编译器 major≥12。该 collective 先等待 tile 在各 rank 准备好，再由选定 rank 从 multicast 视图 reduce / store。M-major 按 `ceil(tile总数/world_size)` 连续切段，否则按 `tile_index%world_size`。例如 5 个 tile、2 个 rank，rank 1 在两种方式下分别领 3、4 和 1、3。地址建立、tile 所有权和静态指令各给一个条件；STG 的助记符本身无从给出成员列表。模块仅重组、反汇编，未执行多卡归约。[本地双入口 PTX 与正反编译](../../examples/disassembly/README.md#multimem) · [以函数名和相对 PC 配对](../sass/E90001-cubin-function-offsets.md#multimem-functions)

<a id="multimem-fp32-order"></a>

## 跨 GPU 取回 FP32 和，acquire 与 relaxed 的 SASS 在哪里分开？

取回各副本的和用 `multimem.ld_reduce`，输出在本线程的寄存器。若要将一个加数分别规约到每个成员的原位置且不取回旧值，选 `multimem.red`。若要把同一个值广播写入各成员，选 `multimem.st`。后二者以多播 VA 为目的地址。下例中 src 是至少覆盖 4 B、自然对齐的有效多播 VA，dst 是独立的本地输出地址。

```ptx
multimem.ld_reduce.acquire.sys.global.add.f32 sum, [src];
st.global.f32 [dst], sum;
```

同一小程序分别用 PTX 8.7 / ptxas 12.8.93 / sm_90、PTX 8.8 / 12.9.86 / sm_103a、PTX 9.1 / 13.1.115 / sm_103a 离线组装。在这三种组合中，只替换读的顺序修饰符得到相同对照。

| FP32 load-reduce 的语义 | 函数内的相对 PC 与结果 |
| --- | --- |
| `.relaxed.sys` | 0x20 `LDGMC.E.ADD.F32.RN.STRONG.SYS`，0x50 `STG.E` 写本地输出。 |
| `.acquire.sys` | 0x20 相同，0x30 多一条 `CCTL.IVALL`，本地写在 0x60。 |
| `.release.sys` | 组装返回 255，报 `Illegal modifier '.release' for instruction 'multimem.ld_reduce'`。 |

仅看 0x20 的 `.STRONG.SYS` 区分不了这两种合法顺序。wrapper 的枚举、机器码、本次运行是否建立多播映射各有独立条件。这是静态编译结果，未执行跨卡读写。[可组装的 FP32 入口](../../examples/disassembly/README.md#multimem-fp32) · [设备成员与映射](#multimem-code-and-address)

<a id="enum-operands"></a>

## 包装器接受的操作数枚举

按 [具名 wrapper、参数与允许值](E80004-wrapper-enums.tsv) 同时匹配函数名和 argument。只有该特化接受的值才可代入；例如目的空间、CTA group、kind 或 scope 是各自独立的约束。这里的 C++ 枚举集合不代替对应目标 ptxas 对整条指令的检查。

<a id="step7-barrier-participants"></a>

## 两组 warp 的双缓冲例中，谁使每个 barrier 的计数归零？

B200 GEMM 教材 Step 7 的同步附录中，一份 CTA 含两个 128 线程 warpgroup。CTA 线程 0 先在各角色分支之外初始化：每个 stage 的 TMA→MMA 和 MMA→TMA 各需一次到达，MMA→写回也需一次，写回→MMA 需 128 次。WG1 的 warp 3 选一个 lane 发 TMA，WG1 的 warp 0 选一个 lane 发 MMA；WG0 的全部 128 个线程处理写回。事务完成、MMA commit 与 WG0 线程到达对应三个不同的生产者。TMEM 分配调用由发起 warp 的全部 lane 参与。

若仅让 WG0 的一个 lane 到达最后一个计数 128 的 barrier，本 phase 还缺 127 次到达。另一种死锁是把只允许 CTA 线程 0 的初始化放入 WG1 条件内，线程 0 在 WG0，所有计数器均未得到该初始化。这个双缓冲例的 producer 初始 phase=1、consumer=0；两个 K 循环须按相同块数推进。上述为该例的参与者和计数检查，未给出独立的周期测量。

## 相关条目

[cp.async、TMA 与向量访存操作数](E80003-async-bulk-copy-and-address-spaces.md) · [TMEM 分配、读写、提交与完成](E80007-tensor-memory-allocation-and-completion.md) · [warp 归约、shuffle 与投票 · credux-max-f32](../../microbench/nvidia/b300/arithmetic/E20001-warp-reduction-latency-and-throughput.md#credux-max-f32) · [cluster 本地、远端 shared 与多播 · multicast](../../microbench/nvidia/b300/memory/E20023-cluster-shared-memory-and-multicast.md#multicast) · [cluster 本地、远端 shared 与多播 · local-and-remote](../../microbench/nvidia/b300/memory/E20023-cluster-shared-memory-and-multicast.md#local-and-remote) · [TMA bulk 发起、预取与完成 · issue-and-completion](../../microbench/nvidia/b300/memory/E20021-tensor-memory-accelerator-bulk-and-prefetch.md#issue-and-completion)
