# E70003　CuTe DSL 的 copy 参与者和完成协议

先说明方向和完成机制。TMA global→shared 的 producer 布置 barrier 与本 stage 的期待字节，再发出 TMA；消费者在对应 phase 的事务到齐后读 shared。普通 cp.async 走 commit/wait group，TMEM ld/st 有自己的 wait 语义，epilogue TMA store 的共享源需等 bulk store 读完或相应 group 完成再覆盖。

适用条件为 CuTe DSL，架构、方向、stage 和 phase 与实际参与者配对。

<a id="contract"></a>

## 输入和验证

将两种输入和两组 scale 的 copy 都接在一个 stage 时按各自真实搬运字节求和。选举一个 lane 发指令与等待的 CTA/warpgroup 参与者不同；边界或被 mask 的线程仍需履行协议要求的集合参与。

<a id="tma-desc-fence"></a>

## 描述符何时可供异步代理使用

修改 tail 描述符后再发起依赖这份描述符的传输。消费者等待 tile 的 mbarrier 只能处理相应传输的完成。

<a id="async-copy"></a>

## 搬运完成用哪一种协议

先按源与目的地址空间选方向，再匹配 atom、lane 分区和完成协议。TMA global→shared 与事务 barrier 的 expected bytes 配对，shared→global bulk group 用其 commit/wait 协议。普通线程 copy 与 TMA 另判。

<a id="detail-4"></a>

传一个 16×16 BF16 tile，原始 payload 是 512 B；若一条 barrier 追踪多个传输，把它们实际完成的事务字节合计。

<a id="partition"></a>

## 两边的元素总数一样，可以直接 copy 吗

先按同一个 CopyAtom 的线程/值布局分区。该版本的接口对主 tensor 核元素位宽、rank 和相应 mode 的大小；分片的通常形状是 (V, Rest...)，mode 1 的 size 必须相同。若一侧逻辑 shape 为 (4,8)，另一侧为 (8,4)，两边都是 32 个元素，但 Rest 分别为 8 与 4，不能因此匹配。使用 pred 时，其 profile 要与 atom 消费 V 后余下的 mode 相容；该实现把 V 的嵌套 rank 限为至多 2。

<a id="detail-6"></a>

assert cute.size(src_part, mode=[1]) == cute.size(dst_part, mode=[1])。

<a id="tma"></a>

## TMA 的多播参数和普通 pred 有什么区别

TMA 从 global 将 tile 写到 shared 时，producer 要有该组 tensor map、目标 stage 和跟踪完成字节的 mbarrier；向多个 CTA 广播时还需指定目的 rank 的 mask。pred 决定哪些逻辑位置参与，mcast_mask 决定哪些 CTA 收到 tile，二者作用不同。在此版 CuTe 的 TMA 调用面，atom 可接收 tma_bar_ptr、mcast_mask、cache_policy。由原 atom 管单线程发起的情形不要另在外部任意缩窄选举范围。反向 TMA store 的完成用其 bulk group 协议。[按数据方向选 mbarrier 或 bulk group](../ptx/E80003-async-bulk-copy-and-address-spaces.md#async)

<a id="tmem-read"></a>

## 为什么从 TMEM 读回后要区分 producer 与 consumer 的到达

FlashInfer 固定 GQA decode 中，colsum_load 先等待本 phase 的 producer 屏障，从该 phase 的 TMEM 分片读到新建的 Float32 寄存器 tensor，再执行 fence_view_async_tmem_load，通知 consumer 后才返回寄存器值。初始化 O/colsum 用相反方向的 TMEM store atom，最后执行 store 侧 fence。把另一段局部变量硬套进来会混淆源、目的、屏障和 phase；真正决定选择的是这四项。

<a id="peer"></a>

## 同一个 peer store 能给 max 和 sum 共用一把屏障吗

在同一 decoder 的 cluster 蝶形归约中，第 i 步取 peer rank = 当前 split id XOR (1 << i)，仅处理该掩码小于 kv_splits 的步。目的 shared 指针和到达用的 mbarrier 都映射到这个 peer。发送后先作 CTA acquire-release fence，再在本 CTA 等配对的本地 barrier，读取收到的值。前一轮对 score 取 max，后一轮对 colsum 做加法；它们使用不同缓冲片及屏障段，后一段的索引在 max_reduction_iters 后开始。把这两处合成“copy 到 shared”会丢失屏障身份和归约操作。

<a id="ordinary-async"></a>

## 普通 cp.async 与 TMA 可以共用一个完成信号吗

在 paged GQA 中，长度、页表下标这类 Int32 标量用 32-bit CopyG2SOp，从 global 送到 shared；越界页不去读，而是写 −1。此处 warp 同步并提交普通 cp.async 的组。紧接着 Q 的 tile 由 TMA 读取，显式把 q_load_mbar 交给 TMA atom；K/V 则使用本次 kv_handle.index 和 kv_handle.barrier，不能把 Q 或上一阶段的 barrier 代入。另一份非分页 reduction 中，32-bit Float32 的普通 cp.async 搬运各 split 的 max/sum，等待组完成后才用这些量按 exp2(max_partial−max_final) 校准并相加。两者都曾拼为 cute.copy，却不能用同一个 wait 完成消费者交接。

<a id="store-output"></a>

## Q/K/V 都是 TMA 时，写 O 为什么仍是另一类调用

paged GQA 的 O 使用从 shared 写到 global 的 TMA atom。先等负责产出最终 sO 的参与者进入 sO_final_nbar，再发起输出搬运。它与反向的 Q/K/V 载入方向、tensor map 以及完成/重用协议不同；以 full barrier 等到生产者写完，不能代替异步 store 完成后对源缓冲复用的判断。

<a id="predicated-tail"></a>

## 动态 M/N 尾块怎样构造搬运谓词，哪些位置可以读写？

把原问题的坐标与数据按相同的 tile、线程和值布局分区。CUTLASS `e8ecfad7` 的 CuTe DSL elementwise add 用 `make_identity_tensor(mC.shape)`、`zipped_divide` 和当前线程的 copy 分区得到坐标片段 `thrCrd`，逐项设置 `frgPred[i] = cute.elem_less(thrCrd[i], shape)`。两次 GMEM→寄存器的 load 和最终寄存器→GMEM 的 store 都向 `cute.copy` 传 `pred=frgPred`。对形状 (M,N) 这要求 m<M 且 n<N。逻辑 tile 可以覆盖 padding，底层缓冲仍按原边界访问。[原例的 predicate 与三次 copy](https://github.com/NVIDIA/cutlass/blob/e8ecfad75b44d1ad56264f5001d877e9e47fe080/examples/python/CuTeDSL/cute/ampere/kernel/elementwise/elementwise_add.py#L170-L221)

例如 M=130、N=5，以 (128,4) 为起点的 4×4 标量尾块只有 (128,4)、(129,4) 有效。只查 m<130 会让每个有效行多写三列。构造下面的有效坐标后，逐元素参考只需比较这两项。若无效输入仍将参与归约，再按归约的单位元初始化其寄存器或已分配的 padding。

```python
coords = [(m, n) for m in range(128, 132) for n in range(4, 8)]
assert [p for p in coords if p[0] < 130 and p[1] < 5] == [(128, 4), (129, 4)]
```

QuACK `0735c7d4` 的 Hadamard 给出向量情形。同步输入分支在 N 未填满 tile 时先把输入寄存器清零，再在有效行按 N 谓词取数。direct tail-store 对重排后的输出另作目的分区，先查 `row_is_valid`，N 未填满时通过目的 identity 坐标为每个向量包构造谓词。该计划取 `copy_vecsize=gcd(vecsize,N)`，有效行宽是包宽的整数倍。如果原行只剩一个元素，而 copy atom 必写四个，应另用能覆盖余量的宽度或为每行实际分配允许写入的 padding 并设置相应 stride。异步路径的 `cp_async_commit_group()` 与 `cp_async_wait_group(0)` 管搬运完成，实际地址仍由对应 copy 的谓词与输入合同决定。[向量宽度](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/quack/transform/hadamard.py#L348-L361) · [输入分支与最终写回](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/quack/transform/hadamard.py#L710-L800)

<a id="detail-13"></a>

## 相同两条 DSL 调用，是否每个源都先写最终输出再触发

查同一函数中的 1927–1934 与 1961–1964 行。触发下游已具备发射资格与消费者可安全使用完整的数据，是两个有先后的问题。把 layernorm 的“先 store 后 trigger”套到此函数会给出反向顺序。

<a id="client-pdl-window-details"></a>

## PDL 设备动作前后访问哪些缓冲区

设备端 wait 保护真正依赖上游的读取；launch_dependents 表示允许下游 grid 提前开始，并不等于当前函数后续的每次写都已经完成。另核宿主 use_pdl、设备/目标与两次 launch 的流。

<a id="detail-15"></a>

## producer 与 consumer 各自何时推进 index 和 phase

producer acquire 等旧槽空，写数据或登记异步传输，再 commit。consumer wait 等这一轮数据可用，读取后 release。PipelineState 的 index 绕环时 phase 翻转，以区别同槽新旧数据；try_acquire/try_wait 返回的 token 只对应被查询的状态。mbarrier 数组按 stage 分开，transaction bytes 与线程到达数分开核。示意 MbarrierArray 设四级、每 stage 期望 1024 B。把该值当 arrive 的线程数会导致等待条件错误。

<a id="detail-16"></a>

## 不同 Pipeline 类如何决定谁发出完成信号

SM90 PipelineTmaAsync 由 TMA 的 transaction 完成更新 full barrier，producer_commit 可为空，消费者 release 归还空槽。Blackwell TmaUmma 是 TMA→UMMA，AsyncUmma 是异步线程→UMMA，UmmaAsync 是 UMMA→异步线程；2CTA 还要检查 leader/multicast。CpAsync 另核其拷贝组，ClcFetchAsync 等调度响应，TmaMultiConsumersAsync 的 release 要区分 op_type。S2G 的 TmaStore 以 bulk store 组跟踪，不能用 load barrier 替代。

<a id="detail-17"></a>

## prefetch_stages=3 的短循环如何理解

按允许的迭代先填充、稳态一进一出、最后排空。若总迭代少于预取深度，只能对有效迭代预取；缓冲区容量和 consumer 归还仍需代码保证。SM90+ 与实验性限制属于该旧版循环变换的声明，需核当前前端版本。

<a id="detail-18"></a>

## 何时需要参与 mask，何时需要整个 CTA 或 cluster

thread/block/grid 索引给本层坐标。sync_warp、ballot/redux 对参与的同 warp lane 生效，ballot 返回各 predicate 的位图；make_warp_uniform 向编译器传达一致性，不把不同值做归约。elect_one 只选发起者。sync_threads 的范围为 CTA，cluster barrier 有 arrive/wait 或 relaxed 变体；参与者和内存可见性依具体形式。redux 的整型 add 等与浮点 fmax/fmin 要分别核目标支持。三维索引按 (x,y,z) 读取，lane_idx 位于 0…31；block_idx、warp_idx 与 lane_idx 属不同层次。

<a id="detail-19"></a>

## 原子、缓存策略与拷贝完成各说明什么

静态示例取 1024 个 float，动态共享大小由 launch 给定并按地址对齐分片。atomic_add/cas 返回更新前的值；sem 与 scope 决定序和参与范围，ld 的 cache qualifier 不建立跨线程依赖。cp.async commit_group 只成组，wait_group(0) 等本发起者先前的组。warpgroup reg alloc/dealloc 是角色的寄存器配额，cvt_i8_bf16 等转换与 rcp_approx 的精度各有自己的合同。旧片段写出 alloc(128)、dealloc(64) 与 increase(255)/decrease(32)；PTX setmaxnreg 的立即数要求在 24…256 且为 8 的倍数，255 不能作为合法指令立即数，不能把此行当成已通过汇编。

<a id="detail-20"></a>

## PDL 中前驱会不会在设备上替宿主启动 softmax

宿主预先按同一 stream 的 PDL 配置提交两 kernel，主 grid 发 launch-completion 信号，后继在读取受依赖数据前等待。原伪码 cute.cluster_launch(softmax, …) 不能证明 device child launch；“Blackwell only”也与可用的 Hopper 程序依赖启动不符。是否省时需要两次实际 launch 和关键路径测量。

<a id="detail-21"></a>

## 分成 load、MMA、epilogue 三类 warp 是否一定完全重叠

独立角色用 full/empty phase 交换输入及 accumulator；leader 未提交或读方未释放就不能前推。该示例有 16 warp、512 线程及 TMA=32、MMA=256、epilogue=128 的配额说法；寄存器重新分配是特定架构指令及 warpgroup 协议，256 不能当逐线程可独占的通用上限。Hopper 也可有多角色；Mamba2 SSD 的多条流增加 barrier、寄存器与驻留成本。

<a id="sm120-source-dsl-annotations"></a>

## 4.4.2 的 SharedStorage 如何进入 kernel 作用域

该例的 @cute.struct 依赖真实 MemRange 类型注解，延迟字符串注解导致类定义时拒绝。使用在函数执行时建立的 struct 工厂，保留 MemRange 的长度和 Align，随后经词法作用域/实例字段供设备 kernel 引用；直接把 struct 类作为 Constexpr 实参仍在动态 SSA 转换处失败。此观察限定原 4.4.2、driver 580.105.08、SM120 路径。

<a id="sm120-source-dsl-staticargs"></a>

## 4.4.2 的 tile 除数和编译后实参怎样区分

原 cute.ceil_div(padded_M, Int32(N)) 在 derefine 合法化失败；静态 tile 大小给 Python 整数，动态 M 继续传动态值。另一个错误是把 11 个编译输入全带入只收 8 个动态输入的 warm callable。原 launcher 中三项 Constexpr 已固化；调用编译产物时传 tensor/动态 Int32，并在新库版本重验。

<a id="sm120-source-fa-plan"></a>

## 将量化移进 attention epilogue 还需要验证哪些条件

原方案保留主循环，从 FP32 acc_O 得到 BF16，再加载 gate、逐组取 amax、打包 e2m1 并写 scale。计划在 sV 死亡后复用空间放 32 KB sGate；宣称活跃峰值 64 KB 须用真实生命周期、对齐及 per-block 限额验证。约 130/200 µs、9–14× 都是估算。独立 non-warp-spec 方案假定 16 warp 共享一个 pipeline，或各用自己的 barrier storage。group 大小按线程解释；是否能到齐须用实际 producer、consumer、phase 与 expect_tx 字节核对。另一 GDN 实验中的单 pipeline 全员方案发生挂起，不能作为本算子的运行结果。

<a id="detail-25"></a>

## 2CTA epilogue 什么时候把 warp 分组从 4×1 改为 2×2

这个推导同时检查 cta_m==64 与 use_2cta_instrs 为真；该分支选 warp_m=2、warp_n=2，tile_m=min(cta_m,64)。其余分支默认 4×1。只知道启用了 2CTA 不能省掉 cta_m 条件。

<a id="detail-26"></a>

## cutez.compile 怎样生成候选、辨别缓存并决定返回值

普通可调用对象由原构造参数和 config 建立候选。修饰过的 host 函数将 tile、cluster 等编译参数放进实际 kwargs，再由签名确定缓存键。命中缓存时使用既有配置，未命中时才编译候选并在适配后的 runtime args 上比较。启用磁盘缓存还要求有 cache_path 且所有候选都没有 pre_hook。

<a id="predicates"></a>

## 具名实现的准入与分支

在 [按操作名查准入与选择条件](E70003-predicates.tsv) 中先匹配 operation，再在该实现分支代入 condition。“满足时拒绝”列出触发异常的表达式；“入口要求”需为真；“真 / 假的类型”的 outcome 依次给两种选择。谓词中的变量沿用所列接口或特化的参数名。同名函数的外层分支条件仍需同时满足，这些记录描述静态接口。

<a id="epi-width-and-stride"></a>

## 2CTA epilogue 的 N 宽和返回 stride 怎么算？

CUTLASS `982748aa` 与 `e8ecfad7` 的 CuTe DSL helper 都可代入 CTA=(64,128,64)、启用 2CTA、D 非 M-major、宽 16 bit。默认 warp 网格为 2×2，tile_m=64。C 为空时以 4096/tile_m=64 作 N 的性能目标，D 的最低 N 为 128/16×2=16，最终 N=64。构造 N 布局时传入 shape=(32,2)、stride=(1,64)。同一输入启用 16-bit 非 M-major C，性能目标改为 32，得到 shape=(16,2)、stride=(1,64)。两个布局的第二个索引都跳到偏移 64。保持 2×2，把 D 改成 6 bit 时，该分支要求 N≥128×2=256，给定 128 会抛 ValueError。

`e8ecfad7` 的接口可显式传 `tmem_warp_shape_mn=(4,1)`。对同一无 C、16-bit D，构造返回布局时的 N shape=(64,1)、stride=(1,128)；`982748aa` 接口没有这个关键字，调用先报 TypeError。以上是在两个原 helper 的宿主控制流中记录布局构造实参，未涉及 JIT 生成的访存指令或设备时长。

## 相关条目

[DSL 环形流水线的 stage 和 phase](E70013-warp-specialized-pipeline-stages.md) · [cp.async、TMA 与向量访存操作数](../ptx/E80003-async-bulk-copy-and-address-spaces.md)
