# E60008　CuTe 流水资源的生产、提交与等待

把 shared 槽的复用条件拆成两个事件：producer 已将对应 phase 的数据交给 consumer，以及 consumer 已完成所有还在引用该槽的异步工作。前者允许读取，后者允许下轮覆盖。多 stage 环每次绕回须推进 phase，不能仅看到相同槽号就读取。

适用条件为 CuTe C++，SM80/90/100 各机制独立，stage 数、phase、参与者和字节配平。

<a id="contract"></a>

## 输入和验证

SM80 cp.async 走 commit_group/wait_group 并按消费范围同步；Hopper TMA 需期待事务字节与 barrier phase，异步 GMMA 的操作数寿命持续至适当的 warpgroup 等待。若 A/B 共享 stage 索引，两侧实际可用 stage 数和 policy 必须相合。

<a id="native-warpgroup-commit-batch"></a>

## warpgroup_commit_batch

把先前发出的 WGMMA 操作提交为一组、建立寄存器操作次序和等待组退役是不同动作。commit_batch 不是 wait_group。wait_group<0> 要求已提交组全部退役；只做 commit_batch 时保留未完成的可能。

<a id="warpgroup-commit"></a>

## 提交和等待同一组异步操作

GMMA 的 warpgroup arrive、commit、wait 分隔寄存器依赖和已提交组。TMA store 有自己的 bulk group 与 wait；复用源 shared tile 前等待相应 store 已完成读取。

<a id="detail-4"></a>

wait<0> 等待选定协议的所有已提交组。不能把 GMMA group 的等待用于保证先前 TMA store 的源空间已经可改写。

<a id="detail-5"></a>

先识别实际等待对象、模板参数和进入该语句的条件。相邻操作按固定源码顺序列出，分支或循环可能使其在运行中不相邻，须回对应 control 和 stage。到达、发起、组提交与已完成不同。

<a id="detail-6"></a>

## 两组 ping-pong 如何防止同时使用同一份结果

传统协作由各 warp 共享 load/compute 阶段，专门 producer 可发 TMA，consumer 等相应 full barrier 再 MMA。ping-pong 让两组处理不同输出，OrderedSequenceBarrier 交接发起/epilogue 的顺序；LoadWarpOrderBarrier 在相应 load 组之间约束顺序。elect_one_sync 在同一 warp 选择一个实际发起 lane，不替代 128 线程 WGMMA 对齐参与，更不能跨整个 CTA 只选一个。

<a id="detail-7"></a>

## cooperative 沿 M 分块与 SM100 五角色的线程预算有何不同

Hopper cooperative 例两个 consumer warpgroup 同算一输出的大 tile，256 个 MMA 线程；ping-pong 则接不同 tile。SM100 可将 MMA、调度、主循环 load、epilogue load、epilogue 分开，Mamba2 的独立流可更多。增加角色带来线程、寄存器、barrier 驻留成本。时间由最慢生产或消费 stage 决定。mbarrier 是 SM80 已有的机制，TMA 的字节门槛与本次 asm 目标另核；named barrier 也早于 SM100。作者举约 5 vs 20 cycles、producer 24–40 个寄存器，缺原计时，仅作源例。

<a id="detail-8"></a>

## TMA multicast、DSM reduction 与 TMA store 各由谁等待

multicast 接收者由 cluster mask 指定；tensor map 在宿主用地址、rank、dtype、stride、box 和 OOB 选项编码。支持的读填充取决于所选数据类型及 map，不能把任意越界写变成安全访问。DSM reduction 要保证 peer 已建立并在远端访问完成前保持存活。S2G TMA 先让 shared 写入对异步代理可见，再跟踪 commit/wait group，不能用 G2S 的 transaction barrier 替代。

<a id="detail-9"></a>

## FP8 转换和 setmaxnreg 的吞吐能从向量长度直接算吗

E4M3/E5M2 的 packed 转换每条指令处理多元素，需核舍入、饱和、有效尾部与实际指令。Hopper 的 producer/consumer 可自愿调 warpgroup 寄存器上限，dec 腾出资源后 inc 才能满足；直接把每线程写成 256 个实际通用寄存器会误读配额语义。Ampere 不含该 SM90a 指令形式。

<a id="cpp-make-view"></a>

## 怎样判断 make_tensor 指向哪一块存储

make_tensor 组合 engine/iterator 与布局；由给定指针和 layout 得出非拥有型视图时，数据留在原空间。make_gmem_ptr、make_smem_ptr 与 TMEM 指针属于不同空间。

<a id="detail-11"></a>

把同一个指针分别与 (2,3):(1,2) 和 (2,3):(1,4) 组合，坐标 (1,2) 分别写偏移 5 与 9；未执行 copy 就不会搬动原数据。

<a id="atom"></a>

## 构造 atom 后哪些参数仍由 collective 决定

make_tiled_copy 或 make_tiled_mma 将原子动作嵌入 thread/value 布局。partition_S/D 或 fragment 的形状必须与选中 atom 匹配。Kernel schedule、cluster 和 epilogue 在 collective/builder 层继续约束，编译测试原名需用实际实例参数复读。

<a id="stages"></a>

## 同名 wait 由谁等待

warpgroup_wait、cp_async_wait、tma_store_wait 等待的队列不同。查实际发起和消费方、stage 号、phase 和 buffer 的复用时机；源码定义和实际硬件数据分别取证。

<a id="detail-14"></a>

## 从类型找到输入、输出与派生布局

流水的 stage 数属于具体模板。生产者和消费者配对时要核同一 SharedStorage、stage index 和 phase。[主循环如何选择 pipeline 类型](E60017-cutlass-traits-and-specializations.md)

<a id="detail-15"></a>

## 只看 copy 或 wait 的拼写能判断分片可以复用吗

warpgroup wait 约束 WGMMA group；cp.async.wait_group 等待本线程相应的 copy group；TMA 通过指定 mbarrier 的 phase 与交易字节通知读者。三种等待对应的操作和参与者不同。

<a id="client-r16-associated-types"></a>

## 各实现的输入与选择条件

Scale 与 accumulator 拷贝可以用不同的 pipeline。选定 collective 后，读取其具体 PipelineStorage 与 barrier 数，再核共享空间。[从 mainloop 输入选择实际 collective](E60012-collective-mainloop-selection.md)

<a id="detail-17"></a>

## StageCountAuto 和 KernelScheduleAuto 各能保证什么

按 ArchTag、OpClass、A/B/C 类型、stride/对齐、tile 和 cluster 选择 builder specialization，取 CollectiveOp。自动级数受每级字节、shared carveout 约束；自动 schedule 是编译时选择，实际最优须计时。SM100 的 1SM/2SM 族还区分 scheduler 与 accumulator 两个 pipeline 深度；SM120 的 cooperative/ping-pong 及窄格式实例需另取其 builder。文件目录和 tag 名称属于实现索引。

<a id="predicates"></a>

## 具名实现的准入与分支

在 [按操作名查准入与选择条件](E60008-predicates.tsv) 中先匹配 operation，再在该实现分支代入 condition。“满足时拒绝”列出触发异常的表达式；“入口要求”需为真；“真 / 假的类型”的 outcome 依次给两种选择。implementation 有值时给出声明该选择的实现。空单元格表示此表只给出了接口或字段和局部条件。同名函数的外层分支条件仍需同时满足，这些记录描述静态接口。

<a id="type-selections"></a>

## 例 77 的 Q/K/V 各占多少流水级

普通前向、MLA 与生成 kernel 的 K/V 级数依赖不同输入。先按 mainloop 类匹配，再把元素字节数或 tile 的 N 代入。 [查看完整定义与用例（CUTLASS e8ecfad7）](E60008-type-selections.tsv)

## 相关条目

[DSL 环形流水线的 stage 和 phase](../cute-dsl/E70013-warp-specialized-pipeline-stages.md) · [mbarrier、fence、atom 和 cluster 同步](../ptx/E80004-barriers-fences-and-memory-orders.md)
