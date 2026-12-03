# fp8_scaled_fused_moe：事实去向

三份 plan 未改；旧十一条与新十一条对应。

默认配置是CFG=-2经_pick_cfg到-1、TUNE=1340710926（位1/2/3/13/15/16/19/21/22/23/24/25/26/27/30）、PDL=1、TSTORE/MTMAX/DBG=0、图开启。solution.py::_build仅10.3生成103a；其他能力MOE_NO_UMMA强制S路径。实测L20D/148SM只证明构建分支，不填硬件占位。

| 事实 | 当前落点及限定 |
| --- | --- |
| 路由主干 | 新三份selected_for与moe_kernel.cu::moe_launch。R=T*8；wmode39/36/60/0互斥几何门保持，族范围不是root窄when。 |
| 多块/非RFS前缀 | 新两条；routing_count/ss与routing_fused256。前者R>3072，后者I256、256<R<1024，不能组合；RFS由bit15、非FIXL2限定。内部原子序不同但FIN按row_of_route聚集。 |
| G1静态/G2队列 | 新两条；umma_gemmPT7。G1宏守卫macro_bound>g+2防末票/seed死票，收尾rendezvous发布票；G2用另一字。wmode36不套用这两条的选择门。 |
| ds-major | 新单中间块条；wmode36的G1恒QUEUE、G2恒n1fast静态，先存后refill；R>3072叠双路由、H7168叠FIN chunk，缓存带另判。 |
| FIN映射 | 新终写分区及三份Work_schedule::FIN。root H2048两行只是一般chunk的特例，case2/4实际512/3584 CTA，不能用两行公式外推。 |
| QDQ/激活 | 各Math/Arithmetic及新激活条。QDQ2都近似倒数；QDQ1 root近似倒数，SK/S精确除法；S固定exp，不能套tanh开关。 |
| ZEL | root Math/Ledger/Flow/REALIZATION和新零载荷条。仅检查sa/scores/w1s/w2s有限，不检查权重载荷与alpha/beta/limit；有限输入构造是精确性前提。SK/S无verdict发布，不能因为有守卫就称支持短路。 |
| A装载及B提升 | 新装载条；moe_get_bmap/umma_gemmPT7。GA2限MODE2，wmode36独立bit26，OOB零填充必须配valid_rows。 |
| PDL/图 | 三份Flow及新提交条。SK链头pdl0，FIXUP等kernel_done；S两个GEMM普通启动，routing提前trigger无可提前的后继；图重放数据重算。 |

缓存判据不可合并：G2的strm2用Rvalid*H*2，FIN与host的c2b用R*H*2；稀疏路由可以分叉。LP2带(24,48]MB把G2门抬到48MB（不能改~0ull，否则编译折叠引发spill），FIN仍ldcs；一般>48MB的G2走两相smem暂存与16B stcs，n1fast例外为cs.v8直存；(48,80]MB的PW用plain与持久窗口。LP2+bit27另可同时给G2/FIN挂窗口。预留≤56MB、hitRatio受56MB限制；无窗口eager重置persisting集合并释放限额，捕获内不能做。pre_code独立用Rvalid*2I>24MB，G1 stcs、ACT ldcs，不借c2b判断。出处：moe_launch、ensure_l2pers及PT7存储分支。

图第二次同shape/指针录制，键含T/H/I/E/topk/e_offset/hs_stride/device及所有指针；shape变化清scratch/GRAPHS/FAST。__call__用id(topk_ids)并逐个对象身份核验，forward按标量/data_ptr；两快道都核配置，但跳过eager的128对齐、E≤256、dtype/连续性守卫，因此布局不变是重放前提。L2窗口属性可随图记录，预留/复位只在eager。

未展开独立机制：FUSE1/2消除pre_code与ACT；bit29 PF侧流标志流水；bit20 AP已因持久G2占满寄存器死锁被拒；FIXL2将fixup融合SK并加计数器。其他非默认PM64/N1D/S4/PE/TB/GRIDCAP、窗口、DEEP-T/BN128、GQ、RFT、ACTM、TMA尾部只登记源码定位，不宣称已用。wmode1/2等域外或需override；umma_gemm2/2T/P/PT、zero_detect、finalize_kernel8、act_kernel v1无启动点，不据定义声明cluster执行层级。出处均moe_kernel.cu同名函数/bit注记。

证据边界：ncu/7.csv为root窄实例、0.csv为RFS SK；非RFS中间带与S路径无scored样本；G1静态只[16384,49152)有ncu/9.csv。比较器公式未提供，硬件占位不变。
