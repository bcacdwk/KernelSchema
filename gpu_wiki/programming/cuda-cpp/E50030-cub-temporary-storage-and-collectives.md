# E50030　CUB 临时存储与集合算法调用

CUB 的 DeviceScan/DeviceReduce 等先以 d_temp_storage=nullptr 查询所需字节，分配后用相同类型、元素数、stream 和 policy 实际发射，等待该 stream 再读结果。缓存可复用到足够容量且上次工作已结束时；重叠执行不能复用同一可写区。

适用条件为 CUDA C++，CCCL/CUB 具体 policy、类型、tile 与版本，host 申请/发射分开。

<a id="contract"></a>

## 输入和验证

BlockLoad/Store/Scan 是 CTA 集合操作，参与线程和 TempStorage 对应同一 block。尾块要传真实 valid_items 或屏蔽无效加载，在 shared 临时区给下一集合操作重用前执行该调用要求的同步。

<a id="scan"></a>

## 两次调用与含初值的 scan

InclusiveSum 对 [2,3,5] 写 [2,5,10]；ExclusiveSum 将 0 作为初值写 [0,2,5]。先准备 3 项输入/输出与 stream，再以空 workspace 调用对应 DeviceScan 取得 bytes，cudaMalloc 至少该字节数，用相同参数再调用，等待 stream 后比较三个位置。元素数为 3，临时存储按字节分配。

## 相关条目

[Thrust 迭代器与 policy 重载](E50019-thrust-iterator-and-policy-overloads.md) · [库操作的形状、容量与返回值](E50025-library-api-arguments-and-results.md)
