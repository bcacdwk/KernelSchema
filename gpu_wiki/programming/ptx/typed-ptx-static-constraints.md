# PTX wrapper 的参与范围、语义与类型条件

[编译问题入口](../cute-cpp/diagnosing-instantiation-errors.md) · [GPU Wiki](../../README.md#by-problem)

<a id="decide-predicates"></a>

## 哪些输入会触发编译或运行门禁

先把输入代入右列的布尔式。编译期约束要求表达式为真；条件中出现的 mode 序号依照这个特化的张量布局。

### 生产者、消费者与完成

| 需满足的条件 | 生效的特化或路径 |
|---|---|
| <a id="decision-34b57fd16718"></a><code>__scope == scope_cta &#124;&#124; __scope == scope_cluster</code> | <code>mbarrier_arrive</code> <br> <code>mbarrier_arrive_expect_tx</code> |
| <a id="decision-6160e3f78c7c"></a><code>__scope == scope_cta &#124;&#124; __scope == scope_cluster &#124;&#124; __scope == scope_gpu &#124;&#124; __scope == scope_sys</code> | <code>multimem_ld_reduce</code> |
| <a id="decision-9130bcb3faed"></a><code>__sem == sem_relaxed &#124;&#124; __sem == sem_acquire</code> | <code>multimem_ld_reduce</code> |

固定源码示例。[mbarrier_arrive.h L133-L133](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/__ptx/instructions/generated/mbarrier_arrive.h#L133-L133) · [mbarrier_arrive_expect_tx.h L119-L119](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/__ptx/instructions/generated/mbarrier_arrive_expect_tx.h#L119-L119)

### 返回值、状态与作用域

| 需满足的条件 | 生效的特化或路径 |
|---|---|
| <a id="decision-aae476a6c5b4"></a><code>__op == op_add &#124;&#124; __op == op_min &#124;&#124; __op == op_max &#124;&#124; __op == op_inc &#124;&#124; __op == op_dec &#124;&#124; __op == op_and_op &#124;&#124; __op == op_or_op &#124;&#124; __op == op_xor_op</code> | <code>cp_reduce_async_bulk_tensor</code> |
| <a id="decision-01f5045fb3bd"></a><code>__op == op_min &#124;&#124; __op == op_max</code> | <code>tcgen05_ld_red_16x32bx2</code> <br> <code>tcgen05_ld_red_16x32bx2_abs</code> <br> <code>tcgen05_ld_red_32x32b</code> <br> <code>tcgen05_ld_red_32x32b_abs</code> |

固定源码示例。[cp_reduce_async_bulk_tensor.h L129-L131](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/__ptx/instructions/generated/cp_reduce_async_bulk_tensor.h#L129-L131) · [tcgen05_ld.h L10182-L10182](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/__ptx/instructions/generated/tcgen05_ld.h#L10182-L10182)

### 存储空间、地址与对齐

| 需满足的条件 | 生效的特化或路径 |
|---|---|
| <a id="decision-b06ccb677c47"></a><code>sizeof(_B256) == 32</code> | <code>ld</code> <br> <code>ld_L1_evict_first</code> <br> <code>ld_L1_evict_first_L2_cache_hint</code> <br> <code>ld_L1_evict_last</code> <br> <code>ld_L1_evict_last_L2_cache_hint</code> <br> <code>ld_L1_no_allocate</code> <br> <code>ld_L1_no_allocate_L2_cache_hint</code> |
| <a id="decision-6bb537dd6aa5"></a><code>sizeof(_B256) == 32</code> | <code>ld_L2_cache_hint</code> <br> <code>ld_nc</code> <br> <code>ld_nc_L1_evict_first</code> <br> <code>ld_nc_L1_evict_first_L2_cache_hint</code> <br> <code>ld_nc_L1_evict_last</code> <br> <code>ld_nc_L1_evict_last_L2_cache_hint</code> <br> <code>ld_nc_L1_no_allocate</code> |
| <a id="decision-0b965ac1b819"></a><code>sizeof(_B256) == 32</code> | <code>ld_nc_L1_no_allocate_L2_cache_hint</code> <br> <code>ld_nc_L2_cache_hint</code> <br> <code>st</code> <br> <code>st_L1_evict_first</code> <br> <code>st_L1_evict_first_L2_cache_hint</code> <br> <code>st_L1_evict_last</code> <br> <code>st_L1_evict_last_L2_cache_hint</code> |
| <a id="decision-1acdd4add905"></a><code>sizeof(_B256) == 32</code> | <code>st_L1_no_allocate</code> <br> <code>st_L1_no_allocate_L2_cache_hint</code> <br> <code>st_L2_cache_hint</code> |
| <a id="decision-56f185e63b15"></a><code>sizeof(_B8) == 1</code> | <code>ld</code> <br> <code>ld_L1_evict_first</code> <br> <code>ld_L1_evict_first_L2_256B</code> <br> <code>ld_L1_evict_first_L2_cache_hint</code> <br> <code>ld_L1_evict_first_L2_cache_hint_L2_256B</code> <br> <code>ld_L1_evict_last</code> <br> <code>ld_L1_evict_last_L2_256B</code> |
| <a id="decision-003c50c9255b"></a><code>sizeof(_B8) == 1</code> | <code>ld_L1_evict_last_L2_cache_hint</code> <br> <code>ld_L1_evict_last_L2_cache_hint_L2_256B</code> <br> <code>ld_L1_no_allocate</code> <br> <code>ld_L1_no_allocate_L2_256B</code> <br> <code>ld_L1_no_allocate_L2_cache_hint</code> <br> <code>ld_L1_no_allocate_L2_cache_hint_L2_256B</code> <br> <code>ld_L2_256B</code> |
| <a id="decision-dbc4e7ee950d"></a><code>sizeof(_B8) == 1</code> | <code>ld_L2_cache_hint</code> <br> <code>ld_L2_cache_hint_L2_256B</code> <br> <code>ld_nc</code> <br> <code>ld_nc_L1_evict_first</code> <br> <code>ld_nc_L1_evict_first_L2_256B</code> <br> <code>ld_nc_L1_evict_first_L2_cache_hint</code> <br> <code>ld_nc_L1_evict_first_L2_cache_hint_L2_256B</code> |
| <a id="decision-7e1a826cc32f"></a><code>sizeof(_B8) == 1</code> | <code>ld_nc_L1_evict_last</code> <br> <code>ld_nc_L1_evict_last_L2_256B</code> <br> <code>ld_nc_L1_evict_last_L2_cache_hint</code> <br> <code>ld_nc_L1_evict_last_L2_cache_hint_L2_256B</code> <br> <code>ld_nc_L1_no_allocate</code> <br> <code>ld_nc_L1_no_allocate_L2_256B</code> <br> <code>ld_nc_L1_no_allocate_L2_cache_hint</code> |
| <a id="decision-a5c825eac83e"></a><code>sizeof(_B8) == 1</code> | <code>ld_nc_L1_no_allocate_L2_cache_hint_L2_256B</code> <br> <code>ld_nc_L2_256B</code> <br> <code>ld_nc_L2_cache_hint</code> <br> <code>ld_nc_L2_cache_hint_L2_256B</code> <br> <code>st</code> <br> <code>st_L1_evict_first</code> <br> <code>st_L1_evict_first_L2_cache_hint</code> |
| <a id="decision-211743931e6a"></a><code>sizeof(_B8) == 1</code> | <code>st_L1_evict_last</code> <br> <code>st_L1_evict_last_L2_cache_hint</code> <br> <code>st_L1_no_allocate</code> <br> <code>st_L1_no_allocate_L2_cache_hint</code> <br> <code>st_L2_cache_hint</code> |
| <a id="decision-6af9d4fdf5a6"></a><code>sizeof(_Type) == 4 &#124;&#124; sizeof(_Type) == 8</code> | <code>cp_reduce_async_bulk</code> <br> <code>st_async</code> |

固定源码示例。[cp_reduce_async_bulk.h L670-L670](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/__ptx/instructions/generated/cp_reduce_async_bulk.h#L670-L670) · [ld.h L1004-L1004](https://github.com/NVIDIA/cccl/blob/876867684f7fac130e0f5911236e0a92a970d4fd/libcudacxx/include/cuda/__ptx/instructions/generated/ld.h#L1004-L1004)
