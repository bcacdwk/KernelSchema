# H100 硬件与适用口径

此处资料的作者只标 H100 或 SM90。共享内存、warp 数据交换和教材假设按各自原机读。 [Wiki 入口](../../README.md)

<a id="on-chip-memory"></a>

### 片上存储

如何将具名 H100 的每 SM 容量与跨架构教材里的范围区分开？

<a id="reading-h1-illustration"></a>

FlyDSL 教材列的 NVIDIA/AMD SMEM、LDS 和寄存器范围未给具体型号。QuACK 的 Hopper 示意写 192–256 KB，H100 卡档则按 SM 记可配置共享内存至 228 KB。文章里的存储层时间/带宽是说明性范围。 不能用其数作某一 CTA 的可申请上限，也不能放入特定 probe 的实测栏。

**固定软件选型或实现条件**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="v-0a22d37fe5d2"></a>shared memory, SMEM, Shared Memory | 192-256 KB | H100,Hopper,h100,hopper（库或项目条件）；H100,Hopper,h100,hopper | [2025-07-10-membound-sol.md L55](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/media/2025-07-10-membound-sol.md?plain=1#L55) |
| <a id="v-7dab3297b8eb"></a>shared memory, DRAM, SMEM, HBM3, memory hierarchy | ~10-20 ns；~150-200 ns；~400ns；&gt;100 TB/s；~20-30 TB/s；~5-10 TB/s；3.35 TB/s | A100,H100,h100（库或项目条件）；A100,H100,h100 | [2025-07-10-membound-sol.md L79](https://github.com/Dao-AILab/quack/blob/0735c7d47572bff49b334d5edf35731dffbd2465/media/2025-07-10-membound-sol.md?plain=1#L79) |

<a id="source-assumptions"></a>

### 资料中使用的设备假设

**固定软件选型或实现条件**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="v-93a5f497168f"></a>SMEM | 228 KB；~3 KB；224 KB | Backward only, custom tile choices / Hardware Constraints (H100)（库或项目条件）；Backward only, custom tile choices / Hardware Constraints (H100) | [SM90_BLOCK_SIZE_TUNING.md L22](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/AI/SM90_BLOCK_SIZE_TUNING.md?plain=1#L22) |
| <a id="v-e9c5b1e1d6cd"></a>smem | 96KB | H100（库或项目条件）；H100 | [flash_fwd_launch_template.h L305](https://github.com/Dao-AILab/flash-attention/blob/6f644f9eb89c0572887986187cb0efca285a50f5/csrc/flash_attn/src/flash_fwd_launch_template.h#L305) · [flash_fwd_launch_template.h L248](https://github.com/tlc-pack/libflash_attn/blob/07ba35bae96900e51b4d63ef3487ba24850da870/src/flash_fwd_launch_template.h#L248) |

<a id="inflight-bandwidth-estimate"></a>

## 带宽目标应怎样换算成每 SM 未完成字节数？

用目标字节/秒乘加载延迟秒可得全卡需在途字节，再除实际参与的 SM 数；例如 3 TB/s、500 ns、132 个等效 SM，得到约 11.4 kB/SM。旧文的约 90% 峰值估计另给 H100 32 KB/SM、H200/B200 64 KB/SM，缺该表每项的独立实测条件，应用时按实测延迟、有效带宽和活跃 SM 重算。 [旧章原位置](https://github.com/alibaba/atrex-kernel-agent/blob/ebce3d754c46287d8008352c0a012b12f4f0651c/gpu-wiki/docs/nvidia/common/ref-docs/gpu-architecture-deep-dive.md?plain=1#L112-L127)
