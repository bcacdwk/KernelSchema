# H800-SXM5 硬件与适用口径

H800 SXM5 项目的工作负载估算依赖它的实际时钟与运行形状。频率改变时应重算依赖该时钟的上界。 [Wiki 入口](../../README.md)

<a id="execution-limits"></a>

### 执行资源与启动上限

**固定软件选型或实现条件**

适用范围：H800 SXM5（库或项目条件）；作者 MLA roofline 分析；频率依具体运行，计算原段；不跨作额定或发布规格。 · 证据：[20250422-new-kernel-deep-dive.md L13](https://github.com/deepseek-ai/FlashMLA/blob/9241ae3ef9bac614dd25e45e507e089f888280e0/docs/20250422-new-kernel-deep-dive.md?plain=1#L13)

| 参数或技术问题 | 值与原单位 |
| --- | --- |
| <a id="v-25914dfb593b"></a>author nominal compute basis | 990 TFlops |
| <a id="v-9b412c010ae7"></a>reported throttled clock | ~1600 MHz |
| <a id="v-dd50077d65e7"></a>practical peak under throttling | ~865 TFlops |

<a id="memory"></a>

### 显存与带宽

**固定软件选型或实现条件**

| 参数或技术问题 | 值与原单位 | 适用范围 | 证据 |
| --- | --- | --- | --- |
| <a id="v-69ff4528c266"></a>author nominal HBM efficiency basis | 3.35 TB/s | H800 SXM5（库或项目条件）；作者 MLA roofline 分析；频率依具体运行，计算原段；不跨作额定或发布规格。 | [20250422-new-kernel-deep-dive.md L13](https://github.com/deepseek-ai/FlashMLA/blob/9241ae3ef9bac614dd25e45e507e089f888280e0/docs/20250422-new-kernel-deep-dive.md?plain=1#L13) |

<a id="flashmla-sparse-decode"></a>

## H800 SXM5 的稀疏 MLA 为何让两个 CTA 交换已解量化的 KV？

每个 token 有 512 个 E4M3、4 个 FP32 scale 和 64 个 BF16 RoPE 元素，共 656 B。每个 CTA 管 64 个 query head。按作者 132 SM、1.83 GHz 和 989 TFLOP/s 的工作模型，MMA 每 token 约 34 cycles，而对全 512 个量独立转换约需 50 cycles。两者均按指令吞吐推算。作者把两个 CTA 放在同一 cluster，各以 128-bit load 取一半 KV、解量化并用 st.async 写入对方的 shared memory，完成后用 cluster transaction barrier 同步。

B=128、128 heads、s_q=2、topk=2048 时，作者报告 crossover 版本 410 TFLOP/s，先前的 FP8 sparse kernel 为 250 TFLOP/s。topk=32768 的另一次报告上至 460 TFLOP/s。640 TFLOP/s 属此前 BF16 dense 路径，输入工作量另计。 [作者原件](https://github.com/deepseek-ai/FlashMLA/blob/9241ae3ef9bac614dd25e45e507e089f888280e0/docs/20250929-hopper-fp8-sparse-deep-dive.md?plain=1#L7-L50) · [原项目许可](https://github.com/deepseek-ai/FlashMLA/blob/9241ae3ef9bac614dd25e45e507e089f888280e0/LICENSE#L1-L4)

<a id="flashmla-dense-roof"></a>

## H800 稠密 MLA 在什么条件下从带宽转为计算受限？

对 BF16、KV 长度大于活跃 query 数很多时，作者取运算量约 2h_q s_q s_k(d_k+d_v)，主要读量约 2s_k d_k B，算术强度为 h_q s_q(d_k+d_v)/d_k。若 K、V 维度近似，可用约 2h_q s_q FLOP/B 初筛。H800 SXM5 标称 3.35 TB/s、990 TFLOP/s；作者该机降频约 1,600 MHz，将理论算力改为约 865 TFLOP/s，分界约 h_q s_q=128。应按实际运行时钟和维度复算。

老版 compute-bound 约 580 TFLOP/s、带宽受限约 3,000 GB/s。新排程将占 32,768 寄存器的输出拆成两个 64×256 块交给不同 warpgroup，新版计算窗可达 660 TFLOP/s。作者按降频理论峰值称最高约 80%，带宽窗仍约 3 TB/s，较旧 ping-pong 版约慢 2%。两组极值分别属于不同输入。 [作者原件](https://github.com/deepseek-ai/FlashMLA/blob/9241ae3ef9bac614dd25e45e507e089f888280e0/docs/20250422-new-kernel-deep-dive.md?plain=1#L3-L57) · [原项目许可](https://github.com/deepseek-ai/FlashMLA/blob/9241ae3ef9bac614dd25e45e507e089f888280e0/LICENSE#L1-L4)

<a id="flashmla-published-shapes"></a>

## 同一项目的稀疏预填、稠密解码和稀疏解码该选哪组数据？

FlashMLA 在 H800 SXM5 / CUDA 12.8 的不同报告中，稠密解码的带宽窗可达 3,000 GB/s、计算窗可达 660 TFLOP/s；稀疏 decode 的 FP8 cache、BF16 MMA 计算窗为 410 TFLOP/s，稀疏 prefill 前向另报 640 TFLOP/s。2025-04-22 版的 5%–15% 仅是开发者对该版计算受限负载的报告。前向/反向、稀疏/稠密和数据类型应分别保留。 [作者原件](https://github.com/deepseek-ai/FlashMLA/blob/9241ae3ef9bac614dd25e45e507e089f888280e0/README.md?plain=1#L21-L51) · [原项目许可](https://github.com/deepseek-ai/FlashMLA/blob/9241ae3ef9bac614dd25e45e507e089f888280e0/LICENSE#L1-L4)

<a id="flashmla-kv-bytes"></a>

## 稀疏 MQA 的 FP8 cache 每 token 为什么恰为 656 B？

该版本将稀疏 decode 的架构支持写为 SM90/SM100、MQA、带 scale 的 FP8 KV。按 token 顺序先存 512 B 的未加 RoPE 的 E4M3，再存 16 B、4 个 FP32 scale（每 128 个量一个），最后 128 B 存 64 个保持 BF16 的 RoPE 元素。合计 656 B；载入后才解量化为 BF16 参与矩阵乘。 [作者原件](https://github.com/deepseek-ai/FlashMLA/blob/9241ae3ef9bac614dd25e45e507e089f888280e0/README.md?plain=1#L64-L121) · [原项目许可](https://github.com/deepseek-ai/FlashMLA/blob/9241ae3ef9bac614dd25e45e507e089f888280e0/LICENSE#L1-L4)
