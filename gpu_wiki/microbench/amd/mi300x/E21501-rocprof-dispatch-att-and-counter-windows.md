# E21501 MI300X 的 dispatch、ATT 与计数器采集

MI300X/gfx942、ROCm 7.0.1、rocprofv3 1.0.0 的 GDR kernel 中，一条 buffer_load_dwordx4 有 hit=2352、stall=507076。ATT 的该指令样本、PMC 计数和 dispatch 墙钟属于不同口径。

**怎样区分系统 trace、ATT、PMC、导出与配置缓冲区？**

<a id="att-hit-stall"></a>

## 同一条 MI300X 指令的 HIT 与 STALL 是什么来源？

固定旧报告标 ROCm 7.0.1、MI300X/gfx942、rocprofv3 1.0.0。 作者的 chunk_gated_delta_rule_fwd_kernel_h_blockdim64 摘录在代码行 280 的 buffer_load_dwordx4 有 hit=2352、stall=507076，代码行 290 的 dwordx2 为 2352/440816，行 275 的 dwordx4 为 2352/373356。 它们是原 trace 导出的两列，实际卡与生产版本来自章首，不能从源码位置标签换算 ns，或独自判定缺少哪条预取。 原二进制 trace/decoder 可用性另核。

<a id="profiler-buffer"></a>

## rocprof 说明的 1 GB 和 64 KB 能否当作 GPU 容量？

这两个数在 rocprofv3 的 Perfetto Integration 段，紧跟 --sys-trace -f pftrace、--perfetto-buffer-size 2097152 和 --perfetto-buffer-fill-policy ring_buffer 的示例。 旧说明称 Perfetto trace buffer 默认 1 GB、此采集器的共享缓冲默认 64 KB，而 system backend 另需 traced daemon。 按实际 rocprofv3 版核对默认参数，不能并入卡上 HBM 总量或每个工作组可用 LDS。

<a id="tool-versions"></a>

## 工具说明中的版本和已观测 trace 如何分开？

MI300X/gfx942 的指令级说明写 ROCm 7.0.1、rocprofv3 1.0.0，CDNA4/gfx950 的另一份 guide 在 2026-03-28 更新，更新日期不能给另一份 trace 定版本。 AMD 原通用入口使用 /opt/rocm/bin 下 rocprofv3 做应用 tracing 或计数器采集，ATT 指令解码另需对应 decoder。 Hopper 工具说明只将 CUDA 12.x、SM90 及 H20/H100/H200 列为目标环境，未提供一个真实报告的生产版。

<a id="static-export"></a>

## 导出 AMDGCN、MLIR 与运行时性能数据

旧示意区分 AMDGCN_ENABLE_DUMP=1 的 ISA 文本与 MLIR_ENABLE_DUMP=1 的 IR，内存调试则通过 HSA_TOOLS_LIB 指向 librocm-debug-agent.so.2 并设置 HSA_ENABLE_DEBUG=1，示例构建使用 -ggdb -O0。 调试构建的指令/时长不同于优化产物，这些选项也不会自行生成 rocprofv3 counter 或 ATT 报告。 原版本、实际库和运行输出仍应与本机对应。

<a id="dispatch-selection"></a>

## 选择同一次 dispatch 与采集工具

在 ROCm 主机上，把 `APP` 设为待采集的可执行文件路径，把 `DECODER_DIR` 设为包含兼容 ATT 解码库的目录。解码器选项放在独立的 `--` 之前，应用程序及其参数放在之后。

```sh
rocprofv3 --att --att-library-path "$DECODER_DIR" -- "$APP"
```

下表给出其他 `rocprofv3` 参数组合。`JOB` 表示采集任务配置文件，`COUNTERS` 表示自定义事件定义文件，`PID` 表示已有进程的数字 ID。

| 问题 | 参数或示例 | 输出的范围 |
| --- | --- | --- |
| 采集指令轨迹 | 用上例选解码器；若用 job 限定 dispatch，可在 `--` 前添加 `-i "$JOB"` | ATT 记录须与解码库版本及本次 HSACO 匹配。若目标是 Python 脚本，将程序部分换成 `-- python3 "$SCRIPT"`，SCRIPT 为脚本路径。 |
| 计数器是否可用 | `--list-avail`；用 `--extra-counters "$COUNTERS"` 加载自定义事件 | 可列出可用事件；计数需要选择事件并执行相应 kernel。 |
| 取指定窗口的计数 | `--kernel-iteration-range 5-10 --pmc SQ_LDS_BANK_CONFLICT -- ./app` | 按指定迭代窗口统计。其他曾用事件包括 SQ_INSTS_VMEM_RD、SQ_INSTS_VMEM_WR、SPI_RA_VGPR_SGPR_FULL_CSN 和 TCP_TCC_MISS。用 `-d` 选择输出目录。 |
| 对齐系统与 kernel 时间窗 | `--runtime-trace --output-format csv -- ./app`；附加已有进程用 `--attach "$PID" --sys-trace` 或 `-p "$PID" --kernel-trace` | CSV 内分别读取运行时调用、系统时间线或指定 dispatch。 |
| 定位 PC 采样 | `--pc-sampling-beta-enabled --pc-sampling-unit time --pc-sampling-method host_trap --pc-sampling-interval 1000 -- ./app` | 样本的单位、方法和间隔决定 PC 命中数的含义。 |

<a id="att-and-pmc"></a>

## ATT 与 PMC 应在同一 YAML 里合并成一次测量吗？

该 MI300X 资料使用 ROCm 7.0.1、rocprofv3 1.0.0。 ATT 需要可加载的 decoder 动态库和匹配的 AQL Profile，检查 LD_LIBRARY_PATH 与 --att-library-path，将内核源码、对应 HSACO 与采集到的 shader data 配对。 原例中的相对 output_directory 依赖工作目录。 两个 YAML job 可能各自运行整个脚本，不能视作同次内核同时采集。 可单独采 ATT，再用 PMC 读 SQ_LDS_BANK_CONFLICT、读/写的 VMEM 与 SPI 资源计数，注明运行、采样和字段单位。 出现 INVALID_SHADER_DATA 或从 Bazel 的隔离环境运行时，先核 AQL/decoder 版本及传给 worker 的库和可见 GPU，保留原退出错误，命令本身不是可二次导入的 trace。

<a id="trace-identity"></a>

## 系统 trace、PMC、ATT 与 NCU 的采集范围

rocprofv3 的 --hip-trace 或 --sys-trace 采集 API 或系统时间线，--pmc 可请求 SQ_LDS_BANK_CONFLICT 等硬件事件，ATT 的原二进制还要用版本匹配的 decoder。 旧指南称 --stats 的默认内容与旧 rocprof 的 kernel 统计不同，需实际检查输出是 dispatch 列还是汇总。 参考表列 CSV/JSON/pftrace/OTF2/rocpd、Perfetto UI 等输出，NVIDIA 的报告则为 .ncu-rep 或导出的 CSV，另用 Nsight Systems 读系统级时间线。 跨工具同名字段和时间单位不能合并。

## 相关实验与规格

[MI300X 的硬件规格与适用条件](../../../hardware/amd/E10018-mi300x-hardware-specifications.md)
