# 4K 最佳版改动清单

最高轮 `p27-uniform-meta` 为 **21,589.68 新算 tokens/s/卡**，换输入的独立复测 `p27-meta-holdout` 为 **21,526.08**。两轮使用同一组优化。完整入口和约束见 [README](README.md)。

## 1. 直接影响跑分的五项改动

| 改动 | 实现和生效条件 | 对照和证据 |
| --- | --- | --- |
| **接入 DeepGEMM MegaMoE** | `integrate_uniform_replicas.py` 在源权重预打包前保留原始 gate-first MXFP4 权重和 scale，首调用原生路径生成参考，再转换为 DeepGEMM 布局。沿用现有 TP 设备通信组和参数存储，建两份对称工作区。前 20 层每 rank 4,096 行，后 20 层每 rank 128 行。激活实时量化为 MXFP8，真实写入当前 top-k ID 和路由权重，再调用 `fp8_fp4_mega_moe`。 | 只替换前 20 层的早期 A/B 为 **15,661.32 → 18,846.35**。已有 `wo_a` 基线加上 128 行尾段为 **19,211.56 → 19,665.91**。 [接入代码](integrate_uniform_replicas.py) · [权重存储复用](storage_swap.py) |
| **BF16 `wo_a` 输出投影** | `bf16_projection.py` 在 NPU Prefill、连续 BF16、激活 `[4096,8,4096]` 和权重 `[8,1024,4096]` 时，用 `npu_transpose_batchmatmul` 合并布局变换和 BMM。每层每个匹配形状首调用与原 `einsum` 做逐位比较。 | 4K 单层 **0.8710 → 0.6779 ms**，输出逐位一致。叠加前 20 层 MegaMoE 的整模实验达到 **19,211.56**，独立复测 **19,213.55**。 [投影代码](bf16_projection.py) |
| **Engram 查表预取** | `prefetch_existing.py` 在模型生成本批哈希后，沿用 TP group 在 NPU 侧流把各列的 ID 发给权重所属 rank，并交换查表结果。消费侧等事件后再使用。输入必须是等行数、非空的八卡 Prefill，其他输入沿用原 lookup。利用本批模型哈希的范围约束，移除了热路径会同步主机的 `.item()` 校验。 | 两套同输入 A/B 为 **19,724.02 → 20,882.69（+5.87%）**、**19,432.54 → 20,803.92（+7.06%）**。这是侧流与去同步的合并收益。 [预取](prefetch_existing.py) · [按列打包与还原](engram_columns.py) |
| **32 个冗余专家静态均摊** | `p27-uniform-replicas.json` 冻结 384 个逻辑专家和 32 个冗余副本的位置，八卡各 52 个物理槽。在模拟轮转负载下重新分放已有副本，减小最忙 rank 的专家行数。加载后比较完整物理到逻辑映射，并在主入口验证布局文件 SHA。 | 独立输入同配置的布局 A/B 为 **20,728.29 → 21,237.58（+2.46%）**。 [布局文件](p27-uniform-replicas.json) · [启动时核对](bench_uniform_metadata.py) |
| **Lightning Indexer AICPU 分核 metadata** | 在 dense QLI 和 sparse QSLI 的 `build_metadata` 入口按 `batch==1` 接入独立命名的 AICPU 调度，使用当前请求的长度、mask 和实际张量形状生成 metadata。多请求走原实现。每种签名前两次把完整 1,024 项 metadata 与原生比较。主 Indexer 继续读这些 metadata 并计算索引。 | 叠加静态均摊后主输入 **21,330.55 → 21,589.68（+1.21%）**，独立输入 **21,237.58 → 21,526.08（+1.36%）**。 [调度接入](fast_index_schedule.py) · [Dense 源码](p27-index-schedule/named_dense.py) · [Sparse 源码](p27-index-schedule/named_sparse.py) |

表中的吞吐均为新算 tokens/s/卡。每行的差值使用该项自己的 A/B，几组差值不能直接拼成一个逐项增益分解。每个最终轮在八卡核对 **320 次 MegaMoE 首调用、32 次 Engram 查表、64 次 Indexer metadata**，全部通过了各自的逐位比较。与只加静态布局的独立进程进行首 token 比较，主输入一致 **175/192**，所以这一层的结果适用于算子局部正确性和固定负载下的性能。 [两轮结果摘要](evidence/4k-reported.json) · [历史 A/B 汇总](https://github.com/AkiYangDev/sglang/issues/2)

### MegaMoE 设备端具体改了什么

- 实测 vendor 从 Release 恢复到 `runtime/vendor/deep_gemm`。Python 接入每次从当前激活和路由生成输入，FP4 scale 按 Ascend 的 `int16` 打包写进 `SymmBuffer`。4K 调用让库选择常规路径，128 行显式走 low latency。量化、拷贝、融合执行和完成同步都在 benchmark 计时范围内。 [调用实现](integrate_uniform_replicas.py)
- 4K fast path 的 BF16 合并按参考 HCCL 的实测次序分成七段，单段宽 **2,994,176 元素**，按实际专家结果逐次累加。这个常量绑定原 EP8 拓扑和实现口径。跨机器先过本包的层级对照，再采性能。设备端和 Python 接口都列在 [DeepGEMM 补丁](deepgemm-b060.patch)。
- 每层首次走原生参考并检查全组最大误差及逐位结果。失败时会恢复原参数和原 forward，最后的覆盖检查会拒绝把回退后的整轮当作最佳路径成绩。 [首调对照和回退](integrate_uniform_replicas.py)

## 2. 三份 SGLang 补丁

公开 checkout 固定为 `e9e9bbfbfd6d6d01401426f2123c542bce17dc2b`。按下面的顺序应用。三份 patch 合计覆盖 **23 个不同文件**，完整路径和每份补丁增删行数见 [PATCH_FILES.tsv](PATCH_FILES.tsv)。

### `b060-base.patch` · B060 基线和请求窗口

| 文件 | 改动 |
| --- | --- |
| `arg_groups/deepseek_v4_hook.py` | 把 NPU 纳入 encoder bounded replay 的参数校验，也允许满足配套并行条件的 NPU MoE backend 使用 decoder bounded replay。 |
| `attention/ascend_backend.py` | 常规 SWA metadata 在 paged 映射缺省时跳过原映射查找，支持 request-window 布局。 |
| `attention/ascend_dsv4_backend.py` | 把 request-window 布局接入 V4.1 的 SWA 和压缩 KV 写入、页表与 metadata。构建 late-layer tail 的行视图和读取参数，处理无 tail metadata 的完整 extend 回退。还包括 draft/SWA ring 和图 metadata 的适配。 |
| `dsv4/dsv4_memory_pool.py` | 扩展 KV 池的 request-window backing、布局读取和按存储类型选择的 SWA 写入，衔接 tail 和 draft 所用的 ring。 |
| `dsv4/dsv4_pool_configurator.py` | 补 NPU 专用池预算逻辑，区分 SWA、压缩行及针对设备的行布局。 |
| `dsv4/npu_request_window.py`、`dsv4/ring_layout.py` | 新增 NPU 请求窗口状态、读写位置和页表，处理 ring 取模、历史 tags、commit 和图内刷新。 |
| `mem_cache/deepseek_v4_memory_pool.py`、`mem_cache/dsv41_request_window.py` | 抽出请求窗口构建入口，整理窗口起止、行计数、floor 和固定容量的视图。 |
| `mem_cache/kv_cache_configurator.py`、`model_executor/pool_configurator.py` | 把请求窗口所需物理字节纳入容量预算，并分派 NPU 专用 configurator。 |
| `models/deepseek_v4.py`、`models/deepseek_v4_mhc.py` | 处理 full-extend 无 tail metadata，mHC premix 显式选 B060 对应的实现。 |
| `platforms/interface.py`、`platforms/npu.py` | 增加读取请求窗口物理字节数的平台入口，NPU 转发到实际实现。 |
| 三个 `test/registered/unit/` 文件 | 更新池预算、C2 状态对齐、请求窗口布局和 SWA 写入分支的回归。 |

这份补丁包含 decoder/draft 的基础兼容代码。最终纯 P 运行配置关闭 DSpark，逐请求记录的 verify 次数均为 0。 [完整补丁](b060-base.patch)

### `reader-offline.patch` · 尾层 attention reader 图

- `environ.py` 增加 reader 图层选择和校验开关。
- `tail_reader_graph.py` 为单请求、131,072 上下文、128 行 tail 建小图，先执行一次 eager 来热身。每次新请求刷新 positions、写槽、页表和 metadata。KV pool 绑定和需要等的传输留在每次入口路径。形状、KV 地址或工作流条件不满足时走原路径。
- `models/deepseek_v4.py` 拆分 Q/KV 投影和后处理供 reader 图调用，把图接到读者层的 Prefill forward，后端补相应 tail metadata 读取入口。
- `fp4_moe_methods.py` 还包含 arch35 单机 EP8 的 DeepEP MXFP8 normal dispatch 选择。打包的 4K 配置显式设为 `0`，跑分使用 AscendOps AllGather 入口和上述 DeepGEMM 替换。
- `test_tail_reader_graph_cpu.py` 覆盖图选择、参数刷新、回退、重放和缓存布局。 [完整补丁](reader-offline.patch)

### `source-graph.patch` · 尾层稀疏 Indexer 图

- `ascend_dsv4_backend.py` 将 arch35 sparse indexer 的 Q 处理和 DSL 调用组织为可捕获函数，以实际 candidate、长度、页表和 AICPU metadata 为输入。
- `tail_sparse_index_graph.py` 为符合条件的四层 **24/28/32/36** 缓存小图。门槛包括 ratio 1、batch 1、128 行、上下文 131,072、没有外层正在捕获，并复核张量布局和地址。每次复制实时输入后 replay。其余场景走普通调用。 [完整补丁](source-graph.patch)

## 3. 启动和压测怎么对应这些改动

- `run.sh 4k` 选择 `bench_uniform_metadata.py`，种子为 `20261202`。`run.sh 4k-repeat` 选择 `bench_meta_holdout.py`，种子为 `302471056660006`。两条入口共用 `bench_allgather_profile.py` 的配置生成函数，启动的是离线 scheduler worker。
- `bind_cpu.py` 负责每 rank 启动前的本地 12 CPU 亲和约束。默认 8 组取自原机，可通过 `P8_CPU_LAYOUT` 调整。`check_slots.py` 记录并核对运行时专家槽。`patched-source.json` 记录六个关键源码文件 SHA。
- 每 rank 先实际前向，建立 124K 前缀。以后每条请求换一个新后缀，读取调度器实报的命中量、实算量和首 token。每 rank 完成 24 条，前 5 步预热，第 6–15 步计时，剩余步骤用于完整请求和覆盖统计。
- 取最早 rank 的第 6 步开始时刻与最晚 rank 的第 15 步完成时刻。计入 scheduler 入批、前向、采样、结果退休和设备完成等待。分子为 **327,680 个新算 token**，按共同时间与 8 张卡归一化。前缀准备在窗外。

## 4. 源码核对入口

- [本包运行说明和固定版本](README.md)
- [三份 SGLang 补丁逐文件增删行数](PATCH_FILES.tsv)
- [4K 主入口](bench_uniform_metadata.py) · [换输入入口](bench_meta_holdout.py)
- 两轮报告见 [4k-reported.json](evidence/4k-reported.json)，逐卡数据由 README 所列归档提供，可用 [verify_results.py](verify_results.py) 复算。
