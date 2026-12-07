# Ascend 950DT 纯 Prefill 复现

本目录保存 8× Ascend 950DT 上的两套已实测配置。默认复跑 16K 和 32K。原分支的 benchmark、模型代码和启动默认值保留，2K、4K、8K 可以沿用现有测试脚本。复现脚本只在新建的 worktree 里应用补丁。

`common` 和 `peak-4k` 是两套固定源码。准备哪套 worktree，就用对应的名字启动。建议从加载了 CANN 的新终端开始。复现脚本会固定这轮的开关，并清理常见的 PD 和 profiling 环境覆盖。

| 复现配置 | 每个 DP rank 的 chunk | 平均步时 | 新算 tokens/s/NPU |
| --- | ---: | ---: | ---: |
| `common` | 2,048 | 127.41 ms | 16,074.11 |
| `common` | 4,096 | 176.13 ms | 23,255.00 |
| `common` | 8,192 | 314.60 ms | 26,039.42 |
| `common` | 16,384 | 565.96 ms | **28,949.21** |
| `common` | 32,768 | 1,133.64 ms | **28,905.00** |
| `peak-4k` | 4,096 | 143.50 ms | **28,543.49** |

[原窗口复算记录](reference.json)保存八 rank 各自的计时分母。每条输入 131,072 tokens，预填 126,976 个真实缓存 token，计入吞吐的是剩余 4,096 个新算 token。DP8/EP8/CP1，每 rank 160 条，384 个专家、0 冗余、强制轮转均衡、动态 EPLB 关闭。每档预热 5 个满步，统计第 6–15 个满步，按最慢 rank 的完成时间差换算步时和每卡吞吐。表中的步时用于和 DeepInfer 离线 step 对照。生产 TTFT 须单独测量。

## 上机

需要 Linux aarch64、8 张同节点 950DT、CANN 9.3.0、与驱动匹配的 ATB、Python 3.12、PyTorch/torch-npu 2.13、`sgl-kernel-npu 2026.11.0.post4`、`cannbot-dsl 0.8.0`、`cann-shmem`、TileLang Ascend，以及同一份 DeepSeek-V4.1-Flash-1017 checkpoint。原构建使用 CANN Toolkit 的 GCC 14.3。环境需要能运行基线的 CANN 9.3 bench。

从含本目录的 `randgun/sglang` checkout 根目录执行。若是 shallow clone，先取固定基线。

```bash
git fetch --depth 1 origin a8792016f31334b972b79617fee70f6262feb8e6
KIT="$PWD/scripts/sglang_cann93_benchmark/repro_950dt_peak"
export MODEL_PATH=/path/to/DeepSeek-V4.1-Flash-1017
export CANN_TOOLKIT_ENV=/path/to/cann-9.3.0/set_env.sh
source "$CANN_TOOLKIT_ENV"
export REPRO_DEPS="$HOME/.cache/sglang-prefill-950dt/deps"
export REPRO_RESULTS="$HOME/prefill-950dt-results"

bash "$KIT/build_deps.sh"
mkdir -p "$HOME/prefill-950dt-worktrees"
export REPRO_SOURCE="$HOME/prefill-950dt-worktrees/common"
bash "$KIT/prepare_source.sh" common "$REPRO_SOURCE"
bash "$KIT/run.sh" common --check
bash "$KIT/run.sh" common
```

`--check` 会校验源码、依赖导入、绑核与所有选中档位的生效参数。每档写一份 `check.log`，此时不启动模型 worker。正式运行也先校验所有档位，再逐档确认八卡空闲并运行。

容器需暴露 NPU0–7。脚本按 `npu-smi info -t topo -i 0` 和进程 cpuset 为每卡分配 12 个互不重叠的本地核。也可以用 `P8_CPU_LAYOUT` 提供八组连续核，按 NPU0–7 排列，用分号分隔。端口默认从 Master 39045 和 HCCL 54100 起算，可以用 `MASTER_PORT` 和 `HCCL_IF_BASE_PORT` 指定。

若要用相同代码和环境画五档曲线，显式列出五档。

```bash
bash "$KIT/run.sh" common 2048 4096 8192 16384 32768
```

4K 的 28.54K 来自另一份已测源码，使用独立 worktree 和相同依赖。

```bash
export REPRO_SOURCE="$HOME/prefill-950dt-worktrees/peak-4k"
bash "$KIT/prepare_source.sh" peak-4k "$REPRO_SOURCE"
bash "$KIT/run.sh" peak-4k --check
bash "$KIT/run.sh" peak-4k
```

每档的 `command.sh` 记录调用参数，`check.log` 记录展开后的原生离线命令。要复跑请用 `run.sh`，它会先准备隔离环境、依赖和绑核。只有原始结果与八 rank 记录一致，才会生成 `verified.json`。如果压测退出成功但校验失败，可以从 `terminal.log` 和 `raw/` 定位，无需再发一轮请求。

比较机器时，先看 `verified.json` 的真实缓存计数和正式窗口，再看步时和每卡吞吐。`new_tokens_total` 是整轮 1,280 条请求的新算 token 总数，`formal_new_tokens_total` 只计入十个正式满步。

## 对应源码

| 优化 | 为什么对这次测量有影响 |
| --- | --- |
| MegaMoE 大块工作区和延后同步 | `common` 最多用 16,384 行的物理块，32K 每层执行两块。块内复用先完成全组同步。最后一块记录 NPU event，在下一次写共享区之前做全组等待，让已有工作与设备执行重叠。 |
| mHC / Engram 工作区 | Prefill 复用 FP32 scratch，减小随大 chunk 同时增长的临时张量。尾图带上 eager 层已有的 mHC 中间状态。 |
| YOCO decoder tail 和查询投影 | 截断预算 140。对合规的尾部行按需建图、检查 mHC 布局，`common` 也让 Wq-a/Wkv 复用一次 MXFP8 输入量化。 |
| 4K 峰值路径 | 该版本按历史的 4K 路径运行，尾部图关闭 Attention capture，有独立的单块同步条件与 allocator 计数。它和 `common` 的差异有多项，吞吐差值需要按整套配置理解。 |

当前基线已有 [#128](https://github.com/randgun/sglang/pull/128) 的大块工作区基础和 [#125](https://github.com/randgun/sglang/pull/125) 的 Engram 路径修复。复现脚本从同一个固定基线构造两套实测代码，并校验源文件 SHA-256。现用 DeepGEMM 按 `fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7` 和本目录的现有 A8W4 vendor 补丁构建。QLI 的 DMA 修订在独立 overlay 中，和 [sgl-kernel-npu #1146](https://github.com/sgl-project/sgl-kernel-npu/pull/1146) 对应修订逐字节核对。

所有吞吐来自已完成的 950DT 原始运行。历史 4K 峰值的独立整模输出一致性尚未确认。延后同步单块臂有同输入 192 条首 token、Top-5 和 logprob 对照，均一致。整套配置移至新机后的成绩以本机实际测量为准。
