# Ascend 950DT 纯 Prefill 复现

合入后直接在该 checkout 运行。MegaMoE 分块和同步、mHC 工作区、YOCO decoder 尾图都在 `python/sglang/srt` 下。新增运行时开关默认关闭，原有 `run_sweep.sh` 命令继续走原配置。

| Chunk（每 DP rank） | 历史平均步时 | 历史新算 tokens/s/NPU |
| ---: | ---: | ---: |
| 2,048 | 127.41 ms | 16,074.11 |
| 4,096 | 176.13 ms | 23,255.00 |
| 8,192 | 314.60 ms | 26,039.42 |
| 16,384 | 565.96 ms | **28,949.21** |
| 32,768 | 1,133.64 ms | **28,905.00** |

表格来自同一套历史优化配置，已按原始八 rank 数据复算。重组版的正式吞吐待复测。历史 4K 的 **28,543.49** 用的是另一套代码和尾图配置，复现入口保留在[当时的固定提交](https://github.com/randgun/sglang/blob/08cee1444a5e8c6d0d9f9a15902d865153b4f6cf/scripts/sglang_cann93_benchmark/repro_950dt_peak/README.md)。

## 准备和运行

需要 Linux aarch64、8 张同节点 Ascend 950DT、CANN 9.3.0、与驱动匹配的 ATB、Python 3.12、PyTorch/torch-npu 2.13、`sgl-kernel-npu 2026.11.0.post4`、`cannbot-dsl 0.8.0`、cann-shmem、TileLang Ascend，以及 DeepSeek-V4.1-Flash-1017 权重。DeepGEMM 的 host 侧编译可用 CANN Toolkit 附带的 GCC 14.3。

从含本 PR 的仓库根目录执行。

```bash
KIT="$PWD/scripts/sglang_cann93_benchmark/repro_950dt_peak"
export MODEL_PATH=/path/to/DeepSeek-V4.1-Flash-1017
export CANN_TOOLKIT_ENV=/path/to/cann-9.3.0/set_env.sh
source "$CANN_TOOLKIT_ENV"
export REPRO_DEPS="$HOME/.cache/sglang-prefill-950dt/deps"
export REPRO_RESULTS="$HOME/prefill-950dt-results"

bash "$KIT/build_deps.sh"
bash "$KIT/run.sh" --check
bash "$KIT/run.sh"
```

`build_deps.sh` 构建固定版本的外部 DeepGEMM，并准备 QLI overlay。目录内剩余的两个 `.patch` 是外部依赖的补丁。SGLang 本体直接从当前 checkout 加载。

`run.sh` 默认运行 16K 和 32K。它先保存所有选中档位的生效参数，再逐档启动。只预检用 `--check`，无需加载模型。可传入 `P8_CPU_LAYOUT` 指定按 NPU0–7 排列的八组连续本地核，组间用分号分隔。未指定时按当前容器可用 CPU 和 `npu-smi` 拓扑分配，每卡 12 核。

要用同一份开启优化的配置跑全五档，可显式传入 chunk。

```bash
bash "$KIT/run.sh" 2048 4096 8192 16384 32768
```

## 改动怎么工作

| 路径 | 行为 |
| --- | --- |
| `hardware_backend/npu/moe/deepgemm_prefill.py` 和 `layers/moe/token_dispatcher/ascend_ops.py` | 开启延后同步后，大块前端采用 16,384 行物理 tile。32K 按两块执行。同层两块之间依旧等所有 rank 读完共享区。最后一块记录设备 event，在下一层首次写共享区前再等待。 |
| `models/deepseek_v4_mhc.py` | 在兼容的 eager Prefill 中复用 FP32 临时区。四路 V4.1 Flash 布局使用融合 pre-mix，其余形状继续用原 FP32 求和。 |
| `models/deepseek_v4_replay_tail.py` | 按需捕获 decoder 尾图，捕获前临时切换任务队列级别，结束后恢复。将 eager mHC 已算出的归一化输出和系数一并传给图。各 rank 每步确认可选张量布局，复用两个 CPU 小缓冲。布局不一致时一同回退 eager。尾图状态延续了 [#134](https://github.com/randgun/sglang/pull/134) 的修复。 |
| `models/deepseek_v4.py` 和 `hardware_backend/npu/quantization` | Wq-a 和 Wkv 接受相同 MXFP8 激活布局时，复用一次输入量化。 |

## 对齐测量口径

DP8/EP8/CP1，384 个专家、0 冗余专家、强制轮转负载均衡、动态 EPLB 关闭。每 rank 处理 160 条请求。每请求输入 131,072 tokens，126,976 真实缓存命中，4,096 新算。chunk 是**每步每 rank**的新算 token 预算。例如 32K 的满步可合 8 条请求。

每档预热 5 个满步，统计第 6–15 个满步。吞吐用最慢 rank 的十步完成时间计算。历史证据见 [reference.json](reference.json)。新运行只有通过八 rank 缓存命中、负载和正式窗口校验才会生成 `verified.json`。其中 `new_tokens_total` 是整轮累计，`formal_new_tokens_total` 是十个正式满步内的分子。
