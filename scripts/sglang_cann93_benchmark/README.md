# SGLang (CANN 9.3 / Ascend 950) Prefill 压测与扫点套件

本目录使用同仓库的 `python/sglang/benchmark/steady_prefill.py` 测量纯 Prefill 性能，通过 `SGLANG_PATH` 选择 SGLang 原生 `Engine` 与 `Scheduler.run_event_loop()`（含原生 Overlap Schedule）。每个请求设置 `max_new_tokens=1`，在 Prefill 完成后结束。

`SGLANG_PATH` 可指向另一个 SGLang 源码目录。启动器直接执行本套件自带的 Prefill 脚本，目标运行时的 `offline_throughput.py` 可以使用原有的参数入口。更新套件时需同时携带 `python/sglang/benchmark/steady_prefill.py` 和本目录。

纯 Prefill 测试默认设置 `SGLANG_NPU_DSV41_MQSMLA=1`，复用 [PR #123](https://github.com/randgun/sglang/pull/123) 的开关，在 DeepSeek-V4.1 A5 上选择 MQSMLA 及配套的 544B SWA / 320B 压缩 KV 布局。`benchmark.py`、`run_sweep.sh` 和 `source run_sweep.sh env` 均使用此默认值，并保留显式环境变量设置；可提前 `export SGLANG_NPU_DSV41_MQSMLA=0` 恢复原有选择逻辑。`--check` 输出与启动日志会显示该开关，目标 SGLang 源码需包含 PR #123。

Encoder replay 默认关闭。给 `benchmark.py` 或 `run_sweep.sh single/prefill` 增加 `--enable-encoder-swa-bounded-replay` 可显式开启（要求 DeepSeek-V4.1、`--cp 1`）；`--no-enable-encoder-swa-bounded-replay` 可显式关闭。该开关独立于 `--yoco_clip`，后者仍控制 decoder replay。`--check`、启动日志和结果 JSONL 均记录 `enable_encoder_swa_bounded_replay` 状态。

`run_sweep.sh single/prefill` 与 `benchmark.py` 自动透传未定义的原生 SGLang 参数，直接追加到命令后即可，无需分隔符。例如：`--cuda-graph-backend-prefill breakable --cuda-graph-bs-prefill 2048 4096`。测试脚本参数与原生参数可以混排；目标 SGLang 新增选项后直接追加，无需为测试脚本逐个增加选项，由目标 SGLang 校验。`--check` 会显示完整传入命令。显式 `--cuda-graph-backend-prefill breakable` 的优先级高于脚本默认的 `--disable-prefill-cuda-graph`。

## 1. 目录结构

- `_config.py`：CANN 9.3 环境变量、`bisheng` GCC 13 C++20 头文件预检、`sitecustomize.py` 子进程源码透传、`Engram` 自动回退与 Prefill 测试参数构造。
- `_launch.py`：启动独立子进程运行同仓库的 `steady_prefill.py`，继承指定的 SGLang 运行时环境。
- `benchmark.py`：封装 `steady-prefill` 的参数映射、无栈 Profiling 配置与汇总报告。
- `run_sweep.sh` + `plot_pareto.py`：端口轮转（`MASTER_PORT` + `SGLANG_BENCH_PORT` + `HCCL_IF_BASE_PORT`）、Pareto 扫点汇总与绘图。

## 2. 运行示例

### 方式一：直接运行本套件的 Prefill 脚本
```bash
source run_sweep.sh env

# 原生 Steady-Prefill (PR #47)
python3 ../../python/sglang/benchmark/steady_prefill.py \
    --model-path /mnt/share/weight/DeepSeek-V4.1-Flash-1017 \
    --device npu --trust-remote-code --language-model-only \
    --json-model-override-args '{"architectures":["DeepseekV4ForCausalLM"]}' \
    --attention-backend dsv4 --page-size 128 --swa-prefix-tails 32 \
    --enable-decoder-swa-bounded-replay \
    --tp-size 8 --attn-dp-size 8 --ep-size 8 --enable-dp-lm-head \
    --moe-a2a-backend ascend_ops \
    --moe-ascend-ops-config '{"prefill":"fused_op","decode":"fused_op","fused_op_provider":"deepgemm"}' \
    --ep-dispatch-algorithm static --ep-num-redundant-experts 0 \
    --disable-prefill-cuda-graph --disable-decode-cuda-graph \
    --mem-fraction-static 0.85 \
    --prefill-batch-size 4096 --min-num-requests 64 \
    --input-len 131072 --suffix-len 4096 \
    --run-dir ./runs/dsv41-prefill-4096
```

### 方式二：通过 `run_sweep.sh` 完成环境预检与多点扫描
```bash
export MODEL_PATH=/mnt/share/weight/DeepSeek-V4.1-Flash-1017

# 1) DeepMegaMoE 128K Prefill Sweep (steady-prefill)
bash run_sweep.sh prefill npu-prefill-128k-deepmegamoe 131072 \
    --sweep_values 2048 4096 8192 16384 32768 \
    --ep 8 --attn-dp-size 8 --cp 1 \
    --enable-deepmegamoe \
    --force_load_balance --num_redundant_experts 0 --no-enable-eplb \
    --mem-fraction-static 0.85 \
    --cached_tokens 126976 --non_cached_tokens 4096 \
    --yoco_clip 140

# 2) 单点开启纯净无调用栈 Profiling（对齐 sglang.benchmark: --profile-activities GPU / NPU）
bash run_sweep.sh single \
    --mode prefill \
    --ep 8 --attn-dp-size 8 --cp 1 \
    --context_length 131072 --chunksize 4096 \
    --enable-deepmegamoe \
    --mem-fraction-static 0.85 \
    --cached_tokens 126976 --non_cached_tokens 4096 \
    --yoco_clip 140 \
    --profile --profile-steps 2 --profile-activities GPU \
    --tracing_path ./traces
```

## 3. CPU 绑核、请求条数、预热窗口、防抖动与 Profiling

单机 NPU 跑分时，设置 `P8_CPU_LAYOUT` 会默认选择 `--affinity local12`。按本机 NPU 的逻辑顺序填写每个 worker 的 12 个连续 CPU 编号，用分号分隔。各组必须互斥，且在启动进程的 CPU 掩码内。worker 启动日志中的 `steady-prefill: NPU ... PID ... CPUs ...` 会打印实际继承的掩码。用 `--affinity default` 可以关闭这项配置。

- **Profiling 调用栈控制（100% 对齐 `sglang.benchmark` 行为）**：
  - **完全不带任何调用栈（去掉 Python 栈 + 去掉 PyTorch `aten::*` 栈，仅保留 NPU Stream + CANN）**：传 `--profile --profile-activities GPU`（或 `NPU`，简写 `--profile-npu-only`；叠加 `--profiler-level level0` 或 `--profile-lite` 则连 CANN 层也最精简）。
  - **不带 Python 源码栈、仅保留 PyTorch 算子下发与 `torch_to_npu` 连线**：传 `SGLANG_PROFILE_WITH_STACK=0` + `--profile --profile-activities CPU GPU`（或 `--no-profile-with-stack`）。
  - **完整带栈（Python `.py` 源码行号栈 + PyTorch `aten::*` 栈 + NPU 硬件流）**：传 `SGLANG_PROFILE_WITH_STACK=1` + `--profile --profile-activities CPU GPU`（或 `--profile-with-stack`）。
- **每 DP 请求条数 (`--num_requests` / 原生 `--prefill-num-requests`)**：
  - 未显式指定时，遵循 PR #47 自动推导：`max(ceil(total_chunks * chunksize / non_cached_tokens), min_num_requests or 64)`（例如 `chunksize=4096, non_cached_tokens=4096` 时每 DP 为 `64` 条，`8` 卡共 `512` 条）。
  - `--min-num-requests` 控制自动推导时的请求数下限，默认 `64`。兼容旧参数 `--decode-num-requests`，该参数只参与 Prefill 请求数计算。
  - 可通过 `--num_requests 32`（或直接调用 `steady-prefill --prefill-num-requests 32`）精确指定每个 DP rank 的请求条数（全卡总条数 = `attn_dp_size * num_requests`）。
- **稳态统计窗口 (`--warmup_steps` / `--measure_steps`)**：
  - `steady-prefill` 默认跳过前 `5` 步预热 chunk（`--warmup-steps 5`），按 Overlap 完成时刻差统计后续所有满载稳态 chunk；传 `--warmup_steps 0` 可恢复从第 0 步起算。
  - 最终吞吐与平均步时采用 DeepInfer 的 DP rank 0 汇总口径。单卡吞吐为 rank 0 窗口内新算 token 总数除以窗口总耗时，再除以该 DP rank 使用的设备数（Attention-TP × CP）。与 DeepInfer 等价的并行配置下，该设备数为 CP。
  - `prefill_window_steps`、`prefill_window_tokens` 和 `prefill_window_seconds` 记录 rank 0 的窗口原始量。平均步时为窗口耗时除以窗口步数，Min/P50/Max 使用同一窗口内的完成间隔。
  - 每个 rank 的 token 数、耗时和吞吐保存在 `*_per_rank` 字段中。总吞吐按 rank 0 的单卡吞吐乘设备总数外推。
- **全卡预入队对齐 (`--stage-requests` 默认开启)**：
  - 利用 SGLang 原生 `PauseGenerationReqInput(mode="in_place")` 等待全部 DP rank 完成请求入队后恢复执行，可通过 `--no-stage-requests` 关闭。
- **主动 GC 冻结 (`--freeze-gc` 默认关闭)**：
  - 默认使用配置的 GC 阈值，在请求入队后直接恢复执行。传 `--freeze-gc` 时，恢复前执行 `gc.collect()` 和 `gc.freeze()`，并等待各 DP rank 确认完成。
  - 同配置对照时，可分别使用 `--no-freeze-gc` 和 `--freeze-gc`，比较最终稳态吞吐和步时。结果 JSON 中的 `freeze_gc` 字段记录本次配置。冻结后新分配的对象仍可参与自动 GC。
