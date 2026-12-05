# SGLang (CANN 9.3 / Ascend 950) 原生 `offline_throughput` 压测与扫点套件

本目录通过 `python3 -m sglang.benchmark.offline_throughput steady-prefill` 测量纯 Prefill 性能，使用 SGLang 原生 `Engine` 与 `Scheduler.run_event_loop()`（含原生 Overlap Schedule）。每个请求设置 `max_new_tokens=1`，在 Prefill 完成后结束。

## 1. 目录结构

- `_config.py`：CANN 9.3 环境变量、`bisheng` GCC 13 C++20 头文件预检、`sitecustomize.py` 子进程源码透传、`Engram` 自动回退与 `sglang.benchmark.offline_throughput` CLI 构造。
- `_launch.py`：启动独立子进程运行 `python3 -u -m sglang.benchmark.offline_throughput`。
- `benchmark.py`：封装 `steady-prefill` 的参数映射、无栈 Profiling 配置与汇总报告。
- `run_sweep.sh` + `plot_pareto.py`：端口轮转（`MASTER_PORT` + `SGLANG_BENCH_PORT` + `HCCL_IF_BASE_PORT`）、Pareto 扫点汇总与绘图。

## 2. 运行示例

### 方式一：直接运行原生 `sglang.benchmark.offline_throughput`（steady-prefill）
```bash
export MODEL_PATH=/path/to/checkpoint
source run_sweep.sh env

# 原生 Steady-Prefill (PR #47)
python3 -m sglang.benchmark.offline_throughput steady-prefill \
    --model-path "$MODEL_PATH" \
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

### 方式二：通过 `run_sweep.sh` 自动完成环境预检与多点扫描（底层同样调用 `sglang.benchmark.offline_throughput`）
```bash
export MODEL_PATH=/path/to/checkpoint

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

### DeepGEMM 大 chunk 纯 Prefill

`--deepgemm-prefill-tiling` 让一个 Prefill step 分多次调用 MegaMoE，复用同一块最多容纳 4,096 行的通信工作区。8K、16K、32K 满步分别发射 2、4、8 个 tile。每次调用仍处理对应的真实输入与专家路由。2K 和 4K 满步保持一次调用。

使用单机 8 张 Ascend 950、CANN 9.3、兼容此分支的 DeepGEMM-Ascend 扩展，以及 MXFP4 专家权重。配置要求 TP8/attention DP8/EP8、CP1、静态专家放置、eager Prefill、关闭投机。直接走原生 Engine 时，在 `--moe-ascend-ops-config` 的 JSON 中设置 `"deepgemm_prefill_tiling": true`。benchmark 会生成这个字段，并关闭整段 Prefill 图。

从本目录运行以下命令。按第 3 节根据本机拓扑设置 `P8_CPU_LAYOUT`。可用 `EP8_EXPERT_LAYOUT` 指定静态专家布局文件，否则用 benchmark 的默认布局。

```bash
export MODEL_PATH=/path/to/checkpoint
export SGLANG_PATH="$(cd ../.. && pwd)"
: "${P8_CPU_LAYOUT:?请按本机 NPU 顺序设置 8 组 CPU 绑核掩码}"
export P8_CPU_LAYOUT
export WORLD_SIZE=1 RANK=0 ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PROFILE=0 TASK_QUEUE_ENABLE=1 SGLANG_ZERO_OVERHEAD_SCHEDULING=1
export SGLANG_OPT_DEEPGEMM_MEGA_GATE=1
source ./run_sweep.sh env

bench=(
  --ep 8 --attn-dp-size 8 --cp 1 --affinity local12
  --moe-provider deepgemm
  --force_load_balance --ep-num-redundant-experts 32 --no-enable-eplb
  --cached_tokens 126976 --non_cached_tokens 4096
  --decode_num_requests 0 --num_requests 128 --warmup_steps 5 --measure_steps 10
  --mem-fraction-static 0.87 --max-total-tokens 196608 --yoco_clip 140
  --engram-config '{"placement":"gpu","lookup":"all_to_all"}'
)
layout=()
if [[ -n ${EP8_EXPERT_LAYOUT:-} ]]; then
  layout=(-- --init-expert-location "$EP8_EXPERT_LAYOUT")
fi

# 核对离线入口收到的参数，确认实际用的源码，以及 MoE JSON 含 tiling=true。
python3 -u benchmark.py --context_length 131072 --chunksize 8192 \
  "${bench[@]}" --deepgemm-prefill-tiling --check "${layout[@]}"

# 同一套参数扫五档。每条请求都是真实 124K 命中、4K 新算、输出首 token。
bash run_sweep.sh prefill deepgemm-tiled-prefill-128k 131072 \
  --sweep_values 2048 4096 8192 16384 32768 \
  "${bench[@]}" --deepgemm-prefill-tiling "${layout[@]}"

# 8K 对照，使用同一套参数和独立的结果目录。
bash run_sweep.sh prefill deepgemm-full-prefill-128k 131072 \
  --sweep_values 8192 "${bench[@]}" "${layout[@]}"
```

`--check` 打印交给原生 Engine 的参数，正式运行时由 ServerArgs 和 dispatcher 继续检查拓扑。扫点结果保留 `deepgemm_prefill_tiling` 字段。两轮 A/B 只切这个参数时，使用同一份模型、DeepGEMM 扩展、专家布局和新算 token 计量窗口。

### MegaMoE 双缓冲

在上面的分块配置上加入 `--deepgemm-prefill-double-buffer`。首次运行多块 Prefill 时，每张卡会在同一个 EP 通信组注册第二份独立工作区，实测模型约占 626 MiB/卡。两次发射后做一次流同步和组屏障，最后只剩一个 tile 时也会等待完成。两份区由同一条记录管理，供后续层和请求复用，并在模型并行销毁时一起关闭句柄。扩展注册的 HBM 可能保留到 worker 退出。

以下两轮只切换双缓冲。沿用上面的 `bench` 和 `layout`，保持模型、依赖、CPU 绑核和 KV 容量一致。

```bash
bash run_sweep.sh prefill deepgemm-single-buffer-128k 131072 \
  --sweep_values 8192 16384 32768 \
  "${bench[@]}" --deepgemm-prefill-tiling "${layout[@]}"

bash run_sweep.sh prefill deepgemm-double-buffer-128k 131072 \
  --sweep_values 8192 16384 32768 \
  "${bench[@]}" --deepgemm-prefill-tiling --deepgemm-prefill-double-buffer "${layout[@]}"
```

可先加 `--check` 跑单点，确认引擎 MoE JSON 含 `"deepgemm_prefill_tiling": true` 和 `"deepgemm_prefill_double_buffer": true`。引擎直接启动时也使用这两个 JSON 字段。正式结果记录双缓冲开关，worker 日志报告第二份工作区的字节数。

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
- **全卡预入队对齐与 GC 冻结 (`--stage-requests` 默认开启)**：
  - 利用 SGLang 原生 `PauseGenerationReqInput(mode="in_place")` 等待全部 DP rank 完成请求入队，并在恢复前执行 `freeze_gc()`（配合 `--gc-threshold 100000 1000 1000`），消除跨 DP 串行反序列化偏斜与 Python Gen-2 GC 单步抖动（传 `--no-stage-requests` 可关闭）。
