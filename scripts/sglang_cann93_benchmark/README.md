# SGLang (CANN 9.3 / Ascend 950) 原生 `offline_throughput` 压测与扫点套件

本目录严格遵循 `randgun/sglang#47`（`steady-prefill`）与 `randgun/sglang#42`（`steady-decode`），通过 **`python3 -m sglang.benchmark.offline_throughput`** 执行测试，**100% 保持 SGLang 原生 `Engine` + `Scheduler.run_event_loop()`（含原生 Overlap Schedule）调度逻辑**，不使用任何 DeepInfer 风格的外部单步接管。

## 1. 目录结构

- `_config.py`：CANN 9.3 环境变量、`bisheng` GCC 13 C++20 头文件预检、`sitecustomize.py` 子进程源码透传、`Engram` 自动回退与 `sglang.benchmark.offline_throughput` CLI 构造。
- `_launch.py`：启动独立子进程运行 `python3 -u -m sglang.benchmark.offline_throughput`。
- `benchmark.py`：封装 `steady-prefill` / `steady-decode` / `offline` 三种模式的参数映射、无栈 Profiling 配置与汇总报告。
- `run_sweep.sh` + `plot_pareto.py`：端口轮转（`MASTER_PORT` + `SGLANG_BENCH_PORT` + `HCCL_IF_BASE_PORT`）、Pareto 扫点汇总与绘图。

## 2. 运行示例

### 方式一：直接运行原生 `sglang.benchmark.offline_throughput`（PR #47 / #42）
```bash
source run_sweep.sh env

# 原生 Steady-Prefill (PR #47)
python3 -m sglang.benchmark.offline_throughput steady-prefill \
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
    --prefill-batch-size 4096 --decode-num-requests 64 \
    --input-len 131072 --suffix-len 4096 \
    --run-dir ./runs/dsv41-prefill-4096
```

### 方式二：通过 `run_sweep.sh` 自动完成环境预检与多点扫描（底层同样调用 `sglang.benchmark.offline_throughput`）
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

# 2) 单点开启纯净无栈 Profiling (--profile-lite / PROFILE_LITE=1)
PROFILE=1 PROFILE_LITE=1 bash run_sweep.sh single \
    --mode prefill \
    --ep 8 --attn-dp-size 8 --cp 1 \
    --context_length 131072 --chunksize 4096 \
    --enable-deepmegamoe \
    --mem-fraction-static 0.85 \
    --cached_tokens 126976 --non_cached_tokens 4096 \
    --yoco_clip 140 --tracing_path ./traces
```
