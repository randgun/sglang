#!/usr/bin/env bash
# 16K prefill: eager + shared expert fusion, engram OFFLOAD on, gcc-11 headers for bisheng.
LOG_DIR=/mnt/share/w00889861/bench_logs
mkdir -p "$LOG_DIR"
exec > >(tee "$LOG_DIR/chunk16384-$(date +%Y%m%d-%H%M%S).log") 2>&1

export LD_PRELOAD=/usr/lib/aarch64-linux-gnu/libstdc++.so.6
export PYTHONPATH=/mnt/share/kelon/code/TileKernels${PYTHONPATH:+:$PYTHONPATH}

#基础通信
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=${MASTER_PORT:-39045} HCCL_IF_BASE_PORT=${HCCL_IF_BASE_PORT:-54100}
export TASK_QUEUE_ENABLE=1 PER_STREAM_QUEUE=0 CPU_AFFINITY_CONF=0
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=200 DEEPEP_HCCL_BUFFSIZE=120

# bisheng/clang-15 cannot parse libstdc++ 13 headers; gcc-11 works (probe rc=0).
export CPATH=/usr/include/c++/11:/usr/include/aarch64-linux-gnu/c++/11${CPATH:+:$CPATH}
export CPLUS_INCLUDE_PATH=/usr/include/c++/11:/usr/include/aarch64-linux-gnu/c++/11${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}

# feature
export SGLANG_NPU_ENGRAM_PREFILL_COLUMN_EXCHANGE=1
export SGLANG_OPT_DEEPGEMM_DECODE_SHARED_EXPERT=1
export SGLANG_OPT_DEEPGEMM_MEGA_GATE=1 SGLANG_OPT_FUSE_WQA_WKV=0
export SGLANG_ZERO_OVERHEAD_SCHEDULING=1 SGLANG_NPU_USE_MULTI_STREAM=1
export SGLANG_NPU_DEEPGEMM_PD_OVERLAP=1 SGLANG_NPU_DEEPGEMM_PD_LOW_LATENCY=1
export SGLANG_NPU_DSV41_PREFILL_METADATA_REUSE=1 SGLANG_NPU_DSV41_SPARSE_DISPATCH_STREAM=1
export SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS=0
export P8_CPU_LAYOUT='144-155;156-167;48-59;60-71;72-83;84-95;168-179;180-191'

# pr-138
export SGLANG_NPU_USE_MULTI_STREAM=0 SGLANG_ZERO_OVERHEAD_SCHEDULING=1
export SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS=0 SGLANG_NPU_DSV41_MQSMLA=1
export SGLANG_MHC_IMPL=torch_native SGLANG_NPU_PREFILL_MHC_REUSE_FP32=1
export SGLANG_NPU_PREFILL_ENGRAM_EXACT_WORKSPACE=1
export SGLANG_NPU_EXPERIMENT_DEEPGEMM_PREFILL_TILING=1
export SGLANG_NPU_EXPERIMENT_DEFER_PREFILL_FENCE=1
export SGLANG_NPU_EXPERIMENT_PREFILL_NATIVE_WQKV_REUSE=1

# tail graph
export SGLANG_OPT_DSV4_DECODER_TAIL_GRAPH_NPU=1
export SGLANG_DSV4_DECODER_TAIL_GRAPH_MAX_ROWS=1024
export SGLANG_NPU_DECODER_TAIL_GRAPH_MAX_PREFILL_CHUNK_ROWS=32768
export SGLANG_NPU_DECODER_TAIL_GRAPH_CAPTURE_QUEUE_SWITCH=1
export SGLANG_NPU_DECODER_TAIL_GRAPH_ON_DEMAND=1
export SGLANG_NPU_DECODER_TAIL_GRAPH_PRESERVE_MHC_STATE=1
export SGLANG_OPT_DSV4_DECODER_TAIL_GRAPH_CAPTURE_ATTENTION=1
export SGLANG_NPU_TAIL_GRAPH_EXACT_MULTI_REQUEST=1
export SGLANG_NPU_TAIL_GRAPH_EXACT_MIN_ROWS=256
export SGLANG_NPU_TAIL_GRAPH_EXACT_MAX_ROWS=512

#export SGLANG_PATH=/mnt/share/l00876264/sglang_dsv41_perf1202_e4e3c8a
export SGLANG_PATH=/mnt/share/w00889861/sglang_kelon/sglang
cd "$SGLANG_PATH/scripts/sglang_cann93_benchmark"

export PYTHONPATH=/mnt/share/chenxu/codes/deepinfer:$PYTHONPATH

export MODEL_PATH=/mnt/share/weight/DeepSeek-V4.1-Flash-1017
export CANNBOTDSL_CACHE_DIR=/mnt/share/l00876264/.cache/cannbot_cache
export DG_JIT_CACHE_DIR=/mnt/share/l00876264/.cache/deepgemm-jit
export WORK_DIR=/mnt/share/l00876264/.cache/bench_work
mkdir -p "$CANNBOTDSL_CACHE_DIR" "$DG_JIT_CACHE_DIR" "$WORK_DIR"

point=$PWD
bash run_sweep.sh single \
  --mode prefill --ep 8 --attn-dp-size 8 --cp 1 --affinity local12 \
  --context_length 131072 --cached_tokens 126976 --non_cached_tokens 4096 \
  --prefill-num-requests 160 --warmup_steps 5 --measure_steps 10 \
  --enable-deepmegamoe --force_load_balance \
  --num_redundant_experts 0 --no-enable-eplb --no-engram-offload \
  --mem-fraction-static 0.85 --max-total-tokens 196608 \
  --yoco_clip 140 --max-running-requests 128 \
  --chunksize 32768 \
  --tracing_path "$LOG_DIR/traces" --run-dir "$LOG_DIR/raw" \
  --result_jsonl "$LOG_DIR/result.jsonl" \
 # --profile --profile-steps 6 --profile-activities CPU GPU --profile-record-shapes --no-profile-with-stack \

