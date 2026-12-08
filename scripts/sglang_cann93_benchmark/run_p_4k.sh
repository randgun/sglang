#!/usr/bin/env bash
# 4K prefill: eager (no prefill graph) + shared expert fusion, engram on, gcc-11 headers for bisheng.
LOG_DIR=/mnt/share/y00627667/logs/deepinfer
mkdir -p "$LOG_DIR"
exec > >(tee "$LOG_DIR/$(basename "$0" .sh)-$(date +%Y%m%d-%H%M%S).log") 2>&1

export HCCL_BUFFSIZE=200 DEEPEP_HCCL_BUFFSIZE=120

export TASK_QUEUE_ENABLE=1
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export RANK=0 WORLD_SIZE=1 MASTER_ADDR=127.0.0.1
export MASTER_PORT=39045 HCCL_IF_BASE_PORT=54100
export PER_STREAM_QUEUE=0 CPU_AFFINITY_CONF=0
export SGLANG_OPT_DEEPGEMM_MEGA_GATE=1 SGLANG_OPT_FUSE_WQA_WKV=0
export SGLANG_ZERO_OVERHEAD_SCHEDULING=1 SGLANG_NPU_USE_MULTI_STREAM=1
export SGLANG_NPU_DEEPGEMM_PD_OVERLAP=1 SGLANG_NPU_DEEPGEMM_PD_LOW_LATENCY=1
export SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS=0
export SGLANG_NPU_DSV41_PREFILL_METADATA_REUSE=1 SGLANG_NPU_DSV41_SPARSE_DISPATCH_STREAM=1
export SGLANG_NPU_ENGRAM_PREFILL_COLUMN_EXCHANGE=1
#export P8_CPU_LAYOUT='288-299;300-311;312-323;324-335;96-107;108-119;120-131;132-143'
export P8_CPU_LAYOUT='144-155;156-167;48-59;60-71;72-83;84-95;168-179;180-191'
export SGLANG_OPT_DSV4_DECODER_TAIL_GRAPH_NPU=0
export SGLANG_DSV4_DECODER_TAIL_GRAPH_MAX_ROWS=1024
export SGLANG_OPT_DSV4_DECODER_TAIL_GRAPH_CAPTURE_ATTENTION=0
export SGLANG_NPU_DECODER_TAIL_GRAPH_MAX_PREFILL_CHUNK_ROWS=32768
export SGLANG_NPU_DECODER_TAIL_GRAPH_CAPTURE_QUEUE_SWITCH=1
export SGLANG_NPU_DECODER_TAIL_GRAPH_ON_DEMAND=0
export SGLANG_NPU_DECODER_TAIL_GRAPH_PRESERVE_MHC_STATE=1
export SGLANG_OPT_DSV4_DECODER_TAIL_GRAPH_CAPTURE_ATTENTION=0
export SGLANG_NPU_TAIL_GRAPH_EXACT_MULTI_REQUEST=1
export SGLANG_NPU_TAIL_GRAPH_EXACT_MIN_ROWS=384
export SGLANG_NPU_TAIL_GRAPH_EXACT_MAX_ROWS=512

export SGLANG_OPT_DEEPGEMM_DECODE_SHARED_EXPERT=1
# bisheng/clang-15 cannot parse libstdc++ 13 headers; gcc-11 works (probe rc=0).
# export CPATH=/usr/include/c++/11:/usr/include/aarch64-linux-gnu/c++/11${CPATH:+:$CPATH}
# export CPLUS_INCLUDE_PATH=/usr/include/c++/11:/usr/include/aarch64-linux-gnu/c++/11${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}
# run_sweep.sh 的 setup_cann93_env() 会把 CPATH 覆盖成 GCC13，导致 bisheng JIT 又报 stl_pair。
# 用 run_sweep.sh 自带的 sitecustomize 钩子（BENCH_BISHENG_ENV_JSON）在 Python 进程里改回 GCC11。
# export BENCH_BISHENG_ENV_JSON='{"CPATH":"/usr/include/c++/11:/usr/include/aarch64-linux-gnu/c++/11","CPLUS_INCLUDE_PATH":"/usr/include/c++/11:/usr/include/aarch64-linux-gnu/c++/11"}'

export SGLANG_DSV4_DECODER_TAIL_GRAPH_MAX_ROWS=${SGLANG_DSV4_DECODER_TAIL_GRAPH_MAX_ROWS:-128}
export SGLANG_LOG_FORWARD_ITERS=${SGLANG_LOG_FORWARD_ITERS:-1}

export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
#export SGLANG_PATH=/mnt/share/y00627667/repos/sglang-perf-1202
export SGLANG_PATH=/mnt/share/w00889861/sglang_kelon/sglang
#export SGLANG_PATH=/mnt/share/w00889861/sglang_flashmla/sglang
cd "$SGLANG_PATH/scripts/sglang_cann93_benchmark"

export MODEL_PATH=/mnt/share/weight/DeepSeek-V4.1-Flash-1017
export CANNBOTDSL_CACHE_DIR=/mnt/share/y00627667/.cache/cannbot_cache
export DG_JIT_CACHE_DIR=/mnt/share/y00627667/.cache/deepgemm-jit
export WORK_DIR=/mnt/share/y00627667/.cache/bench_work

export SGLANG_NPU_WQA_WKV_DEEPGEMM=1
export SGLANG_OPT_DSV41_PRE_LAYER0=1
export SGLANG_OPT_DSV41_PRE_LAYER0_SHARE_METADATA=1
export SGLANG_OPT_DSV41_PRE_LAYER0_MULTISTREAM=1
export SGLANG_OPT_DSV41_PRE_LAYER0_ENGRAM_STREAM=1
export SGLANG_OPT_ENGRAM_NPU_TRITON=1

#export SGLANG_NPU_ENGRAM_OFFLOAD_PREFETCH=1

#export PYTHONPATH=/mnt/share/w00889861/sglang_kelon/sglang/scripts/sglang_cann93_benchmark/DeepInfer:$PYTHONPATH
export PYTHONPATH=/mnt/share/chenxu/codes/deepinfer:$PYTHONPATH
export WORK_DIR=/mnt/share/y00627667/.cache/bench_work   # 换成实际有 adapter/ 的目录

bash run_sweep.sh single \
    --mode prefill \
    --ep 8 --attn-dp-size 8 --cp 1 \
    --context_length 131072 --cached_tokens 126976 --non_cached_tokens 4096 \
    --chunksize 4096 \
    --num_requests 32 \
    --max-total-tokens 262144 \
    --swa-prefix-tails 32 \
    --warmup_steps 20 --measure_steps 40 \
    --enable-deepmegamoe --no-engram-offload --force_load_balance --num_redundant_experts 0 --no-enable-eplb \
    --mem-fraction-static 0.81 --yoco_clip 140 \
 #   --profile --profile-steps 6 --profile-activities CPU GPU --profile-record-shapes --no-profile-with-stack \

