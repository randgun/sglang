#!/usr/bin/env bash
set -eo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
if [[ $# == 0 || $1 == --help ]]; then
    echo 'Usage: bash run.sh common|peak-4k [--check] [2048|4096|8192|16384|32768 ...]'
    exit 0
fi
variant=$1
shift
check=0
if [[ ${1:-} == --check ]]; then check=1; shift; fi
case "$variant" in
    common) chunks=(16384 32768) ;;
    peak-4k) chunks=(4096) ;;
    *) echo "Unknown variant: $variant" >&2; exit 2 ;;
esac
if (( $# )); then chunks=("$@"); fi
declare -A seen
for chunk in "${chunks[@]}"; do
    case "$chunk" in 2048|4096|8192|16384|32768) ;; *) exit 2;; esac
    [[ $variant == common || $chunk == 4096 ]] || exit 2
    [[ ${seen[$chunk]:-} == "" ]] || exit 2
    seen[$chunk]=1
done

: "${REPRO_SOURCE:?set REPRO_SOURCE to the prepared source checkout}"
: "${MODEL_PATH:?set MODEL_PATH to DeepSeek-V4.1-Flash-1017}"
: "${ASCEND_HOME_PATH:?source the Ascend CANN 9.3 environment first}"
: "${REPRO_DEPS:?set REPRO_DEPS to the directory from build_deps.sh}"
export MODEL_PATH
SGLANG_PATH=$(realpath "$REPRO_SOURCE")
export SGLANG_PATH
bench="$SGLANG_PATH/scripts/sglang_cann93_benchmark"
deps=$(realpath "$REPRO_DEPS")
results=$(realpath -m "${REPRO_RESULTS:-$PWD/prefill-runs}")
mkdir -p "$results"
run=$(mktemp -d "$results/$variant.XXXXXX")
test -r "$MODEL_PATH/config.json"
(cd "$SGLANG_PATH" && sha256sum --quiet -c "$here/$variant.sha256")
selector=sgl_kernel_npu/implementation/cannbot-dsl/indexer/quant_lightning_indexer.py
printf '264c853de8c2a933abc4da5fbd2240165343a04cb0f881cbe034df63b35e97cb  %s\n' "$deps/qli/$selector" |
    sha256sum --quiet -c -
(cd "$deps/deepgemm" && sha256sum --quiet -c "$here/deepgemm.sha256")

export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
npu-smi info -t topo -i 0 >"$run/topology.txt"
P8_CPU_LAYOUT=$(python3 "$here/cpu_layout.py" "$run/topology.txt")
export P8_CPU_LAYOUT
printf '%s\n' "$P8_CPU_LAYOUT" >"$run/cpu-layout.txt"
export WORK_DIR="$run/bootstrap"
export DG_JIT_CACHE_DIR="$results/jit/deepgemm"
export CANNBOTDSL_CACHE_DIR="$results/jit/cannbotdsl"
export TILELANG_CACHE_DIR="$results/jit/tilelang"
export PYTHONPATH="$SGLANG_PATH/python:$deps/qli:$deps/deepgemm${PYTHONPATH:+:$PYTHONPATH}"
export RANK=0 WORLD_SIZE=1 MASTER_ADDR=127.0.0.1
master=${MASTER_PORT:-39045}
hccl=${HCCL_IF_BASE_PORT:-54100}
export TASK_QUEUE_ENABLE=2 PER_STREAM_QUEUE=0 CPU_AFFINITY_CONF=0
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export SGLANG_NPU_USE_MULTI_STREAM=0 SGLANG_ZERO_OVERHEAD_SCHEDULING=1
export SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS=0 SGLANG_NPU_DSV41_MQSMLA=1
export SGLANG_OPT_DEEPGEMM_MEGA_GATE=1 SGLANG_OPT_FUSE_WQA_WKV=0
export SGLANG_NPU_ENGRAM_PREFILL_COLUMN_EXCHANGE=1 SGLANG_OPT_DEEPGEMM_DECODE_SHARED_EXPERT=1
export SGLANG_MHC_IMPL=torch_native SGLANG_NPU_PREFILL_MHC_REUSE_FP32=1
export SGLANG_NPU_PREFILL_ENGRAM_EXACT_WORKSPACE=1 SGLANG_NPU_EXPERIMENT_DEEPGEMM_PREFILL_TILING=1
export SGLANG_OPT_DSV4_DECODER_TAIL_GRAPH_NPU=1 SGLANG_DSV4_DECODER_TAIL_GRAPH_MAX_ROWS=1024
export SGLANG_NPU_DECODER_TAIL_GRAPH_MAX_PREFILL_CHUNK_ROWS=32768
export SGLANG_NPU_DECODER_TAIL_GRAPH_CAPTURE_QUEUE_SWITCH=1 SGLANG_NPU_DECODER_TAIL_GRAPH_ON_DEMAND=1
unset PROFILE MAX_TOTAL_TOKENS NUMA_NODES SGLANG_NPU_PREFILL_BOUNDED_MHC
unset SGLANG_ENABLE_WAR_BARRIER SGLANG_FORCE_COARSE_WAR_BARRIER
unset SGLANG_NPU_DEEPGEMM_PD_OVERLAP SGLANG_NPU_DEEPGEMM_PD_LOW_LATENCY
unset SGLANG_NPU_DSV41_PREFILL_METADATA_REUSE SGLANG_NPU_DSV41_SPARSE_DISPATCH_STREAM
unset SGLANG_NPU_PREFILL_QLI_METADATA_STREAM SGLANG_NPU_EXPERIMENT_PREFILL_QUERY_STREAM
unset SGLANG_NPU_DECODER_TAIL_GRAPH_MIN_PREFILL_ROWS
if [[ $variant == common ]]; then
    export SGLANG_OPT_DSV4_DECODER_TAIL_GRAPH_CAPTURE_ATTENTION=1
    export SGLANG_NPU_EXPERIMENT_PREFILL_NATIVE_WQKV_REUSE=1 SGLANG_NPU_EXPERIMENT_DEFER_PREFILL_FENCE=1
    export SGLANG_NPU_TAIL_GRAPH_EXACT_MULTI_REQUEST=1
    export SGLANG_NPU_TAIL_GRAPH_EXACT_MIN_ROWS=384 SGLANG_NPU_TAIL_GRAPH_EXACT_MAX_ROWS=512
else
    export SGLANG_OPT_DSV4_DECODER_TAIL_GRAPH_CAPTURE_ATTENTION=0
    unset SGLANG_NPU_EXPERIMENT_PREFILL_NATIVE_WQKV_REUSE SGLANG_NPU_EXPERIMENT_DEFER_PREFILL_FENCE
    unset SGLANG_NPU_TAIL_GRAPH_EXACT_MULTI_REQUEST SGLANG_NPU_TAIL_GRAPH_EXACT_MIN_ROWS SGLANG_NPU_TAIL_GRAPH_EXACT_MAX_ROWS
fi
env | LC_ALL=C sort | grep -E '^(SGLANG_|P8_CPU_LAYOUT=|TASK_QUEUE_ENABLE=|ASCEND_RT_VISIBLE_DEVICES=|PYTORCH_NPU_ALLOC_CONF=)' >"$run/effective-env.txt"
printf 'Variant %s, results %s\n' "$variant" "$run"
cd "$bench"
(source ./run_sweep.sh env; python3 "$here/check_deps.py")
if (( ! check )); then
    exec 9>"${REPRO_LOCK:-/tmp/sglang-prefill-950dt.lock}"
    flock -n 9
fi
for chunk in "${chunks[@]}"; do
    export MASTER_PORT=$master HCCL_IF_BASE_PORT=$hccl
    point="$run/$chunk"
    mkdir -p "$point"
    args=(--mode prefill --ep 8 --attn-dp-size 8 --cp 1 --affinity local12
          --context_length 131072 --cached_tokens 126976 --non_cached_tokens 4096
          --chunksize "$chunk" --prefill-num-requests 160 --warmup_steps 5 --measure_steps 10
          --enable-deepmegamoe --force_load_balance --num_redundant_experts 0 --no-enable-eplb
          --no-engram-offload --mem-fraction-static 0.85 --max-total-tokens 196608
          --yoco_clip 140 --max-running-requests 128
          --tracing_path "$point/traces" --run-dir "$point/raw" --result_jsonl "$point/result.jsonl")
    printf '%q ' bash run_sweep.sh single "${args[@]}" >"$point/command.sh"
    printf '\n' >>"$point/command.sh"
    printf 'MASTER_PORT=%s\nHCCL_IF_BASE_PORT=%s\n' "$master" "$hccl" >"$point/ports.txt"
    bash run_sweep.sh single "${args[@]}" --check | tee "$point/check.log"
    if (( ! check )); then
        npu-smi info >"$point/prelaunch-npu-smi.txt"
        [[ $(awk '/No running processes found in NPU/ {n++} END {print n+0}' "$point/prelaunch-npu-smi.txt") == 8 ]] ||
            { echo 'Expected eight idle NPUs before the offline benchmark.' >&2; exit 2; }
        rc=0
        bash run_sweep.sh single "${args[@]}" 2>&1 | tee "$point/terminal.log" || rc=$?
        printf '%s\n' "$rc" >"$point/exit"
        (( rc == 0 )) || exit "$rc"
        python3 "$here/verify.py" "$point" "$chunk" | tee "$point/verified.json"
    fi
    master=$((master + 1))
    hccl=$((hccl + 64))
done
