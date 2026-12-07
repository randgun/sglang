#!/usr/bin/env bash
set -euo pipefail

fail() {
    printf '%s\n' "$*" >&2
    exit 2
}

warn_or_fail() {
    if [[ "${REPRO_STRICT:-0}" == "1" ]]; then
        fail "ERROR (REPRO_STRICT=1): $*"
    fi
    printf 'WARNING: %s\n' "$*" >&2
}

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
check=0
skip_idle_check=${REPRO_SKIP_IDLE_CHECK:-0}
skip_verify=${REPRO_SKIP_VERIFY:-0}
use_installed_deps=${REPRO_USE_INSTALLED_DEPS:-0}

while (( $# )); do
    case "$1" in
        --help|-h)
            cat <<'EOF'
Usage: bash run.sh [--check] [--skip-idle-check] [--no-verify] [2048|4096|8192|16384|32768 ...]

Options:
  --check             Validate dependencies, CPU layout, and expanded commands without claiming NPUs
  --skip-idle-check   Skip pre-launch npu-smi idle check (same as REPRO_SKIP_IDLE_CHECK=1)
  --no-verify         Skip post-run verify.py check (same as REPRO_SKIP_VERIFY=1)

Optional environment variables:
  ASCEND_RT_VISIBLE_DEVICES  Eight NPU IDs to use (default: 0,1,2,3,4,5,6,7)
  P8_CPU_LAYOUT              Eight semicolon-separated CPU ranges; trusted directly if set
  REPRO_USE_INSTALLED_DEPS=1 Allow running without REPRO_DEPS using pre-installed deep_gemm/sgl_kernel_npu
  REPRO_STRICT=1             Enforce exact reference SHA-256 and strict topology checks
EOF
            exit 0
            ;;
        --check) check=1; shift ;;
        --skip-idle-check) skip_idle_check=1; shift ;;
        --no-verify) skip_verify=1; shift ;;
        --) shift; break ;;
        --*) fail "Unknown option '$1'. Use --help." ;;
        *) break ;;
    esac
done

chunks=(16384 32768)
if (( $# )); then chunks=("$@"); fi
declare -A seen
for chunk in "${chunks[@]}"; do
    case "$chunk" in
        2048|4096|8192|16384|32768) ;;
        *) fail "Invalid chunk '$chunk'. Use 2048, 4096, 8192, 16384, or 32768." ;;
    esac
    [[ -z ${seen[$chunk]:-} ]] || fail "Chunk $chunk was listed twice."
    seen[$chunk]=1
done

: "${MODEL_PATH:?set MODEL_PATH to DeepSeek-V4.1-Flash-1017}"
: "${ASCEND_HOME_PATH:?source the Ascend CANN 9.3 environment first}"
[[ -r "$MODEL_PATH/config.json" ]] || fail "Missing model config under $MODEL_PATH."
MODEL_PATH=$(realpath -e -- "$MODEL_PATH")
SGLANG_PATH=$(cd "$here/../../.." && pwd)

deps=""
if [[ -n "${REPRO_DEPS:-}" ]]; then
    [[ -d "$REPRO_DEPS" ]] || fail "REPRO_DEPS directory '$REPRO_DEPS' does not exist. Run build_deps.sh first."
    deps=$(realpath -e -- "$REPRO_DEPS")
elif [[ "$use_installed_deps" != "1" ]]; then
    fail "set REPRO_DEPS to the directory from build_deps.sh (or set REPRO_USE_INSTALLED_DEPS=1 to use pre-installed packages)"
fi

export MODEL_PATH
export SGLANG_PATH
bench="$SGLANG_PATH/scripts/sglang_cann93_benchmark"
results=$(realpath -m -- "${REPRO_RESULTS:-$PWD/prefill-runs}")

if [[ -n "$deps" ]]; then
    if [[ -d "$deps/qli" ]] && ! (cd "$deps" && sha256sum --quiet -c "$here/qli.sha256" 2>/dev/null); then
        warn_or_fail "QLI overlay in $deps differs from reference qli.sha256."
    fi
    if [[ -d "$deps/deepgemm" ]] && ! (cd "$deps/deepgemm" && sha256sum --quiet -c "$here/deepgemm.sha256" 2>/dev/null); then
        warn_or_fail "DeepGEMM source in $deps/deepgemm differs from reference deepgemm.sha256."
    fi
fi

mkdir -p "$results"
run=$(mktemp -d "$results/prefill.XXXXXX")
printf 'SGLang checkout %s\nResults %s\n' "$SGLANG_PATH" "$run"

export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
npu-smi info -t topo -i 0 >"$run/topology.txt" 2>&1 || true
P8_CPU_LAYOUT=$(python3 "$here/cpu_layout.py" "$run/topology.txt")
export P8_CPU_LAYOUT
printf '%s\n' "$P8_CPU_LAYOUT" >"$run/cpu-layout.txt"
export WORK_DIR="$run/bootstrap"
export DG_JIT_CACHE_DIR="${DG_JIT_CACHE_DIR:-$results/jit/deepgemm}"
export CANNBOTDSL_CACHE_DIR="${CANNBOTDSL_CACHE_DIR:-$results/jit/cannbotdsl}"
export TILELANG_CACHE_DIR="${TILELANG_CACHE_DIR:-$results/jit/tilelang}"

py_prefix="$SGLANG_PATH/python"
if [[ -n "$deps" ]]; then
    [[ -d "$deps/qli" ]] && py_prefix="$py_prefix:$deps/qli"
    [[ -d "$deps/deepgemm" ]] && py_prefix="$py_prefix:$deps/deepgemm"
fi
export PYTHONPATH="$py_prefix${PYTHONPATH:+:$PYTHONPATH}"
export RANK=0 WORLD_SIZE=1 MASTER_ADDR=127.0.0.1
master_base=${MASTER_PORT:-39045}
hccl_base=${HCCL_IF_BASE_PORT:-54100}

# Preserve caller's custom CPATH/CPLUS_INCLUDE_PATH (e.g., gcc-11 headers for bisheng)
# across run_sweep.sh's setup_cann93_env(), which otherwise forces /usr/include/c++/13.
if [[ -z "${BENCH_BISHENG_ENV_JSON:-}" && ( -n "${CPATH:-}" || -n "${CPLUS_INCLUDE_PATH:-}" ) ]]; then
    BENCH_BISHENG_ENV_JSON=$(python3 - <<'PY'
import json, os
env = {}
for key in ("CPATH", "CPLUS_INCLUDE_PATH"):
    val = os.environ.get(key)
    if val:
        env[key] = val
print(json.dumps(env))
PY
    )
    export BENCH_BISHENG_ENV_JSON
fi

if [[ -n "${HCCL_BUFFSIZE:-}" && "${HCCL_BUFFSIZE}" =~ ^[0-9]+$ && "${HCCL_BUFFSIZE}" -lt 400 ]]; then
    printf 'WARNING: HCCL_BUFFSIZE=%s is smaller than the default 400.\n' "$HCCL_BUFFSIZE" >&2
fi
if [[ -n "${DEEPEP_HCCL_BUFFSIZE:-}" && "${DEEPEP_HCCL_BUFFSIZE}" =~ ^[0-9]+$ && "${DEEPEP_HCCL_BUFFSIZE}" -lt 400 ]]; then
    printf 'WARNING: DEEPEP_HCCL_BUFFSIZE=%s is smaller than the default 400.\n' "$DEEPEP_HCCL_BUFFSIZE" >&2
fi

# Task queue 2 is the measured device setting. The tail-graph code temporarily
# changes the capture queue mode where needed and restores it for replay.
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
export SGLANG_NPU_DECODER_TAIL_GRAPH_PRESERVE_MHC_STATE=1
export SGLANG_OPT_DSV4_DECODER_TAIL_GRAPH_CAPTURE_ATTENTION=1
export SGLANG_NPU_EXPERIMENT_PREFILL_NATIVE_WQKV_REUSE=1 SGLANG_NPU_EXPERIMENT_DEFER_PREFILL_FENCE=1
export SGLANG_NPU_TAIL_GRAPH_EXACT_MULTI_REQUEST=1
export SGLANG_NPU_TAIL_GRAPH_EXACT_MIN_ROWS=384 SGLANG_NPU_TAIL_GRAPH_EXACT_MAX_ROWS=512
# The reference used eager encoder Prefill, without the PD and profiling
# overrides that often linger from another 1202 test in the same terminal.
unset PROFILE MAX_TOTAL_TOKENS NUMA_NODES
unset SGLANG_NPU_PREFILL_BOUNDED_MHC SGLANG_SET_CPU_AFFINITY
unset SGLANG_ENABLE_WAR_BARRIER SGLANG_FORCE_COARSE_WAR_BARRIER
unset SGLANG_NPU_DEEPGEMM_PD_OVERLAP SGLANG_NPU_DEEPGEMM_PD_LOW_LATENCY
unset SGLANG_NPU_DSV41_PREFILL_METADATA_REUSE SGLANG_NPU_DSV41_SPARSE_DISPATCH_STREAM
unset SGLANG_NPU_PREFILL_QLI_METADATA_STREAM SGLANG_NPU_EXPERIMENT_PREFILL_QUERY_STREAM
unset SGLANG_NPU_DECODER_TAIL_GRAPH_MIN_PREFILL_ROWS
env | LC_ALL=C sort | grep -E '^(SGLANG_|P8_CPU_LAYOUT=|TASK_QUEUE_ENABLE=|ASCEND_RT_VISIBLE_DEVICES=|PYTORCH_NPU_ALLOC_CONF=|HCCL_BUFFSIZE=|DEEPEP_HCCL_BUFFSIZE=|LD_PRELOAD=|CPATH=|CPLUS_INCLUDE_PATH=|BENCH_BISHENG_ENV_JSON=)' >"$run/effective-env.txt"
cd "$bench"
( set +u; source ./run_sweep.sh env; python3 "$here/check_deps.py" ) |
    tee "$run/dependencies.txt"

# Every sweep point shares the real cached-prefix workload. Chunk is the new
# token budget per step/rank, while each request always adds a 4096-token suffix.
common_args=(--mode prefill --ep 8 --attn-dp-size 8 --cp 1 --affinity local12
             --context_length 131072 --cached_tokens 126976 --non_cached_tokens 4096
             --prefill-num-requests 160 --warmup_steps 5 --measure_steps 10
             --enable-deepmegamoe --force_load_balance --num_redundant_experts 0 --no-enable-eplb
             --no-engram-offload --mem-fraction-static 0.85 --max-total-tokens 196608
             --yoco_clip 140 --max-running-requests 128)

select_point() {
    local index=$1
    chunk=${chunks[$index]}
    point="$run/$chunk"
    export MASTER_PORT=$((master_base + index)) HCCL_IF_BASE_PORT=$((hccl_base + index * 64))
    command=(bash "$bench/run_sweep.sh" single "${common_args[@]}" --chunksize "$chunk"
             --tracing_path "$point/traces" --run-dir "$point/raw" --result_jsonl "$point/result.jsonl")
}

check_visible_npus_idle() {
    local smi_file=$1
    local target_chunk=$2
    python3 - "$smi_file" "$ASCEND_RT_VISIBLE_DEVICES" "$target_chunk" "${REPRO_STRICT:-0}" <<'PY'
import re
import sys
from pathlib import Path

text = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
devices = [int(x.strip()) for x in sys.argv[2].split(",") if x.strip()]
chunk = sys.argv[3]
strict = sys.argv[4] == "1"

# Collect NPUs explicitly reported idle (works on both 8-NPU and 16-NPU hosts).
idle_npus = {int(m.group(1)) for m in re.finditer(r"No running processes found in NPU\s+(\d+)", text)}
# Collect NPUs with active process rows in the lower process table.
busy_npus: set[int] = set()
in_proc_table = False
for line in text.splitlines():
    if "Process id" in line and "Process name" in line:
        in_proc_table = True
        continue
    if not in_proc_table:
        continue
    m = re.match(r"^\|\s*(\d+)\s+\d+\s*\|\s*(\d+)\s*\|", line)
    if m:
        busy_npus.add(int(m.group(1)))

busy_targets = sorted(d for d in devices if d in busy_npus)
if busy_targets:
    sys.exit(
        f"Chunk {chunk} cannot start: target NPU(s) {busy_targets} have running processes. "
        "Clear them or pass --skip-idle-check / REPRO_SKIP_IDLE_CHECK=1."
    )

if idle_npus:
    missing_idle = sorted(d for d in devices if d not in idle_npus)
    if missing_idle:
        msg = (
            f"Chunk {chunk}: target NPU(s) {missing_idle} were not listed as idle in npu-smi info "
            f"(visible={devices}, reported_idle={sorted(idle_npus)})."
        )
        if strict:
            sys.exit(msg)
        print(f"WARNING: {msg}", file=sys.stderr)
elif not in_proc_table:
    msg = f"Chunk {chunk}: could not parse npu-smi info process table; proceeding."
    if strict:
        sys.exit(msg)
    print(f"WARNING: {msg}", file=sys.stderr)
PY
}

# Resolve all selected configs before acquiring the device lock or loading weights.
for index in "${!chunks[@]}"; do
    select_point "$index"
    mkdir -p "$point"
    {
        printf 'cd %q\n' "$bench"
        printf 'export MASTER_PORT=%q HCCL_IF_BASE_PORT=%q\n' "$MASTER_PORT" "$HCCL_IF_BASE_PORT"
        printf '%q ' "${command[@]}"
        printf '\n'
    } >"$point/command.sh"
    printf 'Checking chunk %s\n' "$chunk"
    "${command[@]}" --check >"$point/check.log" 2>&1 ||
        { cat "$point/check.log" >&2; fail "Launch check failed for chunk $chunk."; }
done
if (( check )); then
    echo 'Launch checks passed. See check.log for the effective offline command.'
    exit 0
fi

lock=${REPRO_LOCK:-/tmp/sglang-prefill-950dt.lock}
exec 9>"$lock"
flock --nonblock 9 || fail "A Prefill run already holds $lock. Set REPRO_LOCK to a separate path if sharing /tmp across containers."
for index in "${!chunks[@]}"; do
    select_point "$index"
    npu-smi info >"$point/prelaunch-npu-smi.txt" 2>&1 || true
    if [[ "$skip_idle_check" != "1" ]]; then
        check_visible_npus_idle "$point/prelaunch-npu-smi.txt" "$chunk"
    fi
    rc=0
    "${command[@]}" 2>&1 | tee "$point/terminal.log" || rc=$?
    printf '%s\n' "$rc" >"$point/exit"
    (( rc == 0 )) || exit "$rc"
    if [[ "$skip_verify" == "1" ]]; then
        echo "Skipping verify.py because --no-verify / REPRO_SKIP_VERIFY=1 is set."
    else
        python3 "$here/verify.py" "$point" "$chunk" >"$point/verified.json.tmp"
        mv -- "$point/verified.json.tmp" "$point/verified.json"
        cat "$point/verified.json"
    fi
done
