#!/usr/bin/env bash
set -eo pipefail

kit=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(git -C "$kit" rev-parse --show-toplevel)
sglang_sha=$(git -C "$repo" rev-parse HEAD)
deepgemm_sha=fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7
adapter_sha=2012994ad904ea234716168de9448950e4f8fedebebf05e3bc3b70479abc97e6
work=${WORK_DIR:-"$kit/.work-cann930"}
[[ "$work" = /* ]] || work="$PWD/$work"
cann_root=${CANN_RUNTIME_HOME:-/usr/local/Ascend/cann-9.3.0}
toolkit=${CANN_TOOLKIT_ENV:-"$cann_root/set_env.sh"}
atb=${ATB_ENV:-/usr/local/Ascend/nnal/atb/set_env.sh}

fail() { printf '%s\n' "$*" >&2; exit 2; }

runtime_libraries() {
    export ASCEND_HOME_PATH="$cann_root" ASCEND_TOOLKIT_HOME="$cann_root"
    export ASCEND_OPP_PATH="$cann_root/opp"
    local driver=${ASCEND_DRIVER_LIBDIR:-/usr/local/Ascend/driver/lib64}
    local hcc="$ASCEND_HOME_PATH/tools/hcc/aarch64-target-linux-gnu/lib64"
    local extra=${ELFUTILS_LIBDIR:+$ELFUTILS_LIBDIR:}
    local site
    site=$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
    export LD_LIBRARY_PATH="$cann_root/lib64:$cann_root/aarch64-linux/lib64:$driver/driver:$driver/common:$hcc:$extra$site/torch/lib:$site/torch_npu/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    # The hcc toolchain dir first in LD_LIBRARY_PATH shadows the system
    # libstdc++ with a build missing the GLIBCXX_3.4.29 futex symbols that
    # mooncake (the default PD transfer backend) needs. Preload the system
    # one so both resolve.
    if [[ -r /usr/lib/aarch64-linux-gnu/libstdc++.so.6 ]]; then
        export LD_PRELOAD="/usr/lib/aarch64-linux-gnu/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}"
    fi
}

setup_sdk() {
    source "$toolkit"
    runtime_libraries
}

checkout() {
    local path=$1 url=$2 commit=$3
    if [[ ! -e "$path" ]]; then
        mkdir "$path"
        git -C "$path" init -q
        git -C "$path" fetch --depth=1 "$url" "$commit"
        git -C "$path" checkout -q --detach FETCH_HEAD
    fi
    [[ "$(git -C "$path" rev-parse HEAD)" == "$commit" ]] ||
        fail "Wrong revision in $path. Use a fresh WORK_DIR."
}

apply_patch_once() {
    local path=$1 patch=$2
    if git -C "$path" apply --reverse --check "$patch" 2>/dev/null; then
        return
    fi
    git -C "$path" apply --check "$patch"
    git -C "$path" apply "$patch"
}

vendor_env() {
    local cxx=${GCC11_INCLUDE:-/usr/include/c++/11}
    local cxx_arch=${GCC11_ARCH_INCLUDE:-/usr/include/aarch64-linux-gnu/c++/11}
    # Release run: host-side JIT builds (triton npu_utils, cann_ops ops)
    # fail against the GCC 11 headers; the device JIT has not needed
    # them on the 9.3.0 release. Re-enable with DEVICE_JIT_GCC11=1.
    if [[ -n "${DEVICE_JIT_GCC11:-}" ]]; then
        export CPLUS_INCLUDE_PATH="$cxx:$cxx_arch"
    else
        unset CPLUS_INCLUDE_PATH
    fi
    runtime_libraries
    export DG_JIT_CACHE_DIR="$work/deepgemm-jit"
    export CANNBOTDSL_CACHE_DIR="$work/cannbot-cache"
    # Place pip after the prepared packages so pip cannbot-dsl 0.8.0
    # (tensor.reinterpret, used by the adapter) shadows the cannbotdsl
    # bundled with the host CANN release that set_env.sh prepends.
    local site
    site=$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
    export PYTHONPATH="$work/sglang/python:$work/adapter:$work/adapter/compat:$work/deepgemm:$site${PYTHONPATH:+:$PYTHONPATH}"
    export SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS=0 SGLANG_SIMULATE_UNIFORM_EXPERTS=0
    export HCCL_SOCKET_IFNAME=${HCCL_SOCKET_IFNAME:-lo} GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-lo}
    export HCCL_CONNECT_TIMEOUT=${HCCL_CONNECT_TIMEOUT:-300} HCCL_EXEC_TIMEOUT=${HCCL_EXEC_TIMEOUT:-900}
}

need_idle() {
    local status
    status=$(npu-smi info)
    printf '%s\n' "$status" | python3 "$kit/check_idle.py"
}

case "${1:-help}" in
    preflight)
        setup_sdk
        python3 "$kit/check_env.py" "${@:2}"
        ;;
    prepare)
        setup_sdk
        grep -Eiqs '^version[[:space:]]*=[[:space:]]*9\.3\.0[[:space:]]*$' \
            "$cann_root/compiler/version.info" "$cann_root/version.info" || fail "CANN 9.3.0 is required."
        mkdir -p "$work"
        archive=${CANN93_ADAPTER_TGZ:-"$work/cann93-v41-arch35-adapter.tgz"}
        if [[ ! -r "$archive" && -z "${CANN93_ADAPTER_TGZ:-}" ]]; then
            command -v gh >/dev/null || fail "Set CANN93_ADAPTER_TGZ or install and authenticate gh."
            gh release download dsv41-pr41-cann930-repro -R AkiYangDev/profiling-artifacts \
                -p cann93-v41-arch35-adapter.tgz -D "$work"
        fi
        [[ -r "$archive" ]] || fail "Cannot read the CANN adapter archive: $archive"
        printf '%s  %s\n' "$adapter_sha" "$archive" | sha256sum -c -
        if [[ ! -e "$work/sglang" ]]; then
            git -C "$repo" worktree add --detach "$work/sglang" "$sglang_sha"
        fi
        [[ "$(git -C "$work/sglang" rev-parse HEAD)" == "$sglang_sha" ]] ||
            fail "Prepared worktree is for a different revision. Use a fresh WORK_DIR."
        checkout "$work/deepgemm" "${DEEPGEMM_GIT_REMOTE:-https://github.com/deepseek-ai/DeepGEMM-Ascend.git}" "$deepgemm_sha"
        apply_patch_once "$work/sglang" "$kit/cann93-mhc.patch"
        apply_patch_once "$work/deepgemm" "$kit/late-weight-dense.patch"
        apply_patch_once "$work/deepgemm" "$kit/cann93-release-syrk.patch"
        (cd "$work" && sha256sum -c "$kit/source-files.sha256")
        if [[ ! -d "$work/adapter" ]]; then
            adapter_tmp=$(mktemp -d "$work/adapter.XXXXXX")
            tar -xzf "$archive" -C "$adapter_tmp"
            mv "$adapter_tmp" "$work/adapter"
        fi
        # Extend the adapter's mHC runtime gate to the CANN 9.3.0 release:
        # the beta.1 pilot kernel runs on it, but the adapter only accepted
        # the beta version line by default.
        python3 - "$work/adapter/cann93_pre.py" <<'GATE'
import sys
p = sys.argv[1]
s = open(p).read()
if '"Version=9.3.0" not in version' not in s:
    s = s.replace(
        'if "Version=9.3.0-beta.1" not in version:',
        'if "Version=9.3.0-beta.1" not in version and "Version=9.3.0" not in version:')
    s = s.replace(
        'return "Version=9.3.0-beta.1" in version.read_text().splitlines()',
        'lines = version.read_text().splitlines()\n'
        '    return "Version=9.3.0-beta.1" in lines or "Version=9.3.0" in lines')
    open(p, "w").write(s)
GATE
        (cd "$work/deepgemm" &&
            git submodule update --init --recursive &&
            env -u CPLUS_INCLUDE_PATH CC="${CC_HOST:-gcc-13}" CXX="${CXX_HOST:-g++-13}" \
                MAX_JOBS="${MAX_JOBS:-4}" bash develop.sh)
        # Prebuild the host-side JIT extensions with the default toolchain
        # headers: vendor_env points CPLUS_INCLUDE_PATH at GCC 11 for the
        # device JIT, which breaks the cann_ops_transformer ops and the
        # triton Ascend npu_utils host builds (g++-13, GCC 11 libstdc++).
        ( source "$toolkit"
          unset CPLUS_INCLUDE_PATH
          python3 "$kit/prebuild_host_jit.py" >/dev/null )
        ;;
    check|serve|offline|offline-check)
        action=$1
        shift
        setup_sdk
        [[ "$(git -C "$work/sglang" rev-parse HEAD)" == "$sglang_sha" ]] ||
            fail "Run prepare for the current SGLang revision."
        if [[ "$action" == serve || "$action" == offline ]]; then need_idle; fi
        source "$atb"
        if [[ -r /usr/local/memfabric_hybrid/set_env.sh ]]; then
            source /usr/local/memfabric_hybrid/set_env.sh
        fi
        vendor_env
        : "${MODEL_PATH:?Set MODEL_PATH to the V4.1-Flash weights directory}"
        [[ -r "$MODEL_PATH/config.json" ]] || fail "Missing model config.json: $MODEL_PATH"
        (( $# )) || fail "Select native or deepgemm."
        offline_launch=()
        serve_launch=()
        chunk=32768
        if [[ "$action" == offline || "$action" == offline-check ]]; then
            rows=$1
            shift
            case "$rows" in
                2048|4096) prefill_mode=allgather ;;
                8192|16384|32768) prefill_mode=alltoallv ;;
                *) fail 'Use a per-rank chunk of 2048, 4096, 8192, 16384, or 32768.' ;;
            esac
            chunk=$((8 * rows))
            mode=offline
            affinity=default
            if [[ -n "${P8_CPU_LAYOUT:-}" ]]; then affinity=local12; fi
            offline_launch=(--suite "$kit/ch$rows.json" --affinity "$affinity")
            if [[ "$action" == offline-check ]]; then offline_launch+=(--check); fi
        else
            mode=$1
            shift
            serve_launch=(--host 127.0.0.1 --port "${PORT:-30197}" --disaggregation-mode prefill
                --disaggregation-transfer-backend "${PD_BACKEND:-mooncake}"
                --disaggregation-bootstrap-port "${BOOTSTRAP_PORT:-18998}")
        fi
        case "$mode" in
            native) moe='{"prefill":"allgather","decode":"low_latency"}' ;;
            offline) moe=$(printf '{"prefill":"%s","decode":"low_latency"}' "$prefill_mode") ;;
            deepgemm) moe='{"prefill":"fused_op","decode":"low_latency","fused_op_provider":"deepgemm"}' ;;
            *) fail "Select native or deepgemm." ;;
        esac
        args=(--model-path "$MODEL_PATH" --device npu "${serve_launch[@]}"
            --tp-size 8 --attn-dp-size 8 --ep-size 8 --enable-dp-lm-head
            --context-length 135168 --max-total-tokens "${MAX_TOTAL_TOKENS:-393216}"
            --mem-fraction-static "${MEM_FRACTION_STATIC:-0.90}" --max-running-requests 128
            --chunked-prefill-size "$chunk" --max-prefill-tokens 131072 --page-size 128
            --random-seed 42
            --attention-backend dsv4 --trust-remote-code --language-model-only
            --json-model-override-args '{"architectures":["DeepseekV4ForCausalLM"]}'
            --moe-a2a-backend ascend_ops --moe-ascend-ops-config "$moe"
            --ep-num-redundant-experts 32 --ep-dispatch-algorithm static
            --init-expert-location trivial --swa-prefix-tails 32 --enable-cache-report
            --enable-decoder-swa-bounded-replay --disable-overlap-schedule
            --disable-prefill-cuda-graph --disable-decode-cuda-graph --skip-server-warmup)
        if [[ -n "${NUMA_NODES:-}" ]]; then
            read -r -a nodes <<<"$NUMA_NODES"
            [[ "${#nodes[@]}" == 8 ]] || fail "NUMA_NODES must contain eight NUMA node IDs."
            args+=(--numa-node "${nodes[@]}")
        fi
        export SGLANG_DSV4_NATIVE_ATTN=0 SGLANG_DSV4_DBG_ATTN=1 SGLANG_SHALLOW_FUSED_ROPE_FQ4=0
        export SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS=0 SGLANG_OPT_USE_OVERLAP_STORE_CACHE=False
        export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
        unset SGLANG_ENABLE_SPEC_V2 SGLANG_RAGGED_VERIFY_MODE SGLANG_SIMULATE_ACC_LEN SGLANG_SIMULATE_ACC_METHOD
        if [[ "$mode" == offline ]]; then
            exec python3 "$kit/bench_model.py" "${offline_launch[@]}" "$@" -- "${args[@]}" --skip-tokenizer-init
        fi
        if [[ "$action" == check ]]; then
            exec python3 "$kit/check_config.py" "$mode" "${args[@]}" "$@"
        fi
        exec python3 -m sglang.launch_server "${args[@]}" "$@"
        ;;
    *)
        printf '%s\n' 'Usage: bash repro.sh {preflight|prepare|check <native|deepgemm>|serve <native|deepgemm>|offline[-check] CHUNK --out PATH}'
        ;;
esac
