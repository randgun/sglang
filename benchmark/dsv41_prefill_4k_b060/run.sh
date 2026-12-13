#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
mode=${1:-}
case "$mode" in
  4k) script=bench_uniform_metadata.py ;;
  4k-repeat) script=bench_meta_holdout.py ;;
  *) echo "Usage: bash run.sh {4k|4k-repeat} [benchmark options]" >&2; exit 2 ;;
esac
shift

: "${SGLANG_SRC:?Set SGLANG_SRC to the pinned and patched checkout}"
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
if test -f /usr/local/memfabric_hybrid/set_env.sh; then
  source /usr/local/memfabric_hybrid/set_env.sh
fi
site=$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
toolchain="$ASCEND_HOME_PATH/tools/hcc/aarch64-target-linux-gnu/lib64"
extra="${ELFUTILS_LIBDIR:+$ELFUTILS_LIBDIR:}"
export LD_LIBRARY_PATH="$toolchain:$extra$site/torch/lib:$site/torch_npu/lib:${LD_LIBRARY_PATH:-}"
export VENDOR_DIR="$PWD/runtime/vendor"
export PYTHONPATH="$SGLANG_SRC/python:$PWD:${PYTHONPATH:-}"
export CANNBOTDSL_CACHE_DIR="${CANNBOTDSL_CACHE_DIR:-$PWD/cannbot-cache}"
export HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo HCCL_CONNECT_TIMEOUT=300 HCCL_EXEC_TIMEOUT=900
export SGLANG_DSV4_NATIVE_ATTN=0 SGLANG_DSV4_DBG_ATTN=1 SGLANG_SHALLOW_FUSED_ROPE_FQ4=0
export SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS=0 SGLANG_OPT_USE_OVERLAP_STORE_CACHE=False
unset SGLANG_ENABLE_SPEC_V2 SGLANG_RAGGED_VERIFY_MODE SGLANG_SIMULATE_ACC_LEN
unset SGLANG_SIMULATE_ACC_METHOD SGLANG_DSPARK_FAST_KERNEL FORCE_DRAFT_MODEL_NON_QUANT
exec python3 "$script" --affinity local12 "$@"
