#!/usr/bin/env bash
# Ascend 950 DSV4.1: eager 4K parent, exact 128-row decoder tail graph.
# Pass the same checkpoint, expert layout, request count, etc. as the control.
set -euo pipefail

export SGLANG_OPT_DSV4_DECODER_TAIL_GRAPH_NPU=1
export SGLANG_OPT_DSV4_DECODER_TAIL_GRAPH_CAPTURE_ATTENTION=1
export SGLANG_NPU_DECODER_TAIL_GRAPH_PRESERVE_MHC_STATE=1
export SGLANG_DSV4_DECODER_TAIL_GRAPH_MAX_ROWS=128
export SGLANG_NPU_DECODER_TAIL_GRAPH_MAX_PREFILL_CHUNK_ROWS=4096
export SGLANG_NPU_EXPERIMENT_PREFILL_NATIVE_WQKV_REUSE=1

exec python3 "$(dirname "$0")/benchmark.py" \
    --ep 8 --attn-dp-size 8 --cp 1 --moe-provider deepgemm \
    --chunksize 4096 --input-len 131072 --suffix-len 4096 "$@"
