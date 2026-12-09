#!/usr/bin/env bash
# Set only this PR's switches. Keep the caller's actual model/EP/graph recipe.
set -eu

usage() {
    echo "Usage: bash $0 baseline|all|NAME|all-minus-NAME -- COMMAND [ARG ...]" >&2
    echo "NAME: woa, mhc, gate, overlap, qnorm, index-qw" >&2
    exit 2
}

[[ $# -ge 3 && $2 == -- ]] || usage
mode=$1
shift 2
names=(woa mhc gate overlap qnorm index-qw)
suffixes=(WOA_PREP BOUNDARY_MHC TILED_GATE QKV_OVERLAP QNORM_MX INDEX_QW)
matched=0
for i in "${!names[@]}"; do
    value=0
    case "$mode" in
        all) value=1; matched=1 ;;
        baseline) matched=1 ;;
        "${names[i]}") value=1; matched=1 ;;
        all-minus-*)
            if [[ "$mode" == "all-minus-${names[i]}" ]]; then
                matched=1
            else
                value=1
            fi ;;
    esac
    export "SGLANG_A5_PREFILL_${suffixes[i]}=$value"
done
[[ $matched == 1 ]] || usage
exec "$@"
