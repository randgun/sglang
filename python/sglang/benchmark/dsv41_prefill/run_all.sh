#!/usr/bin/env bash
# One-click DSV4.1-Flash Prefill benchmark on a prepared eight-card 950DT host.
#   bash run_all.sh                   # offline, default tier 4096
#   bash run_all.sh 2048 8192 ...     # offline, given tiers
#   bash run_all.sh serve              # native vs DeepGEMM HTTP comparison
# Assumes `bash repro.sh prepare` ran once. MODEL_PATH / P8_CPU_LAYOUT override
# defaults; SHORT=1 runs the serve arms as a quick smoke (1k prefix, 1 step).
set -euo pipefail
kit=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
mkdir -p "$kit/logs" "$kit/results"
export MODEL_PATH=${MODEL_PATH:-/mnt/share/weight/DeepSeek-V4.1-Flash-1017}
export P8_CPU_LAYOUT=${P8_CPU_LAYOUT:-288-299;300-311;312-323;324-335;96-107;108-119;120-131;132-143}

show() {
    python3 - "$1" <<'PY'
import json, sys
c = next(iter(json.load(open(sys.argv[1])).values()))
print(f"  mean_step_ms={c['mean_common_step_ms']:.1f} tps_per_card={c['input_tps_per_card']:.0f} "
      f"first_token_p50_ms={c['first_token_p50_ms']:.0f} finished={c['finished']}")
PY
}

serve_arm() {
    local mode=$1 provider=cann log pid
    [[ $mode == deepgemm ]] && provider=deepgemm
    log=$kit/logs/serve-$mode-$(date +%Y%m%d-%H%M%S).log
    echo "== serve $mode -> $log"
    bash "$kit/repro.sh" serve "$mode" >"$log" 2>&1 &
    pid=$!
    python3 - "$pid" <<'PY'
import os, sys, time, urllib.request
pid = int(sys.argv[1])
deadline = time.time() + 2400
while time.time() < deadline:
    try:
        urllib.request.urlopen("http://127.0.0.1:30197/server_info", timeout=10)
        print("server ready")
        raise SystemExit(0)
    except SystemExit:
        raise
    except Exception:
        try:
            os.kill(pid, 0)
        except OSError:
            raise SystemExit("serve died; see its log")
        time.sleep(10)
raise SystemExit("server not ready in 40 min")
PY
    local bench=(--provider "$provider" --out "$kit/$mode.json")
    [[ ${SHORT:-} ]] && bench+=(--prefix-tokens 1024 --new-tokens 1024 --warmup 1 --steps 1)
    python3 "$kit/bench_prefill.py" "${bench[@]}"
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
}

case "${1:-4096}" in
    serve)
        serve_arm native
        serve_arm deepgemm
        python3 "$kit/compare.py" "$kit/native.json" "$kit/deepgemm.json"
        ;;
    *)
        for tier in "${@:-4096}"; do
            out=$kit/results/$(date +%Y%m%d-%H%M%S)-$tier
            echo "== offline $tier -> $out"
            bash "$kit/repro.sh" offline "$tier" --out "$out" 2>&1 | tee "$kit/logs/$(basename "$out").log"
            show "$out/result.json"
        done
        ;;
esac
