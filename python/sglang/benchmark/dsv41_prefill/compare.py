"""Compare matched native and DeepGEMM Prefill HTTP results."""

import argparse
import json
from pathlib import Path


def compare(native, candidate, provider="deepgemm"):
    if (native["server"]["provider"], candidate["server"]["provider"]) != (
        "cann",
        provider,
    ):
        raise ValueError(f"Expected a native AllGather result followed by {provider}")
    ignored = {"provider", "prefill"}
    base_config, candidate_config = (
        {key: value for key, value in result["server"].items() if key not in ignored}
        for result in (native, candidate)
    )
    if base_config != candidate_config:
        raise ValueError("Resolved server settings differ beyond the Prefill provider")
    keys = (
        "measurement",
        "seed",
        "prefix_tokens",
        "new_tokens_per_request",
        "warmup",
        "measured_bursts",
        "completed_requests",
        "new_tokens",
    )
    for key in keys:
        if native[key] != candidate[key]:
            raise ValueError(f"Benchmark settings differ for {key}")
    same, count = 0, 0
    for a, b in zip(native["bursts"], candidate["bursts"], strict=True):
        for x, y in zip(a["rows"], b["rows"], strict=True):
            for key in ("rank", "prompt_tokens", "cached_tokens"):
                if x[key] != y[key]:
                    raise ValueError(f"Requests do not align on {key}")
            same += x["first_token_id"] == y["first_token_id"]
            count += 1
    if not count or count != native["completed_requests"]:
        raise ValueError("Incomplete matched request records")
    key = "new_tokens_per_s_per_npu"
    metric = "client_one_token_latency_p50_ms"
    return {
        "baseline_new_tokens_per_s_per_npu": native[key],
        "candidate_new_tokens_per_s_per_npu": candidate[key],
        "throughput_change_percent": (candidate[key] / native[key] - 1) * 100,
        "baseline_client_p50_ms": native[metric],
        "candidate_client_p50_ms": candidate[metric],
        "first_token_agreement": {"same": same, "requests": count},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("deepgemm", type=Path)
    parser.add_argument("--native-repeat", type=Path)
    args = parser.parse_args()
    native = json.loads(args.native.read_bytes())
    result = compare(native, json.loads(args.deepgemm.read_bytes()))
    if args.native_repeat:
        result["native_repeat"] = compare(
            native, json.loads(args.native_repeat.read_bytes()), provider="cann"
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
