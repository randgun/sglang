"""Measure the standard one-token HTTP path of a fixed SGLang Prefill worker."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
from threading import Barrier
from time import perf_counter
from urllib.request import Request, urlopen

RANKS = 8
TOKEN_LOW = 1000
TOKEN_HIGH = 50000


def request_json(url, timeout, body=None):
    payload = None if body is None else json.dumps(body, separators=(",", ":")).encode()
    request = Request(url, payload, {"Content-Type": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


def check_server(info, provider):
    config = info["moe_ascend_ops_config"]
    if isinstance(config, str):
        config = json.loads(config)
    expected_mode = "fused_op" if provider == "deepgemm" else "allgather"
    if (config["prefill"], config.get("fused_op_provider", "cann")) != (
        expected_mode,
        provider,
    ):
        raise ValueError(
            f"The requested provider does not match /server_info: {config}"
        )
    expected = {
        "disaggregation_mode": "prefill",
        "tp_size": RANKS,
        "attn_dp_size": RANKS,
        "ep_size": RANKS,
        "moe_a2a_backend": "ascend_ops",
        "speculative_algorithm": None,
        "ep_dispatch_algorithm": "static",
        "ep_num_redundant_experts": 32,
        "disable_overlap_schedule": True,
        "disable_radix_cache": False,
        "page_size": 128,
        "chunked_prefill_size": 4096,
    }
    for field, value in expected.items():
        if info.get(field) != value:
            raise ValueError(f"Expected {field}={value!r}, got {info.get(field)!r}")
    if type(info.get("random_seed")) is not int:
        raise ValueError("Expected the engine's resolved random seed in /server_info")
    settings = (
        "attention_backend",
        "random_seed",
        "context_length",
        "max_prefill_tokens",
        "max_total_tokens",
        "mem_fraction_static",
        "init_expert_location",
        "kv_cache_dtype",
    )
    return {
        **expected,
        **{field: info.get(field) for field in settings},
        "model": Path(info["model_path"]).name,
        "prefill": expected_mode,
        "provider": provider,
    }


def percentile(values, fraction):
    ordered = sorted(values)
    offset = (len(ordered) - 1) * fraction
    lower = int(offset)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (offset - lower)


def run(args):
    server = check_server(
        request_json(args.url + "/server_info", args.timeout), args.provider
    )
    prefixes = [
        random.Random(f"{args.seed}:{rank}").choices(
            range(TOKEN_LOW, TOKEN_HIGH), k=args.prefix_tokens
        )
        for rank in range(RANKS)
    ]

    def run_burst(pool, group, prime=False):
        start_gate = Barrier(RANKS)

        def on_rank(rank):
            rng = random.Random(f"{args.seed}:{rank}:{group}")
            requested_cache = 0 if prime else args.prefix_tokens
            marker = TOKEN_HIGH + 1 + group
            suffix = [marker]
            if not prime:
                suffix += rng.choices(
                    range(TOKEN_LOW, TOKEN_HIGH), k=args.new_tokens - 1
                )
            ids = prefixes[rank] + suffix
            body = {
                "input_ids": ids,
                "routed_dp_rank": rank,
                "stream": False,
                "sampling_params": {
                    "max_new_tokens": 1,
                    "temperature": 0,
                    "ignore_eos": True,
                },
            }
            start_gate.wait(timeout=args.timeout)
            start = perf_counter()
            answer = request_json(args.url + "/generate", args.timeout, body)
            end = perf_counter()
            meta = answer["meta_info"]
            expected = (len(ids), requested_cache, 1)
            actual = (
                meta["prompt_tokens"],
                meta["cached_tokens"],
                meta["completion_tokens"],
            )
            if actual != expected or len(answer["output_ids"]) != 1:
                raise ValueError(
                    f"DP{rank} burst {group}: expected {expected}, got {actual}"
                )
            return {
                "rank": rank,
                "start": start,
                "end": end,
                "prompt_tokens": actual[0],
                "cached_tokens": actual[1],
                "first_token_id": answer["output_ids"][0],
            }

        rows = list(pool.map(on_rank, range(RANKS)))
        wall = max(row["end"] for row in rows) - min(row["start"] for row in rows)
        return {
            "wall_s": wall,
            "rows": [
                {**row, "latency_ms": 1000 * (row["end"] - row["start"])}
                for row in rows
            ],
        }

    with ThreadPoolExecutor(max_workers=RANKS) as pool:
        run_burst(pool, 0, prime=True)
        for step in range(1, args.warmup + 1):
            run_burst(pool, step)
        windows = [
            run_burst(pool, step)
            for step in range(args.warmup + 1, args.warmup + args.steps + 1)
        ]

    requests = [row for burst in windows for row in burst["rows"]]
    new = sum(row["prompt_tokens"] - row["cached_tokens"] for row in requests)
    wall = sum(window["wall_s"] for window in windows)
    return {
        "measurement": "direct_prefill_http_one_token",
        "server": server,
        "seed": args.seed,
        "prefix_tokens": args.prefix_tokens,
        "new_tokens_per_request": args.new_tokens,
        "warmup": args.warmup,
        "measured_bursts": args.steps,
        "completed_requests": len(requests),
        "new_tokens": new,
        "eight_request_burst_wall_seconds_sum": wall,
        "new_tokens_per_s_per_npu": new / (RANKS * wall),
        "client_one_token_latency_p50_ms": percentile(
            [row["latency_ms"] for row in requests], 0.5
        ),
        "client_one_token_latency_p99_ms": percentile(
            [row["latency_ms"] for row in requests], 0.99
        ),
        "bursts": windows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:30197")
    parser.add_argument("--provider", required=True, choices=("cann", "deepgemm"))
    parser.add_argument("--prefix-tokens", type=int, default=126976)
    parser.add_argument("--new-tokens", type=int, default=4096)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=913)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.url = args.url.rstrip("/")
    if min(args.prefix_tokens, args.new_tokens, args.steps) < 1 or args.warmup < 0:
        parser.error("Positive lengths and steps, and nonnegative warmup, are required")
    if args.prefix_tokens % 128 or args.timeout <= 0:
        parser.error(
            "Prefix length must be aligned to 128 tokens and timeout must be positive"
        )
    if args.out.exists():
        parser.error("Choose a fresh result file")
    result = run(args)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps({k: v for k, v in result.items() if k != "bursts"}, indent=2))


if __name__ == "__main__":
    main()
