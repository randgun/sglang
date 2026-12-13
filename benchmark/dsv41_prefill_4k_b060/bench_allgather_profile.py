"""DeepInfer-style 128K/4K steady-state prefill on one SGLang Ascend P8 node."""

import argparse
import concurrent.futures as futures
import datetime as dt
import itertools
import json
import os
import random
import re
import secrets
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


DP, CONTEXT, SUFFIX = 8, 131072, 4096
PREFIX = CONTEXT - SUFFIX
WINDOW, WARM = 10, 5
RANKS = range(DP)
FORCED_ENV = {
    "SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS": "1",
    "SGLANG_SIMULATE_UNIFORM_EXPERTS": "0",
    "SGLANG_LOG_FORWARD_ITERS": "1",
    "SGLANG_LOG_MS": "1",
    "PYTHONUNBUFFERED": "1",
}
# Baseline from the V4.1-Flash 950DT launcher. Site overrides take precedence.
ASCEND_DEFAULTS = {
    "ASCEND_RT_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7",
    "HCCL_BUFFSIZE": "400",
    "DEEPEP_HCCL_BUFFSIZE": "1800",
    "HCCL_OP_EXPANSION_MODE": "AIV",
    "ASCEND_USE_FIA": "1",
    "DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ": "1",
    "DEEPEP_NORMAL_LONG_SEQ_ROUND": "16",
    "DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS": "2048",
    "SGLANG_DSV4_FP4_EXPERTS": "True",
    "SGLANG_OPT_FUSE_WQA_WKV": "0",
    "SGLANG_OPT_USE_FUSED_HASH_TOPK": "False",
    "SGLANG_OPT_BF16_FP32_GEMM_ALGO": "torch",
    "SGLANG_OPT_FP8_WO_A_GEMM": "False",
    "SGLANG_OPT_USE_TILELANG_MHC_PRE": "False",
    "SGLANG_OPT_DEEPGEMM_HC_PRENORM": "False",
    "SGLANG_OPT_USE_TILELANG_MHC_POST": "False",
    "SGLANG_OPT_USE_HC_TRITON": "0",
    "SGLANG_OPT_USE_HC_TILELANG": "0",
    "SGLANG_COMPRESSOR_PREFILL_USE_TRITON": "1",
    "SGLANG_COMPRESSOR_DECODE_USE_TRITON": "1",
}
PREFILL = re.compile(
    r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d{3}) [^\]]*?\bDP(\d+)\b[^\]]*\]"
    r" Prefill batch \[(\d+)\], #new-seq: \d+, #new-token: (\d+),"
    r" [^\r\n]*?#queue-req: (\d+)(?:,|$)"
)
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--chunk",
        type=int,
        choices=(2048, 4096, 8192, 16384, 32768),
        default=4096,
        help="prefill budget per attention DP rank",
    )
    parser.add_argument("--port", type=int, default=30197)
    parser.add_argument(
        "--profile-backend", choices=("deepep", "ascend_ops"), default="ascend_ops"
    )
    parser.add_argument(
        "--ascend-prefill-mode",
        choices=("fused_op", "alltoallv", "allgather"),
        default="fused_op",
    )
    parser.add_argument(
        "--replay",
        choices=("on", "off", "auto"),
        default="auto",
        help="use the installed build's default; on needs NPU DP bounded-replay support",
    )
    parser.add_argument("--out", type=Path)
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--plan",
        action="store_true",
        help="print workload and command without SGLang/NPU",
    )
    action.add_argument(
        "--check",
        action="store_true",
        help="resolve and validate native SGLang args without starting workers",
    )
    return parser.parse_args()


def make_plan(a):
    n = max(64, (31 * a.chunk + SUFFIX - 1) // SUFFIX)
    cmd = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        a.model,
        "--device",
        "npu",
        "--host",
        "127.0.0.1",
        "--port",
        str(a.port),
        "--tp-size",
        "8",
        "--ep-size",
        "8",
        "--attn-dp-size",
        "8",
        "--enable-dp-lm-head",
        "--context-length",
        "135168",
        "--max-total-tokens",
        "393216",
        "--page-size",
        "128",
        "--max-prefill-tokens",
        "131072",
        "--chunked-prefill-size",
        str(DP * a.chunk),
        "--max-running-requests",
        "128",
        "--mem-fraction-static",
        "0.90",
        "--attention-backend",
        "dsv4",
        "--trust-remote-code",
        "--language-model-only",
        "--json-model-override-args",
        '{"architectures":["DeepseekV4ForCausalLM"]}',
        "--moe-a2a-backend",
        "ascend_ops",
        "--moe-ascend-ops-config",
        json.dumps({"prefill": a.ascend_prefill_mode, "decode": "low_latency"}),
        "--ep-num-redundant-experts",
        "32",
        "--init-expert-location",
        "trivial",
        "--ep-dispatch-algorithm",
        "static",
        "--swa-prefix-tails",
        "32",
        "--enable-cache-report",
        "--skip-server-warmup",
        "--disable-prefill-cuda-graph",
        "--disable-decode-cuda-graph",
        "--decode-log-interval",
        "1",
        "--log-level",
        "info",
    ]
    if a.replay == "on":
        cmd.append("--enable-decoder-swa-bounded-replay")
    elif a.replay == "off":
        cmd.append("--no-enable-decoder-swa-bounded-replay")
    if a.profile_backend == "deepep":
        start = cmd.index("--moe-a2a-backend")
        cmd[start : start + 8] = [
            "--moe-a2a-backend",
            "deepep",
            "--deepep-mode",
            "auto",
        ]
    env = {k: os.environ.get(k, v) for k, v in ASCEND_DEFAULTS.items()}
    return dict(
        command=cmd,
        env={**env, **FORCED_ENV},
        requests_per_rank=n,
        prefix_tokens=PREFIX,
        new_tokens_per_request=SUFFIX,
        chunk_per_rank=a.chunk,
        prefill_cards=DP,
        decode_cards=0,
        draft_tokens=None,
        verify_width=None,
        configured_acceptance=None,
        engine="standalone, one output token",
        requested_routing="round-robin, static expert placement",
        reference="deepseek-ai/DeepInfer@700814822b63fd04b73146b7deb346380cd90351",
    )


def call(url, data=None, timeout=900):
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    with HTTP.open(req, timeout=timeout) as res:
        return json.load(res)


def check_server(info, a):
    if "speculative_algorithm" not in info:
        raise ValueError("Missing speculative mode in resolved runtime config")
    expected = dict(
        disaggregation_mode="null",
        tp_size=8,
        attn_dp_size=8,
        ep_size=8,
        attn_cp_size=1,
        speculative_algorithm=None,
        chunked_prefill_size=a.chunk,
        page_size=128,
        decode_log_interval=1,
        ep_num_redundant_experts=32,
        moe_a2a_backend=a.profile_backend,
    )
    if a.replay != "auto":
        expected["enable_decoder_swa_bounded_replay"] = a.replay == "on"
    for key, val in expected.items():
        if info.get(key) != val:
            raise ValueError(f"Runtime {key}={info.get(key)!r}, expected {val!r}")
    moe_config = info.get("moe_ascend_ops_config")
    if isinstance(moe_config, str):
        moe_config = json.loads(moe_config)
    if a.profile_backend == "ascend_ops" and (
        not isinstance(moe_config, dict)
        or moe_config.get("prefill") != a.ascend_prefill_mode
    ):
        raise ValueError(f"Runtime AscendOps Prefill config mismatch: {moe_config!r}")
    return {
        key: info.get(key)
        for key in (
            *expected,
            "enable_decoder_swa_bounded_replay",
            "moe_ascend_ops_config",
            "ep_dispatch_algorithm",
            "model_path",
            "version",
        )
    }


def prefix_bytes(rank, seed):
    # A shared, page-aligned private prefix per DP rank. Encode once for all requests.
    rng = random.Random(seed + rank)
    ids = rng.choices(range(1000, 50000), k=PREFIX)
    return (json.dumps(ids, separators=(",", ":"))[:-1] + ",").encode()


def payload(prefix, rank, index, seed, run_id):
    # The prime's last partial page is private; its last complete page ends at PREFIX.
    if index < 0:
        tail = [50000]
    else:
        rng = random.Random((seed + 1) * 100000 + rank * 1000 + index)
        tail = [50001 + index] + rng.choices(range(1000, 50000), k=SUFFIX - 1)
    fields = dict(
        rid=f"{run_id}-{rank}-{index}",
        routed_dp_rank=rank,
        sampling_params=dict(max_new_tokens=1, temperature=0, ignore_eos=True),
    )
    head = json.dumps(fields)[:-1].encode() + b',"input_ids":'
    return head + prefix + json.dumps(tail, separators=(",", ":")).encode()[1:] + b"}"


def check_reply(meta, rank, index):
    finish = meta.get("finish_reason") or {}
    if finish.get("type") not in ("length", "stop"):
        raise RuntimeError(f"Unsuccessful request: {meta.get('id')} {finish}")
    expected = PREFIX + 1 if index < 0 else CONTEXT
    if meta.get("prompt_tokens") != expected or meta.get("dp_rank") != rank:
        raise ValueError(
            f"Rank/length mismatch: {meta.get('dp_rank')}, {meta.get('prompt_tokens')}"
        )
    if meta.get("completion_tokens") != 1 or meta.get("spec_verify_ct", 0) != 0:
        raise ValueError(
            f"Expected first token only and zero verify steps: rank {rank}, request {index}"
        )
    if index >= 0 and meta.get("cached_tokens") != PREFIX:
        raise ValueError(
            f"rank {rank} request {index}: cached={meta.get('cached_tokens')}, expected {PREFIX}"
        )


def workload(a, plan, logfile, out):
    # Keep a backlog on every rank and keep client timing distinct from scheduler timing.
    seed = 20261202
    run_id = secrets.token_hex(6)
    prefixes = [prefix_bytes(rank, seed) for rank in RANKS]
    url = f"http://127.0.0.1:{a.port}/generate"

    def send(rank, index):
        data = payload(prefixes[rank], rank, index, seed, run_id)
        start = time.perf_counter()
        try:
            reply = call(url, data)
        except urllib.error.HTTPError as exc:
            raise RuntimeError(
                f"rank {rank} request {index}: HTTP {exc.code}, {exc.read(500)!r}"
            ) from exc
        elapsed = time.perf_counter() - start
        meta = reply["meta_info"]
        check_reply(meta, rank, index)
        return dict(
            rank=rank, index=index, cached=meta["cached_tokens"], elapsed_s=elapsed
        )

    with futures.ThreadPoolExecutor(max_workers=DP * 12) as pool:
        for task in [pool.submit(send, r, -1) for r in RANKS]:
            task.result()
        probes = [pool.submit(send, r, plan["requests_per_rank"]) for r in RANKS]
        write_json(out / "cache_probes.json", [probe.result() for probe in probes])
        offset = logfile.stat().st_size
        start = time.perf_counter()
        tasks = [
            pool.submit(send, r, i)
            for i in range(plan["requests_per_rank"])
            for r in RANKS
        ]
        rows = []
        with (out / "requests.jsonl").open("x") as stream:
            try:
                for task in futures.as_completed(tasks):
                    row = task.result()
                    rows.append(row)
                    print(json.dumps(row), file=stream)
            finally:
                for task in tasks:
                    task.cancel()
        wall = time.perf_counter() - start
    with logfile.open("rb") as log:
        log.seek(offset)
        window = measure_window(
            log.read().decode(errors="replace").splitlines(), a.chunk
        )
    return dict(
        **window,
        requests=len(rows),
        failures=0,
        cached_per_request=PREFIX,
        client_wall_s=wall,
        client_e2e_mean_ms=statistics.mean(r["elapsed_s"] for r in rows) * 1000,
        client_new_tok_s_per_card=len(rows) * SUFFIX / (DP * wall),
        verify_steps=0,
        actual_draft_acceptance=None,
        actual_accept_length=None,
    )


def measure_window(lines, chunk):
    # DeepInfer publishes DP0. Count new tokens between 11 consecutive completed
    # full chunks, after skipping 5 warmup steps. The overlap scheduler can
    # report the last batch while draining with a short interval, even when
    # that batch is full. Require queued work at both ends of every interval.
    by_rank = {rank: [] for rank in RANKS}
    for line in lines:
        if "Decode batch" in line:
            raise ValueError("Decode batch in pure-P measurement")
        m = PREFILL.search(line)
        if m:
            by_rank[int(m[2])].append(
                (int(m[3]), dt.datetime.fromisoformat(m[1]), int(m[4]), int(m[5]))
            )
    records = by_rank[0]
    valid = []
    for i in range(WARM, len(records) - WINDOW):
        sample = records[i : i + WINDOW + 1]
        if all(row[2] == chunk and row[3] > 0 for row in sample) and all(
            b[0] == a[0] + 1 and b[1] > a[1] for a, b in itertools.pairwise(sample)
        ):
            valid = sample
    if not valid:
        raise ValueError(
            f"No 10 consecutive full steady DP0 intervals with queued work after warmup; "
            f"{len(records)} DP0 batches, observed new-token counts {sorted({r[2] for r in records})}"
        )
    seconds = (valid[-1][1] - valid[0][1]).total_seconds()
    tokens = sum(row[2] for row in valid[1:])
    first, last = valid[0][0], valid[-1][0]
    same_steps = {
        rank: [row for row in rows if first < row[0] <= last]
        for rank, rows in by_rank.items()
    }
    # Only publish the eight-card average if all ranks expose every matching forward.
    complete = all(
        [row[0] for row in rows] == list(range(first + 1, last + 1))
        for rows in same_steps.values()
    )
    all_tokens = sum(row[2] for rows in same_steps.values() for row in rows)
    return dict(
        rank=0,
        first_forward=valid[0][0],
        last_forward=valid[-1][0],
        prefill_window_steps=WINDOW,
        prefill_window_tokens=tokens,
        prefill_window_seconds=seconds,
        prefill_step_ms=seconds * 1000 / WINDOW,
        prefill_tokens_per_s_per_gpu=tokens / seconds,
        eight_rank_mean_tokens_per_s_per_card=all_tokens / (DP * seconds)
        if complete
        else None,
        rank_window_tokens={
            r: sum(row[2] for row in rows) for r, rows in same_steps.items()
        },
    )


def write_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def collect_profile(a, logfile, out):
    # Arm the native scheduler profiler with enough queued work to profile
    # only three warm, full batches. Measure throughput before this wave.
    trace_dir = (out / "mindstudio").resolve()
    trace_dir.mkdir()
    start_step = (
        max(
            int(m[3])
            for line in logfile.read_text(errors="replace").splitlines()
            if (m := PREFILL.search(line))
        )
        + 8
    )
    steps = 3
    body = dict(
        output_dir=str(trace_dir),
        start_step=start_step,
        num_steps=steps,
        activities=["CPU", "GPU"],
        with_stack=False,
        record_shapes=True,
        detailed_annotations=True,
    )
    write_json(out / "profile_request.json", body)
    url = f"http://127.0.0.1:{a.port}"
    req = urllib.request.Request(
        url + "/start_profile",
        data=json.dumps(body).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + os.environ["SGLANG_ADMIN_API_KEY"],
        },
    )
    with HTTP.open(req, timeout=120) as reply:
        print(reply.read().decode().strip(), flush=True)

    offset = logfile.stat().st_size
    seed = 20261202
    run_id = "profile-" + secrets.token_hex(6)
    prefixes = [prefix_bytes(rank, seed) for rank in RANKS]

    def send(rank, index):
        response = call(
            url + "/generate",
            payload(prefixes[rank], rank, index, seed, run_id),
            timeout=1800,
        )
        check_reply(response["meta_info"], rank, index)

    with futures.ThreadPoolExecutor(max_workers=DP * 12) as pool:
        jobs = [pool.submit(send, r, i) for i in range(640, 664) for r in RANKS]
        for job in futures.as_completed(jobs):
            job.result()

    with logfile.open("rb") as stream:
        stream.seek(offset)
        lines = stream.read().decode(errors="replace").splitlines()
    batches = {
        (int(m[2]), int(m[3])): (int(m[4]), int(m[5]))
        for line in lines
        if (m := PREFILL.search(line))
    }
    valid = all(
        batches.get((rank, step), (0, 0))[0] == a.chunk
        for rank in RANKS
        for step in range(start_step, start_step + steps)
    )
    reports = [line for line in lines if "Profiling done. Traces are saved to:" in line]
    captures = sorted(trace_dir.glob("*_ascend_pt"))
    write_json(
        out / "profile_window.json",
        dict(
            start_step=start_step,
            steps=steps,
            all_rank_full_batches=valid,
            ranks_completed=len(reports),
            capture_dirs=[p.name for p in captures],
        ),
    )
    if len(reports) != DP or len(captures) != DP or not valid:
        raise RuntimeError(
            "Profile window or rank count did not match; raw captures retained"
        )


def main():
    a = arguments()
    plan = make_plan(a)
    if a.plan:
        print(json.dumps(plan, indent=2))
        return
    if sys.platform != "linux":
        raise SystemExit("Run on a Linux Ascend host; --plan works offline.")
    if not Path(a.model, "config.json").is_file():
        raise SystemExit(f"Missing local checkpoint: {a.model}/config.json")
    if a.check:
        os.environ.update(plan["env"])
        from sglang.srt.server_args import prepare_server_args

        cfg = prepare_server_args(plan["command"][3:])
        if hasattr(cfg, "resolve_once"):
            cfg.resolve_once()
            print(json.dumps(check_server(cfg.resolved_dict(), a), indent=2))
            return
        keys = (
            "disaggregation_mode",
            "tp_size",
            "attn_dp_size",
            "ep_size",
            "attn_cp_size",
            "speculative_algorithm",
            "speculative_dspark_block_size",
            "speculative_num_draft_tokens",
            "chunked_prefill_size",
            "page_size",
            "decode_log_interval",
            "ep_num_redundant_experts",
            "enable_decoder_swa_bounded_replay",
            "moe_a2a_backend",
            "ep_dispatch_algorithm",
            "model_path",
        )
        print(
            json.dumps(
                check_server({key: getattr(cfg, key, None) for key in keys}, a),
                indent=2,
            )
        )
        return
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", a.port))
    out = (
        a.out
        or Path("results") / f"prefill-p8-{a.chunk}-{dt.datetime.now():%Y%m%d-%H%M%S}"
    )
    out.mkdir(parents=True, exist_ok=False)
    logfile = out / "server.log"
    write_json(out / "plan.json", plan)
    env = {**os.environ, **plan["env"]}
    os.environ["SGLANG_ADMIN_API_KEY"] = secrets.token_urlsafe(32)
    env["SGLANG_ADMIN_API_KEY"] = os.environ["SGLANG_ADMIN_API_KEY"]
    print(f"Starting P8. Server log: {logfile.resolve()}", flush=True)
    with logfile.open("x") as log:
        proc = subprocess.Popen(
            plan["command"],
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
    try:
        deadline = time.monotonic() + 3600
        while proc.poll() is None and time.monotonic() < deadline:
            try:
                info = call(f"http://127.0.0.1:{a.port}/server_info", timeout=15)
                break
            except urllib.error.HTTPError as exc:
                if exc.code not in (502, 503, 504):
                    raise RuntimeError(
                        f"server_info returned HTTP {exc.code}: {exc.read(500)!r}"
                    ) from exc
                time.sleep(2)
            except OSError:
                time.sleep(2)
        else:
            raise RuntimeError(
                f"Prefill server failed to start (exit={proc.poll()}); see {logfile}"
            )
        effective = check_server(info, a)
        write_json(out / "effective.json", effective)
        result = dict(
            status="ok",
            effective=effective,
            configured_acceptance=None,
            requested_routing=plan["requested_routing"],
            measured_expert_balance=None,
            **workload(a, plan, logfile, out),
        )
        write_json(out / "result.json", result)
        print(json.dumps(result, indent=2), flush=True)
        try:
            collect_profile(a, logfile, out)
        except Exception as exc:
            write_json(out / "profile_error.json", dict(error=repr(exc)))
            raise
    except BaseException as exc:
        write_json(out / "error.json", dict(status="invalid", error=repr(exc)))
        raise
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=45)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


if __name__ == "__main__":
    main()
