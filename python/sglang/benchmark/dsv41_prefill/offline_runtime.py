"""Scheduler process lifecycle and per-step measurement for offline Prefill."""

import json
import multiprocessing as mp
import os
import signal
import tempfile
import time
from time import perf_counter_ns

from bind_cpu import start_rank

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


def write(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2))
    temp.replace(path)


def measured_step(scheduler):
    start = perf_counter_ns()
    scheduler.increment_scheduler_iterations()
    plan = scheduler.get_next_batch_to_run(
        running_batch=scheduler.running_batch,
        last_batch=scheduler.last_batch,
    )
    scheduler.running_batch = plan.running_batch
    batch = scheduler.cur_batch_for_debug = plan.batch_to_run
    if (
        batch is None
        or not batch.forward_mode.is_extend()
        or batch.forward_mode.is_mixed()
    ):
        raise RuntimeError(
            f"Expected pure prefill, got {getattr(batch, 'forward_mode', None)}"
        )
    inputs = [
        dict(
            rid=req.rid,
            input_tokens=len(req.origin_input_ids),
            prefix=prefix,
            new=extend,
        )
        for req, prefix, extend in zip(
            batch.reqs, batch.prefix_lens, batch.extend_lens, strict=True
        )
    ]
    result = scheduler.run_batch(batch)
    scheduler.process_batch_result(batch, result)
    scheduler.last_batch = batch
    scheduler.device_module.synchronize()
    end = perf_counter_ns()
    finished = [
        dict(
            rid=req.rid,
            tokens=len(req.output_ids),
            first=int(req.output_ids[0]),
            verify=req.spec_verify_ct,
            reason=req.finished_reason.to_json()["type"],
            reported_cached=req.cached_tokens,
        )
        for req in batch.reqs
        if req.finished()
    ]
    stats = batch.prefill_stats
    return dict(
        start_ns=start,
        end_ns=end,
        scheduled=inputs,
        finished=finished,
        new=stats.log_input_tokens,
        hit=stats.log_hit_tokens,
        replay=stats.log_replay_tokens,
    )


def run(cfg, out, timeout, *, world_size, worker):
    from sglang.srt.entrypoints.engine import _set_envs_and_config
    from sglang.srt.server_args import PortArgs
    from sglang.srt.utils.network import get_free_port_below_ephemeral

    _set_envs_and_config(cfg)
    # The native child reports failures via SIGQUIT; wait for its exit status
    # and clean up only the processes started by this benchmark.
    signal.signal(signal.SIGQUIT, lambda *_: None)
    ctx = mp.get_context("spawn")
    with tempfile.TemporaryDirectory(prefix="sgl-p8-step-") as tmp:
        ports = PortArgs(
            tokenizer_ipc_name=f"ipc://{tmp}/tokenizer",
            scheduler_input_ipc_name=f"ipc://{tmp}/scheduler",
            detokenizer_ipc_name=f"ipc://{tmp}/detokenizer",
            nccl_port=get_free_port_below_ephemeral(),
            metrics_ipc_name=f"ipc://{tmp}/metrics",
            tokenizer_worker_ipc_name=None,
            decoupled_spec_ipc_config=None,
        )
        children, readers = [], []
        try:
            for rank in range(world_size):
                reader, writer = ctx.Pipe(duplex=False)
                child = ctx.Process(target=worker, args=(cfg, ports, rank, writer, out))
                start_rank(child, rank) if os.environ[
                    "BENCH_AFFINITY"
                ] == "local12" else child.start()
                writer.close()
                readers.append(reader)
                children.append(child)
            deadline = time.monotonic() + timeout
            while any(child.is_alive() for child in children):
                for rank, child in enumerate(children):
                    if child.exitcode not in (None, 0):
                        raise RuntimeError(f"Rank {rank} worker exit {child.exitcode}")
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Offline benchmark exceeded {timeout}s")
                time.sleep(1)
            bad = [(i, p.exitcode) for i, p in enumerate(children) if p.exitcode != 0]
            if bad:
                raise RuntimeError(f"Offline worker exits: {bad}")
        finally:
            for child in children:
                if child.is_alive():
                    child.terminate()
            for child in children:
                child.join(timeout=5)
                if child.is_alive():
                    child.kill()
                    child.join()
            for reader in readers:
                reader.close()
