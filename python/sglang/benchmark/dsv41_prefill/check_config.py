"""Resolve server arguments for the pinned Prefill provider without a worker."""

import json
import sys

from sglang.srt.hardware_backend.npu.moe.config import AscendOpsConfig
from sglang.srt.plugins import load_plugins
from sglang.srt.server_args import prepare_server_args


def main():
    mode, *argv = sys.argv[1:]
    load_plugins()
    args = prepare_server_args(argv)
    args.resolve_once()
    effective = args.resolved_dict()
    config = AscendOpsConfig.from_json_str(effective["moe_ascend_ops_config"])
    expected = ("fused_op", "deepgemm") if mode == "deepgemm" else ("allgather", "cann")
    if (config.prefill, config.fused_op_provider) != expected:
        raise ValueError(f"Unexpected resolved Prefill provider: {config}")
    if effective["chunked_prefill_size"] != 4096:
        raise ValueError("Expected a resolved Prefill budget of 4096 tokens per rank")
    if type(effective["random_seed"]) is not int:
        raise ValueError("Expected an explicit engine random seed")
    keys = (
        "disaggregation_mode",
        "disaggregation_transfer_backend",
        "tp_size",
        "attn_dp_size",
        "ep_size",
        "chunked_prefill_size",
        "random_seed",
        "context_length",
        "model_path",
        "enable_eplb",
    )
    print(
        json.dumps(
            {
                **{key: effective[key] for key in keys},
                "prefill": config.prefill,
                "provider": config.fused_op_provider,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
