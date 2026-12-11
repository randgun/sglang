"""Prepare and select the DeepGEMM POD Decode Combine workspaces."""

import logging
from collections import Counter
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import torch
import torch.distributed as dist

from sglang.srt.layers.dp_attention import get_uniform_dp_token_rows

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_mode import ForwardMode

PodBackend = Literal["v0", "v5"]
logger = logging.getLogger(__name__)


class DecodePodRoute(NamedTuple):
    buffer: Any
    backend: PodBackend
    log_launch: bool


_HOST_RANKS = 8
_LL_MAX_ROWS = 4096
# DeepGEMM's registered physical expert limit includes redundant slots.
_MAX_PHYSICAL_EXPERTS = 1024


def select_decode_pod_route(
    routes: dict[int, DecodePodRoute],
    rows: int,
    forward_mode: "ForwardMode",
    ep_size: int,
    *,
    staged_route: DecodePodRoute | None = None,
) -> DecodePodRoute | None:
    route = routes.get(rows)
    if route is None or not (
        forward_mode.is_decode_or_idle() or forward_mode.is_target_verify()
    ):
        return None
    # A Decode graph publishes the padded bucket on every rank. Eager steps
    # with unequal or unavailable EP-aligned counts all use the MTE buffer.
    if route is staged_route or get_uniform_dp_token_rows(ep_size) == rows:
        return route
    return None


def _parse_routes(routes: object, name: str) -> dict[int, PodBackend]:
    if not isinstance(routes, dict):
        raise ValueError(f"DeepGEMM POD {name} must map row counts to v0 or v5")
    result = {}
    for key, backend in routes.items():
        try:
            rows = int(key)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid DeepGEMM POD {name} row count {key!r}") from exc
        if str(rows) != key or not 1 <= rows <= _LL_MAX_ROWS:
            raise ValueError(f"Invalid DeepGEMM POD {name} row count {key!r}")
        if backend not in ("v0", "v5"):
            raise ValueError(f"Invalid DeepGEMM POD {name} backend for {rows} rows")
        result[rows] = backend
    return result


def _check_topology_mapping(mapping: object, ep_size: int, name: str) -> None:
    num_hosts = ep_size // _HOST_RANKS
    if (
        not isinstance(mapping, list)
        or len(mapping) != ep_size
        or any(type(item) is not int or not 0 <= item < 2**32 for item in mapping)
        or sorted(Counter(mapping).values()) != [_HOST_RANKS] * num_hosts
    ):
        raise ValueError(
            f"DeepGEMM POD {name} requires {num_hosts} groups of {_HOST_RANKS} EP ranks"
        )


def _pod_supported_on_all_ranks(group, device):
    from sglang.srt.hardware_backend.npu.moe.deepgemm_prefill import (
        get_deepgemm_ascend,
        get_deepgemm_mte_num_ai_cores,
    )

    # Every rank must make the same decision before allocating an URMA workspace.
    provider = get_deepgemm_ascend()
    override = get_deepgemm_mte_num_ai_cores()
    local_supported = provider.get_num_sms() >= 32 and override in (None, 32)
    supported = torch.tensor(int(local_supported), device=device, dtype=torch.int32)
    dist.all_reduce(supported, op=dist.ReduceOp.MIN, group=group)
    return bool(supported.item())


def prepare_decode_pod(model, device, topology):
    """Allocate in model order, before graph warmup or the first writer."""
    from sglang.srt.hardware_backend.npu.moe.mega_moe import (
        prepare_deepgemm_pod_workspace,
    )
    from sglang.srt.layers.moe.token_dispatcher.ascend_ops import AscendOpsDispatcher
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    ep_size = parallel.moe_ep_group.world_size
    if ep_size not in (32, 64):
        return
    if not isinstance(topology, dict):
        raise ValueError(
            "DeepGEMM POD topology must contain rank_hosts and union_port_ids"
        )
    route_key = f"ep{ep_size}_routes"
    explicit_routes = (
        _parse_routes(topology[route_key], route_key) if route_key in topology else None
    )
    if explicit_routes == {} or (ep_size == 32 and explicit_routes is None):
        return

    rank_hosts = topology.get("rank_hosts")
    union_port_ids = topology.get("union_port_ids")
    _check_topology_mapping(rank_hosts, ep_size, "rank_hosts")
    if explicit_routes is None or "v5" in explicit_routes.values():
        _check_topology_mapping(union_port_ids, ep_size, "union_port_ids")
        if any(
            len(set(union_port_ids[i : i + _HOST_RANKS])) != 1
            for i in range(0, ep_size, _HOST_RANKS)
        ):
            raise ValueError(
                "DeepGEMM POD V5 requires contiguous groups of eight Union ranks"
            )

    prepared = {}
    pod_by_group = {}
    for moe in model.modules():
        if not getattr(moe, "_fuse_ascend_shared_expert", False):
            continue
        experts = moe.experts
        dispatcher = experts.dispatcher
        if (
            not isinstance(dispatcher, AscendOpsDispatcher)
            or dispatcher.moe_ascend_ops_config.fused_op_provider != "deepgemm"
            or dispatcher.moe_ascend_ops_config.decode != "fused_op"
            or parallel.attn_dp_size != ep_size
            or dispatcher.ep_size != ep_size
            or parallel.attn_tp_size != 1
            or parallel.attn_cp_size != 1
            or parallel.attn_dp_rank != dispatcher.ep_rank
        ):
            continue

        config = experts.moe_runner_config
        group = dispatcher._fused_group
        geometry = (
            config.num_experts,
            config.top_k,
            config.hidden_size,
            config.intermediate_size_per_partition,
        )
        capacity = dispatcher._fused_buffer_capacity
        decode_capacity = dispatcher._fused_decode_capacity
        logical_experts = moe.config.n_routed_experts
        key = (group, logical_experts, geometry, capacity, decode_capacity)
        if key not in prepared:
            policies = _routes_for_layer(
                ep_size,
                logical_experts,
                config,
                explicit_routes,
                min(capacity, decode_capacity, _LL_MAX_ROWS),
            )
            if policies:
                if group not in pod_by_group:
                    pod_by_group[group] = _pod_supported_on_all_ranks(group, device)
                if not pod_by_group[group]:
                    policies = {}
                    if dispatcher.ep_rank == 0:
                        logger.info(
                            "DeepGEMM Decode EP%d using MTE: POD/URMA requires "
                            "32 active AICs on every rank and no smaller core override",
                            ep_size,
                        )
            prepared[key] = (
                prepare_deepgemm_pod_workspace(
                    group,
                    device,
                    config,
                    capacity,
                    policies,
                    rank_hosts,
                    union_port_ids,
                )
                if policies
                else (None, {})
            )
            if dispatcher.ep_rank == 0:
                logger.info(
                    "DeepGEMM POD Decode EP%d logical_experts=%d physical_experts=%d buckets=%s%s",
                    ep_size,
                    logical_experts,
                    config.num_experts,
                    policies,
                    " (MTE only)" if not policies else "",
                )
        base, routes = prepared[key]
        if routes:
            dispatcher._mega_moe_symm_buffer = base
            dispatcher._deepgemm_pod_routes = routes


def _routes_for_layer(ep_size, logical_experts, config, explicit_routes, max_rows):
    physical_experts = config.num_experts
    if (
        logical_experts != 384
        or (config.top_k, config.hidden_size, config.intermediate_size_per_partition)
        != (6, 5120, 2304)
        or not logical_experts <= physical_experts <= _MAX_PHYSICAL_EXPERTS
        or physical_experts % ep_size
    ):
        return {}
    if explicit_routes is not None:
        return {
            rows: backend
            for rows, backend in explicit_routes.items()
            if rows <= max_rows
        }
    # The upstream EP64 policy is measured for 384 physical slots. A layout
    # with replicas can opt in by supplying its own measured bucket map.
    return (
        _ep64_routes(config, max_rows)
        if ep_size == 64 and physical_experts == 384
        else {}
    )


def _ep64_routes(config, max_rows):
    try:
        from deep_gemm.mega.pod_union_policy import select_pod_union_flash_policy
    except ImportError as exc:
        raise RuntimeError(
            "DeepGEMM POD Decode requires the DeepGEMM-Ascend build "
            "documented in 3rdparty/ascend/deepgemm/README.md"
        ) from exc

    routes = {}
    for rows in (32, 64, 128, 256, 512, 1024):
        if rows > max_rows:
            continue
        policy = select_pod_union_flash_policy(
            rows,
            ep=64,
            local_ranks=_HOST_RANKS,
            hidden=config.hidden_size,
            intermediate_hidden=config.intermediate_size_per_partition,
            experts=config.num_experts,
            topk=config.top_k,
            shared=1,
            low_latency=True,
        )
        if policy.combine_urma:
            routes[rows] = policy.backend
    return routes
