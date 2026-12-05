"""Row tiling for eager NPU prefill. The estimate excludes resident tensors
and opaque vendor workspace. A single row is the minimum unit of work.
"""

from dataclasses import replace

import torch


def prefill_workspace_bytes() -> int:
    from sglang.srt.environ import envs

    mib = envs.SGLANG_NPU_PREFILL_WORKSPACE_MB.get()
    if mib < 0:
        raise ValueError("SGLANG_NPU_PREFILL_WORKSPACE_MB must be nonnegative")
    return mib * 1024**2


def tiled_wo_a(o, weight, budget):
    # Allow for a packed input and a tile output in the contraction.
    row_bytes = o.shape[1] * (o.shape[2] + weight.shape[1]) * o.element_size()
    tile = max(1, budget // row_bytes)
    if o.shape[0] <= tile:
        return torch.einsum("tgd,grd->tgr", o, weight)
    out = o.new_empty((o.shape[0], o.shape[1], weight.shape[1]))
    for start in range(0, o.shape[0], tile):
        rows = slice(start, start + tile)
        out[rows].copy_(torch.einsum("tgd,grd->tgr", o[rows], weight))
    return out


def run_tiled_experts(dispatch, quant_info, run_local, intermediate, budget):
    """Run the existing local regroup/FFN/unpermute on tiles of the wire rows.

    AllGather expands each input to at most top-k routed rows. AllToAllV
    has already expanded them. Its local counts are source-major, expert-minor.
    """
    from sglang.srt.layers.moe.token_dispatcher.ascend_ops import AscendOpsCombineInput

    x = dispatch.hidden_states
    gathered = dispatch.exec_mode == "allgather"
    routes = dispatch.topk_ids.shape[1] if gathered else 1
    # Per routed row: BF16 input and down projection, gated BF16 up/gate and
    # activated intermediate. Scales, maps and CANN-internal scratch are extra.
    row_bytes = routes * 2 * (2 * x.shape[1] + 3 * intermediate)
    tile = max(1, budget // row_bytes)
    if x.shape[0] <= tile:
        return run_local(dispatch, quant_info)

    if not gathered:
        counts = dispatch.recv_counts
        ends = counts.reshape(-1).cumsum(0).view_as(counts)
        starts = ends - counts

    output = None
    for start in range(0, x.shape[0], tile):
        stop = min(start + tile, x.shape[0])
        rows = slice(start, stop)
        # Local permutations attach scratch to the forward state. Each tile
        # owns that scratch; the outer combine needs only the original state.
        part = dispatch._replace(
            hidden_states=x[rows],
            hidden_states_scale=(
                None
                if dispatch.hidden_states_scale is None
                else dispatch.hidden_states_scale[rows]
            ),
            forward_state=replace(dispatch.forward_state),
        )
        if gathered:
            part = part._replace(
                topk_ids=dispatch.topk_ids[rows],
                topk_weights=dispatch.topk_weights[rows],
            )
        else:
            part = part._replace(
                recv_counts=ends.clamp(start, stop) - starts.clamp(start, stop)
            )
        result = run_local(part, quant_info)
        if output is None:
            output = result.hidden_states.new_empty(
                (x.shape[0], *result.hidden_states.shape[1:])
            )
        output[rows].copy_(result.hidden_states)
        # Release this tile's output and permutation maps before the next FFN.
        del result, part

    return AscendOpsCombineInput(output, dispatch.forward_state)
