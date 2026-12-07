"""Device graphs (CUDA / NPU) of the temperature-sampling verify accept of static
DSpark decode steps (SGLANG_OPT_DSV41_SAMPLING_ACCEPT_GRAPH).

The static verify graph folds only the greedy accept (DsparkVerifyEpilogue). On an
all-sampled step the rest ran eagerly after the replay: the draft and target softmax,
the rejection kernel, the bonus gather, the accept-site TP broadcast, the engram
history commit, the future relay and the target-hidden KV commit. This module captures
that region once per verify-graph batch size and replays it right after the verify
graph. The same code path serves CUDA (``torch.cuda.CUDAGraph``) and Ascend NPU
(``torch.npu.NPUGraph``); the graph type, pool handle and capture context are picked
from the device type.

The region reads the verify graph's static inputs and outputs (``static_io``) and the
draft sampler's static buffers, which hold this step's values after both replays, so a
replay stages nothing. Its accept outputs land in the epilogue's static accept buffers,
like the greedy fold. Per key the first step runs eagerly (it compiles kernels and warms
allocations), the second captures, later steps replay. The uniform draws come from
torch's default generator, whose graph-safe offsets make a replay draw what the eager
accept draws at the same generator state; with block-wise rejection they come from the
worker's one RejectionNoise, whose device step counter a replay advances like an eager
call. The DSPARK_ACCEPT_SAMPLE broadcast stays in
the region (pynccl on CUDA, HCCL on NPU, inside the graph), so TP ranks agree as in the
eager path. With the
deferred draft KV store, the verify graph already joined this step's projection, so
the region stages the stores from it.

The caller routes only all-sampled steps without top-k / top-p, logit adjustments or
grammar; everything else keeps the eager accept. Under SGLANG_SIMULATE_ACC_LEN the region
draws the bonus at the simulated row from the buffers the caller stages with
begin_sim_bonus.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Hashable
from functools import partial
from typing import Optional

import msgspec
import torch

from sglang.kernels.ops.speculative.dspark.blockwise_rejection import RejectionNoise
from sglang.srt.distributed.parallel_state import graph_capture
from sglang.srt.speculative.dspark_components.dspark_draft import DraftBlockResult
from sglang.srt.speculative.dspark_components.dspark_verify import (
    AcceptOuts,
    DsparkVerifyEpilogue,
    StaticVerifyIO,
    accept_draft_tokens,
    build_accept_outs,
)
from sglang.srt.speculative.spec_tp_sync import SpecTpSync, SpecTpSyncSite

logger = logging.getLogger(__name__)


class GraphSamplingInfo(msgspec.Struct, frozen=True):
    """The SamplingBatchInfo fields the sampling accept reads, for an all-sampled
    batch. ``top_ks``/``top_ps`` are set for a truncated (top-k / top-p) batch;
    ``need_min_p_sampling`` stays False because the region does not apply min-p."""

    temperatures: torch.Tensor
    top_ks: Optional[torch.Tensor] = None
    top_ps: Optional[torch.Tensor] = None
    is_all_greedy: bool = False
    is_any_greedy: bool = False
    need_top_k_sampling: bool = False
    need_top_p_sampling: bool = False
    need_min_p_sampling: bool = False


def sampling_accept_commit_lens(
    io: StaticVerifyIO,
    *,
    verify_lens: torch.Tensor,
    gate: torch.Tensor,
    gated: bool,
    draft_sampler,
    epilogue: DsparkVerifyEpilogue,
    tp_sync: SpecTpSync,
    block_verification: bool,
    rejection_noise: Optional[RejectionNoise],
    top_ks: Optional[torch.Tensor] = None,
    top_ps: Optional[torch.Tensor] = None,
    need_top_k_sampling: bool = False,
    need_top_p_sampling: bool = False,
    draft_input=None,
) -> Optional[torch.Tensor]:
    """The eager sampling accept and finalize into the epilogue's static buffers;
    returns the gated commit lengths when ``gated``."""
    bs, stride = io.candidates.shape
    params = draft_sampler.params
    draft_tokens = io.candidates[:, 1:]
    draft_block = DraftBlockResult(
        draft_tokens=draft_tokens,
        corrected_logits=(
            None if draft_sampler.greedy_draft else draft_sampler.step_logits[:bs]
        ),
        greedy_mask=params.greedy_mask[:bs],
        temperatures=params.temperatures[:bs],
        greedy_draft=draft_sampler.greedy_draft,
    )
    # params.temperatures is the batch's, clamped at 1e-5 (resolve_draft_params).
    # The truncated builder broadcasts [bs, 1] against [bs*stride, vocab]; the plain
    # softmax takes the flat [bs] form.
    temperatures = params.temperatures[:bs]
    if need_top_k_sampling or need_top_p_sampling:
        temperatures = temperatures.view(bs, 1)
    correct_len, bonus, cap_trim_lens = accept_draft_tokens(
        candidates=io.candidates,
        target_logits=io.logits,
        draft_block=draft_block,
        # top_ks/top_ps are the staged static buffers for a truncated batch.
        sampling_info=GraphSamplingInfo(
            temperatures=temperatures,
            top_ks=top_ks,
            top_ps=top_ps,
            need_top_k_sampling=need_top_k_sampling,
            need_top_p_sampling=need_top_p_sampling,
        ),
        draft_input=draft_input,
        gamma=stride - 1,
        verify_num_draft_tokens=stride,
        block_verification=block_verification,
        rejection_noise=rejection_noise,
    )
    bonus_logits = io.logits
    if epilogue.simulated_correct_len is not None:
        bonus = epilogue.sim_bonus(io.logits, bs).to(bonus.dtype).view_as(bonus)
        bonus_logits = None
    commit_lens = build_accept_outs(
        correct_len=correct_len,
        bonus=bonus,
        cap_trim_lens=cap_trim_lens,
        prefix_lens=io.seq_lens[:bs],
        draft_tokens=draft_tokens.contiguous(),
        gamma=stride - 1,
        verify_num_draft_tokens=stride,
        tp_sync=tp_sync,
        sync_site=SpecTpSyncSite.DSPARK_ACCEPT_SAMPLE,
        simulated_correct_len=epilogue.simulated_correct_len,
        target_logits=bonus_logits,
        out=epilogue.read_accept(bs),
        block_accept_lens_out=epilogue.read_block_accept_lens(bs),
    ).commit_lens
    if not gated:
        return None
    return torch.minimum(commit_lens, verify_lens.to(torch.int32)) * gate


class DsparkSamplingAcceptGraph:
    """Per-batch-size device graphs of the sampling accept region of static verify."""

    # One key per verify-graph batch size is expected; more means addresses move,
    # and the further keys run eagerly. Arbitrary bound.
    MAX_GRAPHS = 32

    def __init__(
        self,
        *,
        epilogue: DsparkVerifyEpilogue,
        resolve_draft_sampler: Callable[[], Optional[object]],
        tp_sync: SpecTpSync,
        block_verification: bool,
        device,
        rejection_noise: Optional[RejectionNoise] = None,
    ) -> None:
        self._epilogue = epilogue
        self._resolve_draft_sampler = resolve_draft_sampler
        self._tp_sync = tp_sync
        self._block_verification = block_verification
        self._rejection_noise = rejection_noise
        # NPU uses torch.npu.NPUGraph; CUDA (and ROCm) use torch.cuda.CUDAGraph.
        self._is_npu = torch.device(device).type == "npu"
        # The region always commits; padded rows are gated by verify_lens.
        self._gate = torch.ones((1,), dtype=torch.int32, device=device)
        self._graphs: dict[Hashable, object] = {}
        self._warmed_up: set[Hashable] = set()
        self._pool = None
        # Static, padded top-k/top-p buffers for a truncated batch. Sized to the
        # epilogue's max batch so a later larger replay never reallocates (a freed
        # buffer would leave an earlier captured graph with a stale pointer). The
        # live rows are copied in each step; padded rows get top_k=1 / top_p=1 and
        # are gated by verify_lens.
        self._top_ks_buf = torch.ones(
            (epilogue.max_bs,), dtype=torch.int32, device=device
        )
        self._top_ps_buf = torch.ones(
            (epilogue.max_bs,), dtype=torch.float32, device=device
        )
        self.disabled = False
        self.num_replays = 0
        # Set by run(): whether this step's region committed the engram history.
        self.committed_engram = False

    def run(
        self,
        *,
        bs: int,
        target_logits: torch.Tensor,
        sampling_info=None,
        draft_input=None,
    ) -> Optional[AcceptOuts]:
        """This step's accept through the region, or None when the step must take the
        eager path. Reads only host state every TP rank holds identically."""
        if self.disabled:
            return None
        draft_sampler = self._resolve_draft_sampler()
        if draft_sampler is None or (
            not draft_sampler.greedy_draft and draft_sampler.step_logits is None
        ):
            return None
        epilogue = self._epilogue
        graph_bs = min((b for b in epilogue.static_io if b >= bs), default=None)
        if graph_bs is None:
            return None
        io = epilogue.static_io[graph_bs]
        # The replayed verify graph must be the one whose buffers were recorded.
        if target_logits.data_ptr() != io.logits.data_ptr():
            return None
        top_ks = top_ps = None
        need_top_k = need_top_p = False
        if sampling_info is not None and (
            sampling_info.need_top_k_sampling or sampling_info.need_top_p_sampling
        ):
            if sampling_info.top_ks is None or graph_bs > self._top_ks_buf.numel():
                return None
            top_ks, top_ps = self._stage_top_k_top_p(sampling_info, graph_bs)
            need_top_k = bool(sampling_info.need_top_k_sampling)
            need_top_p = bool(sampling_info.need_top_p_sampling)
        key = (
            graph_bs,
            io.logits.data_ptr(),
            draft_sampler.params.temperatures.data_ptr(),
            0
            if draft_sampler.step_logits is None
            else draft_sampler.step_logits.data_ptr(),
            # The truncation width shapes the captured radix-topk and rank arange.
            0 if draft_input is None else int(draft_input.max_top_k),
            0
            if draft_input is None or draft_input.uniform_top_k_value is None
            else int(draft_input.uniform_top_k_value),
            need_top_k,
            need_top_p,
        )
        region = partial(
            epilogue.run_static,
            io,
            accept=partial(
                sampling_accept_commit_lens,
                draft_sampler=draft_sampler,
                epilogue=epilogue,
                tp_sync=self._tp_sync,
                block_verification=self._block_verification,
                rejection_noise=self._rejection_noise,
                top_ks=top_ks,
                top_ps=top_ps,
                need_top_k_sampling=need_top_k,
                need_top_p_sampling=need_top_p,
                draft_input=draft_input,
            ),
            gate=self._gate,
            kv_projected=True,
        )
        self.committed_engram = epilogue.engram_history() is not None
        self._run(key, region)
        return epilogue.read_accept(bs)

    def _stage_top_k_top_p(
        self, sampling_info, graph_bs: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Copy this step's per-row top-k/top-p into static buffers padded to the
        replay width, so the captured graph always reads the same addresses. Padded
        rows get top_k=1 / top_p=1 and are gated out by verify_lens."""
        src_ks = sampling_info.top_ks
        src_ps = sampling_info.top_ps
        n = min(int(src_ks.numel()), graph_bs)
        self._top_ks_buf[:n].copy_(src_ks[:n])
        if src_ps is not None:
            self._top_ps_buf[:n].copy_(src_ps[:n])
        if n < graph_bs:
            self._top_ks_buf[n:graph_bs].fill_(1)
            self._top_ps_buf[n:graph_bs].fill_(1.0)
        return self._top_ks_buf[:graph_bs], self._top_ps_buf[:graph_bs]

    def _run(self, key: Hashable, region: Callable[[], object]) -> None:
        graph = self._graphs.get(key)
        if graph is None:
            if key not in self._warmed_up:
                if len(self._warmed_up) < self.MAX_GRAPHS:
                    self._warmed_up.add(key)
                region()
                return
            graph = self._capture(key, region)
            if graph is None:
                return
        graph.replay()
        self.num_replays += 1

    def _capture(self, key: Hashable, region: Callable[[], object]) -> Optional[object]:
        graph_module = torch.npu if self._is_npu else torch.cuda
        if self._pool is None:
            self._pool = graph_module.graph_pool_handle()
        graph = graph_module.NPUGraph() if self._is_npu else graph_module.CUDAGraph()
        try:
            # graph_capture() puts the TP group in capture mode, which the in-graph
            # accept broadcast needs (pynccl on CUDA, HCCL on NPU).
            with (
                graph_capture() as ctx,
                graph_module.graph(
                    graph,
                    pool=self._pool,
                    stream=ctx.stream,
                    capture_error_mode="thread_local",
                ),
            ):
                region()
        except Exception:
            logger.warning(
                "DSpark sampling-accept graph capture failed for %s; sampling steps "
                "take the eager accept from now on.",
                key,
                exc_info=True,
            )
            self.disabled = True
            # A failed capture recorded the ops without running them.
            region()
            return None
        logger.info("Captured the DSpark sampling-accept region for %s.", key)
        self._graphs[key] = graph
        return graph
