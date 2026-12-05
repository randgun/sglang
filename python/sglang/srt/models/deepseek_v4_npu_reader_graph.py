"""Capture consecutive V4.1 reader layers during eager Ascend prefill."""

import copy
import logging
from contextlib import contextmanager
from dataclasses import replace
from enum import IntEnum

import msgspec
import torch

from sglang.srt.distributed.utils import all_gather_single
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.model_executor.forward_context import (
    forward_context,
    get_forward_context,
)
from sglang.srt.models import deepseek_v4_mhc as mhc
from sglang.srt.runtime_context import get_parallel


logger = logging.getLogger(__name__)

_BATCH_FIELDS = (
    "num_token_non_padded",
    "global_num_token_non_padded",
    "req_pool_indices",
    "seq_lens",
    "input_ids",
    "positions",
    "out_cache_loc",
    "extend_seq_lens",
    "extend_prefix_lens",
    "global_num_tokens_gpu",
    "global_num_tokens_for_logprob_gpu",
)
_READER_FIELDS = (
    "dsv41_win_sparse_indices",
    "dsv41_win_topk_length",
    "swa_page_table",
    "actual_seq_lengths_q_pa",
    "actual_seq_lengths_kv",
    "c1_topk_indices",
    "c1_page_table",
    "dsv41_cmp_topk_length_c1",
    "dsv41_cp_kv_lens",
)


class _Phase(IntEnum):
    EAGER = 0
    CAPTURE = 1
    VALIDATE = 2
    REPLAY = 3


_MAX_CAPTURES = 2


def _state_tensors(state):
    if not isinstance(state.streams, torch.Tensor) or (
        state.input is not None and not isinstance(state.input, mhc.HcNormed)
    ):
        raise ValueError("Expected materialized mHC streams on the NPU tail")
    return (
        state.streams,
        state.pre,
        state.input.rows if state.input else None,
        *(state.stats if state.stats is not None else (None, None, None)),
    )


def _tensor_specs(tensors):
    return tuple(
        None if value is None else (value.shape, value.dtype) for value in tensors
    )


def _state(tensors):
    streams, pre, normalized, *stats = tensors
    return mhc.HcState(
        streams,
        pre,
        mhc.HcNormed(normalized) if normalized is not None else None,
        tuple(stats) if stats[0] is not None else None,
    )


@contextmanager
def _bind_metadata(backend, metadata):
    saved = backend.forward_metadata, backend.tail_forward_metadata
    backend.forward_metadata = backend.tail_forward_metadata = metadata
    try:
        yield
    finally:
        backend.forward_metadata, backend.tail_forward_metadata = saved


def _expect_equal(a, b, name):
    for original, captured in zip(a, b, strict=True):
        if original is None or captured is None:
            if original is captured:
                continue
        elif torch.equal(original, captured):
            continue
        raise ValueError(f"NPU tail block graph differs from eager: {name}")


def _is_reader(layer):
    attention = layer.self_attn
    return (
        layer.engram is None
        and attention.indexer is None
        and attention.compressor is None
        and attention.compress_ratio in (0, 1)
    )


# Bounded replay keeps 128 rows per request. The reader path has been
# exercised with one and four requests per rank, on eight uniform ranks.
_REPLAY_ROWS_PER_REQUEST = 128
_SUPPORTED_READER_ROWS = (128, 512)
_READER_DP_SIZE = 8


def supported_reader_rows(counts):
    """Return the uniform reader shape from the DP-wide count vector."""
    if counts is None or len(counts) != _READER_DP_SIZE:
        return 0
    rows = counts[0]
    if rows in _SUPPORTED_READER_ROWS and all(count == rows for count in counts):
        return rows
    return 0


def reader_blocks_for_model(model):
    from sglang.srt.hardware_backend.npu.moe.config import get_moe_ascend_ops_config
    from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
    from sglang.srt.layers.moe import get_moe_a2a_backend
    from sglang.srt.runtime_context import get_exec, get_lora

    parallel = get_parallel()
    if not (
        is_npu_arch35()
        and get_moe_a2a_backend().is_ascend_ops()
        and get_moe_ascend_ops_config().fused_op_provider == "deepgemm"
        and parallel.pp_group.world_size == 1
        and parallel.attn_cp_size == 1
        and parallel.attn_tp_size == 1
        and parallel.attn_dp_size == 8
        and parallel.moe_ep_size == 8
        and parallel.tp_size == 8
        and not get_lora().enable_lora
        and not get_exec().moe.enable_eplb
        and get_exec().moe.expert_distribution_recorder_mode is None
    ):
        return {}
    return reader_blocks(model.layers, model.late_layer_start + 1, model.end_layer)


def reader_blocks(layers, start, end, *, checks=3):
    """Leave index producers eager and group the consecutive readers between them."""
    blocks = {}
    first = start
    for stop in range(start, end + 1):
        if stop < end and _is_reader(layers[stop]):
            continue
        if stop - first >= 2:
            blocks[first] = (
                stop,
                TailReaderGraph(checks=checks),
                tuple(layers[i] for i in range(first, stop)),
            )
        first = stop + 1
    return blocks


def _run_layers(
    layers, block_state, block_batch, block_ids, block_global_ids, block_positions
):
    recorder = get_global_expert_distribution_recorder()
    for layer in layers:
        with recorder.with_current_layer(layer.layer_id):
            block_state = layer.forward_hc_pre_from_prev(
                positions=block_positions,
                state=block_state,
                input_ids=block_ids,
                input_ids_global=block_global_ids,
                forward_batch=block_batch,
            )
    return _state_tensors(block_state)


class _SwaPages:
    """Snapshot the physical pages written by one reader block during admission."""

    def __init__(self, backend, layers, slots):
        slots = slots.reshape(-1).long()
        # Several token slots can touch one page. Snapshot that page once,
        # including its untouched rows, so eager and replay start from identical KV.
        self.pages = torch.unique(slots[slots >= 0] // backend.page_size)
        pool = backend.token_to_kv_pool
        self.buffers = [
            pool.get_swa_buffer(layer.layer_id).view(torch.uint8) for layer in layers
        ]

    def read(self):
        return tuple(buf.index_select(0, self.pages) for buf in self.buffers)

    def restore(self, saved):
        for buf, page_data in zip(self.buffers, saved, strict=True):
            buf.index_copy_(0, self.pages, page_data)


class _GraphInput:
    def __init__(self, batch, metadata, tensors):
        self.tensors = {
            name: None if value is None else torch.empty_like(value)
            for name, value in tensors.items()
        }
        # The signature fixes which inputs are present. Only their values change.
        self.stage_targets = [
            (name, target)
            for name, target in self.tensors.items()
            if target is not None
        ]
        self.batch = copy.copy(batch)
        self.batch._dsv4_npu_rope_memo = {}
        for field in _BATCH_FIELDS:
            setattr(self.batch, field, self.tensors[f"batch:{field}"])
        self.metadata = copy.copy(metadata)
        # Eager compressed lengths belong to the source batch. During capture,
        # derive them from the seq_lens / CP lengths staged for every replay.
        if getattr(metadata, "dsv41_prefill_index_lengths", None) is not None:
            self.metadata.dsv41_prefill_index_lengths = None
        for field in _READER_FIELDS:
            setattr(self.metadata, field, self.tensors[f"reader:{field}"])
        self.metadata.kernel_metadata = {
            key: self.tensors[f"kernel:{key}"] for key in metadata.kernel_metadata
        }
        self.metadata.late_layer_tail = msgspec.structs.replace(
            metadata.late_layer_tail,
            positions=self.batch.positions,
            swa_out_cache_loc=self.tensors["slots"],
        )
        self.metadata.full_out_cache_loc = self.batch.out_cache_loc
        bound = self.tensors["bound"]
        self.context = replace(
            get_forward_context(),
            moe_num_token_non_padded=lambda: bound,
        )
        self.graph = torch.npu.NPUGraph()
        self.output = None
        self.comparisons = 0

    def stage(self, live):
        for name, target in self.stage_targets:
            target.copy_(live[name])


class TailReaderGraph:
    def __init__(self, *, checks=3):
        self.checks = checks
        self._votes = None
        self.clear()

    def clear(self):
        self.warm = {}
        self.captures = {}

    def _phase(self, local_phase, parallel):
        # Every EP peer chooses the same number of forwards, including eager
        # references used during validation. Normal serving has the flag off.
        group = parallel.tp_group.cpu_group
        if self._votes is None:
            self._votes = (
                torch.empty(1, dtype=torch.int64, device="cpu"),
                torch.empty(parallel.tp_size, dtype=torch.int64, device="cpu"),
            )
        local, phases = self._votes
        local.fill_(local_phase)
        all_gather_single(phases, local, group=group)
        agreed = phases.tolist()
        return agreed[0] if all(value == agreed[0] for value in agreed) else 0

    def _local_phase(self, key):
        if key is None:
            return _Phase.EAGER
        capture = self.captures.get(key)
        if capture is not None:
            return (
                _Phase.REPLAY if capture.comparisons >= self.checks else _Phase.VALIDATE
            )
        if len(self.captures) < _MAX_CAPTURES:
            if key in self.warm:
                return _Phase.CAPTURE
            if len(self.warm) == _MAX_CAPTURES:
                self.warm.pop(next(iter(self.warm)))
            self.warm[key] = None
        return _Phase.EAGER

    def prepare_inputs(
        self, backend, tail, counts, batch, state, ids, global_ids, positions
    ):
        rows = supported_reader_rows(counts)
        metadata = backend.forward_metadata
        eligible = (
            rows > 0
            and tail is not None
            and metadata is backend.tail_forward_metadata
            and metadata is not None
            and batch.batch_size == rows // _REPLAY_ROWS_PER_REQUEST
            and positions.shape == (rows,)
            and isinstance(state.streams, torch.Tensor)
            and state.streams.shape[0] == rows
            and (state.input is None or isinstance(state.input, mhc.HcNormed))
            and getattr(metadata, "request_window_layout", None) is None
            and backend.request_window is None
            and getattr(backend.token_to_kv_pool, "layer_transfer_counter", None)
            is None
            and batch.forward_mode.is_extend()
            and not batch.forward_mode.is_target_verify()
            and not torch.npu.is_current_stream_capturing()
        )
        if not eligible:
            return None, None
        context = get_forward_context()
        bound = context.moe_num_token_non_padded
        live = {
            **{f"batch:{name}": getattr(batch, name, None) for name in _BATCH_FIELDS},
            **{
                f"reader:{name}": getattr(metadata, name, None)
                for name in _READER_FIELDS
            },
            **{
                f"kernel:{name}": value
                for name, value in metadata.kernel_metadata.items()
            },
            **{
                f"state:{index}": value
                for index, value in enumerate(_state_tensors(state))
            },
            "slots": tail.swa_out_cache_loc,
            "ids": ids,
            "global_ids": global_ids,
            "bound": bound() if bound is not None else None,
        }
        key = (
            tuple(map(int, batch.seq_lens_cpu)),
            tuple(batch.extend_seq_lens_cpu or ()),
            tuple(batch.extend_prefix_lens_cpu or ()),
            batch.forward_mode,
            tuple(
                (name, None if value is None else (value.shape, value.dtype))
                for name, value in live.items()
            ),
        )
        return key, live

    def agree_on_replay(self, blocks, key, state):
        """Vote once on whether all reader blocks can replay this forward."""
        locally_ready = key is not None
        if locally_ready:
            input_state_specs = _tensor_specs(_state_tensors(state))
            for index, (_, runner, _) in enumerate(blocks.values()):
                capture = runner.captures.get(key)
                if capture is None or capture.comparisons < runner.checks:
                    locally_ready = False
                    break
                # Downstream blocks were captured for this same input signature.
                # Intermediate outputs must therefore match its state specs.
                if (
                    index + 1 < len(blocks)
                    and _tensor_specs(capture.output) != input_state_specs
                ):
                    locally_ready = False
                    break
        # Join even on a local miss. Each block votes separately if any peer
        # rejects the replay plan for this forward.
        return self._phase(locally_ready, get_parallel()) == 1

    def try_run(
        self,
        layers,
        backend,
        tail,
        counts,
        batch,
        state,
        ids,
        global_ids,
        positions,
        *,
        replay_key=None,
        prepared=None,
    ):
        key, live = (
            prepared
            if prepared is not None
            else self.prepare_inputs(
                backend,
                tail,
                counts,
                batch,
                state,
                ids,
                global_ids,
                positions,
            )
        )
        if replay_key is not None:
            # The vote covered graph readiness. Actual indices and write slots
            # still come from this block's current inputs and are staged below.
            if key != replay_key:
                # Switching locally to eager here could reorder EP kernels.
                raise RuntimeError(
                    "Agreed tail reader replay inputs changed within the forward"
                )
            phase = _Phase.REPLAY
        else:
            phase = self._phase(self._local_phase(key), get_parallel())
        if phase == _Phase.EAGER:
            return None
        if phase == _Phase.REPLAY:
            capture = self.captures[key]
            capture.stage(live)
            capture.graph.replay()
            return _state(capture.output)

        if phase == _Phase.CAPTURE:
            self.captures[key] = _GraphInput(batch, backend.forward_metadata, live)
        capture = self.captures[key]
        capture.stage(live)
        pages = _SwaPages(backend, layers, tail.swa_out_cache_loc)
        before = pages.read()
        expected = tuple(
            t.clone() if t is not None else None
            for t in _run_layers(
                layers, _state(_state_tensors(state)), batch, ids, global_ids, positions
            )
        )
        expected_pages = pages.read()
        if phase == _Phase.CAPTURE:
            pages.restore(before)
            main = torch.npu.current_stream(positions.device)
            side = torch.npu.Stream(device=positions.device)
            side.wait_stream(main)
            stable_state = _state(
                tuple(capture.tensors[f"state:{i}"] for i in range(6))
            )
            with (
                forward_context(capture.context),
                _bind_metadata(backend, capture.metadata),
                torch.npu.graph(capture.graph, stream=side, auto_dispatch_capture=True),
            ):
                capture.output = _run_layers(
                    layers,
                    stable_state,
                    capture.batch,
                    capture.tensors["ids"],
                    capture.tensors["global_ids"],
                    capture.batch.positions,
                )
            main.wait_stream(side)
        # A stale eager write must not make a missing graph write pass validation.
        pages.restore(before)
        capture.graph.replay()
        try:
            _expect_equal(expected, capture.output, "mHC output")
            _expect_equal(
                expected_pages,
                pages.read(),
                "SWA pages",
            )
            match = 1
        except ValueError as exc:
            logger.error(
                "Reader graph layers %d-%d: %s",
                layers[0].layer_id,
                layers[-1].layer_id,
                exc,
            )
            match = 0
        if self._phase(match, get_parallel()) != 1:
            raise RuntimeError("Reader graph validation failed on at least one EP rank")
        capture.comparisons += 1
        if capture.comparisons == self.checks:
            logger.info(
                "Validated NPU reader graph for context %s, %d rows, layers %d-%d",
                key[0],
                positions.numel(),
                layers[0].layer_id,
                layers[-1].layer_id,
            )
        return _state(expected)
