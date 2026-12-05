# SPDX-License-Identifier: Apache-2.0
"""Capture local Q/KV projections for fixed-shape Ascend Prefill."""

import logging
from collections import Counter

import torch

logger = logging.getLogger(__name__)
_REQUIRED_EAGER_MATCHES = 2


class PrefillQueryGraph:
    """Replay each layer against fixed input and output buffers for one row count."""

    def __init__(self, *, rows: int = 2048, counts: Counter | None = None):
        self.counts = Counter() if counts is None else counts
        self.rows = rows
        self._replay_counter = f"q_graph_replay_{rows}"
        self.tail = (
            PrefillQueryGraph(rows=128, counts=self.counts) if rows == 2048 else None
        )
        self.main_stream = None
        self.side_stream = None
        self.pool = None
        self.static_x = None
        self.static_rope = None
        self.outputs = None
        self.warmed = set()
        self.graphs = {}
        self.checks = {}
        self.rejected = set()
        self.enabled = True
        self.timed = False

    @staticmethod
    def project(layer, x, rope):
        q_lora, qkv_a = layer._project_qkv_a(x)
        return layer._finish_npu_qkv(x, q_lora, qkv_a, rope=rope)

    def _capture(self, layer, stream):
        self.side_stream.wait_stream(stream)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(
            graph,
            stream=self.side_stream,
            pool=self.pool,
            auto_dispatch_capture=True,
        ):
            # Consumers on the forward stream finish before the next replay
            # writes to these shared outputs.
            actual = self.project(layer, self.static_x, self.static_rope)
            for value, target in zip(actual, self.outputs, strict=True):
                target.copy_(value)
            del actual
        stream.wait_stream(self.side_stream)
        return graph

    def run(self, layer, x, positions, forward_batch):
        if not self.enabled:
            return None
        if self.tail is not None and x.shape[0] == self.tail.rows:
            self.tail.timed = self.timed
            return self.tail.run(layer, x, positions, forward_batch)
        if (
            not layer.is_dsv41
            or layer.attn_tp_size != 1
            or x.device.type != "npu"
            or x.dtype != torch.bfloat16
            or x.shape != (self.rows, 5120)
            or not x.is_contiguous()
            or positions.shape != (self.rows,)
            or positions.device != x.device
            or torch.is_grad_enabled()
            or torch.npu.is_current_stream_capturing()
        ):
            return None

        layer_id = layer.layer_id
        checks = self.checks.get(layer_id, 0)
        if layer_id in self.rejected or (
            self.timed and checks < _REQUIRED_EAGER_MATCHES
        ):
            return None
        stream = torch.npu.current_stream(x.device)
        # All layer graphs for this row count write the same output buffers.
        # A different stream could replay before the previous consumer finishes.
        if self.main_stream is not None and stream != self.main_stream:
            return None
        if self.main_stream is None:
            self.main_stream = stream
        # Let this layer initialize its eager kernels before capturing their launches.
        if layer_id not in self.warmed:
            self.warmed.add(layer_id)
            return None
        rope = layer._get_npu_rope_position_cache(
            forward_batch, positions, x.dtype, inverse=False
        )
        if self.static_x is None:
            # Allocate once per row count. Each layer captures its own weights.
            self.side_stream = torch.npu.Stream(device=x.device)
            self.pool = torch.npu.graph_pool_handle()
            self.static_x = torch.empty_like(x)
            self.static_rope = tuple(torch.empty_like(tensor) for tensor in rope)
        if any(
            a.shape != b.shape or a.dtype != b.dtype
            for a, b in zip(rope, self.static_rope, strict=True)
        ):
            return None
        self.static_x.copy_(x)
        for value, buffer in zip(rope, self.static_rope, strict=True):
            buffer.copy_(value)
        # Compare only the projection's three outputs. The attention backend
        # consumes them with the current batch's page table and KV write slots.
        reference = (
            self.project(layer, x, rope) if checks < _REQUIRED_EAGER_MATCHES else None
        )
        graph = self.graphs.get(layer_id)
        if graph is None:
            if self.outputs is None:
                self.outputs = tuple(torch.empty_like(y) for y in reference)
            match = all(
                a.shape == b.shape and a.dtype == b.dtype
                for a, b in zip(reference, self.outputs, strict=True)
            )
            if not match:
                self.rejected.add(layer_id)
                return reference
            graph = self._capture(layer, stream)
            self.graphs[layer_id] = graph
        graph.replay()
        if reference is not None:
            if not all(
                torch.equal(y, ref)
                for y, ref in zip(self.outputs, reference, strict=True)
            ):
                del self.graphs[layer_id]
                self.rejected.add(layer_id)
                logger.warning(
                    "Using eager Ascend Prefill Q/KV for layer %d at %d rows: "
                    "graph warmup changed the projection output.",
                    layer_id,
                    self.rows,
                )
                return reference
            self.checks[layer_id] = checks + 1
            self.counts["q_graph_bitwise_checks"] += 1
        self.counts["q_graph_replay"] += 1
        self.counts[self._replay_counter] += 1
        return self.outputs
