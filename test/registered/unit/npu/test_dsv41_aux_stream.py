"""DSV41 auxiliary consumers share a queue without losing their data dependencies."""

import sys
import unittest
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.dsv4 import dsv41_dsa_projection as projection
from sglang.srt.hardware_backend.npu.dsv4.aux_stream import get_dsv41_aux_stream
from sglang.srt.hardware_backend.npu.modules import engram_offload
from sglang.srt.runtime_context import reset_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _Command:
    def __init__(self, dependencies=(), action=lambda: None, duration=0):
        self.dependencies, self.action = dependencies, action
        self.end = max((command.end for command in dependencies), default=0) + duration
        self.done = False

    def run(self):
        if not self.done:
            for command in self.dependencies:
                command.run()
            self.action()
            self.done = True


class _Stream:
    def __init__(self):
        self.tail = _Command()

    def submit(self, action, duration=1):
        self.tail = _Command((self.tail,), action, duration)

    def wait_stream(self, other):
        self.wait_event(other.tail)

    def record_event(self):
        return self.tail

    def wait_event(self, event):
        self.tail = _Command((event, self.tail))


class _Npu:
    def __init__(self):
        self.main = self.current = _Stream()
        self.created = []
        self.capturing = False

    def Stream(self, device=None):
        if self.capturing:
            raise AssertionError("creating a stream during capture")
        stream = _Stream()
        self.created.append(stream)
        return stream

    def current_stream(self, device=None):
        return self.current

    @contextmanager
    def stream(self, stream):
        previous, self.current = self.current, stream
        try:
            yield
        finally:
            self.current = previous


def _module(name, **values):
    module = ModuleType(name)
    module.__dict__.update(values)
    return module


class TestDsv41AuxStream(CustomTestCase):
    def setUp(self):
        super().setUp()
        reset_context()
        self.addCleanup(reset_context)
        projection.decode_fast_path_enabled.cache_clear()
        self.addCleanup(projection.decode_fast_path_enabled.cache_clear)
        self.npu = _Npu()
        self.enterContext(patch.object(torch, "npu", self.npu, create=True))
        self.enterContext(
            patch.object(torch, "get_device_module", return_value=self.npu)
        )
        self.enterContext(envs.SGLANG_OPT_NPU_DSV41_SHARE_AUX_STREAM.override(True))
        self.enterContext(envs.SGLANG_NPU_DSV41_DSA_KV_SIDE_STREAM.override(True))
        self.enterContext(envs.SGLANG_NPU_ENGRAM_OFFLOAD_FUSED_LOOKUP.override(True))
        self.enterContext(
            patch.object(
                engram_offload,
                "is_device_stream_capturing",
                side_effect=lambda device: self.npu.capturing,
            )
        )
        # CPU tensors do not use the accelerator allocator.
        self.enterContext(
            patch.object(torch.Tensor, "record_stream", lambda *args: None)
        )
        table = engram_offload.EngramOffloadTable(
            num_embeddings=4,
            pool_weight=torch.zeros(4, 128, dtype=torch.uint8),
            rows=4,
            block_offset=0,
            entry_bytes=128,
        )
        self.manager = engram_offload.EngramOffloadManager(
            SimpleNamespace(entry_gather=self._gather), 1, 0, 512, [table], [0]
        )
        self.layer = SimpleNamespace(
            indexer=SimpleNamespace(n_heads=1, index_head_dim=128, rope_head_dim=64),
            q_lora_rank=128,
            head_dim=128,
            n_local_heads=1,
            _dsa_head_weight=object(),
            _v41f_qkv_w=object(),
            _v41f_qb_w=object(),
            _v41f_cos_sin=torch.zeros(4, 64),
            kv_norm=SimpleNamespace(variance_epsilon=1e-6, weight=torch.ones(128)),
            q_norm=SimpleNamespace(variance_epsilon=1e-6, weight=torch.ones(128)),
        )
        self.enterContext(patch.object(projection, "_transform", self._transform))
        self.enterContext(
            patch.dict(
                sys.modules,
                {
                    "deep_gemm": _module(
                        "deep_gemm", bf16_gemm_nt=self._head, fp8_gemm_nt=self._project
                    ),
                    "tile_kernels.quant": _module(
                        "tile_kernels.quant", norm_forward_and_per_token_cast=self._norm
                    ),
                    "sglang.kernels.ops.embeddings.engram_offload_lookup": _module(
                        "sglang.kernels.ops.embeddings.engram_offload_lookup",
                        engram_offload_encode=self._encode,
                        engram_offload_dequant=self._dequant,
                    ),
                },
            )
        )

    def _backend(self):
        backend = engram_offload.NpuEngramOffloadBackend.__new__(
            engram_offload.NpuEngramOffloadBackend
        )
        backend._manager, backend._table = self.manager, self.manager.table(0)
        backend._dim, backend._finalized = 128, True
        backend._mapped_bases = backend._pending = None
        backend._code_dtype = torch.float8_e4m3fn
        backend._scale = torch.zeros(4, 1, dtype=torch.uint8)
        backend._buffers = engram_offload._OffloadForwardBuffers(
            1, 128, torch.device("cpu")
        )
        return backend

    def _encode(self, ids, owners, out, count, **kwargs):
        def execute():
            out[: ids.numel()].copy_(ids.flatten())
            count.fill_(ids.numel())

        self.npu.current.submit(execute)

    def _gather(self, staging, ids, count, device):
        self.npu.current.submit(lambda: staging[:128].fill_(int(ids[0]) + 10))
        return 0

    def _dequant(self, staging, scale, ids, out, **kwargs):
        out.fill_(-99)
        self.npu.current.submit(lambda: out.copy_(staging[:128].view_as(out)))

    def _head(self, x, weight, out):
        self.npu.current.submit(lambda: out.copy_(x[:, :1] * 2))

    def _project(self, x, weight, out, **kwargs):
        offset = 10 if weight is self.layer._v41f_qkv_w else 30
        out.fill_(-99)
        self.npu.current.submit(lambda: out.copy_((x + offset).repeat(1, 2)))

    def _norm(self, x, *args, **kwargs):
        out = torch.empty_like(x)
        self.npu.current.submit(lambda: out.copy_(x + 20))
        return out, None, None, None

    def _transform(self, heads, width, rotary_dim, eps, store, *args):
        def execute(**kwargs):
            if store:
                self.npu.current.submit(
                    lambda: kwargs["kv_cache"][0, 0].copy_(kwargs["x"][0]), duration=5
                )
            else:
                self.npu.current.submit(
                    lambda: kwargs["out_quant"].copy_(kwargs["x"][..., : width // 2])
                )
                self.npu.current.submit(lambda: kwargs["out_sf"].fill_(1))

        return execute

    def test_roles_share_one_stream_and_reuse_it_during_capture(self):
        projection.initialize_dsa_projection_stream(self.layer)
        engram = self.manager.prefetch_stream()
        routing = get_dsv41_aux_stream("balanced_routing")
        self.assertIs(self.layer._dsa_kv_stream, engram)
        self.assertIs(engram, routing)
        self.assertEqual(len(self.npu.created), 1)
        self.npu.capturing = True
        self.assertIs(self.manager.prefetch_stream(), routing)
        self.assertIs(get_dsv41_aux_stream("balanced_routing"), routing)
        self.assertIs(get_dsv41_aux_stream("npu_dsv41_kv"), routing)

    def test_disabled_sharing_preserves_role_isolation(self):
        with envs.SGLANG_OPT_NPU_DSV41_SHARE_AUX_STREAM.override(False):
            projection.initialize_dsa_projection_stream(self.layer)
            engram = self.manager.prefetch_stream()
            routing = get_dsv41_aux_stream("balanced_routing")
            self.assertEqual(
                len({id(self.layer._dsa_kv_stream), id(engram), id(routing)}), 3
            )
            self.assertIs(self.manager.prefetch_stream(), engram)
            self.assertIs(get_dsv41_aux_stream("balanced_routing"), routing)

    def test_disabled_kv_overlap_does_not_allocate_a_stream(self):
        with envs.SGLANG_NPU_DSV41_DSA_KV_SIDE_STREAM.override(False):
            projection.initialize_dsa_projection_stream(self.layer)
        self.assertIsNone(self.layer._dsa_kv_stream)
        self.assertEqual(self.npu.created, [])

    def test_prefetch_event_and_projection_join_preserve_visible_data(self):
        """Each event joins its prefix; the KV fork reads completed QKV inputs."""
        projection.initialize_dsa_projection_stream(self.layer)
        self.manager.prefetch_stream()
        self.npu.capturing = True
        first, second = self._backend(), self._backend()
        ids = torch.zeros(1, 1, dtype=torch.int64)
        self.npu.main.submit(lambda: ids.fill_(1))
        self.assertTrue(first.prefetch(ids))
        self.assertTrue(second.prefetch(ids))
        first_out = first.gather(ids)
        self.npu.main.tail.run()
        self.assertTrue(torch.all(first_out == 11))
        # Joining layer one must not eagerly wait for layer two's output.
        self.assertTrue(torch.all(second._pending[0] == -99))
        x = torch.full((1, 128), 3.0)
        cache = torch.full((1, 2, 1, 128), -99.0)
        q, index = projection.split_dsa_projection(
            self.layer, x, x, torch.zeros(1, dtype=torch.int32), torch.zeros(1), cache
        )
        # Observe from the caller's stream, never by draining the side directly.
        self.npu.main.tail.run()
        self.assertTrue(torch.all(cache[0, 0] == 13))
        self.assertTrue(torch.all(cache[0, 1] == -99))
        self.assertTrue(torch.all(q == 63))
        self.assertTrue(torch.all(index.packed == 63))
        self.assertTrue(torch.all(index.weights == 6))
        self.assertTrue(torch.all(second.gather(ids) == 11))
        # Waiting for KV before starting Q would add two ticks to this DAG.
        self.assertEqual(self.npu.main.tail.end, 14)
        self.assertEqual(len(self.npu.created), 1)


if __name__ == "__main__":
    unittest.main()
