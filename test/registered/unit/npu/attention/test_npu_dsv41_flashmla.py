"""Unit tests for the DSV4.1 A5 FlashMLA attention path (CPU, no NPU).

Covers the pure-torch pieces of the DSL -> FlashMLA cutover: the adapter's
decode/sparse-prefill call contract against a mocked ``flash_mla`` wheel, the
prefill gather helpers (segment coalescing, pool-mark dedup), the vendored
convert-kv-index reference, the QLI physicalization control flow, the store
wrapper dispatch, the dependency fail-fast and the pd layout tags.
"""

import dataclasses
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=6, suite="base-a-test-npu")

# The backend imports torch_npu / sgl_kernel_npu at module level; stub the
# missing ones so the suite collects on pure-CPU hosts (see the low-ratio
# suite for the same pattern).
for mod in (
    "torch_npu",
    "torch_npu.contrib",
    "sgl_kernel_npu",
    "sgl_kernel_npu.operators",
    "sgl_kernel_npu.operators.attention",
    "sgl_kernel_npu.operators.indexer",
    "sgl_kernel_npu.operators.mem_cache",
):
    if mod in sys.modules:
        continue
    try:
        __import__(mod)
    except Exception:  # noqa: BLE001
        sys.modules[mod] = MagicMock()

import sglang.srt.hardware_backend.npu.attention.ascend_dsv4_backend as dsv4_backend
from sglang.srt.hardware_backend.npu.attention import dsv41_flashmla_adapter as adapter
from sglang.srt.hardware_backend.npu.attention.ascend_dsv4_backend import (
    LowRatioCompressAscendBackendMixin,
)
from sglang.srt.hardware_backend.npu.dsv4 import (
    dsv4_memory_pool,
    dsv41_flashmla_kv,
    flashmla_kv_ops,
)
from sglang.srt.hardware_backend.npu.dsv4.dsv4_kv_layout import NPUDSV4KVLayout

# flash_mla_utils / store_kv_cache import the tilelang-backed ``ops`` package;
# the CPU tests patch the entry points, so a stand-in suffices.
_OPS_STUB = ModuleType(f"{flashmla_kv_ops.__name__}.ops")
sys.modules.setdefault(_OPS_STUB.__name__, _OPS_STUB)
import sglang.srt.hardware_backend.npu.dsv4.flashmla_kv_ops.flash_mla_utils as fmla_utils
import sglang.srt.hardware_backend.npu.dsv4.flashmla_kv_ops.store_kv_cache as store_module


def setUpModule():
    for module in (dsv4_backend, dsv4_memory_pool):
        unittest.enterModuleContext(
            patch.object(module, "is_npu_arch35", return_value=True)
        )


# ---- flash_mla wheel stand-in ------------------------------------------------
# The real wheel (flash_mla 1.0.0+98cea92) defines FlashMLASchedMeta as an
# all-default dataclass: zero-arg construction yields an empty template whose
# tensors are filled lazily by the first kernel call and reused in place.
@dataclasses.dataclass
class FlashMLASchedMeta:
    have_initialized: bool = False
    config: object | None = None
    tile_scheduler_metadata: torch.Tensor | None = None
    num_splits: torch.Tensor | None = None


def _flash_mla_stub():
    """A flash_mla module pair whose kernels record their calls."""
    interface = ModuleType("flash_mla.flash_mla_interface")
    interface.FlashMLASchedMeta = FlashMLASchedMeta
    module = ModuleType("flash_mla")
    module.flash_mla_interface = interface
    module.flash_mla_with_kvcache = MagicMock(
        return_value=(torch.zeros(0, 64, 512), None)
    )
    module.flash_mla_sparse_fwd = MagicMock(
        return_value=(torch.zeros(0, 64, 512), None, None)
    )
    # The fused mega entry points (decode + prefill) return the per-32
    # (fp8, sf) pair plus the kernel's own max_logits/lse diagnostics.
    module.fused_norm_rope_attn_rope_cast = SimpleNamespace(
        decode=MagicMock(
            return_value=(
                torch.zeros(0, 8, 4096, dtype=torch.float8_e4m3fn),
                torch.zeros(0, 8, 64, dtype=torch.int16),
                None,
            )
        ),
        prefill=MagicMock(
            return_value=(
                torch.zeros(0, 8, 4096, dtype=torch.float8_e4m3fn),
                torch.zeros(0, 8, 64, dtype=torch.int16),
                None,
                None,
            )
        ),
    )
    return module, interface


def _with_stubbed_flash_mla(fn):
    module, interface = _flash_mla_stub()
    with (
        patch.dict(
            sys.modules,
            {"flash_mla": module, "flash_mla.flash_mla_interface": interface},
        ),
    ):
        return fn(module)


class TestHeadPadding(unittest.TestCase):
    def test_supported_count_is_a_pass_through(self):
        q = torch.randn(3, 64, 512)
        sinks = torch.ones(64)
        out, out_sinks, heads = adapter._pad_attention_heads(q, 1, sinks)
        self.assertIs(out, q)
        self.assertIs(out_sinks, sinks)
        self.assertEqual(heads, 64)

    def test_smaller_count_is_zero_padded(self):
        q = torch.randn(3, 32, 512)
        sinks = torch.ones(32)
        out, out_sinks, heads = adapter._pad_attention_heads(q, 1, sinks)
        self.assertEqual(out.shape, (3, 64, 512))
        self.assertTrue((out[:, 32:] == 0).all())
        self.assertEqual(out_sinks.shape, (64,))
        self.assertTrue((out_sinks[32:] == 0).all())
        self.assertEqual(heads, 32)

    def test_oversized_count_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "up to 128"):
            adapter._pad_attention_heads(torch.randn(1, 256, 512), 1, None)


class TestDecodeCallContract(unittest.TestCase):
    def _run(self, *, heads=64, live=None, extra=True):
        state = {}

        def check(module):
            # The kernel answers with the padded head count and one row per
            # query (t = 2 here).
            module.flash_mla_with_kvcache.return_value = (
                torch.arange(2 * 64 * 512, dtype=torch.float32)
                .view(2, 1, 64, 512)
                .to(torch.bfloat16),
                None,
            )
            t = 2
            q = torch.ones(t, heads, 512, dtype=torch.bfloat16)
            out = adapter.dsv41_flashmla_decode(
                q,
                k_cache=torch.zeros(4, 8, 1, 528, dtype=torch.uint8),
                indices=torch.zeros(t, 1, 4, dtype=torch.int32),
                topk_length=torch.tensor([2, 0], dtype=torch.int32),
                extra_k_cache=(
                    torch.zeros(4, 8, 1, 288, dtype=torch.uint8) if extra else None
                ),
                extra_indices=(
                    torch.zeros(t, 1, 4, dtype=torch.int32) if extra else None
                ),
                extra_topk_length=(
                    torch.tensor([2, 0], dtype=torch.int32) if extra else None
                ),
                sinks=None,
                softmax_scale=0.125,
                live_rows=live,
            )
            state["module"] = module
            state["out"] = out
            return out

        _with_stubbed_flash_mla(check)
        args, kwargs = state["module"].flash_mla_with_kvcache.call_args
        return args, kwargs, state["out"]

    def test_kernel_arguments_follow_the_production_abi(self):
        _, kwargs, _ = self._run()
        q = kwargs["q"]
        self.assertEqual(tuple(q.shape), (2, 1, 64, 512))
        self.assertTrue(q.is_contiguous())
        self.assertIs(kwargs["block_table"], None)
        self.assertIs(kwargs["cache_seqlens"], None)
        self.assertIs(kwargs["num_splits"], None)
        self.assertIs(kwargs["causal"], False)
        self.assertIs(kwargs["is_fp8_kvcache"], True)
        self.assertIs(kwargs["enable_batch_invariant"], False)
        self.assertEqual(kwargs["head_dim_v"], 512)
        self.assertEqual(kwargs["softmax_scale"], 0.125)
        # The scheduler metadata is a default-constructed dataclass (all
        # fields None), matching DeepInfer's per-config sched-meta contract.
        self.assertEqual(kwargs["tile_scheduler_metadata"], FlashMLASchedMeta())
        # Double pool: window side + compressed extra side.
        self.assertEqual(tuple(kwargs["k_cache"].shape), (4, 8, 1, 528))
        self.assertEqual(tuple(kwargs["extra_k_cache"].shape), (4, 8, 1, 288))
        self.assertEqual(kwargs["topk_length"].tolist(), [2, 0])
        self.assertEqual(kwargs["extra_topk_length"].tolist(), [2, 0])

    def test_dead_rows_read_zero(self):
        _, _, out = self._run(live=torch.tensor([True, False]))
        # Row 1 has zero length on both sides and a False live mask.
        self.assertTrue((out[1] == 0).all())
        self.assertFalse((out[0] == 0).all())

    def test_padded_heads_are_sliced_back(self):
        _, _, out = self._run(heads=32)
        self.assertEqual(tuple(out.shape), (2, 32, 512))


class TestSparsePrefillCallContract(unittest.TestCase):
    def test_index_width_is_padded_and_no_length_is_passed(self):
        state = {}

        def check(module):
            module.flash_mla_sparse_fwd.return_value = (
                torch.zeros(5, 64, 512),
                None,
                None,
            )
            kv = torch.zeros(64, 1, 512, dtype=torch.bfloat16)
            out = adapter.dsv41_flashmla_sparse_prefill(
                torch.ones(5, 64, 512, dtype=torch.bfloat16),
                kv,
                torch.zeros(5, 130, dtype=torch.int32),
                sinks=None,
                softmax_scale=0.25,
            )
            state["module"] = module
            state["out"] = out

        _with_stubbed_flash_mla(check)
        args, kwargs = state["module"].flash_mla_sparse_fwd.call_args
        _q, _kv, index = args
        self.assertEqual(tuple(index.shape), (5, 1, 256))
        self.assertTrue((index[:, :, 130:] == -1).all())
        self.assertIsNone(kwargs["topk_length"])
        self.assertEqual(kwargs["sm_scale"], 0.25)
        self.assertIsNone(kwargs["attn_sink"])
        self.assertEqual(tuple(state["out"].shape), (5, 64, 512))


class TestMegaPrefillCallContract(unittest.TestCase):
    """The fused prefill adapter: index padding, ABI and dead-row masking."""

    def test_kernel_arguments_follow_the_production_abi(self):
        state = {}

        def check(module):
            mega = module.fused_norm_rope_attn_rope_cast
            mega.prefill.return_value = (
                torch.zeros(4, 8, 4096, dtype=torch.float8_e4m3fn),
                torch.zeros(4, 8, 64, dtype=torch.int16),
                None,
                None,
            )
            out_fp8, out_sf = adapter.dsv41_flashmla_mega_prefill(
                torch.ones(4, 64, 512, dtype=torch.bfloat16),
                kv=torch.zeros(16, 1, 512, dtype=torch.bfloat16),
                kv_index=torch.zeros(4, 128, dtype=torch.int32),
                positions=torch.arange(4, dtype=torch.int64),
                cos_sin_cache=torch.ones(1, 64),
                sinks=None,
                softmax_scale=0.25,
                dead_rows=None,
                n_wv_group=8,
            )
            state["mega"] = mega
            state["out"] = (out_fp8, out_sf)

        _with_stubbed_flash_mla(check)
        _args, kwargs = state["mega"].prefill.call_args
        # Keyword-only ABI: rope/cast configuration is fixed, the kernel owns
        # Q-norm + Q-RoPE + attention + O-RoPE + O FP8 cast in one call.
        self.assertEqual(kwargs["enable_q_norm"], False)
        self.assertEqual(kwargs["is_rope_neox_style"], False)
        self.assertEqual(kwargs["rope_dim"], 64)
        self.assertEqual(kwargs["n_wv_group"], 8)
        self.assertEqual(kwargs["num_per_channels"], 32)
        self.assertEqual(kwargs["use_tma_aligned_col_major_sf"], True)
        self.assertEqual(kwargs["round_sf"], True)
        self.assertEqual(kwargs["use_packed_ue8m0"], True)
        self.assertEqual(kwargs["sm_scale"], 0.25)
        self.assertEqual(kwargs["d_v"], 512)
        self.assertIsNone(kwargs["attn_sink"])
        self.assertIsNone(kwargs["topk_length"])
        # positions are flattened to int32; a 128-wide index stays unpadded.
        self.assertEqual(kwargs["token_positions"].dtype, torch.int32)
        self.assertEqual(tuple(kwargs["token_positions"].shape), (4,))
        indices = kwargs["indices"]
        self.assertEqual(tuple(indices.shape), (4, 1, 128))
        self.assertTrue(indices.is_contiguous())
        # Outputs flow through unchanged.
        out_fp8, out_sf = state["out"]
        self.assertEqual(out_fp8.dtype, torch.float8_e4m3fn)
        self.assertEqual(tuple(out_fp8.shape), (4, 8, 4096))
        self.assertEqual(out_sf.dtype, torch.int16)
        self.assertEqual(tuple(out_sf.shape), (4, 8, 64))

    def test_index_width_is_padded_to_a_multiple_of_64(self):
        state = {}

        def check(module):
            mega = module.fused_norm_rope_attn_rope_cast
            mega.prefill.return_value = (
                torch.zeros(3, 8, 4096, dtype=torch.float8_e4m3fn),
                torch.zeros(3, 8, 64, dtype=torch.int16),
                None,
                None,
            )
            state["out"] = adapter.dsv41_flashmla_mega_prefill(
                torch.ones(3, 64, 512, dtype=torch.bfloat16),
                kv=torch.zeros(16, 1, 512, dtype=torch.bfloat16),
                kv_index=torch.zeros(3, 130, dtype=torch.int32),
                positions=torch.zeros(3, dtype=torch.int64),
                cos_sin_cache=torch.ones(1, 64),
                sinks=None,
                softmax_scale=0.25,
            )
            state["mega"] = mega

        _with_stubbed_flash_mla(check)
        _args, kwargs = state["mega"].prefill.call_args
        indices = kwargs["indices"]
        # 130 -> 192 (the fused kernel's B_TOPK is 64, vs the bare kernel's 128).
        self.assertEqual(tuple(indices.shape), (3, 1, 192))
        self.assertTrue((indices[:, :, 130:] == -1).all())
        _ = state.pop("out")

    def test_dead_rows_zero_both_payload_and_scale(self):
        state = {}

        def check(module):
            # Garbage payload and scale for every row; the adapter must zero
            # the dead row 1 in place (the kernel leaves sf stale there).
            payload = torch.full((2, 8, 4096), 0x7E, dtype=torch.uint8).view(
                torch.float8_e4m3fn
            )
            module.fused_norm_rope_attn_rope_cast.prefill.return_value = (
                payload,
                torch.full((2, 8, 64), 26985, dtype=torch.int16),
                None,
                None,
            )
            dead = torch.tensor([False, True])
            out_fp8, out_sf = adapter.dsv41_flashmla_mega_prefill(
                torch.ones(2, 64, 512, dtype=torch.bfloat16),
                kv=torch.zeros(16, 1, 512, dtype=torch.bfloat16),
                kv_index=torch.zeros(2, 128, dtype=torch.int32),
                positions=torch.zeros(2, dtype=torch.int64),
                cos_sin_cache=torch.ones(1, 64),
                sinks=None,
                softmax_scale=0.25,
                dead_rows=dead,
            )
            state["out"] = (out_fp8, out_sf)

        _with_stubbed_flash_mla(check)
        out_fp8, out_sf = state["out"]
        # The dead row reads zero payload and zero scale; the live row keeps
        # the kernel's values.
        self.assertTrue((out_fp8[1].view(torch.uint8) == 0).all())
        self.assertTrue((out_sf[1] == 0).all())
        self.assertFalse((out_fp8[0].view(torch.uint8) == 0).all())
        self.assertFalse((out_sf[0] == 0).all())


class TestSegmentsFromSorted(unittest.TestCase):
    def test_runs_break_at_page_boundaries_and_discontinuities(self):
        # page_size 4: 0-3 and 8-11 are one page each; 5 is a lone row.
        selected = torch.tensor([0, 1, 2, 3, 5, 8, 9, 11], dtype=torch.int64)
        segments = adapter.segments_from_sorted(selected, 4)
        self.assertEqual(
            segments.tolist(),
            [
                [0, 0, 4, 0],  # page 0 rows 0..3 -> dst 0..3
                [1, 1, 2, 4],  # page 1 row 1 -> dst 4
                [2, 0, 2, 5],  # page 2 rows 0..1 (8, 9) -> dst 5..6
                [2, 3, 4, 7],  # page 2 row 3 (11) -> dst 7 (run break)
            ],
        )

    def test_empty_selection_yields_no_segments(self):
        segments = adapter.segments_from_sorted(torch.zeros(0, dtype=torch.int64), 128)
        self.assertEqual(tuple(segments.shape), (0, 4))


class TestDedupSlots(unittest.TestCase):
    def test_dedup_maps_holes_and_returns_sorted_unique(self):
        indices = torch.tensor([[3, -1, 7, 3], [0, 7, -1, 3]], dtype=torch.int32)
        scratch = torch.zeros(8, dtype=torch.int32)
        unique, remapped = adapter.dedup_slots(indices, scratch)
        self.assertEqual(unique.tolist(), [0, 3, 7])
        self.assertEqual(remapped.tolist(), [[1, -1, 2, 1], [0, 2, -1, 1]])
        # The scratch buffer is returned zeroed.
        self.assertTrue((scratch == 0).all())

    def test_all_holes_keep_the_scratch_clean(self):
        indices = torch.full((2, 3), -1, dtype=torch.int32)
        scratch = torch.zeros(8, dtype=torch.int32)
        unique, remapped = adapter.dedup_slots(indices, scratch)
        self.assertEqual(unique.numel(), 0)
        self.assertTrue((remapped == -1).all())
        self.assertTrue((scratch == 0).all())


class TestConvertKvIndexRef(unittest.TestCase):
    def test_mapping_and_length_masking(self):
        topk = torch.tensor([[[0, 6, 3, 9]]], dtype=torch.int32)  # [1, 1, 4]
        lens = torch.tensor([[2]], dtype=torch.int32)
        tables = torch.tensor([[5, 2, 7]], dtype=torch.int32)  # block_size 4
        out = fmla_utils.convert_kv_index_ref(topk, 4, lens, tables)
        # Columns >= 2 are -1; col 0: page 5 -> 20; col 1: 6 // 4 = 1 -> 2*4+2.
        self.assertEqual(out.tolist(), [[[20, 10, -1, -1]]])


def _physicalize_backend(*, page_size=128):
    backend = LowRatioCompressAscendBackendMixin.__new__(
        LowRatioCompressAscendBackendMixin
    )
    backend.page_size = page_size
    backend.forward_metadata = SimpleNamespace()
    return backend


class TestPhysicalizeControlFlow(unittest.TestCase):
    """``_dsv41_physicalize_cmp_indices`` picks the row organization by mode."""

    def _run(self, backend, topk, ratio, batch, lengths=None, page_table=None):
        fm = backend.forward_metadata
        if lengths is None:
            lengths = torch.full((topk.shape[0], 1), 3, dtype=torch.int32)
        if page_table is None:
            page_table = torch.arange(
                2 * int(batch.batch_size), dtype=torch.int32
            ).view(int(batch.batch_size), -1)
        setattr(fm, f"dsv41_cmp_topk_length_c{ratio}", lengths)
        setattr(fm, f"c{ratio}_page_table", page_table)
        calls = []
        with patch.object(fmla_utils, "convert_kv_index", lambda *a: calls.append(a)):
            backend._dsv41_physicalize_cmp_indices(topk, ratio, batch)
        return calls

    def test_decode_maps_one_row_per_request(self):
        backend = _physicalize_backend()
        topk = torch.zeros(4, 8, dtype=torch.int32)
        table = torch.arange(8, dtype=torch.int32).view(4, 2)
        batch = SimpleNamespace(
            batch_size=4,
            forward_mode=SimpleNamespace(is_target_verify=lambda: False),
        )
        calls = self._run(backend, topk, 2, batch, page_table=table)
        (idx, block_size, lens, tables) = calls[0]
        self.assertEqual(idx.shape, (4, 1, 8))
        self.assertIs(tables, table)
        self.assertEqual(block_size, 64)
        self.assertEqual(lens.shape, (4, 1))

    def test_fixed_width_verify_maps_the_batch_view(self):
        backend = _physicalize_backend()
        backend._dspark_ragged_verify_layout = lambda forward_batch: None
        topk = torch.zeros(6, 8, dtype=torch.int32)  # bs 2 * width 3
        table = torch.arange(4, dtype=torch.int32).view(2, 2)
        batch = SimpleNamespace(
            batch_size=2,
            forward_mode=SimpleNamespace(is_target_verify=lambda: True),
        )
        calls = self._run(backend, topk, 2, batch, page_table=table)
        (idx, _block_size, lens, tables) = calls[0]
        self.assertEqual(idx.shape, (2, 3, 8))
        self.assertEqual(lens.shape, (2, 3))
        self.assertIs(tables, table)

    def test_ragged_rows_gather_one_table_row_per_query(self):
        backend = _physicalize_backend()
        backend._dspark_ragged_verify_layout = lambda forward_batch: object()
        topk = torch.zeros(5, 8, dtype=torch.int32)
        table = torch.arange(12, dtype=torch.int32).view(3, 4)
        batch = SimpleNamespace(
            batch_size=3,
            forward_mode=SimpleNamespace(is_target_verify=lambda: True),
        )
        backend.forward_metadata.actual_seq_lengths_q_pa = torch.tensor(
            [0, 2, 2, 5], dtype=torch.int32
        )
        calls = self._run(backend, topk, 2, batch, page_table=table)
        (idx, _block_size, _lens, tables) = calls[0]
        self.assertEqual(idx.shape, (5, 1, 8))
        # cu_q [0, 2, 2, 5]: rows 0-1 -> request 0, rows 2-4 -> request 2.
        self.assertEqual(tables[:2].tolist(), table[0].expand(2, -1).tolist())
        self.assertEqual(tables[2:].tolist(), table[2].expand(3, -1).tolist())

    def test_extra_qlq_rows_get_zero_lengths(self):
        backend = _physicalize_backend()
        topk = torch.zeros(6, 8, dtype=torch.int32)
        lengths = torch.full((2, 1), 3, dtype=torch.int32)  # 4 rows short
        batch = SimpleNamespace(
            batch_size=2,
            forward_mode=SimpleNamespace(is_target_verify=lambda: False),
        )
        # Rows 2-5 are CP QLQ extras: cu_q covers only the two real query
        # rows, so the extras bucketize onto one dead table row past them.
        backend.forward_metadata.actual_seq_lengths_q_pa = torch.tensor(
            [0, 1, 2], dtype=torch.int32
        )
        calls = self._run(
            backend,
            topk,
            1,
            batch,
            lengths=lengths,
            page_table=torch.zeros(3, 2, dtype=torch.int32),
        )
        (_, _, lens, _) = calls[0]
        self.assertEqual(lens.reshape(-1).tolist(), [3, 3, 0, 0, 0, 0])


class TestFailFast(unittest.TestCase):
    def test_missing_modules_raise_with_build_hints(self):
        import importlib.util

        real = importlib.util.find_spec

        def fake(name, *a, **k):
            if name in ("flash_mla", "tilelang"):
                return None
            return real(name, *a, **k)

        with (
            patch.object(importlib.util, "find_spec", fake),
            self.assertRaisesRegex(ImportError, "flash_mla"),
        ):
            dsv4_backend._dsv41_flashmla_failfast()

    def test_present_modules_pass(self):
        dsv4_backend._dsv41_flashmla_failfast()


class TestStoreWrapper(unittest.TestCase):
    def test_store_passes_a_4d_view_and_int32_slots(self):
        store = MagicMock()
        values = torch.zeros(2, 512, dtype=torch.bfloat16)
        cache = torch.zeros(8, 128, 1, 288, dtype=torch.uint8)
        slots = torch.tensor([3, 5], dtype=torch.int64)
        with patch.object(store_module, "store_kv_cache", store):
            dsv41_flashmla_kv.store_flashmla_kv(values, cache, slots)
        (values_arg, cache_arg, slots_arg) = store.call_args.args
        self.assertIs(values_arg, values)
        self.assertEqual(tuple(cache_arg.shape), (8, 128, 1, 288))
        self.assertEqual(slots_arg.dtype, torch.int32)

    def test_store_lifts_a_2d_workspace_into_one_virtual_block(self):
        store = MagicMock()
        values = torch.zeros(2, 512, dtype=torch.bfloat16)
        cache = torch.zeros(4, 288, dtype=torch.uint8)
        with patch.object(store_module, "store_kv_cache", store):
            dsv41_flashmla_kv.store_flashmla_kv(values, cache, torch.zeros(2))
        (_, cache_arg, _) = store.call_args.args
        self.assertEqual(tuple(cache_arg.shape), (1, 4, 1, 288))


class TestPdLayoutTags(unittest.TestCase):
    def test_v41_sides_carry_generation_and_row_bytes(self):
        # A real (uninitialized) instance so the class's ``_npu_layout_tag``
        # runs; only the data attributes and arch35 layout selectors are
        # overridden for the CPU host.
        pool = dsv4_memory_pool.DSV4NPUTokenToKVPool.__new__(
            dsv4_memory_pool.DSV4NPUTokenToKVPool
        )
        pool.uniform_fp8 = False
        pool.compression_ratios = (0, 2)
        pool.qk_nope_head_dim = 448
        pool.qk_rope_head_dim = 64
        pool._is_v41_model = lambda: True
        pool.compressed_kv_layout = lambda ratio: NPUDSV4KVLayout.V41_CMP_FP4
        pool._window_kv_layout = lambda: NPUDSV4KVLayout.V41_SWA_FP8
        tag = dsv4_memory_pool.DSV4NPUTokenToKVPool.pd_kv_layout(pool)
        self.assertEqual(tag, "v41_fp8:528B,c2:v41_fp4:288B")


if __name__ == "__main__":
    unittest.main()
