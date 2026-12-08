"""Unit tests for the Ascend Mega-mHC -> next sublayer MXFP8 handoff."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.hardware_backend.npu.dsv4 import mxfp8_handoff
from sglang.srt.hardware_backend.npu.moe import deepgemm_prefill
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

_HIDDEN = 2048
_ROWS = 8


def _symmetric_buffer(rows=64, hidden=_HIDDEN):
    """The DeepGEMM-Ascend EP buffer regions MegaMoE loads."""
    return SimpleNamespace(
        x=torch.zeros(rows, hidden, dtype=torch.float8_e4m3fn),
        x_sf=torch.zeros(rows, hidden // 64, dtype=torch.int16),
        topk_idx=torch.full((rows, 2), -1, dtype=torch.int32),
        topk_weights=torch.zeros(rows, 2),
    )


def _moe(sym_buffer, *, provider="deepgemm", decode="fused_op"):
    return SimpleNamespace(
        experts=SimpleNamespace(
            dispatcher=SimpleNamespace(
                _mega_moe_symm_buffer=sym_buffer,
                moe_ascend_ops_config=SimpleNamespace(
                    fused_op_provider=provider, decode=decode
                ),
            )
        )
    )


def _fill_fp8(tensor, value):
    """Write raw fp8 bytes without asking the CPU for an fp8 arithmetic kernel."""
    tensor.view(torch.uint8).fill_(value)


class _HandoffOn(CustomTestCase):
    """Clears the cached vendor probe and forces the handoff on for one case."""

    def setUp(self):
        self.addCleanup(mxfp8_handoff.has_mega_mhc_fp8_output.cache_clear)
        mxfp8_handoff.has_mega_mhc_fp8_output.cache_clear()
        patcher = patch.object(
            mxfp8_handoff, "has_mega_mhc_fp8_output", return_value=True
        )
        patcher.start()
        self.addCleanup(patcher.stop)


class TestHandoffDestination(_HandoffOn):
    def test_mega_moe_destination_is_the_buffer_rows_megamoe_loads(self):
        sym_buffer = _symmetric_buffer()
        handoff = mxfp8_handoff.mega_moe_destination(_moe(sym_buffer), _ROWS)

        self.assertIsNotNone(handoff)
        self.assertTrue(handoff.routed)
        # Written in place, so the consumer reads the very bytes the kernel wrote
        # and no staging copy is left between the producer and MegaMoE.
        self.assertIs(handoff.buffer, sym_buffer)
        self.assertEqual(handoff.x_fp8.data_ptr(), sym_buffer.x.data_ptr())
        self.assertEqual(handoff.sf.data_ptr(), sym_buffer.x_sf.data_ptr())
        self.assertEqual(handoff.sf.shape, (_ROWS, _HIDDEN // 64))

    def test_destination_rejects_a_buffer_the_kernel_cannot_fill(self):
        cases = {
            # More rows than the registration has: MegaMoE would read other rows.
            "capacity": (_symmetric_buffer(), 65),
            # No local tokens: the empty rank has its own zeroed-row path.
            "empty": (_symmetric_buffer(), 0),
            # A uint8 registration would turn the fp8 payload into a numeric cast.
            "not_fp8": (
                SimpleNamespace(
                    x=torch.zeros(64, _HIDDEN, dtype=torch.uint8),
                    x_sf=torch.zeros(64, _HIDDEN // 64, dtype=torch.int16),
                ),
                8,
            ),
            # Scale words that do not span the hidden size the kernel packs.
            "sf_width": (
                SimpleNamespace(
                    x=torch.zeros(64, _HIDDEN, dtype=torch.float8_e4m3fn),
                    x_sf=torch.zeros(64, _HIDDEN // 128, dtype=torch.int16),
                ),
                8,
            ),
            # Hidden sizes the Mega-mHC kernel refuses outright.
            "hidden": (
                SimpleNamespace(
                    x=torch.zeros(64, 512, dtype=torch.float8_e4m3fn),
                    x_sf=torch.zeros(64, 8, dtype=torch.int16),
                ),
                8,
            ),
        }
        for name, (sym_buffer, rows) in cases.items():
            with self.subTest(name=name):
                self.assertIsNone(
                    mxfp8_handoff.mega_moe_destination(_moe(sym_buffer), rows)
                )

    def test_destination_requires_the_provider_that_reads_the_buffer(self):
        # Only the DeepGEMM provider stages through the symmetric buffer; the CANN
        # provider and the MC2 low-latency path pass activations as arguments, so
        # an epilogue written for them would fill rows nobody loads. The provider
        # owns staging for both phases, so `decode` must not gate it.
        cases = {
            "cann": dict(provider="cann", decode="fused_op"),
            "cann_low_latency": dict(provider="cann", decode="low_latency"),
        }
        for name, config in cases.items():
            with self.subTest(name=name):
                self.assertIsNone(
                    mxfp8_handoff.mega_moe_destination(
                        _moe(_symmetric_buffer(), **config), _ROWS
                    )
                )

    def test_destination_survives_a_low_latency_decode_setting(self):
        # With provider=deepgemm the fused op runs in both phases, so the decode
        # mode must not disable the handoff.
        sym_buffer = _symmetric_buffer()
        self.assertIsNotNone(
            mxfp8_handoff.mega_moe_destination(
                _moe(sym_buffer, provider="deepgemm", decode="low_latency"), _ROWS
            )
        )

    def test_destination_is_absent_until_the_buffer_is_registered(self):
        # The provider registers the buffer on the layer's first MoE call, so the
        # first forward of the process must quantize as before instead of failing.
        self.assertIsNone(
            mxfp8_handoff.mega_moe_destination(SimpleNamespace(experts=None), _ROWS)
        )

    def test_attention_destination_packs_scales_column_major(self):
        handoff = mxfp8_handoff.attention_destination(
            _ROWS, _HIDDEN, torch.device("cpu")
        )

        self.assertIsNotNone(handoff)
        self.assertFalse(handoff.routed)
        self.assertEqual(handoff.x_fp8.shape, (_ROWS, _HIDDEN))
        self.assertEqual(handoff.x_fp8.dtype, torch.float8_e4m3fn)
        # v41f_qkv_lora wants the activation SF MN-major.
        self.assertEqual(handoff.sf.stride(), (1, _ROWS))

    def test_attention_destination_rejects_shapes_the_kernel_cannot_take(self):
        device = torch.device("cpu")
        cases = {
            # The vendor strides require a row stride that is a multiple of four.
            "row_stride": (_ROWS - 1, _HIDDEN),
            "oversize": (mxfp8_handoff.MAX_HANDOFF_ROWS + 4, _HIDDEN),
            "hidden": (_ROWS, _HIDDEN + 64),
        }
        for name, (rows, hidden) in cases.items():
            with self.subTest(name=name):
                self.assertIsNone(
                    mxfp8_handoff.attention_destination(rows, hidden, device)
                )


class TestHandoffStash(CustomTestCase):
    def test_take_only_matches_the_rows_and_flavour_that_were_staged(self):
        rows = torch.zeros(_ROWS, _HIDDEN, dtype=torch.bfloat16)
        sym_buffer = _symmetric_buffer()
        routed = mxfp8_handoff.Mxfp8Handoff(
            _ROWS, sym_buffer.x[:_ROWS], sym_buffer.x_sf[:_ROWS], True, sym_buffer
        )
        mxfp8_handoff.stage(rows, routed)

        # A consumer that owns these rows and this buffer may skip its quantize.
        self.assertIs(mxfp8_handoff.take(rows, buffer=sym_buffer, routed=True), routed)
        # A different buffer, a different flavour, or a re-viewed tensor may not:
        # each would read bytes this producer never wrote.
        self.assertIsNone(
            mxfp8_handoff.take(rows, buffer=_symmetric_buffer(), routed=True)
        )
        self.assertIsNone(mxfp8_handoff.take(rows, routed=False))
        self.assertIsNone(mxfp8_handoff.take(rows.clone()))

    def test_take_rejects_a_stash_whose_row_count_no_longer_fits(self):
        rows = torch.zeros(_ROWS, _HIDDEN, dtype=torch.bfloat16)
        mxfp8_handoff.stage(
            rows,
            mxfp8_handoff.Mxfp8Handoff(
                _ROWS,
                torch.zeros(_ROWS, _HIDDEN, dtype=torch.float8_e4m3fn),
                torch.zeros(_ROWS, _HIDDEN // 64, dtype=torch.int16),
                True,
            ),
        )
        # e.g. a CP gather or DP alignment changed the row set after the producer.
        self.assertIsNone(mxfp8_handoff.take(rows[: _ROWS // 2]))


class TestVendorProbe(CustomTestCase):
    def test_the_probe_follows_the_installed_kernel_signature(self):
        def with_fp8(*, y_fp8=None, y_gemm_sf=None, y_routed_sf=None):
            pass

        def without_fp8(*, new_residual=None):
            pass

        cases = (
            (SimpleNamespace(mega_mhc=with_fp8), True),
            (SimpleNamespace(mega_mhc=without_fp8), False),
            (SimpleNamespace(), False),
        )
        self.addCleanup(mxfp8_handoff.has_mega_mhc_fp8_output.cache_clear)
        for provider, expected in cases:
            with (
                self.subTest(expected=expected),
                patch.dict("sys.modules", {"deep_gemm": provider}),
            ):
                mxfp8_handoff.has_mega_mhc_fp8_output.cache_clear()
                self.assertEqual(mxfp8_handoff.has_mega_mhc_fp8_output(), expected)

    def test_the_fallback_quantizer_uses_the_producers_scale_algorithm(self):
        # The Mega-mHC epilogue derives the E8M0 exponent with CEIL. A fallback
        # asking for the default algorithm would quantize the same rows to
        # different bytes depending on which path produced them.
        self.assertEqual(mxfp8_handoff.SCALE_ALG_CEIL, 1)
        with patch.object(mxfp8_handoff, "has_mega_mhc_fp8_output", return_value=True):
            self.assertEqual(
                mxfp8_handoff.fallback_scale_alg(), mxfp8_handoff.SCALE_ALG_CEIL
            )
        with patch.object(mxfp8_handoff, "has_mega_mhc_fp8_output", return_value=False):
            self.assertIsNone(mxfp8_handoff.fallback_scale_alg())


@unittest.skipUnless(hasattr(torch.ops, "npu"), "torch_npu is not installed")
class TestStageTileSkipsStagedRows(_HandoffOn):
    """`_stage_tile` must not re-quantize rows the Mega-mHC kernel already wrote."""

    def _run_stage(self, x, sym_buffer):
        rows, columns = x.shape
        quant = torch.zeros(rows, columns, dtype=torch.float8_e4m3fn)
        _fill_fp8(quant, 68)
        scales = torch.full((rows, columns // 32), 127, dtype=torch.uint8)
        with patch.object(
            torch.ops.npu,
            "npu_dynamic_mx_quant",
            return_value=(quant, scales),
            create=True,
        ) as quantize:
            topk_ids = torch.tensor([[1, 2]] * rows, dtype=torch.int32)
            topk_weights = torch.full((rows, 2), 0.5)
            deepgemm_prefill._stage_tile(x, topk_ids, topk_weights, sym_buffer)
        return quantize

    def test_staged_rows_skip_the_quantize_and_the_buffer_copies(self):
        x = torch.zeros(_ROWS, _HIDDEN, dtype=torch.bfloat16)
        sym_buffer = _symmetric_buffer()
        staged = mxfp8_handoff.mega_moe_destination(_moe(sym_buffer), _ROWS)
        self.assertIsNotNone(staged)
        mxfp8_handoff.stage(x, staged)
        # The producer's own bytes, which the consumer must leave alone.
        _fill_fp8(sym_buffer.x[:_ROWS], 9)
        sym_buffer.x_sf[:_ROWS].fill_(9)

        self._run_stage(x, sym_buffer)

        self.assertTrue(sym_buffer.x[:_ROWS].view(torch.uint8).eq(9).all())
        self.assertTrue(sym_buffer.x_sf[:_ROWS].eq(9).all())
        # Routing still travels: only the activation staging is skipped.
        self.assertTrue(sym_buffer.topk_idx[:_ROWS].eq(1).any(dim=1).all())
        self.assertTrue(sym_buffer.topk_weights[:_ROWS].eq(0.5).all())

    def test_short_rank_keeps_its_handoff_when_a_peer_needs_another_tile(self):
        x = torch.zeros(_ROWS, _HIDDEN, dtype=torch.bfloat16)
        sym_buffer = _symmetric_buffer(rows=_ROWS)
        staged = mxfp8_handoff.mega_moe_destination(_moe(sym_buffer), _ROWS)
        self.assertIsNotNone(staged)
        mxfp8_handoff.stage(x, staged)
        _fill_fp8(staged.x_fp8, 9)
        layer = SimpleNamespace(
            w13_weight=None,
            w13_weight_scale_inv=None,
            w2_weight=None,
            w2_weight_scale_inv=None,
        )
        config = SimpleNamespace(layer=layer, hidden_size=_HIDDEN, swiglu_limit=None)
        group = object()
        state = SimpleNamespace(
            tile_count=2,
            tile_barrier_group=group,
            buffer_capacity=_ROWS,
            topk_ids=torch.tensor([[1, 2]] * _ROWS, dtype=torch.int32),
            topk_weights=torch.full((_ROWS, 2), 0.5),
            low_latency=False,
        )
        calls = []

        def launch(out, _up, _down, buffer, **kwargs):
            calls.append((len(out), buffer.x.view(torch.uint8)[0, 0].item()))

        stream = SimpleNamespace(synchronize=lambda: None)
        npu = SimpleNamespace(current_stream=lambda _device: stream)
        vendor = SimpleNamespace(fp8_fp4_mega_moe=launch)
        with (
            patch.object(deepgemm_prefill, "get_deepgemm_ascend", return_value=vendor),
            patch.object(torch, "npu", npu, create=True),
            patch.object(deepgemm_prefill.dist, "barrier") as barrier,
            patch.object(
                torch.ops.npu,
                "npu_dynamic_mx_quant",
                create=True,
                side_effect=AssertionError("the first tile lost the MXFP8 handoff"),
            ),
        ):
            result = deepgemm_prefill.run_deepgemm_mega_moe(
                x, config, state, sym_buffer
            )

        self.assertEqual(result.shape, x.shape)
        self.assertEqual(calls, [(_ROWS, 9), (1, 0)])
        self.assertEqual(
            [call.kwargs["group"] for call in barrier.call_args_list], [group, group]
        )

    def test_unstaged_rows_still_quantize_into_the_buffer(self):
        # Every miss -- no producer, another buffer's handoff -- must keep the
        # ordinary path; a silent skip would feed MegaMoE stale bytes.
        x = torch.zeros(_ROWS, _HIDDEN, dtype=torch.bfloat16)
        sym_buffer = _symmetric_buffer()
        other = mxfp8_handoff.mega_moe_destination(_moe(_symmetric_buffer()), _ROWS)

        for name, staged in (("absent", None), ("other_buffer", other)):
            with self.subTest(name=name):
                if staged is not None:
                    mxfp8_handoff.stage(x, staged)
                _fill_fp8(sym_buffer.x, 9)
                sym_buffer.x_sf.fill_(9)

                self._run_stage(x, sym_buffer)

                self.assertTrue(sym_buffer.x[:_ROWS].view(torch.uint8).eq(68).all())
                self.assertTrue(sym_buffer.x_sf[:_ROWS].view(torch.uint8).eq(127).all())


class TestMegaMhcBoundaryDestination(CustomTestCase):
    """The boundary wrapper must send each flavour to its own scale slot."""

    def test_only_one_scale_destination_reaches_the_kernel(self):
        calls = {}

        def kernel(**kwargs):
            calls.update(kwargs)

        from sglang.kernels.ops.layernorm import mhc_mega

        rows, hidden = _ROWS, _HIDDEN
        args = dict(
            x=torch.zeros(rows, hidden, dtype=torch.bfloat16),
            residual=torch.zeros(rows, 4, hidden, dtype=torch.bfloat16),
            pre=torch.zeros(rows, 4),
            post=torch.zeros(rows, 4),
            comb=torch.zeros(rows, 4, 4),
            fn=torch.zeros(24, 4 * hidden),
            scale=torch.ones(3),
            base=torch.zeros(24),
            weight=torch.ones(hidden, dtype=torch.bfloat16),
            rms_eps=1e-6,
            hc_eps=1e-6,
            norm_eps=1e-6,
            sinkhorn_iters=1,
        )
        with patch.object(
            mhc_mega, "deep_gemm", SimpleNamespace(mega_mhc=kernel), create=True
        ):
            updated, normalized, stats = mhc_mega.mhc_mega_boundary(
                **args,
                y_fp8=torch.zeros(rows, hidden, dtype=torch.float8_e4m3fn),
                y_routed_sf=torch.zeros(rows, hidden // 64, dtype=torch.int16),
            )

        # Ascend MegaMoE shares the routed SF with its fused shared expert, and
        # the vendor kernel rejects a separate shared destination.
        self.assertIsNone(calls["y_gemm_sf"])
        self.assertIsNone(calls["y_shared_sf"])
        self.assertEqual(calls["shared_sf_block_m"], 0)
        self.assertEqual(calls["y_routed_sf"].shape, (rows, hidden // 64))
        self.assertEqual(updated.shape, args["residual"].shape)
        self.assertEqual(normalized.shape, args["x"].shape)
        self.assertEqual(len(stats), 3)


if __name__ == "__main__":
    unittest.main()
