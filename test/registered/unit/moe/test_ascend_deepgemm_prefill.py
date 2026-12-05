# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the DeepGEMM-Ascend provider boundary."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.moe import deepgemm_prefill, mega_moe
from sglang.srt.hardware_backend.npu.moe.config import (
    AscendOpsConfig,
    _validate_deepgemm_prefill,
)
from sglang.srt.layers.moe.token_dispatcher.ascend_ops import _MegaMoEState
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _checkpoint_layer():
    layer = torch.nn.Module()
    for prefix, n, k in (("w13", 128, 64), ("w2", 64, 64)):
        for suffix, cols in (("weight", k // 2), ("weight_scale_inv", k // 32)):
            tensor = torch.full((2, n, cols), 127, dtype=torch.uint8)
            setattr(
                layer,
                f"{prefix}_{suffix}",
                torch.nn.Parameter(tensor, requires_grad=False),
            )
    return layer


class TestDeepGemmPrefill(unittest.TestCase):
    def test_provider_is_opt_in_for_the_fused_prefill_mode(self):
        self.assertEqual(AscendOpsConfig().fused_op_provider, "cann")
        ops = AscendOpsConfig.from_json_str(
            '{"prefill":"fused_op","fused_op_provider":"deepgemm"}'
        )
        self.assertEqual(ops.fused_op_provider, "deepgemm")
        with self.assertRaisesRegex(ValueError, "prefill=fused_op"):
            AscendOpsConfig(fused_op_provider="deepgemm")
        ops = AscendOpsConfig(
            prefill="fused_op", decode="fused_op", fused_op_provider="deepgemm"
        )
        self.assertEqual(ops.decode, "fused_op")
        self.assertFalse(ops.deepgemm_prefill_tiling)
        with self.assertRaisesRegex(ValueError, "fused_op_provider=deepgemm"):
            AscendOpsConfig(deepgemm_prefill_tiling=True)
        with self.assertRaisesRegex(ValueError, "requires deepgemm_prefill_tiling"):
            AscendOpsConfig(deepgemm_prefill_double_buffer=True)
        with self.assertRaisesRegex(ValueError, "must be a JSON boolean"):
            AscendOpsConfig.from_json_str('{"deepgemm_prefill_double_buffer": 1}')
        ops = AscendOpsConfig.from_json_str(
            '{"prefill":"fused_op","fused_op_provider":"deepgemm",'
            '"deepgemm_prefill_tiling":true,"deepgemm_prefill_double_buffer":true}'
        )
        self.assertTrue(ops.deepgemm_prefill_double_buffer)

    def test_workers_that_can_switch_to_decode_are_rejected(self):
        for mode, switchable in (("null", False), ("prefill", True)):
            with (
                self.subTest(mode=mode, switchable=switchable),
                self.assertRaisesRegex(ValueError, "fixed PD Prefill worker"),
            ):
                _validate_deepgemm_prefill(
                    SimpleNamespace(
                        disaggregation_mode=mode, enable_pd_role_switch=switchable
                    )
                )

    def test_requires_packed_mxfp4_experts_at_startup(self):
        view = SimpleNamespace(
            disaggregation_mode="prefill",
            enable_pd_role_switch=False,
            speculative_algorithm=None,
            disable_prefill_cuda_graph=True,
            disable_overlap_schedule=True,
            enable_single_batch_overlap=False,
            enable_two_batch_overlap=False,
            enable_eplb=False,
            ep_dispatch_algorithm="static",
            enable_deterministic_inference=False,
            enable_memory_saver=False,
            weight_cache_mode="off",
            nnodes=1,
            pp_size=1,
            attn_cp_size=1,
            tp_size=8,
            attn_dp_size=8,
            ep_size=8,
        )
        model = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["DeepseekV4ForCausalLM"]),
            is_fp4_experts=True,
        )
        # Only the checkpoint metadata is needed for this CPU test.
        model_overrides = SimpleNamespace(model_config_of=lambda _view: model)
        with patch.dict(
            sys.modules, {"sglang.srt.arg_groups.model_override_base": model_overrides}
        ):
            with envs.SGLANG_DSV4_FP4_DEQUANT.override(False):
                _validate_deepgemm_prefill(view)
                model.is_fp4_experts = False
                with self.assertRaisesRegex(ValueError, "packed MXFP4 routed experts"):
                    _validate_deepgemm_prefill(view)
            model.is_fp4_experts = True
            with (
                envs.SGLANG_DSV4_FP4_DEQUANT.override(True),
                self.assertRaisesRegex(ValueError, "SGLANG_DSV4_FP4_DEQUANT"),
            ):
                _validate_deepgemm_prefill(view)

    def test_packs_checkpoint_bytes_and_keeps_parameter_ownership(self):
        layer = _checkpoint_layer()
        old_weight = layer.w13_weight

        def pack(gate_up, down):
            self.assertEqual(gate_up[0].dtype, torch.int8)
            self.assertEqual(gate_up[1].dtype, torch.int16)
            self.assertEqual(gate_up[1].shape, (2, 128, 1))
            self.assertEqual(down[1].shape, (2, 64, 1))
            return tuple(t.clone() for t in gate_up), tuple(t.clone() for t in down)

        with patch.object(
            deepgemm_prefill,
            "get_deepgemm_ascend",
            return_value=SimpleNamespace(transform_weights_for_mega_moe=pack),
        ):
            deepgemm_prefill.prepare_deepgemm_prefill_weights(layer, up_first=False)
            self.assertIs(layer.w13_weight, old_weight)
            self.assertEqual(layer.w13_weight_scale_inv.dtype, torch.int16)
            self.assertIn("Online weight updates", layer._derived_weight_cache_error)
            with self.assertRaisesRegex(RuntimeError, "only be packed once"):
                deepgemm_prefill.prepare_deepgemm_prefill_weights(layer, up_first=False)

    def test_stages_live_rows_and_preserves_the_unused_capacity(self):
        x = torch.ones(2, 64, dtype=torch.bfloat16)
        quant = torch.full_like(x, 3)
        scales = torch.tensor([[[127, 128]], [[130, 131]]], dtype=torch.uint8)
        state = _MegaMoEState(
            group=None,
            buffer_capacity=4,
            topk_ids=torch.tensor([[1, 2], [3, 4]]),
            topk_weights=torch.tensor([[0.25, 0.75], [0.125, 0.875]]),
        )
        sym_buffer = SimpleNamespace(
            x=torch.zeros(4, 64),
            x_sf=torch.zeros(4, 1, dtype=torch.int16),
            topk_idx=torch.full((4, 2), -1, dtype=torch.int32),
            topk_weights=torch.zeros(4, 2),
        )
        with (
            patch.object(
                torch.ops.npu,
                "npu_dynamic_mx_quant",
                return_value=(quant, scales),
                create=True,
            ),
            patch.object(
                deepgemm_prefill,
                "get_deepgemm_ascend",
                return_value=SimpleNamespace(
                    fp8_fp4_mega_moe=lambda output, *_args, **_kwargs: output.fill_(5)
                ),
            ),
        ):
            result = deepgemm_prefill.run_deepgemm_mega_moe(
                x,
                SimpleNamespace(
                    hidden_size=64, layer=_checkpoint_layer(), swiglu_limit=10.0
                ),
                state,
                sym_buffer,
            )
        torch.testing.assert_close(result, torch.full_like(x, 5))
        torch.testing.assert_close(sym_buffer.x[:2], quant.float())
        torch.testing.assert_close(
            sym_buffer.x_sf[:2], scales.view(torch.int16).view(2, 1)
        )
        torch.testing.assert_close(sym_buffer.topk_idx[:2], state.topk_ids.int())
        torch.testing.assert_close(sym_buffer.topk_weights[:2], state.topk_weights)
        self.assertTrue(sym_buffer.topk_idx[2:].eq(-1).all())

    def test_empty_rank_still_calls_the_provider_with_an_ignored_route(self):
        layer = _checkpoint_layer()
        sym_buffer = SimpleNamespace(
            x=torch.ones(4, 64),
            x_sf=torch.ones(4, 1, dtype=torch.int16),
            topk_idx=torch.ones(4, 2, dtype=torch.int32),
            topk_weights=torch.ones(4, 2),
        )

        def run(output, gate_up, down, buffer, *, activation_clamp, low_latency):
            self.assertIs(buffer, sym_buffer)
            self.assertEqual(output.shape, (1, 64))
            self.assertTrue((buffer.topk_idx[0] == -1).all())
            self.assertTrue((buffer.topk_weights[0] == 0).all())
            self.assertTrue((buffer.x[0] == 0).all())
            self.assertTrue((buffer.x_sf[0] == 0).all())
            self.assertEqual(activation_clamp, 10.0)
            self.assertFalse(low_latency)

        with patch.object(
            deepgemm_prefill,
            "get_deepgemm_ascend",
            return_value=SimpleNamespace(fp8_fp4_mega_moe=run),
        ) as provider:
            out = deepgemm_prefill.run_deepgemm_mega_moe(
                torch.empty(0, 64, dtype=torch.bfloat16),
                SimpleNamespace(hidden_size=64, layer=layer, swiglu_limit=10.0),
                _MegaMoEState(
                    group=None,
                    buffer_capacity=4,
                    topk_ids=torch.empty(0, 2, dtype=torch.int32),
                    topk_weights=torch.empty(0, 2),
                ),
                sym_buffer,
            )
        provider.assert_called_once()
        self.assertEqual(out.shape, (0, 64))

    def test_tiles_share_workspace_and_idle_tiles_preserve_live_output(self):
        rows_per_tile = 3
        x = torch.arange(5, dtype=torch.bfloat16)[:, None].expand(-1, 64).contiguous()
        ids = torch.arange(5, dtype=torch.int32)[:, None]
        host_group = object()
        state = SimpleNamespace(
            tile_count=4,
            tile_cpu_group=host_group,
            double_buffer=False,
            buffer_capacity=rows_per_tile,
            low_latency=False,
            topk_ids=ids,
            topk_weights=torch.ones_like(ids, dtype=torch.float32),
        )
        buffer = SimpleNamespace(
            x=torch.empty(3, 64, dtype=torch.bfloat16),
            x_sf=torch.empty(3, 1, dtype=torch.int16),
            topk_idx=torch.empty(3, 1, dtype=torch.int32),
            topk_weights=torch.empty(3, 1),
        )
        events = []
        idle_outputs = []

        def launch(output, _gate_up, _down, workspace, **_kwargs):
            self.assertIs(workspace, buffer)
            count = output.shape[0]
            events.append(workspace.topk_idx[:count, 0].tolist())
            if workspace.topk_idx[0, 0] == -1:
                idle_outputs.append(output.data_ptr())
                output.fill_(-42)
            else:
                output.copy_(workspace.x[:count])

        def barrier(*, group):
            self.assertIs(group, host_group)
            events.append("peers done")

        stream = SimpleNamespace(synchronize=lambda: events.append("device done"))
        with (
            patch.object(
                torch.ops.npu,
                "npu_dynamic_mx_quant",
                create=True,
                side_effect=lambda z, **_: (
                    z,
                    torch.zeros(len(z), 1, dtype=torch.int16),
                ),
            ),
            patch.object(
                torch,
                "npu",
                SimpleNamespace(current_stream=lambda _: stream),
                create=True,
            ),
            patch.object(deepgemm_prefill.dist, "barrier", side_effect=barrier),
            patch.object(
                deepgemm_prefill,
                "get_deepgemm_ascend",
                return_value=SimpleNamespace(fp8_fp4_mega_moe=launch),
            ),
        ):
            result = deepgemm_prefill.run_deepgemm_mega_moe(
                x,
                SimpleNamespace(
                    hidden_size=64, layer=_checkpoint_layer(), swiglu_limit=10
                ),
                state,
                buffer,
            )
        torch.testing.assert_close(result, x, rtol=0, atol=0)
        expected = []
        for tile_ids in ([0, 1, 2], [3, 4], [-1], [-1]):
            expected.extend((tile_ids, "device done", "peers done"))
        self.assertEqual(events, expected)
        self.assertEqual(len(set(idle_outputs)), 1)

    def test_double_buffer_fences_each_pair_and_the_last_tile(self):
        host_group = object()
        primary, secondary = object(), object()
        registered = mega_moe._BufferRegistration(primary, {}, 3, "deepgemm")
        events = []

        def launch(out, _gate_up, _down, workspace, **_kwargs):
            events.append("primary" if workspace is primary else "secondary")
            out.fill_(len(events))

        def fence(*, group):
            self.assertIs(group, host_group)
            events.append("peers done")

        stream = SimpleNamespace(synchronize=lambda: events.append("device done"))
        with (
            patch.object(
                torch,
                "npu",
                SimpleNamespace(current_stream=lambda _: stream),
                create=True,
            ),
            patch.object(deepgemm_prefill.dist, "barrier", side_effect=fence),
            patch.object(deepgemm_prefill, "_stage_tile") as stage,
            patch.object(mega_moe, "_get_buffer_registration", return_value=registered),
            patch.object(
                deepgemm_prefill, "allocate_secondary_workspace", return_value=secondary
            ) as allocate_secondary,
            patch.object(
                deepgemm_prefill,
                "get_deepgemm_ascend",
                return_value=SimpleNamespace(fp8_fp4_mega_moe=launch),
            ),
        ):
            layer = _checkpoint_layer()
            layer._deepgemm_prefill_weights_ready = True
            config = SimpleNamespace(
                hidden_size=64,
                layer=layer,
                swiglu_limit=10,
                activation="silu",
                gemm1_alpha=None,
                gemm1_clamp_limit=None,
            )
            for rows, tiles, expected_workspaces, expected_events in (
                (3, 1, [primary], ["primary"]),
                (
                    5,
                    3,
                    [primary, secondary, primary],
                    [
                        "primary",
                        "secondary",
                        "device done",
                        "peers done",
                        "primary",
                        "device done",
                        "peers done",
                    ],
                ),
                (
                    0,
                    2,
                    [primary, secondary],
                    ["primary", "secondary", "device done", "peers done"],
                ),
            ):
                with self.subTest(rows=rows, tiles=tiles):
                    ids = torch.arange(rows, dtype=torch.int32)[:, None]
                    state = SimpleNamespace(
                        buffer_capacity=3,
                        tile_count=tiles,
                        tile_cpu_group=host_group,
                        provider="deepgemm",
                        double_buffer=True,
                        low_latency=False,
                        topk_ids=ids,
                        topk_weights=torch.ones(rows, 1),
                    )
                    out = mega_moe.run_mega_moe(
                        torch.zeros(rows, 64, dtype=torch.bfloat16),
                        config,
                        state,
                    )
                    self.assertEqual(out.shape, (rows, 64))
                    if rows == 5:
                        self.assertTrue(out[:3].eq(1).all())
                        self.assertTrue(out[3:].eq(2).all())
                    self.assertEqual(events, expected_events)
                    self.assertEqual(
                        [call.args[-1] for call in stage.call_args_list],
                        expected_workspaces,
                    )
                    if tiles == 1:
                        allocate_secondary.assert_not_called()
                    else:
                        allocate_secondary.assert_called_once_with(primary)
                    events.clear()
                    stage.reset_mock()

    def test_secondary_workspace_uses_primary_geometry_and_rejects_overlap(self):
        group = object()
        primary = Mock(
            group=group,
            num_experts=16,
            num_max_tokens_per_rank=4096,
            num_topk=2,
            hidden=64,
            intermediate_hidden=128,
            num_shared_experts=1,
            num_bytes=1024,
            buffer=SimpleNamespace(data_ptr=lambda: 1024),
        )
        secondary = SimpleNamespace(
            num_bytes=1024, buffer=SimpleNamespace(data_ptr=lambda: 2048)
        )
        allocate = Mock(return_value=secondary)
        with patch.object(
            deepgemm_prefill,
            "get_deepgemm_ascend",
            return_value=SimpleNamespace(SymmBuffer=allocate),
        ):
            self.assertIs(
                deepgemm_prefill.allocate_secondary_workspace(primary), secondary
            )
            allocate.assert_called_once_with(
                group,
                num_experts=16,
                num_max_tokens_per_rank=4096,
                num_topk=2,
                hidden=64,
                intermediate_hidden=128,
                num_shared_experts=1,
            )
            secondary.buffer.data_ptr = lambda: 2000
            with self.assertRaisesRegex(RuntimeError, "workspaces overlap"):
                deepgemm_prefill.allocate_secondary_workspace(primary)

    def test_model_parallel_teardown_releases_both_workspaces(self):
        events = []
        group = Mock()
        primary = SimpleNamespace(destroy=lambda: events.append("primary"))
        secondary = SimpleNamespace(destroy=lambda: events.append("secondary"))
        buffers = {}
        resources = SimpleNamespace(buffers={mega_moe._BUFFER_NAME: buffers})
        config = SimpleNamespace(
            num_experts=16, hidden_size=64, intermediate_size_per_partition=128
        )
        state = SimpleNamespace(
            group=group,
            buffer_capacity=4096,
            provider="deepgemm",
            topk_ids=torch.empty(1, 2),
        )
        with (
            patch.object(mega_moe, "get_buffer", return_value=buffers) as get_buffer,
            patch.object(torch.distributed, "get_rank", return_value=0),
            patch.object(
                deepgemm_prefill,
                "get_deepgemm_ascend",
                return_value=SimpleNamespace(SymmBuffer=Mock(return_value=primary)),
            ),
            patch.object(mega_moe, "get_resources", return_value=resources),
            patch.object(
                torch,
                "npu",
                SimpleNamespace(synchronize=lambda: events.append("device done")),
                create=True,
            ),
        ):
            for _ in range(2):
                layer = SimpleNamespace(dispatcher=SimpleNamespace())
                for _ in range(2):
                    registration = mega_moe._get_buffer_registration(
                        layer,
                        torch.empty(1, 64),
                        config,
                        state,
                        4,
                        torch.float8_e4m3fn,
                        True,
                    )
                    self.assertIs(registration, buffers[group])
            registration.secondary = secondary
            self.assertEqual(get_buffer.call_count, 2)
            mega_moe.destroy_mega_moe_buffers()
            mega_moe.destroy_mega_moe_buffers()
        self.assertEqual(events, ["device done", "secondary", "primary"])
        self.assertEqual(buffers, {})
        self.assertIsNone(registration.handle)
        self.assertIsNone(registration.secondary)


if __name__ == "__main__":
    unittest.main()
