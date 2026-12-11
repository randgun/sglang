# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the DeepGEMM-Ascend provider boundary."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.moe import deepgemm_pod, deepgemm_prefill, mega_moe
from sglang.srt.hardware_backend.npu.moe.config import (
    AscendOpsConfig,
    _validate_deepgemm_prefill,
)
from sglang.srt.hardware_backend.npu.moe.mega_moe import run_mega_moe
from sglang.srt.layers import dp_attention
from sglang.srt.layers.moe.token_dispatcher.ascend_ops import _MegaMoEState
from sglang.srt.model_executor.forward_mode import ForwardMode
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

    def test_pod_dp_consensus_checks_each_batch_once(self):
        class CountingRows(list):
            scans = 0

            def count(self, value):
                self.scans += 1
                return super().count(value)

        dp = dp_attention._DpGatheredBufferWrapper
        names = (
            "_global_dp_buffer_len",
            "_local_dp_buffer_len",
            "_dp_max_padding",
            "_global_num_tokens",
            "_global_num_tokens_gpu",
            "_uniform_token_rows",
        )
        uniform = CountingRows([32] * 32)
        mixed = CountingRows([64] * 31 + [32])
        with patch.multiple(dp, **{name: getattr(dp, name) for name in names}):
            for rows, expected in ((uniform, 32), (mixed, None), (uniform, 32)):
                dp.set_dp_buffer_len(sum(rows), rows[0], False, rows)
                self.assertIsNone(dp_attention.get_uniform_dp_token_rows(64))
                for _ in range(3):
                    self.assertEqual(
                        dp_attention.get_uniform_dp_token_rows(32), expected
                    )
        self.assertEqual((uniform.scans, mixed.scans), (2, 1))

    def test_pod_route_uses_only_a_common_decode_bucket(self):
        v0 = deepgemm_pod.DecodePodRoute(object(), "v0", True)
        v5 = deepgemm_pod.DecodePodRoute(object(), "v5", True)
        routes = {32: v0, 512: v5}
        for ep_size in (32, 64):
            mixed = [512] * (ep_size - 1) + [32]
            for rows, counts, mode, expected in (
                (32, [32] * ep_size, ForwardMode.DECODE, v0),
                (512, [512] * ep_size, ForwardMode.TARGET_VERIFY, v5),
                (512, [512] * ep_size, ForwardMode.IDLE, v5),
                (512, mixed, ForwardMode.TARGET_VERIFY, None),
                (32, mixed, ForwardMode.TARGET_VERIFY, None),
                (512, [512] * (ep_size // 2), ForwardMode.DECODE, None),
                (32, None, ForwardMode.DECODE, None),
                (192, [192] * ep_size, ForwardMode.DECODE, None),
                (32, [32] * ep_size, ForwardMode.EXTEND, None),
            ):
                with (
                    self.subTest(ep=ep_size, rows=rows, mode=mode, expected=expected),
                    patch.object(
                        dp_attention._DpGatheredBufferWrapper,
                        "_global_num_tokens",
                        counts,
                    ),
                    patch.object(
                        dp_attention._DpGatheredBufferWrapper,
                        "_uniform_token_rows",
                        None,
                    ),
                ):
                    self.assertIs(
                        deepgemm_pod.select_decode_pod_route(
                            routes, rows, mode, ep_size
                        ),
                        expected,
                    )

    def test_pod_ep32_route_config_maps_rows_to_an_explicit_backend(self):
        self.assertEqual(deepgemm_pod._parse_routes({}, "ep32_routes"), {})
        self.assertEqual(
            deepgemm_pod._parse_routes({"32": "v0", "1024": "v5"}, "ep32_routes"),
            {32: "v0", 1024: "v5"},
        )
        for config in ({"0": "v0"}, {"4097": "v5"}, {"32": "auto"}, {"3.5": "v5"}):
            with self.subTest(config=config), self.assertRaises(ValueError):
                deepgemm_pod._parse_routes(config, "ep32_routes")

    def test_pod_keeps_physical_slots_for_both_expert_layouts(self):
        from sglang.srt.layers.moe.token_dispatcher import ascend_ops

        topology = {
            "rank_hosts": [rank // 8 for rank in range(32)],
            "union_port_ids": [rank // 8 + 10 for rank in range(32)],
            "ep32_routes": {"32": "v0", "512": "v5", "2048": "v5"},
        }
        parallel = SimpleNamespace(
            moe_ep_group=SimpleNamespace(world_size=32),
            attn_dp_size=32,
            attn_tp_size=1,
            attn_cp_size=1,
            attn_dp_rank=0,
        )
        for physical in (384, 416):
            dispatcher = Mock(spec=ascend_ops.AscendOpsDispatcher)
            dispatcher.ep_size = 32
            dispatcher.ep_rank = 0
            dispatcher._fused_group = object()
            dispatcher._fused_buffer_capacity = 4096
            dispatcher._fused_decode_capacity = 1024
            dispatcher.moe_ascend_ops_config = AscendOpsConfig(
                prefill="fused_op", decode="fused_op", fused_op_provider="deepgemm"
            )
            config = SimpleNamespace(
                num_experts=physical,
                top_k=6,
                hidden_size=5120,
                intermediate_size_per_partition=2304,
            )
            layer = SimpleNamespace(
                _fuse_ascend_shared_expert=True,
                config=SimpleNamespace(n_routed_experts=384),
                experts=SimpleNamespace(
                    dispatcher=dispatcher, moe_runner_config=config
                ),
            )
            model = SimpleNamespace(modules=lambda: [layer])
            normal = object()
            routes = {512: deepgemm_pod.DecodePodRoute(object(), "v5", True)}
            with (
                self.subTest(physical=physical),
                patch("sglang.srt.runtime_context.get_parallel", return_value=parallel),
                patch.object(deepgemm_pod, "_pod_supported_on_all_ranks", return_value=True),
                patch.object(
                    mega_moe,
                    "prepare_deepgemm_pod_workspace",
                    return_value=(normal, routes),
                ) as prepare,
            ):
                deepgemm_pod.prepare_decode_pod(model, "cpu", topology)
                prepare.assert_called_once_with(
                    dispatcher._fused_group,
                    "cpu",
                    config,
                    4096,
                    {32: "v0", 512: "v5"},
                    topology["rank_hosts"],
                    topology["union_port_ids"],
                )
                self.assertIs(dispatcher._deepgemm_pod_routes, routes)

    def test_pod_ep64_replicas_require_an_explicit_bucket_map(self):
        config = SimpleNamespace(
            num_experts=448,
            top_k=6,
            hidden_size=5120,
            intermediate_size_per_partition=2304,
        )
        self.assertEqual(
            deepgemm_pod._routes_for_layer(64, 384, config, None, 1024), {}
        )
        self.assertEqual(
            deepgemm_pod._routes_for_layer(64, 384, config, {512: "v5"}, 1024),
            {512: "v5"},
        )

    def test_pod_ep32_topology_uses_four_groups_of_eight(self):
        mapping = [rank // 8 for rank in range(32)]
        deepgemm_pod._check_topology_mapping(mapping, 32, "rank_hosts")
        with self.assertRaises(ValueError):
            deepgemm_pod._check_topology_mapping(mapping[:-1] + [4], 32, "rank_hosts")

    def test_pod_workspace_prepares_and_consumes_the_selected_handle(self):
        events = []

        class Buffer:
            def __init__(
                self, group, *, num_max_tokens_per_rank, union_sync=None, **kwargs
            ):
                self.layout = union_sync
                events.append(("allocate", union_sync, num_max_tokens_per_rank))

            def prepare_combine_urma(self, rank_hosts):
                events.append(("prepare", self.layout, rank_hosts))

        group = Mock()
        group.rank.return_value = 0
        provider = SimpleNamespace(SymmBuffer=Buffer)
        config = SimpleNamespace(
            num_experts=384,
            top_k=6,
            hidden_size=5120,
            intermediate_size_per_partition=2304,
        )
        policies = {32: "v0", 512: "v5", 1024: "v5"}
        hosts = [rank // 8 for rank in range(32)]
        ports = [host + 20 for host in hosts]
        with (
            patch.object(
                deepgemm_prefill, "get_deepgemm_ascend", return_value=provider
            ),
            patch.object(deepgemm_prefill, "require_deepgemm_shared_expert"),
            patch.object(mega_moe, "get_buffer", return_value={}),
        ):
            base, v5_routes = mega_moe.prepare_deepgemm_pod_workspace(
                group, "cpu", config, 4096, {512: "v5", 1024: "v5"}, hosts, ports
            )
            reused_base, routes = mega_moe.prepare_deepgemm_pod_workspace(
                group, "cpu", config, 4096, policies, hosts, ports
            )
            _, reused_routes = mega_moe.prepare_deepgemm_pod_workspace(
                group, "cpu", config, 4096, policies, hosts, ports
            )
            with self.assertRaisesRegex(ValueError, "URMA host mapping"):
                mega_moe.prepare_deepgemm_pod_workspace(
                    group, "cpu", config, 4096, policies, hosts[::-1], ports
                )
        self.assertEqual(
            events,
            [
                ("allocate", None, 4096),
                ("allocate", "v5", 1024),
                ("prepare", "v5", hosts),
                ("prepare", None, hosts),
            ],
        )
        self.assertIs(reused_base, base)
        self.assertIs(v5_routes[512].buffer, routes[512].buffer)
        self.assertIs(reused_routes[512].buffer, routes[512].buffer)
        self.assertIs(routes[32].buffer, base)
        self.assertIs(routes[512].buffer, routes[1024].buffer)
        state = SimpleNamespace(pod_route=routes[512])
        layer = SimpleNamespace(dispatcher=SimpleNamespace(_mega_moe_symm_buffer=base))
        selected = mega_moe._get_symm_buffer(layer, None, None, state, None, None, True)
        self.assertIs(selected, routes[512].buffer)
        group._get_backend.assert_called_once_with(torch.device("cpu"))

    def test_pod_capability_uses_the_least_capable_ep_rank(self):
        group = object()
        seen = []

        def remote_rank_disallows_pod(vote, *, op, group):
            seen.append((vote.item(), op, group))
            vote.zero_()

        with (
            patch.object(deepgemm_prefill, "get_deepgemm_ascend",
                         return_value=SimpleNamespace(get_num_sms=lambda: 32)),
            patch.object(deepgemm_prefill, "get_deepgemm_mte_num_ai_cores", return_value=None),
            patch.object(deepgemm_pod.dist, "all_reduce", side_effect=remote_rank_disallows_pod),
        ):
            self.assertFalse(deepgemm_pod._pod_supported_on_all_ranks(group, "cpu"))
        self.assertEqual(seen, [(1, deepgemm_pod.dist.ReduceOp.MIN, group)])

    def test_mte_core_override_requires_provider_support_and_valid_geometry(self):
        def launch(*, num_ai_cores=None):
            """Launch MegaMoE with optional num_ai_cores."""

        provider = SimpleNamespace(
            get_num_sms=lambda: 28,
            fp8_fp4_mega_moe=launch,
            _C=SimpleNamespace(fp8_fp4_mega_moe=launch),
        )
        resolve = deepgemm_prefill.get_deepgemm_mte_num_ai_cores
        self.addCleanup(resolve.cache_clear)
        with patch.object(deepgemm_prefill, "get_deepgemm_ascend", return_value=provider):
            for requested in (0, 20, 28, 27, 30):
                resolve.cache_clear()
                with (
                    self.subTest(requested=requested),
                    envs.SGLANG_NPU_DEEPGEMM_MEGA_MOE_NUM_AI_CORES.override(requested),
                ):
                    if requested in (27, 30):
                        with self.assertRaises(ValueError):
                            resolve()
                    else:
                        self.assertEqual(resolve(), requested or None)

    def test_mega_mhc_gate_reuses_the_routed_output_views(self):
        from sglang.srt.layers.moe import mega_gate

        rows = torch.empty((32, 5120), dtype=torch.bfloat16)
        buffer = SimpleNamespace(
            topk_idx=torch.empty((64, 6), dtype=torch.int64),
            topk_weights=torch.empty((64, 6)),
        )
        layer = SimpleNamespace(
            _fuse_ascend_shared_expert=True,
            is_hash=False,
            routed_scaling_factor=1.5,
            gate=SimpleNamespace(
                weight=SimpleNamespace(shape=(384, 5120)),
                e_score_correction_bias_vl=None,
                e_score_correction_bias=None,
            ),
            config=SimpleNamespace(num_experts_per_tok=6),
            topk=SimpleNamespace(routing_inputs=lambda: (None, None)),
        )
        batch = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY)
        mask = torch.ones(32, dtype=torch.bool)
        routing_type = Mock()
        with (
            patch.object(mega_gate, "should_use_mega_gate", return_value=True),
            patch.object(mega_gate, "_captures_routed_experts", return_value=False),
            patch.object(mega_gate, "routing_simulation_enabled", return_value=False) as simulation,
            patch.object(mega_gate, "_gate_row_masks", return_value=(mask, None)),
            patch.object(mega_gate, "get_parallel", return_value=SimpleNamespace(moe_ep_rank=3)),
            patch.object(deepgemm_prefill, "get_deepgemm_ascend",
                         return_value=SimpleNamespace(MegaMhcGateRouting=routing_type)),
        ):
            self.assertIs(
                mega_gate.prepare_mega_mhc_gate(layer, rows, buffer, batch),
                routing_type.return_value,
            )
            args, kwargs = routing_type.call_args
            self.assertEqual(args, (layer.gate.weight, 6))
            self.assertEqual(kwargs["routed_scaling_factor"], 1.5)
            self.assertEqual(kwargs["ep_rank"], 3)
            self.assertIs(kwargs["mask"], mask)
            for out, backing in zip(kwargs["out"], (buffer.topk_idx, buffer.topk_weights)):
                self.assertEqual(out.shape, (32, 6))
                self.assertEqual(out.data_ptr(), backing.data_ptr())

            simulation.return_value = True
            self.assertIsNone(mega_gate.prepare_mega_mhc_gate(layer, rows, buffer, batch))
            simulation.return_value = False
            layer.is_hash = True
            self.assertIsNone(mega_gate.prepare_mega_mhc_gate(layer, rows, buffer, batch))
            self.assertIsNone(mega_gate.prepare_mega_mhc_gate(layer, rows[:16], buffer, batch))
        routing_type.assert_called_once()

    def test_pod_urma_keyword_reaches_the_vendor_only_for_a_selected_route(self):
        x = torch.empty((32, 8), dtype=torch.bfloat16)
        layer = SimpleNamespace(
            w13_weight=None,
            w13_weight_scale_inv=None,
            w2_weight=None,
            w2_weight_scale_inv=None,
        )
        config = SimpleNamespace(layer=layer, hidden_size=8, swiglu_limit=10)
        state = SimpleNamespace(
            tile_count=1,
            tile_barrier_group=None,
            topk_ids=None,
            topk_weights=None,
            low_latency=True,
            pod_route=None,
        )
        native = Mock()
        buffer = object()
        with (
            patch.object(deepgemm_prefill, "_stage_tile"),
            patch.object(deepgemm_prefill, "get_deepgemm_mte_num_ai_cores", return_value=20),
            patch.object(
                deepgemm_prefill,
                "get_deepgemm_ascend",
                return_value=SimpleNamespace(fp8_fp4_mega_moe=native),
            ),
        ):
            deepgemm_prefill.run_deepgemm_mega_moe(x, config, state, buffer)
            self.assertNotIn("combine_urma", native.call_args.kwargs)
            self.assertEqual(native.call_args.kwargs["num_ai_cores"], 20)
            state.pod_route = deepgemm_pod.DecodePodRoute(buffer, "v0", False)
            deepgemm_prefill.run_deepgemm_mega_moe(x, config, state, buffer)
        self.assertIs(native.call_args.args[3], buffer)
        self.assertTrue(native.call_args.kwargs["combine_urma"])
        self.assertNotIn("num_ai_cores", native.call_args.kwargs)
        self.assertTrue(native.call_args.kwargs["low_latency"])

    def test_shared_expert_fusion_is_default_on_prefill_and_opt_in_on_decode(self):
        modes = (
            ("deepgemm", "low_latency", False, True),
            ("deepgemm", "low_latency", True, True),
            ("deepgemm", "fused_op", False, False),
            ("deepgemm", "fused_op", True, True),
            ("cann", "fused_op", True, False),
            ("cann", "low_latency", True, False),
        )
        flag = envs.SGLANG_OPT_DEEPGEMM_DECODE_SHARED_EXPERT
        for provider, decode, enabled, expected in modes:
            with (
                self.subTest(provider=provider, decode=decode, enabled=enabled),
                flag.override(enabled),
            ):
                mode = AscendOpsConfig(
                    prefill="fused_op", decode=decode, fused_op_provider=provider
                )
                self.assertEqual(mode.uses_deepgemm_shared_expert, expected)

    def test_shared_expert_fusion_requires_the_matching_vendor_extension(self):
        def wrapper(*, shared_routed_post_scale=None):
            pass

        def moe():
            """fp8_fp4_mega_moe(shared_routed_post_scale=...)"""

        def legacy():
            pass

        check = deepgemm_prefill.require_deepgemm_shared_expert
        self.addCleanup(check.cache_clear)
        for wrapper_api, moe_api, supported in (
            (wrapper, moe, True),
            (legacy, moe, False),
            (wrapper, legacy, False),
        ):
            provider = SimpleNamespace(
                fp8_fp4_mega_moe=wrapper_api,
                _C=SimpleNamespace(fp8_fp4_mega_moe=moe_api),
            )
            with (
                self.subTest(wrapper=wrapper_api, moe=moe_api),
                patch.object(
                    deepgemm_prefill, "get_deepgemm_ascend", return_value=provider
                ),
            ):
                check.cache_clear()
                if supported:
                    check()
                else:
                    with self.assertRaisesRegex(
                        RuntimeError, "Rebuild DeepGEMM-Ascend"
                    ):
                        check()

    def test_optional_mega_gate_checks_the_vendor_once(self):
        check = deepgemm_prefill.has_deepgemm_mega_gate
        self.addCleanup(check.cache_clear)
        for vendor, supported in (
            (None, False),
            (SimpleNamespace(), False),
            (SimpleNamespace(bf16_mega_gate=1), False),
            (SimpleNamespace(bf16_mega_gate=Mock()), True),
        ):
            check.cache_clear()
            with (
                self.subTest(vendor=vendor),
                patch.dict(sys.modules, {"deep_gemm": vendor}),
                patch.object(deepgemm_prefill.logger, "warning") as warn,
            ):
                self.assertEqual(check(), supported)
                self.assertEqual(check(), supported)
                self.assertEqual(check.cache_info().misses, 1)
                self.assertEqual(warn.call_count, int(not supported))

    def test_shared_fp8_scale_pairs_stay_with_the_output_channel(self):
        def linear(k, n):
            data = torch.arange(k * n).remainder(251).byte().reshape(k, n)
            sf = torch.arange(k // 32 * n).byte().reshape(k // 64, n, 2)
            return SimpleNamespace(
                weight=data.view(torch.float8_e4m3fn), weight_scale_inv=sf, bias=None
            )

        shared = SimpleNamespace(
            gate_up_proj=linear(128, 64), down_proj=linear(64, 128)
        )
        provider = SimpleNamespace(transform_weights_for_mega_moe=lambda *pairs: pairs)
        with patch.object(
            deepgemm_prefill, "get_deepgemm_ascend", return_value=provider
        ):
            packed = deepgemm_prefill.pack_shared_weights(shared, 1.75)
            self.assertEqual(packed.routed_post_scale, 1.75)
            for op, (weight, scale) in zip(
                (shared.gate_up_proj, shared.down_proj), (packed.gate_up, packed.down)
            ):
                torch.testing.assert_close(
                    weight.view(torch.uint8), op.weight.view(torch.uint8).T
                )
                torch.testing.assert_close(
                    scale.view(torch.uint8),
                    op.weight_scale_inv.permute(1, 0, 2).flatten(1),
                )
            scales = shared.down_proj.weight_scale_inv
            for invalid in (scales.flatten(), scales.to(device="meta")):
                with self.subTest(shape=invalid.shape, device=invalid.device):
                    shared.down_proj.weight_scale_inv = invalid
                    with self.assertRaisesRegex(ValueError, "paired E8M0 scales"):
                        deepgemm_prefill.pack_shared_weights(shared, 1.0)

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

    def test_prefill_validates_scheduler_and_checkpoint_metadata(self):
        view = SimpleNamespace(
            disaggregation_mode="prefill",
            enable_pd_role_switch=False,
            speculative_algorithm=None,
            disable_prefill_cuda_graph=True,
            cuda_graph_backend_prefill=None,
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
                for disable_overlap in (True, False):
                    with self.subTest(disable_overlap_schedule=disable_overlap):
                        view.disable_overlap_schedule = disable_overlap
                        _validate_deepgemm_prefill(view)
                for field, value in (
                    ("disable_prefill_cuda_graph", False),
                    ("enable_single_batch_overlap", True),
                    ("enable_two_batch_overlap", True),
                ):
                    with (
                        self.subTest(**{field: value}),
                        self.assertRaisesRegex(ValueError, "requires eager Prefill"),
                    ):
                        unsupported = SimpleNamespace(**(vars(view) | {field: value}))
                        _validate_deepgemm_prefill(unsupported)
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

    def test_stages_routes_and_scales_routed_output_once(self):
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
        layer = _checkpoint_layer()
        layer._ascend_shared_weights = deepgemm_prefill.PackedSharedExpert(
            (torch.ones(1), torch.ones(1)), (torch.zeros(1), torch.ones(1)), 1.75
        )
        layer._deepgemm_prefill_weights_ready = True
        layer.dispatcher = SimpleNamespace(
            moe_ascend_ops_config=AscendOpsConfig(
                prefill="fused_op", decode="fused_op", fused_op_provider="deepgemm"
            )
        )
        config = SimpleNamespace(
            hidden_size=64,
            layer=layer,
            swiglu_limit=10.0,
            num_experts=16,
            intermediate_size_per_partition=64,
            activation="silu",
            gemm1_alpha=None,
            gemm1_clamp_limit=None,
        )
        group = Mock()
        create_buffer = Mock(return_value=sym_buffer)
        run = Mock(side_effect=lambda output, *_args, **_kwargs: output.fill_(5))
        with (
            envs.SGLANG_OPT_DEEPGEMM_DECODE_SHARED_EXPERT.override(True),
            patch.object(mega_moe, "get_buffer", return_value={}),
            patch.object(torch.distributed, "get_rank", return_value=0),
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
                    fp8_fp4_mega_moe=run, SymmBuffer=create_buffer
                ),
            ),
        ):
            pre_scaled = SimpleNamespace(
                topk_ids=sym_buffer.topk_idx[:2],
                topk_weights=sym_buffer.topk_weights[:2],
            )
            for low_latency in (False, True):
                for routing, scale in ((state, 1.75), (pre_scaled, 1.0), (state, 1.75)):
                    with self.subTest(low_latency=low_latency, scale=scale):
                        expected_weights = state.topk_weights
                        if routing is pre_scaled:
                            expected_weights = state.topk_weights * 1.75
                            pre_scaled.topk_weights.copy_(expected_weights)
                        result = run_mega_moe(
                            x,
                            config,
                            _MegaMoEState(
                                topk_ids=routing.topk_ids,
                                topk_weights=routing.topk_weights,
                                group=group,
                                buffer_capacity=4,
                                provider="deepgemm",
                                low_latency=low_latency,
                            ),
                        )
                        self.assertIs(result, run.call_args.args[0])
                        routed_l1, routed_l2 = run.call_args.args[1:3]
                        self.assertIs(routed_l1[0], layer.w13_weight)
                        self.assertIs(routed_l1[1], layer.w13_weight_scale_inv)
                        self.assertIs(routed_l2[0], layer.w2_weight)
                        self.assertIs(routed_l2[1], layer.w2_weight_scale_inv)
                        args = run.call_args.kwargs
                        self.assertEqual(args["low_latency"], low_latency)
                        self.assertEqual(args["shared_routed_post_scale"], scale)
                        self.assertIs(
                            args["shared_l1_weights"],
                            layer._ascend_shared_weights.gate_up,
                        )
                        self.assertIs(
                            args["shared_l2_weights"], layer._ascend_shared_weights.down
                        )
                        torch.testing.assert_close(result, torch.full_like(x, 5))
                        torch.testing.assert_close(
                            sym_buffer.topk_weights[:2], expected_weights
                        )
        create_buffer.assert_called_once_with(
            group,
            num_max_tokens_per_rank=4,
            num_experts=16,
            num_topk=2,
            hidden=64,
            intermediate_hidden=64,
            num_shared_experts=1,
        )
        torch.testing.assert_close(sym_buffer.x[:2], quant.float())
        torch.testing.assert_close(
            sym_buffer.x_sf[:2], scales.view(torch.int16).view(2, 1)
        )
        torch.testing.assert_close(sym_buffer.topk_idx[:2], state.topk_ids.int())
        torch.testing.assert_close(sym_buffer.topk_weights[:2], state.topk_weights)
        self.assertTrue(sym_buffer.topk_idx[2:].eq(-1).all())

    def test_target_and_draft_reuse_separate_buffers_on_the_same_group(self):
        group = Mock()
        x = torch.empty(1, 64, dtype=torch.bfloat16)
        state = _MegaMoEState(
            group=group,
            buffer_capacity=8,
            provider="deepgemm",
            topk_ids=torch.zeros(1, 2, dtype=torch.int32),
            topk_weights=torch.ones(1, 2),
        )
        target, draft = object(), object()
        create_buffer = Mock(side_effect=[target, draft])
        with (
            patch.object(mega_moe, "get_buffer", return_value={}),
            patch.object(torch.distributed, "get_rank", return_value=0),
            patch.object(deepgemm_prefill, "run_deepgemm_mega_moe") as launch,
            patch.object(
                deepgemm_prefill,
                "get_deepgemm_ascend",
                return_value=SimpleNamespace(SymmBuffer=create_buffer),
            ),
        ):
            for is_draft in (False, True, False, True):
                layer = SimpleNamespace(
                    is_draft=is_draft,
                    dispatcher=SimpleNamespace(),
                    _deepgemm_prefill_weights_ready=True,
                )
                if not is_draft:
                    layer._ascend_shared_weights = object()
                config = SimpleNamespace(
                    layer=layer,
                    num_experts=16,
                    hidden_size=64,
                    intermediate_size_per_partition=64,
                    activation="silu",
                    gemm1_alpha=None,
                    gemm1_clamp_limit=None,
                )
                run_mega_moe(x, config, state)
                self.assertIs(launch.call_args.args[3], draft if is_draft else target)
        slots = [
            call.kwargs["num_shared_experts"] for call in create_buffer.call_args_list
        ]
        self.assertEqual(slots, [1, 0])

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


if __name__ == "__main__":
    unittest.main()
