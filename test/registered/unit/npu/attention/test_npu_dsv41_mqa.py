"""CPU contracts for Ascend DSV4.1 MQA metadata and selection."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.kernels.ops.attention.dsv4.ascend_mqa import (
    candidate_lengths,
    mqa_topk,
    prepare_mqa_rows,
    restore_candidate_indices,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

MODULE = "sglang.kernels.ops.attention.dsv4.ascend_mqa"


class TestBackendQueryPrologue(CustomTestCase):
    def test_index_k_uses_staged_projection_norm_and_flat_slot_writer(self):
        import sys
        from types import ModuleType

        from sglang.srt.environ import envs
        from sglang.srt.hardware_backend.npu.dsv4 import dsv4_rope

        latent = torch.arange(18, dtype=torch.bfloat16).view(3, 6) / 8
        projection = torch.nn.Linear(6, 128, bias=False, dtype=torch.bfloat16)
        norm = torch.nn.LayerNorm(128, eps=1e-6, dtype=torch.bfloat16)
        with torch.no_grad():
            projection.weight.copy_(torch.arange(128 * 6).view(128, 6) / 1000)
            expected = norm(projection(latent)).to(torch.bfloat16)
            expected[:, 64:].add_(1)
        indexer = SimpleNamespace(
            wk=Mock(wraps=projection),
            k_norm=Mock(wraps=norm),
            index_head_dim=128,
            rope_head_dim=64,
        )
        layer = SimpleNamespace(
            indexer=indexer, layer_id=7, compress_ratio=2, freqs_cis=object()
        )
        slots = torch.tensor([-1, 64, 129], dtype=torch.int64)
        positions = torch.tensor([2, 5, 8])
        combined = torch.zeros((4, 64, 1, 68), dtype=torch.uint8)
        backend = SimpleNamespace(
            forward_metadata=SimpleNamespace(
                c2_loc=slots, positions_cmp_padding_c2=positions
            ),
            token_to_kv_pool=SimpleNamespace(get_index_k_combined=lambda _: combined),
        )
        old_prologue = Mock(side_effect=AssertionError("unexpected vendor K prologue"))
        format_cast = Mock(side_effect=AssertionError("unexpected NZ cast"))
        method = self._method(
            "hardware_backend/npu/attention/ascend_dsv4_backend.py",
            "LowRatioCompressAscendBackendMixin",
            "_dsv41_index_k_store",
            {
                "torch": torch,
                "envs": envs,
                "is_npu_arch35": lambda: True,
                "_ds41_ops": old_prologue,
                "torch_npu": SimpleNamespace(npu_format_cast=format_cast),
            },
        )
        writer = ModuleType("sglang.kernels.ops.kvcache.dsv41_npu_index_writer")
        writer.write_dsv41_index_k_cache = Mock()
        tables = Mock(return_value=(torch.ones(3, 64), torch.zeros(3, 64)))

        def rotate(query, _, cos, sin, *, qk_nope_dim):
            self.assertEqual(query.dtype, torch.bfloat16)
            self.assertEqual(cos.dtype, torch.float32)
            self.assertEqual(sin.dtype, torch.float32)
            self.assertEqual(qk_nope_dim, 64)
            query[..., qk_nope_dim:].add_(1)

        with (
            torch.no_grad(),
            envs.SGLANG_OPT_NPU_DSV41_DEEPINFER_INDEXER.override(True),
            patch.dict(sys.modules, {writer.__name__: writer}),
            patch.object(
                dsv4_rope.Dsv4NpuRoPE,
                "for_freqs",
                return_value=SimpleNamespace(get_cos_sin=tables),
            ),
            patch.object(
                dsv4_rope.Dsv4NpuRoPE, "apply_rotary_mul_inplace", side_effect=rotate
            ),
        ):
            method(backend, layer, latent)
            method(backend, layer, latent[:0])
        self.assertEqual(indexer.wk.call_count, 1)
        self.assertEqual(indexer.k_norm.call_count, 1)
        self.assertEqual(tables.call_count, 1)
        self.assertEqual(tables.call_args.args[1], torch.float32)
        self.assertFalse(tables.call_args.kwargs["allow_build"])
        writer.write_dsv41_index_k_cache.assert_called_once()
        written, actual_slots, destination = (
            writer.write_dsv41_index_k_cache.call_args.args
        )
        torch.testing.assert_close(written, expected, rtol=0, atol=0)
        self.assertIs(actual_slots, slots)
        self.assertEqual(actual_slots.ndim, 1)
        self.assertIs(destination, combined)
        old_prologue.assert_not_called()
        format_cast.assert_not_called()

    def test_rope_memo_primes_shared_bf16_and_prepared_qw_fp32_once(self):
        from sglang.srt.hardware_backend.npu.dsv4 import dsv4_rope

        freqs = torch.ones((32, 32), dtype=torch.complex64)
        first = SimpleNamespace(freqs_cis=freqs, indexer=None)
        second = SimpleNamespace(
            freqs_cis=freqs,
            indexer=SimpleNamespace(_npu_indexer_qw_weight=object()),
        )
        batch = SimpleNamespace()
        positions = torch.tensor([2, 7])

        def gather(rope, pos, dtype, **kwargs):
            self.assertFalse(kwargs["allow_build"])
            self.assertEqual(kwargs["cache_dtype"], dtype)
            self.assertTrue(kwargs["view_4d"])
            values = pos.to(dtype).view(-1, 1, 1, 1).expand(-1, 1, 1, 64)
            return values + 1, values + 2

        with (
            patch.dict(dsv4_rope.Dsv4NpuRoPE._instances, {}, clear=True),
            patch.object(
                dsv4_rope.Dsv4NpuRoPE, "get_cos_sin", autospec=True, side_effect=gather
            ) as fetch,
        ):
            dsv4_rope.prime_rope_cos_sin([first, second], batch, positions)
            self.assertEqual(fetch.call_count, 2)
            self.assertEqual(
                [call.args[2] for call in fetch.call_args_list],
                [torch.bfloat16, torch.float32],
            )
            memo = getattr(batch, dsv4_rope._ROPE_MEMO_ATTR)
            self.assertEqual(
                set(memo),
                {
                    (id(freqs), torch.bfloat16, False),
                    (id(freqs), torch.bfloat16, True),
                    (id(freqs), torch.float32, False),
                },
            )
            for dtype, inverse in (
                (torch.bfloat16, False),
                (torch.bfloat16, True),
                (torch.float32, False),
            ):
                actual = dsv4_rope.rope_cos_sin(
                    freqs, None, batch, positions, dtype, inverse=inverse
                )
                cached = memo[(id(freqs), dtype, inverse)]
                self.assertIs(actual[0], cached[1])
                self.assertIs(actual[1], cached[2])
            torch.testing.assert_close(
                memo[(id(freqs), torch.bfloat16, True)][2],
                -memo[(id(freqs), torch.bfloat16, False)][2],
            )
            self.assertEqual(fetch.call_count, 2)
            changed_positions = positions + 1
            for dtype in (torch.bfloat16, torch.float32):
                cos, _ = dsv4_rope.rope_cos_sin(
                    freqs, None, batch, changed_positions, dtype
                )
                self.assertEqual(cos[:, 0, 0, 0].tolist(), [4, 9])
            self.assertEqual(fetch.call_count, 4)

    @staticmethod
    def _method(relative_path, class_name, method_name, scope):
        import ast
        from pathlib import Path

        from sglang.srt.hardware_backend.npu.dsv4 import (
            dsv41_deepinfer_indexer as runtime,
        )

        source = Path(runtime.__file__).parents[3] / relative_path
        cls = next(
            node
            for node in ast.parse(source.read_text()).body
            if isinstance(node, ast.ClassDef) and node.name == class_name
        )
        method = next(
            node
            for node in cls.body
            if isinstance(node, ast.FunctionDef) and node.name == method_name
        )
        exec("from __future__ import annotations\n" + ast.unparse(method), scope)
        return scope[method_name]

    def _query_fixture(self, prepared):
        from sglang.srt.environ import envs

        rows, heads = 2, 32
        packed = torch.zeros((rows, heads, 64), dtype=torch.uint8)
        scales = torch.ones((rows, heads, 2, 2), dtype=torch.uint8)
        raw_weights = torch.full((rows, heads), 1.375, dtype=torch.bfloat16)
        quant = Mock(return_value=(packed, scales))
        rotary = Mock()
        tables = Mock(
            side_effect=lambda freqs, rotary, batch, pos, dtype, **kw: (
                torch.ones((rows, 64), dtype=dtype),
                torch.zeros((rows, 64), dtype=dtype),
            )
        )
        scope = {
            "torch": torch,
            "envs": envs,
            "is_npu_arch35": lambda: True,
            "torch_npu": SimpleNamespace(
                npu_dynamic_mx_quant=quant, float4_e2m1fn_x2=object()
            ),
            "rope_cos_sin": tables,
            "Dsv4NpuRoPE": SimpleNamespace(apply_rotary_mul_inplace=rotary),
        }
        method = self._method(
            "hardware_backend/npu/attention/ascend_dsv4_backend.py",
            "LowRatioCompressAscendBackendMixin",
            "_dsv41_index_q",
            scope,
        )
        indexer = SimpleNamespace(
            _npu_indexer_qw_weight=object() if prepared else None,
            n_heads=heads,
            index_head_dim=128,
            rope_head_dim=64,
            head_weight_scale=0.37,
            wq_b=Mock(
                return_value=(
                    torch.zeros(rows, heads * 128, dtype=torch.bfloat16),
                    None,
                )
            ),
            head_weights_raw=Mock(return_value=raw_weights),
            head_weights=Mock(side_effect=AssertionError("unexpected scaled GEMM")),
        )
        layer = SimpleNamespace(indexer=indexer, freqs_cis=object())
        return SimpleNamespace(
            method=method,
            layer=layer,
            x=torch.zeros((rows, 5120), dtype=torch.bfloat16),
            q_lora=torch.zeros((rows, 1280), dtype=torch.bfloat16),
            pos=torch.tensor([20, 21]),
            packed=packed,
            scales=scales,
            raw_weights=raw_weights,
            quant=quant,
            rotary=rotary,
            tables=tables,
        )

    def test_prepared_vendor_weights_are_not_scaled_twice(self):
        from sglang.srt.environ import envs
        from sglang.srt.hardware_backend.npu.dsv4 import dsv41_indexer_prologue

        case = self._query_fixture(prepared=True)
        scaled = case.raw_weights.float() * 0.37
        vendor = (case.packed, case.scales, scaled)
        with (
            envs.SGLANG_OPT_NPU_DSV41_DEEPINFER_INDEXER.override(True),
            patch.object(
                dsv41_indexer_prologue, "run_indexer_qw", return_value=vendor
            ) as run,
        ):
            actual = case.method(
                object(),
                case.layer,
                case.x,
                case.q_lora,
                case.pos,
                return_weight_scale=True,
            )
        self.assertIs(actual[2], scaled)
        self.assertEqual(actual[3], 1.0)
        self.assertEqual(run.call_args.args[3].dtype, torch.float32)
        case.layer.indexer.wq_b.assert_not_called()
        case.layer.indexer.head_weights_raw.assert_not_called()
        case.quant.assert_not_called()
        case.rotary.assert_not_called()

    def test_unprepared_or_unsupported_vendor_returns_raw_weights_and_multiplier(self):
        from sglang.srt.environ import envs
        from sglang.srt.hardware_backend.npu.dsv4 import dsv41_indexer_prologue

        for prepared in (False, True):
            with self.subTest(prepared=prepared):
                case = self._query_fixture(prepared)
                with (
                    envs.SGLANG_OPT_NPU_DSV41_DEEPINFER_INDEXER.override(True),
                    patch.object(
                        dsv41_indexer_prologue, "run_indexer_qw", return_value=None
                    ) as run,
                ):
                    actual = case.method(
                        object(),
                        case.layer,
                        case.x,
                        case.q_lora,
                        case.pos,
                        return_weight_scale=True,
                    )
                self.assertEqual(actual[2].data_ptr(), case.raw_weights.data_ptr())
                self.assertEqual(actual[3], 0.37)
                self.assertEqual(run.call_count, int(prepared))
                case.layer.indexer.wq_b.assert_called_once_with(case.q_lora)
                case.layer.indexer.head_weights_raw.assert_called_once_with(case.x)
                case.quant.assert_called_once()
                self.assertEqual(case.rotary.call_args.args[2].dtype, torch.bfloat16)

    def test_preprojected_index_q_b_skips_vendor_and_second_projection(self):
        from sglang.srt.environ import envs
        from sglang.srt.hardware_backend.npu.dsv4 import dsv41_indexer_prologue

        case = self._query_fixture(prepared=True)
        projection = torch.zeros((2, 8192), dtype=torch.bfloat16)[:, :4096]
        with (
            envs.SGLANG_OPT_NPU_DSV41_DEEPINFER_INDEXER.override(True),
            patch.object(dsv41_indexer_prologue, "run_indexer_qw") as run,
        ):
            actual = case.method(
                object(),
                case.layer,
                case.x,
                None,
                case.pos,
                index_q_b=projection,
                return_weight_scale=True,
            )
        run.assert_not_called()
        case.layer.indexer.wq_b.assert_not_called()
        self.assertTrue(case.rotary.call_args.args[0].is_contiguous())
        self.assertEqual(case.tables.call_args.args[4], torch.bfloat16)
        self.assertEqual(actual[3], 0.37)

    def test_postload_selects_qw_only_when_supported(self):
        import sys
        from types import ModuleType

        from sglang.srt.environ import envs
        from sglang.srt.hardware_backend.npu.dsv4 import dsv41_indexer_prologue

        class Indexer:
            pass

        class Attention:
            def __init__(self):
                self.indexer = Indexer()
                self.attn_mqa = SimpleNamespace(_v41f_fused_flashmla=True)
                self.setup_mega_attention = Mock()
                self.setup_v41f_wv_o_proj = Mock()

            def setup_v41f_qkv_lora(self):
                self.use_v41f_qkv_lora = True
                self._v41f_qkv_w = object()
                self._v41f_qb_w = object()
                self._v41f_index_q_dim = 4096

        scope = {
            "torch": torch,
            "envs": envs,
            "_is_npu": True,
            "MQALayer": Attention,
            "DeepseekV41Indexer": Indexer,
        }
        method = self._method(
            "models/deepseek_v4.py", "DeepseekV4ForCausalLM", "post_load_weights", scope
        )
        prepare_model = self._method(
            "models/deepseek_v4.py",
            "DeepseekV4ForCausalLM",
            "_prepare_npu_indexer_qw",
            scope,
        )
        for enabled, arch35, supported in (
            (True, True, True),
            (True, True, False),
            (False, True, True),
            (True, False, True),
        ):
            with self.subTest(enabled=enabled, arch35=arch35, supported=supported):
                layer = Attention()
                model = SimpleNamespace(
                    wo_a_fp8=False,
                    modules=lambda: [layer],
                    config=SimpleNamespace(
                        model_type="deepseek_v41",
                        hidden_size=5120,
                        q_lora_rank=1280,
                        index_n_heads=32,
                        index_head_dim=128,
                        qk_rope_head_dim=64,
                    ),
                    quant_config=SimpleNamespace(use_mxfp8=True),
                )
                model._prepare_npu_indexer_qw = lambda: prepare_model(model)
                utils = ModuleType("sglang.srt.hardware_backend.npu.utils")
                utils.is_npu_arch35 = lambda: arch35
                with (
                    envs.SGLANG_OPT_NPU_DSV41_DEEPINFER_INDEXER.override(enabled),
                    patch.dict(sys.modules, {utils.__name__: utils}),
                    patch.object(
                        dsv41_indexer_prologue,
                        "prepare_indexer_qw",
                        return_value=supported,
                    ) as prepare,
                ):
                    method(model, is_nextn=True)
                active = enabled and arch35 and supported
                self.assertEqual(prepare.call_count, int(enabled and arch35))
                self.assertEqual(layer.use_v41f_qkv_lora, not active)
                self.assertEqual(layer.attn_mqa._v41f_fused_flashmla, not active)
                if active:
                    self.assertIsNone(layer._v41f_qkv_w)
                    self.assertIsNone(layer._v41f_qb_w)
                    self.assertEqual(layer._v41f_index_q_dim, 0)

    def test_qw_reload_guard_is_global_even_without_local_indexers(self):
        import sys
        from types import ModuleType

        from sglang.srt.environ import envs

        scope = {
            "torch": torch,
            "envs": envs,
            "_is_npu": True,
            "MQALayer": type("UnusedAttention", (), {}),
            "DeepseekV41Indexer": type("UnusedIndexer", (), {}),
        }
        prepare_model = self._method(
            "models/deepseek_v4.py",
            "DeepseekV4ForCausalLM",
            "_prepare_npu_indexer_qw",
            scope,
        )
        utils = ModuleType("sglang.srt.hardware_backend.npu.utils")
        utils.is_npu_arch35 = lambda: True
        for enabled, flash_shape, mxfp8 in (
            (True, True, True),
            (False, True, True),
            (True, False, True),
            (True, True, False),
        ):
            with self.subTest(enabled=enabled, flash_shape=flash_shape, mxfp8=mxfp8):
                model = SimpleNamespace(
                    modules=lambda: [],
                    config=SimpleNamespace(
                        model_type="deepseek_v41",
                        hidden_size=5120 if flash_shape else 4096,
                        q_lora_rank=1280,
                        index_n_heads=32,
                        index_head_dim=128,
                        qk_rope_head_dim=64,
                    ),
                    quant_config=SimpleNamespace(use_mxfp8=mxfp8),
                )
                with (
                    envs.SGLANG_OPT_NPU_DSV41_DEEPINFER_INDEXER.override(enabled),
                    patch.dict(sys.modules, {utils.__name__: utils}),
                ):
                    prepare_model(model)
                self.assertEqual(
                    hasattr(model, "_derived_weight_cache_error"),
                    enabled and flash_shape and mxfp8,
                )

    def test_qw_is_prepared_after_real_online_and_modelslim_quant_finalization(self):
        import sys
        from types import ModuleType

        from sglang.srt.environ import envs
        from sglang.srt.hardware_backend.npu.dsv4 import dsv41_indexer_prologue

        class HostNPU(torch.Tensor):
            # Exercise the real online branch without a device copy. The native
            # quantizer below is the only numerical/device boundary replaced.
            @property
            def is_npu(self):
                return True

        class Indexer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.n_heads, self.index_head_dim, self.rope_head_dim = 32, 128, 64
                self.wq_b = torch.nn.Module()
                self.weights_proj = torch.nn.Linear(
                    5120, 32, bias=False, dtype=torch.bfloat16
                )

        class Attention:
            def __init__(self):
                self.indexer = Indexer()
                self.attn_mqa = SimpleNamespace(_v41f_fused_flashmla=True)
                self.setup_mega_attention = Mock()
                self.setup_v41f_wv_o_proj = Mock()

            def setup_v41f_qkv_lora(self):
                self.use_v41f_qkv_lora = True
                self._v41f_qkv_w, self._v41f_qb_w = object(), object()
                self._v41f_index_q_dim = 4096

        scope = {
            "torch": torch,
            "envs": envs,
            "_is_npu": True,
            "MQALayer": Attention,
            "DeepseekV41Indexer": Indexer,
            "get_platform": lambda: SimpleNamespace(is_blackwell=False),
            "deepseek_v2": SimpleNamespace(DeepseekV2MoE=type("UnusedMoE", (), {})),
        }
        prepare_model = self._method(
            "models/deepseek_v4.py",
            "DeepseekV4ForCausalLM",
            "_prepare_npu_indexer_qw",
            scope,
        )
        scope["DeepseekV4ForCausalLM"] = SimpleNamespace(
            _prepare_npu_indexer_qw=prepare_model
        )
        postload = self._method(
            "models/deepseek_v4.py", "DeepseekV4ForCausalLM", "post_load_weights", scope
        )
        precompile = self._method(
            "models/deepseek_v4.py",
            "DeepseekV4ForCausalLM",
            "precompile_kernels_after_loading",
            scope,
        )
        quantize = self._method(
            "hardware_backend/npu/quantization/linear_method_npu.py",
            "NPUMXFP8LinearMethod",
            "process_weights_after_loading",
            {
                "torch": torch,
                "Parameter": torch.nn.Parameter,
                "F": torch.nn.functional,
                "cache_linear_bias_fp32": Mock(),
                "logger": Mock(),
            },
        )
        utils = ModuleType("sglang.srt.hardware_backend.npu.utils")
        utils.is_npu_arch35 = lambda: True
        mega = ModuleType("sglang.srt.layers.moe.mega_moe")
        mega.build_mega_moe_shared_weights = Mock(
            side_effect=AssertionError("unexpected MoE")
        )
        mega.should_fuse_mega_moe_shared_experts = lambda _: False
        for online in (True, False):
            with self.subTest(online=online):
                layer = Attention()
                model = SimpleNamespace(
                    wo_a_fp8=False,
                    modules=lambda: [layer],
                    config=SimpleNamespace(
                        model_type="deepseek_v41",
                        hidden_size=5120,
                        q_lora_rank=1280,
                        index_n_heads=32,
                        index_head_dim=128,
                        qk_rope_head_dim=64,
                    ),
                    quant_config=SimpleNamespace(use_mxfp8=True)
                    if online
                    else SimpleNamespace(
                        quant_description={"indexer.wq_b.weight": "W8A8_MXFP8"}
                    ),
                )
                model._prepare_npu_indexer_qw = lambda: prepare_model(model)
                packed_calls = []

                def pack(weight, scale, head):
                    packed_calls.append((weight, scale, head))
                    return weight.clone(), scale.clone(), head.clone()

                with (
                    envs.SGLANG_OPT_NPU_DSV41_DEEPINFER_INDEXER.override(True),
                    patch.dict(
                        sys.modules, {utils.__name__: utils, mega.__name__: mega}
                    ),
                    patch.object(
                        dsv41_indexer_prologue, "pack_qw_weights", side_effect=pack
                    ),
                ):
                    for revision in (1, 2):
                        expected_weight = torch.full(
                            (4096, 1280), revision, dtype=torch.uint8
                        ).view(torch.float8_e4m3fn)
                        expected_scale = torch.full(
                            (4096, 20, 2), 120 + revision, dtype=torch.uint8
                        )
                        if online:
                            raw = torch.full(
                                (4096, 1280), revision, dtype=torch.bfloat16
                            ).as_subclass(HostNPU)
                        else:
                            raw = expected_weight
                            layer.indexer.wq_b.weight_scale = torch.nn.Parameter(
                                expected_scale.view(4096, 40), requires_grad=False
                            )
                        layer.indexer.wq_b.weight = torch.nn.Parameter(
                            raw, requires_grad=False
                        )
                        postload(model, is_nextn=True)
                        self.assertIsNone(layer.indexer._npu_indexer_qw_weight)
                        self.assertEqual(len(packed_calls), revision - 1)
                        self.assertTrue(layer.use_v41f_qkv_lora)
                        with patch.object(
                            torch.ops.npu,
                            "npu_dynamic_mx_quant",
                            return_value=(expected_weight, expected_scale),
                            create=True,
                        ) as native_quant:
                            quantize(None, layer.indexer.wq_b)
                        self.assertEqual(native_quant.call_count, int(online))
                        self.assertEqual(layer.indexer.wq_b.weight.shape, (1280, 4096))
                        self.assertEqual(
                            layer.indexer.wq_b.weight_scale_inv.shape, (20, 4096, 2)
                        )
                        precompile(model)
                        self.assertEqual(len(packed_calls), revision)
                        self.assertFalse(layer.use_v41f_qkv_lora)
                        self.assertTrue(
                            torch.equal(
                                layer.indexer._npu_indexer_qw_weight.view(torch.uint8),
                                expected_weight.view(torch.uint8),
                            )
                        )
                        self.assertTrue(
                            torch.equal(
                                layer.indexer._npu_indexer_qw_scale, expected_scale
                            )
                        )
                        self.assertIn(
                            "Online weight updates", model._derived_weight_cache_error
                        )


class TestMQARows(CustomTestCase):
    def test_chunk_offset_page_conversion_and_short_slots_are_one_contract(self):
        visible, owners, pages = prepare_mqa_rows(
            torch.tensor([256, 130], dtype=torch.int32),
            torch.tensor([0, 3, 6], dtype=torch.int32),
            torch.tensor([255, 127, 128, 129]),
            torch.tensor([256, 257, 258]),
            torch.tensor([[5], [9]], dtype=torch.int32),
            ratio=2,
            page_size=64,
            min_slot=128,
            native_page_size=128,
            query_start=2,
        )
        self.assertEqual(visible.tolist(), [128, 64, 64, 0])
        self.assertEqual(owners.tolist(), [0, 1, 1, 5])
        self.assertEqual(pages.tolist(), [[10, 11], [18, 19], [18, 19], [0, 0]])

    def test_ragged_verify_is_causal_and_skips_empty_and_padded_rows(self):
        visible, owners, pages = prepare_mqa_rows(
            torch.tensor([0, 9, 130], dtype=torch.int32),
            torch.tensor([0, 0, 3, 5], dtype=torch.int32),
            torch.tensor([6, 7, 8, 128, 129, 0]),
            torch.tensor([128, 129, 130, 256, 257, -1]),
            torch.tensor([[0, 0], [7, 8], [11, 12]], dtype=torch.int32),
            ratio=2,
            page_size=64,
            min_slot=128,
        )
        self.assertEqual(visible.tolist(), [3, 4, 4, 64, 65, 0])
        self.assertEqual(owners.tolist(), [1, 1, 1, 2, 2, 8])
        self.assertEqual(pages.tolist(), [[7, 0]] * 3 + [[11, 12]] * 2 + [[0, 0]])

    def test_graph_inputs_can_change_without_stale_page_rows(self):
        kv = torch.tensor([128], dtype=torch.int32)
        cu = torch.tensor([0, 2], dtype=torch.int32)
        positions = torch.tensor([126, 127])
        slots = torch.tensor([128, 129])
        pages = torch.tensor([[3, 8]], dtype=torch.int32)
        a = prepare_mqa_rows(
            kv, cu, positions, slots, pages, ratio=1, page_size=64, min_slot=64
        )
        kv.fill_(2)
        positions.copy_(torch.tensor([0, 1]))
        pages.copy_(torch.tensor([[10, 9]]))
        b = prepare_mqa_rows(
            kv, cu, positions, slots, pages, ratio=1, page_size=64, min_slot=64
        )
        self.assertEqual(a[0].tolist(), [127, 128])
        self.assertEqual(b[0].tolist(), [1, 2])
        self.assertEqual(b[2].tolist(), [[10, 0], [10, 0]])

    def test_reserved_page_and_idle_requests_have_no_visible_keys(self):
        visible, owners, _ = prepare_mqa_rows(
            torch.tensor([50, 0]),
            torch.tensor([0, 1, 2]),
            torch.tensor([49, 0]),
            torch.tensor([0, 128]),
            torch.tensor([[3], [4]]),
            ratio=1,
            page_size=64,
            min_slot=128,
        )
        self.assertEqual(visible.tolist(), [0, 0])
        self.assertEqual(owners.tolist(), [2, 3])

    def test_candidate_lengths_handle_partial_blocks_and_holes(self):
        blocks = torch.tensor([[0, 2, -1], [1, -1, 2], [-1, -1, -1]])
        lengths = candidate_lengths(blocks, torch.tensor([19, 21, 0]), 8)
        self.assertEqual(lengths.tolist(), [11, 13, 0])
        indices = torch.tensor([[0, 7, 8, 10, -1], [0, 7, 16, 20, -1]])
        restored = restore_candidate_indices(
            indices, blocks[:2], torch.tensor([19, 21]), 8
        )
        self.assertEqual(restored.tolist(), [[0, 7, 16, 18, -1], [8, 15, 16, 20, -1]])


class FakeDeepGEMM:
    def __init__(self):
        self.schedules = []
        self.calls = []

    def get_paged_mqa_logits_metadata(self, *args):
        result = object()
        self.schedules.append(result)
        return result

    def fp8_fp4_paged_mqa_logits(
        self, q, cache, w, lengths, pages, schedule, context, **kwargs
    ):
        self.calls.append((q, cache, w, lengths, pages, schedule, kwargs))
        return (
            torch.arange(context, dtype=torch.bfloat16)
            .expand(q[0].shape[0], -1)
            .clone()
        )


def torch_topk(scores, k, *, end, output_idx=None, **kwargs):
    cols = torch.arange(scores.shape[1]).unsqueeze(0)
    scores = scores.masked_fill(cols >= end[:, None], -torch.inf)
    take = min(k, scores.shape[1])
    vals, ids = torch.topk(scores.float(), take, dim=1)
    ids = ids.to(torch.int32).masked_fill(vals == -torch.inf, -1)
    ids = torch.cat((ids, ids.new_full((ids.shape[0], k - take), -1)), dim=1)
    if kwargs.get("sorted_index"):
        # DeepSelect puts its -1 padding after the sorted valid prefix.
        ids = ids.masked_fill(ids < 0, torch.iinfo(torch.int32).max).sort(dim=1).values
        ids.masked_fill_(ids == torch.iinfo(torch.int32).max, -1)
    if output_idx is not None:
        output_idx.copy_(ids)
        return None, output_idx
    aligned = torch.empty_strided(ids.shape, (((k + 7) // 8) * 8, 1), dtype=torch.int32)
    aligned.copy_(ids)
    return None, aligned


class TestMQASelection(CustomTestCase):
    def test_candidate_publication_keeps_latest_block_even_with_low_score(self):
        dg = FakeDeepGEMM()
        dg.fp8_fp4_paged_mqa_logits = lambda *a, **kw: (
            -torch.arange(64, dtype=torch.bfloat16)[None, :]
        )
        with (
            patch(MODULE + ".load_deep_gemm", return_value=dg),
            patch(MODULE + ".load_topk", return_value=torch_topk),
        ):
            _, published = mqa_topk(
                torch.zeros((1, 4, 64), dtype=torch.uint8),
                torch.zeros((1, 4, 2, 2), dtype=torch.uint8),
                torch.ones((1, 4)),
                torch.zeros((2, 64, 1, 68), dtype=torch.uint8),
                torch.tensor([19], dtype=torch.int32),
                torch.tensor([0], dtype=torch.int32),
                torch.tensor([[1]], dtype=torch.int32),
                max_context=64,
                topk=4,
                candidate_topk=2,
                candidate_block_size=8,
            )
        self.assertEqual(published[0].tolist(), [[0, 2]])
        self.assertEqual(published[1].tolist(), [11])

    def test_sparse_abi_rebuilds_schedule_and_restores_logical_positions(self):
        dg = FakeDeepGEMM()

        def metadata(*args):
            result = object()
            dg.schedules.append((result, args))
            return result

        def logits(q, cache, weights, schedule, blocks, block_size):
            self.assertTrue(q[1].is_contiguous())
            self.assertEqual(q[1].shape, (4, 2))
            return torch.arange(blocks * block_size, dtype=torch.bfloat16)[None, :]

        dg.get_paged_sparse_mqa_logits_metadata = metadata
        dg.fp8_fp4_paged_sparse_mqa_logits = logits
        with (
            patch(MODULE + ".load_deep_gemm", return_value=dg),
            patch(MODULE + ".load_topk", return_value=torch_topk),
        ):
            for _ in range(2):
                result, published = mqa_topk(
                    torch.zeros((1, 4, 64), dtype=torch.uint8),
                    torch.zeros((1, 4, 2, 2), dtype=torch.uint8),
                    torch.ones((1, 4)),
                    torch.zeros((4, 64, 1, 68), dtype=torch.uint8),
                    torch.tensor([19], dtype=torch.int32),
                    torch.tensor([0], dtype=torch.int32),
                    torch.tensor([[1]], dtype=torch.int32),
                    max_context=64,
                    topk=4,
                    candidates=torch.tensor(
                        [[0, 2, -1, -1, -1, -1, -1, -1]], dtype=torch.int32
                    ),
                    candidate_block_size=8,
                )
                self.assertEqual(sorted(result[0].tolist()), [7, 16, 17, 18])
                self.assertIsNone(published)
        self.assertIsNot(dg.schedules[0][0], dg.schedules[1][0])

    def test_dense_abi_uses_transposed_scales_bf16_weights_and_new_schedule(self):
        dg = FakeDeepGEMM()
        q = torch.zeros((2, 4, 64), dtype=torch.uint8)
        scales = torch.arange(32, dtype=torch.uint8).reshape(2, 4, 2, 2)
        cache = torch.zeros((4, 64, 1, 68), dtype=torch.uint8)
        args = (
            q,
            scales,
            torch.ones((2, 4)),
            cache,
            torch.tensor([3, 0], dtype=torch.int32),
            torch.tensor([0, 2], dtype=torch.int32),
            torch.tensor([[1], [0]], dtype=torch.int32),
        )
        with (
            patch(MODULE + ".load_deep_gemm", return_value=dg),
            patch(MODULE + ".load_topk", return_value=torch_topk),
        ):
            result, _ = mqa_topk(*args, max_context=64, topk=4, blocked=True)
            mqa_topk(
                q,
                scales.reshape(2, 4, 4),
                *args[2:],
                max_context=64,
                topk=4,
                blocked=True,
            )
        self.assertEqual(sorted(result[0].tolist()), [-1, 0, 1, 2])
        self.assertEqual(result[1].tolist(), [-1] * 4)
        query, actual_cache, weights, _, _, _, kwargs = dg.calls[0]
        self.assertEqual(query[0].shape, (2, 1, 4, 64))
        self.assertEqual(query[1].shape, (8, 2))
        self.assertEqual(query[1].stride(), (1, 8))
        torch.testing.assert_close(query[1], scales.view(torch.int16).reshape(8, 2))
        self.assertEqual(weights.dtype, torch.bfloat16)
        self.assertIs(actual_cache, cache)
        self.assertTrue(kwargs["use_ascend_kv_layout"])
        self.assertIsNot(dg.schedules[0], dg.schedules[1])

    def test_candidate_publication_ignores_uninitialized_future_logits(self):
        dg = FakeDeepGEMM()
        with (
            patch(MODULE + ".load_deep_gemm", return_value=dg),
            patch(MODULE + ".load_topk", return_value=torch_topk),
        ):
            _, published = mqa_topk(
                torch.zeros((2, 4, 64), dtype=torch.uint8),
                torch.zeros((2, 4, 2, 2), dtype=torch.uint8),
                torch.ones((2, 4)),
                torch.zeros((4, 64, 1, 68), dtype=torch.uint8),
                torch.tensor([19, 0], dtype=torch.int32),
                torch.tensor([0, 2], dtype=torch.int32),
                torch.tensor([[1], [0]], dtype=torch.int32),
                max_context=64,
                topk=8,
                candidate_topk=2,
                candidate_block_size=8,
            )
        self.assertEqual(published[0].tolist(), [[1, 2], [-1, -1]])
        self.assertEqual(published[1].tolist(), [11, 0])


class TestRuntimeRouting(CustomTestCase):
    def test_sparse_consumers_share_snapshot_only_within_current_forward(self):
        from sglang.srt.hardware_backend.npu.dsv4 import (
            dsv41_deepinfer_indexer as runtime,
        )

        cache = torch.zeros((2, 64, 1, 68), dtype=torch.uint8)
        keys = cache.view(2, -1)[:, : 64 * 64].view(2, 64, 64)
        keys[1, :4, 0] = torch.tensor([1, 4, 3, 2], dtype=torch.uint8)
        blocks = torch.tensor([[0] + [-1] * 7], dtype=torch.int32)
        fm = SimpleNamespace(
            actual_seq_lengths_kv=torch.tensor([4], dtype=torch.int32),
            actual_seq_lengths_q_pa=torch.tensor([0, 1], dtype=torch.int32),
            c1_index_page_table=torch.tensor([[1]], dtype=torch.int32),
            dsv41_candidate_blocks=(blocks, torch.tensor([4], dtype=torch.int32)),
            dsv41_deepinfer_plans={},
        )
        fm.dsv41_deepinfer_candidate_source = (
            blocks,
            runtime._source_identity(
                cache, fm.c1_index_page_table, fm.actual_seq_lengths_kv
            ),
        )
        backend = SimpleNamespace(
            token_to_kv_pool=SimpleNamespace(
                get_index_k_page_size=lambda _: 64,
                get_index_k_combined=lambda _: cache,
            ),
            forward_metadata=fm,
            page_size=128,
            _dsv4_index_topk=2,
            _dsv41_index_q=lambda *a, **kw: (
                torch.zeros((1, 4, 64), dtype=torch.uint8),
                torch.zeros((1, 4, 2, 2), dtype=torch.uint8),
                torch.ones((1, 4)),
                1.0,
            ),
        )
        layer = SimpleNamespace(
            layer_id=1,
            compress_ratio=1,
            indexer=SimpleNamespace(
                owns_k=False,
                uses_candidates=True,
                is_candidate_source=False,
                candidate_block_size=8,
                head_weight_scale=1.0,
            ),
        )
        batch = SimpleNamespace(
            out_cache_loc=torch.tensor([128]),
            forward_mode=SimpleNamespace(
                is_extend=lambda: False, is_target_verify=lambda: False
            ),
        )
        schedules = []

        def metadata(*args):
            state = {"snapshot": None}
            schedules.append(state)
            return state

        def sparse_logits(q, source, weights, state, count, size):
            if state["snapshot"] is None:
                state["snapshot"] = source.view(2, -1)[1, : 64 * 64 : 64].clone()
            return state["snapshot"].bfloat16()[None, :]

        dg = SimpleNamespace(
            get_paged_sparse_mqa_logits_metadata=metadata,
            fp8_fp4_paged_sparse_mqa_logits=sparse_logits,
        )
        with (
            patch(MODULE + ".load_deep_gemm", return_value=dg),
            patch(MODULE + ".load_topk", return_value=torch_topk),
        ):
            first, _ = runtime.index_topk(
                backend, layer, None, None, torch.tensor([3]), batch
            )
            # FIRST owns a snapshot; another layer's Q reuses that snapshot.
            keys[1, 0, 0] = 9
            layer.layer_id = 2
            reused, _ = runtime.index_topk(
                backend, layer, None, None, torch.tensor([3]), batch
            )
            self.assertEqual(sorted(first[0].tolist()), [1, 2])
            self.assertEqual(sorted(reused[0].tolist()), [1, 2])
            self.assertEqual(len(schedules), 1)
            # The graph prologue/new forward resets plans at unchanged addresses.
            fm.dsv41_deepinfer_plans = {}
            refreshed, _ = runtime.index_topk(
                backend, layer, None, None, torch.tensor([3]), batch
            )
            self.assertEqual(sorted(refreshed[0].tolist()), [0, 1])
            self.assertEqual(len(schedules), 2)
            # Large prefill streams snapshots instead of retaining every K row.
            batch.forward_mode.is_extend = lambda: True
            fm.dsv41_deepinfer_plans = {}
            with patch.object(runtime, "_PREFILL_SNAPSHOT_BYTES", 0, create=True):
                runtime.index_topk(backend, layer, None, None, torch.tensor([3]), batch)
                keys[1, 0, 0] = 0
                streamed, _ = runtime.index_topk(
                    backend, layer, None, None, torch.tensor([3]), batch
                )
            self.assertEqual(sorted(streamed[0].tolist()), [1, 2])
            self.assertEqual(len(schedules), 4)
            # Producer identity is checked even without retained chunk plans.
            fm.dsv41_deepinfer_plans = None
            # A different source cannot consume this forward's captured K.
            cache = cache.clone()
            with self.assertRaisesRegex(RuntimeError, "source"):
                runtime.index_topk(backend, layer, None, None, torch.tensor([3]), batch)

    def test_plan_reset_preserves_perf_window_and_verify_graph_refresh(self):
        import ast
        from pathlib import Path

        from sglang.srt.environ import envs
        from sglang.srt.hardware_backend.npu.dsv4 import (
            dsv41_deepinfer_indexer as runtime,
        )

        path = Path(runtime.__file__).parent.parent / "attention/ascend_dsv4_backend.py"
        cls = next(
            n
            for n in ast.parse(path.read_text()).body
            if isinstance(n, ast.ClassDef) and n.name == "DeepseekV4AscendAttnBackend"
        )
        method = next(
            n
            for n in cls.body
            if isinstance(n, ast.FunctionDef)
            and n.name == "init_forward_metadata_in_graph"
        )
        scope = {"envs": envs, "torch": torch, "is_npu_arch35": lambda: True}
        exec("from __future__ import annotations\n" + ast.unparse(method), scope)
        events = []
        old_plans = {"warmup": object()}
        fm = SimpleNamespace(
            dsv41_deepinfer_plans=old_plans,
            request_window_layout=object(),
            dsv41_verify_metadata_in_graph=True,
            seqused=torch.tensor([1, 0]),
            actual_seq_lengths_kv=torch.tensor([5, 8]),
        )
        backend = SimpleNamespace(
            forward_metadata=fm,
            _dsv4_graph_tokens_per_req=4,
            request_window_controller=SimpleNamespace(
                refresh_graph_in_graph=lambda *a: events.append("window")
            ),
            _write_dsv41_verify_rows=lambda *a: events.append("rows"),
            _refresh_graph_dsv41_index_page_tables=lambda *a: events.append("pages"),
            _dsv41_attention_kernel_metadata=lambda *a: events.append("attention"),
            _dsv41_index_kernel_metadata=lambda *a, **kw: events.append(
                kw["kv_lens"].tolist()
            ),
        )
        batch = SimpleNamespace(
            positions=torch.arange(8),
            out_cache_loc=torch.arange(128, 136),
            forward_mode=SimpleNamespace(
                is_decode=lambda: False, is_target_verify=lambda: True
            ),
        )
        with (
            envs.SGLANG_OPT_NPU_DSV41_DEEPINFER_INDEXER.override(True),
            patch.object(
                torch,
                "npu",
                SimpleNamespace(is_current_stream_capturing=lambda: True),
                create=True,
            ),
        ):
            scope[method.name](backend, batch)
        self.assertIsNot(fm.dsv41_deepinfer_plans, old_plans)
        self.assertEqual(fm.dsv41_deepinfer_plans, {})
        self.assertEqual(events, ["window", "rows", "pages", "attention", [5, 0]])
        self.assertTrue(backend._window_in_graph)

    def test_perf_parallelism_guard_only_rejects_enabled_cp_or_dcp(self):
        import ast
        from pathlib import Path

        from sglang.srt.environ import envs
        from sglang.srt.hardware_backend.npu.dsv4 import (
            dsv41_deepinfer_indexer as runtime,
        )

        path = Path(runtime.__file__).parent.parent / "attention/ascend_dsv4_backend.py"
        cls = next(
            n
            for n in ast.parse(path.read_text()).body
            if isinstance(n, ast.ClassDef) and n.name == "DeepseekV4AscendAttnBackend"
        )
        init = next(
            n
            for n in cls.body
            if isinstance(n, ast.FunctionDef) and n.name == "__init__"
        )
        gate = next(
            n
            for n in init.body
            if isinstance(n, ast.If)
            and "SGLANG_OPT_NPU_DSV41_DEEPINFER_INDEXER" in ast.unparse(n.test)
        )
        for cp, dcp in ((2, 1), (1, 2)):
            scope = {
                "self": SimpleNamespace(_dsv4_has_low_ratio=True),
                "envs": envs,
                "get_parallel": lambda: SimpleNamespace(
                    attn_cp_size=cp, attn_dcp_size=dcp
                ),
            }
            with envs.SGLANG_OPT_NPU_DSV41_DEEPINFER_INDEXER.override(True):
                with self.assertRaisesRegex(ValueError, "CP=1 and DCP=1"):
                    exec(ast.unparse(gate), scope)
            with envs.SGLANG_OPT_NPU_DSV41_DEEPINFER_INDEXER.override(False):
                exec(ast.unparse(gate), scope)

    def test_full_tail_source_publishes_prefix_once_before_tail_query(self):
        import ast
        from pathlib import Path

        from sglang.srt.environ import envs
        from sglang.srt.hardware_backend.npu.dsv4 import (
            dsv41_deepinfer_indexer as runtime,
        )

        source = torch.arange(4 * 64 * 68).to(torch.uint8).view(4, 64, 1, 68)
        full_slots = torch.arange(64, 69)
        copies = []

        def publish(layer, latent):
            copies.append(fm.c2_loc.clone())
            self.assertEqual(latent.shape[0], 5)

        pool = SimpleNamespace(
            get_index_k_page_size=lambda _: 64,
            get_index_k_combined=lambda _: source,
        )
        fm = SimpleNamespace(c2_loc=full_slots)
        backend = SimpleNamespace(
            token_to_kv_pool=pool,
            forward_metadata=fm,
            _dsv41_query_row_count=lambda _: None,
            _low_ratio_compress=lambda *a: torch.zeros(5, 512),
            _dsv41_index_k_store=publish,
            page_size=128,
            _dsv4_index_topk=1,
            _dsv41_index_q=lambda *a, **kw: (
                torch.zeros((2, 4, 64), dtype=torch.uint8),
                torch.zeros((2, 4, 4), dtype=torch.uint8),
                torch.ones((2, 4)),
                1.0,
            ),
        )
        layer = SimpleNamespace(
            layer_id=3,
            compress_ratio=2,
            compressor=object(),
            indexer=SimpleNamespace(
                owns_k=True,
                uses_candidates=False,
                is_candidate_source=False,
                candidate_block_size=0,
            ),
        )
        batch = SimpleNamespace(
            out_cache_loc=torch.tensor([136, 137]),
            seq_lens_cpu=None,
            forward_mode=SimpleNamespace(
                is_extend=lambda: True, is_target_verify=lambda: False
            ),
        )
        path = Path(runtime.__file__).parent.parent / "attention/ascend_dsv4_backend.py"
        cls = next(
            n
            for n in ast.parse(path.read_text()).body
            if isinstance(n, ast.ClassDef)
            and n.name == "LowRatioCompressAscendBackendMixin"
        )
        method = next(
            n
            for n in cls.body
            if isinstance(n, ast.FunctionDef) and n.name == "write_tail_source_kv"
        )
        scope = {"envs": envs, "is_npu_arch35": lambda: True}
        exec("from __future__ import annotations\n" + ast.unparse(method), scope)
        with envs.SGLANG_OPT_NPU_DSV41_DEEPINFER_INDEXER.override(True):
            scope[method.name](
                backend,
                layer=layer,
                x=torch.zeros(10, 512),
                positions=torch.arange(10),
                forward_batch=batch,
            )
        expected = source.clone()
        self.assertEqual(len(copies), 1)
        torch.testing.assert_close(copies[0], full_slots)
        # Tail queries read the full native plane without a duplicate publication.
        backend.forward_metadata = SimpleNamespace(
            c2_loc=full_slots[-1:],
            actual_seq_lengths_kv=torch.tensor([10]),
            actual_seq_lengths_q_pa=torch.tensor([0, 2]),
            c2_index_page_table=torch.tensor([[1]]),
        )
        with (
            patch(MODULE + ".load_deep_gemm", return_value=FakeDeepGEMM()),
            patch(MODULE + ".load_topk", return_value=torch_topk),
        ):
            runtime.index_topk(backend, layer, None, None, torch.tensor([8, 9]), batch)
        torch.testing.assert_close(source, expected)
        self.assertEqual(len(copies), 1)

    def test_perf_flashmla_and_staged_topk_epilogue_follow_deepinfer(self):
        import ast
        from pathlib import Path

        from sglang.srt.environ import envs
        from sglang.srt.hardware_backend.npu.dsv4 import (
            dsv41_deepinfer_indexer as runtime,
        )

        path = Path(runtime.__file__).parent.parent / "attention/ascend_dsv4_backend.py"
        cls = next(
            n
            for n in ast.parse(path.read_text()).body
            if isinstance(n, ast.ClassDef)
            and n.name == "LowRatioCompressAscendBackendMixin"
        )
        method = next(
            n
            for n in cls.body
            if isinstance(n, ast.FunctionDef) and n.name == "_low_ratio_index_topk"
        )
        scope = {"envs": envs, "is_npu_arch35": lambda: True}
        exec("from __future__ import annotations\n" + ast.unparse(method), scope)
        logical = torch.tensor([[1, -1]], dtype=torch.int32)
        projection = torch.zeros(1, 512)
        staged = []
        fm = SimpleNamespace(
            dsv4_prefill_graph_state=SimpleNamespace(
                stage_topk=lambda layer, value: staged.append(value.clone()) or value
            )
        )
        backend = SimpleNamespace(
            forward_metadata=fm,
            use_dsv41_flashmla=True,
            _dsv41_physicalize_cmp_indices=lambda value, *args: value.copy_(
                torch.where(value >= 0, value + 64, -1)
            ),
        )
        layer = SimpleNamespace(
            layer_id=3, compress_ratio=1, indexer=SimpleNamespace(owns_k=False)
        )
        with (
            envs.SGLANG_OPT_NPU_DSV41_DEEPINFER_INDEXER.override(True),
            patch.object(runtime, "index_topk", return_value=(logical, None)) as run,
        ):
            scope[method.name](
                backend, layer, None, None, None, None, object(), index_q_b=projection
            )
        self.assertEqual(fm.c1_topk_indices.tolist(), [[65, -1]])
        self.assertEqual(staged[0].tolist(), [[65, -1]])
        self.assertIs(run.call_args.kwargs["index_q_b"], projection)

    def test_device_only_prefill_uses_page_capacity_and_forwarded_projection(self):
        from sglang.srt.hardware_backend.npu.dsv4 import (
            dsv41_deepinfer_indexer as runtime,
        )

        projection = torch.zeros(1, 512)
        seen = {}

        def query(*args, **kwargs):
            seen.update(kwargs)
            return (
                torch.zeros((1, 4, 64), dtype=torch.uint8),
                torch.zeros((1, 4, 4), dtype=torch.uint8),
                torch.ones((1, 4)),
                1.0,
            )

        backend = SimpleNamespace(
            token_to_kv_pool=SimpleNamespace(
                get_index_k_page_size=lambda _: 64,
                get_index_k_combined=lambda _: torch.zeros(
                    (4, 64, 1, 68), dtype=torch.uint8
                ),
            ),
            forward_metadata=SimpleNamespace(
                actual_seq_lengths_kv=torch.tensor([3]),
                actual_seq_lengths_q_pa=torch.tensor([0, 1]),
                c1_index_page_table=torch.tensor([[1, 2]]),
            ),
            page_size=128,
            _dsv4_index_topk=1,
            _dsv41_index_q=query,
        )
        layer = SimpleNamespace(
            layer_id=0,
            compress_ratio=1,
            indexer=SimpleNamespace(
                uses_candidates=False,
                owns_k=False,
                is_candidate_source=False,
                candidate_block_size=0,
            ),
        )
        batch = SimpleNamespace(
            out_cache_loc=torch.tensor([128]),
            seq_lens_cpu=None,
            forward_mode=SimpleNamespace(
                is_extend=lambda: True, is_target_verify=lambda: False
            ),
        )
        with (
            patch(MODULE + ".load_deep_gemm", return_value=FakeDeepGEMM()),
            patch(MODULE + ".load_topk", return_value=torch_topk),
        ):
            result, _ = runtime.index_topk(
                backend,
                layer,
                None,
                None,
                torch.tensor([2]),
                batch,
                index_q_b=projection,
            )
        self.assertEqual(result.item(), 2)
        self.assertIs(seen["index_q_b"], projection)
        self.assertIs(seen["forward_batch"], batch)
        self.assertTrue(seen["return_weight_scale"])

    def test_prefill_chunks_read_native_c2_without_copying_cache(self):
        from sglang.srt.hardware_backend.npu.dsv4 import (
            dsv41_deepinfer_indexer as runtime,
        )

        source = (
            torch.arange(4 * 64 * 68, dtype=torch.int64)
            .to(torch.uint8)
            .reshape(4, 64, 1, 68)
        )
        new_slots = torch.arange(64, 69)
        expected = source.clone()
        fm = SimpleNamespace(
            actual_seq_lengths_kv=torch.tensor([10], dtype=torch.int32),
            actual_seq_lengths_q_pa=torch.tensor([0, 9], dtype=torch.int32),
            c2_index_page_table=torch.tensor([[1]], dtype=torch.int32),
            c2_loc=new_slots,
        )
        raw_weights = torch.full((9, 4), 1.375, dtype=torch.bfloat16)
        backend = SimpleNamespace(
            token_to_kv_pool=SimpleNamespace(
                get_index_k_page_size=lambda ratio: 64,
                get_index_k_combined=lambda layer: source,
            ),
            forward_metadata=fm,
            page_size=128,
            _dsv4_index_topk=1,
            _dsv41_index_q=lambda *args, **kwargs: (
                torch.zeros((9, 4, 64), dtype=torch.uint8),
                torch.zeros((9, 4, 2, 2), dtype=torch.uint8),
                raw_weights,
                0.37,
            ),
        )
        layer = SimpleNamespace(
            layer_id=3,
            compress_ratio=2,
            indexer=SimpleNamespace(
                owns_k=True,
                uses_candidates=False,
                is_candidate_source=False,
                candidate_block_size=0,
                head_weight_scale=0.37,
            ),
        )
        batch = SimpleNamespace(
            out_cache_loc=torch.arange(128, 137),
            seq_lens_cpu=torch.tensor([10]),
            forward_mode=SimpleNamespace(
                is_extend=lambda: True, is_target_verify=lambda: False
            ),
        )
        dg = FakeDeepGEMM()
        original_logits = dg.fp8_fp4_paged_mqa_logits

        def logits(*args, **kwargs):
            # Every new K is available even when the first chunk has only two Q rows.
            self.assertIs(args[1], source)
            torch.testing.assert_close(source, expected)
            torch.testing.assert_close(
                args[2], (raw_weights[: args[2].shape[0]].float() * 0.37).bfloat16()
            )
            return original_logits(*args, **kwargs)

        dg.fp8_fp4_paged_mqa_logits = logits
        with (
            patch.object(runtime, "_MAX_QUERY_CHUNK", 2),
            patch.object(runtime, "mqa_topk", wraps=mqa_topk) as select,
            patch(MODULE + ".load_deep_gemm", return_value=dg),
            patch(MODULE + ".load_topk", return_value=torch_topk),
        ):
            result, _ = runtime.index_topk(
                backend, layer, None, None, torch.arange(1, 10), batch
            )
        self.assertEqual(result.flatten().tolist(), [0, 0, 1, 1, 2, 2, 3, 3, 4])
        self.assertTrue(
            all(
                not call.kwargs.get("blocked", False)
                and call.kwargs.get("cache_update") is None
                for call in select.call_args_list[1:]
            )
        )

    def test_metadata_is_shared_within_forward_and_rebuilt_for_capture(self):
        import ast
        from pathlib import Path

        from sglang.srt.environ import envs
        from sglang.srt.hardware_backend.npu.dsv4 import (
            dsv41_deepinfer_indexer as runtime,
        )

        source = (
            Path(runtime.__file__).parent.parent / "attention/ascend_dsv4_backend.py"
        )
        cls = next(
            node
            for node in ast.parse(source.read_text()).body
            if isinstance(node, ast.ClassDef)
            and node.name == "DeepseekV4AscendAttnBackend"
        )
        method = next(
            node
            for node in cls.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "init_forward_metadata_in_graph"
        )
        scope = {"envs": envs}
        exec("from __future__ import annotations\n" + ast.unparse(method), scope)
        reset = scope["init_forward_metadata_in_graph"]
        fm = SimpleNamespace(
            actual_seq_lengths_kv=torch.tensor([3], dtype=torch.int32),
            actual_seq_lengths_q_pa=torch.tensor([0, 1], dtype=torch.int32),
            c1_index_page_table=torch.tensor([[1]], dtype=torch.int32),
        )
        pool = SimpleNamespace(
            get_index_k_page_size=lambda ratio: 64,
            get_index_k_combined=lambda layer: torch.zeros(
                (4, 64, 1, 68), dtype=torch.uint8
            ),
        )
        backend = SimpleNamespace(
            token_to_kv_pool=pool,
            request_window_controller=None,
            forward_metadata=fm,
            page_size=128,
            _dsv4_index_topk=1,
            _dsv41_index_q=lambda *args, **kwargs: (
                torch.zeros((1, 4, 64), dtype=torch.uint8),
                torch.zeros((1, 4, 2, 2), dtype=torch.uint8),
                torch.ones((1, 4)),
                1.0,
            ),
        )
        layer = SimpleNamespace(
            layer_id=3,
            compress_ratio=1,
            indexer=SimpleNamespace(
                owns_k=False,
                uses_candidates=False,
                is_candidate_source=False,
                candidate_block_size=0,
                head_weight_scale=1.0,
            ),
        )
        batch = SimpleNamespace(
            out_cache_loc=torch.tensor([128]),
            forward_mode=SimpleNamespace(
                is_extend=lambda: False, is_target_verify=lambda: False
            ),
        )
        pos = torch.tensor([2])
        dg = FakeDeepGEMM()
        with (
            envs.SGLANG_OPT_NPU_DSV41_DEEPINFER_INDEXER.override(True),
            patch(MODULE + ".load_deep_gemm", return_value=dg),
            patch(MODULE + ".load_topk", return_value=torch_topk),
        ):
            reset(backend, batch)
            first = runtime.index_topk(backend, layer, None, None, pos, batch)[0]
            layer.layer_id += 1
            second = runtime.index_topk(backend, layer, None, None, pos, batch)[0]
            self.assertEqual(first.item(), 2)
            self.assertEqual(second.item(), 2)
            self.assertIs(dg.calls[0][5], dg.calls[1][5])
            self.assertEqual(dg.calls[0][3].data_ptr(), dg.calls[1][3].data_ptr())
            # Warmup and capture reuse the same fm/input addresses. The actual
            # in-graph prologue must discard the host plan from warmup.
            fm.actual_seq_lengths_kv.fill_(7)
            pos.fill_(6)
            reset(backend, batch)
            third = runtime.index_topk(backend, layer, None, None, pos, batch)[0]
            self.assertEqual(third.item(), 6)
            self.assertIsNot(dg.calls[1][5], dg.calls[2][5])

    def test_c2_uses_native_pages_and_live_device_verify_lengths(self):
        from sglang.srt.hardware_backend.npu.dsv4.dsv41_deepinfer_indexer import (
            index_topk,
        )

        cache = torch.zeros((16, 128, 1, 68), dtype=torch.uint8)
        pool = SimpleNamespace(
            get_index_k_page_size=lambda ratio: 128,
            get_index_k_combined=lambda layer: cache,
        )
        fm = SimpleNamespace(
            actual_seq_lengths_kv=torch.tensor([257], dtype=torch.int32),
            actual_seq_lengths_q_pa=torch.tensor([0, 2], dtype=torch.int32),
            seq_lens_cpu_int=torch.tensor([1], dtype=torch.int32),
            c2_index_page_table=torch.tensor([[5]], dtype=torch.int32),
        )
        backend = SimpleNamespace(
            token_to_kv_pool=pool,
            request_window_controller=None,
            forward_metadata=fm,
            page_size=128,
            _dsv4_index_topk=4,
            _dsv41_index_q=lambda *args, **kwargs: (
                torch.zeros((2, 4, 64), dtype=torch.uint8),
                torch.zeros((2, 4, 2, 2), dtype=torch.uint8),
                torch.ones((2, 4)),
                1.0,
            ),
        )
        layer = SimpleNamespace(
            layer_id=3,
            compress_ratio=2,
            indexer=SimpleNamespace(
                uses_candidates=False,
                is_candidate_source=False,
                candidate_block_size=0,
            ),
        )
        batch = SimpleNamespace(
            out_cache_loc=torch.tensor([256, 257]),
            forward_mode=SimpleNamespace(
                is_extend=lambda: True, is_target_verify=lambda: True
            ),
        )
        logical = torch.tensor([[0, 7, 12, 23], [1, 6, 9, 17]], dtype=torch.int32)
        with patch(
            "sglang.srt.hardware_backend.npu.dsv4.dsv41_deepinfer_indexer.mqa_topk",
            return_value=(logical, None),
        ) as call:
            result, _ = index_topk(
                backend, layer, None, None, torch.tensor([255, 256]), batch
            )
        self.assertIs(result, logical)
        self.assertFalse(call.call_args.kwargs.get("blocked", False))
        self.assertIs(call.call_args.args[3], cache)
        self.assertEqual(call.call_args.args[4].tolist(), [128, 128])
        self.assertEqual(call.call_args.args[6].tolist(), [[5], [5]])

    def test_prefill_chunks_split_requests_without_expanding_full_query_table(self):
        from sglang.srt.hardware_backend.npu.dsv4 import (
            dsv41_deepinfer_indexer as runtime,
        )

        cache = torch.zeros((4, 64, 1, 68), dtype=torch.uint8)
        pool = SimpleNamespace(
            get_index_k_page_size=lambda ratio: 64,
            get_index_k_combined=lambda layer: cache,
        )
        fm = SimpleNamespace(
            actual_seq_lengths_kv=torch.tensor([10, 20], dtype=torch.int32),
            actual_seq_lengths_q_pa=torch.tensor([0, 3, 5], dtype=torch.int32),
            c1_index_page_table=torch.tensor([[1], [2]], dtype=torch.int32),
            dsv41_deepinfer_plans={},
        )
        backend = SimpleNamespace(
            token_to_kv_pool=pool,
            request_window_controller=None,
            forward_metadata=fm,
            page_size=128,
            _dsv4_index_topk=1,
            _dsv41_index_q=lambda *args, **kwargs: (
                torch.zeros((5, 4, 64), dtype=torch.uint8),
                torch.zeros((5, 4, 2, 2), dtype=torch.uint8),
                torch.ones((5, 4)),
                1.0,
            ),
        )
        layer = SimpleNamespace(
            layer_id=3,
            compress_ratio=1,
            indexer=SimpleNamespace(
                uses_candidates=False,
                is_candidate_source=False,
                candidate_block_size=0,
            ),
        )
        batch = SimpleNamespace(
            out_cache_loc=torch.arange(128, 133),
            seq_lens_cpu=torch.tensor([10, 20]),
            forward_mode=SimpleNamespace(
                is_extend=lambda: True, is_target_verify=lambda: False
            ),
        )
        calls = []

        def select(q, scales, weights, cache, visible, owners, pages, **kwargs):
            calls.append((owners.tolist(), pages.tolist(), kwargs["max_context"]))
            return (visible[:, None] - 1), None

        with (
            patch.object(runtime, "_MAX_QUERY_CHUNK", 2),
            patch.object(runtime, "_PREFILL_PLAN_BYTES", 1),
            patch.object(runtime, "mqa_topk", side_effect=select),
        ):
            result, _ = runtime.index_topk(
                backend, layer, None, None, torch.tensor([7, 8, 9, 18, 19]), batch
            )
        self.assertEqual(result.flatten().tolist(), [7, 8, 9, 18, 19])
        self.assertEqual(fm.dsv41_deepinfer_plans, {})
        self.assertEqual(
            calls,
            [([0, 0], [[1], [1]], 20), ([0, 1], [[1], [2]], 20), ([1], [[2]], 20)],
        )


if __name__ == "__main__":
    unittest.main()
