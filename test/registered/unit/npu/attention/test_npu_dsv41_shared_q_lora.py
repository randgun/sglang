"""One normalized Q-LoRA quantization shared by main Q and vendor QW."""

import ast
import sys
import unittest
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.hardware_backend.npu.dsv4 import dsv41_indexer_prologue as runtime
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

ROOT = Path(runtime.__file__).parents[3]


def production_function(relative, name, scope, cls=None):
    tree = ast.parse((ROOT / relative).read_text())
    nodes = tree.body
    if cls:
        nodes = next(
            n for n in nodes if isinstance(n, ast.ClassDef) and n.name == cls
        ).body
    fn = next(n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == name)
    exec("from __future__ import annotations\n" + ast.unparse(fn), scope)
    return scope[name]


class NativeMXFP8:
    pass


class TestSharedQLora(CustomTestCase):
    def setUp(self):
        self.quantize = Mock(
            side_effect=lambda x, **kw: (
                x.to(torch.float8_e4m3fn),
                torch.full((x.shape[0], 20, 2), 127, dtype=torch.uint8),
            )
        )
        self.npu = SimpleNamespace(npu_dynamic_mx_quant=self.quantize)
        self.prepared = SimpleNamespace(_npu_indexer_qw_weight=object())

    def imports(self, name):
        if name == "torch_npu":
            return self.npu
        if name.endswith("linear_method_npu"):
            return SimpleNamespace(NPUMXFP8LinearMethod=NativeMXFP8)
        raise AssertionError(name)

    def test_native_and_modelslim_share_exact_pair_with_vendor(self):
        q = torch.full((3, 1280), 0.5, dtype=torch.bfloat16)
        for main in (
            SimpleNamespace(quant_method=NativeMXFP8()),
            SimpleNamespace(
                quant_method=object(), scheme=SimpleNamespace(kernel=NativeMXFP8())
            ),
        ):
            with (
                self.subTest(main=main),
                patch.object(
                    runtime.importlib, "import_module", side_effect=self.imports
                ),
            ):
                pair = runtime.share_q_lora_for_indexer(main, self.prepared, q)
            self.assertIsInstance(pair, tuple)
            self.assertEqual(pair[0].dtype, torch.float8_e4m3fn)
            self.assertEqual(pair[1].shape, (3, 20, 2))
            self.prepared._npu_indexer_qw_head = object()
            self.prepared._npu_indexer_qw_scale = object()
            self.prepared.head_weight_scale = 0.125
            with (
                patch.object(
                    runtime, "indexer_prologue_qw", return_value=(1, 2, 3)
                ) as vendor,
                patch.object(
                    runtime.importlib,
                    "import_module",
                    side_effect=AssertionError("second quantization"),
                ),
            ):
                runtime.run_indexer_qw(
                    self.prepared,
                    torch.ones((3, 5120), dtype=torch.bfloat16),
                    pair,
                    torch.ones((3, 64)),
                    torch.zeros((3, 64)),
                )
            self.assertIs(vendor.call_args.args[1], pair[0])
            self.assertEqual(vendor.call_args.args[4].data_ptr(), pair[1].data_ptr())
        self.assertEqual(self.quantize.call_count, 2)

    def test_unsupported_unprepared_padded_and_empty_keep_original(self):
        q = torch.ones((2, 1280), dtype=torch.bfloat16)
        for main, idx, value in (
            (SimpleNamespace(quant_method=object()), self.prepared, q),
            (SimpleNamespace(quant_method=NativeMXFP8()), None, q),
            (
                SimpleNamespace(quant_method=NativeMXFP8(), mxfp8_tp_padding=(1, 1)),
                self.prepared,
                q,
            ),
            (SimpleNamespace(quant_method=NativeMXFP8()), self.prepared, q[:0]),
        ):
            with (
                self.subTest(main=main, rows=value.shape[0]),
                patch.object(
                    runtime.importlib, "import_module", side_effect=self.imports
                ),
            ):
                self.assertIs(runtime.share_q_lora_for_indexer(main, idx, value), value)
        self.quantize.assert_not_called()

    def test_next_forward_quantizes_current_data_without_retaining_old_pair(self):
        q = torch.full((2, 1280), 0.5, dtype=torch.bfloat16)
        main = SimpleNamespace(quant_method=NativeMXFP8())
        with patch.object(runtime.importlib, "import_module", side_effect=self.imports):
            previous = runtime.share_q_lora_for_indexer(main, self.prepared, q)
            q.fill_(1.5)
            current = runtime.share_q_lora_for_indexer(main, self.prepared, q)
        self.assertEqual(self.quantize.call_count, 2)
        self.assertNotEqual(previous[0].data_ptr(), current[0].data_ptr())
        torch.testing.assert_close(previous[0].float(), torch.full((2, 1280), 0.5))
        torch.testing.assert_close(current[0].float(), torch.full((2, 1280), 1.5))

    def test_backend_query_padding_slices_both_pair_members(self):
        method = production_function(
            "hardware_backend/npu/attention/ascend_dsv4_backend.py",
            "forward_low_ratio_sources",
            {},
            "LowRatioCompressAscendBackendMixin",
        )
        index = Mock()
        backend = SimpleNamespace(
            forward_metadata=SimpleNamespace(),
            tail_source_kv_layer_id=None,
            _dsv41_query_row_count=lambda batch: 3,
            _low_ratio_index_topk=index,
        )
        pair = (torch.zeros((5, 1280)), torch.zeros((5, 20, 2), dtype=torch.uint8))
        method(
            backend,
            layer=SimpleNamespace(layer_id=7, compressor=None, indexer=object()),
            x=torch.zeros((5, 5120)),
            q_lora=pair,
            positions=torch.arange(5),
            forward_batch=SimpleNamespace(
                forward_mode=SimpleNamespace(is_idle=lambda: False),
                encoder_swa_replay=False,
            ),
        )
        received = index.call_args.args[3]
        self.assertEqual([t.shape[0] for t in received], [3, 3])
        self.assertEqual([t.data_ptr() for t in received], [t.data_ptr() for t in pair])

    def test_tail_eager_break_preserves_and_slices_pair(self):
        source = Mock()
        batch = SimpleNamespace(global_num_token_non_padded_cpu=3)
        scope = {
            "get_tc_piecewise_forward_context": lambda: SimpleNamespace(
                forward_batch=batch
            ),
            "get_attn_backend": lambda: SimpleNamespace(
                forward_low_ratio_sources=source
            ),
            "_is_hip": False,
        }
        method = production_function(
            "models/deepseek_v4.py", "deepseek_v4_low_ratio_sources", scope
        )
        pair = (torch.zeros((5, 1280)), torch.zeros((5, 20, 2), dtype=torch.uint8))
        method(object(), torch.zeros((5, 5120)), pair, torch.arange(5))
        received = source.call_args.kwargs["q_lora"]
        self.assertEqual([t.shape[0] for t in received], [3, 3])
        self.assertEqual([t.data_ptr() for t in received], [t.data_ptr() for t in pair])

    def test_main_npu_path_passes_same_local_pair_to_indexer_and_tail(self):
        unified = SimpleNamespace(
            is_unified_kv_fp8=lambda: False, is_unified_kv_triton=lambda: False
        )
        from sglang.srt.environ import envs

        for tail in (False, True):
            main_inputs = []

            class MainLinear:
                quant_method = NativeMXFP8()

                def __call__(self, value):
                    main_inputs.append(value)
                    rows = (
                        value[0].shape[0]
                        if isinstance(value, tuple)
                        else value.shape[0]
                    )
                    return torch.zeros((rows, 1024), dtype=torch.bfloat16), None

            index = Mock()
            backend = SimpleNamespace(
                store_cache=Mock(), forward_low_ratio_sources=index
            )
            qkv = torch.ones((3, 1792), dtype=torch.bfloat16)
            layer = SimpleNamespace(
                use_v41f_qkv_lora=False,
                fuse_wqa_wkv=True,
                wqkv_a=lambda x: (qkv, None),
                q_lora_rank=1280,
                use_fused_qk_norm_rope=False,
                q_norm=lambda q: q * 0.5,
                wq_b=MainLinear(),
                n_local_heads=2,
                head_dim=512,
                q_head_norm=False,
                kv_norm=lambda kv: kv,
                qk_nope_head_dim=448,
                _get_npu_rope_position_cache=lambda *a, **kw: (None, None),
                layer_id=7,
                is_dsv41=True,
                compress_ratio=1,
                compressor=None,
                indexer=self.prepared,
            )
            scope = {
                "torch": torch,
                "envs": envs,
                "_is_npu": True,
                "_is_hip": False,
                "is_cp_active": lambda batch: False,
                "get_forward": lambda: SimpleNamespace(sp_active=False),
                "in_replay_tail_graph": lambda: tail,
                "Dsv4NpuRoPE": SimpleNamespace(
                    apply_rotary_mul_inplace=lambda *a, **kw: None
                ),
                "_NPUTailAttentionInputs": namedtuple("Tail", "swa_k q_lora"),
                "_low_ratio_sources_break": lambda *a: False,
            }
            prepare = production_function(
                "models/deepseek_v4.py", "_forward_prepare", scope, "MQALayer"
            )
            mode = SimpleNamespace(
                is_decode_or_idle=lambda: True, is_target_verify=lambda: False
            )
            with (
                self.subTest(tail=tail),
                envs.SGLANG_OPT_NPU_DSV41_DEEPINFER_INDEXER.override(True),
                patch.dict(
                    sys.modules,
                    {"sglang.srt.layers.attention.dsv4.unified_kv_gate": unified},
                ),
                patch.object(
                    runtime.importlib, "import_module", side_effect=self.imports
                ),
            ):
                _, _, tail_inputs = prepare(
                    layer,
                    torch.zeros((3, 5120), dtype=torch.bfloat16),
                    torch.arange(3),
                    SimpleNamespace(forward_mode=mode),
                    backend,
                )
            received = tail_inputs.q_lora if tail else index.call_args.kwargs["q_lora"]
            self.assertIsInstance(main_inputs[0], tuple)
            self.assertIs(received, main_inputs[0])
        self.assertEqual(self.quantize.call_count, 2)


if __name__ == "__main__":
    unittest.main()
