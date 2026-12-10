# SPDX-License-Identifier: Apache-2.0
"""CPU fixtures for Ascend verify-tail boundaries, shapes and comparison metrics."""

import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

SCRIPT = (
    Path(__file__).resolve().parents[3]
    / "manual/profiling/analyze_dsv41_verify_tail.py"
)
spec = importlib.util.spec_from_file_location("verify_tail_analysis", SCRIPT)
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


def event(
    name,
    ts,
    duration=1,
    stream=7,
    model=90,
    task=1,
    task_type="AI_VECTOR_CORE",
    shapes=None,
):
    # Epoch timestamps deliberately exceed exact sub-us float precision.
    from decimal import Decimal

    args = {
        "Task Type": task_type,
        "Physic Stream Id": stream,
        "Model Id": model,
        "Task Id": task,
    }
    if shapes is not None:
        args["Input Shapes"] = shapes
    return {
        "ph": "X",
        "name": name,
        "pid": 999,
        "tid": stream,
        "ts": str(Decimal("1796914157704000") + Decimal(str(ts))),
        "dur": duration,
        "args": args,
    }


def gemm(ts, n=129280, k=5120, kind="bf16", **kwargs):
    name = f"_ZN9deep_gemm14{kind}_gemm_implILNS_5MajorE0ELS1_0ELj0ELj{n}ELj{k}ELj32EE"
    return event(name, ts, duration=10, **kwargs)


class TestVerifyTailAnalysis(CustomTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def load(self, events, csv_rows=(), wrapped=False):
        events = [
            {
                "ph": "M",
                "name": "process_name",
                "pid": 999,
                "args": {"name": "Ascend Hardware"},
            }
        ] + events
        path = self.root / "trace_view.json"
        path.write_text(json.dumps({"traceEvents": events} if wrapped else events))
        if csv_rows:
            with (self.root / "kernel_details.csv").open("w") as f:
                writer = csv.DictWriter(
                    f, fieldnames=["Stream ID", "Task ID", "Model ID", "Input Shapes"]
                )
                writer.writeheader()
                writer.writerows(csv_rows)
        return analysis.load_kernels(self.root)[1]

    def test_schemas_exclude_waits_and_keep_sub_microsecond_precision(self):
        kernels = self.load(
            [
                event("sg", 0.101, duration=0.125),
                event("vllm", 0.251, duration=0.25, task_type="KERNEL_MIX_AIC"),
                event("EVENT WAIT", 0.15, duration=50, task_type="EVENT WAIT"),
                event("MEMCPY_ASYNC", 0.16, duration=30, task_type="UBDMA"),
            ],
            wrapped=True,
        )
        self.assertEqual([e["name"] for e in kernels], ["sg", "vllm"])
        self.assertAlmostEqual(kernels[1]["start_us"], 0.15)
        m = analysis.metrics(kernels, 0, 0.4)
        self.assertEqual(m["kernel_count"], 2)
        self.assertAlmostEqual(m["device_sum_us"], 0.375)
        self.assertAlmostEqual(m["compute_union_us"], 0.375)

    def test_cann_csv_geometry_target_and_complete_draft_boundaries(self):
        kernels = self.load(
            [
                event("aclnnMatmul", 0, duration=10, task=10),
                event("_row_argmax_kernel", 10, duration=2),
                event("_fused_correct_drafts_and_bonus_kernel", 12),
                event(
                    "aclnnIndexSelect_GatherV2", 13, duration=2, shapes="32,129280;8;1"
                ),
                event("aclnnArgMax", 15),
                event("LogSoftmax", 16, duration=3),
                event("aclnnGather_GatherElements", 19, shapes="32,129280;32,1"),
                event("metadata", 19, duration=6, stream=20),
                event("EVENT WAIT", 20, duration=100, task_type="EVENT WAIT"),
                event("aclnnEmbedding", 25, stream=12),
                gemm(30, stream=12, model=20),  # draft head: no accept marker
                event("draft_sampler", 40, stream=12, model=20),
                gemm(100),
                event("_finalize_accept_lens_kernel", 110),  # incomplete
            ],
            csv_rows=[
                {
                    "Stream ID": 7,
                    "Task ID": 10,
                    "Model ID": 90,
                    "Input Shapes": '"32,5120;129280,5120"',
                }
            ],
        )
        result = analysis.analyze(kernels)
        self.assertEqual(result["target_heads"], 2)
        self.assertEqual(result["incomplete_windows"], 1)
        row = result["windows"][0]
        self.assertEqual(row["tail"]["kernel_count"], 6)
        self.assertEqual(row["tail"]["wall_us"], 10)
        self.assertEqual(row["tail"]["device_sum_us"], 10)
        self.assertEqual(row["tail_to_draft"]["wall_us"], 5)
        self.assertEqual(row["tail_to_draft"]["compute_union_us"], 5)
        self.assertTrue(row["second_argmax_present"])
        self.assertEqual(row["large_vocab_gather_count"], 2)
        self.assertEqual(row["large_vocab_index_select_count"], 1)
        self.assertEqual(row["large_vocab_index_select_us"], 2)
        self.assertEqual(row["logsoftmax_count"], 1)
        self.assertEqual(row["cycle_us"], 100)

    def test_fp8_and_vllm_markers_without_csv_do_not_invent_gather_shape(self):
        kernels = self.load(
            [
                gemm(0, kind="fp8", task_type="KERNEL_AICORE", stream=150),
                event("_get_accept_result_kernel", 10, stream=150),
                event("aclnnGather_GatherElements", 11, stream=150),
                event("_finalize_sampling_kernel", 12, stream=150),
                event("_get_fused_dflash_get_input_kernel", 15, stream=300),
            ]
        )
        row = analysis.analyze(kernels)["windows"][0]
        self.assertEqual(row["tail"]["kernel_count"], 3)
        self.assertEqual(row["unknown_shape_gather_count"], 1)
        self.assertEqual(row["large_vocab_gather_count"], 0)
        self.assertEqual(row["tail_to_draft"]["wall_us"], 2)

    def test_kv_moved_before_next_lm_head_remains_in_cycle(self):
        def fixture(kv_time):
            return self.load(
                [
                    gemm(0),
                    event("_finalize_accept_lens_kernel", 10),
                    gemm(kv_time, n=5120, k=15360, kind="fp8"),
                    event("Embedding", 30, stream=9),
                    gemm(100),
                    event("_finalize_accept_lens_kernel", 110),
                    event("Embedding", 120, stream=9),
                ]
            )

        before = analysis.analyze(fixture(11))
        after = analysis.analyze(fixture(80))
        self.assertEqual(before["windows"][0]["tail_main_proj_count"], 1)
        self.assertEqual(after["windows"][0]["tail_main_proj_count"], 0)
        self.assertEqual(before["windows"][0]["cycle_main_proj_count"], 1)
        self.assertEqual(after["windows"][0]["cycle_main_proj_count"], 1)
        delta = analysis.compare(before, after)
        self.assertEqual(delta["cycle_us"], 0)
        self.assertLess(delta["tail_wall_us"], 0)
        self.assertIn("not eliminated work", after["interpretation"])

    def test_selectors_and_incomplete_window_are_explicit(self):
        kernels = self.load(
            [gemm(0), event("accept_custom", 10), event("draft_custom", 15, stream=8)]
        )
        result = analysis.analyze(
            kernels,
            target_stream="7",
            target_model="90",
            target_marker="accept_custom",
            draft_marker="draft_custom",
        )
        self.assertEqual(len(result["windows"]), 1)
        with self.assertRaisesRegex(ValueError, "No target LM heads"):
            analysis.analyze(kernels, target_stream="8", target_marker="accept_custom")
        with self.assertRaisesRegex(ValueError, "No complete"):
            analysis.analyze(
                kernels, target_marker="accept_custom", draft_marker="absent"
            )

    def test_fused_accept_tail_is_a_target_marker_without_legacy_finalize(self):
        kernels = self.load(
            [
                gemm(0),
                event("_row_argmax_kernel", 10),
                event("_static_accept_tail_kernel", 11, duration=2),
                event("Embedding", 15, stream=8),
            ]
        )
        result = analysis.analyze(kernels)
        self.assertEqual(result["target_heads"], 1)
        row = result["windows"][0]
        self.assertEqual(row["tail"]["kernel_count"], 2)
        self.assertEqual(row["tail"]["device_sum_us"], 3)
        self.assertEqual(row["argmax_count"], 1)
        self.assertFalse(row["second_argmax_present"])


if __name__ == "__main__":
    unittest.main()
