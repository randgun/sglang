import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import sglang.srt.layers.quantization  # noqa: F401 (initialize the registry first)
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.prefill_workspace import (
    prefill_workspace_bytes,
    run_tiled_experts,
    tiled_wo_a,
)
from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
    NPUW4A8MXFP4MoEMethod,
)
from sglang.srt.hardware_backend.npu.quantization.moe_utils import (
    create_ascend_moe_runner,
)
from sglang.srt.hardware_backend.npu.quantization.prefill_runner import (
    WorkspaceTiledAscendRunner,
)
from sglang.srt.layers.moe.moe_runner.runner import MoeRunner
from sglang.srt.layers.moe.token_dispatcher.ascend_ops import (
    AscendOpsCombineInput,
    AscendOpsDispatchOutput,
    _AllGatherState,
    _AllToAllVState,
)
from sglang.srt.model_executor.runner_utils.prefill_graph import prefill_graph_scope
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class TestPrefillWorkspace(unittest.TestCase):
    def test_factory_keeps_collectives_outside_tile_loop(self):
        mx = NPUW4A8MXFP4MoEMethod.__new__(NPUW4A8MXFP4MoEMethod)
        for mib, gather, kernel, expected in (
            (0, False, mx, MoeRunner),
            (1, False, mx, WorkspaceTiledAscendRunner),
            (1, True, mx, MoeRunner),
            (1, False, object(), MoeRunner),
        ):
            config = SimpleNamespace(use_tp_all_gather_activation=gather)
            with (
                envs.SGLANG_NPU_PREFILL_WORKSPACE_MB.override(mib),
                patch.object(MoeRunner, "__init__", return_value=None),
            ):
                runner = create_ascend_moe_runner(
                    SimpleNamespace(), config, w13_kernel=kernel, w2_kernel=kernel
                )
            self.assertIs(type(runner), expected)

    def test_budget_units(self):
        for mib in (0, 13):
            with envs.SGLANG_NPU_PREFILL_WORKSPACE_MB.override(mib):
                self.assertEqual(prefill_workspace_bytes(), mib * 1024**2)
        with (
            envs.SGLANG_NPU_PREFILL_WORKSPACE_MB.override(-1),
            self.assertRaises(ValueError),
        ):
            prefill_workspace_bytes()

    def test_grouped_projection(self):
        # Strided input, several geometries, exact and partial last tiles.
        for rows, groups, d, rank in [(0, 2, 4, 3), (8, 1, 5, 2), (11, 3, 7, 4)]:
            x = torch.arange(rows * groups * d * 2).reshape(rows, groups, d * 2)
            x = (x % 5).bfloat16()[..., ::2]
            w = (torch.arange(groups * rank * d) % 3).bfloat16().view(groups, rank, d)
            expected = torch.einsum("tgd,grd->tgr", x, w)
            for budget_rows in (1, 4, 100):
                budget = budget_rows * groups * (d + rank) * x.element_size()
                out = tiled_wo_a(x, w, budget)
                torch.testing.assert_close(out, expected, rtol=0, atol=0)

    def test_expert_tiles(self):
        # Source ranks have unequal row counts, including an empty source.
        counts = torch.tensor([[2, 0, 3], [0, 0, 0], [0, 4, 2]])
        n, hidden, intermediate = 11, 4, 3
        x = torch.arange(n * hidden).reshape(n, hidden).float()
        ids = torch.stack((torch.arange(n) % 3, (torch.arange(n) + 1) % 3), dim=1)
        weights = torch.tensor([0.75, 0.25]).expand_as(ids)
        scale = (torch.arange(n) + 1).view(n, 1, 1)
        for mode in ("alltoallv", "allgather"):
            gathered = mode == "allgather"
            if gathered:
                state = _AllGatherState(None, [5, 0, 6], x.dtype)
                expected_factor = ((ids + 1) * weights).sum(1)
            else:
                state = _AllToAllVState(
                    None, [5, 0, 6], [5, 0, 6], weights, ids, ids, x.shape
                )
                expected_factor = torch.repeat_interleave(
                    torch.tensor([1, 2, 3]).repeat(3), counts.flatten()
                )
            dispatch = AscendOpsDispatchOutput(
                x,
                scale,
                weights if gathered else None,
                ids if gathered else None,
                None,
                1,
                mode,
                state,
                recv_counts=None if gathered else counts,
            )
            row_bytes = (2 if gathered else 1) * 2 * (2 * hidden + 3 * intermediate)
            for budget, sizes in [
                (1, [1] * n),
                (4 * row_bytes, [4, 4, 3]),
                (n * row_bytes, [n]),
            ]:
                calls = []

                def local(part, quant_info):
                    calls.append(len(part.hidden_states))
                    if gathered:
                        factor = ((part.topk_ids + 1) * part.topk_weights).sum(1)
                        part.forward_state.expanded_row_idx = part.topk_ids
                    else:
                        factor = torch.repeat_interleave(
                            torch.tensor([1, 2, 3]).repeat(3),
                            part.recv_counts.flatten(),
                        )
                        part.forward_state.local_expanded_row_idx = factor
                    value = (
                        part.hidden_states
                        * factor[:, None]
                        * part.hidden_states_scale.view(-1, 1)
                    )
                    return AscendOpsCombineInput(value, part.forward_state)

                out = run_tiled_experts(dispatch, None, local, intermediate, budget)
                torch.testing.assert_close(
                    out.hidden_states, x * expected_factor[:, None] * scale.view(n, 1)
                )
                self.assertIs(out.forward_state, state)
                self.assertEqual(calls, sizes)
                if len(sizes) > 1:
                    scratch = (
                        state.expanded_row_idx
                        if gathered
                        else state.local_expanded_row_idx
                    )
                    self.assertIsNone(scratch)

    def test_empty_rank_and_graph_or_decode_fallback(self):
        x = torch.empty(0, 8)
        state = _AllGatherState(None, [0, 0], x.dtype)
        dispatch = AscendOpsDispatchOutput(
            x,
            None,
            torch.empty(0, 2),
            torch.empty(0, 2, dtype=torch.long),
            None,
            1,
            "allgather",
            state,
        )
        runner = WorkspaceTiledAscendRunner.__new__(WorkspaceTiledAscendRunner)
        runner.config = SimpleNamespace(intermediate_size_per_partition=4)
        runner.budget = 1
        runner.fused_func = None
        runner.clear_overlap_args()
        with patch.object(MoeRunner, "run", autospec=True) as native:
            self.assertIs(runner.run(dispatch, None), native.return_value)
            native.assert_called_once_with(runner, dispatch, None)
            with prefill_graph_scope(full_graph=True):
                runner.run(dispatch, None)
            native.assert_called_with(runner, dispatch, None, None)
            for mode in ("mc2", "fused_op"):
                other = dispatch._replace(exec_mode=mode)
                runner.run(other, None)
                native.assert_called_with(runner, other, None, None)


if __name__ == "__main__":
    unittest.main()
