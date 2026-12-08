"""Parity test for the fused DSpark ring commit-inject layout kernel."""

import unittest

import torch

from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=10, suite="extra-a-test-npu")

try:  # pragma: no cover - import guard for CPU-only hosts
    import torch_npu  # noqa: F401

    _HAS_NPU = torch.npu.is_available()
except Exception:  # pragma: no cover
    _HAS_NPU = False


@unittest.skipUnless(_HAS_NPU, "NPU required")
class TestRingCommitInjectLayout(unittest.TestCase):
    def test_matches_torch_reference(self):
        from sglang.kernels.ops.speculative.dspark.dspark_verify_window import (
            build_ring_commit_inject_layout,
            build_ring_commit_inject_layout_triton,
        )

        device = "npu"
        bs, stride, ring_stride = 8, 4, 64
        req_pool = torch.arange(bs, dtype=torch.int64, device=device)
        prefix = torch.tensor(
            [0, 1, 5, 63, 64, 65, 127, 128], dtype=torch.int32, device=device
        )
        block_pos = torch.arange(stride, dtype=torch.int64, device=device)
        commit = torch.tensor(
            [0, 1, 2, 3, 4, 4, 1, 3], dtype=torch.int32, device=device
        )

        ref = build_ring_commit_inject_layout(
            req_pool_indices=req_pool,
            prefix_lens=prefix,
            block_pos_offsets=block_pos,
            commit_lens=commit,
            stride=stride,
            ring_stride=ring_stride,
        )
        got = build_ring_commit_inject_layout_triton(
            req_pool_indices=req_pool,
            prefix_lens=prefix,
            block_pos_offsets=block_pos,
            commit_lens=commit,
            stride=stride,
            ring_stride=ring_stride,
        )

        torch.testing.assert_close(got.positions, ref.positions)
        torch.testing.assert_close(got.swa_loc, ref.swa_loc)

    def test_captures_and_replays(self):
        from sglang.kernels.ops.speculative.dspark.dspark_verify_window import (
            build_ring_commit_inject_layout,
            build_ring_commit_inject_layout_triton,
        )

        device = "npu"
        bs, stride, ring_stride = 8, 4, 64
        req_pool = torch.arange(bs, dtype=torch.int64, device=device)
        prefix = torch.tensor(
            [0, 1, 5, 63, 64, 65, 127, 128], dtype=torch.int32, device=device
        )
        block_pos = torch.arange(stride, dtype=torch.int64, device=device)
        commit = torch.tensor(
            [0, 1, 2, 3, 4, 4, 1, 3], dtype=torch.int32, device=device
        )

        ref = build_ring_commit_inject_layout(
            req_pool_indices=req_pool,
            prefix_lens=prefix,
            block_pos_offsets=block_pos,
            commit_lens=commit,
            stride=stride,
            ring_stride=ring_stride,
        )

        def run():
            return build_ring_commit_inject_layout_triton(
                req_pool_indices=req_pool,
                prefix_lens=prefix,
                block_pos_offsets=block_pos,
                commit_lens=commit,
                stride=stride,
                ring_stride=ring_stride,
            )

        run()
        run()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        stream = torch.npu.Stream()
        with torch.npu.graph(graph, stream=stream):
            got = run()
        torch.npu.synchronize()

        # Scrub the captured outputs, replay, and require the kernel to refill.
        got.positions.zero_()
        got.swa_loc.zero_()
        graph.replay()
        torch.npu.synchronize()

        torch.testing.assert_close(got.positions, ref.positions)
        torch.testing.assert_close(got.swa_loc, ref.swa_loc)


if __name__ == "__main__":
    unittest.main()
