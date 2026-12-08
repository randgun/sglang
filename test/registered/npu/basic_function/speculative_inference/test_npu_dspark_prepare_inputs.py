from unittest.mock import patch

import pytest
import torch

from sglang.kernels.ops.speculative import cache_locs
from sglang.srt.hardware_backend.npu.utils import is_ascend_950
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=10, suite="extra-a-test-npu")


@pytest.mark.parametrize("width,strided", [(4, False), (5, True)])
def test_dspark_verify_window_assigns_slots_positions_and_anchor(width, strided):
    if not is_ascend_950():
        pytest.skip("requires Ascend 950")

    batch, pool_len = 8, 131_200
    step = 2 if strided else 1
    row_stride = pool_len * step + (16 if strided else 0)
    table = torch.arange(2 * batch * row_stride, dtype=torch.int32, device="npu")
    table = table.view(2 * batch, row_stride)[:, : pool_len * step : step]
    # The strided case also exercises int32 sources with int64 addressing and output.
    input_dtype = torch.int32 if strided else torch.int64
    rows = torch.arange(batch * step, device="npu", dtype=input_dtype)
    requests = (rows + 1)[::step]
    starts = (130_992 + rows.to(torch.int64))[::step]
    bonus = (100 + rows)[::step]
    position_storage = torch.full(
        (batch, width * step), -7, device="npu", dtype=torch.int64
    )
    positions = position_storage[:, ::step]
    anchors = torch.full((batch, width * step + 1), -7, device="npu", dtype=torch.int64)
    offsets = torch.arange(width, device="npu", dtype=torch.int64)

    def run():
        return cache_locs.assign_extend_cache_locs_uniform_func(
            requests,
            table,
            starts,
            batch,
            width,
            requests.device,
            positions_out=positions,
            anchor_src=bonus,
            anchor_out=anchors[:, : width * step : step],
        )

    def verify(out):
        expected_pos = starts[:, None] + offsets
        expected_slots = table[requests.long()[:, None], expected_pos].reshape(-1)
        assert out.dtype == torch.int32
        torch.testing.assert_close(out, expected_slots, rtol=0, atol=0)
        torch.testing.assert_close(positions, expected_pos, rtol=0, atol=0)
        torch.testing.assert_close(anchors[:, 0], bonus.to(anchors.dtype), rtol=0, atol=0)
        assert torch.all(anchors[:, 1:] == -7)
        if strided:
            assert torch.all(position_storage[:, 1::step] == -7)

    with patch.object(
        cache_locs,
        "assign_extend_cache_locs_func",
        side_effect=AssertionError("expected fused NPU dispatch"),
    ):
        verify(run())
        if width == 4:
            graph = torch.npu.NPUGraph()
            torch.npu.synchronize()
            with torch.npu.graph(graph):
                out = run()
            starts.add_(3)
            bonus.add_(29)
            graph.replay()
            verify(out)


def test_npu_fusion_fallback_and_cached_soc_check(monkeypatch):
    soc_calls = 0

    def fake_soc():
        nonlocal soc_calls
        soc_calls += 1
        return True

    fallback_calls = 0

    def fake_fallback(**kwargs):
        nonlocal fallback_calls
        fallback_calls += 1
        return torch.zeros(
            kwargs["batch_size"] * kwargs["draft_token_num"], dtype=torch.int32
        )

    cache_locs._is_ascend_950.cache_clear()
    try:
        monkeypatch.setattr(cache_locs, "_is_npu", True)
        monkeypatch.setattr(cache_locs, "is_ascend_950", fake_soc, raising=False)
        monkeypatch.setattr(cache_locs, "assign_extend_cache_locs_func", fake_fallback)
        monkeypatch.setattr(
            cache_locs,
            "assign_extend_cache_locs_uniform",
            lambda *args, **kwargs: (_ for _ in ()).throw(
                AssertionError("unexpected fused kernel dispatch")
            ),
        )

        assert cache_locs._is_ascend_950() is True
        assert cache_locs._is_ascend_950() is True
        assert soc_calls == 1

        batch, width = 2, 4
        requests = torch.tensor([1, 3], dtype=torch.int64)
        starts = torch.tensor([2, 4], dtype=torch.int64)
        table = torch.zeros((4, 16), dtype=torch.int32)
        bonus = torch.tensor([10, 20], dtype=torch.int64)
        anchors = torch.zeros((batch, width), dtype=torch.int64)
        # The feature-off path and empty batches keep their existing fallback.
        out = cache_locs.assign_extend_cache_locs_uniform_func(
            requests, table, starts, batch, width, requests.device
        )
        assert out.dtype == torch.int32
        out = cache_locs.assign_extend_cache_locs_uniform_func(
            requests[:0],
            table,
            starts[:0],
            0,
            width,
            requests.device,
            anchor_src=bonus[:0],
            anchor_out=anchors[:0],
        )
        assert out.dtype == torch.int32
        assert out.numel() == 0
        assert fallback_calls == 2
    finally:
        cache_locs._is_ascend_950.cache_clear()
