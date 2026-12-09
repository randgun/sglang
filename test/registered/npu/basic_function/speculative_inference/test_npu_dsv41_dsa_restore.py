import pytest
import torch

from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.test.ci.ci_register import register_npu_ci


register_npu_ci(est_time=10, suite="extra-a-test-npu")


@pytest.mark.parametrize("block_size", [8, 16])
def test_restore_padded_candidate_rows_on_replay(block_size):
    if not is_npu_arch35():
        pytest.skip("requires Ascend 950")
    from sglang.srt.hardware_backend.npu.dsv4.dsv41_restore_candidate_indices import (
        restore_candidate_indices_inplace_tl,
    )

    candidates = torch.tensor(
        [[9, 7, -1, 2147483647, 2, 5, 0, 4]], dtype=torch.int32, device="npu"
    )
    ids = torch.empty_like(candidates)
    restore = restore_candidate_indices_inplace_tl(8, 8, block_size)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        restore(ids, candidates)
    for first_block in (4, 11):
        candidates[0, 0] = first_block
        ids.copy_(
            torch.tensor(
                [
                    [
                        0,
                        1,
                        block_size,
                        2 * block_size,
                        -1,
                        8 * block_size,
                        7 * block_size,
                        3 * block_size,
                    ]
                ]
            )
        )
        graph.replay()
        expected = [
            first_block * block_size,
            first_block * block_size + 1,
            7 * block_size,
            -1,
            -1,
            -1,
            4 * block_size,
            -1,
        ]
        assert ids.cpu().tolist() == [expected]
