from types import SimpleNamespace

import pytest
import torch

from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=10, suite="extra-a-test-npu")


@pytest.mark.parametrize("block_size", (8, 16))
@pytest.mark.parametrize("implementation", ("tilelang", "torch"))
def test_candidate_block_max_replay(block_size, implementation):
    if not is_npu_arch35():
        pytest.skip("requires Ascend 950")
    if implementation == "tilelang":
        pytest.importorskip("tilelang")
        pytest.importorskip("tile_kernels")
        from sglang.srt.hardware_backend.npu.dsv4.dsv41_candidate_block_max import (
            block_max,
        )
    else:
        from sglang.srt.hardware_backend.npu.dsv4.dsv41_c1_candidates import (
            _torch_block_max as block_max,
        )

    # A stride wider than the logical input and a tail past a 16K tile.
    logits = torch.empty((3, 16416), dtype=torch.bfloat16, device="npu")[:, :16413]
    lengths = torch.tensor([16413, 7, 0], dtype=torch.int32, device="npu")
    logits.zero_()
    block_max(logits, lengths, block_size)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        scores, counts = block_max(logits, lengths, block_size)

    for visible in ([16413, 7, 0], [16384, 16406, 129], [1, 0, 16413]):
        source = (torch.arange(logits.numel()) % 113).reshape(logits.shape).bfloat16()
        # The next replay must read the new data, and the newest block must
        # win even when the row ends exactly on a block or tile boundary.
        source = source.roll(visible[0], dims=1)
        logits.copy_(source)
        lengths.copy_(torch.tensor(visible, dtype=torch.int32))
        graph.replay()
        got = scores.cpu()
        expected_counts = [(length + block_size - 1) // block_size for length in visible]
        assert counts.tolist() == expected_counts
        for row, count in enumerate(expected_counts):
            if count:
                expected = source[row, : (count - 1) * block_size].view(
                    -1, block_size
                ).amax(dim=1)
                torch.testing.assert_close(got[row, : count - 1], expected)
                assert got[row, count - 1] == torch.inf


def test_paged_source_publishes_candidates_to_c1_consumer():
    if not is_npu_arch35():
        pytest.skip("requires Ascend 950")
    from sglang.srt.hardware_backend.npu.attention.ascend_dsv4_backend import (
        DeepseekV4AscendAttnBackend,
    )
    from sglang.srt.hardware_backend.npu.dsv4.dsv41_c1_candidates import candidate_ops
    from sglang.srt.hardware_backend.npu.dsv4.dsv41_c1_mqa import (
        c1_decode_topk,
        c1_mqa_ops,
    )
    from sglang.srt.model_executor.forward_context import ForwardContext, forward_context

    ops = candidate_ops()
    if ops is None or c1_mqa_ops() is None:
        pytest.skip("requires the dense and sparse paged Indexer bindings")

    rows, heads, page_size = 4, 32, 128
    q = torch.full((rows, heads, 64), 0x22, dtype=torch.uint8, device="npu")
    scales = torch.full((rows, heads, 2, 2), 127, dtype=torch.uint8, device="npu")
    weights = torch.ones((rows, heads), dtype=torch.bfloat16, device="npu")
    cache = torch.full((4, page_size * 68), 127, dtype=torch.uint8, device="npu")
    keys = cache[:, : page_size * 64].view(4, page_size, 64)
    final = torch.tensor([512], dtype=torch.int32, device="npu")
    metadata = SimpleNamespace(
        actual_seq_lengths_q_pa=torch.tensor([0, rows], dtype=torch.int32, device="npu"),
        c1_index_page_table=torch.tensor([[0, 1, 2, 3]], dtype=torch.int32, device="npu"),
    )
    backend = SimpleNamespace(
        forward_metadata=metadata,
        token_to_kv_pool=SimpleNamespace(
            get_mqa_index_cache=lambda layer: cache,
            get_index_k_page_size=lambda ratio: page_size,
        ),
        use_dsv41_flashmla=False,
        _dsv4_index_topk=4,
        _dsv41_paged_candidate_ops=lambda mode: ops,
        _dsv41_index_q=lambda *args, **kwargs: (q, scales, weights),
        _dsv41_qli_kv_lens=lambda *args, **kwargs: final,
    )
    batch = SimpleNamespace(forward_mode=None)
    layer = SimpleNamespace(
        layer_id=20,
        compress_ratio=1,
        indexer=SimpleNamespace(
            owns_k=True, is_candidate_source=True,
            candidate_block_size=8, candidate_topk_blocks=32,
        ),
    )

    def set_peaks(first):
        keys.fill_(0x22)
        page, offset = divmod(first, page_size)
        keys[page, offset : offset + 4].fill_(0x77)

    def run():
        with forward_context(ForwardContext(attn_backend=None)):
            DeepseekV4AscendAttnBackend._low_ratio_index_topk(
                backend, layer, None, None, q, None, batch, store_index_k=False,
            )
            blocks, counts = metadata.dsv41_candidate_blocks
            consumers = [
                c1_decode_topk(
                    metadata, q, scales, weights, cache, page_size, final,
                    blocks, counts, 8, k=4,
                    source_rows=metadata.dsv41_c1_source_rows,
                )
                for _ in range(4)
            ]
            return metadata.c1_topk_indices, blocks, counts, consumers

    set_peaks(8)
    run()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        indices, blocks, counts, consumers = run()

    for first, length in ((8, 512), (320, 385), (24, 71)):
        set_peaks(first)
        final.fill_(length)
        graph.replay()
        expected = torch.arange(first, first + 4, dtype=torch.int32).repeat(rows, 1)
        for output in [indices, *consumers]:
            torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
        for row, (selected, count) in enumerate(zip(blocks.squeeze(1).tolist(), counts.flatten().tolist(), strict=True)):
            live_blocks = (length - rows + row + 8) // 8
            assert count == min(live_blocks, 32)
            assert live_blocks - 1 in selected[:count]
            assert selected[:count] == sorted(selected[:count])
