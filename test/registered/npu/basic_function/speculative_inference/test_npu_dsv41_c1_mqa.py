from types import SimpleNamespace

import pytest
import torch

from sglang.srt.hardware_backend.npu.attention.ascend_dsv4_backend import (
    DeepseekV4AscendAttnBackend,
)
from sglang.srt.hardware_backend.npu.dsv4 import dsv41_c1_mqa
from sglang.srt.hardware_backend.npu.dsv4.dsv41_c1_mqa import c1_decode_topk, c1_mqa_ops
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.test.ci.ci_register import register_npu_ci


register_npu_ci(est_time=10, suite="extra-a-test-npu")


@pytest.mark.parametrize(
    ("in_capture", "out_of_graph", "should_refresh"),
    [(True, True, True), (True, False, False), (False, True, True), (False, False, True)],
)
def test_graph_bucket_ready_before_first_paged_read(in_capture, out_of_graph, should_refresh):
    # Index-K pages start with a sentinel. The out-of-graph consumer can run
    # during warmup, before the first live replay.
    fm = SimpleNamespace()
    if out_of_graph:
        fm.dsv41_verify_metadata_out_of_graph = True
    calls = []
    batch = object()
    backend = SimpleNamespace()

    def stage(key, forward_batch, capture):
        assert key == 8 and forward_batch is batch and capture is in_capture
        calls.append("stage")
        return fm

    def context(forward_batch):
        assert forward_batch is batch and backend.forward_metadata is fm
        calls.append("context")
        return fm

    backend._stage_dsv4_graph_block_tables = stage
    backend._build_dsv4_graph_replay_ctx = context
    backend._refresh_dsv4_graph_replay = lambda ctx: calls.append("refresh")
    DeepseekV4AscendAttnBackend._apply_dsv4_graph_metadata(
        backend, metadata_key=8, forward_batch=batch, in_capture=in_capture
    )
    assert calls == (["stage", "context", "refresh"] if should_refresh else ["stage"])


def test_c1_waits_for_verify_pages_before_scoring(monkeypatch):
    calls = []
    topk = object()
    final_lens = torch.tensor([128], dtype=torch.int32)

    def query(*args, **kwargs):
        calls.append("query")
        return None, None, None

    def score(*args, source_rows, split_dsa):
        assert not split_dsa
        calls.append("score")
        assert args[6] is final_lens
        assert source_rows is None
        return topk

    def read_lengths(batch, *, dtype):
        assert dtype is None
        return final_lens

    monkeypatch.setattr(dsv41_c1_mqa, "c1_decode_topk", score)
    table = SimpleNamespace(
        get_mqa_index_cache=lambda layer_id: object(),
        get_index_k_page_size=lambda ratio: 128,
    )
    backend = SimpleNamespace(
        forward_metadata=SimpleNamespace(
            dsv41_candidate_blocks=(torch.zeros((4, 1, 1)), None)
        ),
        token_to_kv_pool=table,
        _dsv41_use_paged_mqa=lambda mode, ratio: True,
        _dsv41_index_q=query,
        _dsv41_qli_kv_lens=read_lengths,
        _dsv4_index_topk=4,
        join_verify_index_metadata=lambda: calls.append("index_ready"),
    )
    layer = SimpleNamespace(
        layer_id=24, compress_ratio=1, indexer=SimpleNamespace(candidate_block_size=8)
    )

    result = DeepseekV4AscendAttnBackend._dsv41_index_qsli_topk(
        backend, layer, None, torch.empty(4, 1), None, SimpleNamespace(forward_mode=None)
    )

    assert calls == ["query", "index_ready", "score"]
    assert result is topk


def test_c1_mqa_reloads_shared_keys_on_each_graph_replay():
    if not is_npu_arch35() or c1_mqa_ops() is None:
        pytest.skip("requires Ascend 950 with DeepGEMM and DeepSelect")

    rows, heads, page_size, block_size = 4, 32, 128, 8
    q = torch.full((rows, heads, 64), 0x22, dtype=torch.uint8, device="npu")
    scales = torch.full((rows, heads, 2, 2), 127, dtype=torch.uint8, device="npu")
    weights = torch.ones((rows, heads), dtype=torch.bfloat16, device="npu")
    packed = torch.full((2, page_size * 68), 127, dtype=torch.uint8, device="npu")
    keys = packed[:, :page_size * 64].view(2, page_size, 64)

    def set_peaks(first):
        # FP4 1.0 in every lane, or 6.0 for the four winning tokens.
        keys.fill_(0x22)
        page, offset = divmod(first, page_size)
        keys[page, offset:offset + 4].fill_(0x77)

    metadata = SimpleNamespace(
        actual_seq_lengths_q_pa=torch.tensor([0, rows], dtype=torch.int32, device="npu"),
        c1_index_page_table=torch.tensor(
            [[0, 0, 1, 0]], dtype=torch.int32, device="npu"
        )[:, ::2],
    )
    final = torch.tensor([2 * page_size], dtype=torch.int64, device="npu")
    # QLI's candidate order can differ from logical order.
    blocks = torch.arange(31, -1, -1, dtype=torch.int32, device="npu").repeat(rows, 1, 1)
    counts = torch.full((rows, 1), 32, dtype=torch.int32, device="npu")

    def run():
        outputs = []
        with forward_context(ForwardContext(attn_backend=None)):
            for _ in range(2):
                outputs.append(c1_decode_topk(
                    metadata, q, scales, weights, packed, page_size, final,
                    blocks, counts, block_size, k=4,
                ))
        return outputs

    set_peaks(8)
    run()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        outputs = run()

    for first in (8, 168, 8):
        set_peaks(first)
        graph.replay()
        expected = torch.arange(first, first + 4, dtype=torch.int32).repeat(rows, 1)
        for output in outputs:
            torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)


def test_c1_plan_ignores_padding_and_tracks_a_selected_partial_block():
    if not is_npu_arch35():
        pytest.skip("requires Ascend 950")

    candidates = torch.tensor(
        [[2, 0, 0, 0, 99, 0], [0, 0, 1, 0, 2, 0], [99, 0, 99, 0, 99, 0]],
        dtype=torch.int32,
        device="npu",
    )[:, None, ::2]
    counts = torch.tensor([2, 2, 0], dtype=torch.int32, device="npu")
    final = torch.tensor([19], dtype=torch.int32, device="npu")
    cu_query = torch.tensor([0, 2], dtype=torch.int32, device="npu")
    pages = torch.tensor([[0]], dtype=torch.int32, device="npu")
    pad = torch.iinfo(torch.int32).max

    def prepare():
        return dsv41_c1_mqa._prepare_plan(
            lambda *args: args[0], final, cu_query, pages, candidates, counts, 128, 8
        )

    prepare()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        plan = prepare()

    graph.replay()
    assert plan.blocks.cpu().tolist() == [[0, 2, pad], [0, 1, pad], [pad] * 3]
    assert plan.compact_lens.cpu().tolist() == [10, 16, 0]

    final.fill_(22)
    counts[1] = 3
    graph.replay()
    assert plan.blocks.cpu().tolist() == [[0, 2, pad], [0, 1, 2], [pad] * 3]
    assert plan.compact_lens.cpu().tolist() == [13, 22, 0]
