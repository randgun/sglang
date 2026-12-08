import unittest
from types import SimpleNamespace

import torch
import torch_npu  # noqa: F401

from sglang.srt.hardware_backend.npu.attention.ascend_dsv4_backend import (
    DeepseekV4AscendAttnBackend,
)
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.srt.layers.attention.dsv4.metadata import expand_index_page_table
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DSV41_INDEX_PAGE_SIZE
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=25, suite="extra-a-test-npu")


def capture_verify_replay(config, batch_size, overlap):
    device, page_size, width = "npu", 128, 4
    window = config["sliding_window"]
    rows = batch_size * width
    backend = object.__new__(DeepseekV4AscendAttnBackend)
    backend.token_to_kv_pool = SimpleNamespace(has_mqa_index_cache=lambda ratio: False)
    backend._dsv4_compress_ratios = config["compress_ratios"]
    backend._dsv4_unique_compress_ratios = sorted(set(config["compress_ratios"]))
    backend._dsv41_index_source_layers = config["index_source_layer_ids"]
    backend._dsv41_candidate_source_layer = config["candidate_source_layer_id"]
    backend._dsv41_candidate_block_size = config["candidate_block_size"]
    backend._dsv41_candidate_topk_blocks = config["candidate_topk_blocks"]
    backend._dsv4_index_topk = config["index_topk"]
    backend._dsv4_index_n_heads = config["index_n_heads"]
    backend._dsv4_index_head_dim = config["index_head_dim"]
    backend._dsv4_sliding_window_size = window
    backend._dsv4_graph_tokens_per_req = width
    backend.page_size = page_size
    backend.use_dsv41_flashmla = True

    def int_zeros(*shape):
        return torch.zeros(shape, dtype=torch.int32, device=device)

    block_tables = int_zeros(batch_size, 1056)
    backend.graph_metadata = {
        f"dsv41_index_page_table_c{ratio}": torch.zeros_like(
            expand_index_page_table(
                block_tables,
                full_page_size=page_size,
                compress_ratio=ratio,
                index_page_size=DSV41_INDEX_PAGE_SIZE,
            )
        )
        for ratio in (1, 2)
    }
    seq_lens = int_zeros(batch_size)
    live = torch.zeros(batch_size, dtype=torch.bool, device=device)
    positions = torch.zeros(rows, dtype=torch.int64, device=device)
    slots = positions.clone()
    metadata = SimpleNamespace(
        block_tables=block_tables,
        seqused=int_zeros(batch_size),
        actual_seq_lengths_q_pa=torch.arange(
            0, rows + 1, width, dtype=torch.int32, device=device
        ),
        actual_seq_lengths_kv=int_zeros(batch_size),
        dsv41_live_mask_buf=live.repeat_interleave(width),
        dsv41_verify_metadata_in_graph=True,
        dsv41_verify_metadata_multi_stream=overlap,
        dsv41_verify_index_lengths=(
            {
                1: (int_zeros(batch_size), None),
                2: (int_zeros(batch_size), int_zeros(batch_size)),
            }
            if overlap
            else None
        ),
    )
    backend.forward_metadata = metadata
    batch = SimpleNamespace(
        positions=positions,
        out_cache_loc=slots,
        seq_lens=seq_lens,
        batch_size=batch_size,
        forward_mode=ForwardMode.TARGET_VERIFY,
    )
    backend._init_dsv41_graph_metadata(
        metadata, batch_size, width, device, forward_batch=batch
    )
    metadata.request_window_layout = SimpleNamespace(
        indices=metadata.dsv41_win_sparse_indices,
        lengths=metadata.dsv41_win_topk_length,
    )

    def refresh_window(layout, _batch):
        metadata.seqused.copy_(torch.where(live, width, 0))
        metadata.actual_seq_lengths_kv.copy_(torch.where(live, seq_lens + width, 1))
        metadata.dsv41_live_mask_buf.copy_(live.repeat_interleave(width))
        backend._dsv41_fill_window_buffers(
            positions=positions,
            live_mask=metadata.dsv41_live_mask_buf,
            indices=layout.indices,
            lengths=layout.lengths,
        )

    backend.request_window_controller = SimpleNamespace(refresh_graph_in_graph=refresh_window)
    attention_names = [
        "dsv41_win_topk_length",
        "dsv41_win_sparse_indices",
        *[
            f"{key}{ratio}"
            for ratio in (1, 2)
            for key in ("positions_cmp_padding_c", "dsv41_cmp_topk_length_c")
        ],
        "c1_loc",
        "c2_loc",
    ]
    attention = {name: getattr(metadata, name).clone() for name in attention_names}
    index = {
        "c1_index_pages": metadata.c1_index_page_table.clone(),
        "c2_index_pages": metadata.c2_index_page_table.clone(),
        "ratio1_lengths": int_zeros(batch_size),
        "ratio2_lengths": int_zeros(batch_size),
        "ratio2_residual": int_zeros(batch_size),
    }
    used_keys = ("c2a_qli_metadata", "c1a_qli_candidate_metadata", "c1a_qsli_metadata")
    for key in used_keys:
        index[key] = metadata.kernel_metadata[key].clone()

    def forward():
        backend.init_forward_metadata_in_graph(batch)
        backend._join_verify_attention_metadata()
        for name, dst in attention.items():
            dst.copy_(getattr(metadata, name))
        backend.join_verify_index_metadata()
        for ratio in (1, 2):
            index[f"c{ratio}_index_pages"].copy_(
                getattr(metadata, f"c{ratio}_index_page_table")
            )
            lengths, residual = backend._dsv41_index_input_lengths(
                batch, ratio, with_residual=True
            )
            index[f"ratio{ratio}_lengths"].copy_(lengths)
            if residual is not None:
                index["ratio2_residual"].copy_(residual)
        for key in used_keys:
            index[key].copy_(metadata.kernel_metadata[key])

    def stage(step):
        rank_ids = torch.arange(batch_size, dtype=torch.int32)
        prefix = 126975 + step * 137 + rank_ids * 157
        live_rows = (
            (rank_ids + step) % 2 == 0
            if step % 3 == 1
            else torch.full((batch_size,), step % 3 == 0)
        )
        pos = prefix[:, None] + torch.arange(width)
        positions.copy_(torch.where(live_rows[:, None], pos, 0).reshape(-1))
        slot_rows = pos + page_size * (rank_ids[:, None] + 1)
        slots.copy_(torch.where(live_rows[:, None], slot_rows, 0).reshape(-1))
        seq_lens.copy_(prefix)
        live.copy_(live_rows)
        pages = torch.arange(block_tables.shape[1], dtype=torch.int32)
        block_tables.copy_(pages + 1 + rank_ids[:, None] * (pages.numel() + 1) + step)
        final = torch.where(live_rows, prefix + width, 1)
        return {
            "ratio1_lengths": final,
            "ratio2_lengths": final // 2,
            "ratio2_residual": final % 2,
        }

    stage(0)
    forward()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        forward()

    def replay(step):
        reference = stage(step)
        graph.replay()
        output = {name: buffer.cpu() for name, buffer in (attention | index).items()}
        for name, expected in reference.items():
            torch.testing.assert_close(output[name], expected, rtol=0, atol=0, msg=name)
        return output

    return SimpleNamespace(replay=replay, backend=backend)


@unittest.skipUnless(
    torch.npu.is_available() and is_npu_arch35(),
    "Requires Ascend A5",
)
class TestDSV41VerifyMetadataGraph(unittest.TestCase):
    def test_side_stream_matches_serial_metadata(self):
        # Exercise a plain ratio-2 indexer, a ratio-1 candidate publisher,
        # and a later ratio-1 QSLI consumer without loading a checkpoint.
        config = {
            "sliding_window": 128,
            "compress_ratios": (2, 1, 1),
            "index_source_layer_ids": (0, 1, 2),
            "index_n_heads": 32,
            "index_head_dim": 128,
            "index_topk": 512,
            "candidate_source_layer_id": 1,
            "candidate_topk_blocks": 2048,
            "candidate_block_size": 8,
        }
        torch.npu.set_device(0)
        for batch_size in (1, 4):
            serial = capture_verify_replay(config, batch_size, overlap=False)
            side = capture_verify_replay(config, batch_size, overlap=True)
            self.assertIsNone(serial.backend._verify_metadata_stream)
            self.assertIsNotNone(side.backend._verify_metadata_stream)
            for step in range(24):
                # Change lengths and page tables each replay and alternate the
                # order. Cases include all live, partial, and fully idle batches.
                first, second = (serial, side) if step % 2 == 0 else (side, serial)
                a, b = first.replay(step), second.replay(step)
                for name in a:
                    with self.subTest(batch_size=batch_size, step=step, field=name):
                        torch.testing.assert_close(a[name], b[name], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
