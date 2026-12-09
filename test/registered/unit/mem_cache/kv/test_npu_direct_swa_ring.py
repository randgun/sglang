"""The Decode graph may read and write the persistent SWA ring directly."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.hardware_backend.npu.dsv4.npu_request_window import (
    NPURequestWindow,
    NPURequestWindowController,
    NPURequestWindowSpec,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def make_window(capacity=256, *, dtype=torch.uint8):
    spec = NPURequestWindowSpec(
        num_slots=4,
        layers=2,
        page_size=128,
        capacity=capacity,
        workspace_rows=512,
        row_dim=528,
        row_dtype=dtype,
    )
    return NPURequestWindow(
        spec,
        state=torch.zeros((spec.layers, spec.state_rows, spec.row_dim), dtype=dtype),
        tags=torch.full((spec.layers, spec.tag_rows), -1, dtype=torch.int64),
        workspace=torch.empty((spec.workspace_rows, spec.row_dim), dtype=dtype),
    )


def make_controller(window, *, direct_ring):
    return NPURequestWindowController(
        window=window,
        page_size=window.page_size,
        sliding_window=128,
        device=window.tags.device,
        graph_metadata=lambda: {"swa_page_table": torch.empty(3, 2)},
        graph_tokens_per_req=4,
        direct_ring=direct_ring,
    )


class TestNPUDirectSWARing(unittest.TestCase):
    def test_graph_replay_wrap_padding_reject_and_slot_reuse(self):
        control = make_window()
        direct = make_window()
        original = make_controller(control, direct_ring=False)
        candidate = make_controller(direct, direct_ring=True)
        mode = SimpleNamespace(is_decode=lambda: False, is_target_verify=lambda: True)
        offsets = torch.arange(4)
        batch = SimpleNamespace(
            batch_size=3,
            forward_mode=mode,
            req_pool_indices=torch.tensor([1, 2, -1]),
            positions=(torch.tensor([254, 0, 0])[:, None] + offsets).flatten(),
            out_cache_loc=torch.tensor([128] * 8 + [0] * 4),
        )
        generator = torch.Generator().manual_seed(13)
        history_pos = torch.arange(127, 254)
        history_rows = control.row_loc(1, history_pos)
        for layer in range(control.spec.layers):
            control.state[layer, history_rows] = torch.randint(
                256, (history_rows.numel(), 528), dtype=torch.uint8, generator=generator
            )
            control.tags[layer, history_rows] = history_pos
        direct.state.copy_(control.state)
        direct.tags.copy_(control.tags)
        a, b = SimpleNamespace(), SimpleNamespace()
        original.init_graph_metadata(a, batch)
        candidate.init_graph_metadata(b, batch)
        self.assertTrue(b.request_window_layout.direct_ring)
        read_ptr = b.dsv41_win_sparse_indices.data_ptr()
        write_ptr = b.swa_loc.data_ptr()
        untouched_workspace = direct.workspace.clone()

        # Retain one token for slot 1 and two for slot 2, then reorder the
        # batch and reuse slot 2 for a new request with stale KV bytes.
        for slots, first, num_live, reset_slot in (
            ([1, 2, -1], [254, 0, 0], 8, None),
            ([2, 1, -1], [2, 255, 0], 8, None),
            ([1, 2, -1], [259, 0, 0], 8, 2),
            ([-1, -1, -1], [0, 0, 0], 0, None),
        ):
            if reset_slot is not None:
                rows = torch.tensor([reset_slot])
                control.reset(rows)
                direct.reset(rows)
            batch.req_pool_indices.copy_(torch.tensor(slots))
            batch.positions.copy_((torch.tensor(first)[:, None] + offsets).flatten())
            batch.out_cache_loc.zero_()
            batch.out_cache_loc[:num_live].fill_(128)
            original.refresh_graph_in_graph(a.request_window_layout, batch)
            candidate.refresh_graph_in_graph(b.request_window_layout, batch)
            self.assertEqual(b.dsv41_win_sparse_indices.data_ptr(), read_ptr)
            self.assertEqual(b.swa_loc.data_ptr(), write_ptr)
            torch.testing.assert_close(a.dsv41_win_topk_length, b.dsv41_win_topk_length)
            ref_indices = a.dsv41_win_sparse_indices[:, 0]
            ring_indices = b.dsv41_win_sparse_indices[:, 0]
            self.assertTrue((ring_indices[num_live:] == -1).all())
            self.assertTrue((b.swa_loc[num_live:] == direct.sink_row).all())
            valid = (ref_indices >= 0) & (batch.out_cache_loc >= 128)[:, None]
            for layer in range(control.spec.layers):
                payload = torch.randint(
                    256, (12, 528), dtype=torch.uint8, generator=generator
                )
                staged = control.buffer(layer)
                ring = direct.buffer(layer)
                self.assertEqual(ring.data_ptr(), direct.state[layer].data_ptr())
                # Ignore the dead-row sink, which is never an attention input.
                staged.index_copy_(0, a.swa_loc[:num_live].long(), payload[:num_live])
                ring.index_copy_(0, b.swa_loc[:num_live].long(), payload[:num_live])
                torch.testing.assert_close(
                    staged[ref_indices[valid]], ring[ring_indices[valid]]
                )
                control.commit(layer)
                direct.commit(layer)
            torch.testing.assert_close(
                control.state[:, : control.rows], direct.state[:, : direct.rows]
            )
            torch.testing.assert_close(
                control.tags[:, : control.rows], direct.tags[:, : direct.rows]
            )
        torch.testing.assert_close(direct.workspace, untouched_workspace)

    def test_decode_and_verify_check_their_own_width(self):
        # A 128-row ring can serve a 128-token Decode window. A four-token
        # Verify would overwrite its oldest visible history on the same ring.
        for capacity, dtype, decode, enabled, expected in (
            (128, torch.uint8, True, True, True),
            (128, torch.uint8, False, True, False),
            (256, torch.uint8, False, True, True),
            (256, torch.uint8, True, False, False),
            (256, torch.bfloat16, True, True, False),
        ):
            with self.subTest(
                capacity=capacity, dtype=dtype, decode=decode, enabled=enabled
            ):
                controller = make_controller(
                    make_window(capacity, dtype=dtype), direct_ring=enabled
                )
                width = 1 if decode else 4
                batch = SimpleNamespace(
                    batch_size=1,
                    forward_mode=SimpleNamespace(
                        is_decode=lambda: decode, is_target_verify=lambda: not decode
                    ),
                    req_pool_indices=torch.tensor([1]),
                    positions=torch.arange(width) + 131,
                    out_cache_loc=torch.full((width,), 128),
                )
                fm = SimpleNamespace()
                controller.init_graph_metadata(fm, batch)
                self.assertEqual(fm.request_window_layout.direct_ring, expected)
                if expected:
                    self.assertEqual(fm.request_window_layout.history_src.numel(), 0)
                    # Slot 1 starts at capacity. Verify every visible offset
                    # through wrap-around, then mask just the final query row.
                    for row, pos in enumerate(batch.positions.tolist()):
                        physical = [
                            capacity + (pos - back) % capacity for back in range(128)
                        ]
                        self.assertEqual(
                            fm.dsv41_win_sparse_indices[row, 0].tolist(), physical
                        )
                        self.assertEqual(
                            fm.swa_loc[row].item(), capacity + pos % capacity
                        )
                    batch.out_cache_loc[-1] = 0
                    controller.refresh_graph_in_graph(fm.request_window_layout, batch)
                    self.assertTrue((fm.dsv41_win_sparse_indices[-1] == -1).all())
                    self.assertEqual(fm.dsv41_win_topk_length[-1].item(), 0)
                    self.assertEqual(fm.swa_loc[-1].item(), controller.window.sink_row)

                    # Capture may know the entire bucket is padding before
                    # out_cache_loc has been cleared.
                    batch.num_padding = batch.batch_size
                    batch.out_cache_loc.fill_(128)
                    controller.init_graph_metadata(fm, batch)
                    self.assertTrue((fm.dsv41_win_sparse_indices == -1).all())
                    self.assertTrue((fm.swa_loc == controller.window.sink_row).all())


if __name__ == "__main__":
    unittest.main()
