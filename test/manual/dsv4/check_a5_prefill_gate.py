# SPDX-License-Identifier: Apache-2.0
"""Check real Ascend MegaGate tile outputs against independent CPU routing.

Run with PYTHONPATH=python on one A5; no checkpoint or EP group is required.
Tests logical routes (the tiled adapter does not perform EPLB or communication).
"""

import argparse

import torch
import torch.nn.functional as F


@torch.inference_mode()
def check(rows, tile_rows, device="npu:0"):
    from sglang.srt.hardware_backend.npu.moe.tiled_gate import tiled_gate

    if not rows > tile_rows > 0:
        raise ValueError("expected rows > tile_rows > 0")
    experts, hidden, k, patterns = 384, 5120, 6, 32
    row = torch.arange(rows)
    pattern = row % patterns
    # One nonzero channel per row: FP32 reference logits are exactly one
    # weight column. Distinct high scores avoid false failures at top-k ties.
    distance = (torch.arange(experts) - 7 * torch.arange(patterns)[:, None]) % experts
    logits = torch.where(distance < k, 12 - distance, 0).bfloat16()
    x = torch.zeros(rows, hidden, dtype=torch.bfloat16, device=device)
    x.scatter_(1, pattern[:, None].to(device), 1)
    w = torch.zeros(experts, hidden, dtype=torch.bfloat16, device=device)
    w[:, :patterns].copy_(logits.T.to(device))
    scores = F.softplus(logits.float()).sqrt()
    valid = (row % 17) != 0
    image = (row % 3) == 0
    bias = torch.zeros(experts)
    image_bias = bias.clone()
    image_bias[-1] = 10.0
    fixed = (row[:, None] * 5 + torch.arange(k)[None, :]) % experts
    for mode in ("text", "image", "hash"):
        ids = scores.topk(k).indices[pattern]
        if mode == "image":
            ids = torch.where(
                image[:, None], (scores + image_bias).topk(k).indices[pattern], ids
            )
        if mode == "hash":
            ids = fixed
        selected = scores[pattern[:, None], ids]
        weights = 1.5 * selected / selected.sum(-1, keepdim=True)
        weights[~valid] = 0
        ids = ids.masked_fill(~valid[:, None], -1)
        got_weights, got_ids = tiled_gate(
            x,
            w,
            k,
            tile_rows=tile_rows,
            out=None,
            ep_rank=0,
            routed_scaling_factor=1.5,
            bias=bias.to(device),
            image_bias=image_bias.to(device) if mode == "image" else None,
            image_token_mask=image.to(device) if mode == "image" else None,
            valid_token_mask=valid.to(device),
            hash_topk_ids=fixed.to(device) if mode == "hash" else None,
            to_physical_map=None,
            logical_count=None,
        )
        got_ids, actual_order = got_ids.cpu().sort(dim=-1)
        ids, expected_order = ids.sort(dim=-1)
        torch.testing.assert_close(got_ids, ids)
        torch.testing.assert_close(
            got_weights.cpu().gather(1, actual_order),
            weights.gather(1, expected_order),
            atol=1e-4,
            rtol=1e-3,
        )
        print(f"PASS: {mode} gate, {rows} rows, tile_rows={tile_rows}")


if __name__ == "__main__":
    import torch_npu  # noqa: F401

    parser = argparse.ArgumentParser(description=__doc__)
    # A nonmultiple catches stale routing data on the partial last tile.
    parser.add_argument("--rows", type=int, default=32_769)
    parser.add_argument("--tile-rows", type=int, default=16_384)
    args = parser.parse_args()
    check(args.rows, args.tile_rows)
