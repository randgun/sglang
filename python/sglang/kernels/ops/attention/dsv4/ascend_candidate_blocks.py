"""Pinned DeepInfer candidate policy used by vLLM-Ascend d5b83dd35.

Ascend dispatch imports the original TileLang kernels lazily. CPU dispatch
implements their observable contract for local verification. Only the valid
prefix of each block-score row is initialized; use the returned counts when
selecting candidates. Candidate IDs are sorted, unique, and have -1 padding
after their valid prefix, as returned by DeepSelect ``sorted_index=True``.
"""

from typing import Optional

import torch


def _matrix(value, name, dtype):
    if value.ndim != 2 or value.dtype != dtype:
        raise ValueError(f"{name} requires a {dtype} matrix")
    if value.stride(1) != 1 or (
        value.shape[0] > 1 and value.stride(0) < value.shape[1]
    ):
        raise ValueError(f"{name} requires unit column stride and nonoverlapping rows")


def _rows(value, name, rows, device):
    if (
        value.dtype != torch.int32
        or value.shape != (rows,)
        or not value.is_contiguous()
    ):
        raise ValueError(f"{name} requires a contiguous int32 vector with {rows} rows")
    if value.device != device:
        raise ValueError(f"{name} must share the input device")


def _block_size(block_size):
    if block_size not in (8, 16):
        raise ValueError("Ascend candidates require block_size 8 or 16")


def _device(value):
    if value.device.type not in ("cpu", "npu", "privateuseone"):
        raise ValueError("candidate kernels support Ascend NPU and CPU")


def _score_outputs(scores, block_size):
    rows, width = scores.shape
    blocks = (width + block_size - 1) // block_size
    # Same 1024-byte score stride and four-row count storage as vLLM's
    # _make_candidates. TileLang's SIMD metadata writer stores aligned groups.
    stride = max(512, (blocks + 511) // 512 * 512)
    values = torch.empty((rows, stride), dtype=scores.dtype, device=scores.device)
    counts = torch.empty((rows + 3) // 4 * 4, dtype=torch.int32, device=scores.device)
    return values, counts


def candidate_block_scores(
    scores: torch.Tensor, visible: torch.Tensor, block_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reduce BF16 logits by block and force the last visible block to +inf.

    ``scores`` is [rows, columns], with unit column stride; ``visible`` is
    contiguous int32 [rows] in [0, columns]. Other valid block scores are
    clamped to BF16's largest finite value. The returned width is rounded to
    512 BF16 elements, matching vLLM's DeepSelect input. Scores past the
    returned per-row counts are unspecified, including zero-visible rows.
    """
    _block_size(block_size)
    _matrix(scores, "scores", torch.bfloat16)
    _rows(visible, "visible", scores.shape[0], scores.device)
    _device(scores)
    return _candidate_block_scores_op(scores, visible, block_size)


@torch.library.custom_op("sglang::ascend_candidate_block_scores", mutates_args=())
def _candidate_block_scores_op(
    scores: torch.Tensor, visible: torch.Tensor, block_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    values, counts = _score_outputs(scores, block_size)
    rows, width = scores.shape
    if not rows:
        return values, counts[:rows]
    if scores.device.type == "cpu":
        finite_max = torch.finfo(torch.bfloat16).max
        for row, length in enumerate(visible.tolist()):
            if not 0 <= length <= width:
                raise ValueError("visible lengths must be within the score width")
            count = (length + block_size - 1) // block_size
            counts[row] = count
            for block in range(count - 1):
                start = block * block_size
                values[row, block] = (
                    scores[row, start : start + block_size].amax().clamp_max(finite_max)
                )
            if count:
                values[row, count - 1] = torch.inf
    elif not width:
        counts.zero_()
    else:
        from .ascend_candidate_blocks_tilelang import candidate_block_max_tl

        blocks = (width + block_size - 1) // block_size
        candidate_block_max_tl(width, block_size)(
            scores, visible, values[:, :blocks], counts
        )
    return values, counts[:rows]


@_candidate_block_scores_op.register_fake
def _candidate_block_scores_fake(scores, visible, block_size):
    values, counts = _score_outputs(scores, block_size)
    return values, counts[: scores.shape[0]]


def candidate_compact_lengths(
    blocks: torch.Tensor, visible: torch.Tensor, block_size: int
) -> torch.Tensor:
    """Count tokens in selected blocks, including a partial final block.

    ``blocks`` is int32 [rows, candidates], 1..4096 candidates, unit column
    stride, with sorted valid IDs followed by -1. ``visible`` is contiguous
    int32 [rows]. The result bounds DeepSelect over compact sparse logits.
    """
    _block_size(block_size)
    _matrix(blocks, "blocks", torch.int32)
    if not 0 < blocks.shape[1] <= 4096:
        raise ValueError("candidate count must be between 1 and 4096")
    _rows(visible, "visible", blocks.shape[0], blocks.device)
    _device(blocks)
    return _candidate_compact_lengths_op(blocks, visible, block_size)


@torch.library.custom_op("sglang::ascend_candidate_compact_lengths", mutates_args=())
def _candidate_compact_lengths_op(
    blocks: torch.Tensor, visible: torch.Tensor, block_size: int
) -> torch.Tensor:
    if blocks.device.type == "cpu":
        lengths = (visible.clamp_min(0)[:, None] - blocks * block_size).clamp(
            0, block_size
        )
        return lengths.masked_fill(blocks < 0, 0).sum(1).to(torch.int32)
    compact = torch.empty(blocks.shape[0], dtype=torch.int32, device=blocks.device)
    if blocks.shape[0]:
        from .ascend_candidate_blocks_tilelang import get_candidate_compact_lens_tl

        get_candidate_compact_lens_tl(blocks.shape[1], block_size)(
            blocks, visible, compact
        )
    return compact


@_candidate_compact_lengths_op.register_fake
def _candidate_compact_lengths_fake(blocks, visible, block_size):
    return blocks.new_empty((blocks.shape[0],))


def restore_candidate_indices_(
    indices: torch.Tensor,
    blocks: torch.Tensor,
    block_size: int,
    output_offsets: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Restore compact Top-K indices in place, optionally adding row offsets.

    Input indices already have -1 beyond the valid compact length. Both int32
    matrices have unit column stride and row strides divisible by 8 elements
    (32 bytes), as required by the original SIMD gather kernel. Invalid
    compact indices and negative candidate IDs become -1. Offsets are applied
    only to valid restored indices. The returned tensor aliases ``indices``.
    """
    _block_size(block_size)
    _matrix(indices, "indices", torch.int32)
    _matrix(blocks, "blocks", torch.int32)
    if (
        indices.shape[0] != blocks.shape[0]
        or indices.device != blocks.device
        or not 0 < blocks.shape[1] <= 4096
    ):
        raise ValueError(
            "indices and blocks require matching rows/device and 1..4096 candidates"
        )
    if indices.stride(0) % 8 or blocks.stride(0) % 8:
        raise ValueError("candidate restoration requires 32-byte row alignment")
    if output_offsets is not None:
        _rows(output_offsets, "output_offsets", indices.shape[0], indices.device)
    _device(indices)
    _restore_candidate_indices_op(indices, blocks, block_size, output_offsets)
    return indices


@torch.library.custom_op(
    "sglang::restore_ascend_candidate_indices_", mutates_args=("indices",)
)
def _restore_candidate_indices_op(
    indices: torch.Tensor,
    blocks: torch.Tensor,
    block_size: int,
    output_offsets: Optional[torch.Tensor],
) -> None:
    if not indices.numel():
        return
    if indices.device.type == "cpu":
        slots = torch.div(indices.clamp_min(0), block_size, rounding_mode="floor")
        selected = blocks.gather(1, slots.clamp_max(blocks.shape[1] - 1).long())
        valid = (indices >= 0) & (slots < blocks.shape[1]) & (selected >= 0)
        restored = selected * block_size + indices.remainder(block_size)
        if output_offsets is not None:
            restored = restored + output_offsets[:, None]
        indices.copy_(torch.where(valid, restored, -1))
        return
    from .ascend_candidate_blocks_tilelang import restore_candidate_indices_inplace_tl

    # The offset argument is unused when has_offset=False. A view of an
    # existing int32 input avoids allocating an otherwise unused vector.
    offsets = (
        blocks.as_strided((blocks.shape[0],), (1,))
        if output_offsets is None
        else output_offsets
    )
    restore_candidate_indices_inplace_tl(
        indices.shape[1], blocks.shape[1], block_size, output_offsets is not None
    )(indices, blocks, offsets)


@_restore_candidate_indices_op.register_fake
def _restore_candidate_indices_fake(indices, blocks, block_size, output_offsets):
    return None
