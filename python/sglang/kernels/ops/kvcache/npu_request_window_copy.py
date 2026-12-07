"""Byte-preserving Ascend request-window history and commit transfers."""

from typing import Optional

import torch


def copy_request_window_rows(
    source: torch.Tensor,
    destination: torch.Tensor,
    source_rows: torch.Tensor,
    destination_rows: torch.Tensor,
    *,
    tags: Optional[torch.Tensor] = None,
    positions: Optional[torch.Tensor] = None,
) -> None:
    """Gather/scatter complete rows, optionally publishing their position tags.

    Source and destination are separate row-major storages of the same dtype
    and positive width. Row maps and tags may be strided. Indices must be in bounds;
    destinations must be distinct except for unused sink rows or identical
    writes. The caller retains its ordered sink-page chunks. The NPU path
    performs the entire transfer and tag update in one launch, without a
    gathered temporary. FP8/BF16 payloads are copied as bytes, including NaNs.
    """
    _copy_request_window_rows(
        source, destination, source_rows, destination_rows, tags, positions
    )


@torch.library.custom_op(
    "sglang::copy_npu_request_window_rows", mutates_args=("destination", "tags")
)
def _copy_request_window_rows(
    source: torch.Tensor,
    destination: torch.Tensor,
    source_rows: torch.Tensor,
    destination_rows: torch.Tensor,
    tags: Optional[torch.Tensor],
    positions: Optional[torch.Tensor],
) -> None:
    if (
        source.ndim != 2
        or destination.ndim != 2
        or source.shape[1] == 0
        or source.shape[1] != destination.shape[1]
        or source.dtype != destination.dtype
        or source.stride(1) != 1
        or destination.stride(1) != 1
    ):
        raise ValueError(
            "window transfer needs equally wide contiguous rows of one dtype"
        )
    count = source_rows.numel()
    for rows in (source_rows, destination_rows):
        if (
            rows.ndim != 1
            or rows.numel() != count
            or rows.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("window row maps must be equally sized integer vectors")
    if (tags is None) != (positions is None):
        raise ValueError("window commit requires both tags and positions")
    if tags is not None and (
        tags.ndim != 1
        or tags.shape[0] != destination.shape[0]
        or tags.dtype != torch.int64
        or positions.ndim != 1
        or positions.numel() != count
        or positions.dtype != torch.int64
    ):
        raise ValueError("window tags and positions require matching int64 vectors")
    operands = (destination, source_rows, destination_rows, tags, positions)
    if any(value is not None and value.device != source.device for value in operands):
        raise ValueError("window transfer operands must share a device")
    if source.device.type not in ("cpu", "npu", "privateuseone"):
        raise ValueError("window row transfer supports CPU and Ascend NPU")
    if count == 0:
        return
    source_bytes, destination_bytes = (
        source.view(torch.uint8),
        destination.view(torch.uint8),
    )
    if source.device.type == "cpu":
        destination_bytes.index_copy_(
            0, destination_rows.long(), source_bytes.index_select(0, source_rows.long())
        )
        if tags is not None:
            tags.index_copy_(0, destination_rows.long(), positions)
        return
    from sglang.kernels.kda_kernels.npu_request_window_copy import copy_rows

    copy_rows(
        source_bytes, destination_bytes, source_rows, destination_rows, tags, positions
    )


@_copy_request_window_rows.register_fake
def _copy_request_window_rows_fake(
    source, destination, source_rows, destination_rows, tags, positions
):
    return None
