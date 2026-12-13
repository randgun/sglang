"""Reuse the dedicated expert-weight allocation during a private benchmark."""

import dataclasses
from torch_npu.dynamo.npugraph_ex._acl_concrete_graph.utils import (
    get_tensor_metadata,
    reconstruct_from_tensor_metadata,
)


def map_weights(original, transformed):
    views = []
    ranges = []
    for tensor, value in zip(original, transformed, strict=True):
        storage = tensor.untyped_storage()
        size = value.numel() * value.element_size()
        if tensor.storage_offset() != 0 or storage.nbytes() != size:
            raise ValueError(
                f"Cannot safely reuse weight storage: {storage.nbytes()} vs {size}"
            )
        start = storage.data_ptr()
        if any(start < end and left < start + size for left, end in ranges):
            raise ValueError("Aliased expert-weight regions")
        ranges.append((start, start + size))
        # The original tensor can be transposed / NZ. The vendor consumes raw
        # physically contiguous bytes and its own explicit packed dimensions.
        metadata = dataclasses.replace(
            get_tensor_metadata(value), device=tensor.device, data_ptr=start
        )
        nd = reconstruct_from_tensor_metadata(metadata)
        if (
            nd.data_ptr() != start
            or not nd.is_contiguous()
            or not value.is_contiguous()
        ):
            raise ValueError("Unexpected physical buffer layout")
        views.append(nd)
    return views
