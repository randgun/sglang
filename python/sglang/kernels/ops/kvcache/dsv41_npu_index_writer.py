"""Pinned vLLM MXFP4 index quantization and native-page cache writes."""

import torch


def write_dsv41_index_k_cache(
    values: torch.Tensor, slots: torch.Tensor, combined: torch.Tensor
) -> None:
    """Write BF16 ``values[T,128]`` to the slots of native combined pages.

    ``combined`` is contiguous UINT8 ``[pages,S,1,68]``, S=64/128. Each page
    contains S*64 packed E2M1 bytes followed by S*4 UE8M0 bytes. Slots are a
    contiguous INT32/64 vector; negative slots are padding. Live slots must be
    unique and in bounds. Values must be finite, contiguous BF16 rows.

    The Ascend kernel preserves vLLM-Ascend d5b83dd35's quantization: groups
    of 32, upward-rounded E8M0 scales, lower-code E2M1 ties and signed zero.
    Flat-slot addressing replaces the upstream page/row coordinate input.
    The CPU implementation is the layout and rounding reference.
    """
    _write_dsv41_index_k_cache(values, slots, combined)


@torch.library.custom_op(
    "sglang::write_dsv41_index_k_cache", mutates_args=("combined",)
)
def _write_dsv41_index_k_cache(
    values: torch.Tensor, slots: torch.Tensor, combined: torch.Tensor
) -> None:
    if (
        values.ndim != 2
        or values.shape[1] != 128
        or values.dtype != torch.bfloat16
        or not values.is_contiguous()
    ):
        raise ValueError("index K must contain contiguous BF16 [T,128] rows")
    if (
        slots.shape != (values.shape[0],)
        or slots.dtype not in (torch.int32, torch.int64)
        or not slots.is_contiguous()
    ):
        raise ValueError("index K slots must be contiguous INT32/64 [T]")
    if (
        combined.ndim != 4
        or combined.shape[1] not in (64, 128)
        or combined.shape[2:] != (1, 68)
        or combined.dtype != torch.uint8
        or not combined.is_contiguous()
    ):
        raise ValueError("index cache must be contiguous UINT8 [pages,64/128,1,68]")
    if values.device != slots.device or values.device != combined.device:
        raise ValueError("index K, slots and cache must share a device")
    if values.device.type not in ("cpu", "npu", "privateuseone"):
        raise ValueError("index K writer supports CPU and Ascend NPU")
    if values.shape[0] == 0:
        return
    pages, rows = combined.shape[:2]
    if values.device.type == "cpu":
        _write_cpu(values, slots, combined, rows)
        return
    from .dsv41_npu_index_writer_triton import write_mxfp4_indexer_cache_kernel

    # Metadata-only views of the two page sections; no copy or device op.
    data = combined.as_strided((pages, rows, 1, 64), (rows * 68, 64, 64, 1))
    scales = combined.as_strided(
        (pages, rows, 1, 4),
        (rows * 68, 4, 4, 1),
        storage_offset=combined.storage_offset() + rows * 64,
    )
    write_mxfp4_indexer_cache_kernel[(values.shape[0],)](
        values,
        slots,
        data,
        scales,
        None,
        None,
        None,
        None,
        None,
        0,
        0,
        rows * 68,
        64,
        rows * 68,
        4,
        0,
        0,
        PAGE_ROWS=rows,
        FoldRows=0,
        BLOCK_WIDTH=128,
        GROUP_SIZE=32,
        GROUP_COUNT=4,
    )


def _write_cpu(values, slots, combined, page_rows):
    # Bit extraction avoids log2 rounding near powers of two.
    grouped = values.float().reshape(-1, 4, 32)
    scale = grouped.abs().amax(-1).clamp_min(6.0 * 2.0**-126) / 6.0
    bits = scale.contiguous().view(torch.int32)
    exponents = (((bits >> 23) & 255) + ((bits & 0x7FFFFF) != 0)).clamp(1, 254)
    scales = (exponents << 23).contiguous().view(torch.float32)
    normalized = grouped / scales.unsqueeze(-1)
    magnitude = normalized.abs().clamp_max(6.0)
    codes = torch.zeros_like(normalized, dtype=torch.uint8)
    for threshold in (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0):
        codes += (magnitude > threshold).to(torch.uint8)
    codes |= (normalized < 0).to(torch.uint8) << 3
    codes = codes.reshape(-1, 128)
    packed = codes[:, ::2] | (codes[:, 1::2] << 4)
    flat = combined.view(-1)
    for index, slot in enumerate(slots.tolist()):
        if slot < 0:
            continue
        if slot >= combined.shape[0] * page_rows:
            raise IndexError("index K cache slot is out of bounds")
        page, row = divmod(slot, page_rows)
        base = page * page_rows * 68
        flat[base + row * 64 : base + (row + 1) * 64] = packed[index]
        start = base + page_rows * 64 + row * 4
        flat[start : start + 4] = exponents[index].to(torch.uint8)


@_write_dsv41_index_k_cache.register_fake
def _write_dsv41_index_k_cache_fake(values, slots, combined):
    return None
