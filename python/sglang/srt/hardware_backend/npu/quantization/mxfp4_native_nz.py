"""Convert Ascend DeepGEMM expert weights directly to native CANN GMM layout."""

from dataclasses import dataclass
from functools import cache

import torch

_NZ_TILE_ROWS = 16
_PACKED_BYTES_PER_SCALE = 16  # One E8M0 scale per 32 FP4 values.
_SCALES_PER_PAIR = 2
_PACKED_BYTES_PER_SCALE_PAIR = _PACKED_BYTES_PER_SCALE * _SCALES_PER_PAIR
_SCALE_BIAS = 6
_RESERVED_E8M0 = 255


@dataclass(frozen=True)
class NativeMXFP4ExpertWeight:
    """A transposed NZ weight, its E8M0 scales and the owning allocation.

    Hold this object through GMM submission. On a different consumer stream,
    wait for the preparation stream, then call `record_stream` before use.
    """

    weight: torch.Tensor
    scale: torch.Tensor
    _backing: torch.Tensor

    def record_stream(self, stream: torch.Stream) -> None:
        self._backing.record_stream(stream)
        self.scale.record_stream(stream)


def _validate_packed_expert(
    packed: torch.Tensor, scale: torch.Tensor, *, gate_up: bool
) -> None:
    if (
        packed.ndim != 4
        or packed.dtype != torch.int8
        or scale.dtype != torch.int16
        or packed.device != scale.device
        or not packed.is_contiguous()
        or not scale.is_contiguous()
    ):
        raise ValueError(
            "Expected contiguous Ascend DeepGEMM int8 weights and int16 scales"
        )

    experts, n_blocks, rows_per_block, k_bytes = packed.shape
    min_block_alignment = _NZ_TILE_ROWS * (2 if gate_up else 1)
    scale_pairs = k_bytes // _PACKED_BYTES_PER_SCALE_PAIR
    if (
        not packed.numel()
        or rows_per_block % min_block_alignment
        or k_bytes % _PACKED_BYTES_PER_SCALE_PAIR
        or scale.shape != (experts, n_blocks, scale_pairs, rows_per_block)
    ):
        raise ValueError("DeepGEMM weights do not match the aligned MXFP4 NZ layout")


def _reorder_packed_expert(
    packed: torch.Tensor, scale: torch.Tensor, *, gate_up: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reorder a validated weight/scale pair without requantizing FP4 values."""
    experts, n_blocks, rows_per_block, k_bytes = packed.shape
    scale_pairs_per_row = k_bytes // _PACKED_BYTES_PER_SCALE_PAIR
    k_tiles_per_row = k_bytes // _PACKED_BYTES_PER_SCALE
    # The stored shape folds K tiles into flat bytes. Restore those axes before
    # permuting; k_bytes counts packed bytes, not individual FP4 values.
    weight_bytes = packed.view(torch.uint8).view(
        experts, n_blocks, k_tiles_per_row, rows_per_block, _PACKED_BYTES_PER_SCALE
    )
    scale_bytes = scale.view(torch.uint8).view(
        experts, n_blocks, scale_pairs_per_row, rows_per_block, _SCALES_PER_PAIR
    )
    # DeepGEMM stores K32 tiles (16 packed bytes) inside each N block.
    # CANN stores all N blocks for a K32 tile together. A W13 N block
    # contains a gate half followed by an up half, so move the halves
    # outside the N block axis to restore the native gate-first order.
    if gate_up:
        rows_per_half = rows_per_block // 2
        # Weight: [expert, k_tile, gate_or_up, n_block, row, byte].
        nz = weight_bytes.unflatten(3, (2, rows_per_half)).permute(0, 2, 3, 1, 4, 5)
        scale_bytes = scale_bytes.unflatten(3, (2, rows_per_half)).permute(
            0, 3, 1, 4, 2, 5
        )
    else:
        nz = weight_bytes.transpose(1, 2)
        scale_bytes = scale_bytes.transpose(2, 3)

    scales = scale_bytes.contiguous().view(
        experts, n_blocks * rows_per_block, scale_pairs_per_row, _SCALES_PER_PAIR
    )
    # The DeepGEMM packer adds 6 to valid E8M0 exponents and preserves 255.
    scales = torch.where(scales == _RESERVED_E8M0, scales, scales - _SCALE_BIAS)
    backing = nz.contiguous().view(-1)
    # A singleton N-block axis can make transpose a contiguous view. Detach
    # an offset slice in that case so the NZ descriptor starts at byte zero.
    if backing.storage_offset():
        backing = backing.clone()
    # The GMM reads scales as [expert, K/64, output row, pair member].
    return backing, scales.transpose(1, 2)


def _borrow_npu_storage(
    owner: torch.Tensor,
    shape: tuple[int, ...],
    stride: tuple[int, ...],
    dtype: torch.dtype,
    npu_format: int,
) -> torch.Tensor:
    """Borrow an address without taking ownership of its allocation."""
    import torch_npu

    nbytes = owner.numel() * owner.element_size()
    if owner.storage_offset() or nbytes > owner.untyped_storage().nbytes():
        raise ValueError("Invalid storage extent for the borrowed MXFP4 descriptor")
    address = owner.data_ptr()
    storage = torch_npu._C._construct_storage_from_data_pointer(
        address, owner.device, nbytes
    )
    borrowed = torch_npu._C._construct_NPU_Tensor_From_Storage_And_Metadata(
        {
            "dtype": dtype,
            "size": shape,
            "stride": stride,
            "storage_offset": 0,
            "npu_format": npu_format,
        },
        storage,
    )
    if (
        borrowed.data_ptr() != address
        or torch_npu.get_storage_size(borrowed) * borrowed.element_size() != nbytes
    ):
        raise RuntimeError("CANN MXFP4 descriptor does not match the backing storage")
    return borrowed


@cache
def _checked_nz_format(device: torch.device) -> int:
    import torch_npu

    from sglang.srt.hardware_backend.npu.quantization.moe_utils import (
        prepare_w4a8_mxfp_weight,
    )
    from sglang.srt.hardware_backend.npu.utils import NPUACLFormat

    # Validate the custom FP4 cast contract once per device. Its physical
    # layout is a torch-npu/CANN ABI, so do not assume the generic NZ enum
    # gives the right descriptor for packed FP4 bytes.
    n, k_bytes = 128, 160
    generator = torch.Generator(device="cpu").manual_seed(23571)
    raw = torch.randint(0, 256, (1, n, k_bytes), dtype=torch.uint8, generator=generator)
    raw = raw.to(device)
    scale = torch.full((1, n, k_bytes // 16), 120, dtype=torch.uint8, device=device)
    native, _ = prepare_w4a8_mxfp_weight(
        raw, scale, npu_format=NPUACLFormat.ACL_FORMAT_FRACTAL_NZ
    )
    nbytes = raw.numel()
    if torch_npu.get_storage_size(native) * native.element_size() != nbytes:
        raise RuntimeError("CANN MXFP4 NZ requires unexpected padding")

    expected = (
        raw.view(1, n // 16, 16, k_bytes // 16, 16)
        .permute(0, 3, 1, 2, 4)
        .contiguous()
        .view(-1)
    )
    native_bytes = _borrow_npu_storage(
        native, (nbytes,), (1,), torch.uint8, NPUACLFormat.ACL_FORMAT_ND
    )
    if not torch.equal(native_bytes, expected):
        raise RuntimeError("CANN MXFP4 NZ byte layout does not match the direct packer")
    return torch.ops.npu.get_npu_format(native)


def prepare_native_nz_from_deepgemm(
    packed: torch.Tensor, scale: torch.Tensor, *, gate_up: bool
) -> NativeMXFP4ExpertWeight:
    """Prepare an eager native GMM weight from the Ascend DeepGEMM packer.

    `gate_up` identifies a W13 matrix whose N blocks interleave gate and up
    halves. W2 uses a single matrix. The caller can reuse the result across
    all AllToAllV tiles for the same layer. On a side stream, order the
    input producer before packing and keep the source weights alive until
    packing finishes, or record the source allocations on the packing stream.
    """
    if packed.device.type != "npu":
        raise ValueError("Direct MXFP4 NZ packing requires Ascend NPU weights")
    # Reject malformed inputs before probing the device or enqueueing copies.
    _validate_packed_expert(packed, scale, gate_up=gate_up)
    with torch.npu.device(packed.device):
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError("Direct MXFP4 NZ packing requires eager execution")
        npu_format = _checked_nz_format(packed.device)
        backing, scales = _reorder_packed_expert(packed, scale, gate_up=gate_up)
        experts, blocks, block_n, k_bytes = packed.shape
        output_rows = blocks * block_n
        # Native GMM accepts a one-byte descriptor for each packed pair of
        # FP4 weights. Borrowing the NZ bytes here does no FP8 conversion.
        weight = _borrow_npu_storage(
            backing,
            (experts, output_rows, k_bytes),
            (output_rows * k_bytes, k_bytes, 1),
            torch.float8_e4m3fn,
            npu_format,
        ).transpose(-1, -2)
    return NativeMXFP4ExpertWeight(weight, scales, backing)
