"""Fused Engram n-gram hashing for Ascend (Triton-Ascend).

``EngramHasher``'s device path assembles the n-gram predecessor window, applies
the compressed-vocabulary map, and runs the prime/XOR hash as ~15 eager aclnn
launches, materializing ``[T, N]``, ``[T, L, N]`` and ``[T, L, H]`` int64
temporaries on the way. On the target prefill shape that chain is ~1.45 ms in
front of Layer 0, and no Engram module sits on Layer 0.

This module is the Ascend twin of ``kernels/ops/embeddings/engram_hash.py``: the
same window/hash arithmetic with the same bit-exact result (the module contract
there is explicit about bit-exactness, and ``hash_ids`` are table row indices --
one off-by-one reads a different embedding row, so there is no tolerance).

Two things are written for AIV rather than copied:

* **No reductions along the n-gram axis.** The CUDA kernel gets the blocked
  prefix with ``tl.cumsum(..., axis=1) > 0`` and the running XOR with
  ``tl.xor_sum(..., axis=1)``. Both are axis-1 reductions over a 2D tile, which
  triton-ascend lowers to slow or unsupported paths. Here the shift axis is a
  ``tl.static_range`` unroll: the blocked prefix is carried as an SSA value, and
  the running XOR accumulates into a ``[BLOCK_T, COLS_PAD]`` register tile by
  masking the column band each shift contributes to.
* **The layer is a grid axis.** Every layer has its own multiplier, so a running
  XOR cannot be shared across layers. Putting the layer on ``program_id(1)``
  gives each program one accumulator without duplicating the launch, and the
  redundant window assembly is parallel across AIV cores rather than serial.

The output layout, dtype and semantics match ``_launch_hash_kernel`` exactly:
``hash_ids`` ``[T, L, (N - 1) * H]`` int64 and the predecessor windows
``[T, N]`` int32. History commit stays with the caller, which already routes it
through the non-syncing ``index_copy_``.
"""

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.embeddings.engram_hash import (
    MODE_DECODE,
    MODE_EXTEND,
    MODE_VERIFY,
)


@triton.jit
def _engram_hash_npu_kernel(
    ids_ptr,
    pos_ptr,
    row_ptr,
    starts_ptr,
    slots_ptr,
    hist_ptr,
    token_map_ptr,
    mult_ptr,
    primes_ptr,
    offsets_ptr,
    tokens_out_ptr,
    out_ptr,
    num_tokens,
    num_real,
    extend_bs,
    search_steps,
    pad_id,
    image_token_id,
    mm_pad_shift,
    MODE: tl.constexpr,
    BLOCK: tl.constexpr,
    HIST_VIA_SLOTS: tl.constexpr,
    HAS_IMAGE: tl.constexpr,
    N: tl.constexpr,
    L: tl.constexpr,
    H: tl.constexpr,
    COLS: tl.constexpr,
    COLS_PAD: tl.constexpr,
    BLOCK_T: tl.constexpr,
    ROWS_FROM_STARTS: tl.constexpr,
    SINGLE_REQ: tl.constexpr,
    WRITE_TOKENS: tl.constexpr,
):
    t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    tmask = t < num_tokens
    real = t < num_real
    # Request row r and the token's offset inside its run for this forward.
    # (0 = decode, 1 = target verify, 2 = extend; literals so the frontend
    # folds the branch away at compile time.)
    if MODE == 0:
        r = t.to(tl.int64)
        off = t * 0
    elif MODE == 1:
        r = (t // BLOCK).to(tl.int64)
        off = t - (t // BLOCK) * BLOCK
    else:
        if SINGLE_REQ:
            r = tl.zeros((BLOCK_T,), tl.int64)
            off = t - tl.load(starts_ptr).to(tl.int32)
        elif ROWS_FROM_STARTS:
            # Upper bound handles adjacent starts from zero-length requests. The
            # batch size and the step count are runtime values: as constexprs
            # every new batch size would compile a fresh specialization.
            lo = tl.zeros((BLOCK_T,), tl.int32)
            hi = tl.zeros((BLOCK_T,), tl.int32) + extend_bs
            for _ in range(search_steps):
                mid = (lo + hi) // 2
                start = tl.load(
                    starts_ptr + mid, mask=real & (mid < extend_bs), other=0
                )
                right = (mid < extend_bs) & (start <= t)
                lo = tl.where(right, mid + 1, lo)
                hi = tl.where(right, hi, mid)
            r = tl.maximum(lo - 1, 0).to(tl.int64)
            off = t - tl.load(starts_ptr + r, mask=real, other=0).to(tl.int32)
        else:
            r = tl.load(row_ptr + t, mask=real, other=0).to(tl.int64)
            off = t - tl.load(starts_ptr + r, mask=real, other=0).to(tl.int32)
    if HIST_VIA_SLOTS:
        hrow = tl.load(slots_ptr + r, mask=real, other=0).to(tl.int64)
    else:
        hrow = r
    pos = tl.load(pos_ptr + t, mask=tmask, other=0).to(tl.int32)
    # One program covers one Engram layer: the multipliers are per layer, so the
    # running XOR cannot be shared, and the layer axis is parallel on AIV.
    layer = tl.program_id(1)
    cols = tl.arange(0, COLS_PAD)
    cmask = cols < COLS
    # Running XOR of the shifts seen so far, per output column. Column c belongs
    # to n-gram size i = c // H + 1, which includes shift s iff i >= s.
    acc = tl.zeros((BLOCK_T, COLS_PAD), tl.int64)
    # `blocked` is a prefix OR along the shift axis; once a shift is a graph pad
    # row, out of range, or an image pad, every older shift is too.
    blk = (real == 0).to(tl.int32)
    # The replacements are int64 scalars broadcast to the token tile so both
    # `tl.where` branches share one dtype on every Triton lowering.
    pad_value = tl.zeros((BLOCK_T,), tl.int64) + pad_id
    zero = tl.zeros((BLOCK_T,), tl.int64)
    for s in tl.static_range(N):
        # Predecessor at shift s: an earlier token of the same run when s <= off,
        # else history[row, n - 2 - (s - off - 1)]; the history is oldest first.
        from_batch = tl.load(ids_ptr + tl.maximum(t - s, 0), mask=tmask, other=0).to(
            tl.int64
        )
        hcol = tl.minimum(tl.maximum((N - 2) - (s - off - 1), 0), N - 2)
        from_hist = tl.load(hist_ptr + hrow * (N - 1) + hcol, mask=tmask, other=0).to(
            tl.int64
        )
        tok = tl.where(s <= off, from_batch, from_hist)
        tok = tl.where(real, tok, zero)
        blk = blk | (pos < s).to(tl.int32)
        if HAS_IMAGE:
            # Scheduler-provided history still carries the multimodal pad ids.
            tok = tl.where(tok >= mm_pad_shift, zero + image_token_id, tok)
            blk = blk | (tok == image_token_id).to(tl.int32)
        # A blocked shift's mapped value is discarded, and its token may be a
        # pad-shifted id (MM_PAD_SHIFT_VALUE + compressed id) that is not a row
        # of the compressed-vocabulary map: clamp the index rather than read
        # past the map.
        mapped = tl.load(
            token_map_ptr + tl.where(blk != 0, 0, tok), mask=tmask, other=0
        ).to(tl.int64)
        comp = tl.where(blk != 0, pad_value, mapped)
        if WRITE_TOKENS:
            if layer == 0:
                tl.store(tokens_out_ptr + t * N + s, tok.to(tl.int32), mask=tmask)
        mult = tl.load(mult_ptr + layer * N + s).to(tl.int64)
        band = cols >= (s - 1) * H
        prod = (comp * mult)[:, None]
        acc = acc ^ tl.where(
            band[None, :], prod, tl.zeros((BLOCK_T, COLS_PAD), tl.int64)
        )
    # (running_xor % prime) + offset, with the table read at [layer, size, head].
    prime = tl.load(primes_ptr + layer * COLS + cols, mask=cmask, other=1).to(tl.int64)
    offset = tl.load(offsets_ptr + layer * COLS + cols, mask=cmask, other=0).to(
        tl.int64
    )
    value = acc % prime[None, :] + offset[None, :]
    tl.store(
        out_ptr + t[:, None] * (L * COLS) + layer * COLS + cols[None, :],
        value,
        mask=tmask[:, None] & cmask[None, :],
    )


def engram_hash_ids_npu(
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    *,
    mode: int,
    history: torch.Tensor,
    token_map: torch.Tensor,
    multipliers: torch.Tensor,
    primes: torch.Tensor,
    offsets: torch.Tensor,
    pad_id: int,
    num_real: Optional[int],
    req_slots: Optional[torch.Tensor],
    block: int,
    row: Optional[torch.Tensor],
    starts: Optional[torch.Tensor],
    image_token_id: Optional[int],
    mm_pad_shift: int,
    block_t: int = 32,
    extend_bs: int = 0,
    write_tokens: bool = True,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """The Ascend counterpart of ``engram_hash_ids``: hashes plus the windows.

    ``history`` is the ``[rows, N - 1]`` int32 history this forward reads --
    ``self.history[req_slots]`` when the hasher owns it, ``forward_batch
    .engram_history`` when the scheduler supplied the step's rows.
    """
    num_tokens = input_ids.shape[0]
    L, N = multipliers.shape
    H = primes.shape[-1]
    assert N & (N - 1) == 0 and H & (H - 1) == 0, (N, H)
    assert primes.shape == (L, N - 1, H) and offsets.shape == (L, (N - 1) * H)
    assert history.dim() == 2 and history.shape[1] == N - 1, history.shape
    if mode == MODE_EXTEND:
        assert (row is not None or extend_bs > 0) and starts is not None
        # `ROWS_FROM_STARTS` resolves the row by binary search, so a `row` tensor
        # would be silently ignored.
        assert not (row is not None and extend_bs > 0), "packed verify takes no row"
    if num_real is None:
        num_real = num_tokens
    device = input_ids.device
    cols = (N - 1) * H
    out = torch.empty(num_tokens, L, cols, dtype=torch.int64, device=device)
    tokens = (
        torch.empty(num_tokens, N, dtype=torch.int32, device=device)
        if write_tokens
        else None
    )
    if num_tokens == 0:
        return out, tokens
    dummy = out  # pointer slot never dereferenced under its constexpr
    _engram_hash_npu_kernel[(triton.cdiv(num_tokens, block_t), L)](
        input_ids,
        positions,
        row if row is not None else dummy,
        starts if starts is not None else dummy,
        req_slots if req_slots is not None else dummy,
        history,
        token_map,
        multipliers,
        primes,
        offsets,
        tokens if tokens is not None else dummy,
        out,
        num_tokens,
        num_real,
        extend_bs,
        max(1, extend_bs.bit_length()),
        pad_id,
        image_token_id if image_token_id is not None else -1,
        mm_pad_shift,
        MODE=mode,
        BLOCK=block,
        HIST_VIA_SLOTS=req_slots is not None,
        HAS_IMAGE=image_token_id is not None,
        N=N,
        L=L,
        H=H,
        COLS=cols,
        COLS_PAD=triton.next_power_of_2(cols),
        BLOCK_T=block_t,
        ROWS_FROM_STARTS=extend_bs > 0,
        SINGLE_REQ=(mode == MODE_EXTEND and extend_bs == 1 and row is None),
        WRITE_TOKENS=write_tokens,
        num_warps=4,
    )
    return out, tokens


@triton.jit
def _engram_commit_extend_history_npu_kernel(
    history_ptr,
    tokens_ptr,
    slots_ptr,
    starts_ptr,
    lens_ptr,
    out_loc_ptr,
    num_tokens,
    bs,
    N: tl.constexpr,
    HAS_OUT_LOC: tl.constexpr,
):
    r = tl.program_id(0)
    in_b = r < bs
    length = tl.load(lens_ptr + r, mask=in_b, other=0).to(tl.int64)
    start = tl.load(starts_ptr + r, mask=in_b, other=0).to(tl.int64)
    last = tl.minimum(tl.maximum(start + length - 1, 0), num_tokens - 1)
    live = in_b & (length > 0)
    if HAS_OUT_LOC:
        live = live & (tl.load(out_loc_ptr + last, mask=live, other=0) != 0)
    slot = tl.load(slots_ptr + r, mask=live, other=0).to(tl.int64)
    col = tl.arange(0, N)
    cmask = live & (col < (N - 1))
    src_col = tl.maximum((N - 2) - col, 0)
    value = tl.load(tokens_ptr + last * N + src_col, mask=cmask, other=0)
    tl.store(
        history_ptr + slot * (N - 1) + col,
        value.to(history_ptr.dtype.element_ty),
        mask=cmask,
    )


def _contig_1d(t: torch.Tensor) -> torch.Tensor:
    v = t.reshape(-1)
    return v if v.is_contiguous() else v.contiguous()


def engram_hash_extend_and_commit_npu(
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    *,
    history: torch.Tensor,
    commit_history: torch.Tensor,
    req_slots: torch.Tensor,
    starts: torch.Tensor,
    lengths: torch.Tensor,
    num_real: int,
    history_via_slots: bool,
    out_cache_loc: Optional[torch.Tensor],
    token_map: torch.Tensor,
    multipliers: torch.Tensor,
    primes: torch.Tensor,
    offsets: torch.Tensor,
    pad_id: int,
    image_token_id: Optional[int] = None,
    mm_pad_shift: int = 0,
) -> torch.Tensor:
    """Eager NPU extend: hash without ``repeat_interleave`` row map, then commit in 1 launch."""
    req_slots_1d = _contig_1d(req_slots)
    starts_1d = _contig_1d(starts)
    lengths_1d = _contig_1d(lengths)
    bs = int(req_slots_1d.numel())
    assert 0 <= num_real <= input_ids.numel()
    assert starts_1d.numel() == lengths_1d.numel() == bs
    assert history.is_contiguous() and commit_history.is_contiguous()

    out, tokens = engram_hash_ids_npu(
        input_ids,
        positions,
        mode=MODE_EXTEND,
        history=history,
        token_map=token_map,
        multipliers=multipliers,
        primes=primes,
        offsets=offsets,
        pad_id=pad_id,
        num_real=num_real,
        req_slots=req_slots_1d if history_via_slots else None,
        block=1,
        row=None,
        starts=starts_1d,
        image_token_id=image_token_id,
        mm_pad_shift=mm_pad_shift,
        extend_bs=bs,
        write_tokens=True,
    )
    if input_ids.numel() > 0 and bs > 0 and tokens is not None:
        out_loc_1d = _contig_1d(out_cache_loc) if out_cache_loc is not None else None
        N = int(multipliers.shape[1])
        _engram_commit_extend_history_npu_kernel[(bs,)](
            commit_history,
            tokens,
            req_slots_1d,
            starts_1d,
            lengths_1d,
            out_loc_1d if out_loc_1d is not None else out,
            int(input_ids.numel()),
            bs,
            N=N,
            HAS_OUT_LOC=out_loc_1d is not None,
            num_warps=1,
        )
    return out
