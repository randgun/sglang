# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# fmt: off

"""One mixed MegaKDA kernel for TP4/8/16, model batch 1..32 and stream-controlled cores.

The original public API is preserved. The current stream quota selects the
8/16/24/28/32 AIC grid; TP, batch and schedules share one compiled entry and
one Native variant. Calls sharing cached workspace must be serialized.
"""

from __future__ import annotations

import dataclasses
import math
from typing import NamedTuple

import cannbotdsl
import torch

try:
    from cannbotdsl import PIPE, MemLoc, Tensor, TensorSpec, dtypes, from_tensor, make_layout
except ImportError:
    # cannbotdsl 0.8.0 renames from_tensor to make_tensor (same signature).
    from cannbotdsl import PIPE, MemLoc, Tensor, TensorSpec, dtypes, make_layout, make_tensor

    from_tensor = make_tensor
from cannbotdsl.aot import export
from cannbotdsl.buffer import Buffer
from cannbotdsl.lang.constexpr import const_expr
from cannbotdsl.lang.control_flow import range as dsl_range
from cannbotdsl.lang.host import host
from cannbotdsl.lang.jit import jit
from cannbotdsl.lang.kernel import kernel
from cannbotdsl.lang.vf import vf
from cannbotdsl.ops.arch import get_block_idx, get_block_num, get_subblock_id
from cannbotdsl.ops.matmul import matmul
from cannbotdsl.ops.memcpy import copy_options, mem_copy
from cannbotdsl.ops.reg import (
    PackMode,
    UnpackMode,
    update_mask,
    vadd,
    vadds,
    vcast,
    vdiv,
    vdup,
    vdups,
    vexp,
    vload,
    vload_broadcast,
    vload_unpack,
    vmadd,
    vmem_bar,
    vmul,
    vmuls,
    vneg,
    vreduce_sum,
    vsqrt,
    vstore,
    vstore_first,
    vstore_pack,
    vsub,
)
from cannbotdsl.ops.sync import (
    cube_sync_all,
    cube_sync_block_arrive,
    cube_sync_block_wait,
    global_sync_all,
    onchip_rewind,
    vec_sync_all,
    vec_sync_block_arrive,
    vec_sync_block_wait,
    vec_sync_notify,
    vec_sync_wait,
)
from cannbotdsl.ring_buffer import RingBuffer
from cannbotdsl.tensor import ceil_div, idx2crd, make_tiler, tile_slice

TILE = 128
HIDDEN_SIZE = 7168
VL = 64
D_SEGMENTS = TILE // VL
CONV_KERNEL = 4
BATCH_TILE = 16
BETA_TILE = 16
OPROJ_KC = 256
OPROJ_KS = 64
PROJECTION_KC = 256
PROJECTION_KS = 128
CONV_RAW_V_TO_MTE3_EVENT = 2
KDA_STATE_KEY_UNROLL = 4
KDA_STATE_UPDATE_UNROLL = 2


class _CompiledLaunch:
    __slots__ = ("fn", "workspace", "workspace_views", "norm_exchange")

    def __init__(
        self,
        fn,
        workspace: torch.Tensor,
        workspace_views: tuple[torch.Tensor, ...],
        norm_exchange: torch.Tensor):
        self.fn = fn
        self.workspace = workspace
        self.workspace_views = workspace_views
        self.norm_exchange = norm_exchange


class _MegaCall(NamedTuple):
    """Host inputs in the original public argument order; never passed to the kernel."""

    hidden_states: torch.Tensor
    qkv_weight: torch.Tensor
    decay_a_weight: torch.Tensor
    decay_b_weight: torch.Tensor
    beta_weight: torch.Tensor
    output_gate_weight: torch.Tensor
    output_norm_weight: torch.Tensor
    output_weight: torch.Tensor
    conv_weight: torch.Tensor
    conv_state: torch.Tensor
    recurrent_state: torch.Tensor
    conv_indices: torch.Tensor
    ssm_indices: torch.Tensor
    conv_accepted: torch.Tensor
    accepted: torch.Tensor
    a_log: torch.Tensor
    dt_bias: torch.Tensor
    scale: float
    lower_bound: float
    rms_norm_eps: float


def publish_vector_grid_to_cube(vector_flag: int, cube_flag: int, ack_flag: int):
    """Acknowledge slot receipt before AIV flag reuse, then project concurrently."""
    vec_sync_block_arrive(PIPE.MTE3, vector_flag, mode=2)
    cube_sync_block_wait(PIPE.S, vector_flag, mode=2)
    cube_sync_block_arrive(PIPE.MTE3, ack_flag, mode=2)
    vec_sync_block_wait(PIPE.S, ack_flag, mode=2)
    cube_sync_block_arrive(PIPE.FIXPIPE, cube_flag, mode=0)
    cube_sync_block_wait(PIPE.S, cube_flag, mode=0)


def publish_batch_group_vector_grid_to_cube(vector_flag: int, cube_flag: int):
    """Publish ordered AIV MTE3 writes to every AIC without a return broadcast."""
    vec_sync_block_arrive(PIPE.MTE3, vector_flag, mode=2)
    cube_sync_block_wait(PIPE.S, vector_flag, mode=2)
    cube_sync_block_arrive(PIPE.FIXPIPE, cube_flag, mode=0)
    cube_sync_block_wait(PIPE.S, cube_flag, mode=0)


class _ProjectionOperations:
    """Projection operations shared by stages with independent buffer layouts."""

    projection_fp32: object

    @jit
    def matmul_hidden(self, hidden_gm: Tensor, weight_gm: Tensor, output_tile, k_tiles):
        """Compute ``hidden @ weight.T`` from model-layout ``[out,in]``."""
        accumulator = from_tensor(self.l0c.next_write(), layout=make_layout(self.l0c_shape), data_format="nz")
        if const_expr(self.tile_width == BETA_TILE):
            beta_l1 = Buffer(
                MemLoc.L1,
                weight_gm.dtype,
                weight_gm.layout,
                physical_layout=weight_gm.physical_layout,
            )
            mem_copy(beta_l1, weight_gm, options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
        for kc_idx in range(k_tiles * TILE // PROJECTION_KC):
            a_l1_slot = from_tensor(self.a_l1.next_write(), layout=make_layout(self.a_l1_shape), data_format="nz")
            mem_copy(a_l1_slot, tile_slice(hidden_gm, (self.row_capacity, PROJECTION_KC), (0, kc_idx)),
                options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
            if const_expr(self.tile_width == BETA_TILE):
                self._accumulate_panel(
                    accumulator, a_l1_slot, beta_l1, kc_idx * (PROJECTION_KC // PROJECTION_KS), kc_idx == 0)
            else:
                b_l1_slot = self.b_l1.next_write()
                mem_copy(b_l1_slot, tile_slice(weight_gm, (self.tile_width, PROJECTION_KC), (output_tile, kc_idx)),
                    options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
                self._accumulate_panel(accumulator, a_l1_slot, b_l1_slot, 0, kc_idx == 0)

    @jit
    def _accumulate_panel(self, accumulator, a_l1_slot, b_l1_slot, first_k, init):
        for ks_idx in range(PROJECTION_KC // PROJECTION_KS):
            l0a_slot = from_tensor(self.l0a.next_write(), layout=make_layout(self.l0a_shape), data_format="nz")
            l0b_slot = self.l0b.next_write()
            mem_copy(l0a_slot, tile_slice(a_l1_slot, (self.row_capacity, PROJECTION_KS), (0, ks_idx)))
            mem_copy(l0b_slot, tile_slice(b_l1_slot, (self.tile_width, PROJECTION_KS), (0, first_k + ks_idx)))
            matmul(accumulator, l0a_slot, l0b_slot, init=init and ks_idx == 0)

    @jit
    def matmul_resident(self, resident_l1, weight_l1):
        """Compute one K=128 projection from a resident BF16 L1 tile."""
        accumulator = from_tensor(self.l0c.next_write(), layout=make_layout(self.l0c_shape), data_format="nz")
        for ks_idx in range(TILE // PROJECTION_KS):
            l0a_slot = from_tensor(self.l0a.next_write(), layout=make_layout(self.l0a_shape), data_format='nz')
            l0a_slot_source = tile_slice(resident_l1, (self.row_capacity, PROJECTION_KS), (0, ks_idx))
            l0a_slot = l0a_slot[tuple(map(slice, l0a_slot_source.shape))]
            mem_copy(l0a_slot, l0a_slot_source)
            l0b_slot = self.l0b.next_write()
            l0b_slot_source = tile_slice(weight_l1, (self.tile_width, PROJECTION_KS), (0, ks_idx))
            l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source.shape))]
            mem_copy(l0b_slot, l0b_slot_source)
            matmul(accumulator, l0a_slot, l0b_slot, init=ks_idx == 0)

    @jit
    def acquire_result(self):
        """Send L0C to both paired AIVs and hold the FP32 half tile."""
        mem_copy(
            self.projection_half,
            from_tensor(self.l0c.next_read(), layout=make_layout(self.l0c_shape), data_format="nz").partition(dim=0),
        )
        self.projection_fp32 = self.projection_half

    @jit
    def cast_result(self):
        """Send L0C to both paired AIVs and cast each AIV half."""
        self.acquire_result()
        with vf(mode="simd"):
            full, _ = update_mask(VL, elem_bits=32)
            for segment in range(self.row_block * self.tile_width // VL):
                offset = segment * VL
                projected = vload(self.projection_fp32, offset)
                projected_bf16 = vcast(projected, dtypes.bfloat16, mask=full)
                vstore_pack(self.projection_bf16, offset, projected_bf16, full, pack_mode=PackMode.B32_TO_B16)
        vec_sync_all()

    @jit
    def project(self, hidden_gm: Tensor, weight_gm: Tensor, n_idx, k_tiles):
        """Compute one output tile and cast its AIV half."""
        self.matmul_hidden(hidden_gm, weight_gm, n_idx, k_tiles)
        self.cast_result()

    @jit
    def project_to_gm(self, hidden_gm, weight_gm, workspace_tile, n_idx, k_tiles):
        """Round a complete projection to BF16 in Fixpipe without an AIV cast."""
        self.matmul_hidden(hidden_gm, weight_gm, n_idx, k_tiles)
        self.publish_result(workspace_tile)

    @jit
    def publish_result(self, workspace_tile):
        mem_copy(
            workspace_tile[0:self.row_count, 0:self.tile_width],
            from_tensor(self.l0c.next_read(), layout=make_layout(self.l0c_shape), data_format="nz"),
        )

    def publish(self, workspace_tile, subblock_idx):
        out_half = tile_slice(
            workspace_tile, make_tiler((self.row_block, self.tile_width), alignment=(1, 1)), (subblock_idx, 0))
        mem_copy(out_half, self.projection_bf16)

    def publish_source(self, workspace_tile, source, subblock_idx):
        out_half = tile_slice(
            workspace_tile, make_tiler((self.row_block, self.tile_width), alignment=(1, 1)), (subblock_idx, 0))
        mem_copy(out_half, source)

    @jit
    def _cast_l0c_tail(self):
        """Cast the full L0C tile to BF16 in UB so a ragged prefix can be stored."""
        tail_fp32 = Buffer(MemLoc.UB, dtypes.float32, make_layout((self.row_count, self.tile_width)))
        mem_copy(
            tail_fp32,
            from_tensor(self.l0c.next_read(), layout=make_layout(self.l0c_shape), data_format="nz"))
        tail_bf16 = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((self.row_count, self.tile_width)))
        with vf(mode="simd"):
            full, _ = update_mask(VL, elem_bits=32)
            for segment in range(self.row_count * self.tile_width // VL):
                offset = segment * VL
                value = vcast(vload(tail_fp32, offset), dtypes.bfloat16, mask=full)
                vstore_pack(tail_bf16, offset, value, full, pack_mode=PackMode.B32_TO_B16)
        vec_sync_all()
        return tail_bf16

    @jit
    def project_fa_tail(self, fa_gm, x_gm, weight_gm, start, k_tiles):
        """Ragged-tail Fa projection: read and write only the rows beyond ``start``."""
        valid = x_gm.shape[0] - start
        if valid > self.row_count:
            valid = self.row_count
        accumulator = from_tensor(self.l0c.next_write(), layout=make_layout(self.l0c_shape), data_format="nz")
        for kc_idx in range(k_tiles * TILE // PROJECTION_KC):
            a_l1_slot = from_tensor(self.a_l1.next_write(), layout=make_layout(self.a_l1_shape), data_format="nz")
            mem_copy(
                a_l1_slot[0:valid, None],
                x_gm[start: start + valid, kc_idx * PROJECTION_KC: (kc_idx + 1) * PROJECTION_KC],
                options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
            b_l1_slot = self.b_l1.next_write()
            mem_copy(
                b_l1_slot,
                tile_slice(weight_gm, (self.tile_width, PROJECTION_KC), (0, kc_idx)),
                options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
            self._accumulate_panel(accumulator, a_l1_slot, b_l1_slot, 0, kc_idx == 0)
        tail_bf16 = self._cast_l0c_tail()
        mem_copy(fa_gm[start: start + valid, 0: self.tile_width], tail_bf16[0:valid, None])

    @jit
    def publish_result_tail(self, workspace_gm, start, output_head):
        """Ragged-tail publication of one resident projection tile."""
        valid = workspace_gm.shape[0] - start
        if valid > self.row_count:
            valid = self.row_count
        tail_bf16 = self._cast_l0c_tail()
        mem_copy(
            workspace_gm[start: start + valid, output_head * TILE: (output_head + 1) * TILE],
            tail_bf16[0:valid, None])


class ProjectionStage(_ProjectionOperations):
    """Cube projection over all BSH rows and paired-AIV publication."""

    def __init__(
        self,
        row_count: int = TILE,
        input_l2_cache_ctl: int = 0,
        weight_l2_cache_ctl: int = 0,
        tile_width: int = TILE,
        row_capacity: int = 128):
        self.row_count = row_count
        self.row_capacity = int(row_capacity)
        self.tile_width = int(tile_width)
        self.row_block = self.row_count // 2
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self.a_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((self.row_capacity * PROJECTION_KC,)), depth=2, data_format="nd"
        )
        self.a_l1_shape = (self.row_count, PROJECTION_KC)
        if self.tile_width != BETA_TILE:
            self.b_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.tile_width, PROJECTION_KC)), depth=2)
        self.l0a = RingBuffer(
            MemLoc.L0A, dtypes.bfloat16, make_layout((self.row_capacity * PROJECTION_KS,)), depth=2, data_format="nd"
        )
        self.l0a_shape = (self.row_count, PROJECTION_KS)
        self.l0b = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((self.tile_width, PROJECTION_KS)), depth=2)
        self.l0c = RingBuffer(
            MemLoc.L0C, dtypes.float32, make_layout((self.row_capacity * self.tile_width,)), depth=2, data_format="nd"
        )
        self.l0c_shape = (self.row_count, self.tile_width)
        self.projection_half = (
            RingBuffer(MemLoc.UB, dtypes.float32, make_layout((self.row_capacity // 2 * self.tile_width,)), depth=1)
            .next_write()
            .view(
                (self.row_block, self.tile_width),
            )
        )
        self.projection_bf16 = Buffer(
            MemLoc.UB,
            dtypes.bfloat16,
            make_layout((self.row_capacity // 2 * self.tile_width,)),
        ).view(self.row_block, self.tile_width)
        self.projection_fp32: object


class _ResidentN384ProjectionStage:
    """M128xN384 projection that reuses each hidden panel for three outputs."""

    def __init__(
        self,
        input_l2_cache_ctl: int = 0,
        weight_l2_cache_ctl: int = 0):
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self.a_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((TILE, PROJECTION_KC)), depth=2)
        self.a_l1_shape = (TILE, PROJECTION_KC)
        self.b_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((3 * TILE, PROJECTION_KC)), depth=2)
        self.l0a = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((TILE, PROJECTION_KS)), depth=2)
        self.l0a_shape = (TILE, PROJECTION_KS)
        self.l0b = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((TILE, PROJECTION_KS)), depth=2)
        self.l0c0 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((TILE, TILE)), depth=1).next_write()
        self.l0c1 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((TILE, TILE)), depth=1).next_write()
        self.l0c2 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((TILE, TILE)), depth=1).next_write()
        self.projection_half0 = RingBuffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((TILE // 2, TILE)),
            depth=1,
        ).next_write()
        self.projection_half1 = RingBuffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((TILE // 2, TILE)),
            depth=1,
        ).next_write()
        self.projection_half2 = RingBuffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((TILE // 2, TILE)),
            depth=1,
        ).next_write()
        self.projection_bf16 = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((TILE // 2, TILE)))
        self.projection_fp32: object

    @jit
    def matmul_hidden3(self, hidden_gm, weight_gm, m_group, n_macro, k_tiles):
        for kc_idx in range(k_tiles * TILE // PROJECTION_KC):
            a_l1_slot = from_tensor(self.a_l1.next_write(), layout=make_layout(self.a_l1_shape), data_format="nz")
            mem_copy(a_l1_slot, tile_slice(hidden_gm, (TILE, PROJECTION_KC), (m_group, kc_idx)),
                options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
            b_l1_slot = self.b_l1.next_write()
            mem_copy(b_l1_slot, tile_slice(weight_gm, (3 * TILE, PROJECTION_KC), (n_macro, kc_idx)),
                options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
            for ks_idx in range(PROJECTION_KC // PROJECTION_KS):
                l0a_slot = from_tensor(self.l0a.next_write(), layout=make_layout(self.l0a_shape), data_format='nz')
                l0a_slot_source_2 = tile_slice(a_l1_slot, (TILE, PROJECTION_KS), (0, ks_idx))
                l0a_slot = l0a_slot[tuple(map(slice, l0a_slot_source_2.shape))]
                mem_copy(l0a_slot, l0a_slot_source_2)
                l0b_slot = self.l0b.next_write()
                l0b_slot_source_5 = tile_slice(b_l1_slot, (TILE, PROJECTION_KS), (0, ks_idx))
                l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_5.shape))]
                mem_copy(l0b_slot, l0b_slot_source_5)
                matmul(self.l0c0, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if kc_idx == k_tiles * TILE // PROJECTION_KC - 1 and ks_idx == PROJECTION_KC // PROJECTION_KS - 1:
                    mem_copy(self.projection_half0, self.l0c0.partition(dim=0))
                l0b_slot = self.l0b.next_write()
                l0b_slot_source_6 = tile_slice(b_l1_slot, (TILE, PROJECTION_KS), (1, ks_idx))
                l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_6.shape))]
                mem_copy(l0b_slot, l0b_slot_source_6)
                matmul(self.l0c1, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if kc_idx == k_tiles * TILE // PROJECTION_KC - 1 and ks_idx == PROJECTION_KC // PROJECTION_KS - 1:
                    mem_copy(self.projection_half1, self.l0c1.partition(dim=0))
                l0b_slot = self.l0b.next_write()
                l0b_slot_source_7 = tile_slice(b_l1_slot, (TILE, PROJECTION_KS), (2, ks_idx))
                l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_7.shape))]
                mem_copy(l0b_slot, l0b_slot_source_7)
                matmul(self.l0c2, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if kc_idx == k_tiles * TILE // PROJECTION_KC - 1 and ks_idx == PROJECTION_KC // PROJECTION_KS - 1:
                    mem_copy(self.projection_half2, self.l0c2.partition(dim=0))

    @jit
    def acquire_result0(self):
        self.projection_fp32 = self.projection_half0

    @jit
    def acquire_result1(self):
        self.projection_fp32 = self.projection_half1

    @jit
    def acquire_result2(self):
        self.projection_fp32 = self.projection_half2

    @jit
    def cast_result(self):
        with vf(mode="simd"):
            full, _ = update_mask(VL, elem_bits=32)
            for segment in range(TILE // 2 * TILE // VL):
                offset = segment * VL
                value = vcast(vload(self.projection_fp32, offset), dtypes.bfloat16, mask=full)
                vstore_pack(self.projection_bf16, offset, value, full, pack_mode=PackMode.B32_TO_B16)

    @staticmethod
    def publish(workspace_gm, m_group, output_head, subblock_idx, source):
        whole_tile = tile_slice(workspace_gm, (TILE, TILE), (m_group, output_head))
        out_half = tile_slice(whole_tile, make_tiler((TILE // 2, TILE), alignment=(1, 1)), (subblock_idx, 0))
        mem_copy(out_half, source)


class GateDecayProjectionStage:
    """Share one hidden K128 walk across gate heads 3..5 and decay Fa."""

    def __init__(
        self,
        input_l2_cache_ctl: int = 0,
        weight_l2_cache_ctl: int = 0):
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self.a_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((TILE, TILE)), depth=2)
        self.a_l1_shape = (TILE, TILE)
        self.g_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((3 * TILE, TILE)), depth=2)
        self.fa_weight_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((TILE, TILE)), depth=2)
        self.l0a = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((TILE, TILE)), depth=2)
        self.l0a_shape = (TILE, TILE)
        self.l0b = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((TILE, TILE)), depth=2)
        self.l0c0 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((TILE, TILE)), depth=1).next_write()
        self.l0c1 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((TILE, TILE)), depth=1).next_write()
        self.l0c2 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((TILE, TILE)), depth=1).next_write()
        self.l0c_fa = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((TILE, TILE)), depth=1).next_write()
        self.fa_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((TILE, TILE)), depth=1).next_write()
        self.fb_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((TILE, TILE)), depth=1).next_write()

    @jit
    def matmul_hidden3_fa(self, hidden_gm, gate_weight_gm, fa_weight_gm, m_group, k_tiles):
        for k_idx in range(k_tiles):
            a_l1_slot = from_tensor(self.a_l1.next_write(), layout=make_layout(self.a_l1_shape), data_format="nz")
            mem_copy(
                a_l1_slot,
                tile_slice(hidden_gm, (TILE, TILE), (m_group, k_idx)),
                options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl),
            )
            g_l1_slot = self.g_l1.next_write()
            mem_copy(g_l1_slot, tile_slice(gate_weight_gm, (3 * TILE, TILE), (1, k_idx)),
                options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
            fa_weight_l1_slot = self.fa_weight_l1.next_write()
            mem_copy(fa_weight_l1_slot, tile_slice(fa_weight_gm, (TILE, TILE), (0, k_idx)),
                options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
            l0a_slot = from_tensor(self.l0a.next_write(), layout=make_layout(self.l0a_shape), data_format='nz')
            l0a_slot = l0a_slot[tuple(map(slice, a_l1_slot.shape))]
            mem_copy(l0a_slot, a_l1_slot)
            l0b_slot = self.l0b.next_write()
            l0b_slot_source_2 = tile_slice(g_l1_slot, (TILE, TILE), (0, 0))
            l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_2.shape))]
            mem_copy(l0b_slot, l0b_slot_source_2)
            matmul(self.l0c0, l0a_slot, l0b_slot, init=k_idx == 0)
            l0b_slot = self.l0b.next_write()
            l0b_slot_source_3 = tile_slice(g_l1_slot, (TILE, TILE), (1, 0))
            l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_3.shape))]
            mem_copy(l0b_slot, l0b_slot_source_3)
            matmul(self.l0c1, l0a_slot, l0b_slot, init=k_idx == 0)
            l0b_slot = self.l0b.next_write()
            l0b_slot_source_4 = tile_slice(g_l1_slot, (TILE, TILE), (2, 0))
            l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_4.shape))]
            mem_copy(l0b_slot, l0b_slot_source_4)
            matmul(self.l0c2, l0a_slot, l0b_slot, init=k_idx == 0)
            l0b_slot = self.l0b.next_write()
            l0b_slot = l0b_slot[tuple(map(slice, fa_weight_l1_slot.shape))]
            mem_copy(l0b_slot, fa_weight_l1_slot)
            matmul(self.l0c_fa, l0a_slot, l0b_slot, init=k_idx == 0)

    @jit
    def _publish_l0c(self, workspace_gm, source_l0c, m_group, output_head, subblock_idx):
        whole_tile = tile_slice(workspace_gm, (TILE, TILE), (m_group, output_head))
        mem_copy(whole_tile, source_l0c)

    @jit
    def publish_gate(self, output_gate_workspace_gm, m_group, subblock_idx):
        self._publish_l0c(output_gate_workspace_gm, self.l0c0, m_group, 3, subblock_idx)
        self._publish_l0c(output_gate_workspace_gm, self.l0c1, m_group, 4, subblock_idx)
        self._publish_l0c(output_gate_workspace_gm, self.l0c2, m_group, 5, subblock_idx)

    @jit
    def project_fb(self, decay_workspace_gm, fb_weight_gm, m_group, subblock_idx):
        mem_copy(self.fa_l1, self.l0c_fa)
        for output_head in range(6):
            mem_copy(self.fb_l1, tile_slice(fb_weight_gm, (TILE, TILE), (output_head, 0)),
                options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
            l0a_slot = from_tensor(self.l0a.next_write(), layout=make_layout(self.l0a_shape), data_format='nz')
            l0a_slot = l0a_slot[tuple(map(slice, self.fa_l1.shape))]
            mem_copy(l0a_slot, self.fa_l1)
            l0b_slot = self.l0b.next_write()
            l0b_slot = l0b_slot[tuple(map(slice, self.fb_l1.shape))]
            mem_copy(l0b_slot, self.fb_l1)
            matmul(self.l0c_fa, l0a_slot, l0b_slot, init=True)
            self._publish_l0c(decay_workspace_gm, self.l0c_fa, m_group, output_head, subblock_idx)


class LowRankDecayStage:
    """Keep ``f_a`` in L1 and execute six dependent ``f_b`` tiles."""

    def __init__(
        self,
        projection_stage: ProjectionStage,
        num_heads: int):
        self.projection_stage = projection_stage
        self.num_heads = int(num_heads)
        self.fa_l1 = from_tensor(
            RingBuffer(
                MemLoc.L1,
                dtypes.bfloat16,
                make_layout((self.projection_stage.row_capacity * TILE,)),
                depth=1,
                data_format="nd",
            ).next_write(),
            layout=make_layout((self.projection_stage.row_count, TILE)),
            data_format="nz",
        )
        self.fb_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((TILE, TILE)), depth=1).next_write()

    @jit
    def project(self, decay_workspace_gm: Tensor, hidden_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor,
        k_tiles, subblock_idx):
        """Compute ``f_b(f_a(hidden))`` without a GM intermediate."""
        self.projection_stage.matmul_hidden(hidden_gm, fa_weight_gm, 0, k_tiles)
        fa_result = from_tensor(
            self.projection_stage.l0c.next_read(), layout=make_layout(self.projection_stage.l0c_shape), data_format="nz"
        )
        mem_copy(self.fa_l1, fa_result)
        for output_head in range(self.num_heads):
            mem_copy(self.fb_l1, tile_slice(fb_weight_gm, (TILE, TILE), (output_head, 0)),
                options=copy_options(l2_cache_ctl=self.projection_stage.weight_l2_cache_ctl))
            self.projection_stage.matmul_resident(self.fa_l1, self.fb_l1)
            self.projection_stage.publish_result(
                tile_slice(decay_workspace_gm, (self.projection_stage.row_capacity, TILE), (0, output_head)))
            vec_sync_all()


class ConvSiluStage:
    """K=4 depthwise causal Conv1D and SiLU in the same AIV pipeline."""

    def __init__(
        self,
        seq_len: int,
        row_block: int,
        row_capacity: int = 64):
        self.seq_len = seq_len
        self.row_block = row_block
        self.window = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((CONV_KERNEL, TILE)))
        self.weight = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((3 * CONV_KERNEL, TILE)))
        self.output_bf16 = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((row_capacity * TILE,))).view(
            self.row_block, TILE
        )
        self.raw_bf16 = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((row_capacity * TILE,))).view(
            self.row_block, TILE
        )
        self.weight_ch = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((CONV_KERNEL, TILE)), depth=1).next_write()

    @jit
    def install_history(self, history_ub):
        mem_copy(tile_slice(self.window, (3, TILE), (0, 0)), history_ub)
        vec_sync_all()

    @jit
    def load_weight(self, weight_gm):
        mem_copy(self.weight_ch, weight_gm)
        mem_copy(tile_slice(self.weight, (CONV_KERNEL, TILE), (0, 0)), self.weight_ch)
        vec_sync_all()

    @jit
    def convolve_sequence(self, local_batch: int, raw_projection, weight_ub):
        with vf(mode="simd"):
            full, _ = update_mask(VL, elem_bits=32)
            for segment in range(TILE // VL):
                off = segment * VL
                x0_bf16 = vload_unpack(self.window, off, unpack_mode=UnpackMode.B16_TO_B32)
                x0 = vcast(x0_bf16, dtypes.float32, mask=full)
                x1_bf16 = vload_unpack(self.window, TILE + off, unpack_mode=UnpackMode.B16_TO_B32)
                x1 = vcast(x1_bf16, dtypes.float32, mask=full)
                x2_bf16 = vload_unpack(self.window, 2 * TILE + off, unpack_mode=UnpackMode.B16_TO_B32)
                x2 = vcast(x2_bf16, dtypes.float32, mask=full)
                w0_bf16 = vload_unpack(weight_ub, off, unpack_mode=UnpackMode.B16_TO_B32)
                w0 = vcast(w0_bf16, dtypes.float32, mask=full)
                w1_bf16 = vload_unpack(weight_ub, TILE + off, unpack_mode=UnpackMode.B16_TO_B32)
                w1 = vcast(w1_bf16, dtypes.float32, mask=full)
                w2_bf16 = vload_unpack(weight_ub, 2 * TILE + off, unpack_mode=UnpackMode.B16_TO_B32)
                w2 = vcast(w2_bf16, dtypes.float32, mask=full)
                w3_bf16 = vload_unpack(weight_ub, 3 * TILE + off, unpack_mode=UnpackMode.B16_TO_B32)
                w3 = vcast(w3_bf16, dtypes.float32, mask=full)
                for token in range(self.seq_len):
                    local_row = local_batch * self.seq_len + token
                    raw_offset = local_row * TILE
                    x3 = vload(raw_projection, raw_offset + off)
                    x3_bf16 = vcast(x3, dtypes.bfloat16, mask=full)
                    product1 = vmul(x1, w1, mask=full)
                    product01 = vmadd(x0, w0, product1, mask=full)
                    product3 = vmul(x3, w3, mask=full)
                    product23 = vmadd(x2, w2, product3, mask=full)
                    acc = vadd(product01, product23, mask=full)
                    negative_acc = vneg(acc, mask=full)
                    exp_value = vexp(negative_acc, mask=full)
                    denominator = vadds(exp_value, 1.0, mask=full)
                    activated = vdiv(acc, denominator, mask=full)
                    activated_bf16 = vcast(activated, dtypes.bfloat16, mask=full)
                    output_offset = raw_offset + off
                    vstore_pack(self.output_bf16, output_offset, activated_bf16, full, pack_mode=PackMode.B32_TO_B16)
                    vstore_pack(self.raw_bf16, output_offset, x3_bf16, full, pack_mode=PackMode.B32_TO_B16)
                    x0 = x1
                    x1 = x2
                    x2 = vcast(x3_bf16, dtypes.float32, mask=full)
                final_x0 = vcast(x0, dtypes.bfloat16, mask=full)
                final_x1 = vcast(x1, dtypes.bfloat16, mask=full)
                final_x2 = vcast(x2, dtypes.bfloat16, mask=full)
                vstore_pack(self.window, off, final_x0, full, pack_mode=PackMode.B32_TO_B16)
                vstore_pack(self.window, TILE + off, final_x1, full, pack_mode=PackMode.B32_TO_B16)
                vstore_pack(self.window, 2 * TILE + off, final_x2, full, pack_mode=PackMode.B32_TO_B16)
            vmem_bar("vst_vld")

    @jit
    def zero_sequence(self, local_batch: int):
        with vf(mode="simd"):
            full_bf16, _ = update_mask(TILE, elem_bits=16)
            zero = vdups(0.0, dtypes.bfloat16, mask=full_bf16)
            for token in range(self.seq_len):
                local_row = local_batch * self.seq_len + token
                vstore(self.output_bf16, local_row * TILE, zero, full_bf16)
            vmem_bar("vst_vld")


class RecurrentKDAStage:
    """Snapshot delta-rule recurrence for one complete value head."""

    def __init__(
        self,
        row_block: int,
        num_heads: int,
        state_key_unroll: int = KDA_STATE_KEY_UNROLL,
        state_update_unroll: int = KDA_STATE_UPDATE_UNROLL,
        state_store_l2_cache_ctl: int = 0):
        self.store_policy = state_store_l2_cache_ctl
        self.row_block = row_block
        self.num_heads = int(num_heads)
        self.state_key_unroll = int(state_key_unroll)
        self.state_update_unroll = int(state_update_unroll)
        self.state = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((self.row_block, TILE)), depth=1).next_write()
        self.state_snapshot = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((self.row_block, TILE)), depth=2)
        self.key = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, TILE)))
        self.query = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, TILE)))
        self.decay_exp = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, TILE)))
        self.ub_value = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, self.row_block)))
        self.ub_beta = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, VL)))
        self.out = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, self.row_block)))
        self.value = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((1, self.row_block)), depth=2)
        self.state_key_sums = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, self.row_block)))
        self.delta_row = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, self.row_block)))
        self.raw_query = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((1, TILE)), depth=2)
        self.raw_key = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((1, TILE)), depth=2)
        self.raw_g = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((1, TILE)), depth=2)
        self.raw_beta = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((1, VL)), depth=2)
        self.dt_bias = Buffer(MemLoc.UB, dtypes.float32, make_layout((self.num_heads, TILE)))
        self.a_log = Buffer(MemLoc.UB, dtypes.float32, make_layout((self.num_heads,)))

    def load_gate_params(self, a_log_gm, dt_bias_gm):
        mem_copy(self.a_log, a_log_gm)
        mem_copy(self.dt_bias, dt_bias_gm)

    def load_state(self, state_gm):
        mem_copy(self.state, state_gm, options=copy_options(l2_cache_ctl=2))

    def prefetch_inputs(self, raw_key_gm, raw_query_gm, raw_g_gm, value_gm, raw_beta_gm):
        mem_copy(self.raw_query.next_write(), raw_query_gm)
        mem_copy(self.raw_key.next_write(), raw_key_gm)
        mem_copy(self.raw_g.next_write(), raw_g_gm)
        mem_copy(tile_slice(self.raw_beta.next_write(), (1, 1), (0, 0)), raw_beta_gm)
        mem_copy(self.value.next_write(), value_gm)

    @jit
    def normalize_qk(self, scale_value: float):
        raw_query_slot = self.raw_query.next_read()
        raw_key_slot = self.raw_key.next_read()
        with vf(mode="simd"):
            full, _ = update_mask(VL, elem_bits=32)
            query_pre_bf16 = vload_unpack(raw_query_slot, 0, unpack_mode=UnpackMode.B16_TO_B32)
            query_pre = vcast(query_pre_bf16, dtypes.float32, mask=full)
            query_post_bf16 = vload_unpack(raw_query_slot, VL, unpack_mode=UnpackMode.B16_TO_B32)
            query_post = vcast(query_post_bf16, dtypes.float32, mask=full)
            key_pre_bf16 = vload_unpack(raw_key_slot, 0, unpack_mode=UnpackMode.B16_TO_B32)
            key_pre = vcast(key_pre_bf16, dtypes.float32, mask=full)
            key_post_bf16 = vload_unpack(raw_key_slot, VL, unpack_mode=UnpackMode.B16_TO_B32)
            key_post = vcast(key_post_bf16, dtypes.float32, mask=full)
            query_pre_square = vmul(query_pre, query_pre, mask=full)
            query_pre_sum = vreduce_sum(query_pre_square, mask=full)
            query_post_square = vmul(query_post, query_post, mask=full)
            query_post_sum = vreduce_sum(query_post_square, mask=full)
            key_pre_square = vmul(key_pre, key_pre, mask=full)
            key_pre_sum = vreduce_sum(key_pre_square, mask=full)
            key_post_square = vmul(key_post, key_post, mask=full)
            key_post_sum = vreduce_sum(key_post_square, mask=full)
            lane0, _ = update_mask(1, elem_bits=32)
            query_sum = vadd(query_pre_sum, query_post_sum, mask=lane0)
            key_sum = vadd(key_pre_sum, key_post_sum, mask=lane0)
            query_sum_eps = vadds(query_sum, 1e-06, mask=lane0)
            query_norm = vsqrt(query_sum_eps, mask=lane0)
            key_sum_eps = vadds(key_sum, 1e-06, mask=lane0)
            key_norm = vsqrt(key_sum_eps, mask=lane0)
            full, _ = update_mask(VL, elem_bits=32)
            query_denom = vdup(query_norm, mask=full)
            key_denom = vdup(key_norm, mask=full)
            query_pre = vdiv(query_pre, query_denom, mask=full)
            query_pre = vmuls(query_pre, scale_value, mask=full)
            vstore(self.query, 0, query_pre, full)
            query_post = vdiv(query_post, query_denom, mask=full)
            query_post = vmuls(query_post, scale_value, mask=full)
            vstore(self.query, VL, query_post, full)
            key_pre = vdiv(key_pre, key_denom, mask=full)
            vstore(self.key, 0, key_pre, full)
            key_post = vdiv(key_post, key_denom, mask=full)
            vstore(self.key, VL, key_post, full)

    @jit
    def activate_g_beta(self, lower_bound: float, value_head):
        raw_g_slot = self.raw_g.next_read()
        raw_beta_slot = self.raw_beta.next_read()
        value_slot = self.value.next_read()
        with vf(mode="simd"):
            full, _ = update_mask(VL, elem_bits=32)
            one = vdups(1.0, dtypes.float32)
            alpha = vload_broadcast(self.a_log, value_head)
            alpha = vexp(alpha, mask=full)
            negative_alpha = vneg(alpha, mask=full)
            gate_offset = value_head * TILE
            raw_gate_pre_bf16 = vload_unpack(raw_g_slot, 0, unpack_mode=UnpackMode.B16_TO_B32)
            raw_gate_pre = vcast(raw_gate_pre_bf16, dtypes.float32, mask=full)
            raw_gate_post_bf16 = vload_unpack(raw_g_slot, VL, unpack_mode=UnpackMode.B16_TO_B32)
            raw_gate_post = vcast(raw_gate_post_bf16, dtypes.float32, mask=full)
            gate_bias_pre = vload(self.dt_bias, gate_offset)
            gate_pre = vadd(raw_gate_pre, gate_bias_pre, mask=full)
            gate_pre = vmul(negative_alpha, gate_pre, mask=full)
            gate_bias_post = vload(self.dt_bias, gate_offset + VL)
            gate_post = vadd(raw_gate_post, gate_bias_post, mask=full)
            gate_post = vmul(negative_alpha, gate_post, mask=full)
            activated_pre = vexp(gate_pre, mask=full)
            activated_pre = vadds(activated_pre, 1.0, mask=full)
            activated_pre = vdiv(one, activated_pre, mask=full)
            activated_pre = vmuls(activated_pre, lower_bound, mask=full)
            activated_post = vexp(gate_post, mask=full)
            activated_post = vadds(activated_post, 1.0, mask=full)
            activated_post = vdiv(one, activated_post, mask=full)
            activated_post = vmuls(activated_post, lower_bound, mask=full)
            decay_exp_pre = vexp(activated_pre, mask=full)
            vstore(self.decay_exp, 0, decay_exp_pre, full)
            decay_exp_post = vexp(activated_post, mask=full)
            vstore(self.decay_exp, VL, decay_exp_post, full)
            beta_logit_bf16 = vload_unpack(raw_beta_slot, 0, unpack_mode=UnpackMode.B16_TO_B32)
            beta_logit = vcast(beta_logit_bf16, dtypes.float32, mask=full)
            beta = vneg(beta_logit, mask=full)
            beta = vexp(beta, mask=full)
            beta = vadds(beta, 1.0, mask=full)
            beta = vdiv(one, beta, mask=full)
            vstore(self.ub_beta, 0, beta, full)
            value_bf16 = vload_unpack(value_slot, 0, unpack_mode=UnpackMode.B16_TO_B32)
            value = vcast(value_bf16, dtypes.float32, mask=full)
            vstore(self.ub_value, 0, value, full)
            value_post_bf16 = vload_unpack(value_slot, VL, unpack_mode=UnpackMode.B16_TO_B32)
            value_post = vcast(value_post_bf16, dtypes.float32, mask=full)
            vstore(self.ub_value, VL, value_post, full)

    @jit
    def recur_step(self):
        state_snapshot_slot = self.state_snapshot.next_write()
        with vf(mode="simd"):
            mask, _ = update_mask(VL, elem_bits=32)
            decay_pre = vload(self.decay_exp, 0)
            decay_post = vload(self.decay_exp, VL)
            key_pre = vload(self.key, 0)
            key_post = vload(self.key, VL)
            decay_key_pre = vmul(decay_pre, key_pre, mask=mask)
            decay_key_post = vmul(decay_post, key_post, mask=mask)
            for dv in dsl_range(0, self.row_block, 1, unroll=self.state_key_unroll):
                offset = dv * TILE
                state_key_pre = vload(self.state, offset)
                state_key_post = vload(self.state, offset + VL)
                state_key = vmul(state_key_pre, decay_key_pre, mask=mask)
                state_key = vmadd(state_key_post, decay_key_post, state_key, mask=mask)
                state_key_sum = vreduce_sum(state_key, mask=mask)
                vstore_first(self.state_key_sums, dv, state_key_sum)
        with vf(mode="simd"):
            mask, _ = update_mask(VL, elem_bits=32)
            beta = vload_broadcast(self.ub_beta, 0)
            value_pre = vload(self.ub_value, 0)
            state_key_sum_pre = vload(self.state_key_sums, 0)
            residual_pre = vsub(value_pre, state_key_sum_pre, mask=mask)
            delta_pre = vmul(residual_pre, beta, mask=mask)
            vstore(self.delta_row, 0, delta_pre, mask)
            value_post = vload(self.ub_value, VL)
            state_key_sum_post = vload(self.state_key_sums, VL)
            residual_post = vsub(value_post, state_key_sum_post, mask=mask)
            delta_post = vmul(residual_post, beta, mask=mask)
            vstore(self.delta_row, VL, delta_post, mask)
        with vf(mode="simd"):
            mask, _ = update_mask(VL, elem_bits=32)
            decay_pre = vload(self.decay_exp, 0)
            decay_post = vload(self.decay_exp, VL)
            key_pre = vload(self.key, 0)
            key_post = vload(self.key, VL)
            query_pre = vload(self.query, 0)
            query_post = vload(self.query, VL)
            for dv in dsl_range(0, self.row_block, 1, unroll=self.state_update_unroll):
                offset = dv * TILE
                delta = vload_broadcast(self.delta_row, dv)
                state_pre = vload(self.state, offset)
                update_pre = vmul(delta, key_pre, mask=mask)
                state_pre = vmul(state_pre, decay_pre, mask=mask)
                state_pre = vadd(state_pre, update_pre, mask=mask)
                state_post = vload(self.state, offset + VL)
                update_post = vmul(delta, key_post, mask=mask)
                state_post = vmul(state_post, decay_post, mask=mask)
                state_post = vadd(state_post, update_post, mask=mask)
                vstore(self.state, offset, state_pre, mask)
                vstore(self.state, offset + VL, state_post, mask)
                vstore(state_snapshot_slot, offset, state_pre, mask)
                vstore(state_snapshot_slot, offset + VL, state_post, mask)
                output_pre = vmul(state_pre, query_pre, mask=mask)
                output_post = vmul(state_post, query_post, mask=mask)
                output = vadd(output_pre, output_post, mask=mask)
                output = vreduce_sum(output, mask=mask)
                vstore_first(self.out, dv, output)

    def store_state(self, state_gm):
        mem_copy(state_gm, self.state_snapshot.next_read(), options=copy_options(l2_cache_ctl=self.store_policy))


class OutputGateStage:
    """RMSNorm and sigmoid output gate for one complete value head."""

    def __init__(self):
        self.gamma_fp32 = Buffer(MemLoc.UB, dtypes.float32, make_layout((TILE,)))
        self.gate_input = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((1, TILE)), depth=2)
        self.output = RingBuffer(MemLoc.UB, dtypes.bfloat16, make_layout((1, TILE)), depth=2)
        self.raw_fp32 = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, TILE)))
        self.local_sum = Buffer(MemLoc.UB, dtypes.float32, make_layout((1, 8)))

    @jit
    def load_gamma(self, output_norm_weight_gm: Tensor):
        mem_copy(self.gamma_fp32, output_norm_weight_gm)

    def issue_gate(self, gate_gm):
        mem_copy(self.gate_input.next_write(), gate_gm)

    @jit
    def prepare_local_sum(self, recurrent_output):
        """Keep the complete recurrent output in FP32 and reduce its RMS sum."""
        with vf(mode="simd"):
            full, _ = update_mask(VL, elem_bits=32)
            eight, _ = update_mask(8, elem_bits=32)
            zero = vdups(0.0, dtypes.float32)
            vstore(self.local_sum, 0, zero, eight)
            raw_pre = vload(recurrent_output, 0)
            vstore(self.raw_fp32, 0, raw_pre, full)
            square_pre = vmul(raw_pre, raw_pre, mask=full)
            sum_pre = vreduce_sum(square_pre, mask=full)
            vstore_first(self.local_sum, 0, sum_pre)
            raw_post = vload(recurrent_output, VL)
            vstore(self.raw_fp32, VL, raw_post, full)
            square_post = vmul(raw_post, raw_post, mask=full)
            sum_post = vreduce_sum(square_post, mask=full)
            vstore_first(self.local_sum, 1, sum_post)

    @jit
    def apply_and_store(self, output_gm, rms_norm_eps: float):
        """Apply FP32 RMSNorm and sigmoid, then publish final BF16."""
        gate_input_slot = self.gate_input.next_read()
        output_slot = self.output.next_write()
        with vf(mode="simd"):
            full, _ = update_mask(VL, elem_bits=32)
            one = vdups(1.0, dtypes.float32)
            sum_pre = vload_broadcast(self.local_sum, 0)
            sum_post = vload_broadcast(self.local_sum, 1)
            total_sum = vadd(sum_pre, sum_post, mask=full)
            mean_square = vmuls(total_sum, 1.0 / TILE, mask=full)
            mean_square = vadds(mean_square, rms_norm_eps, mask=full)
            root_mean_square = vsqrt(mean_square, mask=full)
            inverse_rms = vdiv(one, root_mean_square, mask=full)
            for segment in range(D_SEGMENTS):
                offset = segment * VL
                raw = vload(self.raw_fp32, offset)
                gamma = vload(self.gamma_fp32, offset)
                normalized = vmul(raw, inverse_rms, mask=full)
                normalized = vmul(normalized, gamma, mask=full)
                gate_bf16 = vload_unpack(gate_input_slot, offset, unpack_mode=UnpackMode.B16_TO_B32)
                gate = vcast(gate_bf16, dtypes.float32, mask=full)
                activated_gate = vneg(gate, mask=full)
                activated_gate = vexp(activated_gate, mask=full)
                activated_gate = vadds(activated_gate, 1.0, mask=full)
                activated_gate = vdiv(one, activated_gate, mask=full)
                final_output = vmul(normalized, activated_gate, mask=full)
                final_bf16 = vcast(final_output, dtypes.bfloat16, mask=full)
                vstore_pack(output_slot, offset, final_bf16, full, pack_mode=PackMode.B32_TO_B16)
        mem_copy(output_gm, output_slot)


@jit
def _recurrent_item_index(item, batch_size: int, num_heads: int, nb_group_batch: int):
    """Order heads before batches within each complete OProj publication block.

    The last block uses its actual batch count, so no padded task can read or
    overwrite another request's state. Publication counters remain task ordinals.
    """
    group_tasks = nb_group_batch * num_heads
    group_start = item // group_tasks * nb_group_batch
    group_batch = batch_size - group_start
    if group_batch > nb_group_batch:
        group_batch = nb_group_batch
    offset = item % group_tasks
    batch = group_start + offset % group_batch
    head = offset // group_batch
    return batch * num_heads + head


@jit
def prefetch_recurrent_item(recurrent_stage, output_gate_stage, q_workspace_gm, k_workspace_gm, v_workspace_gm,
    decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, item, batch_size: int, seq_len: int,
    num_heads: int, row_block: int, nb_group_batch: int = 1):
    """Issue token-0 inputs for one complete batch/head item."""
    batch_index, value_head = idx2crd(
        _recurrent_item_index(item, batch_size, num_heads, nb_group_batch), [batch_size, num_heads])
    base = batch_index * seq_len
    recurrent_stage.prefetch_inputs(tile_slice(k_workspace_gm, (1, TILE), (base, value_head)),
        tile_slice(q_workspace_gm, (1, TILE), (base, value_head)),
        tile_slice(decay_workspace_gm, (1, TILE), (base, value_head)),
        tile_slice(v_workspace_gm, (1, row_block), (base, value_head)),
        tile_slice(beta_workspace_gm, (1, 1), (base, value_head)))
    output_gate_stage.issue_gate(tile_slice(output_gate_workspace_gm, (1, row_block), (base, value_head)))


@jit
def prefetch_recurrent_state(recurrent_stage, initial_state_gm, state_indices_gm, accepted_gm, item, batch_size: int,
    seq_len: int, num_heads: int, row_block: int, nb_group_batch: int = 1):
    """Issue the initial-state load for one complete batch/head item."""
    batch_index, value_head = idx2crd(
        _recurrent_item_index(item, batch_size, num_heads, nb_group_batch), [batch_size, num_heads])
    base = batch_index * seq_len
    accepted = dtypes.int64(accepted_gm[batch_index])
    initial_token = base + accepted - 1 if accepted > 0 else base
    initial_state_index = dtypes.int64(state_indices_gm[initial_token])
    recurrent_stage.load_state(
        tile_slice(initial_state_gm[initial_state_index, value_head, None, None], (row_block, TILE), (0, 0)))


@jit
def run_recurrent_wave(recurrent_stage, output_gate_stage, q_workspace_gm, k_workspace_gm, v_workspace_gm,
    decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, initial_state_gm, final_state_gm,
    state_indices_gm, accepted_gm, item_start, item_end, batch_size: int, seq_len: int, num_heads: int, row_block: int,
    scale_value: float, lower_bound: float, rms_norm_eps: float, defer_final_snapshot: bool = False,
    first_inputs_prefetched: bool = False, first_state_prefetched: bool = False, next_item_stride: int = 0,
    nb_group_batch: int = 1):
    """Run NB tasks and carry the same order into token/state prefetch."""
    for item in range(item_start, item_end):
        batch_index, value_head = idx2crd(
        _recurrent_item_index(item, batch_size, num_heads, nb_group_batch), [batch_size, num_heads])
        base = batch_index * seq_len
        accepted = dtypes.int64(accepted_gm[batch_index])
        initial_token = base + accepted - 1 if accepted > 0 else base
        initial_state_index = dtypes.int64(state_indices_gm[initial_token])
        if not const_expr(first_inputs_prefetched):
            prefetch_recurrent_item(recurrent_stage, output_gate_stage, q_workspace_gm, k_workspace_gm, v_workspace_gm,
                decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, item, batch_size, seq_len, num_heads,
                row_block, nb_group_batch=nb_group_batch)
        if not const_expr(first_state_prefetched):
            recurrent_stage.load_state(
                tile_slice(initial_state_gm[initial_state_index, value_head, None, None], (row_block, TILE), (0, 0)))
        for token in range(seq_len):
            recurrent_stage.normalize_qk(scale_value)
            recurrent_stage.activate_g_beta(lower_bound, value_head)
            if token + 1 < seq_len:
                next_row = base + token + 1
                recurrent_stage.prefetch_inputs(tile_slice(k_workspace_gm, (1, TILE), (next_row, value_head)),
                    tile_slice(q_workspace_gm, (1, TILE), (next_row, value_head)),
                    tile_slice(decay_workspace_gm, (1, TILE), (next_row, value_head)),
                    tile_slice(v_workspace_gm, (1, row_block), (next_row, value_head)),
                    tile_slice(beta_workspace_gm, (1, 1), (next_row, value_head)))
                output_gate_stage.issue_gate(
                    tile_slice(output_gate_workspace_gm, (1, row_block), (next_row, value_head)))
            recurrent_stage.recur_step()
            output_gate_stage.prepare_local_sum(recurrent_stage.out)
            output_gate_stage.apply_and_store(
                tile_slice(q_workspace_gm, (1, row_block), (base + token, value_head)), rms_norm_eps)
            if next_item_stride > 0:
                if token + 1 == seq_len:
                    next_item = item + next_item_stride
                    if next_item < batch_size * num_heads:
                        prefetch_recurrent_item(recurrent_stage, output_gate_stage, q_workspace_gm, k_workspace_gm,
                            v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, next_item,
                            batch_size, seq_len, num_heads, row_block, nb_group_batch=nb_group_batch)
                        prefetch_recurrent_state(recurrent_stage, initial_state_gm, state_indices_gm, accepted_gm,
                            next_item, batch_size, seq_len, num_heads, row_block, nb_group_batch=nb_group_batch)
            if not defer_final_snapshot or token + 1 < seq_len:
                snapshot_index = dtypes.int64(state_indices_gm[base + token])
                recurrent_stage.store_state(
                    tile_slice(final_state_gm[snapshot_index, value_head, None, None], (row_block, TILE), (0, 0)))


class _TiledOutputProjectionStage:
    """Shared output projection with compile-time tile mapping and buffer sizes."""

    def __init__(
        self,
        tile_width: int = 128,
        row_count: int = TILE,
        input_l2_cache_ctl: int = 0,
        weight_l2_cache_ctl: int = 0,
        store_l2_cache_ctl: int = 0,
        tiles_per_core: int = 2,
        *,
        kc: int = OPROJ_KC,
        resident_input: bool = False,
        resident_weight: bool = False,
        tile_stride: int = 1,
        l0c_depth: int = 1,
        row_capacity: int = 64):
        self.tiles_per_core = int(tiles_per_core)
        self.tile_width = int(tile_width)
        self.row_count = row_count
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self.store_l2_cache_ctl = int(store_l2_cache_ctl)
        self.kc = int(kc)
        self.resident_input = resident_input
        self.resident_weight = resident_weight
        self.tile_stride = int(tile_stride)
        self.row_capacity = int(row_capacity)
        self.ks = OPROJ_KS
        if self.resident_weight:
            self.resident_weight_rows = self.tile_width * self.tiles_per_core
            self.b_l1 = Buffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.resident_weight_rows, 6 * TILE)))
        else:
            self.b_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.tile_width, self.kc)), depth=2)
        self.a_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((self.row_capacity * (768 if self.resident_input else self.kc),)),
            depth=1 if self.resident_input else 2,
            data_format="nd",
        )
        self.a_l1_shape = (self.row_count, 768 if self.resident_input else self.kc)
        self.l0a = RingBuffer(
            MemLoc.L0A, dtypes.bfloat16, make_layout((self.row_capacity * self.ks,)), depth=2, data_format="nd"
        )
        self.l0a_shape = (self.row_count, self.ks)
        self.l0b = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((self.tile_width, self.ks)), depth=2)
        self.l0c = RingBuffer(
            MemLoc.L0C,
            dtypes.float32,
            make_layout((self.row_capacity * self.tile_width,)),
            depth=l0c_depth,
            data_format="nd",
        )
        self.l0c_shape = (self.row_count, self.tile_width)

    @jit
    def prefetch_weight(self, weight_gm: Tensor):
        """Keep this AIC's complete output-width-by-K768 Weight-NZ shard in L1."""
        if const_expr(self.resident_weight):
            resident_shards = ceil_div(weight_gm.shape[0], self.resident_weight_rows)
            if get_block_idx() < resident_shards:
                mem_copy(self.b_l1, tile_slice(weight_gm, (self.resident_weight_rows, 6 * TILE), (get_block_idx(), 0)),
                    options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))

    @jit
    def project(self, out_gm: Tensor, gated_workspace_gm: Tensor, weight_gm: Tensor, k_tiles: int, row_tile: int):
        """Compute each AIC's assigned output tiles."""
        tile_count = ceil_div(out_gm.shape[1], self.tile_width)
        wave_start = row_tile * self.row_count
        wave_end = wave_start + self.row_count
        gated_wave = gated_workspace_gm[wave_start:wave_end, None]
        out_wave = out_gm[wave_start:wave_end, None]
        if const_expr(self.resident_input):
            resident_a = from_tensor(self.a_l1.next_write(), layout=make_layout(self.a_l1_shape), data_format="nz")
            mem_copy(resident_a, tile_slice(gated_wave, (self.row_capacity, 768), (0, 0)),
                options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
        first_tile = get_block_idx() * self.tiles_per_core
        for local_tile in range(self.tiles_per_core):
            if const_expr(self.resident_input):
                output_tile = get_block_idx() * self.tiles_per_core + local_tile
            elif const_expr(self.tile_stride != 1):
                output_tile = get_block_idx() + local_tile * self.tile_stride
            else:
                output_tile = first_tile + local_tile
            if output_tile < tile_count:
                accumulator = from_tensor(self.l0c.next_write(), layout=make_layout(self.l0c_shape), data_format="nz")
                for kc_idx in range(k_tiles * TILE // self.kc):
                    if const_expr(self.resident_input):
                        a_panel = tile_slice(resident_a, (self.row_capacity, self.kc), (0, kc_idx))
                    else:
                        a_panel = from_tensor(
                            self.a_l1.next_write(), layout=make_layout(self.a_l1_shape), data_format="nz"
                        )
                        mem_copy(a_panel, tile_slice(gated_wave, (self.row_capacity, self.kc), (0, kc_idx)),
                            options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
                    if const_expr(self.resident_weight):
                        b_panel = tile_slice(self.b_l1, (self.tile_width, self.kc), (local_tile, kc_idx))
                    else:
                        b_panel = self.b_l1.next_write()
                        mem_copy(b_panel, tile_slice(weight_gm, (self.tile_width, self.kc), (output_tile, kc_idx)),
                            options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
                    for ks_idx in range(self.kc // self.ks):
                        l0a_slot = from_tensor(
                            self.l0a.next_write(), layout=make_layout(self.l0a_shape), data_format="nz"
                        )
                        l0a_slot_source_5 = tile_slice(a_panel, (self.row_capacity, self.ks), (0, ks_idx))
                        l0a_slot = l0a_slot[tuple(map(slice, l0a_slot_source_5.shape))]
                        mem_copy(l0a_slot, l0a_slot_source_5)
                        l0b_slot = self.l0b.next_write()
                        l0b_slot_source_14 = tile_slice(b_panel, (self.tile_width, self.ks), (0, ks_idx))
                        l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_14.shape))]
                        mem_copy(l0b_slot, l0b_slot_source_14)
                        matmul(accumulator, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                mem_copy(tile_slice(out_wave, (self.row_capacity, self.tile_width), (0, output_tile)), accumulator,
                    options=copy_options(l2_cache_ctl=self.store_l2_cache_ctl))


class BetaZSharedStage:
    """Share one hidden KC load between the last gate head and Beta."""

    def __init__(
        self,
        rows,
        input_l2_cache_ctl=0,
        weight_l2_cache_ctl=0):
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self.rows = rows
        self.half = rows // 2
        self.a = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((128 * 256,)), depth=2, data_format="nd")
        self.a_shape = (rows, 256)
        self.z = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((128, 256)), depth=2)
        self.la = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((128 * 128,)), depth=2, data_format="nd")
        self.la_shape = (rows, 128)
        self.lz = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((128, 128)), depth=1).next_write()
        self.lb = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((16, 128)), depth=2)
        self.cz = from_tensor(
            RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((128 * 128,)), depth=1, data_format="nd").next_write(),
            layout=make_layout((rows, 128)),
            data_format="nz",
        )
        self.cb = from_tensor(
            RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((128 * 16,)), depth=1, data_format="nd").next_write(),
            layout=make_layout((rows, 16)),
            data_format="nz",
        )

    @jit
    def project(self, hidden_gm, z_weight_gm, beta_weight_gm, z_gm, beta_gm, subblock):
        beta_l1 = Buffer(
            MemLoc.L1,
            beta_weight_gm.dtype,
            beta_weight_gm.layout,
            physical_layout=beta_weight_gm.physical_layout,
        )
        mem_copy(beta_l1, beta_weight_gm, options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
        for kc in range(HIDDEN_SIZE // PROJECTION_KC):
            a_slot = from_tensor(self.a.next_write(), layout=make_layout(self.a_shape), data_format="nz")
            mem_copy(
                a_slot,
                tile_slice(hidden_gm, (128, 256), (0, kc)),
                options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl),
            )
            z_slot = self.z.next_write()
            mem_copy(z_slot, tile_slice(z_weight_gm, (128, 256), (5, kc)),
                options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
            for ks in range(2):
                la_slot = from_tensor(self.la.next_write(), layout=make_layout(self.la_shape), data_format='nz')
                la_slot_source = tile_slice(a_slot, (128, 128), (0, ks))
                la_slot = la_slot[tuple(map(slice, la_slot_source.shape))]
                mem_copy(la_slot, la_slot_source)
                mem_copy(self.lz, tile_slice(z_slot, (128, 128), (0, ks)))
                matmul(self.cz, la_slot, self.lz, init=kc == 0 and ks == 0)
                lb_slot = self.lb.next_write()
                mem_copy(lb_slot, tile_slice(beta_l1, (16, 128), (0, kc * 2 + ks)))
                matmul(self.cb, la_slot, lb_slot, init=kc == 0 and ks == 0)
        mem_copy(z_gm[0:self.rows, None], self.cz)
        mem_copy(beta_gm[0:self.rows, None], self.cb)
        cube_sync_all()


class _GridSchedule:
    """Compile-time branch configuration with one shared KDA wave schedule."""

    def __init__(
        self,
        block_num: int,
        hidden_size: int,
        num_heads: int,
        seq_len: int = 8):
        self.state_store_l2_cache_ctl = 0
        self.block_num = block_num
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.seq_len = seq_len
        self.batch_tile = BATCH_TILE
        self.qkv_block_count = 3 * num_heads
        self.output_gate_block_count = num_heads
        self.beta_block = self.qkv_block_count + num_heads
        self.low_rank_block = self.beta_block + 1
        self.recurrent_wave_count = 2
        self.output_tiles_per_core = {8: 7, 16: 2, 24: 2, 28: 1, 32: 1}[block_num]
        self.output_tile_width = {8: 128, 16: 256, 24: 256, 28: 256, 32: 256}[block_num]
        activation_channel_bytes = 2 * 64 * OPROJ_KC * 2
        self.output_weight_resident = (
            self.output_tile_width * self.output_tiles_per_core * num_heads * TILE * 2 + activation_channel_bytes
            <= cannbotdsl.get_mem_size("l1"))
        self.projection_input_l2_cache_ctl = 0
        self.projection_weight_l2_cache_ctl = 4
        self.batch_groups: object
        self.row_count: object
        self.projection_row_block: object
        self.recurrent_wave_rows: object

    @jit
    def _run_qkvg_task(self, projection_stage: ProjectionStage, conv_stage: ConvSiluStage, hidden_gm: Tensor,
        q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor, output_gate_workspace_gm: Tensor,
        qkv_weight_gm: Tensor, output_gate_weight_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor,
        conv_accepted_gm: Tensor, conv_weight_gm: Tensor, projection_kind, projection_head, batch_start, batch_count,
        subblock_idx, k_tiles):
        """Run one complete QKV+Conv or gate projection task."""
        if projection_kind == 0:
            projection_stage.matmul_hidden(hidden_gm, qkv_weight_gm, projection_head, k_tiles)
            batches_per_subblock = batch_count // 2
            selected_history = Buffer(
                MemLoc.UB, dtypes.bfloat16, make_layout((batches_per_subblock * (CONV_KERNEL - 1), TILE))
            )
            for candidate_head in range(3 * self.num_heads):
                if projection_head == candidate_head:
                    projection = candidate_head // self.num_heads
                    value_head = candidate_head - projection * self.num_heads
                    conv_stage.load_weight(
                        tile_slice(conv_weight_gm[projection, value_head, None, None], (CONV_KERNEL, TILE), (0, 0)))
                    for local_batch in range(batches_per_subblock):
                        batch_index = batch_start + subblock_idx * batches_per_subblock + local_batch
                        cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                        conv_accepted = dtypes.int64(conv_accepted_gm[batch_index])
                        history_offset = conv_accepted - 1 if conv_accepted > 0 else 0
                        if cache_index != 0:
                            state_view = conv_state_gm[cache_index, None, None]
                            for history_row in range(CONV_KERNEL - 1):
                                mem_copy(
                                    tile_slice(
                                        selected_history, (1, TILE),
                                            (local_batch * (CONV_KERNEL - 1) + history_row, 0)),
                                    tile_slice(state_view, (1, TILE), (history_offset + history_row, candidate_head)))
            projection_stage.acquire_result()
            for candidate_head in range(3 * self.num_heads):
                if projection_head == candidate_head:
                    for local_batch in range(batches_per_subblock):
                        batch_index = batch_start + subblock_idx * batches_per_subblock + local_batch
                        cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                        if cache_index == 0:
                            conv_stage.zero_sequence(local_batch)
                        else:
                            history_view = tile_slice(selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0))
                            conv_stage.install_history(history_view)
                            state_view = conv_state_gm[cache_index, None, None]
                            for cache_row in range(2):
                                mem_copy(
                                    tile_slice(state_view, (1, TILE), (cache_row, candidate_head)),
                                    tile_slice(history_view, (1, TILE), (cache_row + 1, 0)))
                            conv_stage.convolve_sequence(local_batch, projection_stage.projection_fp32,
                                tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (0, 0)))
                    vec_sync_notify(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                    vec_sync_wait(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                    for local_batch in range(batches_per_subblock):
                        batch_index = batch_start + subblock_idx * batches_per_subblock + local_batch
                        cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                        if cache_index != 0:
                            state_view = conv_state_gm[cache_index, None, None]
                            for cache_token in range(self.seq_len):
                                mem_copy(
                                    tile_slice(state_view, (1, TILE), (cache_token + 2, candidate_head)),
                                    tile_slice(
                                        conv_stage.raw_bf16, (1, TILE), (local_batch * self.seq_len + cache_token, 0)))
            vec_sync_all()
            if projection_head < self.num_heads:
                projection_stage.publish_source(
                    tile_slice(q_workspace_gm, (projection_stage.row_capacity, TILE), (0, projection_head)),
                    conv_stage.output_bf16, subblock_idx)
            elif projection_head < 2 * self.num_heads:
                projection_stage.publish_source(
                    tile_slice(
                        k_workspace_gm, (projection_stage.row_capacity, TILE), (0, projection_head - self.num_heads)),
                    conv_stage.output_bf16,
                    subblock_idx)
            else:
                projection_stage.publish_source(
                    tile_slice(
                        v_workspace_gm, (projection_stage.row_capacity, TILE), (0,
                            projection_head - 2 * self.num_heads)),
                    conv_stage.output_bf16,
                    subblock_idx)
        else:
            projection_stage.project(hidden_gm, output_gate_weight_gm, projection_head, k_tiles)
            projection_stage.publish(
                tile_slice(output_gate_workspace_gm, (projection_stage.row_capacity, TILE), (0, projection_head)),
                subblock_idx)
        vec_sync_all()

    @jit
    def _run_frontend_main_task(self, projection_stage: ProjectionStage, conv_stage: ConvSiluStage,
        low_rank_stage: LowRankDecayStage, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor,
        decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, hidden_gm: Tensor, qkv_weight_gm: Tensor,
        fa_weight_gm: Tensor, fb_weight_gm: Tensor, output_gate_weight_gm: Tensor, conv_state_gm: Tensor,
        conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, projection_kind,
        projection_head, batch_start, batch_count, subblock_idx, k_tiles):
        rows = projection_stage.row_capacity
        row_tile = batch_start // batch_count
        hidden_tile = make_tiler((rows, self.hidden_size), alignment=(16, 16))
        qkv_tile = make_tiler((rows, self.num_heads * TILE), alignment=(16, 16))
        if projection_kind < 2:
            self._run_qkvg_task(projection_stage, conv_stage, tile_slice(hidden_gm, hidden_tile, (row_tile, 0)),
                tile_slice(q_workspace_gm, qkv_tile, (row_tile, 0)),
                tile_slice(k_workspace_gm, qkv_tile, (row_tile, 0)),
                tile_slice(v_workspace_gm, qkv_tile, (row_tile, 0)),
                tile_slice(output_gate_workspace_gm, qkv_tile, (row_tile, 0)), qkv_weight_gm, output_gate_weight_gm,
                conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, projection_kind,
                projection_head, batch_start, batch_count, subblock_idx, k_tiles)
        else:
            low_rank_stage.project(tile_slice(decay_workspace_gm, qkv_tile, (row_tile, 0)),
                tile_slice(hidden_gm, hidden_tile, (row_tile, 0)), fa_weight_gm, fb_weight_gm, k_tiles, subblock_idx)

    @jit
    def _prefetch_n384_panel(self, conv_stage: ConvSiluStage, selected_history, conv_state_gm: Tensor,
        conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, n_macro, batch_base,
        batches_per_subblock, panel):
        """Fetch one panel's Conv metadata while its projection is in flight."""
        logical_n = n_macro * 3 + panel
        if logical_n < 3 * self.num_heads:
            projection = logical_n // self.num_heads
            value_head = logical_n - projection * self.num_heads
            mem_copy(
                tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (panel, 0)),
                tile_slice(conv_weight_gm[projection, value_head, None, None], (CONV_KERNEL, TILE), (0, 0)))
            for local_batch in range(batches_per_subblock):
                batch_index = batch_base + local_batch
                cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                conv_accepted = dtypes.int64(conv_accepted_gm[batch_index])
                history_offset = conv_accepted - 1 if conv_accepted > 0 else 0
                if cache_index != 0:
                    state_view = conv_state_gm[cache_index, None, None]
                    mem_copy(
                        tile_slice(selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0)),
                        tile_slice(state_view[None, history_offset: history_offset + CONV_KERNEL - 1, None],
                            (CONV_KERNEL - 1, TILE), (0, logical_n)))

    @jit
    def _consume_n384_panel(self, projection_stage: _ResidentN384ProjectionStage, conv_stage: ConvSiluStage,
        selected_history, weight_ub, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor,
        output_gate_workspace_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, m_group, n_macro,
        batch_base, batches_per_subblock, subblock_idx, panel):
        """Consume one resident N128 accumulator while Cube holds the other two."""
        logical_n = n_macro * 3 + panel
        if logical_n < 3 * self.num_heads:
            projection = logical_n // self.num_heads
            value_head = logical_n - projection * self.num_heads
            for local_batch in range(batches_per_subblock):
                batch_index = batch_base + local_batch
                cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                if cache_index == 0:
                    conv_stage.zero_sequence(local_batch)
                else:
                    history_view = tile_slice(selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0))
                    conv_stage.install_history(history_view)
                    state_view = conv_state_gm[cache_index, None, None]
                    mem_copy(
                        tile_slice(state_view[None, 0:2, None], (2, TILE), (0, logical_n)),
                        tile_slice(history_view[1:3, None], (2, TILE), (0, 0)))
                    conv_stage.convolve_sequence(local_batch, projection_stage.projection_fp32, weight_ub)
                    vec_sync_notify(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                    vec_sync_wait(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                    mem_copy(
                        tile_slice(state_view[None, 2: 2 + self.seq_len, None], (self.seq_len, TILE), (0, logical_n)),
                        tile_slice(conv_stage.raw_bf16, (self.seq_len, TILE), (local_batch, 0)))
            vec_sync_all()
            if projection == 0:
                projection_stage.publish(q_workspace_gm, m_group, value_head, subblock_idx, conv_stage.output_bf16)
            elif projection == 1:
                projection_stage.publish(k_workspace_gm, m_group, value_head, subblock_idx, conv_stage.output_bf16)
            else:
                projection_stage.publish(v_workspace_gm, m_group, value_head, subblock_idx, conv_stage.output_bf16)
        else:
            gate_head = logical_n - 3 * self.num_heads
            projection_stage.cast_result()
            vec_sync_all()
            projection_stage.publish(
                output_gate_workspace_gm, m_group, gate_head, subblock_idx, projection_stage.projection_bf16)
        vec_sync_all()

    @jit
    def _consume_n384_triplet(self, projection_stage: _ResidentN384ProjectionStage, conv_stage: ConvSiluStage,
        selected_history, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor,
        output_gate_workspace_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor,
        conv_accepted_gm: Tensor, conv_weight_gm: Tensor, m_group, n_macro, batch_base, batches_per_subblock,
        subblock_idx):
        history0 = tile_slice(selected_history, (batches_per_subblock * (CONV_KERNEL - 1), TILE), (0, 0))
        history1 = tile_slice(selected_history, (batches_per_subblock * (CONV_KERNEL - 1), TILE), (1, 0))
        history2 = tile_slice(selected_history, (batches_per_subblock * (CONV_KERNEL - 1), TILE), (2, 0))
        weight0 = tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (0, 0))
        weight1 = tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (1, 0))
        weight2 = tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (2, 0))
        self._prefetch_n384_panel(conv_stage, history0, conv_state_gm, conv_state_indices_gm, conv_accepted_gm,
            conv_weight_gm, n_macro, batch_base, batches_per_subblock, 0)
        self._prefetch_n384_panel(conv_stage, history1, conv_state_gm, conv_state_indices_gm, conv_accepted_gm,
            conv_weight_gm, n_macro, batch_base, batches_per_subblock, 1)
        self._prefetch_n384_panel(conv_stage, history2, conv_state_gm, conv_state_indices_gm, conv_accepted_gm,
            conv_weight_gm, n_macro, batch_base, batches_per_subblock, 2)
        vec_sync_all()
        projection_stage.acquire_result0()
        self._consume_n384_panel(projection_stage, conv_stage, history0, weight0, q_workspace_gm, k_workspace_gm,
            v_workspace_gm, output_gate_workspace_gm, conv_state_gm, conv_state_indices_gm, m_group, n_macro,
            batch_base, batches_per_subblock, subblock_idx, 0)
        projection_stage.acquire_result1()
        self._consume_n384_panel(projection_stage, conv_stage, history1, weight1, q_workspace_gm, k_workspace_gm,
            v_workspace_gm, output_gate_workspace_gm, conv_state_gm, conv_state_indices_gm, m_group, n_macro,
            batch_base, batches_per_subblock, subblock_idx, 1)
        projection_stage.acquire_result2()
        self._consume_n384_panel(projection_stage, conv_stage, history2, weight2, q_workspace_gm, k_workspace_gm,
            v_workspace_gm, output_gate_workspace_gm, conv_state_gm, conv_state_indices_gm, m_group, n_macro,
            batch_base, batches_per_subblock, subblock_idx, 2)

    @jit
    def _frontend_adaptive_n384(self, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor,
        decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, hidden_gm: Tensor, qkv_weight_gm: Tensor,
        fa_weight_gm: Tensor, fb_weight_gm: Tensor, output_gate_weight_gm: Tensor, conv_state_gm: Tensor,
        conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor):
        """Balance every group's eight M128xN384 tasks across the launch grid."""
        block_idx = get_block_idx()
        block_num = self.block_num
        subblock_idx = get_subblock_id()
        k_tiles = ceil_div(hidden_gm.shape[1], TILE)
        task_count = self.batch_groups * 8
        batches_per_subblock = BATCH_TILE // 2
        for task_idx in range(block_idx, task_count, block_num):
            n_macro = task_idx // self.batch_groups
            m_group = task_idx - n_macro * self.batch_groups
            batch_base = m_group * BATCH_TILE + subblock_idx * batches_per_subblock
            onchip_rewind(reset_sync_id=True)
            if n_macro == 7 and task_count <= block_num:
                projection_stage = GateDecayProjectionStage(
                    self.projection_input_l2_cache_ctl, self.projection_weight_l2_cache_ctl)
                projection_stage.matmul_hidden3_fa(hidden_gm, output_gate_weight_gm, fa_weight_gm, m_group, k_tiles)
                projection_stage.publish_gate(output_gate_workspace_gm, m_group, subblock_idx)
                projection_stage.project_fb(decay_workspace_gm, fb_weight_gm, m_group, subblock_idx)
            else:
                projection_stage = _ResidentN384ProjectionStage(
                    self.projection_input_l2_cache_ctl, self.projection_weight_l2_cache_ctl)
                conv_stage = ConvSiluStage(self.seq_len, TILE // 2)
                selected_history = Buffer(
                    MemLoc.UB,
                    dtypes.bfloat16,
                    make_layout((3 * batches_per_subblock * (CONV_KERNEL - 1), TILE)),
                )
                if n_macro < 6:
                    projection_stage.matmul_hidden3(hidden_gm, qkv_weight_gm, m_group, n_macro, k_tiles)
                else:
                    projection_stage.matmul_hidden3(hidden_gm, output_gate_weight_gm, m_group, n_macro - 6, k_tiles)
                self._consume_n384_triplet(projection_stage, conv_stage, selected_history, q_workspace_gm,
                    k_workspace_gm, v_workspace_gm, output_gate_workspace_gm, conv_state_gm, conv_state_indices_gm,
                    conv_accepted_gm, conv_weight_gm, m_group, n_macro, batch_base, batches_per_subblock, subblock_idx)

    @jit
    def _frontend_adaptive_auxiliary(self, decay_workspace_gm: Tensor, beta_workspace_gm: Tensor, hidden_gm: Tensor,
        fa_weight_gm: Tensor, fb_weight_gm: Tensor, beta_weight_gm: Tensor):
        """Place Beta and multi-wave decay tasks on the lightest AICs."""
        block_idx = get_block_idx()
        block_num = self.block_num
        subblock_idx = get_subblock_id()
        task_count = self.batch_groups * 8
        extra_task_cores = task_count % block_num
        aux_start = block_num - 8 if extra_task_cores == 0 else extra_task_cores
        aux_slot = (block_idx - aux_start + block_num) % block_num
        auxiliary_count = self.batch_groups if task_count <= block_num else 2 * self.batch_groups
        k_tiles = ceil_div(hidden_gm.shape[1], TILE)
        for auxiliary_idx in range(aux_slot, auxiliary_count, block_num):
            onchip_rewind(reset_sync_id=True)
            if auxiliary_idx < self.batch_groups:
                m_group = auxiliary_idx
                beta_stage = ProjectionStage(row_count=TILE, row_capacity=TILE, tile_width=BETA_TILE,
                    input_l2_cache_ctl=self.projection_input_l2_cache_ctl,
                    weight_l2_cache_ctl=self.projection_weight_l2_cache_ctl)
                beta_stage.project_to_gm(tile_slice(hidden_gm, (TILE, self.hidden_size), (m_group, 0)), beta_weight_gm,
                    tile_slice(beta_workspace_gm, (TILE, BETA_TILE), (m_group, 0)), 0, k_tiles)
                vec_sync_all()
            else:
                m_group = auxiliary_idx - self.batch_groups
                projection_stage = ProjectionStage(row_count=TILE, row_capacity=TILE,
                    input_l2_cache_ctl=self.projection_input_l2_cache_ctl,
                    weight_l2_cache_ctl=self.projection_weight_l2_cache_ctl)
                low_rank_stage = LowRankDecayStage(projection_stage, self.num_heads)
                low_rank_stage.project(tile_slice(decay_workspace_gm, (TILE, self.num_heads * TILE), (m_group, 0)),
                    tile_slice(hidden_gm, (TILE, self.hidden_size), (m_group, 0)), fa_weight_gm, fb_weight_gm, k_tiles,
                    subblock_idx)

    @jit
    def _frontend_tail(self, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor,
        decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, beta_workspace_gm: Tensor, hidden_gm: Tensor,
        qkv_weight_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor, beta_weight_gm: Tensor,
        output_gate_weight_gm: Tensor, accepted_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor,
        conv_accepted_gm: Tensor, conv_weight_gm: Tensor):
        """Exact host-model task order; cores progress without a grid barrier."""
        self.seq_len = 8
        self.row_count = 128
        self.projection_row_block = 64
        block_idx = get_block_idx()
        subblock_idx = get_subblock_id()
        groups = accepted_gm.shape[0] // 16
        k_tiles = ceil_div(hidden_gm.shape[1], TILE)
        frontend_weight_l2_cache_ctl = 1
        full_qkv_count = 32 if groups == 2 else groups * 18
        full_gate_count = 0 if groups == 2 else 7 if groups == 3 else 20
        full_stage = ProjectionStage(row_count=128, row_capacity=128,
            input_l2_cache_ctl=self.projection_input_l2_cache_ctl, weight_l2_cache_ctl=frontend_weight_l2_cache_ctl)
        full_conv = ConvSiluStage(8, 64, row_capacity=64)
        full_decay = LowRankDecayStage(full_stage, self.num_heads)
        for local_round in range(groups - 1):
            ordinal = local_round * 32 + block_idx
            projection_kind = 0
            logical = ordinal
            if ordinal >= full_qkv_count:
                projection_kind = 1
                logical = ordinal - full_qkv_count
                if logical >= full_gate_count:
                    projection_kind = 2
                    logical = logical - full_gate_count
            projection_head = logical // groups
            group = logical % groups
            self._run_frontend_main_task(full_stage, full_conv, full_decay, q_workspace_gm, k_workspace_gm,
                v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, hidden_gm, qkv_weight_gm, fa_weight_gm,
                fb_weight_gm, output_gate_weight_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm,
                conv_weight_gm, projection_kind, projection_head, group * 16, 16, subblock_idx, k_tiles)
        cube_sync_all()
        vec_sync_all()
        onchip_rewind(reset_sync_id=True)
        if groups == 2 or (groups == 3 and block_idx < 12):
            half_stage = ProjectionStage(row_count=64, row_capacity=64,
                input_l2_cache_ctl=self.projection_input_l2_cache_ctl,
                weight_l2_cache_ctl=frontend_weight_l2_cache_ctl)
            half_conv = ConvSiluStage(8, 32, row_capacity=32)
            half_decay = LowRankDecayStage(half_stage, self.num_heads)
            projection_kind = 1
            logical = block_idx // 2 + 7
            if groups == 2:
                if block_idx < 8:
                    projection_kind = 0
                    logical = block_idx // 2 + 32
                elif block_idx < 28:
                    logical = (block_idx - 8) // 2
                else:
                    projection_kind = 2
                    logical = (block_idx - 28) // 2
            projection_head = logical // groups
            group = logical % groups
            batch_start = group * 16 + block_idx % 2 * 8
            self._run_frontend_main_task(half_stage, half_conv, half_decay, q_workspace_gm, k_workspace_gm,
                v_workspace_gm, decay_workspace_gm, output_gate_workspace_gm, hidden_gm, qkv_weight_gm, fa_weight_gm,
                fb_weight_gm, output_gate_weight_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm,
                conv_weight_gm, projection_kind, projection_head, batch_start, 8, subblock_idx, k_tiles)
            cube_sync_all()
            vec_sync_all()
        onchip_rewind(reset_sync_id=True)
        quarter_core = 0 if groups == 2 else 12 if groups == 3 else 8
        quarter_count = 8 if groups == 2 else 20 if groups == 3 else 16
        if block_idx >= quarter_core and block_idx < quarter_core + quarter_count:
            quarter_stage = ProjectionStage(row_count=32, row_capacity=32,
                input_l2_cache_ctl=self.projection_input_l2_cache_ctl,
                weight_l2_cache_ctl=frontend_weight_l2_cache_ctl)
            piece = block_idx - quarter_core
            first_gate = 10 if groups == 2 else 13 if groups == 3 else 20
            logical = first_gate + piece // 4
            projection_head = logical // groups
            group = logical % groups
            row_tile = group * 4 + piece % 4
            quarter_stage.project(tile_slice(hidden_gm, (32, self.hidden_size), (row_tile, 0)), output_gate_weight_gm,
                projection_head, k_tiles)
            quarter_stage.publish(
                tile_slice(output_gate_workspace_gm, (32, TILE), (row_tile, projection_head)), subblock_idx)
            cube_sync_all()
            vec_sync_all()
        onchip_rewind(reset_sync_id=True)
        beta_group = -1
        if groups == 2:
            if block_idx >= 8 and block_idx < 10:
                beta_group = block_idx - 8
        elif groups == 3:
            if block_idx >= 12 and block_idx <= 20 and (block_idx % 4 == 0):
                beta_group = (block_idx - 12) // 4
        elif block_idx >= 24 and block_idx < 28:
            beta_group = block_idx - 24
        if beta_group >= 0:
            beta_stage = ProjectionStage(row_count=128, row_capacity=128, tile_width=BETA_TILE,
                input_l2_cache_ctl=self.projection_input_l2_cache_ctl,
                weight_l2_cache_ctl=frontend_weight_l2_cache_ctl)
            beta_stage.project_to_gm(tile_slice(hidden_gm, (128, self.hidden_size), (beta_group, 0)), beta_weight_gm,
                tile_slice(beta_workspace_gm, (128, BETA_TILE), (beta_group, 0)), 0, k_tiles)

    @jit
    def _frontend_flat_m128(self, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor,
        decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, beta_workspace_gm: Tensor, hidden_gm: Tensor,
        qkv_weight_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor, beta_weight_gm: Tensor,
        output_gate_weight_gm: Tensor, accepted_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor,
        conv_accepted_gm: Tensor, conv_weight_gm: Tensor):
        self.seq_len = 8
        self.row_count = 128
        self.projection_row_block = 64
        block_idx = get_block_idx()
        subblock_idx = get_subblock_id()
        block_num = self.block_num
        k_tiles = ceil_div(hidden_gm.shape[1], TILE)
        groups = accepted_gm.shape[0] // BATCH_TILE
        task_count = groups * 24
        round_count = ceil_div(task_count, block_num)
        hidden_tile = make_tiler((128, self.hidden_size), alignment=(16, 16))
        qkv_tile = make_tiler((128, self.num_heads * TILE), alignment=(16, 16))
        beta_tile = make_tiler((128, BETA_TILE), alignment=(16, 16))
        projection_stage = ProjectionStage(row_count=128, input_l2_cache_ctl=self.projection_input_l2_cache_ctl,
            weight_l2_cache_ctl=self.projection_weight_l2_cache_ctl, row_capacity=128)
        conv_stage = ConvSiluStage(self.seq_len, 64, row_capacity=64)
        for local_round in range(round_count):
            task = local_round * block_num + block_idx
            if task < task_count:
                group = task // 24
                projection = task - group * 24
                batch_start = group * 16
                self._run_qkvg_task(projection_stage, conv_stage, tile_slice(hidden_gm, hidden_tile, (group, 0)),
                    tile_slice(q_workspace_gm, qkv_tile, (group, 0)), tile_slice(k_workspace_gm, qkv_tile, (group, 0)),
                    tile_slice(v_workspace_gm, qkv_tile, (group, 0)),
                    tile_slice(output_gate_workspace_gm, qkv_tile, (group, 0)), qkv_weight_gm, output_gate_weight_gm,
                    conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm,
                    projection_kind=0 if projection < 18 else 1,
                    projection_head=projection if projection < 18 else projection - 18, batch_start=batch_start,
                    batch_count=16, subblock_idx=subblock_idx, k_tiles=k_tiles)
        cube_sync_all()
        onchip_rewind(reset_sync_id=True)
        aux_kind = -1
        aux_group = 0
        tail_tasks = task_count % get_block_num()
        aux_start = 2 if tail_tasks == 0 else tail_tasks + 2
        beta_gap = groups if tail_tasks == 0 else 0
        beta_start = aux_start + groups + beta_gap
        if block_idx >= aux_start and block_idx < aux_start + groups:
            aux_kind = 0
            aux_group = block_idx - aux_start
        elif block_idx >= beta_start and block_idx < beta_start + groups:
            aux_kind = 1
            aux_group = block_idx - beta_start
        if aux_kind == 0:
            auxiliary_stage = ProjectionStage(row_count=128, row_capacity=128,
                input_l2_cache_ctl=self.projection_input_l2_cache_ctl,
                weight_l2_cache_ctl=self.projection_weight_l2_cache_ctl)
            low_rank_stage = LowRankDecayStage(auxiliary_stage, self.num_heads)
            low_rank_stage.project(tile_slice(decay_workspace_gm, qkv_tile, (aux_group, 0)),
                tile_slice(hidden_gm, hidden_tile, (aux_group, 0)), fa_weight_gm, fb_weight_gm, k_tiles, subblock_idx)
        elif aux_kind == 1:
            beta_stage = ProjectionStage(row_count=128, row_capacity=128, tile_width=BETA_TILE,
                input_l2_cache_ctl=self.projection_input_l2_cache_ctl,
                weight_l2_cache_ctl=self.projection_weight_l2_cache_ctl)
            beta_stage.project_to_gm(tile_slice(hidden_gm, hidden_tile, (aux_group, 0)), beta_weight_gm,
                tile_slice(beta_workspace_gm, beta_tile, (aux_group, 0)), 0, k_tiles)

    @jit
    def _frontend_24_single_group(self, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm,
        output_gate_workspace_gm, beta_workspace_gm, fa_workspace_gm, norm_exchange_gm, hidden_gm, qkv_weight_gm,
        fa_weight_gm, fb_weight_gm, beta_weight_gm, output_gate_weight_gm, conv_state_gm, conv_state_indices_gm,
        conv_accepted_gm, conv_weight_gm):
        block_idx = get_block_idx()
        subblock_idx = get_subblock_id()
        k_tiles = ceil_div(hidden_gm.shape[1], TILE)
        if block_idx < 18:
            vec_sync_block_arrive(PIPE.MTE3, 0, mode=0)
            vec_sync_block_arrive(PIPE.MTE3, 3, mode=0)
            vec_sync_block_arrive(PIPE.MTE3, 4, mode=0)
            projection_stage = ProjectionStage(
                self.row_count, self.projection_input_l2_cache_ctl, self.projection_weight_l2_cache_ctl)
            conv_stage = ConvSiluStage(self.seq_len, self.projection_row_block)
            self._run_qkvg_task(projection_stage, conv_stage, hidden_gm, q_workspace_gm, k_workspace_gm,
                v_workspace_gm, output_gate_workspace_gm, qkv_weight_gm, output_gate_weight_gm, conv_state_gm,
                conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, 0, block_idx, 0, BATCH_TILE, subblock_idx,
                k_tiles)
            vec_sync_block_wait(PIPE.S, 0, mode=0)
            vec_sync_block_wait(PIPE.S, 3, mode=0)
            vec_sync_block_wait(PIPE.S, 4, mode=0)
        else:
            onchip_rewind(reset_sync_id=True)
            if block_idx < 23:
                vec_sync_block_arrive(PIPE.MTE3, 0, mode=0)
                vec_sync_block_arrive(PIPE.MTE3, 4, mode=0)
                vec_sync_block_wait(PIPE.S, 0, mode=0)
                vec_sync_block_arrive(PIPE.MTE3, 1, mode=2)
                cube_sync_block_wait(PIPE.S, 1, mode=2)
                projection_stage = ProjectionStage(
                    self.row_count, self.projection_input_l2_cache_ctl, self.projection_weight_l2_cache_ctl)
                first_kc = (block_idx - 18) * 6 if block_idx < 21 else 18 + (block_idx - 21) * 5
                kc_count = 6 if block_idx < 21 else 5
                accumulator = from_tensor(
                    projection_stage.l0c.next_write(), layout=make_layout(projection_stage.l0c_shape), data_format="nz"
                )
                for local_kc in range(kc_count):
                    kc = first_kc + local_kc
                    a_slot = from_tensor(
                        projection_stage.a_l1.next_write(),
                        layout=make_layout(projection_stage.a_l1_shape),
                        data_format="nz",
                    )
                    b_slot = projection_stage.b_l1.next_write()
                    mem_copy(a_slot, tile_slice(hidden_gm, (128, 256), (0, kc)),
                        options=copy_options(l2_cache_ctl=self.projection_input_l2_cache_ctl))
                    mem_copy(b_slot, tile_slice(fa_weight_gm, (128, 256), (0, kc)),
                        options=copy_options(l2_cache_ctl=self.projection_weight_l2_cache_ctl))
                    for ks in range(2):
                        a_input = from_tensor(
                            projection_stage.l0a.next_write(),
                            layout=make_layout(projection_stage.l0a_shape),
                            data_format="nz",
                        )
                        b_input = projection_stage.l0b.next_write()
                        mem_copy(a_input, tile_slice(a_slot, (128, 128), (0, ks)))
                        mem_copy(b_input, tile_slice(b_slot, (128, 128), (0, ks)))
                        matmul(accumulator, a_input, b_input, init=local_kc == 0 and ks == 0)
                mem_copy(
                    norm_exchange_gm,
                    from_tensor(
                        projection_stage.l0c.next_read(),
                        layout=make_layout(projection_stage.l0c_shape),
                        data_format="nz",
                    ),
                    options=copy_options(atomic_add=True),
                )
                cube_sync_block_arrive(PIPE.FIXPIPE, 2, mode=2)
                vec_sync_block_wait(PIPE.S, 2, mode=2)
                vec_sync_block_arrive(PIPE.MTE3, 3, mode=0)
                vec_sync_block_wait(PIPE.S, 4, mode=0)
                vec_sync_block_arrive(PIPE.MTE3, 5, mode=2)
                projection_stage.project(hidden_gm, output_gate_weight_gm, block_idx - 18, k_tiles)
                projection_stage.publish(
                    tile_slice(output_gate_workspace_gm, (128, 128), (0, block_idx - 18)), subblock_idx)
                vec_sync_all()
                cube_sync_block_wait(PIPE.S, 5, mode=2)
                f_l1 = from_tensor(
                    RingBuffer(
                        MemLoc.L1, dtypes.bfloat16, make_layout((128 * 128,)), depth=1, data_format="nd"
                    ).next_write(),
                    layout=make_layout((self.row_count, 128)),
                    data_format="nz",
                )
                fb_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((128, 128)), depth=1).next_write()
                mem_copy(f_l1, fa_workspace_gm)
                mem_copy(fb_l1, tile_slice(fb_weight_gm, (128, 128), (block_idx - 18, 0)))
                projection_stage.matmul_resident(f_l1, fb_l1)
                projection_stage.publish_result(tile_slice(decay_workspace_gm, (128, 128), (0, block_idx - 18)))
                vec_sync_all()
                vec_sync_block_wait(PIPE.S, 3, mode=0)
            else:
                acc_half = Buffer(MemLoc.UB, dtypes.float32, make_layout((64 * 128,))).view(
                    self.projection_row_block, 128
                )
                f_half = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((64 * 128,))).view(
                    self.projection_row_block, 128
                )
                with vf(mode="simd"):
                    full, _ = update_mask(VL, elem_bits=32)
                    zero = vdups(0.0, dtypes.float32, mask=full)
                    for segment in range(self.projection_row_block * 128 // VL):
                        vstore(acc_half, segment * VL, zero, full)
                vec_sync_all()
                mem_copy(
                    tile_slice(norm_exchange_gm, make_tiler((self.projection_row_block, 128), alignment=(1, 1)),
                        (subblock_idx, 0)),
                    acc_half)
                vec_sync_block_arrive(PIPE.MTE3, 0, mode=0)
                vec_sync_block_arrive(PIPE.MTE3, 3, mode=0)
                vec_sync_block_wait(PIPE.S, 3, mode=0)
                mem_copy(
                    acc_half,
                    tile_slice(norm_exchange_gm, make_tiler((self.projection_row_block, 128), alignment=(1, 1)),
                        (subblock_idx, 0)))
                vec_sync_all()
                with vf(mode="simd"):
                    full, _ = update_mask(VL, elem_bits=32)
                    for segment in range(self.projection_row_block * 128 // VL):
                        offset = segment * VL
                        value = vcast(vload(acc_half, offset), dtypes.bfloat16, mask=full)
                        vstore_pack(f_half, offset, value, full, pack_mode=PackMode.B32_TO_B16)
                vec_sync_all()
                mem_copy(
                    tile_slice(fa_workspace_gm, make_tiler((self.projection_row_block, 128), alignment=(1, 1)),
                        (subblock_idx, 0)),
                    f_half)
                vec_sync_block_arrive(PIPE.MTE3, 4, mode=0)
                vec_sync_block_wait(PIPE.S, 4, mode=0)
                vec_sync_block_arrive(PIPE.MTE3, 5, mode=2)
                fused = BetaZSharedStage(
                    self.row_count, self.projection_input_l2_cache_ctl, self.projection_weight_l2_cache_ctl)
                fused.project(hidden_gm, output_gate_weight_gm, beta_weight_gm,
                    tile_slice(output_gate_workspace_gm, (128, 128), (0, 5)), beta_workspace_gm, subblock_idx)
                cube_sync_block_wait(PIPE.S, 5, mode=2)
                onchip_rewind(reset_sync_id=True)
                projection_stage = ProjectionStage(
                    self.row_count, self.projection_input_l2_cache_ctl, self.projection_weight_l2_cache_ctl)
                f_l1 = from_tensor(
                    RingBuffer(
                        MemLoc.L1, dtypes.bfloat16, make_layout((128 * 128,)), depth=1, data_format="nd"
                    ).next_write(),
                    layout=make_layout((self.row_count, 128)),
                    data_format="nz",
                )
                fb_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((128, 128)), depth=1).next_write()
                mem_copy(f_l1, fa_workspace_gm)
                mem_copy(fb_l1, tile_slice(fb_weight_gm, (128, 128), (5, 0)))
                projection_stage.matmul_resident(f_l1, fb_l1)
                projection_stage.publish_result(tile_slice(decay_workspace_gm, (128, 128), (0, 5)))
                vec_sync_all()
                vec_sync_block_wait(PIPE.S, 0, mode=0)

    @jit
    def _frontend_large(self, out_gm: Tensor, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor,
        decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, beta_workspace_gm: Tensor,
        fa_workspace_gm: Tensor, norm_exchange_gm: Tensor, hidden_gm: Tensor, qkv_weight_gm: Tensor,
        fa_weight_gm: Tensor, fb_weight_gm: Tensor, beta_weight_gm: Tensor, output_gate_weight_gm: Tensor,
        output_norm_weight_gm: Tensor, o_proj_weight_gm: Tensor, a_log_gm: Tensor, dt_bias_gm: Tensor,
        initial_state_gm: Tensor, final_state_gm: Tensor, state_indices_gm: Tensor, accepted_gm: Tensor,
        conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor,
        scale_value: float, lower_bound: float, rms_norm_eps: float):
        self.row_count = hidden_gm.shape[0]
        self.projection_row_block = self.row_count // 2
        self.recurrent_wave_rows = self.row_count // self.recurrent_wave_count
        batches_per_subblock = self.batch_tile // 2
        block_idx = get_block_idx()
        block_num = get_block_num()
        subblock_idx = get_subblock_id()
        n_tiles = self.qkv_block_count
        k_tiles = ceil_div(hidden_gm.shape[1], TILE)
        if const_expr(self.block_num == 32):
            group_idx = block_idx // 16
            local_idx = block_idx % 16
            block_idx = (
                group_idx * 9 + local_idx
                if local_idx < 9
                else (
                    18 + group_idx * 3 + local_idx - 9
                    if local_idx < 12
                    else 24 + group_idx
                    if local_idx == 12
                    else 26 + group_idx * 3 + local_idx - 13))
        if block_idx == self.beta_block:
            beta_stage = ProjectionStage(self.row_count, self.projection_input_l2_cache_ctl,
                self.projection_weight_l2_cache_ctl, tile_width=BETA_TILE)
            beta_stage.project_to_gm(hidden_gm, beta_weight_gm, beta_workspace_gm, 0, k_tiles)
        else:
            onchip_rewind(reset_sync_id=True)
            projection_stage = ProjectionStage(
                self.row_count, self.projection_input_l2_cache_ctl, self.projection_weight_l2_cache_ctl)
            low_rank_stage = LowRankDecayStage(projection_stage, self.num_heads)
            conv_stage = ConvSiluStage(self.seq_len, self.projection_row_block)
            selected_history = Buffer(
                MemLoc.UB, dtypes.bfloat16, make_layout((batches_per_subblock * (CONV_KERNEL - 1), TILE))
            )
            for n_idx in range(block_idx, n_tiles, block_num):
                projection_stage.matmul_hidden(hidden_gm, qkv_weight_gm, n_idx, k_tiles)
                for projection_head in range(3 * self.num_heads):
                    if n_idx == projection_head:
                        projection = projection_head // self.num_heads
                        value_head = projection_head - projection * self.num_heads
                        channel_tile = projection * self.num_heads + value_head
                        conv_stage.load_weight(
                            tile_slice(conv_weight_gm[projection, value_head, None, None], (CONV_KERNEL, TILE), (0, 0)))
                        for local_batch in range(batches_per_subblock):
                            batch_index = subblock_idx * batches_per_subblock + local_batch
                            cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                            conv_accepted = dtypes.int64(conv_accepted_gm[batch_index])
                            history_offset = conv_accepted - 1 if conv_accepted > 0 else 0
                            if cache_index != 0:
                                state_view = conv_state_gm[cache_index, None, None]
                                for history_row in range(CONV_KERNEL - 1):
                                    mem_copy(
                                        tile_slice(selected_history, (1, TILE),
                                            (local_batch * (CONV_KERNEL - 1) + history_row, 0)),
                                        tile_slice(state_view, (1, TILE), (history_offset + history_row, channel_tile)))
                projection_stage.acquire_result()
                for projection_head in range(3 * self.num_heads):
                    if n_idx == projection_head:
                        projection = projection_head // self.num_heads
                        for local_batch in range(batches_per_subblock):
                            batch_index = subblock_idx * batches_per_subblock + local_batch
                            cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                            if cache_index == 0:
                                conv_stage.zero_sequence(local_batch)
                            else:
                                history_view = tile_slice(selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0))
                                conv_stage.install_history(history_view)
                                state_view = conv_state_gm[cache_index, None, None]
                                for cache_row in range(2):
                                    mem_copy(
                                        tile_slice(state_view, (1, TILE), (cache_row, projection_head)),
                                        tile_slice(history_view, (1, TILE), (cache_row + 1, 0)))
                                conv_stage.convolve_sequence(local_batch, projection_stage.projection_fp32,
                                    tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (0, 0)))
                        vec_sync_notify(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                        vec_sync_wait(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                        for local_batch in range(batches_per_subblock):
                            batch_index = subblock_idx * batches_per_subblock + local_batch
                            cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                            if cache_index != 0:
                                state_view = conv_state_gm[cache_index, None, None]
                                for cache_token in range(self.seq_len):
                                    mem_copy(
                                        tile_slice(state_view, (1, TILE), (cache_token + 2, projection_head)),
                                        tile_slice(conv_stage.raw_bf16, (1, TILE),
                                            (local_batch * self.seq_len + cache_token, 0)))
                vec_sync_all()
                if n_idx < self.num_heads:
                    projection_stage.publish_source(
                        tile_slice(q_workspace_gm, (128, TILE), (0, n_idx)), conv_stage.output_bf16, subblock_idx)
                elif n_idx < 2 * self.num_heads:
                    projection_stage.publish_source(
                        tile_slice(k_workspace_gm, (128, TILE), (0, n_idx - self.num_heads)), conv_stage.output_bf16,
                        subblock_idx)
                else:
                    projection_stage.publish_source(
                        tile_slice(v_workspace_gm, (128, TILE), (0, n_idx - 2 * self.num_heads)),
                        conv_stage.output_bf16, subblock_idx)
            if block_idx >= self.qkv_block_count and block_idx < self.beta_block:
                output_head = block_idx - self.qkv_block_count
                projection_stage.project(hidden_gm, output_gate_weight_gm, output_head, k_tiles)
                projection_stage.publish(
                    tile_slice(output_gate_workspace_gm, (128, TILE), (0, output_head)), subblock_idx)
            if block_idx == self.low_rank_block:
                low_rank_stage.project(decay_workspace_gm, hidden_gm, fa_weight_gm, fb_weight_gm, k_tiles, subblock_idx)

    @jit
    def _execute_compact_s8(self, out_gm: Tensor, q_workspace_gm: Tensor, k_workspace_gm: Tensor,
        v_workspace_gm: Tensor, decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor,
        beta_workspace_gm: Tensor, fa_workspace_gm: Tensor, norm_exchange_gm: Tensor, hidden_gm: Tensor,
        qkv_weight_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor, beta_weight_gm: Tensor,
        output_gate_weight_gm: Tensor, output_norm_weight_gm: Tensor, o_proj_weight_gm: Tensor, a_log_gm: Tensor,
        dt_bias_gm: Tensor, initial_state_gm: Tensor, final_state_gm: Tensor, state_indices_gm: Tensor,
        accepted_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor,
        conv_weight_gm: Tensor, scale_value: float, lower_bound: float, rms_norm_eps: float):
        self.batch_groups = accepted_gm.shape[0] // BATCH_TILE
        self.seq_len = 8
        self.row_count = accepted_gm.shape[0] * self.seq_len
        self.projection_row_block = self.row_count // 2
        recurrent_items = accepted_gm.shape[0] * self.num_heads
        recurrent_lanes = min(48, 2 * self.block_num)
        recurrent_wave_count = ceil_div(recurrent_items, recurrent_lanes)
        self.recurrent_wave_rows = self.row_count // recurrent_wave_count
        if const_expr(self.block_num == 24):
            self._frontend_24_single_group(q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm,
                output_gate_workspace_gm, beta_workspace_gm, fa_workspace_gm, norm_exchange_gm, hidden_gm,
                qkv_weight_gm, fa_weight_gm, fb_weight_gm, beta_weight_gm, output_gate_weight_gm, conv_state_gm,
                conv_state_indices_gm, conv_accepted_gm, conv_weight_gm)
        else:
            self._frontend_large(out_gm, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm,
                output_gate_workspace_gm, beta_workspace_gm, fa_workspace_gm, norm_exchange_gm, hidden_gm,
                qkv_weight_gm, fa_weight_gm, fb_weight_gm, beta_weight_gm, output_gate_weight_gm,
                output_norm_weight_gm, o_proj_weight_gm, a_log_gm, dt_bias_gm, initial_state_gm, final_state_gm,
                state_indices_gm, accepted_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm,
                scale_value, lower_bound, rms_norm_eps)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        state_row_block = TILE
        block_idx = get_block_idx()
        subblock_idx = get_subblock_id()
        if const_expr(self.block_num == 32):
            group_idx = block_idx // 16
            local_idx = block_idx % 16
            block_idx = group_idx * 12 + local_idx if local_idx < 12 else 24 + group_idx * 4 + local_idx - 12
        recurrent_active = block_idx < recurrent_lanes // 2
        recurrent_stage = RecurrentKDAStage(state_row_block, self.num_heads, state_key_unroll=KDA_STATE_KEY_UNROLL,
            state_update_unroll=KDA_STATE_UPDATE_UNROLL, state_store_l2_cache_ctl=self.state_store_l2_cache_ctl)
        output_gate_stage = OutputGateStage()
        output_projection_stage = _TiledOutputProjectionStage(self.output_tile_width, self.recurrent_wave_rows,
            kc=OPROJ_KS * 2 if self.output_weight_resident else OPROJ_KC, tiles_per_core=self.output_tiles_per_core,
            resident_input=False, resident_weight=self.output_weight_resident,
            tile_stride=24 if self.block_num == 24 else 1, l0c_depth=2 if self.block_num == 24 else 1)
        if const_expr(self.output_weight_resident):
            output_projection_stage.prefetch_weight(o_proj_weight_gm)
        if recurrent_active:
            recurrent_stage.load_gate_params(a_log_gm, dt_bias_gm)
            output_gate_stage.load_gamma(output_norm_weight_gm)
        for wave in range(recurrent_wave_count):
            item_start = wave * recurrent_lanes + block_idx * 2 + subblock_idx
            item_count = 1
            if recurrent_active:
                run_recurrent_wave(recurrent_stage, output_gate_stage, q_workspace_gm, k_workspace_gm, v_workspace_gm,
                    decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, initial_state_gm, final_state_gm,
                    state_indices_gm, accepted_gm, item_start, item_start + item_count, accepted_gm.shape[0],
                    self.seq_len, self.num_heads, state_row_block, scale_value, lower_bound, rms_norm_eps,
                        nb_group_batch=self.recurrent_wave_rows // self.seq_len)
            publish_batch_group_vector_grid_to_cube(3 + wave * 2, 4 + wave * 2)
            output_projection_stage.project(out_gm, q_workspace_gm, o_proj_weight_gm, self.num_heads, wave)

    @jit
    def _run_backend_stream(self, out_gm: Tensor, q_workspace_gm: Tensor, k_workspace_gm: Tensor,
        v_workspace_gm: Tensor, decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor,
        beta_workspace_gm: Tensor, fa_workspace_gm: Tensor, norm_exchange_gm: Tensor, hidden_gm: Tensor,
        qkv_weight_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor, beta_weight_gm: Tensor,
        output_gate_weight_gm: Tensor, output_norm_weight_gm: Tensor, o_proj_weight_gm: Tensor, a_log_gm: Tensor,
        dt_bias_gm: Tensor, initial_state_gm: Tensor, final_state_gm: Tensor, state_indices_gm: Tensor,
        accepted_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor,
        conv_weight_gm: Tensor, scale_value: float, lower_bound: float, rms_norm_eps: float):
        batch_size = accepted_gm.shape[0]
        total = batch_size * 6
        slot_capacity = 2 * get_block_num()
        slot_count = ceil_div(total, slot_capacity)
        chunk_rows = 8 * self.seq_len
        block_idx = get_block_idx()
        subblock_idx = get_subblock_id()
        recurrent_stage = RecurrentKDAStage(TILE, self.num_heads, state_key_unroll=KDA_STATE_KEY_UNROLL,
            state_update_unroll=KDA_STATE_UPDATE_UNROLL, state_store_l2_cache_ctl=self.state_store_l2_cache_ctl)
        output_gate_stage = OutputGateStage()
        if const_expr(self.block_num == 8):
            output_projection_stage = _TiledOutputProjectionStage(self.output_tile_width, chunk_rows, kc=384,
                tiles_per_core=self.output_tiles_per_core, row_capacity=64, resident_input=True, resident_weight=False,
                tile_stride=1, l0c_depth=2)
        elif const_expr(self.block_num == 16 or self.block_num == 24):
            output_projection_stage = _TiledOutputProjectionStage(self.output_tile_width, chunk_rows, kc=384,
                tiles_per_core=self.output_tiles_per_core, row_capacity=64, resident_input=False,
                resident_weight=False, tile_stride=self.block_num, l0c_depth=2)
        else:
            output_projection_stage = _TiledOutputProjectionStage(self.output_tile_width, chunk_rows, kc=384,
                tiles_per_core=self.output_tiles_per_core, row_capacity=64, resident_input=False, resident_weight=True,
                tile_stride=1, l0c_depth=1)
        output_projection_stage.prefetch_weight(o_proj_weight_gm)
        recurrent_stage.load_gate_params(a_log_gm, dt_bias_gm)
        output_gate_stage.load_gamma(output_norm_weight_gm)
        first_item = block_idx * 2 + subblock_idx
        if first_item < total:
            prefetch_recurrent_item(recurrent_stage, output_gate_stage, q_workspace_gm, k_workspace_gm, v_workspace_gm,
                decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, first_item, batch_size, self.seq_len,
                6, TILE, nb_group_batch=chunk_rows // self.seq_len)
            prefetch_recurrent_state(recurrent_stage, initial_state_gm, state_indices_gm, accepted_gm, first_item,
                batch_size, self.seq_len, 6, TILE, nb_group_batch=chunk_rows // self.seq_len)
        for slot in range(slot_count):
            item = slot * slot_capacity + block_idx * 2 + subblock_idx
            if item < total:
                run_recurrent_wave(recurrent_stage, output_gate_stage, q_workspace_gm, k_workspace_gm, v_workspace_gm,
                    decay_workspace_gm, output_gate_workspace_gm, beta_workspace_gm, initial_state_gm, final_state_gm,
                    state_indices_gm, accepted_gm, item, item + 1, batch_size, self.seq_len, 6, TILE, scale_value,
                    lower_bound, rms_norm_eps, defer_final_snapshot=True, first_inputs_prefetched=True,
                    first_state_prefetched=True, next_item_stride=2 * self.block_num,
                        nb_group_batch=chunk_rows // self.seq_len)
            completed_before = slot * slot_capacity if slot * slot_capacity < total else total
            completed_after = (slot + 1) * slot_capacity if (slot + 1) * slot_capacity < total else total
            ready_before = completed_before // 48
            ready_after = completed_after // 48
            publish_vector_grid_to_cube(3, 4, ack_flag=5)
            if item < total:
                batch_index, value_head = idx2crd(
                    _recurrent_item_index(item, batch_size, 6, chunk_rows // self.seq_len), [batch_size, 6])
                final_row = batch_index * self.seq_len + self.seq_len - 1
                snapshot_index = dtypes.int64(state_indices_gm[final_row])
                recurrent_stage.store_state(
                    tile_slice(final_state_gm[snapshot_index, value_head, None, None], (TILE, TILE), (0, 0)))
            for chunk in range(ready_before, ready_after):
                output_projection_stage.project(out_gm, q_workspace_gm, o_proj_weight_gm, k_tiles=6, row_tile=chunk)
            onchip_rewind(reset_sync_id=True)

    @jit
    def _execute_task_pool_s8(self, out_gm: Tensor, q_workspace_gm: Tensor, k_workspace_gm: Tensor,
        v_workspace_gm: Tensor, decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor,
        beta_workspace_gm: Tensor, fa_workspace_gm: Tensor, norm_exchange_gm: Tensor, hidden_gm: Tensor,
        qkv_weight_gm: Tensor, fa_weight_gm: Tensor, fb_weight_gm: Tensor, beta_weight_gm: Tensor,
        output_gate_weight_gm: Tensor, output_norm_weight_gm: Tensor, o_proj_weight_gm: Tensor, a_log_gm: Tensor,
        dt_bias_gm: Tensor, initial_state_gm: Tensor, final_state_gm: Tensor, state_indices_gm: Tensor,
        accepted_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor,
        conv_weight_gm: Tensor, scale_value: float, lower_bound: float, rms_norm_eps: float):
        self.batch_groups = accepted_gm.shape[0] // BATCH_TILE
        self.seq_len = 8
        self.row_count = 128
        self.projection_row_block = 64
        self.recurrent_wave_rows = 64
        n384_task_count = self.batch_groups * 8
        use_n384 = n384_task_count * 4 >= self.block_num * 3
        use_32core_g2_tail = self.batch_groups == 2 and self.block_num == 32
        if use_n384:
            self._frontend_adaptive_n384(q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm,
                output_gate_workspace_gm, hidden_gm, qkv_weight_gm, fa_weight_gm, fb_weight_gm, output_gate_weight_gm,
                conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm)
            cube_sync_all()
            onchip_rewind(reset_sync_id=True)
            self._frontend_adaptive_auxiliary(
                decay_workspace_gm, beta_workspace_gm, hidden_gm, fa_weight_gm, fb_weight_gm, beta_weight_gm)
        elif use_32core_g2_tail:
            self._frontend_tail(q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm,
                output_gate_workspace_gm, beta_workspace_gm, hidden_gm, qkv_weight_gm, fa_weight_gm, fb_weight_gm,
                beta_weight_gm, output_gate_weight_gm, accepted_gm, conv_state_gm, conv_state_indices_gm,
                conv_accepted_gm, conv_weight_gm)
        else:
            self._frontend_flat_m128(q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm,
                output_gate_workspace_gm, beta_workspace_gm, hidden_gm, qkv_weight_gm, fa_weight_gm, fb_weight_gm,
                beta_weight_gm, output_gate_weight_gm, accepted_gm, conv_state_gm, conv_state_indices_gm,
                conv_accepted_gm, conv_weight_gm)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        self._run_backend_stream(out_gm, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm,
            output_gate_workspace_gm, beta_workspace_gm, fa_workspace_gm, norm_exchange_gm, hidden_gm, qkv_weight_gm,
            fa_weight_gm, fb_weight_gm, beta_weight_gm, output_gate_weight_gm, output_norm_weight_gm, o_proj_weight_gm,
            a_log_gm, dt_bias_gm, initial_state_gm, final_state_gm, state_indices_gm, accepted_gm, conv_state_gm,
            conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, scale_value, lower_bound, rms_norm_eps)

    @jit
    def execute(self, out_gm: Tensor, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor,
        decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, beta_workspace_gm: Tensor,
        fa_workspace_gm: Tensor, norm_exchange_gm: Tensor, hidden_gm: Tensor, qkv_weight_gm: Tensor,
        fa_weight_gm: Tensor, fb_weight_gm: Tensor, beta_weight_gm: Tensor, output_gate_weight_gm: Tensor,
        output_norm_weight_gm: Tensor, o_proj_weight_gm: Tensor, a_log_gm: Tensor, dt_bias_gm: Tensor,
        initial_state_gm: Tensor, final_state_gm: Tensor, state_indices_gm: Tensor, accepted_gm: Tensor,
        conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor,
        scale_value: float, lower_bound: float, rms_norm_eps: float):
        execution_args = (
            out_gm,
            q_workspace_gm,
            k_workspace_gm,
            v_workspace_gm,
            decay_workspace_gm,
            output_gate_workspace_gm,
            beta_workspace_gm,
            fa_workspace_gm,
            norm_exchange_gm,
            hidden_gm,
            qkv_weight_gm,
            fa_weight_gm,
            fb_weight_gm,
            beta_weight_gm,
            output_gate_weight_gm,
            output_norm_weight_gm,
            o_proj_weight_gm,
            a_log_gm,
            dt_bias_gm,
            initial_state_gm,
            final_state_gm,
            state_indices_gm,
            accepted_gm,
            conv_state_gm,
            conv_state_indices_gm,
            conv_accepted_gm,
            conv_weight_gm,
            scale_value,
            lower_bound,
            rms_norm_eps,)
        batch_groups = accepted_gm.shape[0] // BATCH_TILE
        frontend_panel_tasks = batch_groups * (self.qkv_block_count + self.output_gate_block_count)
        if const_expr(self.block_num >= 24) and frontend_panel_tasks <= self.block_num:
            self._execute_compact_s8(*execution_args)
        else:
            self._execute_task_pool_s8(*execution_args)


def _pack_conv_weights(conv1d_weight: torch.Tensor, num_heads: int) -> torch.Tensor:
    """Pack supported layouts into contiguous [QKV, head, tap, channel] order.

    Canonical weights are reused; head-shared and tap-major weights are
    materialized on each call so updates to the input are always observed.
    """
    if tuple(conv1d_weight.shape) == (3, num_heads, CONV_KERNEL, TILE):
        return conv1d_weight
    if tuple(conv1d_weight.shape) == (3, CONV_KERNEL, TILE):
        return conv1d_weight[:, None, :, :].expand(3, num_heads, CONV_KERNEL, TILE).contiguous()
    if tuple(conv1d_weight.shape) == (CONV_KERNEL, 3 * num_heads * TILE):
        return conv1d_weight.view(CONV_KERNEL, 3, num_heads, TILE).permute(1, 2, 0, 3).contiguous()
    raise ValueError("conv1d_weight must be [3,N,4,128], [3,4,128], or [4,3*N*128]")


def _validate_runtime_scalars(scale: float, lower_bound: float, rms_norm_eps: float) -> tuple[float, float, float]:
    scale_value = float(scale)
    lower_bound_value = float(lower_bound)
    rms_norm_eps_value = float(rms_norm_eps)
    if not math.isfinite(scale_value):
        raise ValueError("scale must be finite")
    if not -5.0 <= lower_bound_value <= 0.0:
        raise ValueError("lower_bound must be in [-5,0]")
    if not math.isfinite(rms_norm_eps_value) or rms_norm_eps_value <= 0.0:
        raise ValueError("rms_norm_eps must be finite and positive")
    return (scale_value, lower_bound_value, rms_norm_eps_value)


def _validate_mega_weight_shapes(call, shape):
    hidden_size, num_heads = shape
    qkv_weight, decay_a_weight, decay_b_weight = call.qkv_weight, call.decay_a_weight, call.decay_b_weight
    output_gate_weight = call.output_gate_weight
    output_norm_weight, output_weight = call.output_norm_weight, call.output_weight
    shape_checks = (
        (tuple(qkv_weight.shape) == (3 * num_heads * TILE, hidden_size),
            "qkv_projection_weight must be [3*N*128,H]",),
        (tuple(decay_a_weight.shape) == (TILE, hidden_size),
            "decay_projection_a_weight must be [128,H]",),
        (tuple(decay_b_weight.shape) == (num_heads * TILE, TILE),
            "decay_projection_b_weight must be [N*128,128]",),
        (tuple(output_gate_weight.shape) == (num_heads * TILE, hidden_size),
            "output_gate_projection_weight must be [N*128,H]",),
        (tuple(output_norm_weight.shape) == (TILE,), "output_norm_weight must be [128]"),
        (tuple(output_weight.shape) == (hidden_size, num_heads * TILE),
            "output_projection_weight must be [H,N*128]",),)
    for condition, message in shape_checks:
        if not condition:
            raise ValueError(message)


def _validate_mega_weight_properties(hidden_states, bf16_tensors, output_norm_weight):
    for name, tensor in bf16_tensors:
        if tensor.dtype != torch.bfloat16:
            raise ValueError(f"{name} must be BF16")
        if tensor.device != hidden_states.device:
            raise ValueError(f"{name} must be on the hidden_states device")
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    if output_norm_weight.dtype != torch.float32:
        raise ValueError("output_norm_weight must be FP32")
    if output_norm_weight.device != hidden_states.device:
        raise ValueError("output_norm_weight must be on the hidden_states device")
    if not output_norm_weight.is_contiguous():
        raise ValueError("output_norm_weight must be contiguous")


def _validate_mega_state_shapes(batch_size, seq_len, num_heads, conv_state, recurrent_state):
    conv_shape_error = (
        conv_state.ndim != 3
        or int(conv_state.shape[0]) < 1
        or int(conv_state.shape[1]) < seq_len + CONV_KERNEL - 2
        or (int(conv_state.shape[2]) != 3 * num_heads * TILE))
    if conv_shape_error:
        raise ValueError("conv_state must be [pool,state_length,3*N*128] with state_length >= S+2")
    if conv_state.dtype != torch.bfloat16 or not conv_state.is_contiguous():
        raise ValueError("conv_state must be contiguous BF16")
    if recurrent_state.ndim != 4 or tuple(recurrent_state.shape[1:]) != (num_heads, TILE, TILE):
        raise ValueError("recurrent_state must be [pool,N,128,128]")
    if int(recurrent_state.shape[0]) < batch_size * seq_len:
        raise ValueError("recurrent state pool needs at least B*S slots")
    if recurrent_state.dtype != torch.float32 or not recurrent_state.is_contiguous():
        raise ValueError("recurrent_state must be contiguous FP32")


def _validate_mega_states(call, shape):
    batch_size, seq_len, num_heads = shape
    hidden_states, conv_state, recurrent_state = call.hidden_states, call.conv_state, call.recurrent_state
    a_log, dt_bias = call.a_log, call.dt_bias
    _validate_mega_state_shapes(batch_size, seq_len, num_heads, conv_state, recurrent_state)
    if tuple(a_log.shape) != (num_heads,) or a_log.dtype != torch.float32:
        raise ValueError("A_log must be FP32 [N]")
    if tuple(dt_bias.shape) != (num_heads, TILE) or dt_bias.dtype != torch.float32:
        raise ValueError("dt_bias must be FP32 [N,128]")
    state_tensors = (conv_state, recurrent_state, a_log, dt_bias)
    if any(tensor.device != hidden_states.device for tensor in state_tensors):
        raise ValueError("all inputs must share one device")
    if any(not tensor.is_contiguous() for tensor in (a_log, dt_bias)):
        raise ValueError("A_log and dt_bias must be contiguous")


def _validate_mega_indices(device, batch_size, seq_len, index_tensors):
    expected = {
        "conv_state_indices": (batch_size,),
        "ssm_state_indices": (batch_size * seq_len,),
        "conv_num_accepted_tokens": (batch_size,),
        "num_accepted_tokens": (batch_size,),
    }
    for name, tensor in index_tensors:
        expected_shape = expected.get(name)
        if expected_shape is None:
            raise KeyError(f"unsupported index tensor: {name}")
        if tuple(tensor.shape) != expected_shape:
            suffix = "B*S" if name == "ssm_state_indices" else "B"
            raise ValueError(f"{name} must be [{suffix}]")
        if tensor.dtype != torch.int32:
            raise ValueError(f"{name} must be int32")
        if tensor.device != device or not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous on the input device")


def _mega_workspace_views(workspace, row_count, widths):
    regions = torch.split(workspace, [row_count * width for width in widths])
    views = []
    for region, width in zip(regions, widths):
        views.append(region.view(row_count, width))
    return tuple(views)


CORE_NUM = 32


class _Projection384Operations:
    """Projection operations shared by stages with independent buffer layouts."""

    projection_fp32: object

    @jit
    def matmul_hidden3(self, hidden_gm, weight_gm, m_group, n_macro, k_tiles):
        for kc_idx in range(k_tiles * TILE // PROJECTION_KC):
            a_l1_slot = from_tensor(self.a_l1.next_write(), layout=make_layout(self.a_l1_shape), data_format="nz")
            mem_copy(a_l1_slot, tile_slice(hidden_gm, (self.rows, PROJECTION_KC), (m_group, kc_idx)),
                options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
            b_l1_slot = self.b_l1.next_write()
            mem_copy(b_l1_slot, tile_slice(weight_gm, (3 * TILE, PROJECTION_KC), (n_macro, kc_idx)),
                options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
            for ks_idx in range(PROJECTION_KC // PROJECTION_KS):
                l0a_slot = from_tensor(self.l0a.next_write(), layout=make_layout(self.l0a_shape), data_format='nz')
                l0a_slot_source_3 = tile_slice(a_l1_slot, (self.rows, PROJECTION_KS), (0, ks_idx))
                l0a_slot = l0a_slot[tuple(map(slice, l0a_slot_source_3.shape))]
                mem_copy(l0a_slot, l0a_slot_source_3)
                l0b_slot = self.l0b.next_write()
                l0b_slot_source_8 = tile_slice(b_l1_slot, (TILE, PROJECTION_KS), (0, ks_idx))
                l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_8.shape))]
                mem_copy(l0b_slot, l0b_slot_source_8)
                matmul(self.l0c0, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if kc_idx == k_tiles * TILE // PROJECTION_KC - 1 and ks_idx == PROJECTION_KC // PROJECTION_KS - 1:
                    mem_copy(self.projection_half0, self.l0c0.partition(dim=0))
                l0b_slot = self.l0b.next_write()
                l0b_slot_source_9 = tile_slice(b_l1_slot, (TILE, PROJECTION_KS), (1, ks_idx))
                l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_9.shape))]
                mem_copy(l0b_slot, l0b_slot_source_9)
                matmul(self.l0c1, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if kc_idx == k_tiles * TILE // PROJECTION_KC - 1 and ks_idx == PROJECTION_KC // PROJECTION_KS - 1:
                    mem_copy(self.projection_half1, self.l0c1.partition(dim=0))
                l0b_slot = self.l0b.next_write()
                l0b_slot_source_10 = tile_slice(b_l1_slot, (TILE, PROJECTION_KS), (2, ks_idx))
                l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_10.shape))]
                mem_copy(l0b_slot, l0b_slot_source_10)
                matmul(self.l0c2, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if kc_idx == k_tiles * TILE // PROJECTION_KC - 1 and ks_idx == PROJECTION_KC // PROJECTION_KS - 1:
                    mem_copy(self.projection_half2, self.l0c2.partition(dim=0))

    @jit
    def acquire_result0(self):
        self.projection_fp32 = self.projection_half0

    @jit
    def acquire_result1(self):
        self.projection_fp32 = self.projection_half1

    @jit
    def acquire_result2(self):
        self.projection_fp32 = self.projection_half2

    @jit
    def cast_result(self):
        with vf(mode="simd"):
            full, _ = update_mask(VL, elem_bits=32)
            for segment in range(self.rows // 2 * TILE // VL):
                offset = segment * VL
                value = vcast(vload(self.projection_fp32, offset), dtypes.bfloat16, mask=full)
                vstore_pack(self.projection_bf16, offset, value, full, pack_mode=PackMode.B32_TO_B16)

    @jit
    def publish(self, workspace_gm, m_group, output_head, subblock_idx, source):
        if const_expr(self.allow_tail):
            start = m_group * self.rows + subblock_idx * (self.rows // 2)
            valid = workspace_gm.shape[0] - start
            if valid > self.rows // 2:
                valid = self.rows // 2
            if valid > 0:
                mem_copy(
                    workspace_gm[start: start + valid, output_head * TILE: (output_head + 1) * TILE],
                    source[0:valid, None])
        else:
            self.publish_full(workspace_gm, m_group, output_head, subblock_idx, source)

    def publish_full(self, workspace_gm, m_group, output_head, subblock_idx, source):
        whole_tile = tile_slice(workspace_gm, (self.rows, TILE), (m_group, output_head))
        out_half = tile_slice(whole_tile, make_tiler((self.rows // 2, TILE), alignment=(1, 1)), (subblock_idx, 0))
        mem_copy(out_half, source)


class _BaseProjection384(_Projection384Operations):
    """MxN384 projection that reuses each hidden panel for three outputs."""

    def __init__(
        self,
        rows=128,
        input_l2_cache_ctl=0,
        weight_l2_cache_ctl=0):
        self.rows = int(rows)
        self.allow_tail = False
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self.a_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.rows, PROJECTION_KC)), depth=2)
        self.a_l1_shape = (self.rows, PROJECTION_KC)
        self.b_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((3 * TILE, PROJECTION_KC)), depth=2)
        self.l0a = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((self.rows, PROJECTION_KS)), depth=2)
        self.l0a_shape = (self.rows, PROJECTION_KS)
        self.l0b = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((TILE, PROJECTION_KS)), depth=2)
        self.l0c0 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((self.rows, TILE)), depth=1).next_write()
        self.l0c1 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((self.rows, TILE)), depth=1).next_write()
        self.l0c2 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((self.rows, TILE)), depth=1).next_write()
        self.projection_half0 = RingBuffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((self.rows // 2, TILE)),
            depth=1,
        ).next_write()
        self.projection_half1 = RingBuffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((self.rows // 2, TILE)),
            depth=1,
        ).next_write()
        self.projection_half2 = RingBuffer(
            MemLoc.UB,
            dtypes.float32,
            make_layout((self.rows // 2, TILE)),
            depth=1,
        ).next_write()
        self.projection_bf16 = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((self.rows // 2, TILE)))
        self.projection_fp32: object


class _BaseProjection256(_Projection384Operations):
    """Two N128 accumulators, including the M256 L0C capacity boundary."""

    def __init__(
        self,
        rows,
        allow_tail=False):
        self.rows = int(rows)
        self.allow_tail = bool(allow_tail)
        self.input_l2_cache_ctl = 0
        self.weight_l2_cache_ctl = 4
        self.a_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((rows, 256)), depth=2)
        self.a_l1_shape = (rows, 256)
        self.b_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((256, 256)), depth=2)
        self.l0a = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((rows, 64)), depth=2)
        self.l0a_shape = (rows, 64)
        self.l0b = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((128, 64)), depth=2)
        self.l0c0 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((rows, 128)), depth=1).next_write()
        self.l0c1 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((rows, 128)), depth=1).next_write()
        self.half = RingBuffer(MemLoc.UB, dtypes.float32, make_layout((rows // 2, 128)), depth=1)
        self.half_shape = (rows // 2, 128)
        self.projection_bf16 = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((rows // 2, 128)))

    @jit
    def matmul_hidden2(self, x, w, group, macro):
        for kc in range(28):
            a = from_tensor(self.a_l1.next_write(), layout=make_layout(self.a_l1_shape), data_format="nz")
            b = self.b_l1.next_write()
            if const_expr(self.allow_tail):
                valid = x.shape[0] - group * self.rows
                if valid > self.rows:
                    valid = self.rows
                mem_copy(a[0:valid, None], x[group * self.rows: group * self.rows + valid, kc * 256: (kc + 1) * 256],
                    options=copy_options(l2_cache_ctl=0))
            else:
                mem_copy(a, tile_slice(x, (self.rows, 256), (group, kc)), options=copy_options(l2_cache_ctl=0))
            mem_copy(b, tile_slice(w, (256, 256), (macro, kc)),
                options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
            for ks in range(4):
                l0a = from_tensor(self.l0a.next_write(), layout=make_layout(self.l0a_shape), data_format='nz')
                l0a_source = tile_slice(a, (self.rows, 64), (0, ks))
                l0a = l0a[tuple(map(slice, l0a_source.shape))]
                mem_copy(l0a, l0a_source)
                l0b = self.l0b.next_write()
                l0b_source = tile_slice(b, (128, 64), (0, ks))
                l0b = l0b[tuple(map(slice, l0b_source.shape))]
                mem_copy(l0b, l0b_source)
                matmul(self.l0c0, l0a, l0b, init=kc == 0 and ks == 0)
                l0b = self.l0b.next_write()
                l0b_source_2 = tile_slice(b, (128, 64), (1, ks))
                l0b = l0b[tuple(map(slice, l0b_source_2.shape))]
                mem_copy(l0b, l0b_source_2)
                matmul(self.l0c1, l0a, l0b, init=kc == 0 and ks == 0)

    @jit
    def acquire_result0(self):
        self.projection_fp32 = self.half.next_write().view(self.half_shape)
        mem_copy(self.projection_fp32, self.l0c0.partition(dim=0))

    @jit
    def acquire_result1(self):
        self.projection_fp32 = self.half.next_write().view(self.half_shape)
        mem_copy(self.projection_fp32, self.l0c1.partition(dim=0))


class OutputProjectionStage:
    """Shared output projection with compile-time tile mapping and buffer sizes."""

    def __init__(
        self,
        tile_width: int = 128,
        row_count: int = TILE,
        input_l2_cache_ctl: int = 0,
        weight_l2_cache_ctl: int = 0,
        store_l2_cache_ctl: int = 0,
        tiles_per_core: int = 2,
        *,
        kc: int = OPROJ_KC,
        resident_input: bool = False,
        resident_weight: bool = False,
        tile_stride: int = 1,
        l0c_depth: int = 1,
        row_capacity: int = 64,
        num_heads: int = 6,
        allow_tail: bool = False):
        self.allow_tail = bool(allow_tail)
        self.num_heads = int(num_heads)
        self.tiles_per_core = int(tiles_per_core)
        self.tile_width = int(tile_width)
        self.row_count = row_count
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self.store_l2_cache_ctl = int(store_l2_cache_ctl)
        self.kc = int(kc)
        self.resident_input = resident_input
        self.resident_weight = resident_weight
        self.tile_stride = int(tile_stride)
        self.row_capacity = int(row_capacity)
        self.ks = OPROJ_KS
        if self.resident_weight:
            self.resident_weight_rows = self.tile_width * self.tiles_per_core
            self.b_l1 = Buffer(
                MemLoc.L1,
                dtypes.bfloat16,
                make_layout((self.resident_weight_rows, self.num_heads * TILE)),
            )
        else:
            self.b_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.tile_width, self.kc)), depth=2)
        self.a_l1 = RingBuffer(
            MemLoc.L1,
            dtypes.bfloat16,
            make_layout((self.row_capacity * (self.num_heads * TILE if self.resident_input else self.kc),)),
            depth=1 if self.resident_input else 2,
            data_format="nd",
        )
        self.a_l1_shape = (self.row_count, self.num_heads * TILE if self.resident_input else self.kc)
        self.l0a = RingBuffer(
            MemLoc.L0A, dtypes.bfloat16, make_layout((self.row_capacity * self.ks,)), depth=2, data_format="nd"
        )
        self.l0a_shape = (self.row_count, self.ks)
        self.l0b = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((self.tile_width, self.ks)), depth=2)
        self.l0c = RingBuffer(
            MemLoc.L0C,
            dtypes.float32,
            make_layout((self.row_capacity * self.tile_width,)),
            depth=l0c_depth,
            data_format="nd",
        )
        self.l0c_shape = (self.row_count, self.tile_width)

    @jit
    def prefetch_weight(self, weight_gm: Tensor):
        """Keep this AIC's complete output-width-by-K768 Weight-NZ shard in L1."""
        if const_expr(self.resident_weight):
            resident_shards = ceil_div(weight_gm.shape[0], self.resident_weight_rows)
            if get_block_idx() < resident_shards:
                mem_copy(self.b_l1, tile_slice(weight_gm, (self.resident_weight_rows, self.num_heads * TILE),
                    (get_block_idx(), 0)), options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))

    @jit
    def project(self, out_gm: Tensor, gated_workspace_gm: Tensor, weight_gm: Tensor, k_tiles: int, row_tile: int):
        """Compute each AIC's assigned output tiles."""
        tile_count = ceil_div(out_gm.shape[1], self.tile_width)
        wave_start = row_tile * self.row_count
        wave_end = wave_start + self.row_count
        if const_expr(self.allow_tail):
            if wave_end > out_gm.shape[0]:
                wave_end = out_gm.shape[0]
        valid = wave_end - wave_start
        gated_wave = gated_workspace_gm[wave_start:wave_end, None]
        out_wave = out_gm[wave_start:wave_end, None]
        if const_expr(self.resident_input):
            resident_a = from_tensor(self.a_l1.next_write(), layout=make_layout(self.a_l1_shape), data_format="nz")
            mem_copy(resident_a, tile_slice(gated_wave, (self.row_capacity, self.num_heads * TILE), (0, 0)),
                options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
        first_tile = get_block_idx() * self.tiles_per_core
        for local_tile in range(self.tiles_per_core):
            if const_expr(self.resident_input):
                output_tile = get_block_idx() * self.tiles_per_core + local_tile
            elif const_expr(self.tile_stride != 1):
                output_tile = get_block_idx() + local_tile * self.tile_stride
            else:
                output_tile = first_tile + local_tile
            if output_tile < tile_count:
                accumulator = from_tensor(self.l0c.next_write(), layout=make_layout(self.l0c_shape), data_format="nz")
                for kc_idx in range(k_tiles * TILE // self.kc):
                    if const_expr(self.resident_input):
                        a_panel = tile_slice(resident_a, (self.row_capacity, self.kc), (0, kc_idx))
                    else:
                        a_panel = from_tensor(
                            self.a_l1.next_write(), layout=make_layout(self.a_l1_shape), data_format="nz"
                        )
                        if const_expr(self.allow_tail):
                            mem_copy(a_panel[0:valid, None], gated_wave[None, kc_idx * self.kc: (kc_idx + 1) * self.kc],
                                options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
                        else:
                            mem_copy(a_panel, tile_slice(gated_wave, (self.row_capacity, self.kc), (0, kc_idx)),
                                options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
                    if const_expr(self.resident_weight):
                        b_panel = tile_slice(self.b_l1, (self.tile_width, self.kc), (local_tile, kc_idx))
                    else:
                        b_panel = self.b_l1.next_write()
                        mem_copy(b_panel, tile_slice(weight_gm, (self.tile_width, self.kc), (output_tile, kc_idx)),
                            options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
                    for ks_idx in range(self.kc // self.ks):
                        l0a_slot = from_tensor(
                            self.l0a.next_write(), layout=make_layout(self.l0a_shape), data_format="nz"
                        )
                        l0a_slot_source_6 = tile_slice(a_panel, (self.row_capacity, self.ks), (0, ks_idx))
                        l0a_slot = l0a_slot[tuple(map(slice, l0a_slot_source_6.shape))]
                        mem_copy(l0a_slot, l0a_slot_source_6)
                        l0b_slot = self.l0b.next_write()
                        l0b_slot_source_15 = tile_slice(b_panel, (self.tile_width, self.ks), (0, ks_idx))
                        l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_15.shape))]
                        mem_copy(l0b_slot, l0b_slot_source_15)
                        matmul(accumulator, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if const_expr(self.allow_tail):
                    if valid < self.row_count:
                        for row in range(valid // 32):
                            mem_copy(tile_slice(out_wave, (32, self.tile_width), (row, output_tile)),
                                tile_slice(accumulator, (32, self.tile_width), (row, 0)),
                                options=copy_options(l2_cache_ctl=self.store_l2_cache_ctl))
                    else:
                        mem_copy(tile_slice(out_wave, (self.row_capacity, self.tile_width), (0, output_tile)),
                            accumulator, options=copy_options(l2_cache_ctl=self.store_l2_cache_ctl))
                else:
                    mem_copy(tile_slice(out_wave, (self.row_capacity, self.tile_width), (0, output_tile)), accumulator,
                        options=copy_options(l2_cache_ctl=self.store_l2_cache_ctl))


@dataclasses.dataclass(frozen=True)
class Schedule:
    """Compile-time geometry and cache policies for each TP and batch."""

    ragged_output: bool = False
    ragged_main: bool = False
    main_rows: int = 128
    auxiliary_rows: int = 0
    main_width: int = 384
    split_fb: bool = True
    publish_rows: int = 64
    resident_output_weight: bool = True
    state_update_unroll: int = 2
    main_weight_l2_cache_ctl: int = 4
    state_store_l2_cache_ctl: int = 4
    state_load_l2_cache_ctl: int = 2
    fa_width: int = 128

    def __post_init__(self):
        if self.fa_width not in (32, 64, 128):
            raise ValueError("unsupported Fa partition width")
        if self.fa_width != 128 and (not self.split_fb):
            raise ValueError("partitioned Fa requires split_fb")
        if self.main_weight_l2_cache_ctl not in (0, 4):
            raise ValueError("main_weight_l2_cache_ctl must be 0 or 4")
        if self.state_store_l2_cache_ctl not in (0, 4):
            raise ValueError("state_store_l2_cache_ctl must be 0 or 4")
        if self.state_load_l2_cache_ctl not in (0, 2, 4):
            raise ValueError("state_load_l2_cache_ctl must be 0, 2 or 4")
        if self.ragged_main and self.main_width != 256:
            raise ValueError("ragged_main requires N256")
        if self.main_width not in (128, 256, 384):
            raise ValueError("main_width must be 128,256,384")
        if self.main_rows not in (32, 64, 128, 256):
            raise ValueError("main_rows must be 32,64,128,256")
        if self.main_rows == 256 and self.main_width != 256:
            raise ValueError("M256 requires the N256 projection stage")
        if self.auxiliary_rows not in (0, 16, 32, 64, 128):
            raise ValueError("auxiliary_rows must be 0,16,32,64,128")
        if self.publish_rows not in (16, 32, 64, 128, 256):
            raise ValueError("publish_rows must be 16,32,64,128,256")
        if self.state_update_unroll not in (1, 2, 4):
            raise ValueError("state_update_unroll must be 1,2,4")


class BetaProjectionStage(_ProjectionOperations):
    def __init__(
        self,
        rows,
        input_l2_cache_ctl=0,
        weight_l2_cache_ctl=0,
        tile_width=16,
        row_capacity=128):
        self.row_count = int(rows)
        self.row_capacity = int(row_capacity)
        self.tile_width = int(tile_width)
        self.row_block = self.row_count // 2
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self.a_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((rows, 128)), depth=2)
        self.a_l1_shape = (rows, 128)
        self.l0a = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((rows, 64)), depth=2)
        self.l0a_shape = (rows, 64)
        self.l0b = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((tile_width, 64)), depth=2)
        self.l0c = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((rows, tile_width)), depth=2)
        self.l0c_shape = (rows, tile_width)

    @jit
    def matmul_hidden(self, hidden_gm, weight_gm, output_tile, k_tiles):
        accumulator = from_tensor(self.l0c.next_write(), layout=make_layout(self.l0c_shape), data_format="nz")
        beta_l1 = Buffer(
            MemLoc.L1,
            weight_gm.dtype,
            weight_gm.layout,
            physical_layout=weight_gm.physical_layout,
        )
        mem_copy(beta_l1, weight_gm, options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
        for kc_idx in range(k_tiles):
            a = from_tensor(self.a_l1.next_write(), layout=make_layout(self.a_l1_shape), data_format="nz")
            mem_copy(
                a,
                tile_slice(hidden_gm, (self.row_capacity, 128), (0, kc_idx)),
                options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl),
            )
            for ks_idx in range(2):
                l0a = from_tensor(self.l0a.next_write(), layout=make_layout(self.l0a_shape), data_format="nz")
                l0b = self.l0b.next_write()
                mem_copy(l0a, tile_slice(a, (self.row_capacity, 64), (0, ks_idx)))
                mem_copy(l0b, tile_slice(beta_l1, (self.tile_width, 64), (0, kc_idx * 2 + ks_idx)))
                matmul(accumulator, l0a, l0b, init=kc_idx == 0 and ks_idx == 0)

    @jit
    def project_tail(self, beta_gm, x_gm, weight_gm, start, k_tiles):
        """Ragged-tail beta projection: read and write only the rows beyond ``start``."""
        valid = x_gm.shape[0] - start
        if valid > self.row_count:
            valid = self.row_count
        # Stage the weight GM -> L1 first: nonzero l2_cache_ctl is only legal on
        # that hop; the L1 -> L0B panel copies below stay uncontrolled, exactly
        # like the beta path of _ProjectionOperations.matmul_hidden.
        weight_l1 = Buffer(
            MemLoc.L1,
            weight_gm.dtype,
            weight_gm.layout,
            physical_layout=weight_gm.physical_layout,
        )
        mem_copy(weight_l1, weight_gm, options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
        accumulator = from_tensor(self.l0c.next_write(), layout=make_layout(self.l0c_shape), data_format="nz")
        for kc_idx in range(k_tiles):
            a = from_tensor(self.a_l1.next_write(), layout=make_layout(self.a_l1_shape), data_format="nz")
            mem_copy(
                a[0:valid, None],
                x_gm[start: start + valid, kc_idx * TILE: (kc_idx + 1) * TILE],
                options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
            for ks_idx in range(2):
                l0a = from_tensor(self.l0a.next_write(), layout=make_layout(self.l0a_shape), data_format="nz")
                l0b = self.l0b.next_write()
                mem_copy(l0a, tile_slice(a, (self.row_capacity, 64), (0, ks_idx)))
                mem_copy(l0b, tile_slice(weight_l1, (self.tile_width, 64), (0, kc_idx * 2 + ks_idx)))
                matmul(accumulator, l0a, l0b, init=kc_idx == 0 and ks_idx == 0)
        tail_bf16 = self._cast_l0c_tail()
        mem_copy(beta_gm[start: start + valid, 0: self.tile_width], tail_bf16[0:valid, None])


class FaResident(BetaProjectionStage):
    @jit
    def matmul_hidden(self, hidden_gm, weight_gm, output_tile, k_tiles):
        accumulator = from_tensor(self.l0c.next_write(), layout=make_layout(self.l0c_shape), data_format="nz")
        wb = Buffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.tile_width, HIDDEN_SIZE)))
        mem_copy(wb, weight_gm, options=copy_options(l2_cache_ctl=0))
        for kc in range(k_tiles):
            a = from_tensor(self.a_l1.next_write(), layout=make_layout(self.a_l1_shape), data_format="nz")
            mem_copy(a, tile_slice(hidden_gm, (self.row_count, 128), (0, kc)))
            for ks in range(2):
                la = from_tensor(self.l0a.next_write(), layout=make_layout(self.l0a_shape), data_format="nz")
                lb = self.l0b.next_write()
                mem_copy(la, tile_slice(a, (self.row_count, 64), (0, ks)))
                mem_copy(lb, tile_slice(wb, (self.tile_width, 64), (0, kc * 2 + ks)))
                matmul(accumulator, la, lb, init=kc == 0 and ks == 0)


class RecurrentStage(RecurrentKDAStage):
    """Preserve live-state/snapshot double buffering with explicit cache policies."""

    def __init__(
        self,
        row_block,
        num_heads,
        config):
        super().__init__(row_block, num_heads, state_key_unroll=4, state_update_unroll=config.state_update_unroll)
        self.store_policy = config.state_store_l2_cache_ctl
        self.load_policy = config.state_load_l2_cache_ctl

    def load_state(self, state_gm):
        mem_copy(self.state, state_gm, options=copy_options(l2_cache_ctl=self.load_policy))


class TPSchedule(_GridSchedule):
    def __init__(
        self,
        num_heads,
        rows,
        auxiliary_rows,
        publish_rows,
        config,
        seq_len=8):
        super().__init__(32, HIDDEN_SIZE, num_heads, seq_len)
        self.main_rows = rows
        self.auxiliary_rows = auxiliary_rows
        self.publish_rows = publish_rows
        self.config = config
        self.seq_len = seq_len

    @jit
    def _consume_n384_panel(self, projection_stage: _BaseProjection384, conv_stage: ConvSiluStage, selected_history,
        weight_ub, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor,
        output_gate_workspace_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, m_group, n_macro,
        batch_base, batches_per_subblock, subblock_idx, panel):
        """Consume one resident N128 accumulator while Cube holds the other two."""
        logical_n = n_macro * 3 + panel
        if logical_n < 3 * self.num_heads:
            projection = logical_n // self.num_heads
            value_head = logical_n - projection * self.num_heads
            for local_batch in range(batches_per_subblock):
                batch_index = batch_base + local_batch
                if batch_index < conv_state_indices_gm.shape[0]:
                    cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                    if cache_index == 0:
                        conv_stage.zero_sequence(local_batch)
                    else:
                        history_view = tile_slice(selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0))
                        conv_stage.install_history(history_view)
                        state_view = conv_state_gm[cache_index, None, None]
                        mem_copy(
                            tile_slice(state_view[None, 0:2, None], (2, TILE), (0, logical_n)),
                            tile_slice(history_view[1:3, None], (2, TILE), (0, 0)))
                        conv_stage.convolve_sequence(local_batch, projection_stage.projection_fp32, weight_ub)
                        vec_sync_notify(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                        vec_sync_wait(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                        mem_copy(
                            tile_slice(
                                state_view[None, 2: 2 + self.seq_len, None], (self.seq_len, TILE), (0, logical_n)),
                            tile_slice(conv_stage.raw_bf16, (self.seq_len, TILE), (local_batch, 0)))
            vec_sync_all()
            if projection == 0:
                projection_stage.publish(q_workspace_gm, m_group, value_head, subblock_idx, conv_stage.output_bf16)
            elif projection == 1:
                projection_stage.publish(k_workspace_gm, m_group, value_head, subblock_idx, conv_stage.output_bf16)
            else:
                projection_stage.publish(v_workspace_gm, m_group, value_head, subblock_idx, conv_stage.output_bf16)
        else:
            gate_head = logical_n - 3 * self.num_heads
            projection_stage.cast_result()
            vec_sync_all()
            projection_stage.publish(
                output_gate_workspace_gm, m_group, gate_head, subblock_idx, projection_stage.projection_bf16)
        vec_sync_all()

    @jit
    def _prefetch_n256_panel(self, conv_stage: ConvSiluStage, selected_history, conv_state_gm: Tensor,
        conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, n_macro, batch_base,
        batches_per_subblock, panel):
        """Fetch one panel's Conv metadata while its projection is in flight."""
        logical_n = n_macro * 2 + panel
        if logical_n < 3 * self.num_heads:
            projection = logical_n // self.num_heads
            value_head = logical_n - projection * self.num_heads
            mem_copy(
                tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (panel, 0)),
                tile_slice(conv_weight_gm[projection, value_head, None, None], (CONV_KERNEL, TILE), (0, 0)))
            for local_batch in range(batches_per_subblock):
                batch_index = batch_base + local_batch
                if batch_index < conv_state_indices_gm.shape[0]:
                    cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                    conv_accepted = dtypes.int64(conv_accepted_gm[batch_index])
                    history_offset = conv_accepted - 1 if conv_accepted > 0 else 0
                    if cache_index != 0:
                        state_view = conv_state_gm[cache_index, None, None]
                        mem_copy(
                            tile_slice(selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0)),
                            tile_slice(state_view[None, history_offset: history_offset + CONV_KERNEL - 1, None],
                                (CONV_KERNEL - 1, TILE), (0, logical_n)))

    @jit
    def frontend_main(self, q, k, v, gate, x, wqkv, wz, conv, conv_indices, conv_accepted, wc):
        groups = (
            ceil_div(x.shape[0], self.main_rows)
            if const_expr(self.config.ragged_main)
            else x.shape[0] // self.main_rows)
        subblock = get_subblock_id()
        if const_expr(self.config.main_width == 256):
            task_count = groups * (2 * self.num_heads)
            batches = self.main_rows // (2 * self.seq_len)
            for task in range(get_block_idx(), task_count, 32):
                macro = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = _BaseProjection256(self.main_rows, self.config.ragged_main)
                projection.weight_l2_cache_ctl = self.config.main_weight_l2_cache_ctl
                convolution = ConvSiluStage(self.seq_len, self.main_rows // 2, self.main_rows // 2)
                history = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((2 * batches * 3, 128)))
                batch_base = group * (self.main_rows // self.seq_len) + subblock * batches
                if macro < 3 * self.num_heads // 2:
                    projection.matmul_hidden2(x, wqkv, group, macro)
                else:
                    projection.matmul_hidden2(x, wz, group, macro - 3 * self.num_heads // 2)
                h0 = tile_slice(history, (batches * 3, 128), (0, 0))
                h1 = tile_slice(history, (batches * 3, 128), (1, 0))
                self._prefetch_n256_panel(
                    convolution, h0, conv, conv_indices, conv_accepted, wc, macro, batch_base, batches, 0)
                self._prefetch_n256_panel(
                    convolution, h1, conv, conv_indices, conv_accepted, wc, macro, batch_base, batches, 1)
                vec_sync_all()
                projection.acquire_result0()
                self._consume_n384_panel(projection, convolution, h0, tile_slice(convolution.weight, (4, 128), (0, 0)),
                    q, k, v, gate, conv, conv_indices, group, 0, batch_base, batches, subblock, macro * 2)
                projection.acquire_result1()
                self._consume_n384_panel(projection, convolution, h1, tile_slice(convolution.weight, (4, 128), (1, 0)),
                    q, k, v, gate, conv, conv_indices, group, 0, batch_base, batches, subblock, macro * 2 + 1)
        elif const_expr(self.config.main_width == 384):
            task_count = groups * (4 * self.num_heads // 3)
            for task in range(get_block_idx(), task_count, CORE_NUM):
                macro = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = _BaseProjection384(self.main_rows, 0, self.config.main_weight_l2_cache_ctl)
                convolution = ConvSiluStage(self.seq_len, self.main_rows // 2, self.main_rows // 2)
                batches = self.main_rows // (2 * self.seq_len)
                history = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((3 * batches * 3, TILE)))
                if macro < self.num_heads:
                    projection.matmul_hidden3(x, wqkv, group, macro, 56)
                else:
                    projection.matmul_hidden3(x, wz, group, macro - self.num_heads, 56)
                self._consume_n384_triplet(projection, convolution, history, q, k, v, gate, conv, conv_indices,
                    conv_accepted, wc, group, macro, group * (self.main_rows // self.seq_len) + subblock * batches, batches,
                    subblock)
        else:
            for task in range(get_block_idx(), groups * 4 * self.num_heads, CORE_NUM):
                head = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = ProjectionStage(
                    self.main_rows, 0, self.config.main_weight_l2_cache_ctl, row_capacity=self.main_rows)
                convolution = ConvSiluStage(self.seq_len, self.main_rows // 2, self.main_rows // 2)
                self._run_qkvg_task(projection, convolution, tile_slice(x, (self.main_rows, HIDDEN_SIZE), (group, 0)),
                    tile_slice(q, (self.main_rows, self.num_heads * TILE), (group, 0)),
                    tile_slice(k, (self.main_rows, self.num_heads * TILE), (group, 0)),
                    tile_slice(v, (self.main_rows, self.num_heads * TILE), (group, 0)),
                    tile_slice(gate, (self.main_rows, self.num_heads * TILE), (group, 0)), wqkv, wz, conv,
                    conv_indices, conv_accepted, wc, 0 if head < 3 * self.num_heads else 1,
                    head if head < 3 * self.num_heads else head - 3 * self.num_heads, group * (self.main_rows // self.seq_len),
                    self.main_rows // self.seq_len, subblock, 56)

    @jit
    def frontend_auxiliary_partitioned(self, decay, beta, fa, x, wa, wb, wbeta):
        groups = x.shape[0] // self.auxiliary_rows
        for task in range(get_block_idx(), groups * (1 + 128 // self.config.fa_width), 32):
            onchip_rewind(reset_sync_id=True)
            group = task % groups
            part = task // groups
            hidden = tile_slice(x, (self.auxiliary_rows, HIDDEN_SIZE), (group, 0))
            if part == 0:
                stage = BetaProjectionStage(self.auxiliary_rows, 0, 0, tile_width=(self.num_heads + 15) // 16 * 16,
                    row_capacity=self.auxiliary_rows)
                stage.project_to_gm(hidden, wbeta,
                    tile_slice(beta, (self.auxiliary_rows, (self.num_heads + 15) // 16 * 16), (group, 0)), 0, 56)
            else:
                if const_expr(self.config.fa_width <= 32):
                    stage = FaResident(
                        self.auxiliary_rows, 0, 0, tile_width=self.config.fa_width, row_capacity=self.auxiliary_rows)
                else:
                    stage = ProjectionStage(
                        self.auxiliary_rows, 0, 0, tile_width=self.config.fa_width, row_capacity=self.auxiliary_rows)
                stage.project_to_gm(hidden, tile_slice(wa, (self.config.fa_width, HIDDEN_SIZE), (part - 1, 0)),
                    tile_slice(fa, (self.auxiliary_rows, self.config.fa_width), (group, part - 1)), 0, 56)
            vec_sync_all()

    @jit
    def frontend_auxiliary(self, decay, beta, fa, x, wa, wb, wbeta):
        # A single task per core preserves the original concurrent Beta/Fa work.
        # A second task may change its L0A geometry; drain the entire grid there.
        groups = x.shape[0] // self.auxiliary_rows
        if groups * (1 + 128 // self.config.fa_width) <= CORE_NUM:
            self._frontend_auxiliary_concurrent(decay, beta, fa, x, wa, wb, wbeta)
        else:
            self._frontend_auxiliary_separate(decay, beta, fa, x, wa, wb, wbeta)

    @jit
    def _frontend_auxiliary_concurrent(self, decay, beta, fa, x, wa, wb, wbeta):
        if const_expr(self.config.fa_width != 128):
            self.frontend_auxiliary_partitioned(decay, beta, fa, x, wa, wb, wbeta)
        else:
            groups = x.shape[0] // self.auxiliary_rows
            subblock = get_subblock_id()
            for task in range(get_block_idx(), 2 * groups, CORE_NUM):
                onchip_rewind(reset_sync_id=True)
                group = task % groups
                hidden = tile_slice(x, (self.auxiliary_rows, HIDDEN_SIZE), (group, 0))
                if task < groups:
                    stage = BetaProjectionStage(self.auxiliary_rows, 0, 4, tile_width=(self.num_heads + 15) // 16 * 16,
                        row_capacity=self.auxiliary_rows)
                    stage.project_to_gm(hidden, wbeta,
                        tile_slice(beta, (self.auxiliary_rows, (self.num_heads + 15) // 16 * 16), (group, 0)), 0, 56)
                    vec_sync_all()
                else:
                    stage = ProjectionStage(self.auxiliary_rows, 0, 4, row_capacity=self.auxiliary_rows)
                    if const_expr(self.config.split_fb):
                        stage.project_to_gm(hidden, wa, tile_slice(fa, (self.auxiliary_rows, TILE), (group, 0)), 0, 56)
                        vec_sync_all()
                    else:
                        low_rank = LowRankDecayStage(stage, self.num_heads)
                        low_rank.project(tile_slice(decay, (self.auxiliary_rows, self.num_heads * TILE), (group, 0)),
                            hidden, wa, wb, 56, subblock)

    @jit
    def _frontend_auxiliary_separate(self, decay, beta, fa, x, wa, wb, wbeta):
        if const_expr(self.config.fa_width != 128):
            self.frontend_auxiliary_partitioned(decay, beta, fa, x, wa, wb, wbeta)
        else:
            groups = x.shape[0] // self.auxiliary_rows
            subblock = get_subblock_id()
            for group in range(get_block_idx(), groups, CORE_NUM):
                onchip_rewind(reset_sync_id=True)
                stage = BetaProjectionStage(self.auxiliary_rows, 0, 4, tile_width=(self.num_heads + 15) // 16 * 16,
                    row_capacity=self.auxiliary_rows)
                hidden = tile_slice(x, (self.auxiliary_rows, HIDDEN_SIZE), (group, 0))
                stage.project_to_gm(hidden, wbeta,
                    tile_slice(beta, (self.auxiliary_rows, (self.num_heads + 15) // 16 * 16), (group, 0)), 0, 56)
                vec_sync_all()
            global_sync_all()
            onchip_rewind(reset_sync_id=True)
            for group in range(get_block_idx(), groups, CORE_NUM):
                onchip_rewind(reset_sync_id=True)
                stage = ProjectionStage(self.auxiliary_rows, 0, 4, row_capacity=self.auxiliary_rows)
                hidden = tile_slice(x, (self.auxiliary_rows, HIDDEN_SIZE), (group, 0))
                if const_expr(self.config.split_fb):
                    stage.project_to_gm(hidden, wa, tile_slice(fa, (self.auxiliary_rows, TILE), (group, 0)), 0, 56)
                    vec_sync_all()
                else:
                    low_rank = LowRankDecayStage(stage, self.num_heads)
                    low_rank.project(tile_slice(decay, (self.auxiliary_rows, self.num_heads * TILE), (group, 0)),
                        hidden, wa, wb, 56, subblock)

    @jit
    def frontend_fb(self, decay, fa, wb):
        groups = fa.shape[0] // self.auxiliary_rows
        for task in range(get_block_idx(), groups * self.num_heads, CORE_NUM):
            group = task // self.num_heads
            head = task % self.num_heads
            onchip_rewind(reset_sync_id=True)
            stage = ProjectionStage(self.auxiliary_rows, 0, 0, row_capacity=self.auxiliary_rows)
            a = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.auxiliary_rows, TILE)), depth=1).next_write()
            b = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((TILE, TILE)), depth=1).next_write()
            mem_copy(a, tile_slice(fa, (self.auxiliary_rows, TILE), (group, 0)))
            mem_copy(b, tile_slice(wb, (TILE, TILE), (head, 0)))
            stage.matmul_resident(a, b)
            stage.publish_result(tile_slice(decay, (self.auxiliary_rows, TILE), (group, head)))
            vec_sync_all()

    @jit
    def _configure_recurrent(self, _recurrent_stage):
        """Static schedules use the policies installed by the stage constructor."""
        return

    @jit
    def backend(self, out, q, k, v, decay, gate, beta, gamma, wo, alog, bias, initial, final, indices, accepted, scale,
        lower, eps):
        total = accepted.shape[0] * self.num_heads
        slots = ceil_div(total, 64)
        recurrent = RecurrentStage(128, self.num_heads, self.config)
        self._configure_recurrent(recurrent)
        output_gate = OutputGateStage()
        resident = self.config.resident_output_weight and self.num_heads == 6
        kc = 384 if self.publish_rows <= 64 else 256
        if self.publish_rows == 256 and resident:
            kc = 128
        output = OutputProjectionStage(self.output_tile_width, self.publish_rows, kc=kc, tiles_per_core=1,
            resident_weight=resident, row_capacity=self.publish_rows, num_heads=self.num_heads,
            allow_tail=self.config.ragged_output)
        output.prefetch_weight(wo)
        recurrent.load_gate_params(alog, bias)
        output_gate.load_gamma(gamma)
        first = get_block_idx() * 2 + get_subblock_id()
        if first < total:
            prefetch_recurrent_item(
                recurrent, output_gate, q, k, v, decay, gate, beta, first, accepted.shape[0], self.seq_len,
                    self.num_heads, 128, nb_group_batch=self.publish_rows // self.seq_len)
            prefetch_recurrent_state(
                recurrent, initial, indices, accepted, first, accepted.shape[0], self.seq_len, self.num_heads, 128,
                    nb_group_batch=self.publish_rows // self.seq_len)
        for slot in range(slots):
            item = slot * 64 + first
            if item < total:
                run_recurrent_wave(recurrent, output_gate, q, k, v, decay, gate, beta, initial, final, indices,
                    accepted, item, item + 1, accepted.shape[0], self.seq_len, self.num_heads, 128, scale, lower, eps,
                    defer_final_snapshot=True, first_inputs_prefetched=True, first_state_prefetched=True,
                    next_item_stride=64, nb_group_batch=self.publish_rows // self.seq_len)
            before = slot * 64
            after = (slot + 1) * 64 if (slot + 1) * 64 < total else total
            jobs = self.publish_rows // self.seq_len * self.num_heads
            ready_before = before // jobs
            ready_after = after // jobs
            if const_expr(self.config.ragged_output):
                if after == total:
                    ready_after = ceil_div(after, jobs)
            publish_vector_grid_to_cube(3, 4, ack_flag=5)
            if item < total:
                batch, head = idx2crd(
                    _recurrent_item_index(item, accepted.shape[0], self.num_heads, self.publish_rows // self.seq_len),
                    [accepted.shape[0], self.num_heads])
                index = dtypes.int64(indices[batch * self.seq_len + self.seq_len - 1])
                recurrent.store_state(tile_slice(final[index, head, None, None], (128, 128), (0, 0)))
            for chunk in range(ready_before, ready_after):
                output.project(out, q, wo, self.num_heads, chunk)
            onchip_rewind(reset_sync_id=True)


def _validate_mega_hidden(hidden_states, beta_weight):
    if hidden_states.ndim != 3 or hidden_states.shape[1] not in (4, 6, 8):
        raise ValueError("mega_recurrent_kda requires S in (4,6,8) and hidden_states [B,S,7168]")
    if beta_weight.ndim != 2:
        raise ValueError("hidden_states must be [B,8,7168], beta weight [N,7168]")
    b, s, h = map(int, hidden_states.shape)
    n = int(beta_weight.shape[0])
    if n not in (6, 12, 24):
        raise ValueError("TP4/8/16 requires N=24/12/6")
    tp = 96 // n
    if h != 7168 or b % tp or (not tp <= b <= 32 * tp):
        raise ValueError("requires S4/6/8,H7168; extended TP4/8/16 model_batch=1..32")
    if hidden_states.dtype != torch.bfloat16 or not hidden_states.is_contiguous():
        raise ValueError("hidden_states must be contiguous BF16")
    if beta_weight.shape[1] != 7168:
        raise ValueError("beta weight must have H=7168")
    return (b, s, h, n)


@dataclasses.dataclass(frozen=True)
class _Core32TaskSchedule(Schedule):
    """Use the existing 32-core S8 task pool where it wins at short batches."""

    state_store_l2_cache_ctl: int = 0


_SHORT_SCHEDULES = {
    24: {
        "main_rows": 32,
        "main_width": 384,
        "auxiliary_rows": 32,
        "main_weight_l2_cache_ctl": 4,
        "state_store_l2_cache_ctl": 0,
        "state_load_l2_cache_ctl": 2,
        "fa_width": 64, },
    12: {
        "main_rows": 128,
        "main_width": 384,
        "auxiliary_rows": 32,
        "main_weight_l2_cache_ctl": 4,
        "state_store_l2_cache_ctl": 0,
        "state_load_l2_cache_ctl": 2,
        "fa_width": 32, },
    6: {"task_pool32": True}, }

_LARGE_SCHEDULES = {
    heads: dict(ragged_output=True, ragged_main=True, main_rows=256, auxiliary_rows=0, main_width=256,
        split_fb=True, publish_rows=128 if heads == 24 else 64, resident_output_weight=True,
        state_update_unroll=2, main_weight_l2_cache_ctl=0, state_store_l2_cache_ctl=4,
        state_load_l2_cache_ctl=4 if heads == 12 else 2)
    for heads in (24, 12, 6)}


def _tp16_schedule(model_batch):
    if not 1 <= model_batch <= 32:
        raise ValueError("TP16 requires model_batch=1..32")
    if model_batch == 1:
        return _Core32TaskSchedule()
    if model_batch == 2:
        # 32 M64xN384 jobs fill the grid; resident N32 Fa has 20 jobs.
        return Schedule(main_rows=64, main_width=384, auxiliary_rows=64, publish_rows=64,
            main_weight_l2_cache_ctl=0, state_store_l2_cache_ctl=0, fa_width=32)
    # Retain the original N384 task pool and its fused short-batch Fa/Fb.
    return _Core32TaskSchedule(main_weight_l2_cache_ctl=0, state_store_l2_cache_ctl=4 if model_batch >= 7 else 0)


def _intermediate_schedule(num_heads, model_batch, seq_len=8):
    rows = model_batch * (96 // num_heads) * seq_len
    if rows <= 128 and rows & (rows - 1) == 0:
        options = dict(main_rows=128, main_width=384)
    else:
        # TP8 publishes smaller chunks when recurrent work dominates.
        publish_rows = 64 if num_heads == 12 and (model_batch == 5 or model_batch >= 9) else 256
        options = dict(main_rows=256, main_width=256, ragged_main=True, ragged_output=True,
            publish_rows=publish_rows)
    physical_rows = _tile_rows(rows, options["main_rows"], options.get("ragged_main"))
    options["main_weight_l2_cache_ctl"] = 0 if rows > physical_rows else 4
    options["state_store_l2_cache_ctl"] = 4 if model_batch >= 4 else 0
    return Schedule(**options)


def default_schedule(num_heads, model_batch, seq_len=8):
    """Select tile and cache policies for TP and model batch."""
    if num_heads == 6:
        return _tp16_schedule(model_batch)
    if num_heads in (12, 24) and 17 <= model_batch <= 32:
        return Schedule(**_LARGE_SCHEDULES[num_heads])
    if num_heads not in (6, 12, 24) or not 1 <= model_batch <= 16:
        raise ValueError("requires N=24/12/6 and model_batch=1..16")
    if model_batch in (1, 16):
        options = (_SHORT_SCHEDULES if model_batch == 1 else _LARGE_SCHEDULES)[num_heads]
        if options.get("task_pool32"):
            return _Core32TaskSchedule()
        return Schedule(**options)
    return _intermediate_schedule(num_heads, model_batch, seq_len)


class _Core32ProjectionOperations(_Projection384Operations):
    """Projection operations shared by stages with independent buffer layouts."""

    @jit
    def _copy_projection_weight(self, dst, src):
        mem_copy(dst, src, options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))

    @jit
    def matmul_hidden3(self, hidden_gm, weight_gm, m_group, n_macro, k_tiles):
        for kc_idx in range(k_tiles * TILE // PROJECTION_KC):
            a_l1_slot = from_tensor(self.a_l1.next_write(), layout=make_layout(self.a_l1_shape), data_format="nz")
            mem_copy(a_l1_slot, tile_slice(hidden_gm, make_tiler((self.rows, PROJECTION_KC), alignment=(16, 16)),
                (m_group, kc_idx)), options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl))
            b_l1_slot = self.b_l1.next_write()
            self._copy_projection_weight(b_l1_slot,
                tile_slice(weight_gm, (3 * TILE, PROJECTION_KC), (n_macro, kc_idx)))
            for ks_idx in range(PROJECTION_KC // PROJECTION_KS):
                l0a_slot = from_tensor(self.l0a.next_write(), layout=make_layout(self.l0a_shape), data_format='nz')
                l0a_slot_source_4 = tile_slice(a_l1_slot, (128, 128), (0, ks_idx * PROJECTION_KS // 128))[
                    0:self.rows, None
                ]
                l0a_slot = l0a_slot[tuple(map(slice, l0a_slot_source_4.shape))]
                mem_copy(l0a_slot, l0a_slot_source_4)
                l0b_slot = self.l0b.next_write()
                l0b_slot_source_11 = tile_slice(b_l1_slot, (TILE, PROJECTION_KS), (0, ks_idx))
                l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_11.shape))]
                mem_copy(l0b_slot, l0b_slot_source_11)
                matmul(self.l0c0, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if kc_idx == k_tiles * TILE // PROJECTION_KC - 1 and ks_idx == PROJECTION_KC // PROJECTION_KS - 1:
                    mem_copy(self.projection_half0, self.l0c0.partition(dim=0))
                l0b_slot = self.l0b.next_write()
                l0b_slot_source_12 = tile_slice(b_l1_slot, (TILE, PROJECTION_KS), (1, ks_idx))
                l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_12.shape))]
                mem_copy(l0b_slot, l0b_slot_source_12)
                matmul(self.l0c1, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if kc_idx == k_tiles * TILE // PROJECTION_KC - 1 and ks_idx == PROJECTION_KC // PROJECTION_KS - 1:
                    mem_copy(self.projection_half1, self.l0c1.partition(dim=0))
                l0b_slot = self.l0b.next_write()
                l0b_slot_source_13 = tile_slice(b_l1_slot, (TILE, PROJECTION_KS), (2, ks_idx))
                l0b_slot = l0b_slot[tuple(map(slice, l0b_slot_source_13.shape))]
                mem_copy(l0b_slot, l0b_slot_source_13)
                matmul(self.l0c2, l0a_slot, l0b_slot, init=kc_idx == 0 and ks_idx == 0)
                if kc_idx == k_tiles * TILE // PROJECTION_KC - 1 and ks_idx == PROJECTION_KC // PROJECTION_KS - 1:
                    mem_copy(self.projection_half2, self.l0c2.partition(dim=0))


    def publish_full(self, workspace_gm, m_group, output_head, subblock_idx, source):
        whole_tile = tile_slice(workspace_gm, make_tiler((self.rows, TILE), alignment=(16, 16)), (m_group, output_head))
        out_half = tile_slice(whole_tile, make_tiler((self.rows // 2, TILE), alignment=(1, 1)), (subblock_idx, 0))
        mem_copy(out_half, source)


    @jit
    def matmul_hidden2(self, x, w, group, macro):
        for kc in range(28):
            a = from_tensor(self.a_l1.next_write(), layout=make_layout(self.a_l1_shape), data_format="nz")
            b = self.b_l1.next_write()
            if const_expr(self.allow_tail):
                valid = x.shape[0] - group * self.rows
                if valid > self.rows:
                    valid = self.rows
                mem_copy(a[0:valid, None], x[group * self.rows: group * self.rows + valid,
                    kc * 256: (kc + 1) * 256,], options=copy_options(l2_cache_ctl=0))
            else:
                mem_copy(a, tile_slice(x, make_tiler((self.rows, 256), alignment=(16, 16)), (group, kc)),
                    options=copy_options(l2_cache_ctl=0))
            self._copy_projection_weight(b, tile_slice(w, (256, 256), (macro, kc)))
            for ks in range(4):
                l0a = from_tensor(self.l0a.next_write(), layout=make_layout(self.l0a_shape), data_format='nz')
                l0a_source_2 = tile_slice(a, (256, 64), (0, ks * 64 // 64))[0:self.rows, None]
                l0a = l0a[tuple(map(slice, l0a_source_2.shape))]
                mem_copy(l0a, l0a_source_2)
                l0b = self.l0b.next_write()
                l0b_source_3 = tile_slice(b, (128, 64), (0, ks))
                l0b = l0b[tuple(map(slice, l0b_source_3.shape))]
                mem_copy(l0b, l0b_source_3)
                matmul(self.l0c0, l0a, l0b, init=kc == 0 and ks == 0)
                l0b = self.l0b.next_write()
                l0b_source_4 = tile_slice(b, (128, 64), (1, ks))
                l0b = l0b[tuple(map(slice, l0b_source_4.shape))]
                mem_copy(l0b, l0b_source_4)
                matmul(self.l0c1, l0a, l0b, init=kc == 0 and ks == 0)


class _Core32Projection384(_Core32ProjectionOperations):
    """Logical M32/64/128 with fixed M128 on-chip capacities."""

    def __init__(
        self,
        rows=128,
        input_l2_cache_ctl=0,
        weight_l2_cache_ctl=0):
        self.rows = rows
        self.allow_tail = False
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self.a_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((128 * PROJECTION_KC,)), depth=2, data_format="nd"
        )
        self.a_l1_shape = (self.rows, PROJECTION_KC)
        self.b_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((3 * TILE, PROJECTION_KC)), depth=2)
        self.l0a = RingBuffer(
            MemLoc.L0A, dtypes.bfloat16, make_layout((128 * PROJECTION_KS,)), depth=2, data_format="nd"
        )
        self.l0a_shape = (self.rows, PROJECTION_KS)
        self.l0b = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((TILE, PROJECTION_KS)), depth=2)
        self.l0c0 = from_tensor(
            RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((128 * TILE,)), depth=1, data_format="nd").next_write(),
            layout=make_layout((self.rows, TILE)),
            data_format="nz",
        )
        self.l0c1 = from_tensor(
            RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((128 * TILE,)), depth=1, data_format="nd").next_write(),
            layout=make_layout((self.rows, TILE)),
            data_format="nz",
        )
        self.l0c2 = from_tensor(
            RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((128 * TILE,)), depth=1, data_format="nd").next_write(),
            layout=make_layout((self.rows, TILE)),
            data_format="nz",
        )
        self.projection_half0 = (
            RingBuffer(MemLoc.UB, dtypes.float32, make_layout(((128 // 2) * TILE,)), depth=1)
            .next_write()
            .view((self.rows // 2, TILE))
        )
        self.projection_half1 = (
            RingBuffer(MemLoc.UB, dtypes.float32, make_layout(((128 // 2) * TILE,)), depth=1)
            .next_write()
            .view((self.rows // 2, TILE))
        )
        self.projection_half2 = (
            RingBuffer(MemLoc.UB, dtypes.float32, make_layout(((128 // 2) * TILE,)), depth=1)
            .next_write()
            .view((self.rows // 2, TILE))
        )
        self.projection_bf16 = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((128 // 2 * TILE,))).view(
            self.rows // 2, TILE
        )
        self.projection_fp32: object


class _Core32Projection256(_Core32ProjectionOperations):
    """Logical M32/64/128/256 with fixed M256 capacities and masked tails."""

    def __init__(
        self,
        rows,
        allow_tail=False):
        self.rows = rows
        self.allow_tail = bool(allow_tail)
        self.input_l2_cache_ctl = 0
        self.weight_l2_cache_ctl = 4
        self.a_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((256 * 256,)), depth=2, data_format="nd")
        self.a_l1_shape = (rows, 256)
        self.b_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((256, 256)), depth=2)
        self.l0a = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((256 * 64,)), depth=2, data_format="nd")
        self.l0a_shape = (rows, 64)
        self.l0b = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((128, 64)), depth=2)
        self.l0c0 = from_tensor(
            RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((256 * 128,)), depth=1, data_format="nd").next_write(),
            layout=make_layout((rows, 128)),
            data_format="nz",
        )
        self.l0c1 = from_tensor(
            RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((256 * 128,)), depth=1, data_format="nd").next_write(),
            layout=make_layout((rows, 128)),
            data_format="nz",
        )
        self.half = RingBuffer(MemLoc.UB, dtypes.float32, make_layout(((256 // 2) * 128,)), depth=1)
        self.half_shape = (rows // 2, 128)
        self.projection_bf16 = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((256 // 2 * 128,))).view(rows // 2, 128)


    @jit
    def acquire_result0(self):
        self.projection_fp32 = self.half.next_write().view(self.half_shape)
        mem_copy(self.projection_fp32, self.l0c0.partition(dim=0))

    @jit
    def acquire_result1(self):
        self.projection_fp32 = self.half.next_write().view(self.half_shape)
        mem_copy(self.projection_fp32, self.l0c1.partition(dim=0))


class _ProjectionScheduleOperations(TPSchedule):
    """Shared constructor and Conv prefetches for both projection schedules."""

    def __init__(
        self,
        heads,
        rows,
        width,
        seq_len=8):
        config = Schedule(main_rows=rows, main_width=width, ragged_main=width == 256, split_fb=True, ragged_output=True)
        super().__init__(heads, rows, 32, 64, config, seq_len)
        self.heads = heads
        self.row_capacity = rows

    @jit
    def _prefetch_n384_panel(self, conv_stage: ConvSiluStage, selected_history, conv_state_gm: Tensor,
        conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, n_macro, batch_base,
        batches_per_subblock, panel):
        """Fetch one panel's Conv metadata while its projection is in flight."""
        logical_n = n_macro * 3 + panel
        if logical_n < 3 * self.num_heads:
            projection = logical_n // self.num_heads
            value_head = logical_n - projection * self.num_heads
            mem_copy(
                tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (panel, 0)),
                tile_slice(conv_weight_gm[projection, value_head, None, None], (CONV_KERNEL, TILE), (0, 0)))
            for local_batch in range(batches_per_subblock):
                batch_index = batch_base + local_batch
                cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                conv_accepted = dtypes.int64(conv_accepted_gm[batch_index])
                history_offset = conv_accepted - 1 if conv_accepted > 0 else 0
                if cache_index != 0:
                    state_view = conv_state_gm[cache_index, None, None]
                    mem_copy(
                        tile_slice(selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0)),
                        tile_slice(
                            state_view[
                                None,
                                history_offset: history_offset + CONV_KERNEL - 1,
                                None,],
                            (CONV_KERNEL - 1, TILE),
                            (0, logical_n)))

    @jit
    def _prefetch_n256_panel(self, conv_stage: ConvSiluStage, selected_history, conv_state_gm: Tensor,
        conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor, n_macro, batch_base,
        batches_per_subblock, panel):
        """Fetch one panel's Conv metadata while its projection is in flight."""
        logical_n = n_macro * 2 + panel
        if logical_n < 3 * self.num_heads:
            projection = logical_n // self.num_heads
            value_head = logical_n - projection * self.num_heads
            mem_copy(
                tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (panel, 0)),
                tile_slice(conv_weight_gm[projection, value_head, None, None], (CONV_KERNEL, TILE), (0, 0)))
            for local_batch in range(batches_per_subblock):
                batch_index = batch_base + local_batch
                if batch_index < conv_state_indices_gm.shape[0]:
                    cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                    conv_accepted = dtypes.int64(conv_accepted_gm[batch_index])
                    history_offset = conv_accepted - 1 if conv_accepted > 0 else 0
                    if cache_index != 0:
                        state_view = conv_state_gm[cache_index, None, None]
                        mem_copy(
                            tile_slice(selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0)),
                            tile_slice(
                                state_view[
                                    None,
                                    history_offset: history_offset + CONV_KERNEL - 1,
                                    None,],
                                (CONV_KERNEL - 1, TILE),
                                (0, logical_n)))


    @jit
    def _consume_n384_triplet(self, projection_stage: _Projection384Operations, conv_stage: ConvSiluStage,
        selected_history, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor,
        output_gate_workspace_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor,
        conv_accepted_gm: Tensor, conv_weight_gm: Tensor, m_group, n_macro, batch_base, batches_per_subblock,
        subblock_idx):
        history0 = selected_history[
            0 * (batches_per_subblock * (CONV_KERNEL - 1)): (0 + 1) * (batches_per_subblock * (CONV_KERNEL - 1)),
            0 * TILE: (0 + 1) * TILE,]
        history1 = selected_history[
            1 * (batches_per_subblock * (CONV_KERNEL - 1)): (1 + 1) * (batches_per_subblock * (CONV_KERNEL - 1)),
            0 * TILE: (0 + 1) * TILE,]
        history2 = selected_history[
            2 * (batches_per_subblock * (CONV_KERNEL - 1)): (2 + 1) * (batches_per_subblock * (CONV_KERNEL - 1)),
            0 * TILE: (0 + 1) * TILE,]
        weight0 = tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (0, 0))
        weight1 = tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (1, 0))
        weight2 = tile_slice(conv_stage.weight, (CONV_KERNEL, TILE), (2, 0))
        self._prefetch_n384_panel(conv_stage, history0, conv_state_gm, conv_state_indices_gm, conv_accepted_gm,
            conv_weight_gm, n_macro, batch_base, batches_per_subblock, 0)
        self._prefetch_n384_panel(conv_stage, history1, conv_state_gm, conv_state_indices_gm, conv_accepted_gm,
            conv_weight_gm, n_macro, batch_base, batches_per_subblock, 1)
        self._prefetch_n384_panel(conv_stage, history2, conv_state_gm, conv_state_indices_gm, conv_accepted_gm,
            conv_weight_gm, n_macro, batch_base, batches_per_subblock, 2)
        vec_sync_all()
        projection_stage.acquire_result0()
        self._consume_n384_panel(projection_stage, conv_stage, history0, weight0, q_workspace_gm, k_workspace_gm,
            v_workspace_gm, output_gate_workspace_gm, conv_state_gm, conv_state_indices_gm, m_group, n_macro,
            batch_base, batches_per_subblock, subblock_idx, 0)
        projection_stage.acquire_result1()
        self._consume_n384_panel(projection_stage, conv_stage, history1, weight1, q_workspace_gm, k_workspace_gm,
            v_workspace_gm, output_gate_workspace_gm, conv_state_gm, conv_state_indices_gm, m_group, n_macro,
            batch_base, batches_per_subblock, subblock_idx, 1)
        projection_stage.acquire_result2()
        self._consume_n384_panel(projection_stage, conv_stage, history2, weight2, q_workspace_gm, k_workspace_gm,
            v_workspace_gm, output_gate_workspace_gm, conv_state_gm, conv_state_indices_gm, m_group, n_macro,
            batch_base, batches_per_subblock, subblock_idx, 2)

    @jit
    def _consume_n384_panel(self, projection_stage: _Projection384Operations, conv_stage: ConvSiluStage,
        selected_history, weight_ub, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor,
        output_gate_workspace_gm: Tensor, conv_state_gm: Tensor, conv_state_indices_gm: Tensor, m_group, n_macro,
        batch_base, batches_per_subblock, subblock_idx, panel):
        """Consume one resident N128 accumulator while Cube holds the other two."""
        logical_n = n_macro * 3 + panel
        if logical_n < 3 * self.num_heads:
            projection = logical_n // self.num_heads
            value_head = logical_n - projection * self.num_heads
            for local_batch in range(batches_per_subblock):
                batch_index = batch_base + local_batch
                if batch_index < conv_state_indices_gm.shape[0]:
                    cache_index = dtypes.int64(conv_state_indices_gm[batch_index])
                    if cache_index == 0:
                        conv_stage.zero_sequence(local_batch)
                    else:
                        history_view = tile_slice(selected_history, (CONV_KERNEL - 1, TILE), (local_batch, 0))
                        conv_stage.install_history(history_view)
                        state_view = conv_state_gm[cache_index, None, None]
                        mem_copy(
                            tile_slice(state_view[None, 0:2, None], (2, TILE), (0, logical_n)),
                            tile_slice(history_view[1:3, None], (2, TILE), (0, 0)))
                        conv_stage.convolve_sequence(local_batch, projection_stage.projection_fp32, weight_ub)
                        vec_sync_notify(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                        vec_sync_wait(PIPE.V, PIPE.MTE3, CONV_RAW_V_TO_MTE3_EVENT)
                        mem_copy(
                            tile_slice(
                                state_view[None, 2: 2 + self.seq_len, None], (self.seq_len, TILE), (0, logical_n)),
                            tile_slice(conv_stage.raw_bf16, (self.seq_len, TILE), (local_batch, 0)))
            vec_sync_all()
            if projection == 0:
                projection_stage.publish(q_workspace_gm, m_group, value_head, subblock_idx, conv_stage.output_bf16)
            elif projection == 1:
                projection_stage.publish(k_workspace_gm, m_group, value_head, subblock_idx, conv_stage.output_bf16)
            else:
                projection_stage.publish(v_workspace_gm, m_group, value_head, subblock_idx, conv_stage.output_bf16)
        else:
            gate_head = logical_n - 3 * self.num_heads
            projection_stage.cast_result()
            vec_sync_all()
            projection_stage.publish(
                output_gate_workspace_gm, m_group, gate_head, subblock_idx, projection_stage.projection_bf16)
        vec_sync_all()


class _Core32ProjectionSchedule(_ProjectionScheduleOperations):

    @jit
    def main(self, q, k, v, gate, x, wqkv, wz, conv, conv_indices, conv_accepted, wc, n, logical_rows, enabled=True):
        # Keep the selected main stage open through the shared auxiliary phase.
        # A surrounding width branch forces an early cross-core channel drain.
        self.enabled = enabled
        self.main_rows = logical_rows
        self.num_heads = self.heads
        self.frontend_main(q, k, v, gate, x, wqkv, wz, conv, conv_indices, conv_accepted, wc)

    @jit
    def frontend_main(self, q, k, v, gate, x, wqkv, wz, conv, conv_indices, conv_accepted, wc):
        groups = (
            ceil_div(x.shape[0], self.main_rows)
            if const_expr(self.config.ragged_main)
            else x.shape[0] // self.main_rows)
        subblock = get_subblock_id()
        if const_expr(self.config.main_width == 256):
            task_count = groups * (2 * self.num_heads)
            if not self.enabled:
                task_count = 0
            batches = self.main_rows // (2 * self.seq_len)
            for task in range(get_block_idx(), task_count, get_block_num()):
                macro = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = _Core32Projection256(self.main_rows, self.config.ragged_main)
                projection.weight_l2_cache_ctl = self.main_policy
                convolution = ConvSiluStage(self.seq_len, self.main_rows // 2, self.row_capacity // 2)
                history = Buffer(
                    MemLoc.UB,
                    dtypes.bfloat16,
                    make_layout((3 * (self.row_capacity // (2 * self.seq_len)) * 3 * TILE,)),
                ).view(2 * batches * 3, 128)
                batch_base = group * (self.main_rows // self.seq_len) + subblock * batches
                if macro < 3 * self.num_heads // 2:
                    projection.matmul_hidden2(x, wqkv, group, macro)
                else:
                    projection.matmul_hidden2(x, wz, group, macro - 3 * self.num_heads // 2)
                h0 = history[0 * (batches * 3): (0 + 1) * (batches * 3), 0 * 128: (0 + 1) * 128]
                h1 = history[1 * (batches * 3): (1 + 1) * (batches * 3), 0 * 128: (0 + 1) * 128]
                self._prefetch_n256_panel(
                    convolution, h0, conv, conv_indices, conv_accepted, wc, macro, batch_base, batches, 0)
                self._prefetch_n256_panel(
                    convolution, h1, conv, conv_indices, conv_accepted, wc, macro, batch_base, batches, 1)
                vec_sync_all()
                projection.acquire_result0()
                self._consume_n384_panel(projection, convolution, h0, tile_slice(convolution.weight, (4, 128), (0, 0)),
                    q, k, v, gate, conv, conv_indices, group, 0, batch_base, batches, subblock, macro * 2)
                projection.acquire_result1()
                self._consume_n384_panel(projection, convolution, h1, tile_slice(convolution.weight, (4, 128), (1, 0)),
                    q, k, v, gate, conv, conv_indices, group, 0, batch_base, batches, subblock, macro * 2 + 1)
        elif const_expr(self.config.main_width == 384):
            task_count = groups * (4 * self.num_heads // 3)
            if not self.enabled:
                task_count = 0
            for task in range(get_block_idx(), task_count, get_block_num()):
                macro = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = _Core32Projection384(self.main_rows, 0, self.config.main_weight_l2_cache_ctl)
                projection.weight_l2_cache_ctl = self.main_policy
                convolution = ConvSiluStage(self.seq_len, self.main_rows // 2, self.row_capacity // 2)
                batches = self.main_rows // (2 * self.seq_len)
                history = Buffer(
                    MemLoc.UB,
                    dtypes.bfloat16,
                    make_layout((3 * (self.row_capacity // (2 * self.seq_len)) * 3 * TILE,)),
                ).view(3 * batches * 3, TILE)
                if macro < self.num_heads:
                    projection.matmul_hidden3(x, wqkv, group, macro, 56)
                else:
                    projection.matmul_hidden3(x, wz, group, macro - self.num_heads, 56)
                self._consume_n384_triplet(projection, convolution, history, q, k, v, gate, conv, conv_indices,
                    conv_accepted, wc, group, macro, group * (self.main_rows // self.seq_len) + subblock * batches, batches,
                    subblock)
        else:
            for task in range(get_block_idx(), groups * 4 * self.num_heads, get_block_num()):
                head = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = ProjectionStage(
                    self.main_rows, 0, self.config.main_weight_l2_cache_ctl, row_capacity=self.main_rows)
                projection.weight_l2_cache_ctl = self.main_policy
                convolution = ConvSiluStage(self.seq_len, self.main_rows // 2, self.row_capacity // 2)
                self._run_qkvg_task(
                    projection,
                    convolution,
                    tile_slice(x, make_tiler((self.main_rows, HIDDEN_SIZE), alignment=(16, 16)), (group, 0)),
                    tile_slice(q, make_tiler((self.main_rows, self.num_heads * TILE), alignment=(16, 16)), (group, 0)),
                    tile_slice(k, make_tiler((self.main_rows, self.num_heads * TILE), alignment=(16, 16)), (group, 0)),
                    tile_slice(v, make_tiler((self.main_rows, self.num_heads * TILE), alignment=(16, 16)), (group, 0)),
                    tile_slice(
                        gate, make_tiler((self.main_rows, self.num_heads * TILE), alignment=(16, 16)), (group, 0)),
                    wqkv,
                    wz,
                    conv,
                    conv_indices,
                    conv_accepted,
                    wc,
                    0 if head < 3 * self.num_heads else 1,
                    head if head < 3 * self.num_heads else head - 3 * self.num_heads,
                    group * (self.main_rows // self.seq_len),
                    self.main_rows // self.seq_len,
                    subblock,
                    56)


class _HeadOutputStage:
    """Retain output partial sums for up to four column tiles per AIC."""

    def __init__(
        self,
        rows,
        heads):
        self.rows = rows
        self.heads = heads
        self.a_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((rows, TILE)), depth=2)
        self.a_l1_shape = (rows, TILE)
        self.b_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((256, TILE)), depth=2)
        self.l0a = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((rows, OPROJ_KS)), depth=2)
        self.l0a_shape = (rows, OPROJ_KS)
        self.l0b = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((256, OPROJ_KS)), depth=2)
        self.c0 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((rows, 256)), depth=1).next_write()
        self.c1 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((rows, 256)), depth=1).next_write()
        self.c2 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((rows, 256)), depth=1).next_write()
        self.c3 = RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((rows, 256)), depth=1).next_write()

    @jit
    def _accumulate_tile(self, tensors, accumulator, column, head_range):
        out, gated, weight = tensors
        first_head, last_head = head_range
        if column < HIDDEN_SIZE // 256:
            for head in range(first_head, last_head):
                a = from_tensor(self.a_l1.next_write(), layout=make_layout(self.a_l1_shape), data_format="nz")
                b = self.b_l1.next_write()
                mem_copy(a, tile_slice(gated, (self.rows, TILE), (0, head)))
                mem_copy(b, tile_slice(weight, (256, TILE), (column, head)))
                for ks in range(TILE // OPROJ_KS):
                    la = from_tensor(self.l0a.next_write(), layout=make_layout(self.l0a_shape), data_format="nz")
                    lb = self.l0b.next_write()
                    mem_copy(la, tile_slice(a, (self.rows, OPROJ_KS), (0, ks)))
                    mem_copy(lb, tile_slice(b, (256, OPROJ_KS), (0, ks)))
                    matmul(accumulator, la, lb, init=head == 0 and ks == 0)
            if last_head == self.heads:
                mem_copy(tile_slice(out, (self.rows, 256), (0, column)), accumulator)

    @jit
    def accumulate(self, out, gated, weight, first_head, last_head):
        tensors = (out, gated, weight)
        head_range = (first_head, last_head)
        column = get_block_idx()
        stride = get_block_num()
        self._accumulate_tile(tensors, self.c0, column, head_range)
        self._accumulate_tile(tensors, self.c1, column + stride, head_range)
        self._accumulate_tile(tensors, self.c2, column + 2 * stride, head_range)
        self._accumulate_tile(tensors, self.c3, column + 3 * stride, head_range)


class _HeadPanelBackend:
    """Overlap small-batch NB recurrence with output K-panel accumulation."""

    def __init__(
        self,
        heads,
        store_policy=4,
        seq_len=8):
        self.heads = heads
        # mb=1 panels cover model_batch rows: b = 96 // heads, rows = b * S.
        self.rows = (96 // heads) * seq_len
        self.seq_len = seq_len
        self.config = Schedule(state_store_l2_cache_ctl=store_policy)

    @jit

    def backend(
        self,
        out,
        q,
        k,
        v,
        decay,
        gate,
        beta,
        gamma,
        wo,
        alog,
        bias,
        initial,
        final,
        indices,
        accepted,
        scale,
        lower,
        eps,
    ):
        batch = accepted.shape[0]
        stride = 2 * get_block_num()
        total = batch * self.heads
        recurrent = RecurrentStage(128, self.heads, self.config)
        output_gate = OutputGateStage()
        output = _HeadOutputStage(self.rows, self.heads)
        recurrent.load_gate_params(alog, bias)
        output_gate.load_gamma(gamma)
        first = 2 * get_block_idx() + get_subblock_id()
        for slot in range(ceil_div(total, stride)):
            nb_item = slot * stride + first
            batch_index = nb_item % batch
            head = nb_item // batch
            if nb_item < total:
                run_recurrent_wave(recurrent, output_gate, q, k, v, decay, gate, beta, initial, final,
                    indices, accepted, nb_item, nb_item + 1, batch, self.seq_len, self.heads, 128, scale, lower, eps,
                    defer_final_snapshot=True, nb_group_batch=batch)
            ready = (slot + 1) * stride
            if ready > total:
                ready = total
            publish_vector_grid_to_cube(3, 4, ack_flag=5)
            if nb_item < total:
                index = dtypes.int64(indices[batch_index * self.seq_len + self.seq_len - 1])
                recurrent.store_state(tile_slice(final[index, head, None, None], (128, 128), (0, 0)))
            output.accumulate(out, q, wo, slot * stride // batch, ready // batch)
            # Keep the Cube accumulator alive across head-group publications.
        onchip_rewind(reset_sync_id=True)


class _PhaseSchedule(TPSchedule):
    """Keep measured output geometry while sharing runtime cache controls."""

    @jit
    def _configure_recurrent(self, _recurrent_stage):
        _recurrent_stage.store_policy = self.store_policy
        _recurrent_stage.load_policy = self.load_policy


class _TP16N384Schedule(_GridSchedule):
    @jit
    def execute(self, out_gm: Tensor, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor,
        decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, beta_workspace_gm: Tensor,
        fa_workspace_gm: Tensor, norm_exchange_gm: Tensor, hidden_gm: Tensor, qkv_weight_gm: Tensor,
        fa_weight_gm: Tensor, fb_weight_gm: Tensor, beta_weight_gm: Tensor, output_gate_weight_gm: Tensor,
        output_norm_weight_gm: Tensor, o_proj_weight_gm: Tensor, a_log_gm: Tensor, dt_bias_gm: Tensor,
        initial_state_gm: Tensor, final_state_gm: Tensor, state_indices_gm: Tensor, accepted_gm: Tensor,
        conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor,
        scale_value: float, lower_bound: float, rms_norm_eps: float):
        self.batch_groups = accepted_gm.shape[0] // BATCH_TILE
        self.seq_len = 8
        self.row_count = 128
        self.projection_row_block = 64
        self.recurrent_wave_rows = 64
        self._frontend_adaptive_n384(q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm,
            output_gate_workspace_gm, hidden_gm, qkv_weight_gm, fa_weight_gm, fb_weight_gm, output_gate_weight_gm,
            conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm)
        cube_sync_all()
        onchip_rewind(reset_sync_id=True)
        self._frontend_adaptive_auxiliary(
            decay_workspace_gm, beta_workspace_gm, hidden_gm, fa_weight_gm, fb_weight_gm, beta_weight_gm)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        self._run_backend_stream(out_gm, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm,
            output_gate_workspace_gm, beta_workspace_gm, fa_workspace_gm, norm_exchange_gm, hidden_gm, qkv_weight_gm,
            fa_weight_gm, fb_weight_gm, beta_weight_gm, output_gate_weight_gm, output_norm_weight_gm, o_proj_weight_gm,
            a_log_gm, dt_bias_gm, initial_state_gm, final_state_gm, state_indices_gm, accepted_gm, conv_state_gm,
            conv_state_indices_gm, conv_accepted_gm, conv_weight_gm, scale_value, lower_bound, rms_norm_eps)


class _Runtime32Logic:
    def __init__(self):
        self.compact = _GridSchedule(32, HIDDEN_SIZE, 6)
        self.task = _TP16N384Schedule(32, HIDDEN_SIZE, 6)
        self.task.projection_weight_l2_cache_ctl = 0
        config = Schedule(main_rows=64, main_width=384, auxiliary_rows=64, publish_rows=64, main_weight_l2_cache_ctl=0,
            state_store_l2_cache_ctl=0, fa_width=32)
        self.short = TPSchedule(6, 64, 64, 64, config)

    @jit
    def execute(self, out_gm: Tensor, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor,
        decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, beta_workspace_gm: Tensor,
        fa_workspace_gm: Tensor, norm_exchange_gm: Tensor, hidden_gm: Tensor, qkv_weight_gm: Tensor,
        fa_weight_gm: Tensor, fb_weight_gm: Tensor, beta_weight_gm: Tensor, output_gate_weight_gm: Tensor,
        output_norm_weight_gm: Tensor, o_proj_weight_gm: Tensor, a_log_gm: Tensor, dt_bias_gm: Tensor,
        initial_state_gm: Tensor, final_state_gm: Tensor, state_indices_gm: Tensor, accepted_gm: Tensor,
        conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor,
        scale_value: float, lower_bound: float, rms_norm_eps: float):
        if accepted_gm.shape[0] == 16:
            self.compact.execute(out_gm[0:128, None], q_workspace_gm[0:128, None], k_workspace_gm[0:128, None],
                v_workspace_gm[0:128, None], decay_workspace_gm[0:128, None], output_gate_workspace_gm[0:128, None],
                beta_workspace_gm[0:128, None], fa_workspace_gm[0:128, None], norm_exchange_gm, hidden_gm[0:128, None],
                qkv_weight_gm, fa_weight_gm, fb_weight_gm, beta_weight_gm, output_gate_weight_gm,
                output_norm_weight_gm, o_proj_weight_gm, a_log_gm, dt_bias_gm, initial_state_gm, final_state_gm,
                state_indices_gm[0:128,], accepted_gm[0:16,], conv_state_gm, conv_state_indices_gm[0:16,],
                conv_accepted_gm[0:16,], conv_weight_gm, scale_value, lower_bound, rms_norm_eps)
        elif accepted_gm.shape[0] == 32:
            self._short(out_gm[0:256, None], q_workspace_gm[0:256, None], k_workspace_gm[0:256, None],
                v_workspace_gm[0:256, None], decay_workspace_gm[0:256, None], output_gate_workspace_gm[0:256, None],
                beta_workspace_gm[0:256, None], fa_workspace_gm[0:256, None], norm_exchange_gm, hidden_gm[0:256, None],
                qkv_weight_gm, fa_weight_gm, fb_weight_gm, beta_weight_gm, output_gate_weight_gm,
                output_norm_weight_gm, o_proj_weight_gm, a_log_gm, dt_bias_gm, initial_state_gm, final_state_gm,
                state_indices_gm[0:256,], accepted_gm[0:32,], conv_state_gm, conv_state_indices_gm[0:32,],
                conv_accepted_gm[0:32,], conv_weight_gm, scale_value, lower_bound, rms_norm_eps)
        else:
            policy = dtypes.int32(0)
            if accepted_gm.shape[0] >= 112:
                policy = dtypes.int32(4)
            self.task.state_store_l2_cache_ctl = policy
            self.task.execute(out_gm, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm,
                output_gate_workspace_gm, beta_workspace_gm, fa_workspace_gm, norm_exchange_gm, hidden_gm,
                qkv_weight_gm, fa_weight_gm, fb_weight_gm, beta_weight_gm, output_gate_weight_gm,
                output_norm_weight_gm, o_proj_weight_gm, a_log_gm, dt_bias_gm, initial_state_gm, final_state_gm,
                state_indices_gm, accepted_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm, conv_weight_gm,
                scale_value, lower_bound, rms_norm_eps)

    @jit
    def _short(self, out_gm: Tensor, q_workspace_gm: Tensor, k_workspace_gm: Tensor, v_workspace_gm: Tensor,
        decay_workspace_gm: Tensor, output_gate_workspace_gm: Tensor, beta_workspace_gm: Tensor,
        fa_workspace_gm: Tensor, norm_exchange_gm: Tensor, hidden_gm: Tensor, qkv_weight_gm: Tensor,
        fa_weight_gm: Tensor, fb_weight_gm: Tensor, beta_weight_gm: Tensor, output_gate_weight_gm: Tensor,
        output_norm_weight_gm: Tensor, o_proj_weight_gm: Tensor, a_log_gm: Tensor, dt_bias_gm: Tensor,
        initial_state_gm: Tensor, final_state_gm: Tensor, state_indices_gm: Tensor, accepted_gm: Tensor,
        conv_state_gm: Tensor, conv_state_indices_gm: Tensor, conv_accepted_gm: Tensor, conv_weight_gm: Tensor,
        scale_value: float, lower_bound: float, rms_norm_eps: float):
        self.short.frontend_main(q_workspace_gm, k_workspace_gm, v_workspace_gm, output_gate_workspace_gm, hidden_gm,
            qkv_weight_gm, output_gate_weight_gm, conv_state_gm, conv_state_indices_gm, conv_accepted_gm,
            conv_weight_gm)
        cube_sync_all()
        onchip_rewind(reset_sync_id=True)
        self.short.frontend_auxiliary(decay_workspace_gm, beta_workspace_gm, fa_workspace_gm, hidden_gm, fa_weight_gm,
            fb_weight_gm, beta_weight_gm)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        self.short.frontend_fb(decay_workspace_gm, fa_workspace_gm, fb_weight_gm)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        self.short.backend(out_gm, q_workspace_gm, k_workspace_gm, v_workspace_gm, decay_workspace_gm,
            output_gate_workspace_gm, beta_workspace_gm, output_norm_weight_gm, o_proj_weight_gm, a_log_gm, dt_bias_gm,
            initial_state_gm, final_state_gm, state_indices_gm, accepted_gm, scale_value, lower_bound, rms_norm_eps)


class _TP12Logic:
    def __init__(self):
        self.head_backend = _HeadPanelBackend(12, store_policy=0)
        self.main384 = _Core32ProjectionSchedule(12, 128, 384)
        self.main256 = _Core32ProjectionSchedule(12, 256, 256)
        self.aux0 = TPSchedule(12, 128, 32, 64, Schedule(fa_width=32))
        self.aux1 = TPSchedule(12, 128, 64, 64, Schedule(fa_width=128))
        self.back0 = _PhaseSchedule(
            12, 128, 64, 64, Schedule(publish_rows=64, ragged_output=False))
        self.back1 = _PhaseSchedule(
            12, 128, 64, 256, Schedule(publish_rows=256, ragged_output=True))
        self.back2 = _PhaseSchedule(
            12, 128, 64, 256, Schedule(publish_rows=256, ragged_output=True))
        self.back3 = _PhaseSchedule(
            12, 128, 64, 64, Schedule(publish_rows=64, ragged_output=False))

    @jit
    def execute(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias,
        initial, final, indices, accepted, conv, conv_indices, conv_accepted, wc, scale, lower, eps):
        mb = accepted.shape[0] // 8
        main_policy = dtypes.int32(4)
        if mb > 4:
            main_policy = dtypes.int32(0)
        store_policy = dtypes.int32(0)
        if mb >= 4:
            store_policy = dtypes.int32(4)
        load_policy = dtypes.int32(2)
        if mb >= 16:
            load_policy = dtypes.int32(4)
        main_rows = 256
        if mb == 1:
            main_rows = 64
        elif mb == 2:
            main_rows = 128
        use384 = mb <= 2
        # Aligned M128/N384 tiles fill complete projection waves.
        if mb >= 8 and out.shape[0] % 128 == 0:
            main_rows = 128
            use384 = True
        self.main256.main_policy = main_policy
        self.main256.main(q, k, v, gate, x, wqkv, wz, conv, conv_indices, conv_accepted, wc, 12, main_rows, not use384)
        self.main384.main_policy = main_policy
        self.main384.main(q, k, v, gate, x, wqkv, wz, conv, conv_indices, conv_accepted, wc, 12, main_rows, use384)
        # Close paired projection credits before the auxiliary phase reuses their IDs.
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        if mb == 1:
            self.aux0.frontend_auxiliary(decay, beta, fa, x, wa, wb, wbeta)
        else:
            self.aux1.frontend_auxiliary(decay, beta, fa, x, wa, wb, wbeta)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        if mb == 1:
            self.aux0.frontend_fb(decay, fa, wb)
        else:
            self.aux1.frontend_fb(decay, fa, wb)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        if mb == 1:
            self.head_backend.backend(out, q, k, v, decay, gate, beta, gamma, wo, alog, bias, initial,
                final, indices, accepted, scale, lower, eps)
        elif mb == 2 or mb == 5:
            self.back0.store_policy = store_policy
            self.back0.load_policy = load_policy
            self.back0.backend(out, q, k, v, decay, gate, beta, gamma, wo, alog, bias, initial, final, indices,
                accepted, scale, lower, eps)
        # The preceding branch handles 1, 2 and 5; this leaves 3, 4, 6 and 7.
        elif mb < 8:
            self.back1.store_policy = store_policy
            self.back1.load_policy = load_policy
            self.back1.backend(out, q, k, v, decay, gate, beta, gamma, wo, alog, bias, initial, final, indices,
                accepted, scale, lower, eps)
        elif mb == 8:
            self.back2.store_policy = store_policy
            self.back2.load_policy = load_policy
            self.back2.backend(out, q, k, v, decay, gate, beta, gamma, wo, alog, bias, initial, final, indices,
                accepted, scale, lower, eps)
        else:
            self.back3.store_policy = store_policy
            self.back3.load_policy = load_policy
            self.back3.backend(out, q, k, v, decay, gate, beta, gamma, wo, alog, bias, initial, final, indices,
                accepted, scale, lower, eps)


class _TP24Logic:
    def __init__(self):
        self.head_backend = _HeadPanelBackend(24, store_policy=0)
        self.main384 = _Core32ProjectionSchedule(24, 128, 384)
        self.main256 = _Core32ProjectionSchedule(24, 256, 256)
        self.aux0 = TPSchedule(24, 128, 32, 64, Schedule(fa_width=64))
        self.aux1 = TPSchedule(24, 128, 32, 64, Schedule(fa_width=128))
        self.back0 = _PhaseSchedule(
            24, 128, 64, 32, Schedule(publish_rows=32, ragged_output=False))
        self.back1 = _PhaseSchedule(
            24, 128, 64, 64, Schedule(publish_rows=64, ragged_output=False))
        self.back2 = _PhaseSchedule(
            24, 128, 64, 128, Schedule(publish_rows=128, ragged_output=True))
        self.back2.output_tile_width = 224
        self.back3 = _PhaseSchedule(
            24, 128, 64, 256, Schedule(publish_rows=256, ragged_output=True))

    @jit
    def execute(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias,
        initial, final, indices, accepted, conv, conv_indices, conv_accepted, wc, scale, lower, eps):
        mb = accepted.shape[0] // 4
        main_policy = dtypes.int32(4)
        if mb > 8:
            main_policy = dtypes.int32(0)
        store_policy = dtypes.int32(0)
        if mb >= 4:
            store_policy = dtypes.int32(4)
        load_policy = dtypes.int32(2)
        main_rows = 256
        if mb == 1:
            main_rows = 32
        elif mb == 2:
            main_rows = 64
        elif mb == 3 or mb == 4:
            main_rows = 128
        use384 = mb == 1 or mb == 2 or mb == 4
        # Aligned M128/N384 tiles fill complete projection waves.
        if mb >= 8 and out.shape[0] % 128 == 0:
            main_rows = 128
            use384 = True
        self.main256.main_policy = main_policy
        self.main256.main(q, k, v, gate, x, wqkv, wz, conv, conv_indices, conv_accepted, wc, 24, main_rows, not use384)
        self.main384.main_policy = main_policy
        self.main384.main(q, k, v, gate, x, wqkv, wz, conv, conv_indices, conv_accepted, wc, 24, main_rows, use384)
        # Close paired projection credits before the auxiliary phase reuses their IDs.
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        if mb == 1:
            self.aux0.frontend_auxiliary(decay, beta, fa, x, wa, wb, wbeta)
        else:
            self.aux1.frontend_auxiliary(decay, beta, fa, x, wa, wb, wbeta)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        self.aux0.frontend_fb(decay, fa, wb)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        if mb == 1:
            self.head_backend.backend(out, q, k, v, decay, gate, beta, gamma, wo, alog, bias, initial,
                final, indices, accepted, scale, lower, eps)
        elif mb == 2 or mb == 4:
            self.back1.store_policy = store_policy
            self.back1.load_policy = load_policy
            self.back1.backend(out, q, k, v, decay, gate, beta, gamma, wo, alog, bias, initial, final, indices,
                accepted, scale, lower, eps)
        elif mb == 3 or mb >= 16:
            self.back2.store_policy = store_policy
            self.back2.load_policy = load_policy
            self.back2.backend(out, q, k, v, decay, gate, beta, gamma, wo, alog, bias, initial, final, indices,
                accepted, scale, lower, eps)
        else:
            self.back3.store_policy = store_policy
            self.back3.load_policy = load_policy
            self.back3.backend(out, q, k, v, decay, gate, beta, gamma, wo, alog, bias, initial, final, indices,
                accepted, scale, lower, eps)


VALID_CORES = (8, 16, 24, 28, 32)
MAIN_TEMPLATES = (
    (32, 384),
    (64, 384),
    (128, 384),
    (32, 256),
    (128, 256),
    (256, 256),
    (64, 256),)

# S=6 main tiles must be multiples of 2*S (subblock batch split) and 16-aligned
# (Cube M fractals); N384 caps M at 128 rows (fixed a_l1). Ragged N256 masks the
# final row tile, so small rows fall back to it.
_MAIN_TEMPLATES_S6 = (
    (48, 384),
    (96, 384),
    (48, 256),
    (96, 256),
    (192, 256),)


def _main_templates(seq_len):
    """Row templates whose M is a multiple of 2*S and 16-aligned."""
    return _MAIN_TEMPLATES_S6 if seq_len == 6 else MAIN_TEMPLATES


class _MainGeometry(NamedTuple):
    cost: int
    jobs: int
    rounds: int
    input_bytes: int
    weight_bytes: int
    padded_rows: int


def main_geometry(rows, heads, cores, tile_m, tile_n):
    """Balance each core's row work and repeated projection setup.

    Charge one head-width of setup per wave. N384 requires complete row tiles;
    N256 masks the final row tile. Byte counts are logical traffic estimates.
    """
    groups = (rows + tile_m - 1) // tile_m
    jobs = groups * (4 * heads * 128 // tile_n)
    rounds = (jobs + cores - 1) // cores
    a_bytes = jobs * tile_m * 7168 * 2
    w_bytes = groups * 4 * heads * 128 * 7168 * 2
    cost = rounds * (tile_m + 128)
    if tile_n == 384 and rows % tile_m:
        cost = 1 << 60
    return _MainGeometry(cost, jobs, rounds, a_bytes, w_bytes, groups * tile_m)


def select_main(rows, heads, cores, templates=MAIN_TEMPLATES):
    if heads not in (6, 12, 24) or cores not in VALID_CORES:
        raise ValueError("unsupported heads or AIC quota")
    return min(range(len(templates)), key=lambda i: main_geometry(rows, heads, cores, *templates[i]).cost)


def _tile_rows(rows, tile_rows, ragged):
    return min(tile_rows, 1 << (rows - 1).bit_length()) if ragged else math.gcd(rows, tile_rows)


def _core32_geometry(model_batch, heads, rows, seq_len=8):
    if heads == 6:
        return dict(main_m=64 if model_batch == 2 else 128, main_n=128 if model_batch == 1 else 384,
            auxiliary_rows=64 if model_batch == 2 else 128, publish_rows=64)
    config = default_schedule(heads, model_batch, seq_len)
    aligned = model_batch >= 8 and rows % 128 == 0
    return dict(main_m=128 if aligned else _tile_rows(rows, config.main_rows, config.ragged_main),
        main_n=384 if aligned else config.main_width,
        auxiliary_rows=math.gcd(rows, config.auxiliary_rows or (96 // heads) * seq_len),
        publish_rows=_tile_rows(rows, config.publish_rows, config.ragged_output))


def _core32_plan(model_batch, tp, seq_len=8):
    rows = model_batch * tp * seq_len
    heads = 96 // tp
    geometry = _core32_geometry(model_batch, heads, rows, seq_len)
    lanes = 48 if heads == 6 and model_batch == 1 else 64
    return dict(model_batch=model_batch, tp=tp, cores=32, rows=rows, heads=heads, main_id=-1, **geometry,
        main_geometry=main_geometry(rows, heads, 32, geometry["main_m"], geometry["main_n"]),
        kda_waves=(96 * model_batch + lanes - 1) // lanes, vector_lanes=lanes, output_width=256,
        output="nb_head_panels" if model_batch == 1 and heads != 6 else (
            "weight256_r64" if heads == 6 else "measured32_stream"),
        mode="specialized32_compact" if heads == 6 and model_batch == 1 else "specialized32")


def _output_policy(rows, heads, cores):
    if heads != 6 and rows * heads == 768:
        return "nb_head_panels"
    if rows in (32, 64):
        return "short32" if rows == 32 else "short64"
    if heads == 6:
        return "weight256_r64" if cores >= 28 else "input128_r256"
    return "input128_r128" if heads == 12 else "stream256_r128"


def plan(model_batch, tp, cores, seq_len=8, external_output_gate=False):
    if tp not in (4, 8, 16) or not 1 <= model_batch <= 32 or cores not in VALID_CORES:
        raise ValueError("requires TP4/8/16, model batch1..32, AIC8/16/24/28/32")
    if seq_len not in (4, 6, 8):
        raise ValueError("requires S in (4,6,8)")
    # S != 8 keeps the generic multi-core path even at 32 cores; the
    # specialized fast32 task pools are only compiled for S=8 contracts.
    if cores == 32 and seq_len == 8 and not external_output_gate:
        return _core32_plan(model_batch, tp)
    rows = model_batch * tp * seq_len
    heads = 96 // tp
    templates = _main_templates(seq_len)
    i = select_main(rows, heads, cores, templates)
    m, n = templates[i]
    return dict(model_batch=model_batch, tp=tp, cores=cores, rows=rows, heads=heads, main_id=i, main_m=m, main_n=n,
        main_geometry=main_geometry(rows, heads, cores, m, n),
        kda_waves=(96 * model_batch + 2 * cores - 1) // (2 * cores),
        auxiliary_rows=math.gcd(rows, 128), output=_output_policy(rows, heads, cores),
        weight_policy=0 if rows > m else 4)


class DynamicRecurrentStage(RecurrentStage):
    def __init__(self):
        super().__init__(128, 24, Schedule())

    @jit
    def load_gate_params(self, a_log_gm, dt_bias_gm):
        n = a_log_gm.shape[0]
        mem_copy(self.a_log[0:n,], a_log_gm)
        mem_copy(self.dt_bias[0:n, None], dt_bias_gm)


class DynamicBetaStage(BetaProjectionStage):
    @jit
    def matmul_hidden(self, hidden_gm, weight_gm, output_tile, k_tiles):
        accumulator = from_tensor(self.l0c.next_write(), layout=make_layout(self.l0c_shape), data_format="nz")
        beta_l1 = Buffer(
            MemLoc.L1,
            weight_gm.dtype,
            weight_gm.layout,
            physical_layout=weight_gm.physical_layout,
        )
        mem_copy(beta_l1, weight_gm, options=copy_options(l2_cache_ctl=self.weight_l2_cache_ctl))
        for kc_idx in range(k_tiles):
            a = from_tensor(self.a_l1.next_write(), layout=make_layout(self.a_l1_shape), data_format="nz")
            mem_copy(
                a,
                tile_slice(hidden_gm, (self.row_capacity, 128), (0, kc_idx)),
                options=copy_options(l2_cache_ctl=self.input_l2_cache_ctl),
            )
            for ks_idx in range(2):
                l0a = from_tensor(self.l0a.next_write(), layout=make_layout(self.l0a_shape), data_format="nz")
                l0b = self.l0b.next_write()
                mem_copy(l0a, tile_slice(a, (self.row_capacity, 64), (0, ks_idx)))
                mem_copy(l0b, tile_slice(beta_l1, (self.tile_width, 64), (0, kc_idx * 2 + ks_idx)))
                matmul(accumulator, l0a, l0b, init=kc_idx == 0 and ks_idx == 0)


@jit
def _copy_weight_with_policy(dst, src, policy):
    if policy == 0:
        mem_copy(dst, src, options=copy_options(l2_cache_ctl=0))
    else:
        mem_copy(dst, src, options=copy_options(l2_cache_ctl=4))


class _DynamicProjectionOperations(_Core32ProjectionOperations):
    """Use the shared projections with runtime-selected weight cache policy."""

    @jit
    def _copy_projection_weight(self, dst, src):
        _copy_weight_with_policy(dst, src, self.weight_l2_cache_ctl)


class N384ProjectionStage(_DynamicProjectionOperations):
    def __init__(
        self,
        rows=128,
        input_l2_cache_ctl=0,
        weight_l2_cache_ctl=0):
        self.rows = rows
        self.allow_tail = False
        self.input_l2_cache_ctl = int(input_l2_cache_ctl)
        self.weight_l2_cache_ctl = int(weight_l2_cache_ctl)
        self.a_l1 = RingBuffer(
            MemLoc.L1, dtypes.bfloat16, make_layout((128 * PROJECTION_KC,)), depth=2, data_format="nd"
        )
        self.a_l1_shape = (self.rows, PROJECTION_KC)
        self.b_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((3 * TILE, PROJECTION_KC)), depth=2)
        self.l0a = RingBuffer(
            MemLoc.L0A, dtypes.bfloat16, make_layout((128 * PROJECTION_KS,)), depth=2, data_format="nd"
        )
        self.l0a_shape = (self.rows, PROJECTION_KS)
        self.l0b = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((TILE, PROJECTION_KS)), depth=2)
        self.l0c0 = from_tensor(
            RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((128 * TILE,)), depth=1, data_format="nd").next_write(),
            layout=make_layout((self.rows, TILE)),
            data_format="nz",
        )
        self.l0c1 = from_tensor(
            RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((128 * TILE,)), depth=1, data_format="nd").next_write(),
            layout=make_layout((self.rows, TILE)),
            data_format="nz",
        )
        self.l0c2 = from_tensor(
            RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((128 * TILE,)), depth=1, data_format="nd").next_write(),
            layout=make_layout((self.rows, TILE)),
            data_format="nz",
        )
        self.projection_half0 = (
            RingBuffer(MemLoc.UB, dtypes.float32, make_layout(((128 // 2) * TILE,)), depth=1)
            .next_write()
            .view((self.rows // 2, TILE))
        )
        self.projection_half1 = (
            RingBuffer(MemLoc.UB, dtypes.float32, make_layout(((128 // 2) * TILE,)), depth=1)
            .next_write()
            .view((self.rows // 2, TILE))
        )
        self.projection_half2 = (
            RingBuffer(MemLoc.UB, dtypes.float32, make_layout(((128 // 2) * TILE,)), depth=1)
            .next_write()
            .view((self.rows // 2, TILE))
        )
        self.projection_bf16 = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((128 // 2 * TILE,))).view(
            self.rows // 2, TILE
        )
        self.projection_fp32: object


class N256ProjectionStage(_DynamicProjectionOperations):
    def __init__(
        self,
        rows,
        allow_tail=False):
        self.rows = rows
        self.allow_tail = bool(allow_tail)
        self.input_l2_cache_ctl = 0
        self.weight_l2_cache_ctl = 4
        self.a_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((256 * 256,)), depth=2, data_format="nd")
        self.a_l1_shape = (rows, 256)
        self.b_l1 = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((256, 256)), depth=2)
        self.l0a = RingBuffer(MemLoc.L0A, dtypes.bfloat16, make_layout((256 * 64,)), depth=2, data_format="nd")
        self.l0a_shape = (rows, 64)
        self.l0b = RingBuffer(MemLoc.L0B, dtypes.bfloat16, make_layout((128, 64)), depth=2)
        self.l0c0 = from_tensor(
            RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((256 * 128,)), depth=1, data_format="nd").next_write(),
            layout=make_layout((rows, 128)),
            data_format="nz",
        )
        self.l0c1 = from_tensor(
            RingBuffer(MemLoc.L0C, dtypes.float32, make_layout((256 * 128,)), depth=1, data_format="nd").next_write(),
            layout=make_layout((rows, 128)),
            data_format="nz",
        )
        self.half = RingBuffer(MemLoc.UB, dtypes.float32, make_layout(((256 // 2) * 128,)), depth=1)
        self.half_shape = (rows // 2, 128)
        self.projection_bf16 = Buffer(MemLoc.UB, dtypes.bfloat16, make_layout((256 // 2 * 128,))).view(rows // 2, 128)


    @jit
    def acquire_result0(self):
        self.projection_fp32 = self.half.next_write().view(self.half_shape)
        mem_copy(self.projection_fp32, self.l0c0.partition(dim=0))

    @jit
    def acquire_result1(self):
        self.projection_fp32 = self.half.next_write().view(self.half_shape)
        mem_copy(self.projection_fp32, self.l0c1.partition(dim=0))


class MultiCoreSchedule(_ProjectionScheduleOperations):

    @jit
    def main(self, q, k, v, gate, x, wqkv, wz, conv, conv_indices, conv_accepted, wc, n, logical_rows, policy=4):
        self.main_policy = policy
        self.main_rows = logical_rows
        self.num_heads = self.heads
        self.frontend_main(q, k, v, gate, x, wqkv, wz, conv, conv_indices, conv_accepted, wc)

    @jit
    def frontend_main(self, q, k, v, gate, x, wqkv, wz, conv, conv_indices, conv_accepted, wc):
        groups = (
            ceil_div(x.shape[0], self.main_rows)
            if const_expr(self.config.ragged_main)
            else x.shape[0] // self.main_rows)
        subblock = get_subblock_id()
        if const_expr(self.config.main_width == 256):
            task_count = groups * ((3 if self.external_output_gate else 4) * self.num_heads // 2)
            batches = self.main_rows // (2 * self.seq_len)
            for task in range(get_block_idx(), task_count, get_block_num()):
                macro = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = N256ProjectionStage(self.main_rows, self.config.ragged_main)
                projection.weight_l2_cache_ctl = self.main_policy
                convolution = ConvSiluStage(self.seq_len, self.main_rows // 2, self.row_capacity // 2)
                history = Buffer(
                    MemLoc.UB,
                    dtypes.bfloat16,
                    make_layout((3 * (self.row_capacity // (2 * self.seq_len)) * 3 * TILE,)),
                ).view(2 * batches * 3, 128)
                batch_base = group * (self.main_rows // self.seq_len) + subblock * batches
                if macro < 3 * self.num_heads // 2:
                    projection.matmul_hidden2(x, wqkv, group, macro)
                else:
                    projection.matmul_hidden2(x, wz, group, macro - 3 * self.num_heads // 2)
                h0 = history[0 * (batches * 3): (0 + 1) * (batches * 3), 0 * 128: (0 + 1) * 128]
                h1 = history[1 * (batches * 3): (1 + 1) * (batches * 3), 0 * 128: (0 + 1) * 128]
                self._prefetch_n256_panel(
                    convolution, h0, conv, conv_indices, conv_accepted, wc, macro, batch_base, batches, 0)
                self._prefetch_n256_panel(
                    convolution, h1, conv, conv_indices, conv_accepted, wc, macro, batch_base, batches, 1)
                vec_sync_all()
                projection.acquire_result0()
                self._consume_n384_panel(projection, convolution, h0, tile_slice(convolution.weight, (4, 128), (0, 0)),
                    q, k, v, gate, conv, conv_indices, group, 0, batch_base, batches, subblock, macro * 2)
                projection.acquire_result1()
                self._consume_n384_panel(projection, convolution, h1, tile_slice(convolution.weight, (4, 128), (1, 0)),
                    q, k, v, gate, conv, conv_indices, group, 0, batch_base, batches, subblock, macro * 2 + 1)
        elif const_expr(self.config.main_width == 384):
            task_count = groups * ((3 if self.external_output_gate else 4) * self.num_heads // 3)
            for task in range(get_block_idx(), task_count, get_block_num()):
                macro = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = N384ProjectionStage(self.main_rows, 0, self.config.main_weight_l2_cache_ctl)
                projection.weight_l2_cache_ctl = self.main_policy
                convolution = ConvSiluStage(self.seq_len, self.main_rows // 2, self.row_capacity // 2)
                batches = self.main_rows // (2 * self.seq_len)
                history = Buffer(
                    MemLoc.UB,
                    dtypes.bfloat16,
                    make_layout((3 * (self.row_capacity // (2 * self.seq_len)) * 3 * TILE,)),
                ).view(3 * batches * 3, TILE)
                if macro < self.num_heads:
                    projection.matmul_hidden3(x, wqkv, group, macro, 56)
                else:
                    projection.matmul_hidden3(x, wz, group, macro - self.num_heads, 56)
                self._consume_n384_triplet(projection, convolution, history, q, k, v, gate, conv, conv_indices,
                    conv_accepted, wc, group, macro, group * (self.main_rows // self.seq_len) + subblock * batches, batches,
                    subblock)
        else:
            for task in range(get_block_idx(), groups * (3 if self.external_output_gate else 4) * self.num_heads, get_block_num()):
                head = task // groups
                group = task % groups
                onchip_rewind(reset_sync_id=True)
                projection = ProjectionStage(
                    self.main_rows, 0, self.config.main_weight_l2_cache_ctl, row_capacity=self.main_rows)
                convolution = ConvSiluStage(self.seq_len, self.main_rows // 2, self.row_capacity // 2)
                self._run_qkvg_task(
                    projection,
                    convolution,
                    tile_slice(x, make_tiler((self.main_rows, HIDDEN_SIZE), alignment=(16, 16)), (group, 0)),
                    tile_slice(q, make_tiler((self.main_rows, self.num_heads * TILE), alignment=(16, 16)), (group, 0)),
                    tile_slice(k, make_tiler((self.main_rows, self.num_heads * TILE), alignment=(16, 16)), (group, 0)),
                    tile_slice(v, make_tiler((self.main_rows, self.num_heads * TILE), alignment=(16, 16)), (group, 0)),
                    tile_slice(
                        gate, make_tiler((self.main_rows, self.num_heads * TILE), alignment=(16, 16)), (group, 0)),
                    wqkv,
                    wz,
                    conv,
                    conv_indices,
                    conv_accepted,
                    wc,
                    0 if head < 3 * self.num_heads else 1,
                    head if head < 3 * self.num_heads else head - 3 * self.num_heads,
                    group * (self.main_rows // self.seq_len),
                    self.main_rows // self.seq_len,
                    subblock,
                    56)


class AuxiliarySchedule(TPSchedule):
    def __init__(
        self,
        heads,
        rows,
        seq_len=8):
        super().__init__(heads, 32, rows, 64, Schedule(split_fb=True), seq_len)
        self.heads = heads

    @jit
    def beta_tasks(self, beta, x, wbeta, width):
        groups = x.shape[0] // self.auxiliary_rows
        for group in range(get_block_idx(), groups, get_block_num()):
            onchip_rewind(reset_sync_id=True)
            stage = DynamicBetaStage(self.auxiliary_rows, 0, 4, tile_width=width, row_capacity=self.auxiliary_rows)
            stage.project_to_gm(
                tile_slice(x, make_tiler((self.auxiliary_rows, HIDDEN_SIZE), alignment=(16, 16)), (group, 0)), wbeta,
                tile_slice(beta, make_tiler((self.auxiliary_rows, width), alignment=(16, 16)), (group, 0)), 0, 56)
            vec_sync_all()
        if groups * self.auxiliary_rows < x.shape[0] and get_block_idx() == 0:
            # S=6 shapes leave a remainder past the last full tile.
            onchip_rewind(reset_sync_id=True)
            stage = DynamicBetaStage(self.auxiliary_rows, 0, 4, tile_width=width, row_capacity=self.auxiliary_rows)
            stage.project_tail(beta, x, wbeta, groups * self.auxiliary_rows, 56)
            vec_sync_all()

    @jit
    def execute(self, decay, beta, fa, x, wa, wb, wbeta):
        self.num_heads = self.heads
        if self.num_heads == 24:
            self.beta_tasks(beta, x, wbeta, 32)
        else:
            self.beta_tasks(beta, x, wbeta, 16)
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        groups = x.shape[0] // self.auxiliary_rows
        for group in range(get_block_idx(), groups, get_block_num()):
            onchip_rewind(reset_sync_id=True)
            stage = ProjectionStage(self.auxiliary_rows, 0, 4, row_capacity=self.auxiliary_rows)
            stage.project_to_gm(
                tile_slice(x, make_tiler((self.auxiliary_rows, HIDDEN_SIZE), alignment=(16, 16)), (group, 0)), wa,
                tile_slice(fa, make_tiler((self.auxiliary_rows, TILE), alignment=(16, 16)), (group, 0)), 0, 56)
            vec_sync_all()
        if groups * self.auxiliary_rows < x.shape[0] and get_block_idx() == 0:
            onchip_rewind(reset_sync_id=True)
            stage = ProjectionStage(self.auxiliary_rows, 0, 4, row_capacity=self.auxiliary_rows)
            stage.project_fa_tail(fa, x, wa, groups * self.auxiliary_rows, 56)
            vec_sync_all()
        global_sync_all()
        onchip_rewind(reset_sync_id=True)
        self.frontend_fb(decay, fa, wb)

    @jit
    def frontend_fb(self, decay, fa, wb):
        groups = fa.shape[0] // self.auxiliary_rows
        for task in range(get_block_idx(), groups * self.num_heads, get_block_num()):
            group = task // self.num_heads
            head = task % self.num_heads
            onchip_rewind(reset_sync_id=True)
            stage = ProjectionStage(self.auxiliary_rows, 0, 0, row_capacity=self.auxiliary_rows)
            a = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.auxiliary_rows, TILE)), depth=1).next_write()
            b = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((TILE, TILE)), depth=1).next_write()
            mem_copy(a, tile_slice(fa, make_tiler((self.auxiliary_rows, TILE), alignment=(16, 16)), (group, 0)))
            mem_copy(b, tile_slice(wb, (TILE, TILE), (head, 0)))
            stage.matmul_resident(a, b)
            stage.publish_result(
                tile_slice(decay, make_tiler((self.auxiliary_rows, TILE), alignment=(16, 16)), (group, head)))
            vec_sync_all()
        if groups * self.auxiliary_rows < fa.shape[0]:
            # Ragged fb tail: one resident fa panel per head, only the valid
            # rows read from GM and stored back.
            for task in range(groups * self.num_heads + get_block_idx(),
                              (groups + 1) * self.num_heads, get_block_num()):
                head = task - groups * self.num_heads
                start = groups * self.auxiliary_rows
                valid = fa.shape[0] - start
                onchip_rewind(reset_sync_id=True)
                stage = ProjectionStage(self.auxiliary_rows, 0, 0, row_capacity=self.auxiliary_rows)
                a = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((self.auxiliary_rows, TILE)), depth=1).next_write()
                b = RingBuffer(MemLoc.L1, dtypes.bfloat16, make_layout((TILE, TILE)), depth=1).next_write()
                mem_copy(a[0:valid, None], fa[start: start + valid, 0: TILE])
                mem_copy(b, tile_slice(wb, (TILE, TILE), (head, 0)))
                stage.matmul_resident(a, b)
                stage.publish_result_tail(decay, start, head)
                vec_sync_all()


class DynamicOutputStage(OutputProjectionStage):
    @jit
    def project(self, out_gm, gated_workspace_gm, weight_gm, k_tiles, row_tile):
        tile_count = ceil_div(out_gm.shape[1], self.tile_width)
        wave_start = row_tile * self.row_count
        valid = out_gm.shape[0] - wave_start
        if valid > self.row_count:
            valid = self.row_count
        gated_wave = gated_workspace_gm[wave_start: wave_start + valid, None]
        out_wave = out_gm[wave_start: wave_start + valid, None]
        if const_expr(self.resident_input):
            resident_a = from_tensor(self.a_l1.next_write(), layout=make_layout(self.a_l1_shape), data_format="nz")
            mem_copy(resident_a[0:valid, None], gated_wave[None, 0: self.num_heads * TILE])
        for output_tile in range(get_block_idx(), tile_count, get_block_num()):
            accumulator = from_tensor(self.l0c.next_write(), layout=make_layout(self.l0c_shape), data_format="nz")
            for kc_idx in range(k_tiles * TILE // self.kc):
                if const_expr(self.resident_input):
                    a_panel = tile_slice(resident_a, (self.row_capacity, self.kc), (0, kc_idx))
                else:
                    a_panel = from_tensor(self.a_l1.next_write(), layout=make_layout(self.a_l1_shape), data_format="nz")
                    mem_copy(a_panel[0:valid, None], gated_wave[None, kc_idx * self.kc: (kc_idx + 1) * self.kc])
                if const_expr(self.resident_weight):
                    b_panel = tile_slice(self.b_l1, (self.tile_width, self.kc), (0, kc_idx))
                else:
                    b_panel = self.b_l1.next_write()
                    mem_copy(b_panel, tile_slice(weight_gm, (self.tile_width, self.kc), (output_tile, kc_idx)))
                for ks in range(self.kc // self.ks):
                    a = from_tensor(self.l0a.next_write(), layout=make_layout(self.l0a_shape), data_format="nz")
                    b = self.l0b.next_write()
                    mem_copy(a, tile_slice(a_panel, (self.row_capacity, self.ks), (0, ks)))
                    mem_copy(b, tile_slice(b_panel, (self.tile_width, self.ks), (0, ks)))
                    matmul(accumulator, a, b, init=kc_idx == 0 and ks == 0)
            if valid < self.row_count:
                for row in range(valid // 32):
                    mem_copy(tile_slice(out_wave, (32, self.tile_width), (row, output_tile)), tile_slice(accumulator,
                        (32, self.tile_width), (row, 0)))
            else:
                mem_copy(tile_slice(out_wave, (self.row_capacity, self.tile_width), (0, output_tile)), accumulator)
            cube_sync_all()


class BackendSchedule:
    def __init__(
        self,
        heads,
        seq_len=8):
        self.heads = heads
        self.seq_len = seq_len

    @jit
    def project_template(self, out, q, wo, n, chunk, width, rows, heads, resident_input, resident_weight):
        # Complete the previous Cube phase before declaring this branch's resources.
        cube_sync_all()
        onchip_rewind(reset_sync_id=True)
        output = DynamicOutputStage(width, rows, kc=384 if resident_weight else 256, row_capacity=rows,
            allow_tail=True, num_heads=heads, resident_input=resident_input, resident_weight=resident_weight,
            tiles_per_core=1)
        if const_expr(resident_weight):
            if chunk == 0:
                output.prefetch_weight(wo)
        output.project(out, q, wo, n, chunk)
        cube_sync_all()
        onchip_rewind(reset_sync_id=True)

    @jit
    def project_output(self, out, q, wo, n, chunk):
        if not const_expr(self.seq_len == 8):
            # S=4/6: row_count mirrors publish_rows (tp * S rows) so every
            # published wave is a full tile (zero tail, no dropped rows).
            rows = (96 // n) * self.seq_len
            width = 128 if self.heads == 12 else 256
            self.project_template(out, q, wo, n, chunk, width, rows, self.heads, False, False)
        elif q.shape[0] == 32:
            self.project_template(out, q, wo, n, chunk, 256, 32, 24, False, False)
        elif q.shape[0] == 64:
            self.project_template(out, q, wo, n, chunk, 256, 64, 24, False, False)
        elif n == 6:
            if get_block_num() >= 28:
                self.project_template(out, q, wo, n, chunk, 256, 64, 6, False, True)
            else:
                self.project_template(out, q, wo, n, chunk, 128, 256, 6, True, False)
        elif n == 12:
            self.project_template(out, q, wo, n, chunk, 128, 128, 12, True, False)
        else:
            self.project_template(out, q, wo, n, chunk, 256, 128, 24, False, False)
        # Complete every template arm on the common chunk-loop backedge.
        cube_sync_all()

    @jit
    def backend(self, out, q, k, v, decay, gate, beta, gamma, wo, alog, bias, initial, final, indices, accepted, scale,
        lower, eps, beta_weight):
        n = self.heads
        core_count = get_block_num()
        stride = 2 * core_count
        total = accepted.shape[0] * n
        slots = ceil_div(total, stride)
        recurrent = DynamicRecurrentStage()
        output_gate = OutputGateStage()
        publish_rows = 128
        if q.shape[0] == 32:
            publish_rows = 32
        elif q.shape[0] == 64 or (n == 6 and core_count >= 28):
            publish_rows = 64
        elif n == 6:
            publish_rows = 256
        if not const_expr(self.seq_len == 8):
            # S=4/6: publish one model-batch row tile (tp * S rows, an exact
            # divisor of b * S) so wave tails stay zero and the wave/chunk
            # accounting stays integral; project_output picks the matching
            # row_count.
            publish_rows = (96 // n) * self.seq_len
        recurrent.load_gate_params(alog, bias)
        output_gate.load_gamma(gamma)
        first = get_block_idx() * 2 + get_subblock_id()
        if first < total:
            prefetch_recurrent_item(
                recurrent, output_gate, q, k, v, decay, gate, beta, first, accepted.shape[0], self.seq_len, n, 128,
                    nb_group_batch=publish_rows // self.seq_len)
            prefetch_recurrent_state(recurrent, initial, indices, accepted, first, accepted.shape[0], self.seq_len, n, 128,
                nb_group_batch=publish_rows // self.seq_len)
        for slot in range(slots):
            item = slot * stride + first
            if item < total:
                run_recurrent_wave(recurrent, output_gate, q, k, v, decay, gate, beta, initial, final, indices,
                    accepted, item, item + 1, accepted.shape[0], self.seq_len, n, 128, scale, lower, eps,
                    defer_final_snapshot=True, first_inputs_prefetched=True, first_state_prefetched=True,
                    next_item_stride=stride, nb_group_batch=publish_rows // self.seq_len)
            before = slot * stride
            after = (slot + 1) * stride if (slot + 1) * stride < total else total
            jobs = publish_rows // self.seq_len * n
            ready_before = before // jobs
            ready_after = after // jobs
            if after == total:
                ready_after = ceil_div(after, jobs)
            publish_vector_grid_to_cube(3, 4, ack_flag=5)
            if item < total:
                batch, head = idx2crd(
                    _recurrent_item_index(item, accepted.shape[0], n, publish_rows // self.seq_len), [accepted.shape[0], n])
                index = dtypes.int64(indices[batch * self.seq_len + self.seq_len - 1])
                recurrent.store_state(tile_slice(final[index, head, None, None], (128, 128), (0, 0)))
            for chunk in range(ready_before, ready_after):
                self.project_output(out, q, wo, n, chunk)
            cube_sync_all()
            onchip_rewind(reset_sync_id=True)


class TPStages:
    def __init__(
        self,
        heads,
        seq_len=8, external_output_gate=False):
        self.heads = heads
        self.seq_len = seq_len
        self.external_output_gate = external_output_gate
        self.main384 = MultiCoreSchedule(heads, 128, 384, seq_len)
        self.main256 = MultiCoreSchedule(heads, 256, 256, seq_len)
        self.main384.external_output_gate = external_output_gate
        self.main256.external_output_gate = external_output_gate
        self.aux128 = AuxiliarySchedule(heads, 128, seq_len)
        self.aux64 = AuxiliarySchedule(heads, 64, seq_len)
        self.aux32 = AuxiliarySchedule(heads, 32, seq_len)
        self.aux16 = AuxiliarySchedule(heads, 16, seq_len)
        self.backend = BackendSchedule(heads, seq_len)
        self.head_backend = _HeadPanelBackend(heads, seq_len=seq_len)
        if heads == 6:
            self.fast32 = _Runtime32Logic()
        elif heads == 12:
            self.fast32 = _TP12Logic()
        else:
            self.fast32 = _TP24Logic()

    @jit
    def execute(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo, alog, bias,
        initial, final, indices, accepted, conv, conv_indices, conv_accepted, wc, scale, lower, eps, plan_rows,
        plan_width, plan_policy):
        # The specialized 32-core task pools are compiled for S=8 contracts
        # only; S=4/6 always take the generic multi-core path below.
        if const_expr(self.seq_len == 8 and not self.external_output_gate) and get_block_num() == 32:
            self.fast32.execute(out, q, k, v, decay, gate, beta, fa, norm, x, wqkv, wa, wb, wbeta, wz, gamma, wo,
                alog[0: self.heads,], bias[0: self.heads, None], initial, final, indices, accepted, conv,
                conv_indices, conv_accepted, wc, scale, lower, eps)
        else:
            n = self.heads
            logical_rows = plan_rows
            if plan_width == 384:
                self.main384.main(
                    q, k, v, gate, x, wqkv, wz, conv, conv_indices, conv_accepted, wc, n, logical_rows, plan_policy)
            else:
                self.main256.main(
                    q, k, v, gate, x, wqkv, wz, conv, conv_indices, conv_accepted, wc, n, logical_rows, plan_policy)
            global_sync_all()
            onchip_rewind(reset_sync_id=True)
            if x.shape[0] % 128 == 0:
                self.aux128.execute(decay, beta, fa, x, wa, wb, wbeta)
            elif x.shape[0] % 64 == 0:
                self.aux64.execute(decay, beta, fa, x, wa, wb, wbeta)
            elif x.shape[0] % 32 == 0:
                self.aux32.execute(decay, beta, fa, x, wa, wb, wbeta)
            else:
                self.aux16.execute(decay, beta, fa, x, wa, wb, wbeta)
            global_sync_all()
            onchip_rewind(reset_sync_id=True)
            if n != 6 and accepted.shape[0] * n == 96:
                self.head_backend.backend(out, q, k, v, decay, gate, beta, gamma, wo, alog[0:n,], bias[0:n, None],
                    initial, final, indices, accepted, scale, lower, eps)
            else:
                self.backend.backend(out, q, k, v, decay, gate, beta, gamma, wo, alog, bias, initial, final, indices,
                    accepted, scale, lower, eps, wbeta)
        global_sync_all()


class MegaRecurrentKDAKernel:
    def __init__(self, seq_len=8, external_output_gate=False):
        self.tp6 = TPStages(6, seq_len, external_output_gate)
        self.tp12 = TPStages(12, seq_len, external_output_gate)
        self.tp24 = TPStages(24, seq_len, external_output_gate)

    @kernel
    def kernel(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv6, wqkv12, wqkv24, wa, wb6, wb12, wb24, wbeta6,
        wbeta12, wbeta24, wz6, wz12, wz24, gamma, wo6, wo12, wo24, alog, bias, initial, final, indices, accepted, conv,
        conv_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy):
        n = alog.shape[0]
        if n == 6:
            self.tp6.execute(out, q, k, v, decay, gate, beta, fa, norm, x, wqkv6, wa, wb6, wbeta6, wz6, gamma, wo6,
                alog, bias, initial, final, indices, accepted, conv, conv_indices, conv_accepted, wc, scale, lower,
                eps, plan_rows, plan_width, plan_policy)
        elif n == 12:
            self.tp12.execute(out, q, k, v, decay, gate, beta, fa, norm, x, wqkv12, wa, wb12, wbeta12, wz12, gamma,
                wo12, alog, bias, initial, final, indices, accepted, conv, conv_indices, conv_accepted, wc, scale,
                lower, eps, plan_rows, plan_width, plan_policy)
        else:
            self.tp24.execute(out, q, k, v, decay, gate, beta, fa, norm, x, wqkv24, wa, wb24, wbeta24, wz24, gamma,
                wo24, alog, bias, initial, final, indices, accepted, conv, conv_indices, conv_accepted, wc, scale,
                lower, eps, plan_rows, plan_width, plan_policy)

    @host
    def run(self, out, q, k, v, decay, gate, beta, fa, norm, x, wqkv6, wqkv12, wqkv24, wa, wb6, wb12, wb24, wbeta6,
        wbeta12, wbeta24, wz6, wz12, wz24, gamma, wo6, wo12, wo24, alog, bias, initial, final, indices, accepted, conv,
        conv_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width, plan_policy, launch_cores):
        self.kernel[launch_cores](out, q, k, v, decay, gate, beta, fa, norm, x, wqkv6, wqkv12, wqkv24, wa, wb6,
            wb12, wb24, wbeta6, wbeta12, wbeta24, wz6, wz12, wz24, gamma, wo6, wo12, wo24, alog, bias, initial,
            final, indices, accepted, conv, conv_indices, conv_accepted, wc, scale, lower, eps, plan_rows, plan_width,
            plan_policy)


def specification(seq_len=8):
    """All dimensions affecting TP or batch remain dynamic in one contract."""
    n = cannbotdsl.Dim("heads", min=6, max=24, multiple_of=6)
    b = cannbotdsl.Dim("batch", min=4, max=512, multiple_of=4)
    rows = seq_len * b
    p = 128 * n
    beta_width = 16 * ((n + 15) // 16)
    conv_pool = cannbotdsl.Dim("conv_pool")
    tokens = cannbotdsl.Dim("conv_tokens", min=seq_len + 2)
    pool = cannbotdsl.Dim("state_pool")
    bf, fp = (dtypes.bfloat16, dtypes.float32)
    return (
        TensorSpec((rows, HIDDEN_SIZE), bf),
        *(TensorSpec((rows, p), bf) for _ in range(5)),
        TensorSpec((rows, beta_width), bf),
        TensorSpec((rows, 128), bf),
        TensorSpec((128, 128), fp),
        TensorSpec((rows, HIDDEN_SIZE), bf),
        *(TensorSpec((3 * 128 * h, HIDDEN_SIZE), bf, storage_format="nz") for h in (6, 12, 24)),
        TensorSpec((128, HIDDEN_SIZE), bf, storage_format="nz"),
        *(TensorSpec((128 * h, 128), bf, storage_format="nz") for h in (6, 12, 24)),
        *(TensorSpec((h, HIDDEN_SIZE), bf, storage_format="nz") for h in (6, 12, 24)),
        *(TensorSpec((128 * h, HIDDEN_SIZE), bf, storage_format="nz") for h in (6, 12, 24)),
        TensorSpec((128,), fp),
        *(TensorSpec((HIDDEN_SIZE, 128 * heads), bf, storage_format="nz") for heads in (6, 12, 24)),
        TensorSpec((n,), fp),
        TensorSpec((n, 128), fp),
        TensorSpec((pool, n, 128, 128), fp),
        TensorSpec((pool, n, 128, 128), fp),
        TensorSpec((rows,), dtypes.int32),
        TensorSpec((b,), dtypes.int32),
        TensorSpec((conv_pool, tokens, 3 * p), bf),
        TensorSpec((b,), dtypes.int32),
        TensorSpec((b,), dtypes.int32),
        TensorSpec((3, n, 4, 128), bf),
        fp,
        fp,
        fp,
        dtypes.int64,
        dtypes.int64,
        dtypes.int64,
        dtypes.int64,)


_COMPILED_FNS = {}
_LAUNCHES = {}


def compiled_entry(device, seq_len=8, external_output_gate=False):
    device = torch.device(device)
    key = ("megakda_unified_dynamic_logical_m", device, external_output_gate, seq_len)
    if key not in _COMPILED_FNS:
        op = MegaRecurrentKDAKernel(seq_len, external_output_gate)
        _COMPILED_FNS[key] = cannbotdsl.compile(op.run, *specification(seq_len))
    return _COMPILED_FNS[key]


def _require_core_stream(ref, cores):
    if cores not in VALID_CORES:
        raise ValueError("AIC quota must be 8,16,24,28 or32")
    info = cannbotdsl.get_platform_info(stream=torch.npu.current_stream(ref.device))
    if int(info.cube_core_num) < cores or int(info.vector_core_num) < 2 * cores:
        raise ValueError(f"stream needs at least {cores} AIC and {2 * cores} AIV")


_UNUSED_WEIGHTS = {}


def _unused_weight_slot(weight, heads, role):
    import torch_npu

    key = (weight.device, heads, role)
    if key not in _UNUSED_WEIGHTS:
        p = 128 * heads
        shapes = {"wqkv": (3 * p, HIDDEN_SIZE), "wb": (p, 128), "wbeta": (heads, HIDDEN_SIZE),
            "wz": (p, HIDDEN_SIZE), "wo": (HIDDEN_SIZE, p)}
        shape = shapes.get(role)
        if shape is None:
            raise ValueError(f"unsupported weight slot role: {role}")
        _UNUSED_WEIGHTS[key] = torch_npu.empty_with_format(
            shape, dtype=torch.bfloat16, device=weight.device, acl_format=29)
    return _UNUSED_WEIGHTS[key]


def _weight_slots(weight, n, role):
    """Route an unchanged NZ weight; unused ABI slots only allocate storage.

    Three static slots avoid unsupported dynamic NZ subtiles without another
    Native variant or data copies. A TP sweep retains about 370 MiB of storage.
    """
    return tuple(weight if heads == n else _unused_weight_slot(weight, heads, role) for heads in (6, 12, 24))


def _invoke_multicore_launch(launch, output, call, scalars, geometry):
    b, s, h = map(int, call.hidden_states.shape)
    n = int(call.beta_weight.shape[0])
    weights = (
        *_weight_slots(call.qkv_weight, n, "wqkv"),
        call.decay_a_weight,
        *_weight_slots(call.decay_b_weight, n, "wb"),
        *_weight_slots(call.beta_weight, n, "wbeta"),
        *_weight_slots(call.output_gate_weight, n, "wz"),
        call.output_norm_weight,
        *_weight_slots(call.output_weight, n, "wo"),
        call.a_log,
        call.dt_bias,)
    scale, lower, eps, cores = scalars
    launch.fn(output, *launch.workspace_views, launch.norm_exchange, call.hidden_states.view(b * s, h), *weights,
        call.recurrent_state, call.recurrent_state, call.ssm_indices, call.accepted, call.conv_state,
        call.conv_indices, call.conv_accepted, _pack_conv_weights(call.conv_weight, n), scale, lower, eps, *geometry,
        cores)


def _prepare_mega_launch(hidden_states, b, s, n, external_output_gate=False):
    key = (n, b, s, hidden_states.device)
    if external_output_gate:
        key += ("external_output_gate",)
    launch = _LAUNCHES.get(key)
    if launch is None:
        widths = (n * 128,) * 5 + ((n + 15) // 16 * 16, 128)
        workspace = torch.empty(b * s * sum(widths), dtype=torch.bfloat16, device=hidden_states.device)
        launch = _CompiledLaunch(compiled_entry(hidden_states.device, s, external_output_gate), workspace,
            _mega_workspace_views(workspace, b * s, widths),
            torch.empty(128, 128, dtype=torch.float32, device=hidden_states.device))
        _LAUNCHES[key] = launch
    return launch


def _execute_mega_call(call, output_gate=None):
    b, s, h, n = _validate_mega_hidden(call.hidden_states, call.beta_weight)
    scalars = _validate_runtime_scalars(call.scale, call.lower_bound, call.rms_norm_eps)
    _validate_mega_weight_shapes(call, (h, n))
    _validate_mega_weight_properties(call.hidden_states,
        tuple((f"weight_{i}", call[i]) for i in (1, 2, 3, 4, 5, 7, 8)), call.output_norm_weight)
    _validate_mega_states(call, (b, s, n))
    indices = (("conv_state_indices", call.conv_indices), ("ssm_state_indices", call.ssm_indices),
        ("conv_num_accepted_tokens", call.conv_accepted), ("num_accepted_tokens", call.accepted))
    _validate_mega_indices(call.hidden_states.device, b, s, indices)
    info = cannbotdsl.get_platform_info(stream=torch.npu.current_stream(call.hidden_states.device))
    core_num = min(int(info.cube_core_num), 32)
    _require_core_stream(call.hidden_states, core_num)
    if output_gate is not None:
        if (tuple(output_gate.shape) != (b, s, n * TILE)
                or output_gate.dtype != torch.bfloat16
                or output_gate.device != call.hidden_states.device
                or not output_gate.is_contiguous()):
            raise ValueError("output_gate must be contiguous BF16 [B,S,N*128] on the input device")
    launch = _prepare_mega_launch(call.hidden_states, b, s, n, output_gate is not None)
    if output_gate is not None:
        # GLM's two-level output gate retains its original BF16 intermediate.
        # The specialized frontend skips Wz tasks and consumes these logits.
        launch.workspace_views[4].copy_(output_gate.view(b * s, n * TILE))
    out = torch.empty(b * s, h, dtype=torch.bfloat16, device=call.hidden_states.device)
    # External-gate S8 also uses generic scheduling; default S8 keeps fast32.
    selected = plan(b // (96 // n), 96 // n, core_num, s, output_gate is not None)
    _invoke_multicore_launch(launch, out, call, (*scalars, core_num),
        (selected["main_m"], selected["main_n"], selected.get("weight_policy", 4)))
    return out.view(b, s, h)


def mega_recurrent_kda(
    hidden_states, qkv_projection_weight, decay_projection_a_weight, decay_projection_b_weight,
    beta_projection_weight, output_gate_projection_weight, output_norm_weight, output_projection_weight, conv1d_weight,
    conv_state, recurrent_state, conv_state_indices, ssm_state_indices, conv_num_accepted_tokens, num_accepted_tokens,
    A_log, dt_bias, scale, lower_bound, rms_norm_eps=1e-05,
    *, output_gate=None,
):
    """Run fused QKV projection, causal Conv1D, recurrent KDA, gating, and output projection.

    Args:
        hidden_states (torch.Tensor): BF16, contiguous, shape ``[B,S,H]``;
            ``S`` is 4, 6, or 8 and selects an independent compiled kernel.
            ``B = model_batch * TP``, ``model_batch`` is in ``[1,32]``,
            ``TP`` is 4, 8, or 16, and ``H = 7168``.
        qkv_projection_weight (torch.Tensor): BF16 FRACTAL_NZ allocation-root
            tensor, shape ``[3*P,H]``, with output channels in
            ``[Q(P) | K(P) | V(P)]`` order.
        decay_projection_a_weight (torch.Tensor): BF16 FRACTAL_NZ allocation-root
            tensor, shape ``[D,H] = [128,7168]``; first decay projection, whose
            intermediate result is rounded to BF16.
        decay_projection_b_weight (torch.Tensor): BF16 FRACTAL_NZ allocation-root
            tensor, shape ``[P,D]``; second decay projection.
        beta_projection_weight (torch.Tensor): BF16 FRACTAL_NZ allocation-root
            tensor, shape ``[N,H]``; produces one beta logit per head.
        output_gate_projection_weight (torch.Tensor): BF16 FRACTAL_NZ
            allocation-root tensor, shape ``[P,H]``; produces the
            output gate logits.
        output_norm_weight (torch.Tensor): FP32, contiguous, shape ``[D] = [128]``; RMSNorm weight shared by all heads.
        output_projection_weight (torch.Tensor): BF16 FRACTAL_NZ allocation-root
            tensor, shape ``[H,P]``; maps the gated head outputs
            back to hidden channels.
        conv1d_weight (torch.Tensor): BF16, contiguous, preferably shape
            ``[3,N,4,D]`` in Q/K/V, head, tap, channel order; also
            accepts ``[4,3*P]`` or head-shared ``[3,4,D]``, which are converted
            on every call without caching.
        conv_state (torch.Tensor): BF16, contiguous, shape ``[C,L,3*P]`` with
            ``C >= 1`` and ``L >= S+2``; pooled Conv history updated in place,
            with slot 0 reserved as an immutable null slot.
        recurrent_state (torch.Tensor): FP32, contiguous, shape ``[R,N,D,D]``
            in pool, head, value-row, key-column order, with ``R >= B*S``.
            Selected recurrent snapshots are updated in place.
        conv_state_indices (torch.Tensor): INT32, contiguous, shape ``[B]``;
            values in ``[0,C)`` select Conv slots, and 0 skips Conv state
            reads/writes and produces zero Conv output.
        ssm_state_indices (torch.Tensor): INT32, contiguous, shape ``[B*S]``;
            values in ``[0,R)`` select recurrent snapshots in batch-major token
            order; slot 0 is valid.
        conv_num_accepted_tokens (torch.Tensor): INT32, contiguous, shape
            ``[B]``; nonnegative counts select Conv history at
            ``offset = max(count-1,0)``; each non-null slot requires
            ``offset+3 <= L``.
        num_accepted_tokens (torch.Tensor): INT32, contiguous, shape ``[B]``;
            counts in ``[0,S]`` select the initial recurrent state at
            ``ssm_state_indices[b*S + max(count-1,0)]``.
        A_log (torch.Tensor): FP32, contiguous, shape ``[N]``; per-head logarithmic decay parameters.
        dt_bias (torch.Tensor): FP32, contiguous, shape ``[N,D]``; per-channel decay bias.
        scale (float): Required finite query scale, passed as a runtime FP32
            scalar; use ``128 ** -0.5`` for the usual scaling.
        lower_bound (float): Required decay gate lower bound in ``[-5,0]``, passed as a runtime FP32 scalar.
        output_gate (Tensor or None): Optional preprojected BF16 [B,S,P] logits;
            when set, the kernel skips Wz projection. Preserves two-level GLM gating.
        rms_norm_eps (float): Finite positive output RMSNorm epsilon, defaulting
            to ``1e-5`` and passed as a runtime FP32 scalar; Q/K normalization
            keeps epsilon 1e-6.
    Returns:
        torch.Tensor: Contiguous BF16 output with shape ``[B,S,H]`` on the input
            device; ``conv_state`` and ``recurrent_state`` are also updated in
            place.

    Notes:
        * ``N = 96/TP``, ``D = 128``, ``P = N*D``, and Conv kernel size is 4; only BSH input layout is supported.
        * All tensors must be contiguous and on the same NPU, with the shapes
          and dtypes above; the six projection weights use FRACTAL_NZ storage
          with output-channel-first logical layout. Pass allocation-root exact
          tensors; detach Parameter weights before calling.
        * All S proposal tokens are evaluated; accepted counts choose initial
          history/state and do not truncate the output sequence.
        * A non-null Conv slot receives the last two selected history rows at
          ``[0:2]`` and raw projected QKV at ``[2:S+2]``; other rows and
          unselected slots remain unchanged.
        * Each recurrent snapshot after token t is written to
          ``ssm_state_indices[b*S+t]``; unselected slots remain unchanged.
        * Nonzero Conv indices must be distinct across batch items, and recurrent
          slots used by different batch items must not overlap; index/count
          values must satisfy the bounds above and are not copied to the host
          for validation.
        * B and pool extents are runtime dimensions within these bounds; changing
          them reuses the compiled callable and resizes scratch storage as needed.
        * One compiled callable is retained per device. Scratch storage is
          cached per device and shape. Overlapping calls require external
          serialization.
        * The current stream quota selects 8/16/24/28/32 AIC blocks, capped
          at 32, with twice as many AIV blocks. One compiled mixed kernel
          serves these launch counts;
          ``get_block_num()`` selects its schedule inside the kernel.
    """
    call = _MegaCall(hidden_states, qkv_projection_weight, decay_projection_a_weight, decay_projection_b_weight,
        beta_projection_weight, output_gate_projection_weight, output_norm_weight, output_projection_weight,
        conv1d_weight, conv_state, recurrent_state, conv_state_indices, ssm_state_indices, conv_num_accepted_tokens,
        num_accepted_tokens, A_log, dt_bias, scale, lower_bound, rms_norm_eps)
    return _execute_mega_call(call, output_gate=output_gate)


@export("mega_recurrent_kda")
def export_mega_recurrent_kda():
    handle = cannbotdsl.compile(MegaRecurrentKDAKernel().run, *specification())
    handle.close()


@export("mega_recurrent_kda_s4")
def export_mega_recurrent_kda_s4():
    handle = cannbotdsl.compile(MegaRecurrentKDAKernel(4).run, *specification(4))
    handle.close()


@export("mega_recurrent_kda_s6")
def export_mega_recurrent_kda_s6():
    handle = cannbotdsl.compile(MegaRecurrentKDAKernel(6).run, *specification(6))
    handle.close()


_GRAPH_LIBRARY = torch.library.Library("cannbotdsl_mega_recurrent_kda", "DEF")

_GRAPH_LIBRARY.define(
    "mega_recurrent_kda("
    "Tensor hidden_states, "
    "Tensor qkv_projection_weight, "
    "Tensor decay_projection_a_weight, "
    "Tensor decay_projection_b_weight, "
    "Tensor beta_projection_weight, "
    "Tensor output_gate_projection_weight, "
    "Tensor output_norm_weight, "
    "Tensor output_projection_weight, "
    "Tensor conv1d_weight, "
    "Tensor(a!) conv_state, "
    "Tensor(b!) recurrent_state, "
    "Tensor conv_state_indices, "
    "Tensor ssm_state_indices, "
    "Tensor conv_num_accepted_tokens, "
    "Tensor num_accepted_tokens, "
    "Tensor A_log, "
    "Tensor dt_bias, "
    "float scale, "
    "float lower_bound, "
    "float rms_norm_eps=1e-5, *, Tensor? output_gate=None) -> Tensor")


@torch.library.impl(_GRAPH_LIBRARY, "mega_recurrent_kda", "Meta")
def _multicore_meta(*args, **kwargs):
    b, s, h, n = _validate_mega_hidden(args[0], args[4])
    plan(b // (96 // n), 96 // n, 32, s)
    return torch.empty_like(args[0], device="meta")


torch.library.impl(_GRAPH_LIBRARY, "mega_recurrent_kda", "PrivateUse1")(mega_recurrent_kda)

mega_recurrent_kda_op = torch.ops.cannbotdsl_mega_recurrent_kda.mega_recurrent_kda


torch.compiler.substitute_in_graph(mega_recurrent_kda, can_constant_fold_through=False)(
    lambda *args, **kwargs: mega_recurrent_kda_op(*args, **kwargs))
