"""Single Ascend 950: compare Q, KV and cache publication in eager and graphs."""

from types import SimpleNamespace

import torch
import torch_npu

from sglang.srt.hardware_backend.npu.dsv4.dsv4_rope import Dsv4NpuRoPE
from sglang.srt.hardware_backend.npu.dsv4.prefill_kv_stream import kv_stream, prepare_kv
from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
    npu_mxfp8_matmul_from_activation,
)


@torch.inference_mode()
def check(mode, rows=2048):
    def rand(*shape):
        return torch.randn(shape, device="npu", dtype=torch.bfloat16)

    def quant(x):
        return torch.ops.npu.npu_dynamic_mx_quant(x, dst_type=torch.float8_e4m3fn)

    hidden, rank = 5120, 1280
    x = rand(rows, hidden)
    w = rand(hidden, 512)
    wq = rand(hidden, rank)
    wqb = rand(rank, 512)
    wkq = torch.cat((wq, w), 1)
    wmx = tuple(t.transpose(0, 1) for t in quant(w.T.contiguous()))
    gamma = rand(512)
    positions = torch.arange(rows, device=x.device)
    theta = positions.float()[:, None] * rand(32).float()
    cos_table, sin_table = (
        t.to(torch.bfloat16).repeat_interleave(2, -1) for t in (theta.cos(), theta.sin())
    )

    def cos_sin(batch, pos, dtype, *, inverse):
        assert not inverse and dtype == x.dtype
        return tuple(
            t.index_select(0, pos).view(-1, 1, 1, 64) for t in (cos_table, sin_table)
        )

    def norm(kv):
        return torch_npu.npu_rms_norm(kv, gamma, 1e-6)[0]

    def mx_proj(linear, mx):
        return npu_mxfp8_matmul_from_activation(*mx, *wmx, x.dtype)

    def rotate(t, c, s):
        Dsv4NpuRoPE.apply_rotary_mul_inplace(
            t.unsqueeze(1), None, c, s, qk_nope_dim=448
        )

    attn = SimpleNamespace(
        q_lora_rank=rank,
        qk_nope_head_dim=448,
        kv_norm=norm,
        wkv=lambda inp: (inp @ w, None),
        _project_native_mx_activation=mx_proj,
        _get_npu_rope_position_cache=cos_sin,
        _prefill_kv_stream=kv_stream(x.device.index),
    )

    def run(overlap):
        packed = x @ wkq if mode == "fused-slice" else None
        qr = x @ wq if packed is None else packed[:, :rank]
        mx = quant(x) if mode == "shared-mxfp8" else None
        if overlap:
            kv, cos, sin = prepare_kv(attn, x, packed, mx, None, positions)
        q = qr @ wqb
        if not overlap:
            cos, sin = cos_sin(None, positions, q.dtype, inverse=False)
        rotate(q, cos, sin)
        if not overlap:
            if packed is not None:
                k = packed[:, rank:]
            elif mx is not None:
                k = mx_proj(None, mx)
            else:
                k = attn.wkv(x)[0]
            kv = norm(k)
            rotate(kv, cos, sin)
        else:
            torch.npu.current_stream(x.device).wait_stream(attn._prefill_kv_stream)
        # Model publishes KV from the main stream immediately after the join.
        return q.clone(), kv.clone()

    def compare(got, expected):
        for actual, ref in zip(got, expected):
            assert torch.equal(actual, ref), (mode, actual.shape)

    compare(run(True), run(False))
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        outputs = run(True)
    for i in range(2):
        x.normal_()
        positions.copy_((torch.arange(rows, device=x.device) + 37 * (i + 1)) % rows)
        expected = run(False)
        graph.replay()
        compare(outputs, expected)
    print(f"{mode}, {rows} rows: exact Q/KV publication in eager and two graph replays")


if __name__ == "__main__":
    for variant in ("fused-slice", "separate-bf16", "shared-mxfp8"):
        check(variant)
