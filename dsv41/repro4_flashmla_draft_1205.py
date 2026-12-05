"""repro4: draft-form FlashMLA write->read golden check (window-only, K=2048).

Steps
-----
0. write known bf16 rows through the real #72 writer (_write_dsv41_packed_kv
   -> _write_dsv41_e8m0_kv, real kv_compress_epilog_v2) into a fake 528B pool;
   cross-validate the torch dequant against the vendored load_paged_kv_cache
   (independent DeepInfer kernel).
1. physicalization: convert_kv_index (tilelang kernel) vs convert_kv_index_ref
   on draft-shaped logical indices ([bs, W, K] fixed-width form).
2. attention: dsv41_flashmla_decode over the pool (win side only, no sinks)
   vs a bf16 torch reference attention on the dequantized rows.

Run (inside lkl-9.3):
  cd /mnt/share/kelon/code/sglang-flashmla
  PYTHONPATH=python python3 dsv41/repro4_flashmla_draft_1205.py
"""

import torch
import torch_npu

torch.npu.set_device(0)
torch.manual_seed(1205)
DEV = "npu"

PAGE = 128
NUM_PAGES = 64
NOPE, ROPE, DV = 448, 64, 512
K = 2048
BS, W = 4, 2
T = BS * W
H = 64
POOL_ROWS = NUM_PAGES * PAGE

from sglang.srt.hardware_backend.npu.dsv4.dsv4_memory_pool import (
    DSV4NPUTokenToKVPool,
)
from sglang.srt.hardware_backend.npu.dsv4.dsv4_kv_layout import NPUDSV4KVLayout
from sglang.srt.hardware_backend.npu.dsv4.flashmla_kv_ops.flash_mla_utils import (
    convert_kv_index,
    convert_kv_index_ref,
)
from sglang.srt.hardware_backend.npu.dsv4.flashmla_kv_ops.load_paged_kv_cache import (
    load_paged_kv_cache,
)
from sglang.srt.hardware_backend.npu.attention.dsv41_flashmla_adapter import (
    dsv41_flashmla_decode,
    segments_from_sorted,
)

POOL = NUM_PAGES * PAGE
FAILURES = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        FAILURES.append(name)


def torch_dequant(buf, slots):
    """Dequantize 528B rows [N, 528] -> bf16 [N, 512] (fp8 * 2^(sf-127))."""
    rows = buf.view(-1, 528)[slots.long()]
    payload = rows[:, :512].view(torch.float8_e4m3fn).to(torch.float32)
    sf = rows[:, 512:].to(torch.int32)  # [N, 16] UE8M0 bytes
    scale = torch.pow(2.0, (sf - 127).float())  # [N, 16] -> per 32-group
    scale = scale.repeat_interleave(32, dim=1)  # [N, 512]
    return (payload * scale).to(torch.bfloat16)


# ---------------------------------------------------------------- step 0
buf = torch.zeros(NUM_PAGES, PAGE, 1, 528, dtype=torch.uint8, device=DEV)
rows_src = (torch.randn(T, 1, DV, device=DEV) * 0.3).to(torch.bfloat16)
slots = torch.randperm(POOL_ROWS, device=DEV)[:T].to(torch.int64)
fake_self = type("S", (), {"qk_nope_head_dim": NOPE, "qk_rope_head_dim": ROPE})()
DSV4NPUTokenToKVPool._write_dsv41_packed_kv(
    fake_self, buf=buf, loc=slots, cache=rows_src, layout=NPUDSV4KVLayout.V41_SWA_FP8
)
torch.npu.synchronize()

mine = torch_dequant(buf, slots)
unique, _ = torch.unique(slots.sort().values, return_inverse=True)
segs = segments_from_sorted(unique, PAGE)
loaded = load_paged_kv_cache(
    buf.view(torch.uint8), segs, int(unique.numel())
).bf16_data
loaded_at = torch.empty_like(mine)
loaded_at[torch.searchsorted(unique, slots).long()] = loaded
diff = (mine.float() - loaded_at.float()).abs().max().item()
check("step0 write->dequant: torch math == vendored load kernel", diff < 0.02,
      f"max_diff={diff:.5f}")

# ---------------------------------------------------------------- step 1
gen = torch.Generator(device="cpu").manual_seed(7)
tables = torch.stack(
    [torch.randperm(NUM_PAGES, generator=gen)[: 24].to(torch.int32) for _ in range(BS)]
).to(DEV).contiguous()
positions = torch.tensor([600, 1400, 1990, 300], dtype=torch.int64)  # per request
# A window cannot reach before position 0: clamp so the -1 tail is a true tail.
raw = torch.tensor([700, 512, 2048, 32, 1500, 64, 2048, 128], dtype=torch.int32)
lengths = torch.stack(
    [torch.minimum(raw[r : r + 1], torch.tensor(positions[r % BS] + 1, dtype=torch.int32)) for r in range(T)]
).reshape(T)
logical = torch.full((T, K), -1, dtype=torch.int32, device=DEV)
for r in range(T):
    pos = int(positions[r % BS])
    n = int(lengths[r])
    logical[r, :n] = torch.arange(pos - n + 1, pos + 1, device=DEV).to(torch.int32)

phys_ref = convert_kv_index_ref(logical.view(T, 1, K), PAGE, lengths.view(T, 1), tables)
logical_k = logical.clone()
convert_kv_index(
    logical_k.view(BS, W, K), PAGE, lengths.view(BS, W), tables
)
ok = torch.equal(logical_k.view(T, K), phys_ref.view(T, K))
check("step1 physicalization: kernel == torch ref", ok)

# ---------------------------------------------------------------- step 2
q = (torch.randn(T, H, DV, device=DEV) * 0.3).to(torch.bfloat16)
scale = DV**-0.5
out = dsv41_flashmla_decode(
    q,
    k_cache=buf.view(torch.uint8),
    indices=logical_k.view(T, 1, K).contiguous(),
    topk_length=lengths.to(DEV),
    extra_k_cache=None,
    extra_indices=None,
    extra_topk_length=None,
    sinks=None,
    softmax_scale=scale,
    live_rows=None,
)

# torch reference on the same quantized pool
deq = torch_dequant(buf, torch.arange(POOL_ROWS, device=DEV)).float()  # [rows, 512]
out_ref = torch.zeros(T, H, DV, device=DEV)
for r in range(T):
    n = int(lengths[r])
    sel = logical_k[r, :n].long()
    keys = deq[sel]  # [n, 512]
    scores = torch.einsum("hd,kd->hk", q[r].float(), keys) * scale
    probs = torch.softmax(scores, dim=-1)
    out_ref[r] = probs @ keys
adiff = (out.float() - out_ref).abs().max().item()
rel = (out.float() - out_ref).norm() / out_ref.norm().clamp_min(1e-6)
check("step2 attention: FlashMLA == torch reference (window-only K=2048)",
      adiff < 0.05 and rel.item() < 0.02,
      f"max_abs={adiff:.5f} rel={rel.item():.5f}")

print()
print("repro4", "ALL PASS" if not FAILURES else f"FAILED: {FAILURES}")
