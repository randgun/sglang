# A5 V4.1 Flash: combined prefill experiment

All switches default to **off**. Run the same checkpoint, topology, load and
benchmark command, in a fresh process for each run. The wrapper affects only
the six switches introduced in this PR:

```bash
# From the repo root. bench-2k.sh and bench-32k.sh are your existing recipes.
runner=scripts/sglang_cann93_benchmark/prefill_candidates.sh
bash "$runner" baseline -- bash bench-2k.sh
bash "$runner" all      -- bash bench-2k.sh
bash "$runner" baseline -- bash bench-32k.sh
bash "$runner" all      -- bash bench-32k.sh
# If attribution is needed, e.g. all six minus Q/KV overlap:
bash "$runner" all-minus-overlap -- bash bench-2k.sh
```

Wrap the process that **launches the inference workers**, not just an HTTP
load generator. If benchmarking a resident service, restart the service for
each combination. The wrapper also accepts a single name from the table.
It does not enable parent features such as MegaGate or switch graph modes.
For a gate comparison, verify that **both** launches use
`SGLANG_OPT_DEEPGEMM_MEGA_GATE=1`,
`SGLANG_NPU_EXPERIMENT_DEEPGEMM_PREFILL_TILING=1` and the same
AscendOps/DeepGEMM DP8/EP8 configuration. For the mHC comparison, both
launches should leave `SGLANG_MHC_IMPL` unset (an explicit choice wins).

| Name | Actual change | Where to look in a trace |
|---|---|---|
| `woa` | Full-length MQSMLA BF16 output: inverse RoPE, group-32 MXFP8 and MN-major scales in one Triton launch before the existing WoA einsum. No change to MQSMLA itself. | `_dsv41_inverse_rope_mxfp8_mn_major`; same projection GEMMs. Guard: 2,048–32,768 physical rows, H64/G8, matching rotary layout, not a bounded replay tail. |
| `mhc` | In large **eager** batches, try the packaged Recipes `npu_hc_pre_v2` when the normal MegaMHC handoff cannot cover a materialized boundary. Preserve previous-layer mix and current-layer coefficients. | HcPre rather than the standalone premix chain. Requires ≥16,384 physical rows, BF16/H5120 and the CANN 9.3 Recipes entry in the installed sgl-kernel-npu. Absent package: fallback, **not** a successful test of this candidate. |
| `gate` | Run the existing BF16 MegaGate in tiles when local rows exceed capacity. Keep logical route IDs and weights alive for the existing fenced EP dispatcher. | Multiple MegaGate calls instead of router linear + top-k. Requires `SGLANG_OPT_DEEPGEMM_MEGA_GATE` and an active AscendOps DeepGEMM tiled prefill dispatcher. The number of routed experts remains 384; test real routing as well as 384+32 physical placement. |
| `overlap` | Run head-1 KV norm/RoPE on a side stream while main computes Q-B. Both projection GEMMs stay on main; main waits before the cache write. | Separate stream for KV norm/RoPE overlapping Q-B. Ordinary full-length MQSMLA extend ≥1,024 rows; not CP or bounded tail. Check actual device overlap, not just host launch order. |
| `qnorm` | Fuse Q-LoRA RMSNorm, BF16 rounding and OCP MXFP8 activation quantization for the native Q-B linear. Also return the normalized BF16 rows for existing consumers. | `_rmsnorm_mx` replacing norm + native input quant; requires the native K32 projection path and width 1,280. |
| `index-qw` | Eligible C1/C2 index-source layers share the main Q-B activation quantization with indexer Q-B. Preserve the existing indexer weights, BF16 RoPE, OCP FP4, scores and top-k. | Two Q-B projections, one activation quantization. Intentionally **not** vLLM's whole QW prologue: its FP4 scale / intermediate rounding contract differs. No reuse across an eager graph break. |

## What to validate in one allocation

1. With real routing (no forced load balance), compare the same token IDs,
   cache hit lengths, per-step top logits and greedy outputs against baseline.
   Exercise a short tail, a mixed-length batch and two replays with different
   input data. Check correctness again with 384+32 physical expert placement.
   For single-device numerical checks, run the matching
   `test/manual/dsv4/check_a5_*.py` from this PR with `PYTHONPATH=python`.
2. For throughput, preserve the original DP8/EP8 routing/graph settings and
   128K context, 124K cached, 4K uncached. Measure both 2K and 32K. Record
   steady-state uncached input tokens/s, TTFT and worst-rank peak memory.
   Use the same warm-up, seed and request count; exclude JIT/capture cold start.
3. Check which rows in the table actually ran. A 2K local batch does not test
   a 16K-only mHC boundary. A graph-only run cannot measure an eager-only
   path. Report a missed dispatch as **not exercised**, not zero benefit.
   If all-on regresses, use `all-minus-NAME` before drawing conclusions from
   per-kernel times: a removed kernel need not shorten the critical path.
