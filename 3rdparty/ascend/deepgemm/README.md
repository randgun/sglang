# DeepGEMM-Ascend Shared Expert

DeepGEMM can fuse the single replicated MXFP8 shared expert into MegaMoE on Prefill and target Decode workers. The fusion requires a rebuilt DeepGEMM-Ascend extension and its matching device headers. Run the following in an Ascend build environment with PyTorch, torch-npu and CANN configured.

```bash
patch_dir=$(mktemp -d)
patch_ref=caba85df56cd583507adbe2ed346e6dffe41bc75
patch_url="https://raw.githubusercontent.com/AkiYangDev/sglang/$patch_ref/3rdparty/ascend/deepgemm"
curl -fLsS "$patch_url/late-weight-dense.patch" -o "$patch_dir/late-weight-dense.patch"
curl -fLsS "$patch_url/prefill-fusions.patch" -o "$patch_dir/prefill-fusions.patch"

git clone https://github.com/deepseek-ai/DeepGEMM-Ascend.git
cd DeepGEMM-Ascend
git checkout fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7
git submodule update --init --recursive
git apply "$patch_dir/late-weight-dense.patch"
git apply --include='*/mega_moe.hpp' --include='deep_gemm/mega/inference.py' "$patch_dir/prefill-fusions.patch"
python -m pip install --no-build-isolation .
```

`late-weight-dense.patch` provides the routed numerics used by the comparison. The second command selects the shared-expert changes from the archived vendor patch. Existing builds with the routed patch already applied can start from that command and rebuild.

## Prefill

Add these arguments to your DeepSeek V4.1 Flash PD Prefill worker command. Use one Ascend 950 node with eight NPUs, eager Prefill and static expert placement. Leave PP, CP, speculative decoding, role switching, EPLB, single-batch overlap and two-batch overlap at their defaults.

```bash
--disaggregation-mode prefill \
--tp-size 8 --attn-dp-size 8 --ep-size 8 \
--disable-prefill-cuda-graph \
--moe-a2a-backend ascend_ops \
--ep-dispatch-algorithm static \
--moe-ascend-ops-config '{"prefill":"fused_op","decode":"low_latency","fused_op_provider":"deepgemm"}'
```

The regular overlap scheduler can run with the fused Shared Expert. Add `--disable-overlap-schedule` for a synchronous comparison.

To additionally use MegaGate, set `SGLANG_OPT_DEEPGEMM_MEGA_GATE=1` before
starting the worker. The pinned DeepGEMM-Ascend source exports `bf16_mega_gate`.
If the installed build lacks this entry point, the worker uses the ordinary
router, logs a warning once, and still fuses the shared expert. The worker also
uses the ordinary router when a layer's batch exceeds
`SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK` (8,192 rows by default).

## Decode

Set `SGLANG_OPT_DEEPGEMM_DECODE_SHARED_EXPERT=1` on every Decode node before launching the worker. The
startup log reports `target_shared_expert=True` when fusion is selected.
Set the variable to `0` or unset it for the routed-only DeepGEMM baseline.
The local offline benchmark config selects DeepGEMM for both phases when
using `--moe-provider deepgemm`. Set the same variable to enable shared
fusion for its target model, including in a Prefill-only offline run.

```bash
export SGLANG_OPT_DEEPGEMM_DECODE_SHARED_EXPERT=1
```

Add these arguments to the PD Decode command. Use fixed worker roles, PP1/CP1
and static expert placement. TP, attention DP and EP must have the same size,
with matching TP and EP rank order. MegaMoE specializes its kernel for the
actual EP size. Use at least 2 and fewer than 256 ranks, and distribute the
physical routed experts evenly across them.

```bash
--disaggregation-mode decode \
--tp-size 8 --attn-dp-size 8 --ep-size 8 \
--disable-prefill-cuda-graph \
--moe-a2a-backend ascend_ops \
--ep-dispatch-algorithm static \
--moe-ascend-ops-config '{"prefill":"fused_op","decode":"fused_op","fused_op_provider":"deepgemm"}'
```

The shared-expert flag applies to the target. A DSpark draft using DeepGEMM
Decode keeps its own routed-only workspace on the same EP group. For DSpark4,
select the draft provider explicitly. The eight-NPU run used these settings:

```bash
export SGLANG_ENABLE_SPEC_V2=1
export SGLANG_RAGGED_VERIFY_MODE=static
```

```bash
--speculative-algorithm DSPARK \
--speculative-dspark-block-size 4 \
--speculative-num-draft-tokens 5 \
--speculative-draft-attention-backend ascend \
--speculative-moe-ascend-ops-config '{"prefill":"fused_op","decode":"fused_op","fused_op_provider":"deepgemm"}'
```

To use the CANN draft instead, replace the last argument with:

```bash
--speculative-moe-ascend-ops-config '{"prefill":"alltoallv","decode":"low_latency","fused_op_provider":"cann"}'
```

### Provider build for 28-AIC and POD Decode

Use [DeepGEMM-Ascend PR #37 at `58c227b`](https://github.com/baimangmang3/DeepGEMM-Ascend-public/pull/37/commits/58c227b6ff2ec1006cc86550c0b6f741d1d90bc7). This provider includes the [upstream MegaMoE core-count policy](https://github.com/deepseek-ai/DeepGEMM-Ascend/pull/55).

```bash
git clone --branch npu/sglang-decode-shared-post-scale https://github.com/AkiYangDev/DeepGEMM-Ascend.git
cd DeepGEMM-Ascend
git checkout --detach 58c227b6ff2ec1006cc86550c0b6f741d1d90bc7
git submodule update --init --recursive
python -m pip install --no-build-isolation --no-deps .
```

### Decode on 28-AIC Ascend 950DT

Configure the same core count across the EP group. MTE low-latency MegaMoE
defaults to 20 AICs on a 28-AIC device. The normal mode defaults to 28.
Set `SGLANG_NPU_DEEPGEMM_MEGA_MOE_NUM_AI_CORES=28` for a same-load A/B.
Unset it or use `0` for the provider default. If a POD topology is configured,
the worker checks all ranks before registration and uses MTE when a rank
exposes fewer than 32 AICs or a smaller count is requested.

MegaMHC selects a 24-AIC geometry on these devices. To opt into the single
MegaMHC + MegaGate launch for target Verify, set these variables before the
worker starts. That launch supports 32 rows per rank with 384 logical experts,
top-6, shared-expert fusion, and real non-hash text routing.

```bash
export SGLANG_OPT_DEEPGEMM_DECODE_SHARED_EXPERT=1
export SGLANG_OPT_DEEPGEMM_MEGA_GATE=1
export SGLANG_OPT_NPU_MHC_MXFP8_HANDOFF=1
export SGLANG_NPU_DSV41_MEGA_MHC_GATE=1
unset SGLANG_SIMULATE_UNIFORM_EXPERTS SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS
```

For DSpark3 this covers Target Verify at per-DP BS8. Use the fused symbol
`mega_mhc_gate_kernel` in the device profile as the hit marker. To check MegaMoE
core count, inspect the `mega_moe_impl` template arguments in the loaded JIT
source or the demangled device kernel symbol. The selected AIC count follows
the interleaved-weight flag. Validate the 512- and 1024-row buckets for MTE
separately from the 32-row gate fusion.

### POD/URMA Decode (opt-in)

For DeepSeek V4.1 Flash target Decode on eight Ascend 950 hosts with eight
NPUs each, use TP64, attention DP64, and EP64 with matching rank order, CP1,
384 logical routed experts, top-6, and the fused shared expert. The upstream
EP64 bucket policy applies when there are 384 physical slots. POD/URMA requires
32 active AICs on every rank and uses the provider built above.

Set `SGLANG_OPT_DEEPGEMM_DECODE_SHARED_EXPERT=1` and point
`SGLANG_NPU_DEEPGEMM_POD_TOPOLOGY` at the same JSON configuration on every
Decode worker. For EP64 the JSON has two arrays of 64 nonnegative integers listed in
EP rank order. `rank_hosts` identifies the host of each rank. `union_port_ids`
describes the physical Union-port mapping, in eight contiguous blocks of
eight ranks. Use values from the deployed topology for each array.

```bash
export SGLANG_NPU_DEEPGEMM_POD_TOPOLOGY=/path/to/pod-topology.json
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=1024
```

The row count is the per-rank MegaMoE input shape, including any graph padding.
For Verify width four, a per-DP batch of 128 requests gives 512 rows if it
lands in the 512-row bucket.

| Per-rank rows | EP64 Combine backend |
| --- | --- |
| 32, 64, 128, 256 | URMA V0 |
| 512, 1024 | URMA V5 |
| Other sizes, uneven or unavailable EP row counts, or unsupported topology | MTE |

For **EP32**, use four Ascend 950 hosts with eight NPUs each, TP32/DP32/EP32
with matching rank order, and the same model geometry and provider build.
Both 384 physical slots and layouts with redundant slots are supported. For
example, `--ep-num-redundant-experts 0` uses 384 slots, and
`--ep-num-redundant-experts 32` uses 416. Each physical layout must divide
evenly across EP ranks. The offline Decode launcher accepts
`EP_NUM_REDUNDANT_EXPERTS=0` or `EP_NUM_REDUNDANT_EXPERTS=32` and defaults to 32.
`rank_hosts` has 32 entries. V5 also requires 32 physical `union_port_ids`
in four contiguous blocks of eight. Add an `ep32_routes` object mapping
per-rank token row counts to `v0` or `v5`. For example, the following entry
can be added to the topology JSON alongside the actual rank mappings:

```json
"ep32_routes": {"32": "v0", "64": "v0", "128": "v0", "256": "v0", "512": "v5", "1024": "v5"}
```

This example is a candidate for A/B testing on EP32. EP32 uses MTE when
`ep32_routes` is absent or empty, when a bucket is missing from the map, or
when the ranks disagree on the input row count. For EP64 with redundant slots,
set `ep64_routes` explicitly using the same format. Keep the number of redundant
slots the same in both arms of a Combine A/B.

For an active MXFP8 handoff, MegaMHC selects the destination before writing
the activation and its scales. MegaGate and MegaMoE reuse that workspace for
the same rows, including V5. Check the replay trace for the selected Combine
kernel and verify that staging does not add a second activation quantization
or copies of the activation and scales into that workspace.

Rank 0 logs `DeepGEMM POD Decode launch backend=v5 rows=512` on the first
host launch for that backend and shape. For graphs this can be the capture
launch. Use the replay trace to check the measured steps. To get an MTE
control, restart with the same provider, model and graph buckets and leave
`SGLANG_NPU_DEEPGEMM_POD_TOPOLOGY` unset.
