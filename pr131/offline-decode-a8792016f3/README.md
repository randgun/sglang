# DSV4.1 Flash offline Decode profile

The archives contain an uninterrupted CPU and NPU profiling window for each of the eight ranks on one Ascend 950DT node. Capture covers synchronized scheduler iterations 121–136, with 16 DRAFT and 16 VERIFY spans at BS=8 per rank. The capture omits startup, prefill and the warm-up window.

| Setting | Value |
|---|---|
| Source | randgun dsv41-perf-1202 at a8792016f3 |
| Model | DeepSeek-V4.1-Flash-1017, FP8 |
| Topology | One node, TP=attention DP=EP=8, BS=8 per DP |
| Input / acceptance | 1024 tokens, fixed simulated acceptance length 4 |
| Decode | Offline Engine, static DSpark width 6, FlashMLA, full Decode graph |
| Metadata | PR #115 dual-stream ON, PR #131 fusion ON, static Verify SWA request-window Triton fusion ON |
| Capture | Ascend profiler Level1, CPU and NPU, tensor shapes enabled |
| Runtime | PyTorch 2.13.0+cpu, torch_npu 2.13.0, CANN 9.3 |

Each archive includes the complete `trace_view.json` for its rank, `kernel_details.csv`, and the additional exported operator and communication reports listed in `profile-summary.json`. Extract the archive and open `trace_view.json` in Perfetto or MindStudio Insight. `SHA256SUMS` records the archive checksums.

Hostnames and absolute benchmark paths have been normalized. Event timestamps, device stream and task IDs, operator names, shapes, and durations are preserved. Device timing from this run includes profiler overhead.
