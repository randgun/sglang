# DSV4.1 verify profiling for randgun/sglang #115

The device runs use benchmark base `991566b4c61c22ccf9b652e553be900aeda4960c` plus the experimental metadata patch, on one 8 × Ascend 950DT node with full decode ACL Graph and DSpark. Each measured request completes 96 target verifications with 8,192 input and 384 output tokens. The figures show representative rank 0 replays from the first paired group.

| Comparison | C8 | C32 |
| --- | --- | --- |
| Serial metadata with dual-stream OFF → late dual-stream ON | [Trace](c8-serial-vs-late-dual-stream.png) | [Trace](c32-serial-vs-late-dual-stream.png) |
| Late dual-stream launch → continuous QLI/QSLI on the side stream | [Trace](c8-late-vs-early-dual-stream.png) | [Trace](c32-late-vs-early-dual-stream.png) |

The first comparison toggles `SGLANG_NPU_DSV41_VERIFY_METADATA_MULTI_STREAM` on the same code. In the second comparison, both arms enable dual-stream and retain the first-indexer join. All timelines use the verify replay launch as time zero. The OFF/ON figures also show a zoom aligned at the first QKV GEMM. The late/early figures mark the side-stream wait and the ready lead before the first indexer.
