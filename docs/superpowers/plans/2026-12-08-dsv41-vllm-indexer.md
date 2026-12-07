# DSV4.1 vLLM indexer alignment implementation plan

**Goal:** Align the current P03 indexer with the BS8 vLLM baseline and remove
the measured KV gather/scatter overhead on this branch.

**Architecture:** Use the same DeepGEMM paged MQA / DeepSelect operators as
vLLM-Ascend `d5b83dd35b76a0a30457439ad1f1e5eadf328042`. Vendor its pinned
DeepInfer candidate kernels unchanged. Adapt SGLang request ownership, reserved
slots and graph lifecycle at the runtime boundary. Fuse SGLang request-window
row transfers without changing KV bytes or ring ownership.

**Tech stack:** PyTorch, DeepGEMM-Ascend, DeepSelect, TileLang-Ascend, Triton-Ascend,
cannbot-arena-net-ops 0.3.0 / cannbotdsl 0.8.2.

## Evidence and contracts

- BS8 is a profiler artifact, with a source directory named `dsv41-d5b83dd-ep64`.
  The issue-linked vLLM PR names that validated baseline; its source is available.
- P03 is active in the supplied SGLang trace. Compare per target cycle: SGLang
  has 5 cycles, vLLM has 133, both with 32 target query rows. Context capacities
  and whole-model execution differ, so totals do not establish a speedup.
- Candidate reduction must force the last valid block to positive infinity,
  clamp other scores as upstream does, and retain DeepSelect alignment.
- Primary top-k is unsorted; candidate block IDs are sorted by logical index.
- Sparse metadata owns a gathered K snapshot: FIRST once, REUSE for consumers
  of the same source and candidates within one forward. Every new forward and
  capture builds FIRST again; a cache source change cannot reuse the snapshot.
- BS8's C2 uses the ordinary combined page format, not the later blocked
  companion. Select that ABI and remove its extra runtime allocation/copy.
- Request-window transfers preserve zero/sink rows, tags, graph addresses,
  and per-layer preparation state. NPU kernel results require hardware validation.
- Keep the existing P03 feature switch; implement on the current branch.
- Use the pinned staged-BF16 QW entry. Share normalized Q-LoRA's MXFP8 pair
  with the main Q projection. Prepare NZ copies after quant finalization,
  before graph capture; use the existing derived-cache gate for online updates.
- The main fused QKV ABI does not expose Q-LoRA. QW-capable indexer layers
  use the ordinary main projection; full-layer performance needs measurement.
- Match vLLM's staged BF16 index-K projection/norm/RoPE and exact MXFP4
  rounding, with quantization and native DATA/SF scatter in one launch.

## Tasks

- [x] Candidate kernels: copy pinned DeepInfer source and license, add lazy
  wrappers and CPU oracles, verify latest-block/tie/padding behavior; connect
  candidate reduction, compact lengths and index restoration to the wrappers.
- [x] MQA runtime: use native combined C2 pages, share sparse FIRST/REUSE state
  with an explicit source identity, align primary top-k ordering, and limit
  page-row preparation to referenced pages. Regress changed candidates, source
  identity, graph warmup/capture reset and chunked prefill.
- [x] KV: remove C2 blocked allocation, budget and wire-layout advertisement;
  fuse history read and commit into one row-copy launch each, with tag writes
  folded into commit. Regress bitwise row bytes, invalid history, sink conflicts
  and noncontiguous slot vectors.
- [x] QW: fixed vendor loader, final-layout weight preparation, shared MXFP8
  input, explicit scaled-weight contract, and reachable runtime dispatch.
- [x] Index-K: preserve pinned Triton quantization/store body and adapt flat
  slots in-kernel; verify rounding boundaries and cache page bytes.
- [x] Verification: CPU contract tests, vendored-source parity, registry/lint,
  hardware numerical/graph/performance harness, and a reproducible trace report
  with kernel, overlap and fusion tables. Report local and NPU evidence separately.

## Local verification result

- 78 CPU tests and 44 subtests passed with optional-package imports isolated.
- 13 pool/PD checks and 3 actual request-window integration checks passed in
  CPU harnesses; some PD assertions overlap the main suite.
- Candidate source bytes match the pinned SHA256. K-writer arithmetic matches
  the pinned AST after the documented flat-slot parameter/address adaptation.
- P03 CPU helper scenarios and 14 window-copy scenarios passed. Registry
  metadata/lazy imports, Python ASTs, Ruff, isort and diff whitespace passed.
- Ascend compilation, numerical parity, graph replay and performance have not
  been run on this macOS host. Hardware scripts are included for those checks.

## Sources

- https://github.com/AkiYangDev/sglang/issues/7
- https://github.com/vllm-project/vllm-ascend/pull/24482
- https://github.com/linfeng-yuan/vllm-ascend/tree/d5b83dd35b76a0a30457439ad1f1e5eadf328042
- https://github.com/deepseek-ai/DeepInfer/blob/a679bb86ce36e883a98a97733492b686e5b9a08e/deepinfer/model_executor/layers/tilelang_ops/asc/candidate_blocks.py
