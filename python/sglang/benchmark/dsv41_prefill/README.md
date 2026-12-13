# DeepSeek-V4.1-Flash Prefill on Ascend 950

This directory provides two benchmark entry points for a single Linux aarch64 host with eight Ascend 950DT cards, host CANN 9.3.0, ATB, Python 3.12, and torch/torch-npu 2.13.0. The development container must expose the host driver, toolkit and model weights. `prepare` builds the pinned DeepGEMM-Ascend revision with GCC 13. The release build uses the default toolchain headers. During `prepare`, the host JIT warmup touches NPU 0. Set `DEVICE_JIT_GCC11=1` only on a system that requires the GCC 11 headers for device JIT.

`offline` runs the native AscendOps baseline through the SGLang Scheduler. `serve` and `bench_prefill.py` compare AllGather and the DeepGEMM provider on the fixed Prefill HTTP path. Both use real routing and 32 static expert replicas. An eight-card CANN 9.3.0 release run of the native 4K offline preset completed 80 requests and processed 327,680 new tokens in 10 measured steps. The fixed-seed DeepGEMM HTTP comparison is a separate validation.

## Prepare

```bash
git clone --filter=blob:none --single-branch --branch draft/randgun-dsv41-prefill-benchmark https://github.com/AkiYangDev/sglang.git
cd sglang
```

The native offline sweep runs from the benchmark branch. The DeepGEMM HTTP comparison requires the provider from [randgun/sglang #41](https://github.com/randgun/sglang/pull/41). While #41 is under review, merge its branch into your local benchmark checkout before running `prepare`.

```bash
git fetch origin refs/heads/draft/randgun-deepgemm-prefill
git merge --no-edit FETCH_HEAD
```

Run the setup from the benchmark directory.

```bash
cd python/sglang/benchmark/dsv41_prefill
export MODEL_PATH=/models/DeepSeek-V4.1-Flash-1017  # replace with the mounted checkpoint
bash repro.sh preflight > env.json
bash repro.sh prepare
```

`prepare` checks out a detached worktree at the current SGLang commit, applies the CANN 9.3 mHC compatibility patch there, and prepares pinned operator dependencies. The DeepGEMM worktree gets the `late-weight-dense` patch and `cann93-release-syrk`, which adapts the `aclnnGemmSyrkGetWorkspaceSize` call to the CANN 9.3.0 release signature (it grew an `int8_t cubeMathType` argument). The CANN adapter is a separate Release asset with a pinned SHA-256. The script downloads it with authenticated `gh`, or reads it from `CANN93_ADAPTER_TGZ`. This Release requires access to the artifacts repository. [CANN adapter](https://github.com/AkiYangDev/profiling-artifacts/releases/tag/dsv41-pr41-cann930-repro)

Set `ASCEND_RT_VISIBLE_DEVICES` when the eight cards are mapped differently. For CPU binding, set `P8_CPU_LAYOUT` to eight semicolon-separated, non-overlapping 12-CPU ranges in logical rank order. The launcher uses the existing CPU mask when `P8_CPU_LAYOUT` is unset. Use `CANN_RUNTIME_HOME`, `CANN_TOOLKIT_ENV`, `DEEPGEMM_GIT_REMOTE` or `WORK_DIR` to select site-specific paths or mirrors.

## Offline Prefill sweep

```bash
bash repro.sh offline-check 4096 --out results/check-4k
run=$(date +%Y%m%d-%H%M%S)
bash repro.sh offline 4096 --out "results/$run-4k"
cat "results/$run-4k/result.json"

for chunk in 2048 8192 16384 32768; do
  bash repro.sh offline "$chunk" --out "results/$run-$chunk"
done
```

The argument is the new-token budget per attention-DP rank. Each request has 131,072 input tokens, including 126,976 cached tokens and 4,096 new tokens, and ends at the first output token. At 2K, one suffix takes two steps. At 8K/16K/32K, each rank fills a step with two/four/eight 4K suffixes. The 2K and 4K baselines use AllGather. Larger points use native AllToAllV. Each case must sustain the configured new-token budget in the measured window. The 4K point expects 10 measured steps, 80 completed requests and 327,680 new tokens.

Optional profiling collects fresh work after the measurement window.

```bash
bash repro.sh offline 4096 --profile-bursts 2 --out "results/$run-4k-profile"
```

`plan.json` and `effective.json` record the launch configuration. Plot `input_tps_per_card` against `mean_common_step_ms`. DeepInfer's official curve uses the same request geometry and chunk budgets. It forces balanced routing, forks cached prefixes, uses 140-token replay and computes a window from completed engine steps with LB-flush intervals excluded. The SGLang offline baseline uses model routing, actual Radix cache hits and common wall time from admission to device synchronization. [DeepInfer reference sweep](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/examples/README.md#npus-ascend-950)

## AllGather and DeepGEMM on the fixed Prefill worker

Start each arm in a separate process. Run its client in another terminal from this directory. The direct one-token Prefill endpoint computes a real first token without a separate Decode worker.

```bash
bash repro.sh check native
bash repro.sh serve native
# client terminal
python3 bench_prefill.py --provider cann --out native.json
```

Stop the native worker, then start the DeepGEMM arm.

```bash
bash repro.sh check deepgemm
bash repro.sh serve deepgemm
# client terminal
python3 bench_prefill.py --provider deepgemm --out deepgemm.json
python3 compare.py native.json deepgemm.json
```

A second native run provides an A/A comparison. Pass its result via `--native-repeat`. Client latency and common burst time are HTTP measurements. Report them separately from offline Scheduler results.
