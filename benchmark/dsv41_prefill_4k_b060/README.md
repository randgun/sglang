# DeepSeek-V4.1-Flash · 950DT 4K Prefill 最佳实测

这个目录复现 **21,589.68 新算 tokens/s/卡** 的同步离线 Prefill。它收录启动脚本、SGLang 补丁、DeepGEMM 差分、Indexer AICPU 源码和两轮结果。复现脚本在独立 checkout 上加载 CANN 9.2 B060 的代码。当前分支的 DeepGEMM provider 见 [#41](https://github.com/randgun/sglang/pull/41)，CANN 9.3 复现见 [#43](https://github.com/randgun/sglang/pull/43)。

| 实验 | 每卡新算 tokens/s | 八卡共同墙钟 ms/步 | 离线首 token P50 | 完成请求 |
| --- | ---: | ---: | ---: | ---: |
| `p27-uniform-meta` | **21,589.68** | **189.720** | 189.679 ms | 192/192 |
| `p27-meta-holdout` | **21,526.08** | **190.281** | 190.210 ms | 192/192 |

两轮均为单机 8× Ascend 950DT，V4.1-Flash-1017、Attention DP8 / EP8 / CP1。每条请求 131,072 输入，126,976 真命中，4,096 新算，输出 1 个 token。两轮分别用不同的随机种子、固定 384+32 静态专家和模拟轮转路由，启用 128-token bounded replay，关闭动态 EPLB、DSpark 和调度重叠。首 token P50 是正式窗口内 80 条请求的离线引擎指标。

- [完整改动说明](CHANGES.md)逐项列了入口、机制、生效条件和已有对照。
- [补丁文件清单](PATCH_FILES.tsv)列出三份 patch 的每个文件及增删行数。算子侧源码直接在包内查看。
- `evidence/4k-reported.json` 包含两轮汇总。从 [历史证据 ZIP](https://github.com/AkiYangDev/profiling-artifacts/releases/download/dsv41-950dt-p8-best-4k-20261202/dsv41-950dt-prefill-sweep-evidence.zip) 解压逐卡记录后，用 `python3 -B verify_results.py /path/to/extracted-evidence` 可在无 NPU 环境复算。文件的 SHA-256 为 `8fdc7510a44aa25ee4d519dd91ae47af632d86f529d5eeb71c3c38d67d3cb0de`。

## 复跑

使用与参考实测配套的 Linux aarch64 容器、8 张空闲 Ascend 950DT、CANN **9.2 B060**、Python 3.12、匹配的 ATB、PyTorch/torch-npu 2.13、`sgl_kernel_npu` 和 CANNBotDSL。模型权重和 CANN 依赖由运行环境提供。若 elfutils 动态库装在配套的独立目录，设置 `ELFUTILS_LIBDIR`。当前入口使用 `run.sh` 中的 CANN 与 ATB 安装路径。

从 [原复现 ZIP](https://github.com/AkiYangDev/profiling-artifacts/releases/download/dsv41-950dt-p8-best-4k-20261202/dsv41-950dt-prefill-sweep-repro.zip) 取出实测的 DeepGEMM-Ascend 扩展、配套头文件和 AICPU 动态库。下载需要归档读权限。`restore_runtime.py` 核对整个 ZIP 的固定 SHA-256，再将这些文件解到本目录的运行时路径。DeepGEMM 源码改动相对固定版本 `fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7` 记录在 [deepgemm-b060.patch](deepgemm-b060.patch)。

从仓库根目录开始，在同一个 Bash 会话里准备依赖和固定的 SGLang checkout。如果已经有原 ZIP，把它放在 benchmark 目录即可。

```bash
set -eo pipefail
cd benchmark/dsv41_prefill_4k_b060
KIT="$PWD"
ARTIFACT=dsv41-950dt-prefill-sweep-repro.zip
if [ ! -r "$ARTIFACT" ]; then
  gh release download dsv41-950dt-p8-best-4k-20261202 \
    --repo AkiYangDev/profiling-artifacts --pattern "$ARTIFACT"
fi
python3 -B restore_runtime.py "$ARTIFACT"
export SGLANG_SRC="$KIT/work/sglang"
export MODEL_PATH=/models/DeepSeek-V4.1-Flash-1017
test -r "$MODEL_PATH/config.json"
mkdir -p "$KIT/work" "$KIT/logs"
git init -q "$SGLANG_SRC"
git -C "$SGLANG_SRC" fetch --depth=1 https://github.com/randgun/sglang.git \
  e9e9bbfbfd6d6d01401426f2123c542bce17dc2b
git -C "$SGLANG_SRC" checkout -q --detach FETCH_HEAD
for patch in b060-base.patch reader-offline.patch source-graph.patch; do
  git -C "$SGLANG_SRC" apply --check "$KIT/$patch"
  git -C "$SGLANG_SRC" apply "$KIT/$patch"
done
npu-smi info -t topo -i 0
awk '/Cpus_allowed_list/ {print}' /proc/self/status
```

按实际 NPU 可见顺序把 `P8_CPU_LAYOUT` 填成八组互不重叠的连续 12 CPU 编号。每组从相应卡的本地 CPU 亲和范围内选取，并且要在容器 cpuset 内。以下取值对应原测试机。换机时替换这一行。

```bash
export P8_CPU_LAYOUT='144-155;156-167;48-59;60-71;72-83;84-95;168-179;180-191'
bash run.sh 4k --model "$MODEL_PATH" --plan > logs/4k-plan.json
bash run.sh 4k --model "$MODEL_PATH" --check > logs/4k-effective-check.json
run_dir=$(mktemp -d "$KIT/runs-4k.XXXXXX")
bash run.sh 4k --model "$MODEL_PATH" --out "$run_dir/best" 2>&1 | tee logs/4k.log
bash run.sh 4k-repeat --model "$MODEL_PATH" --out "$run_dir/repeat" 2>&1 | tee logs/4k-repeat.log
```

`--check` 核对实际加载的六个 SGLang 源文件 SHA 和生效参数。实际跑分使用八个离线 scheduler worker，每个 worker 先构建本地前缀再测后缀。看新结果中的 `prefill_tokens_per_s_per_npu_all_ranks`，共同步时也可用 `4096 × 1000 / 吞吐` 还原。`result.json.prefill_step_ms` 是 DP0 单 rank 步时。独立复测用 `4k-repeat` 的另一组输入种子。复现时需关注每层 MegaMoE 首调校验、缓存命中计数和每个 rank 的退出状态。

两轮成绩来自 B060 的历史实机。此目录保留 `4k` 和 `4k-repeat` 两条原始入口、两组输入和原计量逻辑，并通过已归档逐卡记录复算。当前 PR 的验证范围是源码和实际加载哈希核对、启动计划及离线统计。 [原实验说明](https://github.com/AkiYangDev/sglang/issues/2)
