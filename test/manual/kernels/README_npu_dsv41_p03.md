# DSV4.1 Ascend P03：对齐 BS8 vLLM indexer

基于当前 `codex/main-latest-20261208` 分支的 `1dba8d8fefa9` 改造；其基线为
`origin/dsv41-perf-1202` 的 `7809a7537fd0`。

BS8 是 profiler 导出目录。其 manifest 指向 `dsv41-d5b83dd-ep64`，
[issue #7](https://github.com/AkiYangDev/sglang/issues/7) 引用的
[vLLM PR #24482](https://github.com/vllm-project/vllm-ascend/pull/24482)
也指定该验证基线。本版以
[vLLM-Ascend d5b83dd35](https://github.com/linfeng-yuan/vllm-ascend/tree/d5b83dd35b76a0a30457439ad1f1e5eadf328042)
的算子与数据契约为准。

## Profile 结论

设备任务耗时按 target 周期归一化，单位为 μs；SGLang 有 5 轮，vLLM 有 133 轮。
两者 target query 都为 32 行，EP/通信拓扑不同。下表是改造前的测量。

| 阶段 | 当前分支旧实现 | BS8 vLLM | 本版改动 |
|---|---:|---:|---|
| candidate block max | 1915.370 | 11.687 | 原样接入 pinned TileLang，按有效长度调度 |
| sparse metadata | 126.138，4 次 | 24.268，1 次 | 同源消费者共享 FIRST/REUSE |
| sparse MQA | 102.173 | 82.508 | 复用首次 gather 的 K 快照 |
| request-window 搬运 | 681.336，200 次 | 无同形状显式窗口复制 | 每层 history/commit 由 5 次合为 2 次 |

完整 kernel、host/overlap 和融合三表见
[性能分析报告](REPORT_dsv41_vllm_indexer.md)。新实现的 NPU 耗时需要重新采集。

## 实现范围

- **候选处理**：原样保留 DeepInfer `a679bb86` 的 TileLang 源码。末个可见 block
  分数强制为 `+inf`，其余分数限制为 BF16 有限最大值；score 行跨度为 1024 字节，
  count 分配按 4 行对齐。先发布候选，再选当前层 token；token top-k 不按索引排序，
  candidate IDs 为升序有效前缀和 `-1` 尾部。索引恢复直接写回 top-k 输出。
- **Q/权重前处理**：调用 `cannbot-arena-net-ops==0.3.0` 的
  `ops.indexer_prologue_qw_vllm`，保持其 staged BF16、FP32 RoPE 系数和 MXFP4
  量化边界。QW 输出权重已含 softmax/head scale，输入准备不再重复缩放。
  NZ 权重在量化 finalization 完成后准备，原权重参数保留。主 Q 投影和 QW
  共享一份 MXFP8 Q-LoRA，不重复量化。
- **实际 dispatch**：当前 profile 使用的主 QKV 融合只导出 `index_q_b`，不导出
  QW 所需的 normalized `q_lora`。对 QW 准备成功的 indexer 层，改走普通主投影，
  使本配置实际执行 vLLM QW；其他层继续原路径。上机必须一起比较主投影、indexer、
  attention 的总耗时，不能只比较新 QW kernel。形状/量化布局不支持 QW 的层，
  或显式传入已投影 `index_q_b` 的调用，使用原前处理。
- **MQA/K gather**：使用相同 DeepGEMM dense/sparse paged MQA 和 DeepSelect。
  同一 forward、同一 K source/candidate 集合只创建一次 sparse metadata；首次
  consumer 执行 FIRST gather，其后执行 REUSE。每次新 forward/warmup/capture
  重建状态；producer/consumer 的 cache、page table、length 地址必须一致。
  长 prefill 的页表计划超过 16 MiB 或 K 快照估算超过 128 MiB 时，逐块创建 FIRST。
- **C1/C2 cache**：都直接读取 `[page DATA | page SF]` combined 布局。移除 C2
  blocked companion 的分配、写入、预算和 PD 记录。独立 blocked helper 仅保留
  给历史 microbenchmark。Index-K 按 vLLM 顺序执行 BF16 投影、norm、RoPE，
  随后在同一个 kernel 内执行 MXFP4 量化和 DATA/SF scatter，保留其 lower-code
  tie 和负数下溢零的符号。Flat slot 在 kernel 内解码，无独立地址转换算子。
- **KV window**：历史 KV 由源行直接复制到 workspace；提交时在一次 kernel 中
  复制 payload 并写 tags。无中间 `index_select` 张量。按字节搬运，保留 FP8/BF16
  位模式、sink 分块顺序、历史有效性和每层 prepared 状态。
- **SGLang metadata**：保留 packed query、reserved slots、因果位置和图生命周期
  适配；页表只初始化实际使用的 final-length 前缀。vLLM 原算子与 SGLang 的请求
  管理在此衔接。

现有 C2 fused projection 保持原实现：BF16 双权重打包 GEMM、FP32 输出和
projected compressor。它不属于本次 indexer 对齐的改动。

## 使能与依赖

使用原有 A5/950 服务启动命令，加：

```bash
export SGLANG_OPT_NPU_DSV41_DEEPINFER_INDEXER=1
# 现有 C2 compressor 优化可独立开启：
export SGLANG_OPT_NPU_DSV41_C2_FUSED_PROJECTION=1
```

无新增开关。关闭 indexer 开关并重启可恢复原 CANN indexer；窗口搬运融合独立生效。
启用该开关时，PD 两端
需要本版相同代码和缓存布局并一起重启；旧 blocked 版本的 wire layout 不兼容。

使用已有 A5 CANN、torch_npu、Triton-Ascend、TileLang-Ascend 和 sgl-kernel-npu，
配套版本如下：

- [DeepGEMM-Ascend v0.1.6 / fd5d22d](https://github.com/deepseek-ai/DeepGEMM-Ascend/commit/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7)
- [DeepSelect bfa4507](https://github.com/deepseek-ai/DeepSelect/commit/bfa4507d935f17ebfc3d0f00ff7d3c9a4d0e5c18)
- [DeepInfer candidate a679bb86](https://github.com/deepseek-ai/DeepInfer/blob/a679bb86ce36e883a98a97733492b686e5b9a08e/deepinfer/model_executor/layers/tilelang_ops/asc/candidate_blocks.py)，已随本版 vendored。
- `cannbotdsl==0.8.2`、`cannbot-arena-net-ops==0.3.0`，与该 vLLM Dockerfile 一致。
  安装后必须能导入 `ops.indexer_prologue_qw_vllm`；普通 QW 入口的数值边界不同。
- Index-K writer 的量化主体来自同一 vLLM `d5b83dd35` 的
  `vllm_ascend/ops/triton/quantize_mxfp4_indexer.py`，flat slot 和 combined page
  地址适配已包含在本版。

```bash
pip install --extra-index-url https://repo.huaweicloud.com/ascend/repos/pypi/nightly \
  cannbotdsl==0.8.2 cannbot-arena-net-ops==0.3.0
```

本版使用 eager Prefill 和 graph Decode/Verify，CP=1、DCP=1；不要配置
`--cuda-graph-backend-prefill=breakable`。HiCache、KV host offload 不支持该布局；
PD Decode 使用 `--disaggregation-decode-retraction-backup none`。

QW 固定 Flash 形状：hidden 5120、Q-LoRA 1280、32 heads、head dim 128、RoPE 64，
FP8 E4M3 权重和 byte UE8M0 scales。Dense MQA 支持 4..64 heads（4 的倍数），
sparse 最多 32 heads；candidate block 为 8/16，候选容量填满 index pages，
最多覆盖 16384 compressed tokens。

此 Flash indexer 模式的 NZ 派生权重会被图捕获引用，在线权重热更由现有派生
缓存检查拒绝；更换权重需要重启服务。

## 验证命令

CPU 回归在完整 SGLang 开发环境运行：

```bash
PYTHONPATH=python python -m pytest -q \
  test/registered/unit/npu/attention/test_npu_dsv41_mqa.py \
  test/registered/unit/npu/attention/test_npu_dsv41_candidates.py \
  test/registered/unit/npu/attention/test_npu_dsv41_mqa_prepare.py \
  test/registered/unit/npu/attention/test_npu_dsv41_indexer_prologue.py \
  test/registered/unit/npu/attention/test_npu_dsv41_shared_q_lora.py \
  test/registered/kernels/ops/attention/test_ascend_candidate_blocks.py \
  test/registered/kernels/ops/kvcache/test_npu_dsv41_index_k_writer.py \
  test/registered/kernels/ops/kvcache/test_npu_request_window_copy.py \
  test/registered/unit/disaggregation/test_pd_kv_layout.py
```

A5 数值、图重放和微基准：

```bash
PYTHONPATH=python python test/manual/kernels/validate_npu_dsv41_p03.py \
  --benchmark --output /tmp/p03-indexer.json
PYTHONPATH=python python test/manual/kernels/validate_npu_dsv41_p03.py \
  --context 131072 --sample-rows 2 --benchmark --output /tmp/p03-indexer-long.json
PYTHONPATH=python python test/manual/kernels/validate_npu_dsv41_candidates.py \
  --output /tmp/p03-candidates.json
PYTHONPATH=python python test/manual/kernels/validate_npu_request_window_copy.py \
  --output /tmp/p03-window.json --profile-dir /tmp/p03-window-traces
PYTHONPATH=python python test/manual/kernels/validate_npu_dsv41_indexer_prologue.py \
  --rows 1 32 33 128 256 --output /tmp/p03-qw.json --profile-dir /tmp/p03-qw-traces
curl -fL https://raw.githubusercontent.com/linfeng-yuan/vllm-ascend/d5b83dd35b76a0a30457439ad1f1e5eadf328042/vllm_ascend/ops/triton/quantize_mxfp4_indexer.py \
  -o /tmp/vllm-quantize-mxfp4-indexer.py
PYTHONPATH=python python test/manual/kernels/validate_npu_dsv41_index_k_writer.py \
  --upstream-source /tmp/vllm-quantize-mxfp4-indexer.py --compare-old-fused \
  --output /tmp/p03-index-k.json
```

P03 脚本覆盖独立 FP4 参考、候选选择、有效页表前缀，以及两张 NPUGraph 交替
执行 FIRST→REUSE。回放中更新 KV、page table、长度、候选、Q 和权重，对照新建
FIRST 的结果。窗口脚本按 profile 中的 history1024、commit32、row528 形状
比较融合搬运和原 gather/scatter 链，覆盖 bytes/tags、sink 顺序和变化输入。
候选脚本单独测有效长度驱动调度及恢复索引。
QW 脚本比较完整 Q 侧前处理与 CANN 分解实现，记录数值误差、NZ 格式和图耗时；
另加 `--torch-compile` 可覆盖编译图的 NZ 权重格式保留。

CPU helper 模式：P03 使用 `--device cpu`，候选和 window 使用 `--cpu-check`。
这些模式不运行 NPU 算子，输出将其标记为未执行。本机 macOS 已运行 CPU 契约
回归和静态检查；NPU 编译、数值、图重放及性能验收留待 A5 执行。

本次本地结果：11 个测试文件共 **78 tests、44 subtests 通过**，通过隔离导入
绕过未安装的服务依赖。另有 13 项 pool/PD、3 项实际 request-window 集成检查
和 14 个 window CPU 手测场景通过；部分 PD 断言与主套件重叠。38 个 Python
文件的 AST、Ruff、isort、kernel registry/lazy import 与 diff 检查通过。

服务级复测需固定 checkpoint、并发、输入长度和通信拓扑，对照 indexer 开关
两侧的生成质量、ITL、吞吐、显存、PD 传输和 prefix reuse。用新的 profile 确认
候选归约、FIRST/REUSE、QW 和窗口搬运确实进入预期路径。
