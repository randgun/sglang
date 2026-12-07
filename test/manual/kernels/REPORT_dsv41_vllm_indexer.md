# DSV4.1 indexer / KV profiler 对比

P03 已经运行。SGLang trace 同时出现 `_prepare_mqa_inputs`、DeepGEMM dense/sparse MQA、1024×5120 packed BF16 GEMM、`_pool_c2` 和 `_write_c2_tail`。首要热点是候选块归约 `_scores_and_bounds`：1,915.370 μs/轮，占本次 op_statistic 设备计算时间的 10.861%。其次是请求窗口的五次 gather/scatter：681.336 μs/轮。

本报告使用 `.agents/skills/llm-torch-profiler-analysis`。统一解析器对 Ascend 导出的 `trace_view.json` 未识别出 GPU kernel（缺少 CUDA 的 category/stream 字段），因此改用 `kernel_details.csv` 和原始 trace 的 CANN / Ascend Hardware 事件。所有时间单位均为 μs；总时间为设备任务 duration 累加。端到端时延需要单独测量。

vLLM 文件包含 133 个完整周期，SGLang 包含 5 个；每个周期均有 3 个 C2 compressor、8 次 primary/token TopK。vLLM 自带 summary 的 132 是相邻周期标记之间的间隔数。两者都能观察到 Q 的 T=32、C2 padded output 的 T=24；vLLM 是 EP64，SGLang 元数据的 parallel group 是 32 ranks，本表据此比较算子阶段，整机吞吐需要在相同拓扑下复测。

## 1. Kernel table

分组用于定位同一阶段，不表示两边算子数学/缓存契约相同。全部原始 kernel 名称和 shape/dtype 分组见文末 JSON/CSV。用户指定 indexer、小算子与 KV 存储，因此这里保留低于 1% 的相关项。

| 阶段 | 框架 | 调用数 | 总 μs | 均值 μs | 次/轮 | μs/轮 |
|---|---|---:|---:|---:|---:|---:|
| candidate block max | sglang | 5 | 9576.852 | 1915.370 | 1 | 1915.370 |
| candidate block max | vllm | 266 | 1554.318 | 5.843 | 2 | 11.687 |
| token topk | sglang | 40 | 367.477 | 9.187 | 8 | 73.495 |
| token topk | vllm | 1064 | 6818.824 | 6.409 | 8 | 51.269 |
| candidate topk | sglang | 5 | 65.422 | 13.084 | 1 | 13.084 |
| candidate topk | vllm | 133 | 1856.127 | 13.956 | 1 | 13.956 |
| dense MQA logits | sglang | 20 | 663.573 | 33.179 | 4 | 132.715 |
| dense MQA logits | vllm | 532 | 20319.653 | 38.195 | 4 | 152.779 |
| sparse MQA logits | sglang | 20 | 510.865 | 25.543 | 4 | 102.173 |
| sparse MQA logits | vllm | 532 | 10973.620 | 20.627 | 4 | 82.508 |
| dense MQA metadata | sglang | 10 | 34.826 | 3.483 | 2 | 6.965 |
| dense MQA metadata | vllm | 532 | 2494.552 | 4.689 | 4 | 18.756 |
| sparse MQA metadata | sglang | 20 | 630.689 | 31.534 | 4 | 126.138 |
| sparse MQA metadata | vllm | 133 | 3227.623 | 24.268 | 1 | 24.268 |
| index row/page metadata (sglang) | sglang | 10 | 364.495 | 36.450 | 2 | 72.899 |
| C2 MQA rows (vllm) | vllm | 532 | 4481.249 | 8.423 | 4 | 33.694 |
| scale/weight/cache preparation (sglang) | sglang | 40 | 443.259 | 11.081 | 8 | 88.652 |
| fused index Q+weight prologue (vllm) | vllm | 1064 | 10389.637 | 9.765 | 8 | 78.118 |
| candidate compact lengths | sglang | 5 | 27.618 | 5.524 | 1 | 5.524 |
| candidate compact lengths | vllm | 133 | 1030.142 | 7.745 | 1 | 7.745 |
| candidate token restoration | sglang | 20 | 83.861 | 4.193 | 4 | 16.772 |
| physical index conversion (sglang) | sglang | 40 | 175.205 | 4.380 | 8 | 35.041 |
| shared-row index mapping (vllm) | vllm | 1064 | 4819.678 | 4.530 | 8 | 36.238 |
| index K epilogue/store (sglang) | sglang | 20 | 189.139 | 9.457 | 4 | 37.828 |
| index K cache write (vllm) | vllm | 532 | 2811.483 | 5.285 | 4 | 21.139 |
| C2 packed BF16 GEMM | sglang | 15 | 133.477 | 8.898 | 3 | 26.695 |
| C2 two FP32 GEMMs | vllm | 798 | 12293.105 | 15.405 | 6 | 92.429 |
| C2 pooling | sglang | 15 | 68.414 | 4.561 | 3 | 13.683 |
| C2 pooling | vllm | 399 | 1658.637 | 4.157 | 3 | 12.471 |
| C2 ring write | sglang | 15 | 45.139 | 3.009 | 3 | 9.028 |
| C2 ring write | vllm | 399 | 1298.863 | 3.255 | 3 | 9.766 |
| C2 ring metadata (vllm) | vllm | 133 | 871.056 | 6.549 | 1 | 6.549 |
| window history gather | sglang | 200 | 805.086 | 4.025 | 40 | 161.017 |
| window history scatter | sglang | 200 | 1001.137 | 5.006 | 40 | 200.227 |
| window commit gather | sglang | 200 | 508.940 | 2.545 | 40 | 101.788 |
| window commit scatter | sglang | 200 | 597.031 | 2.985 | 40 | 119.406 |
| window tag scatter | sglang | 200 | 494.484 | 2.472 | 40 | 98.897 |
| RoPE table gather | sglang | 190 | 440.491 | 2.318 | 38 | 88.098 |

SG index Q 还有三项精确 shape 可归因：`InplacePartialRotaryMul [32,1,32,128]` 为 40 次、260.513 μs、6.513 μs/次；`DynamicMxQuant [32,32,128]` 为 40 次、202.255 μs、5.056 μs/次；head-weight BF16 GEMM `[32,5120]×[32,5120]→[32,32]` 为 40 次、315.511 μs、7.888 μs/次。三项合计 155.656 μs/轮。vLLM fused Qw prologue 还包含 Q 投影，应按完整 Q 侧链路计时。

K 的两行来自旧 trace：SG 为原 DSL 的 epilogue/store 设备任务，vLLM 为独立 MXFP4 + scatter writer，融合边界不同。当前实现已改为 vLLM 的 BF16 `wk → RMSNorm → RoPE → writer` 顺序，37.828 μs/轮对应旧 SG 的融合边界。新链路需连同投影、归一化和 RoPE 一起复测。

C2 projection+pool+ring 三段在 SG 合计 49.406 μs/轮；vLLM 两次 FP32 GEMM+pool+ring 合计 114.666 μs/轮，另有 6.549 μs/轮 ring metadata。vLLM 两个 GEMM 通过每个 `_pool_kernel` 之前的相邻任务定位；相同 `[32,5120]×[512,5120]` shape 还用于 C1，脚本没有把 C1 的 133 次误算进 C2。SG 为 BF16 输入/权重、FP32 输出；vLLM CSV 为 FLOAT/FLOAT/FLOAT，两者需要独立数值验证。

### Shape、长度与 TopK 证据

SG profiler 配置为 `activities=[NPU]`、`record_shapes=false`、`profile_memory=false`、`with_stack=false`、`record_op_args=false`。原生 Triton/DeepGEMM 事件的 shape 是 N/A。由此无法恢复 logits 实际 tensor shape 或每行 visible 的具体数值。

CANN 页表任务直接记录 `[8,8194]`；原 P03 的 `dsv41_deepinfer_indexer.py:94` 用 `pages.shape[1] * native_page_size` 作为 decode/verify 的 max_context，只在 eager prefill 尝试用 CPU lengths 缩小宽度。按 128-token full page 及 ratio 页表扩展推导，C1 容量为 1,048,832、C2 为 524,416；这是源码加页表容量推导，并非 trace 记录的 logits shape。`_scores_and_bounds` 根据分配宽度铺满 grid；`visible` 只屏蔽读取，所有分配的 candidate block 仍会被写出。vLLM 参考 kernel 按有效长度建立任务列表，这一执行方式差异由源码直接支持。

Primary/token TopK 每轮 8 次，candidate TopK 每轮 1 次。符号里的 `Config512`、`Config4096` 是 `MAX_TOPK` dispatch 档位上限，不足以证明实际 K 恰好等于 512 或 4096。SG primary 总计 73.495 μs/轮，vLLM 51.269；candidate 分别 13.084、13.956，均远小于 SG candidate max 的 1.915 ms。

请求窗口五项的 shape 为：history gather `[2688,528] + 1024 indices → [1024,528]`，history scatter 写入 `[3712,528]`；commit gather `[3712,528] + 32 indices → [32,528]`，commit scatter 写回 `[2688,528]`；tags scatter `[2688] +32 indices`。Cache 是 UINT8，row 为 528 字节，indices/tags 是 INT64。每项 200 次/5轮，即每层5项、每轮40层，总共200次/轮。RoPE table 的 `[1048576,64]→[24,64]/[32,64]` gather 已单列，不混进 KV 搬运。

## 2. Overlap / CPU launch table

| 区域 | vLLM | SGLang | 结论 |
|---|---:|---:|---|
| Graph replay API | 266次 / 5428.190 μs总 / 20.407 μs均值 / 2.000次每轮 | 20次 / 1689.280 μs总 / 84.464 μs均值 / 4.000次每轮 | API duration统计host耗时，设备kernel时间另列。 |
| HostArgs kernel launch API | 7889次 / 19625.570 μs总 / 2.488 μs均值 / 59.316次每轮 | 544次 / 1587.650 μs总 / 2.918 μs均值 / 108.800次每轮 | API duration统计host耗时，设备kernel时间另列。 |
| Node@launch（嵌套在另一层的统计） | 7889次 / 25122.280 μs总 / 3.184 μs均值 / 59.316次每轮 | 549次 / 2922.150 μs总 / 5.323 μs均值 / 109.800次每轮 | 与HostArgs等API范围嵌套，两项分别统计。 |
| 候选归约 → candidate TopK | 11.687 μs/轮归约 | 1915.370 μs/轮归约 | TopK等待归约结果；优化目标是减少前置归约工作。 |
| history gather → scatter → attention | 没有该shape的显式窗口拷贝 | 361.245 μs/轮 | attention依赖workspace就绪；用直接row-copy减少中间张量。 |
| attention → commit gather/scatter + tags | 没有该shape的显式窗口拷贝 | 320.091 μs/轮 | commit依赖新KV；payload+tag可同kernel写回。 |
| sparse metadata / K snapshot | 1次/轮 | 4次/轮 | 同一source/candidates使用FIRST后REUSE，消除重复准备，不需要额外stream。 |

SG 另有 `aclrtLaunchKernelWithArgsArray` 5 次、77.030 μs。Graph replay API 的中位数为 SG 18.675 μs、vLLM 17.480 μs；SG 的 1109.990 μs 最大值抬高了平均值；两边中位数更接近。

SG 相关 P03 节点位于硬件 trace Model63，vLLM 对应主模型为 Model58，均在图内。SG 每轮四次 graph replay，vLLM 两次；图内一个 kernel 事件不对应一次当轮 CPU launch。SG没有Python cpu_op scopes，也无法通过旧 capture 的 connection_id 为每个图内节点配对当轮 Python API。可测范围为 graph/host API 总数。

## 3. Fuse-pattern / implementation table

| 来源/模式 | 本trace证据 | 当前优化方向 | 上机验收 |
|---|---|---|---|
| 候选块归约：SG Triton `_scores_and_bounds` vs vLLM参考 `candidate_block_max_tl` | SG 1.915ms/轮；vLLM两个阶段11.687μs/轮。后者按visible构造任务 | 替换原候选归约入口，按有效长度建立任务 | 相同scores/visible、aligned row stride、奇数/短尾/零行，核对max及TopK；固定分配1M扫多种有效长度；column stride=1、visible连续 |
| DeepGEMM sparse FIRST/REUSE | SG每轮4次metadata及4次读cache sparse；vLLM每轮1次metadata，3次READ_CACHED分支+1次首次分支 | 同forward同K source/candidates先FIRST再REUSE；新forward/capture重新FIRST | 共享K可复用，不同source拒绝复用；双graph交替回放、更新cache后的输出一致 |
| C2 native combined cache vs额外blocked cache | SG C2 dense symbol为blocked layout；`_prepare_mqa_inputs`混合包含scale/weight与部分cache重排，88.652μs是这几项的合计 | C2直接使用native combined布局，去掉额外blocked copy/buffer | cache writer、paged MQA、PD迁移布局一致；随机slots/跨页、无效padding |
| request-window gather→scatter，commit gather→scatter+tag | 每层5任务/每轮200任务，681.336μs | 历史直接row-copy + commit payload/tag，5→2 | history1024、commit32、row528字节；slot冲突和历史依赖、graph replay、tag值正确 |
| Q RoPE→MX quant→head weight→scale prep | SG可归因前三项155.656μs/轮；vLLM已有fused Qw prologue | 本轮接入 cannbot-arena-net-ops 0.3.0 的 staged-BF16 `ops.indexer_prologue_qw_vllm` | 校验MXFP8输入、NZ静态权重、sin/cos顺序和一次缩放；对比完整Q-side及上游主投影 |
| K projection→RMSNorm→RoPE→MXFP4/scatter | 旧SG为DSL融合K路径，vLLM使用分解投影和融合量化写入 | 接入固定d5b writer原量化/写入主体；同kernel把flat slot换算为page/row，直接写native combined page | E2M1中点/负零、UE8M0、64/128跨页和padding逐byte一致；完整K链路与旧DSL同时计时 |

六项改造已落地，需要重采同一SG工作负载，按相同周期归一化复测。旧profile中candidate阶段耗时相差163.9倍；原始有效长度未记录，等shape的算子倍率由上机微基准给出。

## 复现与证据

脚本：`test/manual/kernels/analyze_dsv41_indexer_profiles.py`（标准库，无torch/NPU依赖）。

```bash
python test/manual/kernels/analyze_dsv41_indexer_profiles.py \
  --vllm /path/to/vllm/BS8 \
  --sglang /path/to/sglang/ASCEND_PROFILER_OUTPUT \
  --output /tmp/dsv41-indexer
```

输出：`/tmp/dsv41-indexer/indexer_stats.json`（阶段/shape/CPU API/graph model细分），`all_kernel_stats.csv`（每一个完整kernel名的count,total,mean,median,per-cycle）。这两个路径是脚本输出示例，原始profiler文件无需写入仓库。

源码基线：`1dba8d8fef`。工作区已实现本表六项改造；以上时序归因以该提交的旧P03路径与所给trace为准。关键入口：`dsv41_deepinfer_indexer.py:94`、`ascend_mqa.py::mqa_topk`、`ascend_mqa_candidates_triton.py::_scores_and_bounds`、`ascend_dsv4_backend.py::_dsv41_index_q`、`npu_request_window.py::_commit_rows/buffer`。vLLM候选参考为 DeepInfer `a679bb86ce36e883a98a97733492b686e5b9a08e` 的 Ascend `candidate_blocks.py`；DeepSelect `bfa4507` 的 `csrc/ascend/kernels/kernel.h` 定义 `MAX_TOPK`。


## 本轮 QW 接入与验证

QW 使用与 vLLM d5b83dd35 相同的 `cannbot-arena-net-ops==0.3.0`，其依赖为 `cannbotdsl==0.8.2`。已下载官方wheel核实Python源码及Native provider，入口 `ops.indexer_prologue_qw_vllm` 调用 `staged_bf16=True`，保留投影和RoPE中间BF16舍入、原生MXFP4边界；普通 `indexer_prologue_qw` 使用不同数值约定。包来自 [Ascend nightly 镜像](https://repo.huaweicloud.com/ascend/repos/pypi/nightly/cannbot-arena-net-ops/)。

静态权重在量化finalization后的precompile阶段准备为NZ，兼容SGLang output-major MXFP8以及CANN K-major转置视图；原linear权重不变，reload重建缓存。BF16 Q-LoRA做一次MXFP8量化，共享的量化tuple则直接复用。vendor返回已缩放FP32 head weights，后续MQA准备的multiplier必须为1。

提供的旧trace使用v41f QKV融合，Q_b输出宽度36864包含4096列index Q。固定DeepGEMM fd5d22d的 `v41f_qkv_lora` API只输出Q和cache，没有归一化Q-LoRA输出。因此本轮要让当前配置实际执行同版QW，需要对准备成功的indexer层使用原有Q-LoRA主投影路径；非indexer层保留v41f融合。整层复测应同时计入主QKV投影和新QW的耗时。

CPU单元测试位于 `test/registered/unit/npu/attention/test_npu_dsv41_indexer_prologue.py`，覆盖两种weight layout、加载后重建与清缓存、paired E8M0、空行、量化tuple/BF16输入、sin/cos顺序和不重复缩放。上机脚本 `test/manual/kernels/validate_npu_dsv41_indexer_prologue.py` 对比vendor与CANN分解路径，覆盖T=1/32/33/128/256、graph输入变化、完整Q-side latency与可选profiler；Q检查同时报告raw byte/scale差异和反量化相对RMSE。默认阈值是byte差异≤1%、相对RMSE≤2%，W为rtol=atol=0.02，按这些容差验收Q/W，K writer另行执行逐byte校验。

```bash
PYTHONPATH=python python test/manual/kernels/validate_npu_dsv41_indexer_prologue.py \
  --rows 1 32 33 128 256 --output /tmp/qw.json --profile-dir /tmp/qw-trace
```

本地已执行CPU契约测试和脚本静态检查。NPU数值、graph及latency结果需在Ascend 950上生成。QW、K writer、candidate、DeepGEMM MQA/DeepSelect使用固定vLLM对应实现；SG负责C2 compressor、页表/请求metadata、MQA输入布局、逻辑到物理index转换和请求窗口管理。

上机脚本记录静态QW权重的NZ格式，并保留所有graph外部输入到profiler重放结束。可额外传 `--torch-compile` 检查服务的 `npugraph_ex` 分支；普通NPUGraph和该编译分支需要分别验证，现有K producer中有缓存NZ权重被graph输入clone回ND的历史处理。

## 本轮 K writer 接入与验证

K writer 来自 [vLLM-Ascend d5b83dd35 的 quantize_mxfp4_indexer.py](https://github.com/linfeng-yuan/vllm-ascend/blob/d5b83dd35b76a0a30457439ad1f1e5eadf328042/vllm_ascend/ops/triton/quantize_mxfp4_indexer.py)，使用 Triton，无新增 wheel 依赖。保留原量化 helpers 和写入主体，将 `[page,row]` 输入替换为同kernel中的 `flat_slot // page_size`、`flat_slot % page_size`。DATA/SF分别指向每页的64字节/4字节分区，不分配坐标tensor，不复制缓存。旧DSL融合K入口保留给原开关路径。

CPU测试 `test/registered/kernels/ops/kvcache/test_npu_dsv41_index_k_writer.py` 覆盖64/128行页、跨页、-1 padding、E2M1全部中点与负quantized-zero、四组UE8M0、空输入和非法shape。上机脚本先验证固定原文SHA256，再直接执行其writer，与SG适配writer和CPU reference比较整个cache字节；包含3次变化输入的graph replay。

```bash
curl -L 'https://raw.githubusercontent.com/linfeng-yuan/vllm-ascend/d5b83dd35b76a0a30457439ad1f1e5eadf328042/vllm_ascend/ops/triton/quantize_mxfp4_indexer.py' \
  -o /tmp/quantize_mxfp4_indexer.py
PYTHONPATH=python python test/manual/kernels/validate_npu_dsv41_index_k_writer.py \
  --upstream-source /tmp/quantize_mxfp4_indexer.py --compare-old-fused \
  --output /tmp/k-writer.json
```

固定原文SHA256为 `2dcd0a2079af7df28a66b0e0c36bb0dadaa04a42291ef060c24f3864267f869d`。输出包含纯writer、完整 `wk → RMSNorm → RoPE → writer`、旧DSL融合K的graph latency。旧DSL的cache byte差异单独报告；验收断言要求固定原writer与flat-slot适配writer逐byte一致。K单链路测量还需配合完整服务profile，确认请求metadata和上游compressor耗时。
