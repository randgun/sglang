# SGLang DSV4.1 Ascend 接入 FlashMLA 可行性分析

分析日期：2026-12-02；接入与验证更新：2026-12-03。本文包含源码兼容性分析、实验性 eager adapter 与真实 Ascend 算子回归；完整模型与性能验收尚未完成。

本地目录 `/Users/ranjiewen/ranjiewen/work/open_code/sglang` 已于 2026-12-03 补全目标分支源码并关闭稀疏检出。Git 直连 fetch 超时后，通过 GitHub 官方固定提交归档下载，13,085 个 tracked 文件逐一通过 Git blob SHA 校验并导入对象库；目标分支当前提交仍为 `ca30f063269bf1e790de1559a9edd28eaff63229`。全部 tracked 文件已落盘，既有 FlashMLA 修改完整保留。Git 提交历史也已补全，当前分支可追溯 23,479 个提交至 2023-10-09 的 Initial commit；历史文件 blob 仍按需获取。完整框架依赖安装与模型运行尚未验收。后续已实现实验性 FlashMLA adapter、环境开关和后端分派，并通过独立 CPU/真实 NPU 数值回归（第 14 节）；完整 SGLang 模型尚未验证，不能视为可部署实现。

## 1. 结论

**可行，但不能直接把 `mixed_quant_sparse_flash_mla_dsl` 换成 FlashMLA 函数名。Decode 有现成的双 KV 池混合精度接口，适合作为首个接入点；Prefill 需要额外的数据准备，或者扩展 FlashMLA 的 Ascend 内核/API。是否加速尚需测量。**

推荐先保留 SGLang 的 544B/320B KV 存储与现有压缩器、索引器，在 FlashMLA 增加读取 BF16 scale 的格式。这样可以避免改变缓存、request-window、PD/HiCache 等生产者和传输协议。先用小规模转换适配验证 Decode 正确性，再决定是否投入内核扩展；不要把全量缓存转换放进每层每步的正式快路径。

Prefill 不建议直接调用当前 BF16 sparse-prefill API 后宣称完成替换：它不支持当前分页、双池、FP8/FP4 输入。把 Prefill 的每个 query 展平为 Decode API 的一个 batch item 可以作为正确性实验，但不是已有 Prefill 高性能路径的等价实现。

## 2. 固定版本与证据范围

| 源码 | 分析版本 |
|---|---|
| randgun/sglang，dsv41-perf-1202 | `ca30f063269bf1e790de1559a9edd28eaff63229` |
| DeepInfer 锁定的 FlashMLA | `bfba1fdfafc28fd9eb9b8e91319033976339940c` |
| 本地 sgl-kernel-npu，辅助核对量化参考实现 | `f81c41f46352154afb1385562bab7c5a1d32ce23` |

SGLang 后端注释提到 DSL operator `2fd12542`；本地 sgl-kernel-npu 并非这个提交。下面关于 SGLang 行宽/scale 类型的结论有目标分支自身代码支持；关于量化舍入、FP4 nibble 顺序的进一步判断使用了本地参考实现，接入前仍应与实际运行的 DSL package 核对。

之前远端单算子验证仅覆盖 DeepSelect FP32/BF16 TopK 和 FlashMLA BF16 sparse prefill 的 64/128 heads。它不证明 FlashMLA Decode、分页混合精度、ACL Graph 或 SGLang 接入已经通过。

## 3. 当前调用链及替换边界

`DeepseekV4AscendAttnBackend.forward()` 在 `_dsv4_has_low_ratio` 路径调用 `_forward_low_ratio_attention()`，覆盖 V4.1 的 ratio 0/1/2；A5 在这里调用 `_ds41_ops().mixed_quant_sparse_flash_mla_dsl(...)`。A3 有单独的 BF16 operator 分支，应保留。

主要文件：

* `python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py`：调用、索引、有效长度、metadata、ACL Graph replay、CP/MIXED/verify 处理。
* `python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py`：544B/320B 缓存、量化写入、ratio 对应页大小。
* `python/sglang/srt/hardware_backend/npu/dsv4/dsv4_kv_layout.py`：行宽、scale 与布局枚举。
* `python/sglang/srt/hardware_backend/npu/dsv4/npu_request_window.py`：SWA request ring、staging workspace、页表与 graph bucket。
* `test/registered/unit/npu/attention/test_npu_ascend_dsv4_backend.py`：现有后端回归入口；新算子的数值测试需要另外补充。

建议新增 `.../npu/attention/dsv41_flashmla_adapter.py`，将格式、索引、运行模式分派集中在这里；在 `_forward_low_ratio_attention()` 的 A5 分支增加显式选择和兼容性检查。不要改变 A3、旧 V4 ratio 4/128 或其他模型的默认路径。

## 4. 接口兼容性

| 项目 | 目标 SGLang/DSL | 当前 FlashMLA Ascend | 接入工作 |
|---|---|---|---|
| Q | BF16 `[T,H,512]`；目标 A5 V4.1 当前要求 H=64 | Prefill `[T,H,512]`；Decode `[B,Sq,H,512]`；H=64/128 | 运行模式和 token/request 映射；检查本 rank 的 H，不能只看全模型 heads |
| SWA KV | 512 个 E4M3 + 16 个 BF16 scale，544B/token | Decode 512 个 E4M3 + 16 个 E8M0 scale，528B/token | 转换 scale 并重新打包，或扩展读取格式 |
| 压缩 KV | 256B E2M1 + 32 个 BF16 scale，320B/token | Decode 256B E2M1 + 32 个 E4M3 scale，288B/token | 检查 scale 可表示性与 nibble 顺序；或原生读取 BF16 scale |
| Prefill KV | 两个量化分页池 | `flash_mla_sparse_fwd` 接收一个 BF16 `[Nkv,1,512]` 池 | Gather/dequant/合并；或新增分页混合精度 Prefill 内核入口 |
| 索引 | 请求内逻辑 token id + 独立 ori/cmp 页表 | Decode 直接消费物理 flat-cache token id，忽略传入的 block_table | 按每条 query 所属请求查页表，再生成物理索引 |
| 有效长度 | `[T,1]`；dead/idle/padding 行应为 0 | Prefill `[T]`；Decode `[B]` | 展平、pad K 至 64 的倍数，保持有效 prefix 和无效 `-1` |
| 输出 | caller 分配 `out`、空 `lse` | API 内部分配 output/LSE 并返回 | 初期接收返回值；快路径考虑 out 参数、静态 workspace 和图捕获 |
| Sink | FP32 `[H]`；缺省构造为全 0 | FP32 `[H]`；`None` 表示没有 sink | 显式传原 sink；0 不是“无 sink” |
| Metadata | DSL `[1024]` 等专有 dispatch 表 | `FlashMLASchedMeta` Python 对象及底层实现自有机制 | 两者不可互换；后端独立维护 |

### 4.1 不能通过 `.view()` 或裁切最后一维解决

FlashMLA Decode 检查格式宽度，并要求 `kv.stride(1) == bytes_per_token`。将 544B 行裁成 528B，不仅行 stride 不对，scale 字节的解释也不同；320B→288B 同理。

本地量化参考实现确认 FP8 scale 被舍入至 2 的幂，FP4 使用 OCP MX 的 2 的幂 scale，并以 BF16 保存。对于正常、有限、可表示的 scale，可以设计无需重算 payload 的转换；但不能无条件宣称无损：

* FP8：验证 scale 是 E8M0 可表示的正有限 2 的幂，并与实际 DSL 的零值/非有限输入处理一致。
* FP4：2 的幂 scale 只有在 E4M3 可表示范围内才可以精确编码；更小/更大值、特殊值不能静默截断或溢出。需测试 scale 编码与反解后的逐组值。
* 本地参考的 FP4 偶数元素在 low nibble、奇数在 high nibble，与 FlashMLA 文档一致；仍要对实际 DSL 版本做 bit-level 对照。

如果转换有损，比较的已是不同量化语义，不能把输出变化都归入 attention 的正常浮点误差。

### 4.2 逻辑索引必须转换为物理索引

对一条 query 所属请求 `r` 和该侧页大小 `P`：

```python
physical = block_table[r, logical // P] * P + logical % P
```

必须先建立合法元素 mask；不能拿 `-1` 直接查页表。有效项还受该行 topk_length、请求 KV 长度、页表范围和 live-row mask 约束，无效结果写 `-1`。ori 和 cmp 分别使用自己的页表、页大小；ratio=2 的 compressed page 每页只有 `page_size // 2` 个 token。

SWA 可能来自 request ring 或 staged workspace，`layout.indices` 与 `_page_table()` 的语义必须一起使用，不能拿原始全局 token slot 代替。CP 和不均匀 Prefill 中应使用有效 `cu_seqlens_q`/request-window 行映射，不能默认 `row == batch index`。

FlashMLA Decode 不对任意正数索引做上界保护，错误的映射可能直接导致越界；正确性路径先验证索引，正式路径用设备 kernel 生成并校验合法范围。

### 4.3 统一 softmax 与 sink

SWA 和 compressed 侧属于同一个 attention 分母。不能各调用一次带 sink 的 attention，再直接相加输出，这会分别归一化并重复计算 sink。

Decode 优先用 `k_cache=FP8 SWA`、`extra_k_cache=FP4 compressed` 的单次 FlashMLA 调用。ratio 0 只传主池；ratio 1/2 传两个池。

Prefill 若走 BF16 验证路径，将两个被选中的 KV 集合放进同一索引空间，一次计算；或者使用不重复 sink 的严格 LSE merge。所有 KV 无效的行应按 SGLang dead-row 契约输出 0，不能任由空 softmax 产生 NaN。

### 4.4 Prefill 接口逐项对照

符号：`T` 为展平后的 query token 数，`B` 为原始请求数，`H` 为本 rank 的 query heads，`D=512`，`Kori/Kcmp` 为两侧稀疏索引的列数。页数与页大小分别用 `P/S` 表示，不同 KV 侧不一定相同。

SGLang A5 V4.1 的 Prefill 与 Decode 使用同一个 DSL API；FlashMLA 则分为 BF16 sparse Prefill API 和 quantized paged Decode API。以下签名省略类型注解，但保留关键参数；DSL 的可选参数与默认值以源码为准。

```python
# SGLang：Prefill 和 Decode 共用
mixed_quant_sparse_flash_mla_dsl(
    q,
    *,
    ori_kv=None, cmp_kv=None,
    ori_sparse_indices=None, cmp_sparse_indices=None,
    ori_block_table=None, cmp_block_table=None,
    cu_seqlens_q=None,
    seqused_q=None, seqused_ori_kv=None, seqused_cmp_kv=None,
    ori_topk_length=None, cmp_topk_length=None,
    sinks=None, metadata=None,
    quant_mode, softmax_scale=None,
    layout_q="TND", layout_kv="PA_BBND",
    return_softmax_lse=False,
    out, lse, impl="auto",
)

# FlashMLA：Prefill
flash_mla_sparse_fwd(
    q, kv, indices, sm_scale,
    d_v=512, attn_sink=None, topk_length=None,
) -> (output, max_logits, lse)
```

| 对照项 | SGLang DSL Prefill | FlashMLA Prefill | 适配要求 |
|---|---|---|---|
| Query | `q: BF16[T,64,512]` | `q: BF16[T,H,512]`，H=64/128 | 当前目标分支 H=64 可直接对应；保留有效 query 裁切与末尾 padding |
| 原始/SWA KV | `ori_kv: UINT8[Pori,Sori,1,544]` | `kv: BF16[Nkv,1,512]` | 根据页表 gather，并按 FP8 payload + BF16 scale 反量化 |
| 压缩 KV | 可选 `cmp_kv: UINT8[Pcmp,Scmp,1,320]` | 没有独立 `cmp_kv` 参数 | 反量化 FP4，并与 SWA KV 放入同一个 BF16 索引空间 |
| 原始索引 | `ori_sparse_indices: INT32[T,1,Kori]`，请求内逻辑 token id | `indices: INT32[T,1,K]`，直接索引 BF16 `kv` 第一维 | 逻辑→物理页→gather 后的新行号，不能沿用旧逻辑 id |
| 压缩索引 | `cmp_sparse_indices: INT32[T,1,Kcmp]` | 同一个 `indices` | 加上压缩 KV 在合并池内的偏移，并按有效长度合并两侧索引 |
| 页表 | `ori_block_table`、`cmp_block_table`，INT32 `[B,max_pages]` | 无页表参数 | adapter 必须在调用之前完成地址转换 |
| Query 请求边界 | `cu_seqlens_q: INT32[B+1]` | 无 `cu_seqlens_q` 参数 | 用它找到每条 query 对应的请求、页表；转换后每条 query 已持有完整索引 |
| 有效 query 数 | `seqused_q`；当前 SGLang 调用传 `None` | 无对应参数 | 由 adapter 裁切/屏蔽；不能让 graph padding 行读取真实 KV |
| KV 总长度 | `seqused_ori_kv`、`seqused_cmp_kv`；当前调用标注为保留参数 | 无对应参数 | 因果性和可见范围由构造好的稀疏索引与有效长度保证 |
| 每行稀疏长度 | `ori_topk_length/cmp_topk_length: INT32[T,1]` | `topk_length: INT32[T]` | 两侧有效索引紧凑拼接后求和、展平；K 补齐至 64 的倍数 |
| 缩放 | `softmax_scale=layer.scaling` | `sm_scale`，必传 | 原值直接映射，不能改成另一默认值 |
| Attention sink | `sinks: FP32[64]`；SGLang 缺省构造全 0 | `attn_sink: FP32[H]`，可选 | 显式传同一个 sink；全 0 sink 不能替换成 `None` |
| 量化/layout 选项 | `quant_mode=1`、`TND/PA_BBND` | 没有对应参数 | 因为该 Prefill API 输入已是反量化后的 BF16 KV |
| 调度元数据 | `metadata: INT32[1024]` DSL 调度表 | 无外部 metadata 参数 | 不传 DSL metadata；API/内核自行分派 |
| Output | 调用方传 `out: BF16[T,64,512]`，算子原地写入 | 返回 `output: BF16[T,H,512]` | 接收返回值，或另行扩展支持 caller-owned output |
| 辅助输出 | `return_softmax_lse=True` 时写 `lse: FP32[1,T,64]`；当前调用为 False | 返回 `max_logits/lse: FP32[T,H]` | 个数、布局和 LSE 定义均需区分；当前 SGLang 不消费 LSE |

**合并索引的一个易错点：**不能直接 `cat([ori_indices, cmp_indices])`，然后把 `ori_len + cmp_len` 作为统一有效长度。若 `ori_len < Kori`，中间存在 SWA padding，统一长度会覆盖 padding 并截断后面的压缩有效项。应先逐行紧凑排列 `ori[:ori_len]`、`cmp[:cmp_len]`，再在末尾补 `-1` 至统一宽度。

正确性原型的数据流：

```text
ori/cmp 逻辑索引 + 各自页表 + query→request 映射
    → 解析每个有效位置，gather 两侧 KV
    → 按原来的 BF16 scales 解码 FP8/FP4
    → 统一 BF16 KV 池 + 新索引 + 每 query 的有效长度
    → flash_mla_sparse_fwd(..., attn_sink=原 sink)
    → output[T,H,512] → 恢复 SGLang padding/布局
```

这条路径可以核对数学行为，但 gather、反量化、索引压紧和临时 BF16 池都是额外成本。正式加速路径应考虑新增 paged mixed-quant Prefill API，而不是每次物化整个历史 BF16 cache。

### 4.5 Decode 接口逐项对照

```python
# FlashMLA：Decode
flash_mla_with_kvcache(
    q, k_cache, block_table, cache_seqlens,
    head_dim_v, tile_scheduler_metadata,
    num_splits=None,
    softmax_scale=None, causal=False, is_fp8_kvcache=True,
    indices=None, attn_sink=None,
    extra_k_cache=None, extra_indices_in_kvcache=None,
    topk_length=None, extra_topk_length=None,
    enable_batch_invariant=False,
) -> (out, softmax_lse)
```

下表先按普通单 token Decode，即 `T=B`、`Sq=1` 对照；verify/多 token 情况另见后文。

| 对照项 | SGLang DSL Decode | FlashMLA Decode | 适配要求 |
|---|---|---|---|
| Query | `q: BF16[B,64,512]`（仍称 TND） | `q: BF16[B,1,H,512]` | 插入 Sq 维；输出再去掉该维 |
| 原始/SWA KV | `ori_kv: UINT8[Pori,Sori,1,544]` | `k_cache: [Pori,Sori,1,528]`；存储 dtype 支持 UINT8/INT8/FP8 | BF16 scales→E8M0，重新打包；或增加原生 544B 读取格式 |
| 压缩 KV | 可选 `cmp_kv: UINT8[Pcmp,Scmp,1,320]` | `extra_k_cache: [Pcmp,Scmp,1,288]` | BF16 scales→E4M3，重新打包并检查可表示性；或增加原生 320B 格式 |
| 两侧 KV 的角色 | ori 是 SWA，cmp 是压缩池 | 主池必须为 FP8；FP4 只允许作为 extra pool | SWA→main，compressed→extra，不能反过来 |
| 原始索引 | `ori_sparse_indices: INT32[B,1,Kori]`，请求内逻辑 id | `indices: INT32[B,1,Kori]`，物理 flat-cache id | 外形相同，但含义不同，必须先查 ori 页表转换 |
| 压缩索引 | `cmp_sparse_indices: INT32[B,1,Kcmp]`，逻辑 id | `extra_indices_in_kvcache: INT32[B,1,Kcmp]`，物理 id | 独立查 cmp 页表；使用压缩池的实际页大小 |
| 原始页表 | `ori_block_table` 被 DSL 使用 | `block_table` 参数保留，但该 sparse Decode 路径忽略它 | 不可直接传页表就认为 FlashMLA 会完成地址转换；可传 `None` |
| KV 总长度 | `seqused_ori_kv`/`seqused_cmp_kv` 是当前调用的保留参数 | `cache_seqlens` 参数保留，但当前路径忽略 | 不能依靠这些参数实现因果 mask 或防越界 |
| Query 请求边界 | `cu_seqlens_q: INT32[B+1]` | 无对应参数 | 普通 Decode 可按 batch 对应；复杂 batch 仍需 adapter 解析原请求映射 |
| 原始有效长度 | `ori_topk_length: INT32[B,1]` | `topk_length: INT32[B]` | 展平，保留 zero-length/dead-row 规则 |
| 压缩有效长度 | `cmp_topk_length: INT32[B,1]` | `extra_topk_length: INT32[B]` | 展平；ratio 0 不传 extra cache/indices/length |
| 稀疏 mask | 显式索引、有效 prefix 和 `-1` padding | 显式索引和长度；`causal=False` | 先构造因果可见索引；不能用 `causal=True` 自动替代 |
| 缩放 | `softmax_scale=layer.scaling` | `softmax_scale` | 原值直接映射 |
| Attention sink | `sinks: FP32[64]` | `attn_sink: FP32[H]` | 单次双池调用，sink 只计一次 |
| 调度元数据 | `metadata: INT32[1024]` | `FlashMLASchedMeta`，通常由 `get_mla_metadata()[0]` 创建 | 独立创建，不能复用 DSL metadata tensor |
| 输出 | caller-owned `out: BF16[B,H,512]` | 返回 `out: BF16[B,1,H,512]` | `out[:,0]` 后映射回原有效行/补齐行 |
| LSE | 可选 caller-owned `FP32[1,B,H]`；当前不启用 | 返回 `softmax_lse: FP32[B,H,1]` | 形状不同；若开始消费 LSE，还要统一 sink 计入方式 |
| 确定性/拆分 | DSL 自己的调度契约 | `enable_batch_invariant`；本版本 Ascend 本就关闭 split-KV | 不能将该选项理解成完整移植了 SGLang 的确定性保证 |

**普通 Decode 的参数映射示意**（不是已实现、可直接运行的 adapter；`fp8_cache_528`、`fp4_cache_288` 和物理索引需要预先准备）：

```python
sched_meta, _ = flash_mla.get_mla_metadata()
out4d, lse = flash_mla.flash_mla_with_kvcache(
    q=q.unsqueeze(1),                 # [B,H,512] → [B,1,H,512]
    k_cache=fp8_cache_528,
    block_table=None,                 # API 不负责查 SGLang 页表
    cache_seqlens=None,
    head_dim_v=512,
    tile_scheduler_metadata=sched_meta,
    softmax_scale=layer.scaling,
    causal=False,
    is_fp8_kvcache=True,
    indices=physical_ori_indices,     # [B,1,Kori]
    attn_sink=sinks,
    topk_length=ori_topk_length.reshape(-1),
    extra_k_cache=fp4_cache_288,       # ratio 0: None
    extra_indices_in_kvcache=physical_cmp_indices,  # ratio 0: None
    extra_topk_length=cmp_lengths_1d,  # ratio 0: None
)
attention_out = out4d[:, 0]           # [B,H,512]
```

这里新建 metadata 对象只用于说明接口映射。正式实现应按照后端/graph bucket 管理其生命周期，并验证地址稳定性、配置复用与动态有效长度；不能每步照搬这个原型的分配行为。

### 4.6 多 token Decode/verify 与共同语义约束

1. **有效长度不是任意 reshape 就能对齐。** DSL 每条 query 有自己的 `[T,1]` 长度；FlashMLA Decode 接收 `[B]`，并非 `[B,Sq]`。DSpark verify 中不同 query 的 causal window/compressed 长度会随位置变化，直接 reshape 成 `[B,Sq,H,D]` 并只给一个长度可能出错。正确性原型可以令 `Bflash=T、Sq=1`，逐 query 保留长度；原请求映射仍用于先做页表转换。更高效的正式方案需要专门设计多 token 长度接口/调度。DeepInfer 已实际使用逐 query 展平方式，源码证据见 11.4。
2. **长度 mask 与索引 padding都要正确。** K 的编译/调度要求应符合当前 Ascend 内核的 64 对齐约束。无效物理索引统一写 `-1`，不要把 `INT_MAX` 或其他正数越界哨兵直接传入 Decode；同时正确保留有效 prefix、dead-row 和全零长度语义。
3. **主/压缩侧只能联合归一化。** Decode 的 extra cache 原生支持一次 attention 中联合读取两侧；Prefill 的单池接口需要统一池/索引或严格的 LSE merge。两次带 sink 的独立调用后相加不等价。
4. **LSE 的数值定义也有差异。** FlashMLA 文档明确返回的 LSE/max_logits 不计入 sink。辅助核对的本地 DSL Torch reference 把 sink 计入其 LSE，但这不能直接外推为目标运行包的正式 DSL ABI；当前 SGLang `return_softmax_lse=False` 不消费它。若后续用 LSE 做分块/双侧 merge，必须先对实际版本核对并统一定义。
5. **当前 Prefill 验证不覆盖 Decode。** 已跑通的单算子测试验证 BF16 Prefill 输入，未覆盖量化缓存格式转换、物理页索引、双池 Decode、verify 或 ACL Graph。


## 5. Prefill 与 Decode 的推荐实施路线

### 第一步：建立独立、可回退的正确性基线

保留 DSL 为默认路径。为 A5 V4.1 增加显式的 FlashMLA 实验选择项，启动时检查包存在、Ascend backend、H/D、页大小、核数和支持的运行模式。未覆盖模式明确回退并记录原因。

用小缓存执行：544/320 转 528/288 → 逻辑转物理索引 → FlashMLA Decode 双池调用。标准 Decode 可以 `[B,1,H,512]`；对于 verify/Prefill，原型可将 query 行映射为 `[T,1,H,512]`，每 query 作为独立 item、长度为 `[T]`。后者只用于验证及探索，必须实测调度成本。

BF16 Prefill 原型可只 gather 本次所需的 KV、反量化并建立合并索引，调用 `flash_mla_sparse_fwd` 与 DSL 对照。不要反量化整个历史 pool 后把这条原型当成高性能实现。

### 第二步：优化 Decode，避免逐步全量转换

优先方案是扩展 FlashMLA 的 KV format descriptor，使其原生读取 544B/320B、BF16 scale：

* `flash_mla/flash_mla_interface.py`：显式格式选择、shape/stride 契约；不要只凭旧 bytes-per-token 推断两种格式。
* `csrc/cuda_kernels/kv_cache_format.h`：现有公共 format 定义位于这个命名路径，Ascend 也使用它；新增格式必须不改变 CUDA 旧格式。
* `csrc/api/sparse_decode.cpp`、`csrc/params.h`：格式检查、token/page stride、双池参数。
* `csrc/ascend_kernels/prefill/sparse/config.h`、`kernel_body.h`：BF16 scale 加载、解码/缩放、UB 布局、mixed FP8/FP4 分派与实例化。

替代方案是维护 FlashMLA 专用 compact cache，在写 KV 时只转换新增/覆盖行。它需要同时覆盖普通 SWA 写入、request-window stage/commit、compressed KV 写入、缓存搬移/换入、PD 和 HiCache，且具有额外内存与一致性成本。

如果最终完全改用 FlashMLA native pool，需要修改 `dsv4_kv_layout.py`、memory pool、epilog writer、request-window、bytes-per-page 统计、PD/HiCache 标识和传输协议，并拒绝读取旧格式缓存；这比只换 attention 的范围大得多。

### 第三步：开发真正的分页混合精度 Prefill 快路径

当前 `flash_mla_sparse_fwd()` 只接 BF16 单池。共享 Ascend kernel 中 `HAVE_FP4`、quantized cache 等路径由 `IS_DECODE` 条件控制。因此“给 Prefill API 多传一个 FP4 池”还不够。

可考虑新增 paged mixed-quant prefill API，复用其 tile/流水线结构，补充两个池、物理索引和每 query 有效长度，并让量化格式与 Prefill/Decode 模式解耦。需要重新评估 UB/L1 分配、头拆分、K tile、负载均衡和实例化数量。该阶段属于 FlashMLA kernel 开发与调优，不只是 SGLang Python glue。

## 6. Metadata、ACL Graph 和运行模式

`_dsv41_attention_kernel_metadata()`、`_refresh_graph_dsv41_kernel_metadata()`、graph buffer 初始化、replay refresh，以及 CP 子批次元数据构造都要按 attention backend 分派。FlashMLA 分支不再依赖 DSL attention metadata，但索引器/压缩器的 DSL metadata 必须保留。

不能把 `kernel_metadata['win_metadata'/'c1a_metadata'/'c2a_metadata']` 直接传给 FlashMLA。`FlashMLASchedMeta` 是另一种契约。

需要特别区分平台：当前 FlashMLA 的 split-KV schedule 构造与复用代码位于 CUDA `#ifdef` 分支；不能把它的 stale-length 问题直接断言为该 Ascend 版本现存 bug。Ascend 接入仍需要验证 Python wrapper 的 shape/config 状态、动态 topk_length、稳定地址和 replay 更新；以后若引入 split-KV，长度变化必须使 schedule 失效或原地重建。

测试至少包括相同 graph bucket 内每步改变 KV 长度、topk_length、请求和页表，以及 dead row→live row 的切换。验证预填充/解码混合 batch、DSpark target-verify、CP、bounded replay、SWA 环回、query TP padding、idle DP rank，不能只测试一个 eager 单请求。

## 7. 本机硬件与构建约束

此前远端设备通过 API 报告 28 AI Cores，而 FlashMLA 源码 `GRID_SHAPE` 固定为 32，已在单算子验证中实际触发断言。当前远端验证 wheel 使用了 28 核适配。正式集成应把核数做成受支持的编译配置/实例分派并保留核数检查，不能简单删除断言或把设备属性伪装成 32。

Bisheng 与 libstdc++ 的兼容处理、CANN beta.1、Torch/TorchNPU ABI、Ascend Triton 包也应作为构建记录固定。已有 wheel 只证明对应配置的单算子验证通过，不是所有 950DT SKU 的通用 wheel。

## 8. 如何判断是否真的加速

### 8.1 小 batch Decode 的实际并行限制

该 FlashMLA 版本在 Ascend 明确设置 `enable_split_kv = false`。共享 kernel 以 `min(total_q * NUM_HEAD_SPLITS, GRID_SHAPE)` 决定 CTA 数，`NUM_HEAD_SPLITS=ceil(Hq/64)`。按源码推断，B=1、Sq=1、Hq=64 时，query/head 维度只提供一个 CTA 的工作，长 KV 不能靠现有 split-KV 路径扩散到全芯片。因此低 batch、长上下文 Decode 可能成为明显限制；这不是“编译成功”就可以排除的问题。

这不能直接证明 DSL 在同一负载更快，仍需测量 DSL 实际调度与访存。但若目标是加速单请求 Decode，可能还需要开发 Ascend split-KV 与合并 kernel，并正确处理跨分片的 LSE、sink、BF16 PV 舍入和确定性配置。不能把 CUDA 的 split-KV 代码直接视为 Ascend 已支持。

### 8.2 基准口径

测量以下两组数据，不能只比较 attention kernel 自身：

1. **算子级**：索引转换 + KV gather/格式转换 + metadata/schedule 更新 + attention + 输出处理的总耗时；另列纯 attention kernel 时间。
2. **模型级**：相同 checkpoint、输入、并行配置、batch、上下文、压缩比例和 graph 模式下的 Prefill/Decode 延迟、TTFT/TPOT、吞吐、峰值 HBM。

Sweep 覆盖 ratio 0/1/2；短/长上下文；Decode batch 1、8、32、128；Prefill query 128、1K、4K、16K；有效 compressed topk 远小于/等于上限两种情况。所有首次 JIT、编译、warmup 与稳态测量分开记录。

记录：

```text
T_total = T_index_map + T_cache_prepare + T_metadata + T_attention + T_output
```

544→528 只降低约 2.94% 的 FP8 行字节数；320→288 降低 10% 的 FP4 行字节数。这只是存储/传输字节变化，不是端到端速度预测。全量转换、反量化和临时 buffer 可能完全抵消 attention kernel 的收益。

## 9. 修改项与验收顺序

| 阶段 | 必改内容 | 完成标准 |
|---|---|---|
| P0 | adapter、显式 backend 选择、格式与索引转换、fallback | eager Decode ratio 0/1/2 对照 DSL，通过 scale/索引检查 |
| P1 | FlashMLA 544/320 BF16-scale native decode；或增量 compact cache | 去除每步全量 cache 转换，完整计入索引成本后仍有收益 |
| P2 | graph metadata 分派、静态 buffers、CP/MIXED/verify/request-window | replay 改变长度和页表后结果正确，无越界或旧值 |
| P3 | 分页混合精度 Prefill kernel/API、必要的 FlashMLA 实例化 | 长 Prefill 数值/性能通过，包含准备开销后确实提速 |
| P4 | 依赖与构建锁、PD/HiCache 兼容、模型回归和文档 | 可复现部署，回退路径可用，模型级指标有结果 |

数值用相同量化后的数据对照，而不是一边原 BF16、一边新量化数据。核对输出、LSE 定义（是否包含 sink）、非有限值、FP4 scale 极值、空侧、重复索引、跨页和非连续页表。先按既有内核的合理浮点容差评估，再做模型 PPL/生成回归；不要承诺不同归约顺序下 bitwise 相等。

## 10. 源码入口

* [目标分支后端（固定提交）](https://github.com/randgun/sglang/blob/ca30f063269bf1e790de1559a9edd28eaff63229/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L2543)
* [目标分支 KV writer](https://github.com/randgun/sglang/blob/ca30f063269bf1e790de1559a9edd28eaff63229/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py#L1064)
* [目标分支布局定义](https://github.com/randgun/sglang/blob/ca30f063269bf1e790de1559a9edd28eaff63229/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_kv_layout.py)
* [FlashMLA Python API](https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/flash_mla/flash_mla_interface.py)
* [FlashMLA Decode 校验/分派](https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/csrc/api/sparse_decode.cpp)
* [FlashMLA Prefill 校验/分派](https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/csrc/api/sparse_prefill.cpp)
* [FlashMLA Ascend kernel 配置](https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/csrc/ascend_kernels/prefill/sparse/config.h)

本地实验性 adapter 和分派代码已通过第 14 节的独立 CPU/真实 NPU 回归；尚未运行完整 SGLang 模型或端到端 benchmark，不能确认替换后的实际加速幅度。


## 11. DeepInfer 中 Prefill、Chunked Prefill、Target Verify 与 Decode 的源码举证

核对日期：2026-12-03。源码根目录：`/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer`；固定版本：`700814822b63fd04b73146b7deb346380cd90351`。本节是实际调用链的静态举证，不代表已运行下面所有模式。

### 11.1 四种运行场景，实际上只有两类 attention 分派

DeepInfer 的 attention 主分派读取 `input_metadata.is_prompt`，而不是 SGLang 的 `ForwardMode.TARGET_VERIFY` 枚举：为 True 调 `_prefill_attention()`，否则调 `_decode_attention()`。证据：[attn.py:957](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:957)。

| 场景 | DeepInfer 表示/调度特征 | 主模型 attention wrapper | 普通 FlashMLA 入口 | 可选融合入口 |
|---|---|---|---|---|
| Prefill | `is_prompt=True`，本步 query 是当前调度的 prompt token | `prefill_attn_varlen_sparse` | `flash_mla_sparse_fwd` | `fused_norm_rope_attn_rope_cast.prefill` |
| Chunked Prefill | 仍是 prompt；scheduler 把本次 `seqlen_q` 截成一个 chunk | 同上，没有单独的 chunk-prefill attention API | 同上；历史 KV 在调用前准备成 BF16 gather buffer | 同上 |
| Target Verify | 非 prompt；每个请求输入 1 个主 token 加参与验证的 draft token | `decode_mla_mqa_sparse` | `flash_mla_with_kvcache` | `fused_norm_rope_attn_rope_cast.decode` |
| 普通 Decode | 非 prompt；无参与验证 draft 时每请求 `seqlen_q=1` | 同上 | 同上 | 同上 |

公共 wrapper 的普通/融合分派在 [attention_backend.py:25](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/deepinfer/model_executor/layers/attention_backend.py:25) 和 [attention_backend.py:73](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/deepinfer/model_executor/layers/attention_backend.py:73)。因此，不能把四种场景理解成 FlashMLA 有四个独立算子，也不能把 Target Verify 误认为一定调用 Prefill API。

### 11.2 Prefill：先组装 BF16 KV，再调用 sparse Prefill

实际调用链：

```text
V4Attention.forward(input_metadata.is_prompt=True)
  → _prepare_prefill_kv()
  → 准备 [cached SWA | current SWA | compressed KV] 的 BF16 buffer
  → load_paged_kv_cache(...) 加载历史 SWA/压缩 KV
  → _prefill_attention(...)
  → prefill_attn_varlen_sparse(...)
  → flash_mla_sparse_fwd(...)，或 fused...prefill(...)
```

具体证据：

* BF16 连续缓冲区形状为 `(total_kv,1,qk_head_dim)`；共享 KV 层可以复用前一 source 层加载的缓冲：[attn.py:784](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:784)。
* 缓冲区明确按三段组装：`total_k_swa_cached + total_k_swa_cur + total_k_compressed`，压缩 KV 起始偏移是前两段之和：[attn.py:873](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:873)。
* `load_paged_kv_cache` 将压缩缓存加载到第三段，将历史 SWA 加载到第一段：[attn.py:919](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:919)。该加载 API 对 Main/SWA layout 输出 BF16，并根据 layout 处理量化数据：[load_paged_kv_cache.py:28](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/deepinfer/model_executor/layers/tilelang_ops/load_paged_kv_cache.py:28)、[load_paged_kv_cache.py:80](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/deepinfer/model_executor/layers/tilelang_ops/load_paged_kv_cache.py:80)。
* `_get_prefill_kv_index()` 调 `kv_index_cat` 合并 SWA 与压缩索引，给压缩索引加 BF16 第三段起始偏移：[attn.py:624](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:624)、[kv_index_cat.py:10](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/deepinfer/model_executor/layers/tilelang_ops/kv_index_cat.py:10)。`-1` mask 保持为 `-1`。
* `_prefill_attention` 传 `q_b、kv、kv_index、softmax_scale、sink、index_length`：[attn.py:647](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:647)。

普通路径的真实调用形态，按源码简化如下：

```python
# deepinfer/model_executor/layers/attention_backend.py:61
# query: [total_q,H,D] BF16
# kv_a_with_mqa: [total_k,1,D] BF16
# index_topk: [total_q,K] INT32，索引的是上面的 BF16 buffer
query, attn_sink, num_heads = _pad_attention_heads(query, 1, attn_sink)
output, _max_logits, lse = flash_mla_sparse_fwd(
    query,
    kv_a_with_mqa,
    index_topk.unsqueeze(1),  # [total_q,1,K]
    sm_scale=softmax_scale,
    attn_sink=attn_sink,
    topk_length=index_length,
)
return output[:, :num_heads], lse[:, :num_heads]
```

这里的 varlen/request 边界已在上游 metadata、KV gather 和稀疏索引中体现，wrapper 不把 `cu_seqlens_q` 直接传给 FlashMLA。输入/输出形状及 pad/slice 见 [attention_backend.py:35](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/deepinfer/model_executor/layers/attention_backend.py:35)。

**不要把这个实现描述成“仅反量化最终 top-k 选中的行”。** DeepInfer 按 `load_segments_swa/ca` 的 block load plan 组装缓冲，再用 sparse indices 选择 attention 元素；compressed gather 的大小由 load plan 决定，而非简单等于 `total_q * topk`。计划生成与结果字段见 [prepare_tensor_input_v4.cpp:611](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/csrc/engine/input_metadata/prepare_tensor_input_v4.cpp:611)。这与拟议 SGLang adapter 的“按本块被引用行 gather”设计不是完全相同的实现。

### 11.3 Chunked Prefill：同一个 Prefill 算子，变化在调度和 KV 可见域

调度层会在剩余 token budget 不足时缩小本次 `seqlen_q`，并以 `seqlen_q < seq_workload` 判定 `is_chunked`；若未启用 `chunked_prefill`，则不调度这个截断块。证据：[scheduler.hpp:512](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/csrc/engine/scheduler.hpp:512)、[scheduler.hpp:549](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/csrc/engine/scheduler.hpp:549)。公共 example 的 LLM 构造默认开启 `chunked_prefill=True`：[examples/_config.py:118](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/examples/_config.py:118)。

`prepare_prompt_v4` 分别构造当前块的 `cu_seqlens_q` 和到当前块结束时的 `cu_seqlens_k`，二者不能混用：[prepare_tensor_input_v4.cpp:541](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/csrc/engine/input_metadata/prepare_tensor_input_v4.cpp:541)。对压缩 KV，每个 query 的可见结尾由绝对位置 `j` 决定：`ke = curr_ks + (j+1)//ratio`，保证该 query 不读取未来压缩条目：[prepare_tensor_input_v4.cpp:576](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/csrc/engine/input_metadata/prepare_tensor_input_v4.cpp:576)。

假设一个请求此前已缓存 4096 token，本次 chunk 有 1024 token，则可以按以下方式理解（示意，不是新的执行代码）：

```text
seqlen_q = 1024
seqlen_k = 5120
query positions = 4096 ... 5119

BF16 KV buffer:
    [历史 SWA 窗口 | 当前 chunk 的新 SWA KV | load plan 指定的压缩 KV]

query i 的 visible SWA / compressed indices
    由其绝对位置和压缩比决定，而不是整块共享一个“结束位置”

_prefill_attention → prefill_attn_varlen_sparse → FlashMLA Prefill
```

历史 SWA gather 的 metadata 注释明确 `total_k_swa = num_seqs * window_size`，缺失历史范围可由 load descriptor 置零：[input_metadata.py:309](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/deepinfer/model_executor/input_metadata/input_metadata.py:309)。Prefill 的 SWA index 明确索引的是 `[history windows | current prefill KV]` gather buffer，而不是直接索引原始分页缓存：[input_metadata.py:333](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/deepinfer/model_executor/input_metadata/input_metadata.py:333)。

**必须保留 SWA ring 的读写顺序：**DeepInfer 先将旧 SWA 历史加载到临时 BF16 buffer，再写可能覆盖 ring 槽位的当前块 SWA。源码注释直接指出 store slots 可能与已加载范围重叠：[attn.py:932](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:932)。因此，先前“先写当前块 KV，再构造 attention”的口头描述只是一般数据依赖概括，不能作为 ring-cache 的正确写入顺序；以本段读历史→写当前槽位的证据为准。

不同 query chunk 的输出属于不同 token 行，DeepInfer 不在这里做跨 query-chunk 的 LSE merge。每条 query 的完整可见 KV 由其索引一次联合归一化；这是 Q 分块，不是把同一条 query 的 KV 分成多次独立 softmax。

### 11.4 Target Verify：非 prompt 的多 token 输入，走 Decode attention

DeepInfer 没有在上述 attention 分派处使用名为 `target_verify` 的独立模式。它将目标模型验证组织成非 prompt 步：每请求 query 数是 `1 + 参与验证的 draft 数`，其中 draft 数可能因调度而不同。

证据链：

1. 无性能曲线时，MTP scheduler 直接为每请求生成 `1 + draft_tokens.size()` 的 `seqlens_q`；后面的逻辑还会根据置信度/性能计划调整：[mtp_varlen.hpp:161](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/csrc/engine/mtp_varlen.hpp:161)。
2. Decode 调度产出 `prompt_run=false`，`num_batched_tokens = sum(seqlens_q)`：[scheduler.hpp:695](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/csrc/engine/scheduler.hpp:695)。
3. 非 prompt 输入按“1 个主 token + draft tokens”填充，`total_q` 是各请求 query 行数之和：[prepare_tensor_input_base.cpp:74](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/csrc/engine/input_metadata/prepare_tensor_input_base.cpp:74)、[prepare_tensor_input_base.cpp:94](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/csrc/engine/input_metadata/prepare_tensor_input_base.cpp:94)。ZOS 路径也使用 `prev_sampled_token_ids`、`prev_predict_token_ids` 和 `seqlens_q` gather 输入，容量为 `nextn+1`：[prepare_tensor_input_zos.py:244](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/deepinfer/model_executor/input_metadata/prepare_tensor_input_zos.py:244)。
4. 设备 metadata 按每个 query 行的 `pos` 生成 `context_lens=pos+1`、SWA window 与压缩可见长度，保留每个 draft 位置自己的因果边界：[prepare_v4_decode_metadata.py:108](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/deepinfer/model_executor/layers/tilelang_ops/asc/prepare_v4_decode_metadata.py:108)、[prepare_v4_decode_metadata.py:220](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/deepinfer/model_executor/layers/tilelang_ops/asc/prepare_v4_decode_metadata.py:220)。
5. `is_prompt=False` 进入 `_decode_attention`，再进入 `decode_mla_mqa_sparse`：[attn.py:969](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:969)、[attn.py:687](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:687)。

最关键的 wrapper 实现：

```python
# attention_backend.py:119，输入可以来自普通 Decode，也可以来自 target verification
# query: [total_q,H,D]，total_q = sum(各请求本步参与验证的 query 数)
query, attn_sink, num_heads = _pad_attention_heads(query.unsqueeze(1), 2, attn_sink)
# 到 FlashMLA 时：[total_q,1,H_supported,D]
output, lse = flash_mla_with_kvcache(
    q=query,
    k_cache=key_cache,
    block_table=None,
    cache_seqlens=None,
    indices=indices_in_kvcache.unsqueeze(1),
    topk_length=index_length,
    head_dim_v=head_dim_v,
    softmax_scale=softmax_scale,
    tile_scheduler_metadata=sched_meta,
    num_splits=None,
    causal=False,
    is_fp8_kvcache=True,
    enable_batch_invariant=batch_invariant,
    attn_sink=attn_sink,
    extra_k_cache=key_cache_extra,
    extra_indices_in_kvcache=(
        indices_in_kvcache_extra.unsqueeze(1)
        if indices_in_kvcache_extra is not None else None
    ),
    extra_topk_length=index_length_extra,
)
return output[:, :, :num_heads].squeeze(1), lse[:, :num_heads].squeeze(-1)
```

该代码不是把原始请求保持成 `[B,W,H,D]` 后共享一份长度，而是令 **FlashMLA 的 batch 维等于 `total_q`，Sq 固定为 1**。例如两个请求分别验证 3 和 2 个 draft：

```text
原始请求数 B = 2
seqlens_q = [4,3]
total_q = 7

DeepInfer query:       [7,H,512]
FlashMLA query:        [7,1,H_supported,512]
FlashMLA indices:      [7,1,K]
index_length（若传）:  [7]
输出恢复为:           [7,H,512]
```

因此，前文 4.6 提出的“按 query 展平为 Bflash=T、Sq=1”并非没有参考依据的猜想：DeepInfer 的 wrapper 已实际采用这个组织方式。但其物理索引、缓存格式、metadata、主模型和 sampler 已配套，不能据此跳过 SGLang 的适配验证。

**Attention 与接受/拒绝验证是两个阶段。** FlashMLA 负责让每条验证 query 得到对应的 attention 输出；接受 draft 的判断在后续 sampler。`TargetSampling.forward()` 将非 prompt 分到 `_decode()`；`decode_forward()` 准备 verification input，再运行 sampling：[target_sampling.py:196](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/deepinfer/model_executor/layers/target_sampling.py:196)、[target_sampling.py:387](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/deepinfer/model_executor/layers/target_sampling.py:387)。实际 `get_accept_result()` 与 `VerificationResult` 构造见 [target_sampling.py:524](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/deepinfer/model_executor/layers/target_sampling.py:524)。Scheduler 再按实际接受结果修正乐观推进的缓存长度：[scheduler.hpp:1020](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/csrc/engine/scheduler.hpp:1020)。

### 11.5 普通 Decode：同一个 wrapper，只是每请求通常一条 query

没有参与验证的 draft 时，非 prompt 输入每请求只有 1 个 token，因此 `total_q=B`，普通路径传给 FlashMLA 的 Q 是 `[B,1,H_supported,512]`。如果开启 MTP/DSpark，不能再把所有 decode 步都当作 `total_q=B`，应使用 11.4 的逐 query 组织方式。

`_decode_attention()` 的真实 KV 参数映射是：

| DeepInfer 字段 | FlashMLA 含义 | 源码证据 |
|---|---|---|
| `kv_cache.swa_cache` | 主 `key_cache/k_cache` | [attn.py:699](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:699) |
| `kv_swa_index` | 主池物理 slot indices | [input_metadata.py:395](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/deepinfer/model_executor/input_metadata/input_metadata.py:395) |
| `kv_cache.ca_cache` | `key_cache_extra/extra_k_cache` | [attn.py:703](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:703) |
| `kv_ca_index` | 压缩池物理 indices | [input_metadata.py:499](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/deepinfer/model_executor/input_metadata/input_metadata.py:499) |
| `kv_ca_index_len[ratio]`，非 sparse-topk 分支时使用 | compressed `index_length_extra` | [attn.py:695](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:695) |
| `flash_mla_sched_meta_dict[sched_meta_key]` | 对应 attention 配置的 `FlashMLASchedMeta` | [attn.py:719](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:719) |

这里“逐 query 有效范围”也可通过 `-1` 稀疏索引体现，不保证每一种 sparse 分支都显式传 `index_length`。`index_length_extra` 在 dense compressed 分支中才从 metadata 取得，不能把它误写成所有调用都会传入的必选参数。

Decode metadata 会把逻辑索引转换成直接索引缓存的 slot，并建立 `FlashMLASchedMeta` 字典：[input_metadata.py:496](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/deepinfer/model_executor/input_metadata/input_metadata.py:496)。这也是 wrapper 可以传 `block_table=None、cache_seqlens=None` 的原因；不能把这两项 None 理解成没有因果限制或没有分页缓存。

### 11.6 实际还要区分普通 FlashMLA 与融合 FlashMLA

上述公共 wrapper 都先检查 `fused_norm_rope_cast_kwargs is not None`。存在时，Prefill 调融合 `.prefill()`，Decode/Target Verify 调融合 `.decode()`；返回 attention 输出是 `(output_fp8, output_sf)`，不是普通 BF16 tensor。证据：[attention_backend.py:49](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/deepinfer/model_executor/layers/attention_backend.py:49)、[attention_backend.py:103](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/deepinfer/model_executor/layers/attention_backend.py:103)。

融合是否启用由 attention 配置、sparse/packed 条件、batch-invariant 设置、engine type 和 head 数共同决定：[attn.py:91](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:91)。融合参数包含 token positions、cos/sin cache、rope dim、norm eps、WV group 和 per-32 cast 配置：[attn.py:184](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:184)。

普通 wrapper 会把不足 64/128 的 head 数 pad 到支持的尺寸，计算后再切回；融合路径走自己的支持条件，不能直接套用这个 pad 逻辑：[attention_backend.py:6](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/deepinfer/model_executor/layers/attention_backend.py:6)。

SGLang 当前接入计划的 Q 已经经过自身的投影/Norm/RoPE 流程，不能直接把 DeepInfer 的融合参数搬过来再做一遍 Norm/RoPE。要引入融合路径，还必须改 Q 投影权重排列与输出消费链；DeepInfer 下游明确消费 FP8/scale tuple，普通路径才会做独立逆 RoPE/量化：[attn.py:201](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:201)。

### 11.7 Target Verify 不等于 DFlash draft generation

主模型对 draft token 的验证使用 11.4 的主 attention 路径。随后 Sampler 才调用 `mtp_module.decode_forward()` 生成下一批 draft；执行顺序在 [sampler.py:47](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/deepinfer/model_executor/layers/sampler.py:47) 和 [sampler.py:73](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/deepinfer/model_executor/layers/sampler.py:73) 明确可见。

DFlash 自己的 attention 也调用 `decode_mla_mqa_sparse`，但使用 `dflash_kv_index`、`flash_mla_sched_meta_dict['DFlash']`，且不传 extra cache：[attn.py:1108](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/deepinfer/model_executor/models/v4_modules/attn.py:1108)。它不能作为“主模型 Target Verify 使用单 SWA 池、不需要压缩侧”的证据，因为它是另一个模型阶段。

### 11.8 对 SGLang 接入的直接指导

* **Prefill 与 Chunked Prefill**：可以参考 DeepInfer 的 BF16 gather buffer + 合并索引 + sparse Prefill 调用，但要配套当前 SGLang 的请求页表和 request-window，尤其保留 ring 历史先读后覆盖的顺序。按最终 top-k 做 gather 是另一种适配设计，需要单独验证和计时。
* **Target Verify 与 Decode**：可以参考 DeepInfer 将每条 query 展平成 `[total_q,1,H,D]` 的方式，分别构造每行可见的主/extra 索引和长度，无需强行让一个原始请求的全部 draft 共享 `[B]` 长度。
* **性能口径**：DeepInfer 不只是一个 attention 函数替换，还包含 gather buffer/合并索引跨层复用、物理索引准备、投影与 RoPE/cast 融合。对照性能时应分别计入这些条件，不能用其融合路径的收益推断一个带每层 Python gather/转换的 adapter 必然同样快。

可移植的固定版本源码入口：[DeepInfer attention backend](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/layers/attention_backend.py)、[V4 attention runtime](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/deepinfer/model_executor/models/v4_modules/attn.py)、[scheduler](https://github.com/deepseek-ai/DeepInfer/blob/700814822b63fd04b73146b7deb346380cd90351/csrc/engine/scheduler.hpp)。


## 12. SGLang 当前四种场景的 mixed_quant_sparse_flash_mla_dsl 使用举证

核对日期：2026-12-03。分析基线为 `randgun/sglang:dsv41-perf-1202` 的 `ca30f063269bf1e790de1559a9edd28eaff63229`，同时核对本地当前工作树。

**本节范围是 DSV4.1 主模型、Ascend A5/arch35 的默认 DSL 路径。** 本地已有未验证的 FlashMLA 实验分派，但 `SGLANG_USE_DSV41_NPU_FLASHMLA` 默认 False；本节四种场景均按关闭实验开关时描述。开关定义和分派位置见 [environ.py:2135](/Users/ranjiewen/ranjiewen/work/open_code/sglang/python/sglang/srt/environ.py:2135)、[ascend_dsv4_backend.py:2542](/Users/ranjiewen/ranjiewen/work/open_code/sglang/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py:2542)。以下本地行号包含实验分派插入导致的位移；固定提交的原始 DSL 调用位置是 [GitHub L2661](https://github.com/randgun/sglang/blob/ca30f063269bf1e790de1559a9edd28eaff63229/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py#L2661)。

### 12.1 总览：四种场景共享同一个计算算子

| 场景 | SGLang 模式 | 无 padding/CP 时的 Q 行数 T | `cu_seqlens_q` | DSL 计算入口 |
|---|---|---|---|---|
| Prefill | `EXTEND` | `sum(extend_seq_lens)` | `[0,cumsum(本次各请求 Q 长度)]` | `mixed_quant_sparse_flash_mla_dsl` |
| Chunked Prefill | 通常仍为 `EXTEND`；与 Decode 混跑时为 `MIXED` | 本次调度的 chunk/query 行数之和 | 同上，不能用完整历史 KV 长度替代 | 同一个算子 |
| Target Verify | `TARGET_VERIFY` | 固定宽度：`B * W`，`W=spec_info.draft_token_num` | 固定宽度 `[0,W,2W,...,BW]`；ragged 分支读取自己的 indptr | 同一个算子 |
| Decode | `DECODE` | `B` | `[0,1,2,...,B]` | 同一个算子 |

模式枚举把 `EXTEND` 注释为 Prefill，`MIXED` 注释为 chunked prefill 时混合 EXTEND/DECODE；没有独立 `CHUNK_PREFILL` 枚举。证据：[forward_mode.py:20](/Users/ranjiewen/ranjiewen/work/open_code/sglang/python/sglang/srt/model_executor/forward_mode.py:20)。**Chunked Prefill 不等于每次都使用 MIXED。**

还要注意 `ForwardMode.is_extend()` 本身也包含 `TARGET_VERIFY`，所以不能仅凭 `is_extend()` 决定按普通 Prefill 构建 metadata。后端实际显式排除 target-verify/draft-extend，再构造普通 Extend 的 Q 边界。证据：[forward_mode.py:46](/Users/ranjiewen/ranjiewen/work/open_code/sglang/python/sglang/srt/model_executor/forward_mode.py:46)、[ascend_dsv4_backend.py:5177](/Users/ranjiewen/ranjiewen/work/open_code/sglang/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py:5177)。

四种场景共用的主调用链：

```text
各模式构建/刷新 forward_metadata
  → 生成 request-window 或常规 SWA 索引、每 query 的有效长度
  → _compute_kernel_metadata()
      → _dsv41_attention_kernel_metadata()
          → mixed_quant_sparse_flash_mla_metadata_dsl(...)
  → DeepseekV4AscendAttnBackend.forward(..., compress_ratio=0/1/2)
      → _forward_low_ratio_attention(...)
          → mixed_quant_sparse_flash_mla_dsl(q, out=..., lse=..., **attn_kwargs)
```

`forward()` 对 ratio 0/1/2 统一选择 low-ratio V4.1 分支，不按 Prefill/Decode 换一个 attention API；真正的四种场景差异由输入数据和 metadata 承载。证据：[ascend_dsv4_backend.py:5542](/Users/ranjiewen/ranjiewen/work/open_code/sglang/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py:5542)、[ascend_dsv4_backend.py:5399](/Users/ranjiewen/ranjiewen/work/open_code/sglang/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py:5399)。

### 12.2 四种场景共用的算子调用参数

下面按本地默认 DSL 分支简化，省略实验性 FlashMLA 分派与错误检查；不是另一个已实现的新函数。

```python
# 共用 Q：BF16 [T,64,512]，T 是当前实际参与 attention 的 query 行数
# ratio 0：只读 SWA；ratio 1/2：同时读 SWA 和 compressed KV
kwargs = dict(
    ori_kv=pool.get_swa_buffer(layer.layer_id).view(torch.uint8),
    ori_sparse_indices=fm.dsv41_win_sparse_indices,  # [T,1,Kori]
    ori_topk_length=fm.dsv41_win_topk_length,        # [T,1]
    ori_block_table=fm.swa_page_table.to(torch.int32),
    cu_seqlens_q=fm.actual_seq_lengths_q_pa,         # [B+1]
    seqused_q=None,
    seqused_ori_kv=fm.actual_seq_lengths_kv,         # 保留参数
    sinks=self._dsv41_attention_sinks(attn_sink, q.device, head_num),
    metadata=fm.kernel_metadata[
        "win_metadata" if ratio == 0 else f"c{ratio}a_metadata"
    ],
    quant_mode=1,
    softmax_scale=layer.scaling,
    layout_q="TND",
    layout_kv="PA_BBND",
    return_softmax_lse=False,
)
if ratio > 0:
    kwargs.update(
        cmp_kv=pool.get_compress_buffer(layer.layer_id, False).view(torch.uint8),
        cmp_sparse_indices=topk.view(T, 1, -1).to(torch.int32),
        cmp_block_table=getattr(fm, f"c{ratio}_page_table").to(torch.int32),
        seqused_cmp_kv=compressed_lens,              # 保留参数
        cmp_topk_length=getattr(fm, f"dsv41_cmp_topk_length_c{ratio}"),
    )
out = torch.empty(attention_q.shape, dtype=torch.bfloat16, device=q.device)
lse = torch.empty((0,), dtype=torch.float32, device=q.device)
_ds41_ops().mixed_quant_sparse_flash_mla_dsl(
    attention_q, out=out, lse=lse, **kwargs
)
```

参数组装、可选 compressed 侧和真正调用分别见 [ascend_dsv4_backend.py:2647](/Users/ranjiewen/ranjiewen/work/open_code/sglang/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py:2647)、[ascend_dsv4_backend.py:2673](/Users/ranjiewen/ranjiewen/work/open_code/sglang/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py:2673)、[ascend_dsv4_backend.py:2711](/Users/ranjiewen/ranjiewen/work/open_code/sglang/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py:2711)。

| 参数/行为 | 四种场景共同契约 |
|---|---|
| Q 与 heads | 当前 A5 V4.1 要求本 rank 64 个 query heads，D=512；不是把请求整理成 FlashMLA 的四维 Q 后调用 |
| `ori_kv` | FP8 payload + BF16 scales，UINT8 `[Pori,Sori,1,544]`；不先转成 BF16 gather pool |
| `cmp_kv` | ratio 1/2 都是 FP4 payload + BF16 scales，UINT8 `[Pcmp,Scmp,1,320]`；ratio 1 不代表改用 SWA FP8 格式 |
| 读 KV 地址 | ori/cmp logical sparse indices + 各自 block table；request-window 启用时索引及页表共同描述 staging workspace |
| 有效长度 | 两侧分别为 INT32 `[T,1]`；这是每条 query 的长度，不是每请求只给一个 topk 长度 |
| Sink | 始终准备 FP32 `[64]`；缺省输入会变成全 0 sink，而不是 `None` |
| 输出 | caller-owned BF16 `[T,64,512]`；当前不返回给上游使用 LSE，传空 FP32 tensor |
| metadata key | ratio 0→`win_metadata`；ratio 1→`c1a_metadata`；ratio 2→`c2a_metadata` |

头数检查见 [ascend_dsv4_backend.py:3364](/Users/ranjiewen/ranjiewen/work/open_code/sglang/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py:3364)，量化写入与格式见 [dsv4_memory_pool.py:1073](/Users/ranjiewen/ranjiewen/work/open_code/sglang/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py:1073)，sink 处理见 [ascend_dsv4_backend.py:2532](/Users/ranjiewen/ranjiewen/work/open_code/sglang/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py:2532)。

### 12.3 Prefill：Q 边界是本次 extend 长度，KV 保持量化分页存储

普通 Prefill 从 `forward_batch.extend_seq_lens_cpu` 构造 `actual_seq_lengths_q_pa = [0,cumsum(extend lengths)]`，而不是 `[0,cumsum(seq_lens)]`。对应 query 行只覆盖本次要计算的 token，历史缓存前缀不应重新计入 Q。证据：[ascend_dsv4_backend.py:5177](/Users/ranjiewen/ranjiewen/work/open_code/sglang/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py:5177)。

例如两个请求本次分别计算 3 和 2 个 token：

```text
extend query counts = [3,2]
T = 5
q = BF16[5,64,512]
cu_seqlens_q = [0,3,5]
ori_sparse_indices = INT32[5,1,Kori]
ori_topk_length     = INT32[5,1]
cmp_sparse_indices = INT32[5,1,Kcmp]  # ratio > 0 时
cmp_topk_length     = INT32[5,1]
out                 = BF16[5,64,512]
```

逐 query 可见域由以下两类路径生成：

* **未启用 request-window staging**：`_dsv41_window_indices()` 用每行绝对 `positions` 计算窗口起点及有效长度，尾部填 `-1`；bounded replay 的 floor 还能进一步限制可见域：[ascend_dsv4_backend.py:2366](/Users/ranjiewen/ranjiewen/work/open_code/sglang/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py:2366)。
* **启用 request-window**：controller 根据请求、positions、各请求本次 extend 长度构造 layout，将 `layout.indices/lengths` 绑定到 `fm.dsv41_win_sparse_indices/topk_length`，并设置匹配 workspace 的 `swa_page_table`：[npu_request_window.py:511](/Users/ranjiewen/ranjiewen/work/open_code/sglang/python/sglang/srt/hardware_backend/npu/dsv4/npu_request_window.py:511)、[npu_request_window.py:539](/Users/ranjiewen/ranjiewen/work/open_code/sglang/python/sglang/srt/hardware_backend/npu/dsv4/npu_request_window.py:539)。此时必须一起使用 layout 索引与页表，不能再把它当成原始请求的绝对 token id 直接寻址。

`_dsv41_cmp_topk_length()` 对每行位置 p 生成 `min((p+1)//ratio,index_topk)`，再应用 live-row mask；压缩侧不是整块共享一个长度：[ascend_dsv4_backend.py:2389](/Users/ranjiewen/ranjiewen/work/open_code/sglang/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py:2389)。

Prefill 的 attention 与 DeepInfer 的关键差异是：**SGLang DSL 直接从量化分页池读取两侧数据；DeepInfer 的普通 FlashMLA Prefill wrapper 先准备 BF16 单池，再传合并索引。**二者不能仅因为都是 `[T,H,D]` 的 Q 就视作同一个 KV ABI。

### 12.4 Chunked Prefill：沿用 Prefill 入口，前缀位置和当前 chunk 长度独立

调度器在输入超过当前 chunk budget 时计算 `trunc_len`，设置 `req.extend_end = req.prefix_len + trunc_len`，并把请求记为 `new_chunked_req`；它不会在 attention 中选择一个新名字的 DSL 算子。证据：[schedule_policy.py:2005](/Users/ranjiewen/ranjiewen/work/open_code/sglang/python/sglang/srt/managers/schedule_policy.py:2005)、[schedule_policy.py:2037](/Users/ranjiewen/ranjiewen/work/open_code/sglang/python/sglang/srt/managers/schedule_policy.py:2037)。

后端为 Prefill/Chunked Prefill 构造：

* `start_pos` 来自 `extend_prefix_lens`，表示当前块的全局起点。
* `seqused` 是 `cu_q[1:] - cu_q[:-1]`，表示各请求本次 query 长度。

这些字段用于 compressor/metadata，**不要把 `fm.seqused` 与计算调用中的 `seqused_q=None` 混为一谈**。证据：[ascend_dsv4_backend.py:5865](/Users/ranjiewen/ranjiewen/work/open_code/sglang/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py:5865)。

一个已缓存 4096 token、本次计算 1024 token 的简化例子（不含 CP、TP padding 和 bounded replay 额外行）：

```text
mode = EXTEND
extend_prefix_len = 4096
extend_query_len = 1024
positions = [4096,...,5119]
cu_seqlens_q = [0,1024]
q = BF16[1024,64,512]

第 i 行的 SWA 可见域：由 position[i] 和 window_size 决定
第 i 行的 compressed 长度：min((position[i]+1)//ratio, index_topk)
KV 输入：仍为原来的 544B/320B 分页池或 request-window workspace
算子：仍为 mixed_quant_sparse_flash_mla_dsl
```

如果此块与另一请求的一条 Decode query 混跑，可以表现为 `MIXED`，例如实际输入长度 `[1024,1]` 对应 `cu_q=[0,1024,1025]`；后端仍按每条 query 的位置构造索引。启用 bounded replay 后，实际输入还可能含 replay 行，不能总把 T 等同于“这次新增的 prompt token 数”。

当前 SGLang `forward()` 会激活对应 request-window layout；需要时存当前 SWA KV，然后调用 attention，最后 commit 新行回 ring。若有 Q/KV 前处理预先写缓存，则 `save_kv_cache=False` 避免重复写入。证据：[ascend_dsv4_backend.py:5567](/Users/ranjiewen/ranjiewen/work/open_code/sglang/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py:5567)、[ascend_dsv4_backend.py:5587](/Users/ranjiewen/ranjiewen/work/open_code/sglang/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py:5587)。这不能机械等同于直接覆盖 DeepInfer 的原始 SWA ring：SGLang request-window 路径写的是与 layout 匹配的 staging 地址，读写与 commit 需要整体保留。

### 12.5 Target Verify：展平所有验证行，用每行位置约束因果可见域

固定宽度验证分支取 `W = spec_info.draft_token_num`，构造 `cu_q=[0,W,2W,...,BW]`；这里 W 已是该分支使用的验证 query 宽度，不能照搬 DeepInfer 的 `nextn+1` 再无条件加 1。ragged verify 分支改用 `ragged_layout.qo_indptr_device`，不应强制按固定 W 恢复边界。证据：[ascend_dsv4_backend.py:5208](/Users/ranjiewen/ranjiewen/work/open_code/sglang/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py:5208)。

两个请求、固定 W=4、committed prefix 分别为 4096 和 2048 的逻辑示例：

```text
mode = TARGET_VERIFY
B = 2, W = 4, T = 8
q = BF16[8,64,512]                 # DSL 仍接收三维展平 Q
cu_seqlens_q = [0,4,8]
positions = [4096,4097,4098,4099, 2048,2049,2050,2051]
forward_batch.seq_lens = [4096,2048]  # 已提交 prefix
fm.actual_seq_lengths_kv = [4100,2052] # 固定宽度 verify 后的 final length
ori_topk_length = INT32[8,1]
cmp_topk_length = INT32[8,1]
```

`_dsv41_actual_seq_lens_kv()` 明确对 verify 使用 `prefix + W`；ragged 分支则使用各请求的实际 `verify_lens`。不要把 committed prefix 长度当成整个验证块的最终可见容量。证据：[ascend_dsv4_backend.py:2120](/Users/ranjiewen/ranjiewen/work/open_code/sglang/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py:2120)、[ascend_dsv4_backend.py:5247](/Users/ranjiewen/ranjiewen/work/open_code/sglang/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py:5247)。

Final length 是分配/调度容量信息，**不是说验证块的第一条 query 能看到最后一条 draft 的 KV**。每行的 SWA 和 compressed 有效长度仍按其自身 position 生成。每行 Q 只使用自己可见的 sparse prefix，所以同一个 `[T,64,512]` 调用可以容纳多个验证位置，不需要把整块变成同一个 dense causal attention。

压缩器相关的 verify metadata 也有专门逻辑：`start_pos=seq_lens`，固定宽度时 `seqused=live*W`，ragged 时取 `verify_lens`：[ascend_dsv4_backend.py:5906](/Users/ranjiewen/ranjiewen/work/open_code/sglang/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py:5906)。这些字段与 query 的 `cu_q`、positions 和 page tables 必须对应，不能只重排 Q tensor。

Request-window controller 的固定宽度 verify 路径按每请求 W 行构造 layout，graph 路径使用相应 `graph_tokens_per_req`；对应布局和长度写入 DSL 参数。证据：[npu_request_window.py:520](/Users/ranjiewen/ranjiewen/work/open_code/sglang/python/sglang/srt/hardware_backend/npu/dsv4/npu_request_window.py:520)、[npu_request_window.py:567](/Users/ranjiewen/ranjiewen/work/open_code/sglang/python/sglang/srt/hardware_backend/npu/dsv4/npu_request_window.py:567)。源码还存在 ragged 元数据分支，但不能据此声称 ragged 与每一种 request-window/graph 配置的组合都已完成硬件验证。

### 12.6 普通 Decode：每请求一条 Q，依然使用显式 sparse indices

Decode 分支生成 `actual_seq_lengths_q_pa = arange(0,B+1)`，每请求一条 query：[ascend_dsv4_backend.py:5199](/Users/ranjiewen/ranjiewen/work/open_code/sglang/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py:5199)。对应 seq metadata 为 `start_pos=max(seq_lens-1,0)`、`seqused=(seq_lens>0)`：[ascend_dsv4_backend.py:5857](/Users/ranjiewen/ranjiewen/work/open_code/sglang/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py:5857)。

```text
mode = DECODE
B = T = 2
seq_lens = [4100,2052]
positions = [4099,2051]
q = BF16[2,64,512]
cu_seqlens_q = [0,1,2]
ori_sparse_indices = INT32[2,1,Kori]
ori_topk_length     = INT32[2,1]
cmp_sparse_indices = INT32[2,1,Kcmp]  # ratio > 0
cmp_topk_length     = INT32[2,1]
```

它不调用 FlashMLA 的 `flash_mla_with_kvcache`，也不把 Q unsqueeze 成 `[B,1,H,D]` 后走另一个算子；默认路径仍将上面的 TND Q、两个分页池、逻辑索引、页表、逐行长度和 DSL metadata 交给同一个 MQSMLA DSL 调用。

### 12.7 四种场景共同的 metadata、padding 与 Graph 约束

**Metadata 必须与本步长度对应。** `_dsv41_attention_kernel_metadata()` 用两侧每行 topk length、`cu_seqlens_q`、heads、D 和是否存在 compressed side 构造 `win/c1a/c2a` 调度表。已有 buffer 形状相同时使用 `copy_` 更新内容，保持图捕获绑定的地址。证据：[ascend_dsv4_backend.py:2433](/Users/ranjiewen/ranjiewen/work/open_code/sglang/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py:2433)。

**Graph replay 不只是换 Q。** Decode/Verify 的 graph 初始化与 replay 刷新 seq metadata、live mask、request-window layout 和 kernel metadata；A5 的 in-graph hook 也会重新计算窗口和调度表。证据：[ascend_dsv4_backend.py:4012](/Users/ranjiewen/ranjiewen/work/open_code/sglang/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py:4012)、[ascend_dsv4_backend.py:4546](/Users/ranjiewen/ranjiewen/work/open_code/sglang/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py:4546)、[ascend_dsv4_backend.py:2248](/Users/ranjiewen/ranjiewen/work/open_code/sglang/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py:2248)。

**dead/idle/padding 行必须区分。** 整个 idle batch 在 `forward()` 直接返回 zeros，跳过写缓存与 attention；graph bucket 内的 dead 行则依赖逐行长度清零和稳定 live-mask buffer。不能只把全部索引设为 `-1` 却保留非零有效长度，源码明确指出有效 prefix 内的 `-1` 会违反该 DSL 算子契约。Verify 的 idle dummy 还可能有 `seq_lens==1`，所以不能用简单的 `seq_lens>0` 判断所有验证行有效。证据：[ascend_dsv4_backend.py:5564](/Users/ranjiewen/ranjiewen/work/open_code/sglang/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py:5564)、[ascend_dsv4_backend.py:2267](/Users/ranjiewen/ranjiewen/work/open_code/sglang/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py:2267)。

**Q padding 与实际 query 行数不同。** A5 的 `EXTEND/MIXED` 若有 request-window layout，`_dsv41_query_row_count()` 使用 `layout.pos.numel()` 裁出实际 attention 行；算子结束后再把输出 pad 回原 Q 形状。证据：[ascend_dsv4_backend.py:2469](/Users/ranjiewen/ranjiewen/work/open_code/sglang/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py:2469)、[ascend_dsv4_backend.py:2720](/Users/ranjiewen/ranjiewen/work/open_code/sglang/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py:2720)。本节例子省略了这类 padding 和 CP 局部布局，不能直接当作所有分布式配置的固定形状。

### 12.8 与 DeepInfer 四种用法的直接对照

| 场景 | 当前 SGLang 默认 A5 DSL 路径 | DeepInfer 参考路径 | 替换时要保留/补齐的部分 |
|---|---|---|---|
| Prefill | 三维 TND Q，两个量化分页池，同一个 MQSMLA 算子 | BF16 gather pool + 合并索引 → Prefill wrapper | KV ABI 与索引空间转换；或开发原生混合精度分页 Prefill |
| Chunked Prefill | 仍按 extend 本块 Q；全局 start_pos、逐 query window/compressed 可见域 | 同一个 Prefill wrapper；加载历史 SWA 与压缩 KV，注意 ring 覆盖顺序 | 本块与历史长度分离；保留 request-window staging/commit 和因果索引 |
| Target Verify | TND 展平验证行、`cu_q` 分组，每行有自己的有效长度 | Decode wrapper 再把每 query 组织为 `[total_q,1,H,D]` | 使用实际验证行/indptr，不能把所有 draft 合成共享一个长度的请求 |
| Decode | 每请求一条 Q，但仍用 DSL 同一个接口及 metadata | 直接读取 native paged cache 的 FlashMLA Decode wrapper | 两侧 KV 格式、逻辑→物理索引、sink 与 metadata/graph 生命周期 |

本节没有声称四种模式已经在当前 FlashMLA adapter 上全部通过。它记录的是现有 DSL 的输入组织和源码约束，用于后续接入及回归测试。

## 13. SGLang 与 DeepInfer 的 KV Cache 排布、类型对照

本节范围：DSV4.1、Ascend A5/950、主 attention 的 latent dim=512、Indexer K dim=128。SGLang 基线 `ca30f063`，DeepInfer 基线 `70081482`；不混入旧 V4 的 584B/608B/640B 编码或 A3 的 BF16 cache。`P` 表示页/block 数，`S` 表示该池每页 token 数，`r` 为压缩比。

**核心结论：主 attention 两边都是 token 内 `[payload | scales]`，但 scale dtype、字节数和 token stride 不同；Indexer K 的有效 payload 类型相近，物理分区方式仍不同。不能把形状类似或 dtype 都是 uint8 当成 ABI 一致。**

### 13.1 主 attention cache 对照总表

| 对象/维度 | SGLang 当前 A5 DSL | DeepInfer / FlashMLA native |
|---|---|---|
| SWA 物理视图 | `[P,S,1,544]` | `[num_state_seqs,swa_block_size,1,528]` |
| SWA payload | 512 个 FP8 E4M3，512B | 512 个 FP8 E4M3，512B |
| SWA scale | 每 32 元素一组，共 16 个 **BF16**，32B | 每 32 元素一组，共 16 个 **UE8M0/E8M0**，16B |
| SWA 每 token | **544B = 512+16×2** | **528B = 512+16×1** |
| Compressed KV 视图 | `[P,page_size//r,1,320]` | `[P,block_size//r,1,288]`；关闭 FP4 时可为 528B FP8 |
| Compressed payload（FP4） | 512 个 E2M1，两值一 byte，共 256B | 同为 512 个 E2M1，共 256B |
| Compressed scale（FP4） | 每 16 元素一组，共 32 个 **BF16**，64B | 每 16 元素一组，共 32 个 **FP8 E4M3**，32B |
| Compressed 每 token（FP4） | **320B = 256+32×2** | **288B = 256+32×1** |
| 单 token 内排布 | payload 在前、该 token 全部 scales 在后 | 同样 payload 在前、该 token 全部 scales 在后 |
| RoPE 的 64 维 | 包含在全部 512 个量化值中，无单独 BF16 RoPE 尾部 | 同样全部量化，无单独 BF16 RoPE 尾部 |
| 独立 K/V 两份 cache？ | 主 attention 缓存是共享 latent/MQA 视图；`get_value_buffer()` 返回 key buffer | attention 的 latent KV 作为一个 cache record，不能把 512 再当作 K/V 两份相加 |

SGLang 的格式与组大小定义：[dsv4_kv_layout.py:39](/Users/ranjiewen/ranjiewen/work/open_code/sglang/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_kv_layout.py:39)、[dsv4_kv_layout.py:81](/Users/ranjiewen/ranjiewen/work/open_code/sglang/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_kv_layout.py:81)。SGLang ratio-1 和 ratio-2 都采用 compressed FP4 pool，ratio-1 的每页 token 数保留全局 page_size：[dsv4_memory_pool.py:125](/Users/ranjiewen/ranjiewen/work/open_code/sglang/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py:125)。SGLang 的 K/V buffer 复用见 [dsv4_memory_pool.py:868](/Users/ranjiewen/ranjiewen/work/open_code/sglang/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py:868)。

DeepInfer 的三个 canonical format 定义：[cache_common.py:95](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/deepinfer/model_executor/layers/tilelang_ops/cache_common.py:95)；runtime cache 形状说明：[cache_engine.py:144](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/deepinfer/worker/cache_engine.py:144)；FlashMLA 的 token 字节契约：[kv_cache_format.h:5](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/vendor/FlashMLA/csrc/cuda_kernels/kv_cache_format.h:5)。

### 13.2 主 attention 单 token 字节图与偏移

下图地址从左到右增加，区间采用 `[begin,end)`，只画一条 512 维 latent KV record：

```text
SGLang SWA，544B/token
  byte 0                                         512                   544
       |------ 512 × FP8 E4M3 payload，512B -------|-- 16 × BF16 SF，32B --|
       第 g 个 scale 起始 byte = 512 + 2*g，g=0..15

DeepInfer SWA，528B/token
  byte 0                                         512            528
       |------ 512 × FP8 E4M3 payload，512B -------|16 × E8M0 SF|
       第 g 个 scale 的 byte = 512 + g，g=0..15

SGLang compressed FP4，320B/token
  byte 0                         256                             320
       |-- 512 × E2M1，packed 256B --|------ 32 × BF16 SF，64B ------|
       第 g 个 scale 起始 byte = 256 + 2*g，g=0..31

DeepInfer compressed FP4，288B/token
  byte 0                         256                    288
       |-- 512 × E2M1，packed 256B --|--32 × E4M3 SF，32B--|
       第 g 个 scale 的 byte = 256 + g，g=0..31
```

四种主 cache 都不是“每 16/32 个数后面紧跟一个 scale”的交错组织，而是 **该 token 的全部 payload 后面集中放 scales**。跨 token 则是 `[data0|sf0][data1|sf1]...`。DeepInfer 的实际切视图代码明确使用 `records[..., :data_bytes]` 和 `records[..., data_bytes:]`：[cache_common.py:261](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/deepinfer/model_executor/layers/tilelang_ops/cache_common.py:261)。

FP4 的一 byte 打包两个 E2M1 值：偶数位置在 low nibble，奇数位置在 high nibble；这只是存储容器，不是 INT8 量化。FlashMLA 的打包说明/测试见 [quant.py:98](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/vendor/FlashMLA/tests/quant.py:98)。本地 sgl-kernel-npu 参考实现也采用同样 nibble 顺序，但如第 2 节所述，还应对实际运行的 DSL package 做 bit-level 对照。

### 13.3 PyTorch tensor dtype、数值格式和 carrier dtype 必须分开看

| 项目 | SGLang | DeepInfer |
|---|---|---|
| SWA 主 tensor 的分配 dtype | `torch.float8_e4m3fn`，最后一维 544 个 1B 元素 | 原始 cache 为 `torch.uint8`，最后一维 528B |
| SWA 传给 attention 时 | `.view(torch.uint8)`，仍是同一块字节，不是数值转换 | 直接传 byte cache；内部按格式拆 payload/scale |
| SWA scale 的真实语义 | 尾部 32B 是 16 个 BF16，不能按 FP8 数值解释 | 尾部 16B 是 16 个 UE8M0；cache view 的物理 dtype 是 uint8 |
| Compressed FP4 主 tensor | `torch.uint8[...,320]` | `torch.uint8[...,288]` |
| 拆分后的 FP4 payload view | uint8 之类的 packed-byte carrier | helper 可以用 `torch.int8` view 表示 packed payload；不改变 E2M1 数值语义 |
| UE8M0 在辅助 API 中的打包 | Indexer scale buffer 显式 uint8 | 部分返回值按平台 integer dtype 打包，Ascend 为 int16；这不代表把 scale 重新量化成 INT16 |

SGLang 分配 dtype 来自 `kv_info()`，实际池构造使用该 dtype：[dsv4_kv_layout.py:100](/Users/ranjiewen/ranjiewen/work/open_code/sglang/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_kv_layout.py:100)、[dsv4_memory_pool.py:160](/Users/ranjiewen/ranjiewen/work/open_code/sglang/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py:160)。计算调用的 uint8 view：[ascend_dsv4_backend.py:2653](/Users/ranjiewen/ranjiewen/work/open_code/sglang/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py:2653)。

DeepInfer scale 物理 dtype、typed payload view、加载结果的 scale 打包见 [cache_common.py:64](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/deepinfer/model_executor/layers/tilelang_ops/cache_common.py:64)、[cache_common.py:274](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/deepinfer/model_executor/layers/tilelang_ops/cache_common.py:274)、[cache_common.py:195](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/deepinfer/model_executor/layers/tilelang_ops/cache_common.py:195)。Ascend 的 `fp8_sf_type=torch.int16` 见 [platform.py:158](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/deepinfer/platform.py:158)。

因此，**不能对 SGLang 的整个 `float8[...,544]` tensor 做 `.to(BF16)` 来反量化**：尾部 scale 本来就是 BF16 的原始 bytes。应先按 layout 切分 payload 与 scale，再按各自编码解释并相乘。`view(uint8)` 只是字节视图，不会将 544B 自动变成 FlashMLA 的 528B 格式。

### 13.4 Indexer K：都是 68B 有效载荷，但存储组织不同

Indexer K 的 128 维缓存用于稀疏索引打分，不是主 attention 的 512 维 KV，不能把它直接当作 FlashMLA 的 main/extra cache。

| 项目 | SGLang A5 V4.1 Indexer K | DeepInfer Indexer K |
|---|---|---|
| 逻辑 K | 128 个 E2M1 | 128 个 E2M1 |
| Payload | 64B packed FP4 | 64B packed FP4 |
| Scale | 4 个 uint8 UE8M0，每 32 元素一组 | 同为 4 个 UE8M0，每 32 元素一组 |
| 有效字节/token | 64+4=68B | 64+4=68B |
| 顶层存储 | **两个独立 buffer**：`index_k_buffer` 与 `index_scale_buffer` | **一个 byte block 区域**：每 block 先全部 data，再全部 scales |
| 数据 tensor | `[P,S,1,64]`，uint8 | 顶层 `ica_cache` 形状为 `[P,S,1,68]`，uint8，但这一最后维只是容量视图 |
| Scale tensor | `[P,S,1,4]`，uint8，独立分配 | 通过 `split_kv_cache()` 得到 `[P,S,4]` 的 byte scale view |
| 是否 token 内 `[64B data|4B sf]` | 否，两个池 | **也不是**，该 format `token_interleaved=False` |

SGLang 的两个 buffer 分配及形状见 [dsv4_memory_pool.py:275](/Users/ranjiewen/ranjiewen/work/open_code/sglang/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py:275)、[dsv4_memory_pool.py:384](/Users/ranjiewen/ranjiewen/work/open_code/sglang/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py:384)。DeepInfer 的 FP4 index format 见 [cache_common.py:113](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/deepinfer/model_executor/layers/tilelang_ops/cache_common.py:113)，实际分区切片见 [cache_common.py:266](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/deepinfer/model_executor/layers/tilelang_ops/cache_common.py:266)。

```text
SGLang：两个独立地址
  K page:   [data(token0), 64B][data(token1), 64B] ... [data(token S-1), 64B]
  SF page:  [sf(token0),    4B][sf(token1),    4B] ... [sf(token S-1),    4B]

DeepInfer：一个 block 内两个区段
  block base
    |------ S × 64B data records ------|------ S × 4B scale records ------|

  第 t 个 token 的 data 地址 = block_base + t*64
  第 t 个 token 的 scale 地址 = block_base + S*64 + t*4
```

以 `S=64` 为例，DeepInfer 每 block 有 4096B data 和 256B scales，共 4352B；不能按 `block_base+t*68` 去读取一个 token 的 `[data|scale]`。同样，SGLang 的两个独立 tensor 也不能直接 `.view()` 拼成这个 block-wide 排布。要适配 Indexer，仍需要分别传 data/scale view 或执行明确重排。

### 13.5 页大小、stride 与对齐：形状相同也可能不是 contiguous tensor

SGLang 的 compressed pool 每页有 `page_size//r` 条记录；DeepInfer 的 ca/index cache 每 block 也按 `block_size//r` 组织。这里是缩小“每页 token 个数”，不是再把已经给出的 320/288/68B 每 token 宽度除以 ratio。

| 物理寻址项 | SGLang | DeepInfer |
|---|---|---|
| 主 cache 的 token stride | SWA=544B，compressed FP4=320B | SWA=528B，compressed FP4=288B |
| 普通池 page/block stride | 独立 `torch.zeros` 池通常为 `S * row_bytes` | runtime cache 可从更大的 packed block/state storage 切视图，block stride 可大于本层 `S * row_bytes` |
| SWA 第一维 | 普通分页池，或 request-window workspace 的分页 view | state/ring slots，`num_state_seqs`，不是普通 main-cache block bank |
| Indexer data/scale stride | 两个独立池，各自按 64B/4B 递增 | 同一 block 的 data/scale 区段分别按 64B/4B 递增 |
| page/token 对齐 | 主 V4.1 行按 32B 对齐；544、320 均为 32 的倍数 | native FP8 record=528B，仅 16B 对齐；native FP4 record=288B，为 32B 的倍数 |

DeepInfer SWA 的实际 `as_strided` 构造见 [cache_engine.py:351](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/deepinfer/worker/cache_engine.py:351)，压缩 KV 的 block stride 继承更大 `gpu_blocks.stride(0)` 见 [cache_engine.py:396](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/deepinfer/worker/cache_engine.py:396)。因此不要要求所有 DeepInfer cache 都满足整个 tensor 的 `.is_contiguous()`；应检查接口要求的 token 内/页内 stride，并使用实际 block stride。

SGLang request-window 会把每层 workspace 重新 view 为 `[P,S,1,row_bytes]`，这与普通 pool 有相同的行格式，但其 page table 与 sparse indices 描述的是 staging 地址：[dsv4_memory_pool.py:876](/Users/ranjiewen/ranjiewen/work/open_code/sglang/python/sglang/srt/hardware_backend/npu/dsv4/dsv4_memory_pool.py:876)。

**特别容易混淆的 544B：**DeepInfer Ascend store kernel 的注释中，FP8 的 UB 临时行 stride 也是 544B；但它持久化的 GM/cache payload 仍为 528B，并且明确不写 UB padding。这不是 SGLang 的 BF16-scale 544B record。证据：[asc/store_kv_cache.py:256](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/deepinfer/model_executor/layers/tilelang_ops/asc/store_kv_cache.py:256)、[asc/store_kv_cache.py:389](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/deepinfer/model_executor/layers/tilelang_ops/asc/store_kv_cache.py:389)。

### 13.6 Quantizer 也有区别，不只是 scale 存储 dtype 的变化

本地 sgl-kernel-npu 参考实现对 SWA FP8 使用舍入到 2 的幂的 BF16 scale，对 compressed FP4 使用 OCP MX 的幂次 scale，并以 BF16 保存。该参考实现的版本与目标 DSL package 的差异已在第 2 节说明，部署时应再次核对。

DeepInfer 的 main FP4/E4M3-scale 参考量化则按每 16 个值的 `amax/6` 生成 E4M3 scale，再用该 scale 量化 E2M1 payload；不要求 scale 必须是 2 的幂。证据：[cache_common.py:278](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/deepinfer/model_executor/layers/tilelang_ops/cache_common.py:278)。FlashMLA 的 cache 生成测试也直接说明这一规则：[quant.py:98](/Users/ranjiewen/ranjiewen/work/open_code/DeepInfer/vendor/FlashMLA/tests/quant.py:98)。

所以应区分两个目标：

1. **读取已有 SGLang 量化结果并保持其数值语义。** 如果 BF16 scale 可以被 E8M0/E4M3 精确表示，可以保留 payload、仅重新编码 scales 并重排行；否则需要原生 BF16-scale reader 或明确的有损重数量化/回退策略。
2. **从同一份 BF16 latent 重新生成 DeepInfer 风格 cache。** 这会使用另一套 scale 选择/舍入过程，FP4 payload 本身也可能不同，不能声称和 SGLang 原 cache bitwise 相同。

### 13.7 对 Prefill、Decode 和框架接入的影响

* **Prefill / Chunked Prefill**：SGLang DSL 直接读取 544B/320B 的量化分页池；DeepInfer 普通 FlashMLA Prefill 在算子前加载/反量化，形成 BF16 `[total_k,1,512]` 单池，每 token 数据是 1024B，不再附带量化 scale 尾部。这个 BF16 buffer 是临时算子输入，不应误记成其持久 cache 的存储格式。
* **Decode / Target Verify**：DeepInfer 直接把 native 528B/288B 主/extra cache 及物理 indices 交给 FlashMLA。SGLang 现有 544B/320B buffer 即使 `.view(uint8)` 也仍不满足这个 ABI。
* **Indexer K**：两边 68B 的逻辑载荷并不等于相同物理排布；它还属于 Indexer 的 API，不是用来替换 attention main/extra cache 的第三种格式。
* **内存统计**：544→528 每 token 少 16B，320→288 每 token 少 32B；对应旧格式字节数约下降 2.94% 和 10%。这不含 block 对齐、reserved slots、request-window、sharing、HiCache/PD 等额外空间，也不是性能提升比例。

正式 adapter/内核扩展应显式记录 `format、payload dtype、scale format、group size、data offset、scale offset、token stride、page stride`，并让 allocator、writer、reader、cache transfer 使用同一份契约，而不是只根据 shape 最后一维猜格式。

## 14. FlashMLA eager adapter 接入与实机验证（2026-12-03）

### 14.1 已落地代码

* `python/sglang/srt/hardware_backend/npu/attention/dsv41_flashmla_adapter.py`：按 request 的 `cu_seqlens_q` 将 query 映射到 page table；只 gather 当前 query chunk 引用的 KV 行，保留重复索引的 attention 语义，过滤无效索引；不转换整个 cache bank。
* Prefill / Chunked Prefill：将选中的 SWA FP8/BF16-scale 与 compressed FP4/BF16-scale 反量化为同一个 BF16 latent pool，重映射并合并索引，调用 `flash_mla_sparse_fwd()`。
* Decode / Target Verify：保持已有量化 payload，只对可精确表示的 scale 重编码，构造 native 528B main cache 与 288B extra cache，再调用 `flash_mla_with_kvcache()`；每个验证 query 作为一个独立 batch item，保留其可见域。当前 FP4 接受零或 E4M3 可表示范围内的正 2 幂 scale，其他输入回退。
* `ascend_dsv4_backend.py::_try_dsv41_flashmla()`：在 A5 low-ratio attention 的 DSL 调用前分派；成功后保留原有 padded query 行补零。A3 路径沿用原实现。
* `environ.py`：`SGLANG_USE_DSV41_NPU_FLASHMLA` 控制启用，默认关闭；`SGLANG_DSV41_NPU_FLASHMLA_STRICT` 默认关闭，开启时不允许 unsupported 输入静默回退。
* 补充输入设备、整数索引/边界、页表范围、API 能力和 ACL capture 校验。传入 FlashMLA 的 Q 使用 contiguous view。内核运行错误直接暴露，不作为兼容性异常吞掉。

这里仍是 bounded eager 正确性 adapter：存在同步、unique/gather、反量化/repack、临时分配，尚不是零转换生产快路径，也不支持 ACL graph。

### 14.2 启用与独立回归

在已装好 **Ascend 版** FlashMLA 的 SGLang 环境中设置：

```bash
export SGLANG_USE_DSV41_NPU_FLASHMLA=1
# 验证时建议开启：不支持的输入直接失败，避免误把 DSL 回退当成 FlashMLA 成功。
export SGLANG_DSV41_NPU_FLASHMLA_STRICT=1
```

当前需要使用 eager 执行配置；开启 graph 会触发 fallback，strict 模式则报错。正式上线前仍需用完整模型验证请求窗口、CP、PD/HiCache、speculative 分支及各自的 metadata 生命周期。

新增测试 `test/attention/test_dsv41_flashmla_adapter.py` 不依赖完整 SGLang import，可独立执行：

```bash
# CPU：使用独立 attention oracle + FlashMLA API test double。
python test/attention/test_dsv41_flashmla_adapter.py
# Ascend：直接调用已安装的 FlashMLA Prefill / Decode 内核。
python test/attention/test_dsv41_flashmla_adapter.py --real-npu
```

测试的 cache 字节构造和 attention oracle 不依赖 adapter 的 gather/repack helper；按原始逻辑索引、页表、量化值与 scale 计算期望输出。NPU 输出与 CPU float32 attention oracle 对照，使用 `atol=0.04, rtol=0.02`，CPU double 使用 `atol=rtol=0.001`。这只是构造输入的局部验证，不代表任意模型输入的误差保证。

### 14.3 实测结果与范围

在用户授权服务器的 `lph-0921` 容器中执行，算子环境为 `/home/r00648901/deepinfer-setup/activate-ops.sh`：

| 检查 | 结果 |
|---|---|
| CPU 独立回归 | 4 个 test methods，全部通过，2.252s |
| 真实 Ascend FlashMLA 回归 | 4 个 test methods，全部通过，3.563s；不是 DSL 回退 |
| 主矩阵 | Prefill / ChunkPrefill / Decode / Target Verify × SWA-only / SWA+compressed × 64 / 128 heads，共 16 组 |
| 跨 adapter chunk | 35 query，两个请求在 query 17 分界，分别测试 Prefill / Decode，再增加 2 组 |
| 边界 | 非连续物理页、跨页索引、重复索引、内部 -1、零有效长度、某侧为空 |
| 拒绝路径 | 不可精确转换的 FP4 scale、越界物理页均抛出 `FlashMLAUnsupported` |
| 本地静态检查 | 4 个修改/新增 Python 文件 AST 解析通过；tracked 修改文件 diff whitespace 检查通过 |

远端结果日志：`/home/r00648901/deepinfer-setup/logs/sglang-flashmla-adapter-cpu.log` 与 `sglang-flashmla-adapter-test.log`。NPU 测试有 torch_npu 关于 `allow_internal_format=False` 的 base-format 提示，测试正常结束。

**尚未完成的验收**：完整 SGLang 模型运行、与目标 DSL package 的同输入对照（当前算子 venv 未安装 `sgl_kernel_npu`）、真实压缩器输出 scale 覆盖率、ratio-1/2 模型回归、请求窗口/CP/PD/HiCache、graph，以及包含准备开销的同机性能比较。以上测试通过说明 adapter 能正确调用真实算子，不说明框架全链路或加速目标已经验收。

### 14.4 获得稳定加速还需要什么

当前代码先建立可验证的功能路径。下一步应优先让 FlashMLA native reader 接受 SGLang 544B/320B 的 BF16-scale cache，或在现有 writer 处增量维护 native cache，消除每层每步的 gather/repack 与 host 同步。Prefill 进一步需要分页双池混合精度 reader，避免 BF16 gather pool 的带宽与容量成本。

之后再接入可复用静态 buffers、实际物理索引转换与 graph-safe schedule，测量 `index map + prepare + metadata + kernel + output` 总时间，并同原 DSL 比较。仅有算子调用成功或 native cache 字节更少，不能据此宣称 attention 已加速。


## 15. 2026-12-03 本地算子迁移状态

DeepInfer 的 V4.1 KV 量化写入与分页加载源码已迁入 `python/sglang/srt/hardware_backend/npu/dsv4/flashmla_kv_ops/`，`dsv41_flashmla_kv.py` 调用本地算子。运行时不导入 `deepinfer`；FlashMLA 仍使用单独安装的 `flash_mla` 包。迁入代码还要求 TileLang 和 TileKernels，目标锁定版本分别为 0.1.15 与 `370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18`。

此前第 14 节的实机结果验证的是旧 eager adapter；迁移后的 native writer/loader 尚未在真实 NPU 完成数值回归，也未做完整模型或性能验证。当前开关默认关闭。

## 16. 调用前操作、函数职责与数据转换原因

本节描述当前接入代码的行为。`T` 为有效 query 行数，`H` 为 query heads，`K` 为每 query 候选索引宽度，latent dim 为 512。native 格式是 SWA 528B/token、compressed FP4 288B/token；旧 DSL 兼容格式是 544B/320B。第 14 节测试结果不代表本节 native 路径已经完成实机验收。

### 16.1 函数职责

| 函数 | 输入与输出 | 操作目的与必要性 |
|---|---|---|
| `_forward_low_ratio_attention()` | Q、forward metadata、当前层 Cache → attention 输出 | 裁剪有效 Q 行，取得 SWA/压缩池、页表、稀疏索引、有效长度、sink 和 softmax scale；交给 FlashMLA 分派，最后补回填充行 |
| `_try_dsv41_flashmla()` | Q 与组装好的参数 → FlashMLA 输出或旧格式 DSL 回退 | 检查开关与 graph 限制，区分 Prefill 和 Decode/Target Verify；native Cache 不能回退旧 DSL，因为其量化布局不同 |
| `forward()` | Q `[T,H,512]`、两侧 Cache、页表、索引与请求边界 → 输出 `[T,H,512]` | 验证设备、shape 和长度；确定每个 query 所属请求；选择 native Decode 或有界 Prefill/旧格式转换路径 |
| `_map_side()` | 请求内逻辑索引 `[T,1,K]`、页表和 query 所属请求 → 物理索引 `[T,K]` | 将逻辑 token 位置映射成 FlashMLA 可直接寻址的物理位置；超出有效前缀或负索引的项置为 `-1`，有效的越界索引报错 |
| `_select_side()` | 分页 Cache 与逻辑候选 → 唯一物理行列表及紧凑池索引 | Prefill 每个 query chunk 内只加载一次被引用的 Cache 行；逆映射保留候选中的重复项，不改变重复候选的 softmax 语义 |
| `_gather_side()` | 旧格式 Cache 与候选 → 选中 byte records、新索引 | 旧 544B/320B 兼容路径只收集被引用行，避免转换整个 Cache bank；native Decode 不经过此函数 |
| `_compact()` | 含 `-1` 的二维索引 → `[T,1,Kpad]` 与有效长度 `[T]` | 将有效项移到前缀，保留顺序与重复项；宽度补齐为 64 的倍数；供 FlashMLA 的 `topk_length` 前缀语义使用 |
| `_scales()` | 旧格式 byte records → BF16 scale view | payload 与 scale 共用一个 byte record，尾部必须按 BF16 解释，不能按 payload 的 FP8/FP4 类型解释 |
| `_dequantize()` | 旧 FP8/FP4 records → BF16 `[N,512]` | 旧格式 Prefill 需要解包 FP4/解释 FP8，再乘对应分组 scale；当前 Prefill 接口要求 BF16 KV |
| `_repack()` | 旧 records → native 528B/288B 临时分页池 | 仅旧格式 Decode 兼容路径使用：保持 payload，检查并精确重编码 scale；不可精确表示时拒绝转换，不静默重新量化 |
| `native_kv_enabled()` | 启动环境开关 → 布尔值 | 让 allocator 与 writer 共同选择同一个 Cache 契约；切换格式需重建 Cache，不能在运行中仅切 reader |
| `store_flashmla_kv()` | BF16 latent、Cache 与写入 slots → 原地更新 Cache | 调用本地迁入的融合量化/写入算子，直接生成 native 编码；request-window 二维 workspace 使用单个虚拟 block 保持扁平 slot 寻址 |
| `load_flashmla_kv()` | native Cache、排序去重的物理行列表 → BF16 `[N,512]` | 把同页连续行合并成加载区段，交给融合 gather/dequant kernel；结果为 Prefill 临时输入，持久 Cache 不改变 |

源码入口：[adapter](/Users/ranjiewen/ranjiewen/work/open_code/sglang/python/sglang/srt/hardware_backend/npu/attention/dsv41_flashmla_adapter.py)、[native KV 接入](/Users/ranjiewen/ranjiewen/work/open_code/sglang/python/sglang/srt/hardware_backend/npu/dsv4/dsv41_flashmla_kv.py)、[后端分派](/Users/ranjiewen/ranjiewen/work/open_code/sglang/python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py)。

### 16.2 公共准备：从请求索引到 Cache 地址

1. **确定有效 Q。** 上游可能为 batch/graph 准备填充行；只处理实际 query，输出端再补零。Q 使用 TND 组织 `[T,H,512]`。
2. **确定请求归属。** `cu_seqlens_q` 给出每个请求的 query 区间。例如 `[0,2,5]` 表示前两行属于请求 0，后三行属于请求 1。`bucketize` 生成请求编号，供各行选择自己的页表。
3. **应用有效候选范围。** 候选同时满足列号小于该行 `topk_length`、索引非负才有效。窗口和因果可见域已由上游 metadata/indexer 生成，adapter 不再另建因果 mask。
4. **解析逻辑页和页内偏移。** `logical_page = logical // page_size`，`offset = logical % page_size`。
5. **查请求页表。** `physical_page = table[request, logical_page]`，再计算 `physical = physical_page * page_size + offset`。例如页大小 64、逻辑索引 65、页表第 1 页映射到物理页 7，最终物理索引为 449。无效位置在 gather 前夹到安全范围，最终写回 `-1`；有效位置保留逻辑/物理两级边界检查。
6. **整理候选前缀。** `[a,-1,b]` 必须整理成 `[a,b,-1]` 再配 `topk_length=2`，否则前缀长度 2 会漏掉 b。计数是候选数，不是唯一 KV 行数。

边界检查中的 `.item()` 会触发设备到主机同步，这是当前 eager 校验的成本，尚未融合成 graph-safe 索引 kernel。

### 16.3 Native Decode / Target Verify

```text
SWA / compressed 逻辑候选
    → 按请求页表映射物理位置
    → 整理有效前缀与 topk_length
    → Q: [T,H,512] → [T,1,H,512]
    → FlashMLA Decode 直接读取原始 native 分页 Cache
```

每个 query 被组织成独立 batch item，第二维 query length 为 1；Target Verify 每个验证 query 自己的候选可见域仍保留。这个 Q 变形不改变数值；`contiguous()` 仅在布局不满足要求时产生拷贝。

主 Cache 528B、extra Cache 288B 已在 writer 量化生成，**这条路径不做 KV gather、反量化、unique 或 repack**。main/extra 两侧分别传递索引与长度，由 attention 联合处理。每次创建新的 scheduler metadata，因为有效长度变化时不能仅凭 shape 相同复用旧调度。两侧都无有效 KV 的输出行显式清零。

### 16.4 Native Prefill / Chunked Prefill

```text
逻辑候选 → 物理位置 → 每 chunk 去重并保留逆映射
    → 同页连续行合并成 segments
    → 融合 gather + FP8/FP4 反量化
    → BF16 SWA 池与 compressed 池拼接
    → compressed 索引加 SWA 行数偏移
    → 整理索引前缀 → FlashMLA Prefill
```

1. **限制临时内存。** 按候选宽度确定 query chunk 大小，避免长 Prefill 一次生成过大的 BF16 临时池。
2. **去重存储引用。** 对当前 chunk 的物理 KV 行排序去重，得到 `selected`；每个原候选保留指向紧凑池的逆映射。去重不移除 attention 的重复候选。
3. **构造加载区段。** 每行 metadata 为 `[physical_block, source_begin, source_end, dst_offset]`。页大小 64、`selected=[65,66,130]` 时，区段为 `[1,1,3,0]` 和 `[2,2,3,2]`。区段不能跨物理页。
4. **融合加载与反量化。** 本地 kernel 读取 FP8+UE8M0 或 FP4+E4M3，输出连续 BF16 `[N,512]`；避免先 gather byte records 再用多个 PyTorch 操作解包和乘 scale。
5. **合并两侧。** 当前 Prefill API 只接收一个 BF16 KV 池，故拼为 `[SWA; compressed]`。若 SWA 有 `Na` 行，compressed 有效索引增加 `Na`，`-1` 保持不变。
6. **调用算子。** Q 为 `[chunk_T,H,512]`，KV 为 `[Na+Nb,1,512]`，索引为 `[chunk_T,1,Kpad]`，有效长度为 `[chunk_T]`。结果写回对应 query 区间。

BF16 临时池不是新的一次量化，也不是持久 Cache；它是当前 Prefill API 要求的输入。Chunked Prefill 复用此路径，历史上下文与当前块的可见范围由上游候选决定。

### 16.5 为什么格式已对齐仍需转换

| 转换 | Native Decode | Native Prefill | 原因 |
|---|---|---|---|
| 逻辑索引 → 物理地址 | 需要 | 需要 | 框架请求内编号与物理页池编号不同 |
| 去重、逆映射与紧凑池 | 不需要 | 当前需要 | Prefill 接收连续 KV 池，避免重复加载 |
| FP8/FP4 → BF16 | 不需要 | 当前需要 | 当前 Prefill 接口不直接读取 native 分页量化双池 |
| BF16 scale → UE8M0/E4M3 repack | 不需要 | 不需要 | native writer 已直接生成正确编码；仅旧格式兼容路径存在此步骤 |
| 索引前缀整理 | 当前需要 | 当前需要 | 接口使用 topk_length 表示前缀，候选可能含内部无效项 |

后续若 FlashMLA Prefill 原生支持分页量化双池，可进一步去掉紧凑 BF16 池、反量化及两池拼接。当前不能把这些尚存在的准备成本排除在性能对比之外。


## 17. Native-only 收敛

当前 A5 V4.1 固定使用 SWA 528B、compressed 288B；删除旧 544B/320B adapter 转换、格式开关与 DSL 回退。四种模式共用 native 分页 FlashMLA 路径，A3/V4 不属于此修改范围。前文旧路径说明为历史分析。Graph capture/replay、native 数值及性能仍待实机验证，当前仅完成静态检查。
