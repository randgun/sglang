# CANNBot-DSL Mega Recurrent KDA 原理与 S=4/6/8 开发指南

调研日期：2026-12-08。源码基线为 CANN/cannbot-dsl 的提交 [`3f08602dc03de4b52c151b865be96acaf00e7064`](https://gitcode.com/cann/cannbot-dsl/commit/3f08602dc03de4b52c151b865be96acaf00e7064)。本文面向 Ascend 950 推理开发，分析用户指定的 [mega_recurrent_kda README](https://gitcode.com/cann/cannbot-dsl/blob/master/samples/attention/mega_recurrent_kda/README.md)，同时核对实际内核、独立 golden、Snapshot / ReplaySSM / Commit 示例及 DSL 开发文档。

**固定上游基线的 Mega 接口原生支持 S=8，不能直接传入 S=4；本地开发分支已实现 S=4/6，实测状态见第 13 节。** S=8 已返回全部 token 的 hidden output，并在调用方的 state pool 中保存每一步 recurrent state。S=4 可先采用“补齐到 8、只消费前 4 步”的兼容方案；长期应增加独立的 S=4 编译和调度特化。若仅需要递推核心，已有 `fused_recurrent_kda_snapshot` 可处理 S=4/6/8，无须先改造整个 Mega 融合链。

这里将“返回 S=4/6/8”同时解释为返回全部 token 输出、取回逐 token 状态，以及按接受前缀选择下一轮状态。**下文第 1–12 节区分上游接口与接入设计；第 13 节记录本地实现和 NPU 验证证据。**

## 1. 先分清四个接口

| 接口 | 输入边界 | 返回 / 副作用 | S=4/6/8 的使用方式 |
| --- | --- | --- | --- |
| `mega_recurrent_kda` | hidden states、投影权重、Conv 池、SSM 快照池 | 返回 `[B,8,7168]`；原地更新 Conv 池与逐 token SSM 快照 | S=8 直接调用；S=4 需适配或改造 |
| `fused_recurrent_kda`，位于 `fused_recurrent_kda_snapshot` | 已完成投影和卷积的 packed QKV、原始 gate / beta | 返回 `(state_pool, out)`；更新逐 token 快照 | 可作为 S=4/6/8 递推核心；不包含 Mega 的前后投影 |
| `mega_recurrent_kda_replayssm` | hidden states、权重、只读 SSM checkpoint | 返回 hidden output；写 U/K/decay record、更新 Conv 池；不提交 SSM checkpoint | 当前 Mega Verify 仍固定 S=8 |
| `commit_recurrent_kda_replayssm` | checkpoint、replay record、新接受长度 | 返回 `None`；只提交接受前缀到 checkpoint | Commit 支持正数运行时 S，测试包含 S=4/6/8；不意味着 Mega Verify 已支持 S=4 |

Snapshot 适合需要随机访问候选状态的调用方；ReplaySSM 适合只提交某个接受前缀的调用方。二者的状态协议不同，不能仅按函数名称互换。[S3][S4][S5]

## 2. Mega 融合了什么

### 2.1 维度与接口约束

记隐藏维为 `H=7168`，head dimension 为 `D=128`，每分片 head 数为 `N`，投影宽度 `P=N*D`，模型请求数为 `M`。该样例约定：

| TP | N | P | 接口 batch B | 展平行数 T，S=8 |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 24 | 3072 | `4*M` | `32*M` |
| 8 | 12 | 1536 | `8*M` | `64*M` |
| 16 | 6 | 768 | `16*M` | `128*M` |

`1<=M<=32`，输入为连续 BF16 `[B,8,H]`。`H` 在这里是隐藏宽度，不是 head 数；该 Mega 实现也不接受任意 `N=16`。接入服务时须核对上述扩展 batch 与实际 TP rank / 请求的映射，不能把样例的 B 直接当作物理请求数。[S1][S2]（`_validate_mega_hidden`）

六个投影权重要求 BF16 `FRACTAL_NZ`，逻辑 shape 保持“输出通道在前”：QKV `[3P,H]`、decay-A `[D,H]`、decay-B `[P,D]`、beta `[N,H]`、output-gate `[P,H]`、output projection `[H,P]`。传 allocation-root Tensor；Parameter 先 `detach()`。beta 权重须对完整 `[N,H]` allocation root 做 NZ 转换，不能丢掉其物理 padding。Conv 权重推荐预先准备为 ND `[3,N,4,D]`，gamma 为 FP32 ND `[D]`。[S2]（权重校验与公开接口）

该实现执行的是单设备融合计算，源码中没有 TP all-reduce。跨 rank 的通信、部分输出合并应由集成层按模型契约处理。

### 2.2 整体数据流

```mermaid
flowchart TD
    X[BF16 hidden states B×8×7168] --> P[AIC：QKV、decay、beta、output-gate 投影]
    P --> C[AIV：QKV causal Conv1D + SiLU]
    HC[Conv 历史池] --> C
    C --> N[AIV：Q/K L2 normalize]
    P --> G[AIV：逐通道 decay 与 head beta 激活]
    N --> R[AIV：按 token 顺序递推 KDA]
    G --> R
    ST[选择上一轮 SSM 快照] --> R
    R --> SS[每个 token 的 FP32 状态快照写回]
    R --> O[AIV：head 内 RMSNorm × gamma × sigmoid gate]
    P --> O
    O --> W[AIC：输出投影]
    W --> Y[BF16 output B×8×7168]
    C --> CU[更新 Conv speculative 历史]
```

“一个 mixed kernel”意味着一次设备 kernel 启动包含这些阶段，**仍然存在 GM workspace、跨核交接和阶段屏障**。动态控核路径中，`TPStages.execute` 在 frontend main、auxiliary、backend 之间使用显式同步；backend 又按发布块让 AIC 消费 AIV 生成的 gated 输出。[S2]（`TPStages.execute` / `BackendSchedule.backend`）

## 3. 按源码还原数学语义

以下采用 V-first 状态 `F_t∈R^(D_v×D_k)`，`F_0` 为本轮开始前的状态；`F_(t+1)` 表示已经处理候选 token t 的状态，token 从 0 开始。

### 3.1 前端投影、卷积与精度边界

```text
raw_qkv = X @ Wqkv.T                         # GEMM FP32 累加
fa      = BF16(X @ Wa.T)
raw_g   = BF16(fa @ Wb.T)
raw_b   = BF16(X @ Wbeta.T)
raw_z   = BF16(X @ Wz.T)
qkv     = BF16(SiLU(depthwise_causal_conv4(raw_qkv, selected_history)))
```

每个 Q/K/V 通道各自执行四 tap 因果卷积，当前步仅访问三步历史及本步 raw projection。**当前 raw QKV 用 FP32 参与本步卷积，写入未来历史时才舍入为 BF16**；不能先把整块 QKV 舍入为 BF16 再声称与 golden 精度边界完全相同。decay 两级投影之间也存在 BF16 舍入。[S2]（`ConvSiluStage.convolve_sequence`）[S6]

### 3.2 Q/K normalize、decay 与 beta

```text
q_t = Q_t / sqrt(sum(Q_t²) + 1e-6)
k_t = K_t / sqrt(sum(K_t²) + 1e-6)
log_decay_t = lower_bound * sigmoid(exp(A_log) * (raw_g_t + dt_bias))
d_t = exp(log_decay_t)
beta_t = sigmoid(raw_b_t)
```

`log_decay_t`、`d_t` 沿 **key 通道**变化，beta 是每个 token / head 的标量。`lower_bound∈[-5,0]`，因此 decay 在数学上位于 `[exp(lower_bound),1]`；默认常用下界为 -5。这里不能换成 `-exp(A_log)*softplus(...)`，也不能把逐通道 decay 换成 GDN 的单个标量。[S2]（`normalize_qk` / `activate_g_beta`）

### 3.3 Recurrent delta 更新

```text
decayed = F_t * d_t[None, :]                 # 每列施加 key decay
pred    = decayed @ k_t                      # [D_v]
u_t     = beta_t * (v_t - pred)              # [D_v]
F_(t+1) = decayed + u_t[:, None] * k_t[None, :]
o_t     = scale * (F_(t+1) @ q_t)            # [D_v]
```

输出读取的是**更新后的状态**。源码把 `scale` 提前乘到 normalized query 上，数学上等价于上式；默认常用 `128**-0.5`。工作状态、归约、更新与快照均使用 FP32。`recur_step` 的主要 SIMD 工作是先归约 `F_t*(d_t*k_t)`，再计算 residual，最后更新状态并顺带计算输出，而不是为每个 token 启动一个独立 kernel。[S2]（`RecurrentKDAStage.recur_step`）

### 3.4 输出归一化和投影

```text
normed_t = o_t / sqrt(mean(o_t², head_dim) + rms_norm_eps)
gated_t  = BF16(normed_t * gamma * sigmoid(raw_z_t))
y_t      = BF16(concat_heads(gated_t) @ Wo.T)
```

RMSNorm 沿每个 head 的 D 维执行，不沿整个 P 或 H 维归一化；gamma `[D]` 由所有 head 共享。Q/K 的固定 epsilon `1e-6` 与输出 RMSNorm 的运行时 `rms_norm_eps` 是两个参数。[S2]（`OutputGateStage`）[S6]

## 4. CANNBot-DSL 内核的实现组织

### 4.1 读源码的顺序

以固定提交中的 `mega_recurrent_kda.py` 为准，推荐按下面顺序阅读，而不是从第一个历史模板一直读到文件末尾：

| 入口 / 类 | 约略行号 | 关注问题 |
| --- | ---: | --- |
| `mega_recurrent_kda`、`_execute_mega_call` | 4751、4772 | 20 参数、校验、当前 stream 配额、返回值 |
| `specification`、`compiled_entry` | 4625、4673 | 动态 B/N、固定 S、NZ 静态槽及编译缓存 |
| `plan`、`TPStages.execute` | 4078、4556 | 32 AIC 特化与其他配额路径如何分发 |
| `BackendSchedule.backend` | 4485 | `(batch,head)` 任务、输出发布、延迟末步快照 |
| `run_recurrent_wave` | 948 | 每个任务连续执行 S 步、预取下一 token / 任务 |
| `ConvSiluStage` | 536 | 三行历史、BF16 历史边界、因果性 |
| `RecurrentKDAStage`、`OutputGateStage` | 627、830 附近 | FP32 状态、SIMD 归约、RMSNorm 与 gating |

行号仅用于当前提交导航；永久引用见文末源码链接。[S2]

### 4.2 AIC 与 AIV 分工

AIC 承担大投影 GEMM，数据沿 GM / L1 / L0A、L0B / L0C 搬运。AIV 承担 Conv、激活、归一化、递推与状态写回。普通动态 backend 使用 `get_block_idx()*2+get_subblock_id()` 给 AIV 分配完整 `(batch,head)` 任务，再以 `2*core_count` 跨步处理下一任务。因此：

- batch / head 之间可以并行；同一个状态的 token 链须按依赖顺序执行。
- 完整 head 的 `128×128` FP32 状态为 64 KiB，在当前任务中驻留 UB；不用每一步重新读取整个初态。
- token 输入、output gate 使用双槽 RingBuffer 预取；快照也有两个槽，避免 GM 写回占用工作状态。
- 循环末尾可预取下一 `(batch,head)` 的输入和初态，隐藏搬入延迟。[S2]（`run_recurrent_wave` / `BackendSchedule.backend`）

这些是当前实现的具体调度，不意味着 DSL 会自动把任意 Python 递推改写成相同流水。

### 4.3 动态维不等于任意 shape

`specification()` 将 head、batch、pool extent 设为动态维，但 `rows=8*b` 写死 S。三组 NZ 权重通过静态 ABI 槽覆盖 `N=6/12/24`，运行时选择实际的一组，其余组占有未使用存储；源码说明完整 TP sweep 会保留约 370 MiB 的这类槽。[S2]（`specification` / `_weight_slots`）

编译 callable 按设备缓存；workspace 当前以 `(N,B,device)` 为 key，宽度依次为：

```text
Q、K、V、decay、gate：各 P
beta：16 * ceil(N/16)
fa：128
另有 FP32 [128,128] norm scratch
```

Q workspace 在后端还会承载 gated output，体现阶段复用。共享 workspace 的调用需要外部串行化；多个 stream 同时使用同一缓存项并不安全。支持的 AIC 配额为 8/16/24/28/32，AIV 须至少为其两倍；读的是输入设备当前 stream 的有效配额，不能只看物理核总数。[S1][S2]

### 4.4 同步必须与真实读写流水匹配

`Buffer` / `RingBuffer` 帮助框架识别本核搬运、计算及槽位复用的依赖，但跨 Block 的 GM 交接仍需要显式同步。Mega 的 `publish_vector_grid_to_cube` 包含 AIV MTE3 发布、AIC 接收、ack、再向 AIC grid 发布的过程；不能删成一个标量布尔标记。[S2]（135 行附近）[D4][D5]

部分 backend 通过 `defer_final_snapshot=True` 延迟末步状态存储，并在后面的发布点显式写回第 7 步。扩展 S 时既要改循环，还要改这个延迟路径。`onchip_rewind(reset_sync_id=True)` 用于阶段间复用片上资源，必须先完成旧阶段的使用者，不能把它当成普通无依赖内存释放。[S2]（`BackendSchedule.backend`）

## 5. S=8：如何取回输出和全部状态

### 5.1 两类返回值

公开 Python 函数只返回 `Y[B,8,H]`。SSM 结果已经写入传入的 `recurrent_state[R,N,D,D]`；`ssm_state_indices[B*8]` 给出每个 token 的写入槽。可以在普通 Python 包装层返回池及索引，避免复制全部快照：

```python
import torch
from mega_recurrent_kda.mega_recurrent_kda import mega_recurrent_kda

def mega_with_state_handles(call):
    # call 是按公开参数名准备的字典；输入为 [B,8,7168]。
    y = mega_recurrent_kda(**call)
    batch = y.shape[0]
    slots = call["ssm_state_indices"].view(batch, 8)
    return y, call["recurrent_state"], slots
```

若下游确实需要连续 `[B,8,N,D,D]`，再显式 gather：

```python
def gather_snapshots(state_pool, slots):
    batch, steps = slots.shape
    heads, dv, dk = state_pool.shape[1:]
    selected = state_pool.index_select(0, slots.reshape(-1).long())
    return selected.view(batch, steps, heads, dv, dk)
```

上述包装层不是 `@host` 函数；DSL `@host` 负责启动且返回 `None`，普通 Python 包装层才返回 Tensor / tuple。`index_select` 会增加设备计算、分配和拷贝；返回池及索引则不需要把每个快照再复制一遍。[S2]（`_invoke_multicore_launch`）[D2]

### 5.2 初态选择和快照写入

令 `I=ssm_state_indices.reshape(B,S)`，调用前已有历史快照，`a_old=num_accepted_tokens`：

```text
initial_slot[b] = I[b, max(a_old[b]-1, 0)]
F_0[b]         = pool[initial_slot[b]]
pool[I[b,t]]   = F_(t+1)[b]，t=0..S-1
```

`a_old` 选择**本轮开始前**的历史状态，不是本轮新算出来的接受长度，也不会缩短输出。`a_old=0/1` 都选 `I[b,0]`，0 不会自动生成零状态或恢复独立 checkpoint。SSM 槽 0 是合法槽；Conv 槽 0 却是不可写的空槽，不能混用规则。[S2]（934、948 行附近）[S3]

要取回每一步状态，必须保留不同 token 对应的不同槽，建议整轮 `B*S` 个输出槽互不重复；不同请求的槽不能重叠。初始状态可以位于本请求某个将被覆盖的输出槽，但若需要拒绝全部候选后回退，调用前必须另存原 checkpoint。

### 5.3 按本轮新接受长度选状态

对本轮接受长度 `a_new[b]∈[0,S]`，需要的 checkpoint 为：

```text
a_new > 0：pool[I[b, a_new-1]]
a_new = 0：调用前单独保存的 F_0[b]
```

下列代码展示 GPU 上的选择逻辑；调用方先保证接受长度范围合法：

```python
def choose_committed_state(state_pool, slots, accepted_new, checkpoint_before):
    batch = slots.shape[0]
    rows = torch.arange(batch, device=slots.device)
    token = (accepted_new.long() - 1).clamp_min(0)
    chosen_slots = slots[rows, token].long()
    candidate = state_pool.index_select(0, chosen_slots)
    keep_candidate = (accepted_new > 0).view(batch, 1, 1, 1)
    return torch.where(keep_candidate, candidate, checkpoint_before)
```

`checkpoint_before` 必须在 Mega 调用前按实际初态映射 gather / clone。这里选出的 state 是新张量；如要提交到独立持久池，再按目标映射写入。Conv 历史也必须按相同接受前缀选择或恢复，不能只恢复 SSM 而继续使用完整 proposal 后的卷积状态。

## 6. S=4：三条可实施路线

### 6.1 仅需递推核心：使用已有 Snapshot 算子

若投影和 Conv 在其他算子中完成，优先调用 `fused_recurrent_kda_snapshot.fused_recurrent_kda`。它具有独立的序列长度处理，支持 BSND / BNSD / TND，并返回 state pool 和输出；S=4 不受 Mega 的 S=8 校验限制。[S3]

```python
from fused_recurrent_kda_snapshot.fused_recurrent_kda_snapshot import (
    fused_recurrent_kda,
)

# q、k、v：[B,S,N,128]，S 可取 4 或 8；已经完成投影、Conv 和 SiLU。
mixedqkv = torch.cat((q, k, v), dim=2).flatten(2).contiguous()
# beta_logits：[B,S,N,1]；gate_logits：[B,S,N,128]。
# state_pool：[R,N,128,128]；indices：[B*S]；accepted_old：[B]。
state_pool, out = fused_recurrent_kda(
    mixedqkv, state_pool, beta_logits, gate_logits,
    128 ** -0.5, A_log, dt_bias, lower_bound=-5.0,
    layout_qkv="BSND", ssm_state_indices=indices,
    num_accepted_tokens=accepted_old,
)
snapshots = gather_snapshots(state_pool, indices.view(q.shape[0], q.shape[1]))
```

其中 `out[B,S,N,128]` 是 KDA head 输出，**还不是 Mega 的 `[B,S,7168]`**；仍需执行 RMSNorm、output gating 和 Wo 投影。该方案是组件化实现，不应拿单独 recurrent kernel 时间与完整 Mega 时间比较。

本仓的 `kda_target_verify` 也有多步状态接口，但当前 torch-native 参考的原始 gate 路径使用 softplus，128 维 normalize 的 epsilon 也不同。接入 Mega 语义前要统一公式、布局和精度边界，不能仅传 `cache_steps=4` 就认为完全等价。[L1]

### 6.2 暂不修改 Mega：S=4 补齐为 S=8

适用条件是仍满足 Mega 的 TP、batch、权重等限制，并允许计算 4 个无效后缀。完整保留 S=8 的 Conv 池容量和状态映射，只消费前 4 个 token：

```python
def mega_s4_via_s8(hidden4, call):
    batch, steps, width = hidden4.shape
    assert steps == 4 and width == 7168
    hidden8 = hidden4.new_zeros((batch, 8, width))
    hidden8[:, :4].copy_(hidden4)
    args = dict(call)
    args["hidden_states"] = hidden8
    # args 的 indices 长度仍须为 B*8，Conv L>=10，SSM R>=B*8。
    # accepted 参数仍表示上一轮历史，不能为了“只算4步”强行设为4。
    output8 = mega_recurrent_kda(**args)
    slots8 = args["ssm_state_indices"].view(batch, 8)
    return output8[:, :4].contiguous(), args["recurrent_state"], slots8[:, :4]
```

因果 Conv 和 KDA 递推使前 4 步在数学上不依赖后 4 步。真正的集成验证仍须比较前缀输出、全部有效快照和下一轮输出；不同 GEMM / 调度路径也可能改变浮点舍入。

必须满足以下状态条件：

1. 后 4 步仍会计算并写 Conv / SSM。给它们分配有效且不覆盖前缀的独立 SSM 槽；不能把多个 padding token 都映射到前缀最后一个槽。
2. 只读取前 4 步的快照；不得把第 7 步状态作为 S=4 的最终状态。`slots8[:,:4]` 可能不连续，交给要求连续的后续 kernel 前显式 materialize。
3. Conv 的 `[2:10]` 仍写入 8 步 raw QKV。下一轮按真实接受长度选择三行历史，且须验证所选历史不含 padding；全拒绝时保留或恢复调用前历史。
4. 只把 prefix 截断输出并不会降低本轮 Mega 的工作量，不能把这条兼容路线当作 S=4 性能优化。

### 6.3 长期方案：增加原生 S=4 特化

建议先生成 S4 / S6 / S8 三个明确的编译契约，正确性稳定后再考虑一个动态 S callable。源文件中不少 `8` 表示 TP、mask 或核配额，**不能全局替换**。

| 修改位置 | 当前固定点 | S4 / S6 / S8 设计要求 |
| --- | --- | --- |
| `_validate_mega_hidden` | 仅接受 `[B,8,7168]` | 校验 S 属于 `{4,6,8}`，保持 N / TP / batch 约束 |
| `specification()` | `rows=8*b`、Conv tokens 最小 10 | 将 S 引入编译契约；S4 行数 `4*b`，最小 Conv 长度为 6，但混合服务宜保留 10 |
| `plan`、`_core32_plan` | `rows=model_batch*TP*8` | 显式接收 S，按真实行数重新选 template |
| frontend / Conv 模板 | 多处 `self.seq_len=8`、`main_rows//8` | 序列循环及 batch-row 换算全部使用 S |
| backend | 传入 `seq_len=8`、`publish_rows//8` | token 预取、发布组大小、尾任务映射一致改造 |
| 延迟快照写回 | `indices[batch*8+7]` | 改为 `indices[batch*S+(S-1)]`，每种 fast path 都覆盖 |
| workspace cache | `(N,B,device)` | 加入 S，防止 S4 缓冲区被 S8 复用 |
| compiled cache / Native 导出 | 当前每设备一个 Mega callable | 明确区分 `(device,S)` / 三个 export，或严格验证动态规格 |
| Meta / 图模式 schema | Meta 也调用 S8 校验 | 修改 Meta 和后端一致，state alias 与副作用声明保留 |

最容易漏掉的是 **S4 引入更小的行尾块**：例如 TP4、模型 batch=1 时，`B=4`、`B*S=16`，小于当前常见 32/64 行路径。N384 模板对完整行块的要求、N256 的尾掩码、auxiliary 小行块、输出发布计数都需验证。第一版可先走容易审查的通用路径，再逐个启用 32 AIC 的特化 schedule。[S2]（`main_geometry` / `plan` / `BackendSchedule`）

### 6.4 S4 和 S8 切换时怎样接历史

`ssm_state_indices` 的步长由本轮 S 决定。不能把上一轮 S8 的扁平索引直接按 S4 解读，也不能把上一轮的接受数 8 原样传入一个仅有 4 槽的映射。

可采用明确的重绑定流程：先按旧布局及旧接受结果取出所需 checkpoint，保存到新布局的初始槽，再为本轮生成新的 `I_new[B,S_new]`，令本轮 `accepted_old=1` 指向这个已准备的初始槽。先 gather 所有源，再 scatter 新目的，避免原地重排时覆盖其他请求尚未读取的状态。

Conv 同理：先从旧 speculative 历史中选出应保留的三行，再安装到新调用的历史区域，使新 `conv_accepted=1` 从 `[0:3]` 读取。混用 S4 / S6 / S8 时保留 `L>=10`，不要随 S4 缩小池后丢掉上一轮 S8 仍需读取的历史。若算法允许真正的零接受，应有独立 checkpoint / Conv 历史，不能依赖 `max(a-1,0)` 代替回退协议。

## 7. 若只提交接受前缀，评估 ReplaySSM

Snapshot 为每一步写完整 `D×D` 状态；ReplaySSM 在 Verify 保存本步 `u_t`、normalized `k_t` 和 `d_t`，Commit 再对前 `a_new[b]` 步顺序执行：

```text
F = F * d_t[None,:] + u_t[:,None] * k_t[None,:]
```

Verify 的 `recurrent_state` 是只读 `[B,N,D,D]` checkpoint；Commit 才原地更新它。Commit 的接受数为 0 时 checkpoint 不变。这与 Snapshot 中“accepted 选择旧池中哪一个初态”的含义不同。Conv 仍由 Verify 更新，其回退 / 历史选择须单独处理。[S4][S5]

下面是 **每个 batch/head/token 的记录字节数**，不是完整算子总流量，也不是实测速度比：

| 记录方式 | 数据 | D=128 字节数 |
| --- | --- | ---: |
| FP32 Snapshot | 一个 `[D,D]` 状态 | 65,536 |
| 当前 ReplaySSM | FP16 U `[D]`、FP16 K `[D]`、FP32 decay `[D]` | 1,024 |

逐步记录大小相差 64 倍；Replay 还需要 checkpoint 与 Commit 流量，而且 U/K 的 FP16 记录会影响数值误差。按该样例 `B*N=96*M` 换算，模型 batch=1 的 S8 快照最小占用为 48 MiB，replay record 为 0.75 MiB；S4 分别是 24 MiB 和 0.375 MiB。调用方 state pool 若留有更多槽，实际分配会更大。

如果需求只是“Verify 所有候选、提交接受前缀”，优先比较 Snapshot 与 ReplaySSM 的完整 Verify+Commit 链；如果需要任意候选分支的完整状态，Snapshot 的随机访问优势仍然有价值。当前 Mega Replay Verify 同样固定 S8，不能用 Commit 的动态 S 能力推导 Verify 已支持 S4。

## 8. CANNBot-DSL 开发指南

### 8.1 环境与版本固定

当前上游根 README 列出 DSL 0.8.5、CANN 9.2.0+、Ascend 950PR / 950DT（3510）、Linux x86_64 / aarch64；Mega 示例 README 的依赖说明仍写 0.8.0。以已选提交和实际 SDK 配套做回归，不能把两个版本声明当作已经验证的任意组合。[D1][S1]

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
# 在已有、与 CANN 配套的 Python / torch / torch_npu 环境中执行。
python -m pip install cannbot-dsl==0.8.5
python -c 'import cannbotdsl as cbd; print(cbd.__version__, cbd.__file__)'
python -c 'import torch, torch_npu; print(torch.__version__, torch_npu.__version__, torch.npu.is_available())'
npu-smi info

git clone https://gitcode.com/cann/cannbot-dsl.git
cd cannbot-dsl
git checkout 3f08602dc03de4b52c151b865be96acaf00e7064
```

CANN 9.3 起 Toolkit 可随附 DSL；安装 PyPI 版本后仍须检查实际导入路径，避免 `PYTHONPATH` 使 Toolkit 自带版本优先。macOS 可阅读源码和做静态检查，执行这些 NPU 示例需要上述 Linux NPU 环境。[D1]

### 8.2 四层程序结构

| 层 | 职责 | 不应混淆的地方 |
| --- | --- | --- |
| 普通 Python wrapper | 检查 shape / format / device、分配输出和 workspace、算 tiling、缓存 callable | 可以返回 Tensor / tuple |
| `@host` | 按 grid 启动 kernel | 入口用于编译 / 调用；返回 `None` |
| `@kernel` | 描述设备任务、内存通路、SIMD / Cube / SIMT 计算 | 从 `@host` 中直接启动 |
| `@jit` | DSL 内部可复用辅助逻辑，沿用调用位置的执行环境 | 不是可直接从普通 Python 调用的 torch 编译器入口 |

DSL 是显式的：开发者决定分块、存储位置、缓冲深度和协作方式。自动同步覆盖已识别的缓冲依赖，不能替代任务划分与算法依赖分析。[D2]

### 8.3 从一个最小 SIMD 核开始

先写一个固定 64 元素 FP32 的 `y=2*x`，验证 GM→UB→register→UB→GM；不要一开始复制 Mega 的数千行 schedule。下面使用上游公开的 Buffer、VF、reg 和 Host 启动接口组织示意代码，实际运行仍需相应 NPU 环境：[D3]

```python
import torch
import torch_npu
import cannbotdsl as cbd

@cbd.kernel
def scale64(x, y):
    src = cbd.Buffer(cbd.MemLoc.UB, x.dtype, cbd.make_layout((64,)))
    dst = cbd.Buffer(cbd.MemLoc.UB, y.dtype, cbd.make_layout((64,)))
    cbd.mem_copy(src, x)
    with cbd.vf(mode="simd"):
        mask, _ = cbd.reg.update_mask(64, elem_bits=32)
        value = cbd.reg.vload(src)
        value = cbd.reg.vadd(value, value, mask=mask)
        cbd.reg.vstore(dst, 0, value, mask)
    cbd.mem_copy(y, dst)

@cbd.host
def launch_scale64(x, y):
    scale64[1](x, y)

def scale64_tensor(x):
    assert x.shape == (64,) and x.dtype == torch.float32
    y = torch.empty_like(x)
    launch_scale64(x, y)
    return y
```

随后依次增加循环、尾掩码、多 Block、双缓冲，再尝试小矩阵乘和 C/V 混合。先确认布局和所有消费者，再加重叠。

### 8.4 Buffer、RingBuffer 和同步

`Buffer` 表示固定片上区域，`RingBuffer(depth=2)` 提供两个可轮转的槽；`next_write()` / `next_read()` 各自推进位置。一次消费有多个读者时保存取得的 Tensor 并供多个读者使用，不要为了第二次读取而错误地再推进 `next_read()`。[D4]

每个槽至少列清四件事：生产者在哪条流水写、消费者在哪条流水读、如何通知数据已就绪、哪个事件证明最后一个消费者已完成。跨 Block GM 交接、Scalar DCache 可见性、VF 内重叠 UB 访问分别遵守对应规则；不能用一个 `vec_sync_all()` 覆盖所有类型的依赖。[D5]

增加 buffer depth 时按“shape×元素字节×depth”计算，并合计所有同时活跃区域。Mega 的 FP32 state、双槽 snapshot、投影 tile、VF 临时区及同步资源不能分别计算后各自声称能放入 UB。资源 rewind 前完成旧阶段读者。

### 8.5 编译、动态 shape 与 Native 发布

开发阶段可以由 Host 调用触发在线编译，也可以显式 `cbd.compile(host_fn, *TensorSpec)`。要让一个二进制覆盖多个 B，声明 `Dim` 并让设备逻辑真正消费这个动态维；把 shape 填入 TensorSpec 不会自动消除内部固定的 `8`。

Mega 当前导出与测试命令为：

```bash
export PYTHONPATH="$PWD/samples/attention${PYTHONPATH:+:$PYTHONPATH}"
python -c 'from mega_recurrent_kda.mega_recurrent_kda import export_mega_recurrent_kda; export_mega_recurrent_kda()'
python -m pytest -q test/attention/mega_recurrent_kda/test_mega_recurrent_kda.py -m npu

python packaging/native/build.py --list
python packaging/native/build.py --ops=mega_recurrent_kda
# 如需 Snapshot / Replay / Commit，按登记名选择相应算子。
```

Native wheel 安装使用构建输出的实际路径；`--ops` 与 `--group` 互斥。安装后使用 `ops.mega_recurrent_kda...` 包路径，避免源码 `PYTHONPATH` 遮蔽安装产物。以 `CANNBOTDSL_BINARY_MODE=require` 检查是否真正命中预编译二进制，防止隐式 JIT 把缺少的 S4 profile 掩盖掉。[D6][D7]

保存单独 AOT 程序时，`.so` 与配套 `.so.meta.json` 一起部署。构建 / 部署的 CPU 架构、NPU 目标和 CANN / DSL 配套都需要匹配。

### 8.6 调试和性能测量

在编译前开启生成代码与设备源码诊断：

```bash
export CANNBOTDSL_DUMP_ASCENDC=1
export CANNBOTDSL_DUMP_DIR="$PWD/operator-dump"
export CANNBOTDSL_AIC_ERROR_DEBUG=1
```

查看生成的 `kernel.asc`、规格 metadata、运行时输入及 tiling；设备异常源码定位需要重新编译带行号的产物，事后只打开环境变量不补齐旧二进制。性能测量前关闭 dump / debug，避免输入回读和文件输出干扰。[D8]

```bash
msprof --application="python run_mega_case.py" \
  --task-time=on --ai-core=on --output=./profile
```

`run_mega_case.py` 应由开发者准备固定 shape、独立初始状态、正确性比较及重复采样。识别目标 `Op Name` / `Task Type` / `Block Num` 后读取 `Task Duration(us)`，编译耗时、Host 调用耗时、graph 区间与设备任务耗时分别报告。[D9]

Mega 会原地更新状态，A/B 测量必须从相同 checkpoint / Conv 历史开始；恢复状态、清缓存的时间是否计入应明确。同形状比较 S4 native 与 S8 padding 时，记录实际有效 S、状态快照 / gather 是否纳入计时、核配额、冷 / 热缓存及实际负载频率。README 的性能数据不能直接预测新 S4 方案，也不能把 snapshot 与 Replay Verify 的时间单独排列成完整链路排名。

## 9. S4 / S6 / S8 改造的验收清单

| 测试维度 | 应验证的结果 |
| --- | --- |
| S=4、6、8；TP4/8/16；模型 batch=1/2/7/25/32 | 输出 `[B,S,H]`，与各自独立 golden 比较；小行块 / 非整齐批次数正确 |
| 8/16/24/28/32 AIC 及当前 stream 配额 | 仅运行设备实际支持的配额，检查所有参与核同步及尾任务 |
| accepted_old=0/1/中间值/S | 精确匹配初态槽，不截断本轮输出；0 的行为按接口契约测试 |
| accepted_new=0/1/4/8，按有效 S 限制 | 每步快照、接受前缀提交、全拒绝回退正确 |
| 非连续且互不冲突的槽映射 | 未选 SSM 槽、未选 Conv 槽和 Conv 空槽严格不变 |
| Conv 历史与 SSM 快照 | 两类状态一起检查，不只比较最终 hidden output |
| S4 padding vs S4 golden | 比较前 4 步输出、有效快照、Conv 下一轮的三行历史及下一轮输出 |
| S8→S4、S4→S8；重复调用 | 旧接受状态重绑定正确，workspace 不串 shape |
| 非默认 stream / 共享 workspace | producer 输入就绪、consumer 正确等待；重叠调用按设计隔离或拒绝 |
| torch.compile / Native require | Meta、alias、副作用与实际 backend 一致；无隐式 JIT 补缺 |

上游 Mega golden 独立计算 Conv、gate、所有 recurrent 快照和最终投影，测试采用 `atol=rtol=0.005`，不可变池区域使用零容差。新实现先保持该精度合同；不要以调宽门限解决布局或同步错误。[S6]

建议按四个阶段交付：**先复现固定 S8 → 用独立 Snapshot 核验证 S4/8 状态协议 → 完成 S4 通用 Mega 路径及跨 S 切换 → 再启用小 batch / 32 AIC 专用流水并测完整链路**。

## 10. S=6 的具体适配要求

S=6 与 S=4 一样，当前不能直接传入上游 Mega。组件化 Snapshot 路线按真实 S=6 运行；兼容路线把 `[B,6,H]` 补齐到 `[B,8,H]`，仅返回 `output8[:,:6].contiguous()` 和 `slots8[:,:6]`。保留 S8 的池容量，后两步使用独立槽；真实接受长度不能超过 6。上文 `mega_s4_via_s8` 可推广为检查 `steps in (4,6,8)` 的包装，所有 prefix 切片改用 `steps`，不改变 accepted 的历史选择含义。

原生特化要把 S 纳入 compiled / workspace / graph cache key，所有 token 循环、`batch*S+t`、延迟末步 `S-1` 与发布组大小一起修改。S6 的 Conv 最小长度是 8；混合 S4/6/8 服务仍建议保留 L>=10。尤其 `publish_rows//S` 只有整除时才有意义：32/64/128 行块不能直接套用到 S6；按完整请求组织发布块，例如先用 `publish_batches`，再令 `publish_rows=publish_batches*S`，或引入明确的行尾掩码和完成计数。TP4、模型 batch=1 的真实行数为 24，必须覆盖小于 32 的尾块。

按样例 B*N=96*M 换算，模型 batch=1、S6 的 FP32 快照为 36 MiB，Replay record 为 0.5625 MiB；这只是记录大小，不是实测性能。验收增加 S6、接受长度 0/1/3/6、S4↔S6↔S8 切换、TP4 小 batch、ragged 有效长度小于 6 的场景。S6 原生 Mega 仍是待实现和 NPU 验证的方案。

## 11. 接入 GLM5 Next 整网

### 11.1 本地代码依据与现有链路

本节核对本地 SGLang 工作区，HEAD 为 `0cc18ebfd71934659552ee06df7edd62ac50a462`；具体行为以当前工作区代码为准。相关文件：

- [glm5_next.py](../../../../../python/sglang/srt/models/glm5_next.py)：`Glm5NextLinearAttention`，约 353 行起；`forward_qkvbfg` / `forward_qkvbfg_fused` 与 `forward`，约 663–759 行。
- [RadixLinearAttention](../../../../../python/sglang/srt/layers/radix_linear_attention.py)：通过当前 attention backend 路由。
- [Ascend KDA backend](../../../../../python/sglang/srt/hardware_backend/npu/attention/ascend_kda_backend.py)：`forward_decode`、`forward_extend`、`_forward_target_verify` 和 `AscendKDAHybridLinearAttnBackend`。
- [通用 KDA backend](../../../../../python/sglang/srt/layers/attention/linear/kda_backend.py)：对照状态协议和 GPU 路径；NPU 接入应首先改 Ascend 路径。

```text
Glm5NextLinearAttention.forward
  CP interleave → sequence order
  QKV / beta / forget-gate / output-gate 投影
  self.attn → RadixLinearAttention → AscendKDAAttnBackend
    decode / extend / target_verify
  o_norm(core_attn_out, output_gate)
  o_proj（RowParallelLinear）
  sequence order → CP interleave
```

当前 `_prepare_fused_decode` 是 CUDA SM90/SM100 条件分支，不是可直接复用的 NPU 注册入口；它还通过 `_k3_onorm_consumed` 防止重复执行 output norm。新 NPU 分支要有自己的能力检查和消费标志，不能只去掉 CUDA guard。

### 11.2 必须先做模型兼容性检查

Mega 示例固定 H=7168、全局 head=96、局部 N=6/12/24；GLM 模型从 `config.linear_attn_config` 读取 head 数、D、Conv 宽度，从 `linear_attn_tp_size()` 计算 local heads，hidden size 也由配置给定。文件中另有 hidden_size=4096 的优化场景，不能假定所有 GLM 配置符合 Mega。也不能把样例 `B=model_batch*TP` 照搬成服务端真实请求数，或在每个 rank 把请求复制 TP 份。

接入 guard 至少检查：NPU 3510、实际 hidden size、local heads、D=128、Conv=4、实际 S∈{4,6,8}、BF16 权重与激活、是否量化 / LoRA、gate lower_bound 是否存在、当前 stream 核配额、状态 dtype/stride、CP / DP / TP token 布局，以及是否为顺序链验证而非树状候选。任一项不满足就走现有路径。

GLM output gate 是两级投影 `g_b_proj(g_a_proj(x))`，原 Mega 的 output gate 是一级 `[P,H]` 投影。不能直接把 g_b 权重当作 Wz。虽然实数上可以合成 `Wz=Wg_b@Wg_a`，但这会改变中间舍入和权重成本；第一版应保留两级投影，或让新 DSL 核显式实现两级。融合权重路径还存在 `fused_qkvbfg_a_proj` / `fused_bfg_a_proj` 与 `fused_fg_b_proj`，必须按当前真实布局提取，不能假设始终有 `qkv_proj`、`f_a_proj` 等属性。

### 11.3 推荐先接 recurrent 核，保留外层投影和通信

第一阶段在 `AscendKDAAttnBackend._forward_target_verify` 内增加 DSL Snapshot adapter，保留模型投影、现有 Conv 和 `o_norm/o_proj`。当前代码先按 `draft_token_num` 组织 dense / ragged token，执行 `causal_conv1d`，再用 `fused_kda_gate(..., lower_bound=layer.lower_bound)` 与 FP32 sigmoid 激活 beta，最后调用本仓 `kda_target_verify`。

替换点是最后一个 recurrent 调用，而不是整个模型 forward。DSL Snapshot 接收原始 gate / beta，会在内部激活；因此 adapter 应接入保留的 `dense_a/dense_b` logits，不能把已经激活的 gate 再激活一次。另一种做法是为 DSL 核新增明确的 preactivated 输入合同，复用现有 FP32 激活。两种方式都要验证 Q/K epsilon、gate 公式、FP32 工作状态、BF16 边界与原 checkpoint 一致。

| SGLang 数据 | 当前语义 | DSL 适配要求 |
| --- | --- | --- |
| `cache.temporal`、`metadata.mamba_cache_indices` | 真实请求持久初态及映射 | 只读取本轮初态；不要在 Verify 提前提交全部 proposal |
| `cache.intermediate_ssm`、`intermediate_indices` | 按请求 scratch 槽保存每步快照 | 写回既有 scratch 的正确布局，不能用请求 ID 代替物理槽 |
| `draft_token_num`、`query_start_loc`、ragged layout | 本轮宽度与各请求有效 token 范围 | S4/6/8 分别处理；dense 后恢复原 packed 顺序 |
| `cache.conv[0]` | Conv 持久 / speculative 历史 | 第一阶段沿用现有 Conv，避免同时重写两套回退协议 |
| backend 返回值 | `[1,T,local_heads,D]` 的 core output | 恢复此 shape，外层继续 norm/gate 和 o_proj |

上游 Snapshot 把初态和输出快照放在同一 pool；现有 SGLang 接口把 `temporal` 与 `intermediate_ssm` 分开。优先扩展 DSL 内部入口，显式接受 `initial_state_source + initial_state_indices + intermediate_states_buffer + intermediate_state_indices`，直接复用现有 allocator 与 scratch。若先用临时合并池做功能原型，必须计入 gather/scatter 开销，且预分配固定地址；它不是零拷贝的生产方案。

当前 Ascend Verify 已支持通过 dense scatter 适配 ragged，再恢复 packed 输出；DSL adapter 应复用这些元数据，不用 CPU `.item()` 重建请求边界。不要假设 `draft_token_num` 就等于用户配置的额外 draft 数，必须以本轮 `ForwardBatch.spec_info` 的实际合同为准。

### 11.4 状态提交沿用现有 Hybrid 后处理

当前 `AscendKDAHybridLinearAttnBackend.update_mamba_state_after_mtp_verify` 使用 `forward_state_slots()` 取得 working / track 槽，并调用 `move_intermediate_cache_kda`，按 `last_correct_step_indices` 从 scratch 提交到持久 temporal，保持 V-first `(V,K)` 索引；Conv 另有 rollback / snapshot 处理。第一阶段继续走这条链，避免同时提交两次。

注意这条链消费的是具体步骤索引，不可未经核对就当作接受计数传给 Mega 的 `num_accepted_tokens`。应分别定义 `accepted_count`、`last_step_index` 和输入 checkpoint 槽，并对 0 接受、额外校验 token、ragged 请求建立明确映射。当前 NPU backend 的 `supports_speculative_conv_state_snapshots=False`；若后续新核写 Conv 快照，须同步修改能力标志及 scratch 分配、布局和 rollback 消费者，不能只改一个布尔值。

### 11.5 第二阶段融合 Conv / norm，第三阶段再考虑全 Mega

第二阶段可融合 Conv+KDA，验证稳定后再融合 output norm/gate；返回 core 输出或 gated 输出时使用明确的 consumed 标志，保证外层不会重复 normalize 或 sigmoid。当前模型只在普通 decode 的 CUDA 路径使用 `_k3_onorm_consumed`，不能据此假设 target verify 已有同样交接。

全 Mega 会绕过 `self.o_proj`。因此必须保留 `RowParallelLinear` 的 `reduce_results`、`linear_attn_parallel_group()` 和 layer-boundary 的求和合同：DSL 输出只是 rank-local 投影结果，通信 / 归约需要恰好执行一次。更稳妥的第一版全融合边界止于 gated head output，仍调用原 `o_proj`。若确实融合 Wo，再显式提供等价的 TP reduction 与边界接口，并保留前后的 CP 排序变换。

权重 NZ 转换放在权重加载完成后的 NPU prepare 阶段，不放每次 forward；重载权重时按固定 buffer 地址刷新，避免捕获图持有旧权重。Conv 的 FP32 权重转 BF16、gamma、A_log 与 dt_bias reshape、两级投影的中间 dtype 都需与原实现逐项比较。量化和 LoRA 未覆盖前直接 fallback，不通过简单反量化假装保持原性能合同。

### 11.6 图模式、分发与整网验收

建议新增可控的 NPU DSL backend 开关，默认保留现有后端。编译和 workspace 在图捕获前准备；缓存 key 至少包含 device、layer/权重版本、S、batch bucket、local heads、dtype、布局和核配额。同一缓存项不允许并发读写；采用每 stream / 每捕获实例 workspace 或明确串行化。S6 不能复用 S4 容量，ragged padding 请求也必须屏蔽状态写入。

验收分为：单 recurrent 对照 → 单 GLM linear-attention 层的输出、Conv、每步 SSM 对照 → 多轮 S4/6/8 speculative verify+commit → 完整 GLM 模型短生成及长上下文 → TP/CP、图捕获和服务并发。覆盖全部接受、部分接受、全拒绝、请求重排与释放复用、跨 S 切换；性能报告同时给单层设备耗时与整网 TPOT / 吞吐 / 端到端时延。普通 decode 是 S=1，prefill 是更长 / ragged 序列，在新核没有覆盖时继续原 backend，不把 S4/6/8 Verify 实现误作全部模式的替代。

以上描述集成合同与目标方案。本地已修改模型、backend 并实现 eager adapter，当前验证范围及尚未完成的整网验收见第 13 节。

## 12. 固定版本参考资料

以下源码均固定到本次调研提交；官方在线文档链接用于日常检索，行为以所选版本为准。

- **[S1]** [Mega README](https://gitcode.com/cann/cannbot-dsl/blob/3f08602dc03de4b52c151b865be96acaf00e7064/samples/attention/mega_recurrent_kda/README.md)：接口约束、池语义、回归与性能口径。
- **[S2]** [Mega 全部实现](https://gitcode.com/cann/cannbot-dsl/blob/3f08602dc03de4b52c151b865be96acaf00e7064/samples/attention/mega_recurrent_kda/mega_recurrent_kda.py)：本文主要源码依据，函数名可用于页面内搜索。
- **[S3]** [Snapshot README](https://gitcode.com/cann/cannbot-dsl/blob/3f08602dc03de4b52c151b865be96acaf00e7064/samples/attention/fused_recurrent_kda_snapshot/README.md)、[Snapshot 实现](https://gitcode.com/cann/cannbot-dsl/blob/3f08602dc03de4b52c151b865be96acaf00e7064/samples/attention/fused_recurrent_kda_snapshot/fused_recurrent_kda_snapshot.py)。
- **[S4]** [Mega ReplaySSM README](https://gitcode.com/cann/cannbot-dsl/blob/3f08602dc03de4b52c151b865be96acaf00e7064/samples/attention/mega_recurrent_kda_replayssm/README.md)。
- **[S5]** [Commit ReplaySSM README](https://gitcode.com/cann/cannbot-dsl/blob/3f08602dc03de4b52c151b865be96acaf00e7064/samples/attention/commit_recurrent_kda_replayssm/README.md)。
- **[S6]** [Mega 独立 CPU golden 与测试](https://gitcode.com/cann/cannbot-dsl/blob/3f08602dc03de4b52c151b865be96acaf00e7064/test/attention/mega_recurrent_kda/test_mega_recurrent_kda.py)。
- **[D1]** [环境准备](https://cannbot-dsl.gitcode.com/zh/guide/getting-started/environment.html)、[固定版本环境说明](https://gitcode.com/cann/cannbot-dsl/blob/3f08602dc03de4b52c151b865be96acaf00e7064/docs/zh/guide/getting-started/environment.md)、[上游根 README](https://gitcode.com/cann/cannbot-dsl/blob/3f08602dc03de4b52c151b865be96acaf00e7064/README.md)。
- **[D2]** [程序组织与执行](https://cannbot-dsl.gitcode.com/zh/guide/model-overview.html)、[装饰器](https://cannbot-dsl.gitcode.com/zh/api/language/decorators.html)。
- **[D3]** [SIMD 快速入门源码文档](https://gitcode.com/cann/cannbot-dsl/blob/3f08602dc03de4b52c151b865be96acaf00e7064/docs/zh/guide/getting-started/add-simd.md)。
- **[D4]** [RingBuffer](https://gitcode.com/cann/cannbot-dsl/blob/3f08602dc03de4b52c151b865be96acaf00e7064/docs/zh/guide/programming/model/data-organization/ring-buffer.md)、[缓冲区自动同步](https://gitcode.com/cann/cannbot-dsl/blob/3f08602dc03de4b52c151b865be96acaf00e7064/docs/zh/guide/programming/model/memory-model.md)。
- **[D5]** [核间同步与数据共享](https://gitcode.com/cann/cannbot-dsl/blob/3f08602dc03de4b52c151b865be96acaf00e7064/docs/zh/guide/programming/advanced/synchronization.md)。
- **[D6]** [离线编译与部署](https://gitcode.com/cann/cannbot-dsl/blob/3f08602dc03de4b52c151b865be96acaf00e7064/docs/zh/guide/programming/compilation/aot-packaging.md)。
- **[D7]** [Native 构建与打包](https://gitcode.com/cann/cannbot-dsl/blob/3f08602dc03de4b52c151b865be96acaf00e7064/packaging/README.md)、[算子登记表](https://gitcode.com/cann/cannbot-dsl/blob/3f08602dc03de4b52c151b865be96acaf00e7064/packaging/native/operators.json)。
- **[D8]** [生成代码与设备异常定位](https://gitcode.com/cann/cannbot-dsl/blob/3f08602dc03de4b52c151b865be96acaf00e7064/docs/zh/guide/programming/debugging/ascendc-dump.md)。
- **[D9]** [性能测量与分析](https://gitcode.com/cann/cannbot-dsl/blob/3f08602dc03de4b52c151b865be96acaf00e7064/docs/zh/guide/programming/debugging/performance-measurement.md)。
- **[L1]** `sgl_kernel_npu` 依赖中的 `implementation/torch_native/attention/kda/kda_target_verify.py` 参考实现及其公开 API 文档。

上游示例和文档采用 [CANN Open Software License Agreement Version 2.0](https://gitcode.com/cann/cannbot-dsl/blob/3f08602dc03de4b52c151b865be96acaf00e7064/LICENSE)。本文代码片段用于解释和适配 Ascend 上的调用 / 开发流程；实际实现、版本配套和设备精度须按对应项目验证。

[S1]: https://gitcode.com/cann/cannbot-dsl/blob/3f08602dc03de4b52c151b865be96acaf00e7064/samples/attention/mega_recurrent_kda/README.md
[S2]: https://gitcode.com/cann/cannbot-dsl/blob/3f08602dc03de4b52c151b865be96acaf00e7064/samples/attention/mega_recurrent_kda/mega_recurrent_kda.py
[S3]: https://gitcode.com/cann/cannbot-dsl/blob/3f08602dc03de4b52c151b865be96acaf00e7064/samples/attention/fused_recurrent_kda_snapshot/README.md
[S4]: https://gitcode.com/cann/cannbot-dsl/blob/3f08602dc03de4b52c151b865be96acaf00e7064/samples/attention/mega_recurrent_kda_replayssm/README.md
[S5]: https://gitcode.com/cann/cannbot-dsl/blob/3f08602dc03de4b52c151b865be96acaf00e7064/samples/attention/commit_recurrent_kda_replayssm/README.md
[S6]: https://gitcode.com/cann/cannbot-dsl/blob/3f08602dc03de4b52c151b865be96acaf00e7064/test/attention/mega_recurrent_kda/test_mega_recurrent_kda.py
[D1]: https://gitcode.com/cann/cannbot-dsl/blob/3f08602dc03de4b52c151b865be96acaf00e7064/docs/zh/guide/getting-started/environment.md
[D2]: https://gitcode.com/cann/cannbot-dsl/blob/3f08602dc03de4b52c151b865be96acaf00e7064/docs/zh/guide/programming/model/model-overview.md
[D3]: https://gitcode.com/cann/cannbot-dsl/blob/3f08602dc03de4b52c151b865be96acaf00e7064/docs/zh/guide/getting-started/add-simd.md
[D4]: https://gitcode.com/cann/cannbot-dsl/blob/3f08602dc03de4b52c151b865be96acaf00e7064/docs/zh/guide/programming/model/data-organization/ring-buffer.md
[D5]: https://gitcode.com/cann/cannbot-dsl/blob/3f08602dc03de4b52c151b865be96acaf00e7064/docs/zh/guide/programming/advanced/synchronization.md
[D6]: https://gitcode.com/cann/cannbot-dsl/blob/3f08602dc03de4b52c151b865be96acaf00e7064/docs/zh/guide/programming/compilation/aot-packaging.md
[D7]: https://gitcode.com/cann/cannbot-dsl/blob/3f08602dc03de4b52c151b865be96acaf00e7064/packaging/README.md
[D8]: https://gitcode.com/cann/cannbot-dsl/blob/3f08602dc03de4b52c151b865be96acaf00e7064/docs/zh/guide/programming/debugging/ascendc-dump.md
[D9]: https://gitcode.com/cann/cannbot-dsl/blob/3f08602dc03de4b52c151b865be96acaf00e7064/docs/zh/guide/programming/debugging/performance-measurement.md
[L1]: ../../python/sgl_kernel_npu/sgl_kernel_npu/implementation/torch_native/attention/kda/kda_target_verify.py


## 13. 本地实施与实测记录（2026-12-08）

### 13.1 实现范围

本地分支位于 `build/research/cannbot-kda-20261208/upstream`，上游基线仍为本文开头的提交。`mega_recurrent_kda.py` 将 S 纳入编译、workspace 与调度缓存，支持 S4/S6/S8。S6 的逻辑 M 同时满足 16 行矩阵对齐和 `2*S` 递推配对；尾组仅在完整行数满足时选择 N384，辅助 Fa/beta 尾投影由 block 0 唯一负责，避免多核重复写。新增 S4/S6 的 AOT export 入口；Native 打包登记和 AOT 成品尚未验证，本次使用 Python JIT。

GLM 的输出 gate 是 `BF16(BF16(X @ Wga.T) @ Wgb.T)`，不能用 `Wgb @ Wga` 合并成一个矩阵。新增可选 `output_gate=[B,S,P]` BF16 输入，跳过 Mega 内部单级 Wz 投影，将两级原始 gate 交给外部计算。该模式使用独立编译和 workspace 缓存项；保留原来的参数调用方式。

### 13.2 单算子精度证据

环境：远端独立目录 `/home/r00648901/megakda-verify-20261208-codex`，容器 `lph-0921`，cannbotdsl 0.8.5，Torch/torch_npu 2.13，物理卡 7（逻辑卡 0）。其他 SGLang 服务持续运行，未停止或重置服务。以下为功能验证；共享卡耗时不能作为独占卡性能结论。

| 测试 | 结果 | 覆盖 |
| --- | --- | --- |
| TP8 S4 smoke | 1 passed，73.29 s | mb1；可用 8/16/24/28 核配额，每档重复执行 |
| TP8 扩展 S4/S6 | 9 passed，113.47 s | 多 batch、S6、尾组与核配额 |
| external output gate | 4 passed，175.37 s | `(S,B)=(4,8),(6,8),(6,24),(8,8)` |
| GLM eager adapter 状态合同 | 4 passed，91.77 s | S4/S6 × 实际 B1/B3；slot0、scratch 重排/容量8、temporal 不变 |

精度使用独立 CPU golden，`atol=rtol=0.005`；检查最终 hidden、完整 Conv 池、每步 SSM 快照及未触碰槽位；不是只比较最终输出。测试日志为远端 `s4-smoke.xml`、`tp8-s46.xml`、`external-gate.xml` 及对应日志。测试 wall time 含编译，不是算子延迟。

### 13.3 GLM verify 接入

本地 SGLang `models/glm5_next.py` 在 target verify 投影之前选择 `megakda_verify_eligible`，直接调用 `AscendKDAAttnBackend.forward_megakda_verify`，返回 rank-local `[T,7168]`，随后保留 CP 排序恢复。不能把该结果写进 Radix 期望的 `[1,T,N,D]` head-output buffer。

启用方式：在每个 TP rank 设置 `SGLANG_NPU_MEGAKDA_VERIFY=1`，默认加载本仓算子；仅需覆盖版本时再设置 `SGLANG_MEGAKDA_MODULE=/实际路径/mega_recurrent_kda.py`；使用 TP8、BF16、hidden 7168、总 heads 96、head dim 128、Conv K4、实际 draft_token_num 4/6/8、线性候选链。当前是 **eager 原型**，须禁用图捕获才能走该路径；图捕获、LoRA、SP、需要内部 row-parallel reduction 的配置和分支树回退原后端。模型权重首次使用时准备 NZ 副本，重新 prepare 权重时失效缓存。

adapter 保留两级 gate 的 BF16 中间值；将实际 batch 补成 8 的倍数，真实 SGLang slot 0 映射到私有 Conv slot 1。每个 padding 请求使用隔离的 SSM 区域，仅 live 请求写回 Conv 和既有 `intermediate_ssm` scratch。不修改 persistent `temporal`；接受前缀提交仍由原 Hybrid 后处理负责。S4/S6 写 scratch 的前 S 步，保留容量 8 的剩余步骤及未使用请求行。

当前私有 Conv/SSM 池包含 gather/scatter 和分配开销，元数据校验包含 CPU 同步；它是用于验证合同的 eager 原型，尚非固定地址、零拷贝生产实现。输出投影融合后返回 local partial，要求 `o_proj.reduce_results=False` 和 `use_decode_attn_tp=False`，不能额外或遗漏执行归约。完整模型权重加载、TP8 生成、verify+commit 多轮精度、图模式和整网吞吐尚未验收，不能据单算子通过宣称完成整网替换。

### 13.4 原始小算子链对比口径

独立构建原始仓库 `HEAD` 的 `causal_conv1d` AscendC 扩展，构建目录为远端 `kernel-base`，通过 `PYTHONPATH=kernel-base/build/torch/package` 使用，不安装到现有服务环境。基线实际为 **AscendC Conv + Triton gate/KDA + torch 投影/epilogue**，并非全 AscendC。

`run_mega_case.py` 要求两条路径先通过相同 CPU golden 的 0.005 精度门槛，失败即拒绝性能比较。每轮从相同状态恢复，恢复在计时区间外，A/B 交替执行；NPU Event 区间含 host 提交导致的设备空隙，不等于 msprof kernel task duration。Mega 的 QKV→Conv 使用 FP32 raw accumulator，而原始链 QKV 输出为 BF16，需如实记录此精度边界差异。性能 JSON 与日志保留原始样本，MFU 需用核实的卡型/峰值与明确 FLOPs 口径计算，不能把减少 launch 带来的加速直接等同于 MFU。


S4 首轮 A/B（TP8，N12，B8，warmup3、交替10轮）结果：Mega p50 **2.062 ms**，原始小算子链 p50 **1.255 ms**，基线/Mega = **0.61×**。这是共享卡 Event 区间，当前 Mega 更慢，不构成优化达标。相对 CPU golden 的最大绝对误差分别为 Mega output `7.629e-06`、SSM `3.641e-07`、Conv `2.441e-04`；原始链 output `3.052e-05`、SSM `9.985e-06`、Conv `2.441e-04`。全部通过精度门槛。

本地复现材料保存在 `build/research/cannbot-kda-20261208`：`run_mega_case.py`、`test_verify_adapter.py`、`megakda_verify.py` 和 `results/`。该目录被 Git 忽略；需将下述补丁/归档一并交付，不能仅提交设计文档后假定实现已入库。


S6 首轮 A/B（相同 B8、warmup3、10轮）结果：Mega p50 **2.222 ms**、原始链 p50 **1.653 ms**、基线/Mega **0.74×**；两条路径全部精度检查通过。`msprof` 启动与导出流程结束，但明确报告设备目录无采集数据，未产生有效 op summary，因此没有主核 task duration 或可靠 MFU 数据。物理卡信息为 Ascend950DT / 9572，当前可用 28 AIC；未用其他子型号峰值代替本卡 BF16 峰值。

可提交的实现快照与复现步骤见 [本仓复现入口](../README.md)，避免忽略目录中的研究源码随清理丢失。


单级 Wz 样例路径的图重放测量（共享卡、每项 warmup5、交替30轮，输出/Conv/SSM 均再次校验通过）：

| S，接口 B8，TP8 | Mega p50 | 原始链 p50 | 基线/Mega |
| --- | ---: | ---: | ---: |
| 4 | 0.147 ms | 0.296 ms | 2.01× |
| 6 | 0.137 ms | 0.306 ms | 2.23× |

该结果把固定地址的单算子片段捕获到 NPUGraph 中，减少 Python 提交间隙。它说明 eager wrapper/提交开销对首轮计时有显著影响；不能据此宣称 GLM adapter 已支持图捕获，也不包含 adapter 私有状态池搬运、CPU 元数据校验、TP 通信或完整模型执行。GLM 保留两级 gate 的独立结果需单独列出。


GLM 两级输出 gate 路径（两个原始 BF16 GEMM + Mega external-output-gate；基线使用相同两个 GEMM）也完成精度及图重放测试：

| S，接口 B8，TP8 | Mega p50 | 原始链 p50 | 基线/Mega |
| --- | ---: | ---: | ---: |
| 4 | 0.139 ms | 0.271 ms | 1.95× |
| 6 | 0.144 ms | 0.337 ms | 2.34× |

每项 warmup5、交替30轮，所有 hidden、Conv、SSM 检查均通过 0.005 门槛；最大 output 绝对误差 Mega `3.815e-06`、基线 `3.052e-05`。这些是随机单算子输入的结果，不替代真实模型激活精度验收。原始数据为 `glm-gate-graph-s4.json` / `glm-gate-graph-s6.json`，复现命令在上面的 `--graph` 命令增加 `--two-level-output-gate`。


## 14. SGLang 仓库内的直接测试入口

后续以本节及 [README](../README.md) 为准。第 13 节中的 `build/research` 和远端目录是首次验证的历史路径；现在已抽取到本 SGLang 仓库，不再作为运行依赖。

- 算子：`python/sglang/srt/hardware_backend/npu/attention/cannbot/mega_recurrent_kda.py`。
- 模型 adapter：`python/sglang/srt/hardware_backend/npu/attention/megakda_verify.py`，默认使用同目录 `cannbot/` 内的算子；仅显式设置 `SGLANG_MEGAKDA_MODULE` 时覆盖。
- 精度与性能：`test/manual/npu/megakda/`，包含独立 CPU golden、S4/S6 测试、adapter 测试、A/B benchmark、环境说明和原始样本。
- 本文与上游许可随用例保存，外部源码 checkout 不再需要；cannbotdsl、torch_npu、基线所需 sgl_kernel_npu/Triton 仍是安装依赖。

迁移后的测试直接加载本仓算子文件，避免为了单算子测试导入整个模型运行时。模型默认 loader 和测试 loader 共用模块标识，防止重复注册 torch.library。迁移验证在远端独立 SGLang 目录执行，不覆盖现有服务代码。


扩展 adapter 测试：7 passed，90.70 s，覆盖转置 temporal/scratch、无效请求槽不写回和 eager 选择/fallback；日志为 `adapter-strided.log/xml`。


迁移后从独立 SGLang 目录验证：S4/S6 TP8 smoke + 7 项 adapter 合同测试合计 **9 passed，229.23 s**（18 deselected，1011 warnings）；默认仓内 loader 另测 **1 passed，3.37 s**（7 deselected）。未设置外部模块路径，测试只使用仓内算子。Python AST、模型/backend 的远端 py_compile 和文档本地链接检查均通过。


仓内性能入口复跑（未设置外部模块路径）：S6、TP8、B8、两级 BF16 gate、图重放，warmup5/交替30轮；全部输出与状态精度检查通过，Mega p50 **0.146 ms**，混合小算子基线 **0.321 ms**，约 **2.20×**。这是共享卡单算子区间，不包含 adapter 状态池搬运及整网通信。原始记录为 `results/extracted-graph-s6.json` / `.log`。
