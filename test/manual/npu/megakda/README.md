# GLM5 Next MegaKDA：S4/S6 TP8

本目录包含可直接复用的精度、adapter 状态合同和性能用例。算子已放在本仓 `python/sglang/srt/hardware_backend/npu/attention/cannbot/mega_recurrent_kda.py`，无需外部 cannbot-dsl 源码 checkout 或 `build/research` 目录。运行时仍需安装 cannbotdsl。

## 环境

已验证 Linux aarch64、Ascend950DT / 9572、CANN 9.3.0-beta.1、cannbotdsl 0.8.5、PyTorch 2.13 + torch_npu 2.13；BF16，TP8 对应每 rank 12 heads，head dim 128，hidden 7168。需要 pytest。A/B 基线还需要安装支持 `causal_conv1d` AscendC 与 KDA Triton 算子的 `sgl_kernel_npu`，以及对应 Triton 运行环境。

从 SGLang 仓库根目录运行，选择获准使用的物理卡：

```bash
source /usr/local/Ascend/cann/set_env.sh
export ASCEND_RT_VISIBLE_DEVICES=7
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONPATH="$PWD/python:${PYTHONPATH}"
python3 -m pytest test/manual/npu/megakda/test_mega_recurrent_kda_s46.py -k 'TP8 or external_output_gate' -m npu -x -q
python3 -m pytest test/manual/npu/megakda/test_verify_adapter.py -x -q
```

两项测试的职责：第一项比较独立 CPU golden 的 hidden、Conv、每一步 SSM、workspace 与未触碰状态，容差 `atol=rtol=0.005`；第二项验证真实 B1/B3 补齐到8、请求槽0、scratch 重排/容量8、转置 SSM、无效请求不写回及 eager 选择/fallback。完整 S8 上游精度用例也保留在 `test_mega_recurrent_kda.py`，其中大形状需要额外内存。

## 性能

以下是两级 BF16 GLM 输出 gate 的单算子图重放对比；A/B 交替，状态恢复在计时区间外，捕获后再次校验输出、Conv 与 SSM：

```bash
python3 test/manual/npu/megakda/run_mega_case.py --seq-len 4 --model-batch 1 --two-level-output-gate --graph --warmup 5 --iters 30 --output /tmp/megakda-s4.json
python3 test/manual/npu/megakda/run_mega_case.py --seq-len 6 --model-batch 1 --two-level-output-gate --graph --warmup 5 --iters 30 --output /tmp/megakda-s6.json
```

去掉 `--graph` 测 eager 调用区间；去掉 `--two-level-output-gate` 测上游单级 Wz 样例。`--model-batch 1` 在 TP8 的算子接口中是 **B8**，不是实际请求 bs1。`--mode mega` 可单独测 Mega，但此脚本仍导入基线依赖；精度 pytest 不依赖 `sgl_kernel_npu`。正式比较不要使用 `--skip-accuracy`。

基线实际是 AscendC Conv + Triton gate/KDA + torch 投影/epilogue。JSON 记录全部样本和测量方式；Event 区间含设备空隙，不能冒充 msprof kernel task duration。共享卡结果见 [设计及实测文档](docs/cannbot_mega_recurrent_kda_s4_s8_guide_zh.md) 与 `results/`；不是独占卡吞吐或 MFU 达标声明。

## 模型启用

本仓 `glm5_next.py` 已有 opt-in target verify 分支，默认加载本仓算子，不再要求设置模块绝对路径：

```bash
export SGLANG_NPU_MEGAKDA_VERIFY=1
```

需要替换算子版本时才设置 `SGLANG_MEGAKDA_MODULE=/path/to/mega_recurrent_kda.py`。当前支持 BF16 TP8、S4/6/8 的线性候选链 eager verify，要求 `o_proj.reduce_results=False`、`use_decode_attn_tp=False`；图捕获、SP、LoRA、树分支等走原后端。adapter 仍有私有状态池分配/搬运及 CPU 元数据同步；单算子的 `--graph` 成绩不表示 adapter 已支持整网图模式。

未进行完整模型加载、TP8 生成和多轮 verify+commit 验收。不要把单算子验证视为整网精度验证。普通 decode/prefill 保持原实现。

## 来源

算子与独立精度测试来自 CANN/cannbot-dsl `3f08602dc03de4b52c151b865be96acaf00e7064`，本地增加 S4/S6、尾块调度修复和 external output gate。保留了上游版权头与 CANN Open Software License Agreement Version 2.0（本目录及算子目录的 `LICENSE`）；来源见算子旁 `NOTICE.md`。本目录没有运行时依赖原始研究目录。


迁移回归：在独立 SGLang 目录、未设置外部模块路径时，TP8 S4/S6 smoke 与 adapter 合同测试 **9 passed**；默认仓内 loader **1 passed**。证据见 `results/extracted-tests.xml` 与 `results/default-loader.xml`。


仓内性能入口复跑（未设置外部模块路径）：S6、TP8、B8、两级 BF16 gate、图重放，warmup5/交替30轮；全部输出与状态精度检查通过，Mega p50 **0.146 ms**，混合小算子基线 **0.321 ms**，约 **2.20×**。这是共享卡单算子区间，不包含 adapter 状态池搬运及整网通信。原始记录为 `results/extracted-graph-s6.json` / `.log`。
