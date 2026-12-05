import torch

from sglang.srt.hardware_backend.npu.prefill_workspace import run_tiled_experts
from sglang.srt.layers.moe.moe_runner.runner import MoeRunner
from sglang.srt.layers.moe.token_dispatcher.ascend_ops import AscendOpsDispatchOutput
from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.model_executor.runner_utils.prefill_graph import (
    is_in_prefill_graph_scope,
)


class WorkspaceTiledAscendRunner(MoeRunner):
    def __init__(self, config, budget):
        super().__init__(MoeRunnerBackend.ASCEND, config)
        self.budget = budget

    def run(self, dispatch_output, quant_info, lora_info=None):
        if (
            isinstance(dispatch_output, AscendOpsDispatchOutput)
            and dispatch_output.exec_mode in ("alltoallv", "allgather")
            and self.config.intermediate_size_per_partition
            and self.fused_func is None
            and lora_info is None
            and self.down_gemm_overlap_args is None
            and self.meta_overlap_args is None
            and not torch.compiler.is_compiling()
            and not is_in_prefill_graph_scope()
        ):
            return run_tiled_experts(
                dispatch_output,
                quant_info,
                super().run,
                self.config.intermediate_size_per_partition,
                self.budget,
            )
        return super().run(dispatch_output, quant_info, lora_info)
