"""Prebuild the host-side JIT extensions with the default toolchain headers.

vendor_env points CPLUS_INCLUDE_PATH at the GCC 11 standard library headers
for the device JIT. cann_ops_transformer and the triton Ascend backend build
their host-side extensions with g++-13 and C++20, which fails against those
headers. Running this module once with CPLUS_INCLUDE_PATH unset fills
~/.cache/torch_extensions and the triton cache, and the run-time processes
then load the cached objects instead of rebuilding them.
"""

import cann_ops_transformer  # noqa: F401  builds and registers the ops
import torch
import torch_npu  # noqa: F401  registers the NPU backend
import triton
import triton.language as tl


@triton.jit
def _touch(x_ptr):
    pass


x = torch.zeros(8, device="npu:0")
_touch[(1,)](x)
torch.npu.synchronize()
