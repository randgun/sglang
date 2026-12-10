"""Stream ownership for DSV4.1 routing, split-DSA KV and Engram prefetch."""

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_stream


def get_dsv41_aux_stream(role: str):
    """Lease at model/weight initialization, before graph capture.

    Sharing intentionally serializes these three workloads on one FIFO stream.
    Callers retain their own buffers and producer/consumer synchronization.
    """
    name = "npu_dsv41_aux" if envs.SGLANG_OPT_NPU_DSV41_SHARE_AUX_STREAM.get() else role
    return get_stream(name)
