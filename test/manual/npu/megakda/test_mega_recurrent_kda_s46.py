# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Precision tests for mega_recurrent_kda with S=4/6 (TP8 focus).

S != 8 compiles a dedicated (device, S) contract and always drives the
generic multi-core path: the specialized 32-core task pools remain S=8 only.
The independent CPU golden, argument builder, and core-quota helpers are
reused from test_mega_recurrent_kda.py; batch counts are kept TP multiples
so rows = B * S stays 16-aligned for the S=6 template pool.
"""

from __future__ import annotations

import pytest
import torch

from test_mega_recurrent_kda import (
    _available_core_counts,
    _check_precision,
    load_operator,
)

SAMPLE = "attention/mega_recurrent_kda/mega_recurrent_kda.py"

_S46_CASES = [
    # TP8 (N=12), model_batch 1..4, both new sequence lengths.
    pytest.param(8, 4, "available", 12, id="TP8-S4-mb1"),
    pytest.param(16, 4, "available", 12, id="TP8-S4-mb2"),
    pytest.param(24, 4, "available", 12, id="TP8-S4-mb3"),
    pytest.param(32, 4, "available", 12, id="TP8-S4-mb4"),
    pytest.param(8, 6, "available", 12, id="TP8-S6-mb1"),
    pytest.param(16, 6, "available", 12, id="TP8-S6-mb2"),
    pytest.param(24, 6, "available", 12, id="TP8-S6-mb3"),
    pytest.param(32, 6, "available", 12, id="TP8-S6-mb4"),
    # Sub-32-core quotas exercise the small-AIC generic geometry.
    pytest.param(8, 4, 16, 12, id="TP8-S4-cores16"),
    pytest.param(8, 6, 16, 12, id="TP8-S6-cores16"),
    # Larger model batches: 32-core quota must stay on the generic path.
    pytest.param(64, 4, "available", 12, id="TP8-S4-mb8"),
    pytest.param(64, 6, "available", 12, id="TP8-S6-mb8"),
    # Head-panel short branch (mb=1) with other TPs.
    pytest.param(4, 4, "available", 24, id="TP4-S4-mb1"),
    pytest.param(4, 6, "available", 24, id="TP4-S6-mb1"),
    pytest.param(16, 6, "available", 6, id="TP16-S6-mb1"),
    pytest.param(16, 4, "available", 6, id="TP16-S4-mb1"),
]


@pytest.mark.npu
@pytest.mark.parametrize("batch_size,seq_len,cores,num_heads", _S46_CASES)
def test_precision_s46(batch_size, seq_len, cores, num_heads):
    pytest.importorskip("torch_npu")
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("requires Ascend NPU")
    module = load_operator()
    grids = _available_core_counts(module)
    if not grids:
        pytest.skip("Mega KDA requires at least 8 AIC and 16 AIV cores")
    if cores == "available":
        controls = grids
    elif cores == "max":
        controls = (grids[-1],)
    else:
        controls = (cores,)
    before = len(module._COMPILED_FNS)
    precision_case = None
    for block_num in controls:
        precision_case = _check_precision(
            batch_size, seq_len, block_num, num_heads, precision_case
        )
    # One compiled contract per (device, S): every core count of this case
    # shares it, and no (device, S) contract is ever compiled twice. Cases
    # that ran earlier in this process may have compiled other S values.
    keys = list(module._COMPILED_FNS)
    assert len(keys) - before in (0, 1)
    assert sum(1 for key in keys if key[-1] == seq_len and not key[-2]) == 1


@pytest.mark.npu
@pytest.mark.parametrize("seq_len,batch_size", [(4, 8), (6, 8), (6, 24), (8, 8)])
def test_precision_external_output_gate(seq_len, batch_size):
    """Use supplied BF16 logits; skip Wz tasks without losing QKV rows."""
    pytest.importorskip("torch_npu")
    module = load_operator()
    cores = _available_core_counts(module)
    if not cores:
        pytest.skip("requires an Ascend NPU with at least 8 AIC")
    _check_precision(batch_size, seq_len, cores[-1], 12, external_output_gate=True)
