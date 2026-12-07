# Mega Recurrent KDA provenance

Source: CANN/cannbot-dsl, commit 3f08602dc03de4b52c151b865be96acaf00e7064,
`samples/attention/mega_recurrent_kda/mega_recurrent_kda.py`.
Upstream: https://gitcode.com/cann/cannbot-dsl
Copyright (c) 2026 Huawei Technologies Co., Ltd.
Licensed under CANN Open Software License Agreement Version 2.0; see LICENSE.

Local changes: S4/S6 sequence specialization, stream-quota scheduling,
unique owner for auxiliary tails, and optional external output-gate projection
preserving GLM's two BF16 GEMMs. The kernel and derived precision tests retain
their upstream license headers. Calls sharing cached workspace are serialized.
