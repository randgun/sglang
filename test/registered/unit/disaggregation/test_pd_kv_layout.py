"""PD must not silently transfer byte-compatible but differently packed index K."""

import unittest

from sglang.srt.disaggregation.common.utils import kv_layout_mismatch
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestPDKVLayout(CustomTestCase):
    def test_combined_cache_requires_matching_layout_from_both_peers(self):
        combined = "v41_fp8,c2:v41_fp4,index:deepinfer-combined-v1-p64"
        for other in (
            None,
            "v41_fp8,c2:v41_fp4",
            combined.replace("v1", "v2"),
            combined + "+c2-blocked64-v1",
        ):
            with self.subTest(other=other):
                self.assertTrue(kv_layout_mismatch(combined, other))
                self.assertTrue(kv_layout_mismatch(other, combined))
        self.assertFalse(kv_layout_mismatch(combined, combined))

    def test_legacy_peers_keep_optional_layout_compatibility(self):
        self.assertFalse(kv_layout_mismatch(None, None))
        self.assertFalse(kv_layout_mismatch("v4", None))
        self.assertFalse(kv_layout_mismatch(None, "v4"))
        self.assertTrue(kv_layout_mismatch("v4", "v41_fp4"))


if __name__ == "__main__":
    unittest.main()
