import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from sglang.benchmark import steady_decode
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestSteadyDecodeNodeFailures(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.folder = Path(temp_dir.name)

    def test_reports_engine_startup_failure(self):
        start_engine = Mock(side_effect=RuntimeError("communicator init failed"))
        run_driver = Mock()

        with self.assertRaisesRegex(RuntimeError, "communicator init failed"):
            steady_decode._run_node(self.folder, 0, start_engine, run_driver)

        run_driver.assert_not_called()
        self.assertFalse((self.folder / "finished").exists())
        start_follower = Mock()
        for node_rank in range(1, 8):
            with self.assertRaisesRegex(
                steady_decode._PeerNodeFailed, "node 0 failed: .*communicator init"
            ):
                steady_decode._run_node(
                    self.folder, node_rank, start_follower, run_driver
                )
        start_follower.assert_not_called()
        self.assertEqual(
            [f.name for f in self.folder.glob("*.failed")], ["launch-node-0.failed"]
        )

    def test_driver_failure_releases_already_started_follower(self):
        driver_engine, follower_engine = Mock(), Mock()
        run_driver = Mock(side_effect=ValueError("no common steady window"))

        def start_follower():
            # Reproduce a driver error after the follower has passed startup checks.
            with self.assertRaisesRegex(ValueError, "no common steady window"):
                steady_decode._run_node(
                    self.folder, 0, lambda: driver_engine, run_driver
                )
            return follower_engine

        with self.assertRaisesRegex(
            steady_decode._PeerNodeFailed, "node 0 failed: .*no common steady window"
        ):
            steady_decode._run_node(self.folder, 7, start_follower, Mock())

        driver_engine.shutdown.assert_called_once()
        follower_engine.shutdown.assert_called_once()
        self.assertFalse((self.folder / "finished").exists())

    def test_driver_cancels_work_when_follower_fails(self):
        engine = Mock()
        workload_cancelled = False

        async def pending_generation():
            nonlocal workload_cancelled
            try:
                with self.assertRaisesRegex(RuntimeError, "follower init failed"):
                    steady_decode._run_node(
                        self.folder,
                        7,
                        Mock(side_effect=RuntimeError("follower init failed")),
                        Mock(),
                    )
                await asyncio.Event().wait()
            finally:
                workload_cancelled = True

        def run_driver(_engine):
            asyncio.run(steady_decode._run_workload(pending_generation(), self.folder))

        with self.assertRaisesRegex(
            steady_decode._PeerNodeFailed, "node 7 failed: .*follower init failed"
        ):
            steady_decode._run_node(self.folder, 0, lambda: engine, run_driver)

        self.assertTrue(workload_cancelled)
        engine.shutdown.assert_called_once()
        self.assertFalse((self.folder / "finished").exists())
        self.assertFalse((self.folder / "launch-node-0.failed").exists())

    def test_successful_driver_releases_followers(self):
        driver_engine, follower_engine = Mock(), Mock()
        run_driver = Mock()
        steady_decode._run_node(self.folder, 0, lambda: driver_engine, run_driver)

        self.assertTrue((self.folder / "finished").is_file())
        self.assertEqual(list(self.folder.glob("*.failed")), [])
        run_driver.assert_called_once_with(driver_engine)
        unused_driver = Mock()
        steady_decode._run_node(self.folder, 7, lambda: follower_engine, unused_driver)
        unused_driver.assert_not_called()
        follower_engine.shutdown.assert_called_once()


if __name__ == "__main__":
    unittest.main()
