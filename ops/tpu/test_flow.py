"""Offline checks for the two recovery boundaries. No provider calls."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

with patch.dict(os.environ, {
        "RUNNER_TEMP": "/tmp", "NUMBER": "123456789", "GITHUB_RUN_ID": "17",
        "GITHUB_RUN_ATTEMPT": "1", "GITHUB_SHA": "c" * 40}):
    import controller
    import metrics


class RecoveryTest(unittest.TestCase):
    def test_cleanup_late_visibility_and_orphan(self):
        with (tempfile.TemporaryDirectory() as temp,
              patch.object(controller, "MARKER", Path(temp) / "submitted"),
              patch.object(controller.time, "sleep"),
              patch.object(controller.subprocess, "run") as execute,
              patch.object(controller, "state", side_effect=[
                  None, None, "ACTIVE", "READY", "ACTIVE", "READY", "ACTIVE", "READY",
                  None, "READY", None, "READY", None, "READY", None, None]) as states):
            controller.cleanup()
            states.assert_not_called()
            controller.MARKER.write_text(controller.SHA)
            controller.cleanup()
            self.assertEqual(len(execute.call_args_list), 2)
            queue, vm = (call.args[0] for call in execute.call_args_list)
            self.assertIn("--force", queue)
            self.assertIn("tpu-vm", vm)
            for command in (queue, vm):
                self.assertEqual(command[command.index("delete") + 1], controller.NAME)

    def test_candidate_failure_keeps_control_private_fields_out(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw = {"status": "passed", "layers": [], "devices": [], "traceback": "private",
                   "model_contract": {"move_count": 30}, "configuration": {"dataset": "private"},
                   "geometry": {"beam_width": 32, "history_transport_bytes_per_state": 12,
                                "frontier_capacity": 128, "parents_per_slot": 64,
                                "rank_count": 8, "candidate_capacity": 2048}}
            receipt = {"sha": controller.SHA, "launch": controller.NAME, "ok": False,
                       "stage": "candidate", "arms": {"control": raw, "candidate": {"status": "failed"}}}
            with patch.dict(os.environ, GITHUB_OUTPUT=str(root / "output")):
                with self.assertRaisesRegex(RuntimeError, "did not finish"):
                    metrics.public_metrics(receipt, root)
            self.assertEqual((root / "output").read_text(), "partial=true\n")
            self.assertFalse((root / "candidate.json").exists())
            control = (root / "control.json").read_text()
            self.assertNotIn("private", control)
            self.assertEqual(json.loads(control)["variant"], "control")


if __name__ == "__main__":
    unittest.main()
