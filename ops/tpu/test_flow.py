"""Offline checks for recovery and reuse. No provider calls."""
import io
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
    import worker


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

    def test_one_install_and_cache_then_late_failure_keeps_verified_prefix(self):
        first = dict(star_positions=4, beam=7, depth=3, verify_frontier=True)
        request = dict(workload="portable", case=first, followups=[dict(first, star_copies=2)])
        extra = dict(launch=controller.NAME, source=controller.SHA, index=2,
                     case=dict(beam=1000, depth=6, row=40, scramble=20, seed=0))
        writes, commands = {}, []
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "public"
            dest.mkdir()

            def send(bucket, launch, name, data):
                self.assertEqual(launch, controller.NAME)
                self.assertNotIn(name, writes)
                writes[name] = json.loads(json.dumps(data))

            def run(cmd, **options):
                commands.append(cmd)
                if cmd[0] == "tar":
                    path = options["cwd"] / "ops/tpu/request.json"
                    path.parent.mkdir(parents=True)
                    path.write_text(json.dumps(request))
                if "--output" not in cmd:
                    return
                if "cube555" in cmd:
                    raise worker.subprocess.CalledProcessError(1, cmd)
                width = 8 if "--cache-stats" in cmd else 4
                check = dict(logical_bytes_per_row=width, final_rows=7,
                             layers=[dict(count=3), dict(count=7)], checked_links=10)
                raw = dict(status="complete", requested_beam=7, max_steps=3,
                           geometry=dict(beam_width=7, rank_count=controller.CHIPS),
                           devices=[dict(kind=controller.TYPE, platform="tpu", coords=[i, 0, 0])
                                    for i in range(controller.CHIPS)],
                           tensorcores={}, scorer_work={}, graph=dict(logical_width=width),
                           cache_stats=dict(used_keys=3, hit_keys=2, missed_keys=1),
                           diagnosis="private", searches=[
                               dict(status="stop", depth=2, replayed=1, seconds=1,
                                    paths=[["swap-1", "swap-2", "swap-3"]], verification=check)])
                Path(cmd[cmd.index("--output") + 1]).write_text(json.dumps(raw))

            with (patch.object(worker.tempfile, "mkdtemp", return_value=tmp),
                  patch.object(worker.subprocess, "run", side_effect=run),
                  patch.object(worker, "send", side_effect=send),
                  patch.object(worker, "urlopen", return_value=io.BytesIO(json.dumps(extra).encode())) as read):
                worker.run(controller.SHA, "no-bucket", controller.NAME)
            self.assertEqual(list(writes), ["started", "case-0", "case-1", "result"])
            self.assertEqual(writes["result"]["error"], "CalledProcessError")
            self.assertEqual(writes["result"]["case_index"], 2)
            self.assertEqual(read.call_count, 1)
            self.assertIn("/" + controller.NAME + "/2.json?", read.call_args.args[0].full_url)
            self.assertEqual([c[-1] for c in commands if c[0] == "bash"],
                             ["--without-torch", "--torch-only"])
            self.assertEqual(sum(c[1:3] == ["pip", "install"] for c in commands), 1)
            calls = [c for c in commands if "--cache-dir" in c]
            self.assertEqual(len(calls), 3)
            self.assertEqual(len({c[c.index("--cache-dir") + 1] for c in calls}), 1)
            self.assertEqual(len({c[c.index("--output") + 1] for c in calls}), 3)
            with (patch.object(metrics, "fetch", side_effect=writes.get),
                  patch.dict(os.environ, GITHUB_OUTPUT=str(root / "output"))):
                with self.assertRaisesRegex(RuntimeError, "Installed entry did not complete"):
                    metrics.portable_series(request, writes["result"], dest)
            result = (dest / "search.json").read_text()
            self.assertNotIn("private", result)
            first_result = json.loads(result)
            self.assertFalse(first_result["session_complete"])
            second, = first_result["followups"]
            self.assertTrue(second["environment_reused"])
            self.assertEqual(second["cache_stats"]["hit_keys"], 2)
            self.assertEqual(second["search"]["verification"]["logical_bytes_per_row"], 8)
            self.assertEqual((root / "output").read_text(), "partial=true\n")

    def test_queue_cannot_change_code_or_target_a_different_allocation(self):
        case = dict(star_positions=4, beam=7, depth=3, verify_frontier=True)
        item = dict(launch=controller.NAME, source=controller.SHA, index=1, case=case)
        for invalid in (dict(item, source="0" * 40), dict(item, launch="other"), dict(item, index=2),
                        dict(item, case=dict(case, command="invalid"))):
            with patch.object(worker, "urlopen", return_value=io.BytesIO(json.dumps(invalid).encode())):
                self.assertEqual(worker.next_case(controller.NAME, controller.SHA, 1, 60),
                                 (None, "rejected"))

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
