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
    import lease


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

    def test_next_model_job_inherits_compile_profile_without_exporting_again(self):
        job = dict(beam=1000, depth=6, row=40, scramble=20, seed=0)
        request = dict(workload="portable", case=dict(job, export_cache=True, cache_replay=True),
                       followups=[dict(job, row=37)])
        calls, exports = [], []

        def run(cmd, **opts):
            if cmd[0] == "tar":
                path = opts["cwd"] / "ops/tpu/request.json"
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps(request))
            elif "--output" in cmd:
                env = opts["env"]
                calls.append((cmd[cmd.index("--row") + 1], env["JAX_COMPILATION_CACHE_DIR"],
                              env["JAX_TRACEBACK_IN_LOCATIONS_LIMIT"],
                              env["JAX_INCLUDE_FULL_TRACEBACKS_IN_LOCATIONS"],
                              env["JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS"]))
                Path(cmd[cmd.index("--output") + 1]).write_text('{"status":"complete"}')
            elif "tpu_beam_search.beam_cache_seed" in cmd:
                exports.append(cmd)
                # Skip publication, keeping the installed in-place cache.
                raise worker.subprocess.CalledProcessError(1, cmd)

        with (tempfile.TemporaryDirectory() as tmp,
              patch.object(worker.tempfile, "mkdtemp", return_value=tmp),
              patch.object(worker.subprocess, "run", side_effect=run),
              patch.object(worker, "next_case", return_value=(None, "empty")),
              patch.object(worker, "send")):
            worker.run(controller.SHA, "no-bucket", controller.NAME)
            self.assertEqual(calls, [(row, str(Path(tmp) / "cube/xla"), "0", "1", "0")
                                     for row in ("40", "37")])
            self.assertEqual(len(exports), 1)

    def test_reuse_then_resync_and_late_failure_keeps_verified_prefix(self):
        first = dict(star_positions=4, beam=7, depth=3, verify_frontier=True)
        request = dict(workload="portable", case=first, followups=[dict(first, star_copies=2)])
        extra = dict(launch=controller.NAME, source=controller.SHA, index=2, sync=True,
                     case=dict(beam=1000, depth=6, row=40, scramble=20, seed=0))
        new = "b" * 40
        replies = [extra, [dict(sha=new)], extra, dict(status="ahead")]
        writes, commands = {}, []
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "public"
            dest.mkdir()
            # Real sparse Git fetches on an isolated local origin. The
            # package version stays fixed across the two source commits.
            origin = root / "origin"
            origin.mkdir()
            execute = worker.subprocess.run
            def git(*args):
                return execute(["git", *args], cwd=origin, check=True, text=True,
                               capture_output=True).stdout.strip()
            git("init", "-q")
            git("config", "uploadpack.allowfilter", "true")
            (origin / "ops/tpu").mkdir(parents=True)
            (origin / "ops/tpu/request.json").write_text(json.dumps(request))
            (origin / "src").mkdir()
            for rel in ("notebooks/cube555_portable.ipynb", "benchmarks/beam_candidate_xplane_summary.py"):
                (origin / rel).parent.mkdir()
                (origin / rel).touch()
            refs = {}
            for pin in (controller.SHA, new):
                (origin / "src/code.py").write_text(f'REVISION = "{pin}"')
                git("add", ".")
                git("-c", "user.name=test", "-c", "user.email=test@example.org", "commit", "-qm", "change")
                refs[pin] = git("rev-parse", "HEAD")

            def send(bucket, launch, name, data):
                self.assertEqual(launch, controller.NAME)
                self.assertNotIn(name, writes)
                writes[name] = json.loads(json.dumps(data))

            def run(cmd, **options):
                commands.append(cmd)
                if cmd[0] == worker.shutil.which("git"):
                    local = [refs.get(a, a) for a in cmd]
                    if cmd[1] == "remote":
                        local[-1] = origin.as_uri()
                    return execute(local, **options)
                if cmd[1:3] == ["pip", "install"]:
                    pin = new if "--reinstall" in cmd else controller.SHA
                    self.assertEqual((options["cwd"] / "src/code.py").read_text(), f'REVISION = "{pin}"')
                    self.assertTrue((options["cwd"] / "notebooks/cube555_portable.ipynb").is_file())
                    self.assertTrue((options["cwd"] / "benchmarks/beam_candidate_xplane_summary.py").is_file())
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
                  patch.object(worker, "urlopen", side_effect=[
                      io.BytesIO(json.dumps(response).encode()) for response in replies]) as read):
                worker.run(controller.SHA, "no-bucket", controller.NAME, policy={"idle": 0})
            self.assertEqual(list(writes), ["started", "case-0", "case-1", "result"])
            self.assertEqual(writes["result"]["error"], "CalledProcessError")
            self.assertEqual(writes["result"]["case_index"], 2)
            self.assertEqual(writes["result"]["case_source"], new)
            self.assertIn("/" + controller.NAME + "/2.json?", read.call_args_list[0].args[0].full_url)
            self.assertIn("/compare/" + controller.SHA + "..." + new, read.call_args.args[0].full_url)
            self.assertEqual([c[-1] for c in commands if c[0] == "bash"],
                             ["--without-torch", "--torch-only"])
            installs = [c for c in commands if c[1:3] == ["pip", "install"]]
            self.assertEqual(len(installs), 2)
            self.assertIn("--reinstall", installs[1])
            self.assertEqual(installs[0][0], installs[1][0])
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

    def test_empty_queue_uses_mature_windows_and_one_shared_allowance(self):
        def launch(start, end):
            return dict(submitted=start, setup=30., queue=10., work=40., empty=[dict(at=end)])

        # Two arrivals after 5 s, one absent, one window still open.
        records = [launch(0, 100), launch(105, 200), launch(205, 300), launch(500, 595)]
        rows = lease.return_samples(records, now=600, horizon=20)
        self.assertEqual([x[0] for x in rows], [5, 5, None])
        limits = dict(idle_left=20, time_left=100, lookup=1, current_setup=30)
        action = lease.decide(rows, spent=0, **limits)
        self.assertEqual(action["action"], "keep")
        self.assertEqual(action["probability_by_wake"], 2/3)
        self.assertEqual(action["expected_paid_seconds_saved"], 14)
        # 2/3 * 9 == 6. A return-only estimate would buy this idle.
        for changes in (dict(current_setup=9), dict(time_left=45), dict(idle_left=5)):
            self.assertEqual(lease.decide(rows, spent=0, **(limits | changes))["action"], "release")
        self.assertEqual(lease.decide(rows, spent=5, **limits)["action"], "release")
        self.assertEqual(lease.decide([], spent=0, **limits)["action"], "release")
        # Feed controller history through the same private listing used at
        # launch. A different environment must not create another return.
        items = {}
        scope = ["zone", "type", "runtime", "flex-start", "env", "package"]
        for i, record in enumerate(records, start=1):
            name = f"tpubs-gh-{i}-1" + controller.SUFFIX
            items[name] = dict(sha=controller.SHA, launch=name, ok=True,
                               lease=dict(record, scope=scope))
        def remote(url, **kw):
            if "?prefix=" in url:
                return dict(items=[dict(name=f"actions/{n}/started.json") for n in (*items, "tpubs-gh-9-1")])
            if "started.json" in url:
                return dict(sha=controller.SHA, lease_scope=[] if "-9-1" in url else scope)
            return next(doc for k, doc in items.items() if k in url)
        with patch.object(controller, "get", side_effect=remote):
            self.assertEqual(lease.return_samples(controller.lease_history(scope), 600, 20), rows)
            # A late failure at a 2 s return costs 3 s. It neither
            # erases the earlier work nor vetoes the two 5 s returns.
            name = "tpubs-gh-5-1" + controller.SUFFIX
            record = launch(450, 490)
            record["empty"][0]["delay"] = 2.
            items[name] = dict(sha=controller.SHA, launch=name, ok=False,
                               case_index=1, elapsed_seconds=3., lease=dict(record, scope=scope))
            mixed = lease.return_samples(controller.lease_history(scope), 600, 20)
        priced = lease.decide(mixed, spent=0, **limits)
        self.assertEqual(priced["action"], "keep")
        self.assertEqual(priced["outcomes_by_wake"], {"completed": 2, "failed": 1})
        self.assertEqual(priced["idle_seconds"], 5.)
        self.assertEqual(priced["expected_paid_seconds_saved"], (2 * 30 - 3) / 4 - 6)
        self.assertEqual(priced["expected_wall_seconds_saved"], (2 * 39 - 3 - 4) / 4)

        session = lease.Session(dict(idle=6, samples=rows), born=0, setup=30)
        clock = [0.]
        def advance(dt):
            clock[0] += dt

        def read(remaining):
            if not clock[0]:
                return None, "empty"
            advance(1.)
            return "ready", "queued"

        with (patch.object(lease.time, "monotonic", side_effect=lambda: clock[0]),
              patch.object(lease.time, "sleep", side_effect=advance)):
            saved = []
            def before_wait():
                saved.append(clock[0])
                advance(2.)
            self.assertEqual(session.following(read, 100, 1, before_wait=before_wait), ("ready", "queued"))
            self.assertEqual(saved, [0.])
            self.assertEqual(session.left, 0)
            session.completed(40)
            self.assertEqual(session.following(lambda _: (None, "empty"), 100, 1), (None, "empty"))
            self.assertEqual(clock[0], 6)

    def test_missing_work_has_bounds_and_actual_deadline_stays_hard(self):
        # Idle and lookup use 6 s. An unknown duration risks at most the
        # remaining 44 s and can avoid at most the common 30 s of setup.
        gaps = [dict(at=10, delay=2, setup=30, queue=10)]
        gaps.extend(dict(at=at, delay=5, setup=30, queue=10, work=40)
                    for at in (30, 50, 70))
        rows = lease.return_samples([dict(submitted=0, empty=gaps)], now=100, horizon=20)
        limits = dict(spent=0, idle_left=6, time_left=50, lookup=1, current_setup=30)
        uncertain = lease.decide(rows[:-1], **limits)
        self.assertEqual(uncertain["reason"], "uncertain_payback")
        self.assertEqual(uncertain["expected_paid_seconds_bounds"], ((60 - 44) / 3 - 6, 24))
        priced = lease.decide(rows, **limits)
        self.assertEqual(priced["action"], "keep")
        self.assertEqual(priced["expected_paid_seconds_bounds"], (5.5, 24))
        self.assertIsNone(priced["expected_paid_seconds_saved"])
        self.assertEqual(priced["outcomes_by_wake"], {"completed": 3, "unmeasured": 1})
        gaps[0]["work"] = 45
        rows = lease.return_samples([dict(submitted=0, empty=gaps)], now=100, horizon=20)
        late = lease.decide(rows, **limits)
        self.assertEqual(late["outcomes_by_wake"], {"completed": 3, "too_long": 1})
        self.assertEqual(late["expected_paid_seconds_saved"], 5.5)
        # The earlier return can still finish after 2 s + 1 s lookup.
        # Its 45 s request fits in 47 s, but would not fit in 44 s.
        early = lease.decide(rows, **(limits | dict(idle_left=3)))
        self.assertEqual((early["action"], early["idle_seconds"]), ("keep", 2.))
        self.assertEqual(early["expected_paid_seconds_saved"], 30 / 4 - 3)
        for tight in (dict(idle_left=0), dict(idle_left=2), dict(time_left=6)):
            self.assertEqual(lease.decide(rows, **(limits | tight))["action"], "release")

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
