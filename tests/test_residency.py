"""Run after make with python3 -m unittest discover -s tests."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import threading
import time
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "host"))
import pt_v34_daemon as api
import pt_v35_daemon as host
from residency_io import ResidencyWriter


class ResidencyTests(unittest.TestCase):
    def setUp(self):
        self.writer = ResidencyWriter(1)
        self.addCleanup(self.writer.close)
        self.slot = dict(cg=Path("/fake"), _cg_cache={"memory.low": "0", "memory.zswap.max": "max"})

    def test_blocked_write_coalesces_and_restores_cached_value(self):
        entered, release = threading.Event(), threading.Event()
        calls = []

        def write(path, value):
            calls.append((path.name, value))
            entered.set()
            release.wait(2)

        with patch.object(Path, "write_text", write):
            job = self.writer.set(self.slot, "memory.low", "128")
            self.assertTrue(entered.wait(1))
            try:
                for i in range(2200):
                    self.assertIs(job, self.writer.set(self.slot, "memory.low", str(i)))
                self.writer.set(self.slot, "memory.low", "0")
                self.assertEqual(self.writer.stats()["pending"], 1)
                self.assertFalse(job.done())
            finally:
                release.set()
            job.result(1)
        self.assertEqual(calls, [("memory.low", "128"), ("memory.low", "0")])

    def test_retry_failed_write(self):
        with patch.object(Path, "write_text", side_effect=[OSError(), 1]):
            for _ in range(2):
                self.writer.set(self.slot, "memory.low", "1").result(1)
        self.assertEqual(self.writer.stats()["errors"], 1)
        self.assertEqual(self.slot["_cg_cache"]["memory.low"], "1")

    def test_wakeup_during_cold_park(self):
        entered, release = threading.Event(), threading.Event()

        def write(path, value):
            entered.set()
            release.wait(2)

        self.slot["state"] = "COLD_PARKED"
        with patch.object(Path, "write_text", write), ThreadPoolExecutor(1) as pool:
            job = host.submit_cold_park(pool, self.writer, self.slot, 32, True)
            self.assertTrue(entered.wait(1))
            self.slot["state"] = "ACTIVE"
            self.writer.set(self.slot, "memory.zswap.max", "max")
            release.set()
            self.assertTrue(job.result(1)["aborted_active"])
        self.assertEqual(self.slot["_cg_cache"]["memory.zswap.max"], "max")


class PauseTests(unittest.TestCase):
    def setUp(self):
        self.start = time.monotonic()
        self.stop = threading.Event()
        self.pool = ThreadPoolExecutor(1)
        self.addCleanup(self.pool.shutdown)
        self.addCleanup(self.stop.set)
        self.slot = dict(proc=Mock(pid=123, **{"poll.return_value": None}), api_sock="/fake",
                         paused=False, retired=False, done=False, replay_finishing=False,
                         api_inflight=None, cur_call_id=7, cur_step_paused_s=0.0,
                         pause_count=0, pause_api_ms_list=[], resume_api_ms_list=[],
                         paused_total_s=0, pause_max_slice_s=0, pause_events=[])

    def harvest(self):
        host.harvest_slice(self.slot, time.monotonic(), self.start)

    @patch.object(api, "ch_api_put", return_value=(204, 1))
    def test_resume_without_any_main_loop_progress(self, rpc):
        s = self.slot
        s["cur_step_paused_s"] = 29.45
        self.assertTrue(host.start_pause(self.pool, s, 3, 30, self.stop))
        result = s["resume_future"].result(1)
        self.assertEqual(rpc.call_count, 2)
        s.update(cur_call_id=8, cur_step_paused_s=0)
        self.harvest()
        self.assertFalse(s["paused"])
        self.assertEqual(s["cur_step_paused_s"], 0)
        self.assertEqual(s["pause_events"][0]["call_id"], 7)
        self.assertAlmostEqual(result["deadline"] - s["pause_started_t"], 0.05)
        self.assertGreater(s["max_step_paused_s"], 29.45)

    @patch.object(api, "vm_is_running", return_value=False)
    @patch.object(api, "ch_api_put", side_effect=[(204, 1), (0, 500), (204, 2)])
    def test_early_resume_retries_once(self, rpc, info):
        s = self.slot
        self.assertTrue(host.start_pause(self.pool, s, 3, 0, self.stop))
        s["api_inflight"].result(1)
        self.harvest()
        self.assertTrue(s["paused"])
        self.assertTrue(host.resume_early(s))
        self.assertFalse(host.resume_early(s))
        s["resume_future"].result(1)
        self.harvest()
        self.assertFalse(s["paused"])
        self.assertEqual(s["pause_events"][0]["resume_retries"], 1)
        self.assertEqual(rpc.call_count, 3)

    def test_budget_exhausted(self):
        self.slot["cur_step_paused_s"] = 30
        self.assertFalse(host.start_pause(self.pool, self.slot, 3, 30, self.stop))

    @patch.object(api.os, "kill")
    @patch.object(api, "vm_is_running", return_value=False)
    @patch.object(api, "ch_api_put", return_value=(0, 500))
    def test_sigcont_alone_cannot_confirm_guest_resume(self, rpc, info, kill):
        self.assertFalse(api.resume_slot_worker("/fake", 123, "sigstop")["ok"])
        kill.assert_called_once_with(123, api.signal.SIGCONT)

    @patch.object(api, "ch_api_put", return_value=(204, 1))
    def test_full_pause_cohort_resumes_while_all_writers_block(self, rpc):
        entered = threading.Barrier(5)
        release = threading.Event()

        def stalled_write(path, value):
            entered.wait(3)
            release.wait(5)

        writer = ResidencyWriter(4)
        slots = [dict(self.slot, pause_events=[], pause_api_ms_list=[], resume_api_ms_list=[])
                 for _ in range(64)]
        with patch.object(Path, "write_text", stalled_write), ThreadPoolExecutor(64) as pool:
            try:
                for i in range(4):
                    writer.set(dict(cg=Path(f"/fake/{i}"), _cg_cache={}), "memory.low", "0")
                entered.wait(3)
                for s in slots:
                    self.assertTrue(host.start_pause(pool, s, 0.15, 30, self.stop))
                # No harvesting until the whole cohort has resumed.
                for s in slots:
                    self.assertTrue(s["resume_future"].result(2)["ok"])
                self.assertEqual(writer.stats()["pending"], 4)
                self.assertEqual(rpc.call_count, 128)
                for s in slots:
                    host.harvest_slice(s, time.monotonic(), self.start)
                    self.assertEqual(len(s["pause_events"]), 1)
                    self.assertFalse(s["paused"])
            finally:
                release.set()
                writer.close()
