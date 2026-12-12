from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import socket
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src/host"))
sys.path.insert(0, str(ROOT / "experiments/v3.5_three_state_density"))
from replay_control import Journal, Predictor, WakeQueue, read_currents, reserved
from pt_v34_daemon import VsockMuxClient
from read_events import summarize


class AdmissionTests(unittest.TestCase):
    def setUp(self):
        self.q = WakeQueue(384)
        self.pressure = dict(host_mem_avail_mib=8000, host_mem_floor_mib=2000,
                             host_mem_psi_full_avg10=0, host_io_psi_full_avg10=0, swap_in_mibs=50)
        self.granted = []
        for lane in range(2200):
            slot = dict(lane=lane, done=False, replay_finishing=False, mux=Mock(closed=False),
                        released=True, gated=True, state="WARM_WAIT")
            self.q.enqueue(slot, 7, 0.0)

    def grant(self, slot, cid, waited, estimate):
        self.granted.append(slot["lane"])
        slot["state"] = "ACTIVE"
        return True

    def test_fifo_shares_cap_and_batch(self):
        occupied = 30
        for t in range(10):
            occupied += self.q.admit(t, occupied, 47, 16, self.pressure, False, False, self.grant)
            self.assertLessEqual(occupied, 47)
        self.assertEqual(self.granted, list(range(17)))
        self.assertEqual(len(self.q.pending), 2183)
        self.assertEqual(self.q.admit(12, 47, 20, 16, self.pressure, False, False, self.grant), 0)

    def test_stale_swap_and_progress(self):
        self.pressure["swap_in_mibs"] = 700
        self.assertEqual(self.q.admit(1, 0, 47, 16, self.pressure, True, False, self.grant), 0)
        self.assertEqual(self.q.admit(2, 1, 47, 16, self.pressure, False, False, self.grant), 0)
        self.assertEqual(self.q.admit(3, 0, 47, 16, self.pressure, False, False, self.grant), 1)
        self.assertEqual(self.q.admit(3.1, 0, 47, 16, self.pressure, False, False, self.grant), 0)

    def test_working_set_headroom_and_legacy(self):
        slot = self.q.pending[0][0]
        self.assertFalse(reserved(slot))
        slot.update(gated=False)
        self.assertTrue(reserved(slot))
        slot.update(gated=True, paused=True, state="ACTIVE")
        self.assertTrue(reserved(slot))
        slot.update(state="COLD_PARKED", working_mib=500)
        self.pressure["host_mem_avail_mib"] = 2600
        self.assertEqual(self.q.admit(3, 1, 47, 16, self.pressure, False, False, self.grant), 1)


class ControlTests(unittest.TestCase):
    def test_journal_without_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.jsonl"
            journal = Journal(path)
            journal.emit("boot")
            journal.emit("pause", slot=3, call_id=12)
            journal.emit("interrupted", residency_io={"pending": 5})
            journal.close()
            data = summarize(path.read_text().splitlines(True) + ['{"run":'])
            self.assertFalse(data["replay_ended"])
            self.assertEqual(data["counts"]["pause"], 1)
            self.assertEqual(data["residency_last"]["pending"], 5)

    def test_blocked_current_read_does_not_publish_zero(self):
        gate = threading.Event()
        def blocked(path):
            gate.wait(2)
            raise OSError()
        with patch.object(Path, "read_text", blocked), ThreadPoolExecutor(1) as pool:
            fut = pool.submit(read_currents, [(5, Path("/fake"))])
            self.assertFalse(fut.done())
            gate.set()
            self.assertEqual(fut.result(1), {})

    def test_vsock_budget_keeps_tail_including_binary(self):
        client = VsockMuxClient(0, Path("/fake"))
        client.sock, peer = socket.socketpair()
        self.addCleanup(peer.close)
        self.addCleanup(client.close)
        client.sock.setblocking(False)
        peer.sendall(b"EV READY 2 1\n" * 35 + b"FILE 8\nabcdefgh")
        peer.close()
        batches = [client.read_messages(max_messages=16) for _ in range(3)]
        self.assertEqual(list(map(len, batches)), [16, 16, 4])
        self.assertEqual(batches[-1][-1][-1], b"abcdefgh")

    def test_slow_prediction_coalesces_samples_preserves_boundaries(self):
        entered, resume = threading.Event(), threading.Event()
        pred = Mock()
        def slow(profile):
            entered.set()
            resume.wait(2)
        pred.step_predict.side_effect = slow
        worker = Predictor(None)
        try:
            worker.feed(pred, False, (1,))
            self.assertTrue(entered.wait(1))
            for i in range(2, 100):
                worker.feed(pred, False, (i,))
            worker.feed(pred, True, ("END", 1, 10))
            self.assertEqual(worker.coalesced, 97)
        finally:
            resume.set()
            worker.close()
        pred.feed_vsock_phase_event.assert_called_once_with("END", 1, 10)
        self.assertEqual(pred.feed_vsock_diag.call_count, 2)
