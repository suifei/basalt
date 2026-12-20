"""Offline regression cases for request metrics. No HTTP, tokenizer or GPU is used."""

import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scheduler import Job, Scheduler


class RequestLogTests(unittest.TestCase):
    def setUp(self):
        base = tempfile.TemporaryDirectory()
        self.addCleanup(base.cleanup)
        self.path = Path(base.name) / "perf.jsonl"
        self.args = SimpleNamespace(slots=2, chunk=64, budget=4096, context=2048)
        with patch.dict(os.environ, {"BASALT_PERF_LOG": str(self.path)}):
            self.scheduler = Scheduler(self.args, lambda *args: None)
        self.addCleanup(self.scheduler.metrics.close)

    def rows(self):
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines()]

    def test_two_slots_and_cache(self):
        a = Job([902273] * 12, 6, (), salt="private-sentinel", seed=982211)
        b = Job([12], 2, ())
        for job in a, b:
            self.scheduler.submit(job)
        self.scheduler.admit()
        a.created, a.start, a.first = 1.0, 1.5, 2.0
        a.reused, a.offset = 2, 12
        a.generated, a.windows, a.batch_sum = 5, 2, 3
        a.accepted, a.verified = 2, 10
        a.output.put_nowait("private-answer")
        with patch("scheduler.time.monotonic", return_value=3.0):
            self.scheduler.finish(a, "stop")
        self.scheduler.finish(b, "cancel")
        x, y = self.rows()
        self.assertEqual((x["queue_ms"], x["prompt_per_second"], x["predicted_per_second"]), (500, 20, 4))
        self.assertEqual((x["concurrency_start"], x["concurrency_peak"], x["decode_batch_mean"]), (1, 2, 1.5))
        self.assertEqual(x["draft_acceptance"], 0.2)
        self.assertIsNone(y["draft_acceptance"])
        self.assertIsNone(y["prompt_per_second"])
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)
        for value in ("private-sentinel", "private-answer", "902273", "982211"):
            self.assertNotIn(value, self.path.read_text(encoding="utf-8"))

    def test_missing_measurement_and_rotation(self):
        a = Job([1], 1, ())
        a.created, a.start, a.first = 1.0, 2.0, 3.0
        a.generated, a.offset = 1, 1
        log = self.scheduler.metrics
        log.record(a, "length", 4.0)
        self.assertIsNone(self.rows()[0]["predicted_per_second"])
        log.maxBytes = 1
        log.record(a, "unsupported-status", 4.0)
        self.assertEqual(self.rows()[0]["status"], "error")
        self.assertEqual(self.path.with_suffix(".jsonl.1").stat().st_mode & 0o777, 0o600)
        self.assertTrue(all(not isinstance(v, str) for k, v in self.rows()[0].items() if k != "status"))

    def test_waiting_cancelled(self):
        a = Job([1], 1, ())
        a.cancelled.set()
        self.scheduler.submit(a)
        self.scheduler.admit()
        (row,) = self.rows()
        self.assertEqual(row["status"], "cancel")
        self.assertEqual(row["concurrency_start"], 0)
        self.assertEqual(row["prompt_n"], 0)
        self.assertIsNone(row["predicted_per_second"])


if __name__ == "__main__":
    unittest.main()
