"""Completion-only, private JSONL metrics for the Muse SM89 scheduler."""

import json
import logging
import os
import stat
import sys
import time
from logging.handlers import RotatingFileHandler


class PerformanceLog(RotatingFileHandler):
    """A single scheduler owns this file. No global or HTTP logging hooks."""

    def __init__(self, path):
        self._warned = False
        super().__init__(path, maxBytes=16 << 20, backupCount=5, encoding="utf-8")

    def _open(self):
        flags = os.O_CREAT | os.O_APPEND | os.O_WRONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        fd = os.open(self.baseFilename, flags, 0o600)
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode) or st.st_uid != os.geteuid() or st.st_mode & 0o077:
                raise PermissionError("expected a private performance log owned by the service user")
            return os.fdopen(fd, "a", encoding="utf-8")
        except BaseException:
            os.close(fd)
            raise

    def _warn(self):
        if not self._warned:
            self._warned = True
            print("Muse request metrics write failed", file=sys.stderr, flush=True)

    def handleError(self, record):
        # Don't let the logging framework print exception context or caller data.
        self._warn()

    def record(self, job, reason, now, timings=None):
        # Never serialize a Job, message, request, header, response or exception.
        # Use only fixed labels and scalars produced by the scheduler.
        try:
            measured = job.first > 0
            decoding = measured and job.generated > 1
            if timings is None and measured:
                timings = job.timings(now)
            fields = {
                "ts_ms": time.time_ns() // 1_000_000,
                "pid": os.getpid(),
                "status": reason
                if type(reason) is str and reason in ("stop", "length", "cancel", "full", "error")
                else "error",
                "input_tokens": len(job.ids),
                "cached_tokens": job.reused,
                "prompt_n": max(0, job.offset - job.reused),
                "predicted_n": job.generated,
                "prompt_ms": timings["prompt_ms"] if measured else None,
                "predicted_ms": timings["predicted_ms"] if decoding else None,
                "prompt_per_second": timings["prompt_per_second"] if measured else None,
                "predicted_per_second": timings["predicted_per_second"] if decoding else None,
                "vision_ms": job.media_ms,
                "queue_ms": 1000 * ((job.start or now) - job.created),
                "total_ms": 1000 * (now - job.created),
                "concurrency_start": job.concurrency_start,
                "concurrency_peak": job.concurrency_peak,
                "decode_batch_mean": job.batch_sum / job.windows if job.windows else None,
                "verification_windows": job.windows,
                "short_windows": job.short_windows,
                "draft_accepted": job.accepted,
                "draft_verified": job.verified,
                "draft_acceptance": job.accepted / job.verified if job.verified else None,
                "tokens_per_window": timings["tokens_per_window"] if job.windows and measured else None,
            }
            if job.policy is not None:
                fields.update(job.policy.metrics())
            if job.branches:
                fields.update(branch_candidates=job.branches, branch_hits=job.rescued)
            if any(type(value) not in (int, float, type(None)) for k, value in fields.items() if k != "status"):
                raise TypeError("non-numeric scheduler metric")
            line = json.dumps(fields, allow_nan=False, separators=(",", ":"))
            self.handle(logging.LogRecord("muse.perf", logging.INFO, "", 0, line, (), None))
        except Exception:
            self._warn()
