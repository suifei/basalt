"""One TP group, one scheduler, a bounded FIFO and a request-local reply queue."""

import os
import queue
import secrets
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import torch

from decode_policy import FACTORS, Policy, RescuePolicy
from perf_log import PerformanceLog
from pages import Pool, WINDOW, pages
from weights import BLOCK


@dataclass(eq=False)
class Job:
    ids: list
    limit: int
    sampling: tuple
    media: tuple | None = None
    salt: str = ""
    seed: int | None = None
    output: queue.Queue = field(default_factory=lambda: queue.Queue(512))
    cancelled: threading.Event = field(default_factory=threading.Event)
    created: float = field(default_factory=time.monotonic)
    offset: int = 0
    generated: int = 0
    reused: int = 0
    slot: int = -1
    first: float = 0.0
    start: float = 0.0
    anchor: int = -1
    windows: int = 0
    accepted: int = 0
    verified: int = 0
    short_windows: int = 0
    media_ms: float = 0.0
    recent: deque = field(default_factory=lambda: deque(maxlen=8))
    concurrency_start: int = 0
    concurrency_peak: int = 0
    batch_sum: int = 0
    policy: Policy | None = None
    ring_end: int = 0
    branches: int = 0
    rescued: int = 0

    def timings(self, now):
        return dict(
            prompt_n=len(self.ids) - self.reused,
            verification_windows=self.windows,
            short_windows=self.short_windows,
            draft_accepted=self.accepted,
            draft_verified=self.verified,
            draft_acceptance=self.accepted / max(1, self.verified),
            tokens_per_window=(self.generated - 1) / max(1, self.windows),
            vision_ms=self.media_ms,
            predicted_n=self.generated,
            queue_ms=1000 * (self.start - self.created),
            prompt_ms=1000 * (self.first - self.start),
            predicted_ms=1000 * (now - self.first),
            prompt_per_second=(len(self.ids) - self.reused) / max(self.first - self.start, 1e-9),
            predicted_per_second=(self.generated - 1) / max(now - self.first, 1e-9),
        )

    def verification_width(self):
        # Avoid verifying a long tail of low-yield guesses. Probe periodically.
        if len(self.recent) == 8 and sum(self.recent) < 24 and self.windows % 16 != 0:
            return 8
        return BLOCK

    def send(self, payload):
        try:
            self.output.put_nowait(payload)
        except queue.Full:
            self.cancelled.set()


class Scheduler:
    def __init__(self, args, dispatch):
        path = os.environ.get("BASALT_PERF_LOG")
        self.metrics = PerformanceLog(path) if path else None
        self.pool = Pool(args.slots, args.budget)
        self.dispatch = dispatch
        self.chunk = args.chunk
        self.context = args.context
        self.adaptive = getattr(args, "adaptive", False)
        self.tree = getattr(args, "draft_tree", False)
        self.ranked = getattr(args, "adaptive_tree", False)
        self.rescue = getattr(args, "rescue_tree", False)
        self.dynamic = getattr(args, "long_decode", False)
        self.fixed = getattr(args, "verify_width", 0)
        self.calibrate = getattr(args, "calibrate_draft", False)
        self.pending = queue.Queue(64)
        self.active, self.cached = {}, {}
        self.reading = deque()
        self.waiting = None
        self.closed = threading.Event()
        self.thread = threading.Thread(target=self.loop, name="muse-scheduler", daemon=True)

    def submit(self, job):
        if not job.ids or job.limit < 1 or len(job.ids) + job.limit > self.context:
            raise ValueError("request exceeds context")
        if self.closed.is_set():
            if self.metrics:
                self.metrics.record(job, "error", time.monotonic())
            raise RuntimeError("worker unavailable")
        if job.seed is None:
            job.seed = secrets.randbits(63)
        try:
            self.pending.put_nowait(job)
        except queue.Full:
            if self.metrics:
                self.metrics.record(job, "full", time.monotonic())
            raise

    def reserve(self, job):
        need = len(job.ids) + job.limit
        if job.media is None:
            count = pages(need + BLOCK)
            slot, reuse = None, 0
            for prev, (salt, prefix, ring_end) in reversed(self.cached.items()):
                if salt != job.salt or len(prefix) > len(job.ids) or len(prefix) - 1 <= reuse:
                    continue
                if count > len(self.pool.used[prev]) and not self.dynamic:
                    continue
                # Draft prefill materializes only the final window. The new prompt
                # must reach at least as far. Never rewind the local ring past
                # the suffix still present after generation and rejected rows.
                slack = self.chunk - (ring_end - len(prefix)) - BLOCK if self.dynamic else 0
                shared = max(0, len(prefix) - slack)
                if job.ids[:shared] != prefix[:shared]:
                    continue
                while shared < len(prefix) and job.ids[shared] == prefix[shared]:
                    shared += 1
                # Replay one shared row for fresh logits and a complete ring.
                if shared - 1 > reuse:
                    slot, reuse = prev, shared - 1
                    if not self.dynamic:
                        break
            if slot is not None:
                frames = self.pool.used[slot]
                if count > len(frames):
                    # The active slots are immutable. Reclaim only other idle
                    # entries, and only when the entire extension will fit.
                    required = count - len(frames)
                    victims = []
                    available = len(self.pool.free)
                    for other in self.cached:
                        if available >= required:
                            break
                        if other != slot:
                            available += len(self.pool.used[other])
                            victims.append(other)
                    if available < required:
                        return None
                    for other in victims:
                        del self.cached[other]
                        self.pool.release(other)
                    frames.extend(self.pool.free.popleft() for _ in range(required))
                    self.dispatch(("bind", slot, frames))
                job.ring_end = self.cached[slot][2]
                job.offset = job.reused = reuse
                del self.cached[slot]
                return slot
        while (entry := self.pool.acquire(need)) is None:
            if not self.cached:
                return None
            victim = next(iter(self.cached))
            self.pool.release(victim)
            del self.cached[victim]
        slot, frames = entry
        self.dispatch(("bind", slot, frames))
        return slot

    def admit(self):
        while True:
            if self.waiting is None:
                try:
                    self.waiting = self.pending.get(timeout=0 if self.active else 0.05)
                except queue.Empty:
                    return
            job = self.waiting
            if job.cancelled.is_set():
                if self.metrics:
                    self.metrics.record(job, "cancel", time.monotonic())
                self.waiting = None
                continue
            slot = self.reserve(job)
            if slot is None:
                return
            job.slot, job.start = slot, time.monotonic()
            self.active[slot] = job
            if self.metrics:
                job.concurrency_start = len(self.active)
                for active in self.active.values():
                    active.concurrency_peak = max(active.concurrency_peak, len(self.active))
            self.reading.append(job)
            self.waiting = None

    def finish(self, job, reason):
        del self.active[job.slot]
        if reason == "cancel" and job.media is not None and isinstance(job.media[1], tuple):
            self.dispatch(("forget", job.slot))
        if reason != "cancel" and job.media is None and job.generated + BLOCK <= self.chunk:
            high = max(job.ring_end, len(job.ids) + job.generated)
            self.cached[job.slot] = (job.salt, job.ids, high)
        else:
            self.pool.release(job.slot)
        now = time.monotonic()
        timings = job.timings(now) if job.first else None
        if reason != "cancel":
            job.send(dict(finish=reason, completion_tokens=job.generated, reused=job.reused, timings=timings))
        if self.metrics:
            self.metrics.record(job, reason, now, timings)

    def emit(self, job, tokens):
        if not job.generated:
            job.first = time.monotonic()
        out = []
        for t in tokens:
            job.generated += 1
            job.anchor = t
            out.append(t)
            if t in (200001, 200008) or job.generated == job.limit:
                job.send(out)
                self.finish(job, "stop" if t in (200001, 200008) else "length")
                return
        job.send(out)

    def tick(self):
        for job in list(self.active.values()):
            if job.cancelled.is_set():
                self.finish(job, "cancel")
        self.admit()
        batch = [j for j in self.active.values() if j.generated]
        while self.reading:
            job = self.reading.popleft()
            if job.cancelled.is_set():
                continue
            off, n = job.offset, len(job.ids)
            end = min(off + self.chunk, n)
            vision = None
            if job.media is not None:
                idx, emb = job.media
                a, b = torch.searchsorted(idx, idx.new_tensor([off, end])).tolist()
                if b > a:
                    offsets = (idx[a:b] - off).tolist()
                    if isinstance(emb, tuple):
                        vision = (offsets, a, len(idx), emb if not a else None)
                    else:
                        vision = (offsets, emb[a:b].contiguous().view(-1).view(torch.uint8).numpy().tobytes())
            keep = max(0, end - max(off, n - WINDOW))
            result = self.dispatch(
                (
                    "prefill",
                    job.slot,
                    off,
                    job.ids[off:end],
                    end == n,
                    keep,
                    job.sampling,
                    job.seed,
                    job.limit,
                    vision,
                )
            )
            if isinstance(result, tuple):
                result, elapsed = result
                job.media_ms += elapsed
            job.offset = end
            if end == n:
                self.emit(job, [result])
            else:
                self.reading.append(job)
            break
        if batch:
            rows = [(j.slot, len(j.ids) + j.generated - 1, j.anchor, j.sampling) for j in batch]
            single = len(batch) == 1
            width = batch[0].verification_width() if self.adaptive and single else BLOCK
            policy = None
            if single and self.dynamic:
                job = batch[0]
                if job.policy is None:
                    job.policy = RescuePolicy() if self.rescue else Policy(self.fixed, self.ranked)
                policy = job.policy
                width = policy.choose()
                if self.calibrate:
                    rows[0] = (*rows[0], *policy.factors())
            tree = single and self.rescue and policy.in_tree
            start = time.monotonic()
            results = self.dispatch(("decode", rows, width, True) if tree else ("decode", rows, width))
            elapsed = time.monotonic() - start
            for job, result in zip(batch, results, strict=True):
                count = result[0]
                leaves = (8 if self.ranked else 4 if self.tree or tree else 0) if single and width == 8 else 0
                branch = int(leaves > 0)
                extra = (len(FACTORS) * (3 if self.ranked else 1) if policy and self.calibrate else 0) + branch
                if (policy and len(result) != 1 + width + extra) or not 1 <= count < len(result) - extra:
                    raise RuntimeError("invalid verification count")
                if policy:
                    hit = result[width + 1] if branch else 0
                    if hit not in (0, 1) or hit >= count:
                        raise RuntimeError("invalid branch count")
                    job.branches += leaves
                    job.rescued += hit
                    policy.observe(width, count - hit, elapsed, result[width + 1 + branch :], hit)
                    result = result[: width + 1]
                job.windows += 1
                job.batch_sum += len(batch)
                job.short_windows += int(width < BLOCK)
                job.verified += len(result) - 2 + leaves
                job.accepted += count - 1
                job.recent.append(count - 1)
                self.emit(job, result[1 : 1 + count])

    def loop(self):
        try:
            while not self.closed.is_set():
                self.tick()
        finally:
            self.closed.set()
            for job in self.active.values():
                job.send(None)
            if self.metrics:
                now = time.monotonic()
                for job in self.active.values():
                    self.metrics.record(job, "error", now)
                if self.waiting is not None:
                    self.metrics.record(self.waiting, "error", now)
                while True:
                    try:
                        job = self.pending.get_nowait()
                    except queue.Empty:
                        break
                    self.metrics.record(job, "error", now)
                self.metrics.close()
