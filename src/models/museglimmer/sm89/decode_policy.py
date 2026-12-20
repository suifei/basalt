"""Per-job controls for single-stream rejection sampling."""

from collections import deque
import torch

WIDTHS = (4, 8, 12, 16)
# Relative to the configured draft temperature. The target never sees these.
FACTORS = (0.625, 0.8125, 1.0, 1.25, 1.5)
SCALE = 100000


def overlap_scores(matches, p, q, ratio, kept):
    """Estimate acceptance under alternative proposals on reached prefixes.

    Reweight the actual conditional proposal q at different temperatures.
    p has already been normalized by the verifier. Include the first rejected
    position, never suffixes conditioned on a rejected token. Limit to the
    positions present even in the narrowest window.
    """
    n = min(WIDTHS) - 1
    on_q = (matches[:, :n] * p[:, :n, :, None]).sum(-2)
    per_edge = ratio.ndim == 3
    power = ratio[:, :, None, :] if per_edge else ratio[:, None, None, :]
    alt = q[:, :n, :, None].pow(power)
    alt = alt / alt.sum(-2, keepdim=True).clamp_min(1e-30)
    overlap = torch.minimum(on_q[..., None], alt).sum(-2)
    reached = torch.cat((torch.ones_like(kept[:, :1]), kept[:, : n - 1]), 1).int().cumprod(-1)
    if per_edge:
        return (overlap * reached[..., None] * SCALE).round().int().flatten(1)
    score = (overlap * reached[..., None]).sum(1) / reached.sum(1, keepdim=True)
    return (score * SCALE).round().int()


class Policy:
    in_tree = False

    def __init__(self, fixed=0, ranked=False):
        self.fixed = fixed
        self.ranked = ranked
        self.extra = deque(maxlen=64)
        self.edge_scores = [[0.0] * len(FACTORS) for _ in range(3)]
        self.edge_index = [FACTORS.index(1.0)] * 3
        self.edge_counts = [0] * 3
        self.width = 8
        self.index = FACTORS.index(1.0)
        self.scores = [0.0] * len(FACTORS)
        self.times = {w: deque(maxlen=16) for w in WIDTHS}
        self.history = deque(maxlen=96)
        self.calls = 0
        self.totals = {w: [0, 0, 0.0] for w in WIDTHS}
        self.reached = [0] * (max(WIDTHS) - 1)
        self.hits = [0] * len(self.reached)
        self.temperatures = [0] * len(FACTORS)

    def choose(self):
        if self.fixed:
            return self.fixed
        if self.calls < 8:
            return (8, 16, 4, 12)[self.calls % 4]
        # Probe the full tail and periodically refresh each width's cost.
        if self.calls % 16 == 0:
            return 16
        if self.calls % 32 == 15:
            return WIDTHS[(self.calls // 32) % 3]
        if self.calls % 4:
            return self.width
        # A window that accepted its entire prefix is right-censored.
        # Never count unverified suffix positions as misses.
        seen, hits = [0] * 15, [0] * 15
        for width, count in self.history:
            for i in range(min(width - 1, count)):
                seen[i] += 1
                hits[i] += int(i + 1 < count)
        expected = survival = 1.0
        rate = {}
        for i, attempts in enumerate(seen):
            survival *= (hits[i] + 1) / (attempts + 2)
            expected += survival
            w = i + 2
            if w in self.times:
                times = sorted(self.times[w])
                # Eight-wide tree windows include the measured cost of all leaves.
                rescue = (sum(self.extra) + 1) / (len(self.extra) + 4) if self.ranked and w == 8 else 0
                rate[w] = (expected + rescue) / times[len(times) // 2]
        best = max(rate, key=rate.get)
        if rate[best] > rate[self.width] * 1.02:
            self.width = best
        return self.width

    def factors(self):
        if self.ranked:
            return tuple(FACTORS[i] for i in self.edge_index)
        return (FACTORS[self.index],)

    def observe(self, width, count, elapsed, scores, rescued=0):
        if self.ranked:
            if width == 8:
                self.extra.append(rescued)
            # Ignore the proposal tail after a rejection. Estimate each
            # reached edge's target overlap independently of the others.
            assert len(scores) == 3 * len(FACTORS)
            for edge in range(min(3, count)):
                self.edge_counts[edge] += 1
                n = self.edge_counts[edge]
                avg = self.edge_scores[edge]
                for i in range(len(FACTORS)):
                    avg[i] += (scores[edge * len(FACTORS) + i] / SCALE - avg[i]) / min(40, n)
                if n % 8 == 0:
                    best = max(range(len(FACTORS)), key=avg.__getitem__)
                    if avg[best] > avg[self.edge_index[edge]] + 0.003:
                        self.edge_index[edge] = best
            self.index = self.edge_index[0]
            scores = []
        self.history.append((width, count))
        if not self.in_tree:
            self.times[width].append(max(elapsed, 1.0e-9))
        row = self.totals[width]
        row[0] += 1
        row[1] += count
        row[2] += elapsed
        for i in range(min(width - 1, count)):
            self.reached[i] += 1
            self.hits[i] += int(i + 1 < count)
        self.calls += 1
        self.temperatures[self.index] += 1
        if scores:
            alpha = max(1 / self.calls, 1 / 64)
            for i, value in enumerate(scores):
                self.scores[i] += alpha * (value / SCALE - self.scores[i])
            if self.calls % 16 == 0:
                best = max(range(len(FACTORS)), key=self.scores.__getitem__)
                if self.scores[best] > self.scores[self.index] + 0.005:
                    self.index = best

    def metrics(self):
        data = {}
        for w, (calls, tokens, seconds) in self.totals.items():
            data[f"w{w}_windows"] = calls
            data[f"w{w}_verified_outputs"] = tokens
            data[f"w{w}_ms"] = 1000 * seconds
        for i, (seen, hits) in enumerate(zip(self.reached, self.hits), 1):
            data[f"pos{i}_reached"] = seen
            data[f"pos{i}_accepted"] = hits
        for i, n in enumerate(self.temperatures):
            data[f"proposal_band{i}_windows"] = n
        return data


class RescuePolicy(Policy):
    """Keep long's sampler. Route only sustained low-throughput, low-overlap jobs."""

    def __init__(self):
        super().__init__()
        self.in_tree = False
        self.recent = deque(maxlen=32)
        self.entries = self.exits = self.first = self.cooldown = 0
        self.tree_windows = self.tree_outputs = self.tree_hits = 0
        self.tree_ms = 0.0
        self.entry_speed = 0.0

    def choose(self):
        return 8 if self.in_tree else super().choose()

    def observe(self, width, count, elapsed, scores, rescued=0):
        super().observe(width, count, elapsed, scores, rescued)
        if self.in_tree:
            self.tree_windows += 1
            self.tree_ms += elapsed * 1000
            self.tree_outputs += count + rescued
            self.tree_hits += rescued
        if self.cooldown:
            self.cooldown -= 1
            return
        # Count only reached draft positions. Full matches are right-censored.
        self.recent.append((count + rescued, elapsed, min(3, count - 1), min(3, count, width - 1)))
        if len(self.recent) < self.recent.maxlen or self.calls % 8:
            return
        tokens, seconds, kept, seen = map(sum, zip(*self.recent))
        speed = tokens / max(seconds, 1e-9)
        overlap = kept / seen
        if not self.in_tree:
            if speed >= 100 or overlap >= 0.755:
                return
            self.in_tree = True
            self.entries += 1
            self.first = self.first or self.calls + 1
            self.entry_speed = speed
        else:
            if speed < 110 and overlap < 0.80 and speed >= self.entry_speed * 0.97:
                return
            self.in_tree = False
            self.exits += 1
            self.cooldown = 32
        self.recent.clear()

    def metrics(self):
        return dict(
            super().metrics(),
            rescue_entries=self.entries,
            rescue_exits=self.exits,
            rescue_first=self.first,
            rescue_windows=self.tree_windows,
            rescue_ms=self.tree_ms,
            rescue_outputs=self.tree_outputs,
            branch_candidates=4 * self.tree_windows,
            branch_hits=self.tree_hits,
        )
