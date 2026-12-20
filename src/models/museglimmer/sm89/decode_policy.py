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
    alt = q[:, :n, :, None].pow(ratio[:, None, None, :])
    alt = alt / alt.sum(-2, keepdim=True).clamp_min(1e-30)
    overlap = torch.minimum(on_q[..., None], alt).sum(-2)
    reached = torch.cat((torch.ones_like(kept[:, :1]), kept[:, : n - 1]), 1).int().cumprod(-1)
    score = (overlap * reached[..., None]).sum(1) / reached.sum(1, keepdim=True)
    return (score * SCALE).round().int()


class Policy:
    def __init__(self, fixed=0):
        self.fixed = fixed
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
                rate[w] = expected / times[len(times) // 2]
        best = max(rate, key=rate.get)
        if rate[best] > rate[self.width] * 1.02:
            self.width = best
        return self.width

    def observe(self, width, count, elapsed, scores):
        self.history.append((width, count))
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
