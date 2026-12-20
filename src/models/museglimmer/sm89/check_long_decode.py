"""Offline checks for the isolated TP4 candidate. No model or GPU allocation."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from check import Reference
from decode_policy import FACTORS, SCALE, WIDTHS, Policy, RescuePolicy
from model import Muse, branch_result, branch_tokens, commit_branch, ranked_leaves, verify_draw
from pages import Address, PAGE, pages
from scheduler import Job, Scheduler
from worker import Runner


class ControlTests(unittest.TestCase):
    def test_censor_cost_and_recovery(self):
        p = Policy()

        def phase(count, costs):
            widths = []
            for _ in range(256):
                w = p.choose()
                widths.append(w)
                p.observe(w, min(count, w), costs[WIDTHS.index(w)], [])
            return widths

        first = phase(1, [0.02, 0.04, 0.05, 0.06])
        self.assertEqual(set(first), set(WIDTHS))
        self.assertGreater(first[-64:].count(4), 55)
        self.assertEqual(p.reached[:2], [256, 0])
        self.assertEqual(p.hits[0], 0)
        second = phase(16, [0.03] * 4)
        self.assertGreater(second[-64:].count(16), 55)
        self.assertEqual(p.hits[0], 256)
        self.assertEqual(p.hits[3], p.reached[3])
        self.assertEqual(p.reached[3], sum(w > 4 for w in second))
        self.assertEqual(sum(p.temperatures), 512)
        self.assertEqual(p.metrics()["pos1_reached"], 512)
        self.assertEqual(Policy().calls, 0)
        self.assertEqual(Policy(12).choose(), 12)

    def test_overlap_ignores_rejected_suffix(self):
        batch = 2
        ids = torch.tensor([1, 2, 3]).expand(batch, 4, 3)
        draft = torch.tensor([2, 1]).expand(batch, 3, 2)
        q = torch.tensor([0.8, 0.2]).expand(batch, 3, 2)
        p = torch.tensor([0.4, 0.1, 0.5]).expand(batch, 4, 3).clone()
        p[:, 1:] = torch.tensor([0.2, 0.8, 0.0])
        proposed = draft[:, :, 0]
        u = torch.zeros(batch, 4, 2)
        u[0, 0, 0] = 0.99
        factors = torch.tensor([[1.0, 2.0], [1.0, 2.0]])
        args = (proposed, draft, q, u, ids, p)
        tokens, metrics = verify_draw(*args, ratios=factors)
        self.assertTrue(torch.equal(tokens, verify_draw(*args)))
        self.assertEqual(metrics[0, 0].item(), round(0.3 * SCALE))
        self.assertEqual(metrics[0, 1].item(), round((0.1 + 1 / 17) * SCALE))
        self.assertEqual(metrics[1, 0].item(), round((0.3 + 2) / 3 * SCALE))
        ctrl = Policy()
        for _ in range(16):
            ctrl.observe(8, 2, 0.04, [100, 200, 300, 400, 10000])
        self.assertEqual(ctrl.index, 4)

    def test_sampling_preserved_across_temperatures(self):
        gen = torch.Generator().manual_seed(42)
        b = 20000
        ids = torch.arange(3).expand(b, 4, 3)
        target = torch.tensor([0.45, 0.35, 0.20]).expand(b, 4, 3)
        grid = torch.tensor(FACTORS)[None]
        for factor in FACTORS:
            q = (torch.tensor([1.5, 0.8, -0.8]) / factor).softmax(0)
            chosen = torch.multinomial(q, b * 3, replacement=True, generator=gen).view(b, 3)
            uniforms = torch.rand(b, 4, 2, generator=gen)
            args = (chosen, ids[:, :3], q.expand(b, 3, 3), uniforms, ids, target)
            result, scores = verify_draw(*args, ratios=factor / grid)
            self.assertTrue(result.equal(verify_draw(*args)))
            self.assertTrue(((scores >= 0) & (scores <= SCALE)).all())
            empirical = torch.bincount(result.view(b, 4)[:, 0], minlength=3) / b
            torch.testing.assert_close(empirical, target[0, 0], atol=0.015, rtol=0)

    def test_runner_inputs(self):
        class Fake:
            device = "cpu"
            kv = SimpleNamespace(slots=32, context=1048576)

            def step(self, *args):
                return args

        config = SimpleNamespace(
            long_decode=True, calibrate_draft=True, draft_temperature=0.8, tune_kv=True, speculative="rejection"
        )
        r = Runner(Fake(), True, config)
        for pos in (8191, 8192, 131072, 262143, 280332, 393216, 524288, 1048559):
            args = r.decode([(0, pos, 3, (1.0, 0.95, 64), 1.25)], 8)
            self.assertEqual(
                args[3], next(n for n in (8192, 131072, 262144, 393216, 524288, 1048576) if n > pos)
            )
            self.assertEqual(args[4].shape, (1, 3))
            self.assertEqual(args[-2].item(), 1.0)
            self.assertEqual(args[-1].shape, (1, len(FACTORS)))
        multi = r.decode([(0, 99, 0, (1.0, 0.95, 64)), (1, 222, 3, (0.6, 0.90, 4))])
        self.assertEqual(multi[4].shape, (2, 3))
        self.assertIsNone(multi[-1])

    def test_step_keeps_scores_outside_tokens(self):
        class FakeMuse:
            device = "cpu"
            greedy = False
            d = True
            kv = SimpleNamespace(slots=32, context=1048576)
            kv_plans = {(393216, w): 64 for w in WIDTHS}
            step = Muse.step

            def propose(self, anchor, pos, slots, limit, width, draw):
                self.temp = draw[2].item()
                qids = torch.arange(16, dtype=torch.int32).expand(1, width - 1, 16)
                q = torch.zeros_like(qids, dtype=torch.float32)
                q[:, :, 1] = 1
                guesses = qids[:, :, 1]
                proposal = torch.cat((anchor[:, None], guesses), 1)
                return proposal.flatten(), (guesses, qids, q, torch.full((1, width, 2), 0.5))

            def forward(self, proposal, pos, head, slots, limit, fold):
                assert fold == 64
                logits = torch.zeros(head, 64)
                logits[:, 1] = 30.0
                logits[2, 2] = 60.0
                return logits, torch.arange(64, dtype=torch.int32).expand(head, 64)

        m = FakeMuse()
        runner = Runner(
            m,
            True,
            SimpleNamespace(
                tune_kv=True,
                calibrate_draft=True,
                long_decode=True,
                draft_temperature=0.8,
                speculative="rejection",
            ),
        )
        with patch("model.dist.broadcast") as broadcast:
            for w in WIDTHS:
                (row,) = runner(("decode", [(0, 280332, 42, (1.0, 0.95, 64), 1.25)], w))
                self.assertEqual(m.temp, 1.0)
                self.assertEqual(row[:4], [3, 1, 1, 2])
                self.assertEqual(len(row), 1 + w + len(FACTORS))
                self.assertEqual(row[1 + w :], [66667] * len(FACTORS))
                self.assertEqual(broadcast.call_args.args[0].numel(), w)

    def test_scheduler_separates_diagnostics(self):
        args = SimpleNamespace(
            context=2048, budget=5120, slots=2, chunk=64, long_decode=True, calibrate_draft=True, adaptive=True
        )
        windows = []

        def dispatch(cmd):
            if cmd[0] == "prefill":
                return 7
            if cmd[0] != "decode":
                return
            _, rows, w = cmd
            single = len(rows) == 1
            self.assertTrue(all(len(r) == (5 if single else 4) for r in rows))
            windows.append((len(rows), w))
            extra = [0, 0, 0, 0, SCALE] if single else []
            return [[2, 10, 11] + [22] * (w - 2) + extra for _ in rows]

        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "metrics"
            with patch.dict("os.environ", BASALT_PERF_LOG=str(f)):
                sched = Scheduler(args, dispatch)
            a, b = (Job([1, 2, 3], n, (1.0, 0.95, 64), seed=3) for n in (75, 8))
            sched.submit(a)
            sched.tick()
            sched.tick()
            sched.submit(b)
            for _ in range(100):
                sched.tick()
                if not sched.active:
                    break
            sched.metrics.close()
            self.assertEqual((a.generated, b.generated), (75, 8))
            self.assertIn((2, 16), windows)
            self.assertEqual(a.verified, sum(w - 1 for _, w in windows))
            self.assertEqual(a.accepted, len(windows))
            self.assertEqual(a.policy.index, 4)
            self.assertEqual(a.policy.calls, sum(n == 1 for n, _ in windows))
            emitted = [t for msg in a.output.queue if isinstance(msg, list) for t in msg]
            self.assertEqual(emitted, [7] + [10, 11] * 37)
            log = [json.loads(x) for x in f.read_text(encoding="utf8").splitlines()]
            self.assertEqual(len(log), 2)
            self.assertEqual(log[-1]["pos1_reached"], a.policy.calls)
            self.assertFalse(any(type(v) is str for row in log for k, v in row.items() if k != "status"))


class RescueTests(unittest.TestCase):
    def test_fast_identical_and_gate_needs_both(self):
        for count, seconds in [(5, 0.034), (2, 0.015), (4, 0.052)]:
            plain = Policy()
            p = RescuePolicy()
            for _ in range(160):
                w = plain.choose()
                self.assertEqual((w, plain.factors()), (p.choose(), p.factors()))
                for x in (plain, p):
                    x.observe(w, min(w, count), seconds, [0, 0, 0, SCALE, 0])
            self.assertEqual(p.entries, 0)

    def test_slow_switch_and_recover(self):
        p = RescuePolicy()
        for _ in range(32):
            p.observe(p.choose(), 2, 0.035, [])
        self.assertTrue(p.in_tree)
        self.assertEqual((p.choose(), p.first), (8, 33))
        costs = list(p.times[8])
        for i in range(32):
            p.observe(8, 2, 0.036, [], i % 2)
        self.assertTrue(p.in_tree)
        for _ in range(32):
            if not p.in_tree:
                break
            p.observe(8, 6, 0.036, [])
        self.assertFalse(p.in_tree)
        self.assertEqual(list(p.times[8]), costs)
        self.assertEqual(p.tree_hits, 16)
        self.assertEqual(p.exits, 1)
        for _ in range(32):
            p.observe(p.choose(), 2, 0.035, [])
        self.assertFalse(p.in_tree)

    def test_too_expensive_leaves_fall_back(self):
        p = RescuePolicy()
        for _ in range(32):
            p.observe(p.choose(), 2, 0.034, [])
        for _ in range(32):
            p.observe(p.choose(), 2, 0.048, [])
        self.assertFalse(p.in_tree)
        self.assertEqual((p.entries, p.exits), (1, 1))

    def test_primary_and_rescue_graph_separation(self):
        class Fake:
            device = "cpu"
            kv = SimpleNamespace(slots=2, context=1048576)

            def step(self, *args, **kw):
                return kw.get("rescue", False), args[-1].shape

        args = SimpleNamespace(
            rescue_tree=True, calibrate_draft=True, adaptive=True, tune_kv=True, speculative="rejection"
        )
        runner = Runner(Fake(), True, args)
        row = (0, 280000, 91, (1.0, 0.95, 64), 1.0)
        for route in [False, True, False]:
            self.assertEqual(runner.decode([row], 8, route), (route, (1, 5)))
        with self.assertRaises(ValueError):
            runner.decode([row, row], 8, True)
        with self.assertRaises(ValueError):
            runner.decode([row], 16, True)

    def test_scheduler_metrics_and_no_metadata_tokens(self):
        args = SimpleNamespace(
            context=2048,
            budget=5120,
            slots=2,
            chunk=64,
            long_decode=True,
            calibrate_draft=True,
            adaptive=True,
            rescue_tree=True,
        )

        def dispatch(cmd):
            if cmd[0] == "prefill":
                return 7
            if cmd[0] != "decode":
                return
            width = cmd[2]
            rescue = len(cmd) == 4 and cmd[3]
            return [[2 + int(rescue), 11, 12, 13] + [22] * (width - 3) + ([1] if rescue else []) + [SCALE] * 5]

        with patch.dict("os.environ", BASALT_PERF_LOG=""):
            sched = Scheduler(args, dispatch)
        a = Job([1, 2, 3], 89, (1.0, 0.95, 64), seed=5)
        sched.submit(a)
        with patch("scheduler.time.monotonic", side_effect=[i * 0.034 for i in range(3000)]):
            for _ in range(60):
                sched.tick()
                if not sched.active:
                    break
        emitted = [v for msg in a.output.queue if isinstance(msg, list) for v in msg]
        self.assertEqual(emitted, [7] + [11, 12] * 32 + [11, 12, 13] * 8)
        self.assertEqual((a.branches, a.rescued), (32, 8))
        self.assertEqual(a.policy.metrics()["rescue_windows"], 8)
        self.assertEqual(a.policy.metrics()["branch_hits"], 8)


class BranchTests(unittest.TestCase):
    def test_ranked_edges_and_rescue(self):
        ids = torch.arange(16, dtype=torch.int32)[None, None, :].expand(1, 7, 16)
        proposal = ids[:, :, 0]
        q = torch.zeros((1, 7, 16))
        q[:, :, 0] = 1
        q[0, 2, 0] = 0.2
        q[0, 2, 1:9] = 0.1
        leaves, parents = ranked_leaves((proposal, ids, q, None))
        self.assertEqual(sorted(leaves.tolist()), list(range(1, 9)))
        self.assertEqual(parents.tolist(), [2] * 8)
        for j in range(8):
            row = torch.tensor([[3, 0, 0, leaves[j].item(), 9, 9, 9, 9, 9]], dtype=torch.int32)
            hit, edge = branch_result(
                row,
                leaves,
                torch.arange(20, 28, dtype=torch.int32)[:, None],
                torch.ones(8, 1),
                torch.zeros(1, 8, 2),
                parents,
            )
            self.assertEqual((row[0, 0].item(), row[0, 4].item(), hit.item(), edge.item()), (4, 20 + j, 1, j))
            kv = SimpleNamespace(
                **{k: torch.arange(16).reshape(1, 1, 1, 16, 1, 1) for k in ("full", "local", "draft")}
            )
            commit_branch(kv, torch.arange(16), torch.arange(16), row, hit, edge)
            self.assertTrue(all(arr.flatten()[3] == 8 + j for arr in vars(kv).values()))

    def test_three_temperatures_and_cost(self):
        policy = Policy(ranked=True)
        scores = [SCALE, 0, 0, 0, 0, 0, 0, 0, 0, SCALE, 0, SCALE, 0, 0, 0]
        for _ in range(16):
            policy.observe(8, 1, 0.033, scores, 0)
        self.assertEqual(policy.factors(), (FACTORS[0], 1.0, 1.0))
        for _ in range(8):
            policy.observe(8, 3, 0.033, scores, 1)
        self.assertEqual(policy.factors(), (FACTORS[0], FACTORS[4], FACTORS[1]))
        for rescue, expected in ((0, 4), (1, 8)):
            p = Policy(ranked=True)
            for _ in range(40):
                for w in WIDTHS:
                    p.observe(w, 1, 0.031 if w == 4 else 0.036, scores, rescue if w == 8 else 0)
            self.assertEqual(p.choose(), 16)
            for w in WIDTHS:
                p.observe(w, 1, 0.031 if w == 4 else 0.036, scores, rescue if w == 8 else 0)
            self.assertEqual(p.choose(), expected)

    def test_per_edge_calibration_preserves_target(self):
        ids = torch.arange(3).expand(1, 4, 3)
        p = torch.tensor([0.2, 0.3, 0.5]).expand(1, 4, 3)
        q = torch.tensor([0.2, 0.3, 0.5]).expand(1, 3, 3)
        args = (torch.tensor([[2, 0, 1]]), ids[:, :3], q, torch.zeros(1, 4, 2), ids, p)
        target, scores = verify_draw(*args, torch.ones(1, 3, 5))
        torch.testing.assert_close(target, verify_draw(*args))
        self.assertEqual(scores.tolist(), [[SCALE] * 15])

    def test_alternate_excludes_primary(self):
        ids = torch.tensor([[[3, 5, 2]] * 7])
        scores = torch.tensor([[[0.7, 0.2, 0.1]] * 7])
        leaves = branch_tokens((torch.tensor([[3, 5, 2, 3, 3, 3, 3]]), ids, scores, None))
        self.assertEqual(leaves.tolist(), [5, 3, 3, 5])

    def test_correction_bonus_and_page_repair(self):
        leaves = torch.arange(11, 15, dtype=torch.int32)
        alt = torch.arange(30, 34, dtype=torch.int32)[:, None]
        for depth in range(1, 9):
            for match in (False, True):
                row = torch.tensor([[depth, 11, 12, 13, 14, 15, 16, 17, 18]], dtype=torch.int32)
                original = row.clone()
                hit, edge = branch_result(
                    row, leaves if match else leaves + 40, alt, torch.ones(4, 1), torch.zeros(1, 8, 2)
                )
                expected = int(match and depth <= 4)
                self.assertEqual(hit.item(), expected)
                if expected:
                    original[0, 0] += 1
                    original[0, depth + 1] = 29 + depth
                torch.testing.assert_close(row, original)
                cells = torch.arange(2 * 2 * 4 * 4).reshape(2, 2, 4, 4, 1, 1)
                full = torch.arange(15, 3, -1)
                local = torch.arange(12).roll(5)
                kv = SimpleNamespace(**{k: cells.clone() for k in ("full", "local", "draft")})
                commit_branch(kv, full, local, row, hit, edge)
                for name, storage in vars(kv).items():
                    indices = full if name == "full" else local
                    ref = cells.clone().flatten(2, 3)
                    if expected:
                        ref[:, :, indices[depth]] = ref[:, :, indices[7 + depth]]
                    torch.testing.assert_close(storage, ref.view_as(cells))


class PrefixTests(unittest.TestCase):
    def setUp(self):
        args = SimpleNamespace(
            context=16384, budget=32768, slots=4, chunk=4096, long_decode=True, adaptive=True
        )
        self.events = []
        self.s = Scheduler(args, lambda cmd: self.events.append((cmd[0], cmd[1], list(cmd[2]))))
        self.seq = list(range(8000))

    def prefix(self, seq, generated=100, salt="A", limit=256):
        job = Job(seq, limit, (), salt=salt)
        job.slot = self.s.reserve(job)
        self.s.active[job.slot] = job
        job.generated = generated
        self.s.finish(job, "stop")
        return job

    def test_grow_preserves_pages_and_logits_replay(self):
        one = self.prefix(self.seq)
        original = list(self.s.pool.used[one.slot])
        two = self.prefix(self.seq + list(range(650)))
        self.assertEqual((one.slot, two.reused), (two.slot, len(self.seq) - 1))
        self.assertEqual(len(self.events), 2)
        self.assertEqual(self.events[-1][2][: len(original)], original)
        self.assertGreater(len(self.events[-1][2]), len(original))
        self.assertEqual(len(set(self.events[-1][2]) | set(self.s.pool.free)), 128)
        self.assertEqual(self.prefix(two.ids, salt="B").reused, 0)

    def test_bounded_edit_and_high_water(self):
        self.prefix(self.seq, generated=3750, limit=4000)
        edited = self.seq[:-50] + [0] * 50
        self.assertEqual(self.prefix(edited, generated=1).reused, 7949)
        too_far = edited[:-600] + [0] * 600
        self.assertEqual(self.prefix(too_far).reused, 0)
        self.assertEqual(self.prefix(too_far[:-10]).reused, 0)
        media = Job(too_far, 200, (), media=object(), salt="A")
        self.s.reserve(media)
        self.assertEqual(media.reused, 0)

    def test_cannot_evict_a_live_slot(self):
        one = self.prefix(self.seq)
        held = self.s.pool.acquire(22500)
        remaining = len(self.s.pool.free)
        first = list(self.s.pool.used[one.slot])
        nxt = Job(self.seq + [9] * 4000, 500, (), salt="A")
        self.assertIsNone(self.s.reserve(nxt))
        self.assertEqual(len(self.s.pool.free), remaining)
        self.assertEqual(self.s.pool.used[one.slot], first)
        self.assertIn(held[0], self.s.pool.used)
        self.s.pool.release(held[0])
        self.assertEqual(self.s.reserve(nxt), one.slot)
        self.assertEqual(nxt.reused, len(self.seq) - 1)

    def test_reclaim_completed_only(self):
        self.prefix(self.seq)
        for salt in ("B", "C"):
            self.prefix(self.seq, salt=salt)
        x = self.prefix(self.seq + [7] * 5900, limit=1500)
        self.assertEqual(x.reused, len(self.seq) - 1)
        y = self.prefix(self.seq + [7] * 5900 + [9] * 100, limit=2200)
        self.assertEqual(y.reused, len(x.ids) - 1)
        self.assertEqual(y.slot, x.slot)
        self.assertEqual(y.slot, self.events[-1][1])
        self.assertEqual(len(self.s.cached), 2)
        self.assertEqual(len(self.s.pool.free) + sum(map(len, self.s.pool.used.values())), 128)


class AttentionTests(unittest.TestCase):
    def test_fragmented_history_and_causal_suffix(self):
        def fa(q, kc, vc, k, v, pos, *args):
            if args[8]:
                return Reference.fa(q, kc, vc, k, v, pos, *args)
            self.assertEqual(q.shape[2], 1)
            self.assertIn(args[-1], (32, 64, 128))
            table = args[4]

            def unpack(t):
                return t[table[0, : pages(int(pos[0]))]].reshape(-1, 128)[: int(pos[0])].float()

            logits = q.reshape(-1, 128).float() @ unpack(kc).T / (128**0.5)
            return (logits.softmax(-1) @ unpack(vc)).reshape_as(q).bfloat16(), logits.logsumexp(-1)

        def merge(q, k, v, h, lse):
            rows = q.shape[1]
            state = h.view(rows, 8, 128).float()
            z = lse.view(rows, 8, 1)
            for t in range(rows):
                dot = (q[0, t:].float() * k[0, t].float()).sum(-1, keepdim=True) / (128**0.5)
                next_z = torch.logaddexp(z[t:], dot)
                state[t:] = state[t:] * (z[t:] - next_z).exp() + v[0, t].float() * (dot - next_z).exp()
                z[t:] = next_z
            return state.bfloat16().view_as(q)

        m = SimpleNamespace(fa=fa, native=SimpleNamespace(merge=merge))
        gen = torch.Generator().manual_seed(31)

        def random(*shape):
            return torch.randn(*shape, generator=gen, dtype=torch.bfloat16)

        for n in WIDTHS:
            for pos in (1, 255, 256, 509):
                table = torch.tensor([[3, 0, 2, 1]], dtype=torch.int32)
                where = torch.arange(pos, pos + n)
                rows = table[0, where // PAGE] * PAGE + where % PAGE
                addr = Address(rows.long(), torch.tensor([pos + n], dtype=torch.int32), table)
                q = random(1, n, 8, 128) * 3.87
                k, v = random(1, n, 1, 128), random(1, n, 1, 128)
                k[0, -1] = q[0, 0, 0] * 2
                cache = random(2, 4, PAGE, 1, 128)
                copy = cache.clone()
                expected = Muse.attend(m, q, k, v, cache, addr, False, True)
                actual = Muse.attend(m, q, k, v, copy, addr, False, True, 64)
                self.assertTrue(cache.equal(copy))
                torch.testing.assert_close(actual.float(), expected.float(), rtol=0.025, atol=0.004)


if __name__ == "__main__":
    unittest.main()
