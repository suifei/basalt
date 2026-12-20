"""TP4 execution for the isolated Muse server. One control pipe per rank."""

import tempfile
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.distributed as dist

from decode_policy import FACTORS, WIDTHS
from model import Muse
from fast import spans, start_ipc, tune_history
from media import DeviceVision
from parity import check_gpu, check_dense
from scheduler import Scheduler
from weights import BF, BLOCK, H, TP


class Runner:
    def __init__(self, model, eager, args=None):
        self.model, self.dev, self.eager = model, model.device, eager
        self.graphs = {}
        self.vision = None
        self.lanes = getattr(args, "tiles", 1)
        self.draft_temperature = getattr(args, "draft_temperature", 1.0)
        self.adaptive = getattr(args, "adaptive", False)
        self.long_decode = getattr(args, "long_decode", False)
        self.tune_kv = getattr(args, "tune_kv", False)
        self.ranked = getattr(args, "adaptive_tree", False)
        self.rescue = getattr(args, "rescue_tree", False)
        self.grid = torch.tensor(FACTORS, device=self.dev) if getattr(args, "calibrate_draft", False) else None
        self.draws, self.seeds = None, None
        if getattr(args, "speculative", "match") == "rejection":
            self.seeds = torch.zeros(model.kv.slots, dtype=torch.int64, device=self.dev)
        else:
            self.draws = torch.zeros((model.kv.slots, model.capacity), dtype=torch.float32, device=self.dev)

    def step(self, buf, limit, width, rescue=False):
        slot, pos, anchor = buf[:, :3].int().T.contiguous()
        seeds = None if self.seeds is None else self.seeds.index_select(0, slot)
        temperature, ratios = self.draft_temperature, None
        if self.grid is not None and len(buf) == 1:
            if self.ranked:
                factors = buf[:, 6:9]
                ratios = factors[:, :, None] / self.grid
                temperature = factors * self.draft_temperature
            else:
                factor = buf[:, 6]
                ratios = factor[:, None] / self.grid
                temperature = factor * temperature
        return self.model.step(
            anchor,
            pos,
            slot,
            limit,
            buf[:, 3:6],
            self.draws,
            width,
            seeds,
            temperature,
            ratios,
            **({"rescue": True} if rescue else {}),
        )

    def decode(self, rows, width=BLOCK, rescue=False):
        if rescue and (not self.rescue or len(rows) != 1 or width != 8):
            raise ValueError("rescue requires a single width-eight request")
        b = len(rows)
        end = max(r[1] for r in rows) + 1
        limit = next(n for n in self.limits() if end <= n)
        data = torch.tensor(
            [(s, p, a, *opts, *extra) for s, p, a, opts, *extra in rows], dtype=torch.float32, device=self.dev
        )
        graph = self.graphs.get((b, limit, width, rescue))
        if graph is None:
            return self.step(data, limit, width, rescue)
        executable, buf, out = graph
        buf.copy_(data)
        executable.replay()
        return out

    def select_prefill(self):
        """Check top candidates before enabling communication overlap on this host."""
        from pages import pages

        m = self.model
        n = min(m.kv.chunk, 2944)
        if not self.lanes or n < 1536:
            self.lanes = 1
            return
        tests = (1, 2, 3, 4) if self.lanes == -1 else (1, self.lanes)
        if tests[-1] == 1:
            return
        m.kv.bind(0, list(range(pages(n + BLOCK))))
        ids = (torch.arange(n, dtype=torch.int32, device=self.dev) % 200 + 256).contiguous()
        t = ids.new_zeros(1)
        views = spans(m.kv, 0, 0, n, self.dev) if m.varlen is not None else (None, None)

        def probe(k):
            if k == 1:
                return m.forward(ids, t, 1, t, n, None, 128, views)
            return m.prefill_overlap(ids, 0, 0, 1, None, 128, k)

        times = []
        for k in tests:
            probe(k)
            begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            begin.record()
            scores, top = probe(k)
            end.record()
            end.synchronize()
            seconds = begin.elapsed_time(end) / 1000
            if k == 1:
                ref = set(top[0].tolist())
                best = top[0, 0].item()
            overlap = len(ref.intersection(top[0].tolist()))
            if not scores.isfinite().all() or best not in top[0, :4] or overlap < 48:
                raise RuntimeError(f"overlap prefill parity failed for {k} tiles, top64 overlap {overlap}")
            times.append(seconds)
            if not m.rank:
                print(
                    "prefill tiles",
                    k,
                    "rows",
                    n,
                    "tok/s",
                    round(n / seconds, 2),
                    "top64 overlap",
                    overlap,
                    flush=True,
                )
        if self.lanes == -1:
            costs = torch.tensor(times, device=self.dev)
            dist.all_reduce(costs, op=dist.ReduceOp.MAX)
            self.lanes = tests[costs.argmin().item()]
        print("selected prefill tiles", self.lanes, "rank", m.rank, flush=True)

    def limits(self):
        ctx = self.model.kv.context
        limits = {8192, min(131072, ctx), ctx}
        if self.tune_kv:
            limits.update(n for n in (262144, 393216, 524288) if n < ctx)
        return sorted(limits)

    def warm(self, sizes):
        m = self.model
        for i in range(max(sizes)):
            m.kv.bind(i, [i])
        if self.eager:
            return
        shapes = [(b, 8192, BLOCK) for b in sizes]
        for limit in self.limits():
            if limit > 8192:
                shapes.append((1, limit, BLOCK))
            if self.adaptive:
                shapes.extend((1, limit, w) for w in (WIDTHS[:-1] if self.long_decode else (8,)))
        variants = [(*shape, False) for shape in shapes]
        if self.rescue:
            variants.extend((1, limit, 8, True) for limit in self.limits())
        for b, limit, width, rescue in variants:
            extra = [1.0] * (3 if self.ranked else 1) if b == 1 and self.grid is not None else []
            pos = int(rescue or ((limit, width) in m.kv_plans and b == 1))
            buf = torch.tensor([(i, pos, 1, 1.0, 0.95, 64.0, *extra) for i in range(b)], device=self.dev)
            for _ in range(3):
                reference = self.step(buf, limit, width, rescue).clone()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                out = self.step(buf, limit, width, rescue)
            graph.replay()
            if not torch.equal(reference, out):
                graph.reset()
                raise RuntimeError(f"eager/graph divergence for {b}/{limit}/{width}")
            self.graphs[b, limit, width, rescue] = graph, buf, out
        torch.cuda.synchronize()

    def __call__(self, command):
        kind, *args = command
        m = self.model
        if kind in ("bind", "forget"):
            if self.vision is not None:
                self.vision.forget(args[0])
            if kind == "bind":
                m.kv.bind(*args)
            return None
        if kind == "prefill":
            slot, off, tokens, last, keep, sampling, seed, count, media = args
            vision = None
            timed = media is not None and len(media) == 4
            if timed:
                begin, finish = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                begin.record()
                vision = self.vision.chunk(slot, media)
                finish.record()
            elif media is not None:
                idx, raw = media
                vision = (
                    torch.tensor(idx, device=self.dev),
                    torch.frombuffer(bytearray(raw), dtype=BF).view(-1, H).to(self.dev),
                )

            def ints(v):
                return torch.tensor(v, device=self.dev, dtype=torch.int32)

            if self.lanes > 1 and len(tokens) >= 1536:
                out = m.prefill_overlap(ints(tokens), slot, off, int(last), vision, keep, self.lanes)
            else:
                dense = (None, None)
                if m.varlen is not None and len(tokens) >= 64:
                    dense = spans(m.kv, slot, off, len(tokens), self.dev)
                out = m.forward(
                    ints(tokens), ints([off]), int(last), ints([slot]), off + len(tokens), vision, keep, dense
                )
            token = None
            if last:
                offset = off + len(tokens) - 1
                gen = None if seed is None else torch.Generator(device=self.dev).manual_seed(seed)
                if self.seeds is not None:
                    self.seeds[slot].fill_(seed)
                    row = torch.rand(1, generator=gen, device=self.dev)
                else:
                    row = self.draws[slot, offset : offset + count + BLOCK]
                    row.uniform_(generator=gen)
                settings = torch.cat((torch.tensor([sampling], device=self.dev), row[:1, None]), 1)
                token = m.sample(out, settings).item()
            else:
                torch.cuda.current_stream().synchronize()
            return (token, begin.elapsed_time(finish)) if timed else token
        if kind == "decode":
            return self.decode(*args).tolist()
        raise RuntimeError("unknown worker command")

    def close(self):
        torch.cuda.synchronize()
        for graph, _, _ in self.graphs.values():
            graph.reset()
        self.graphs.clear()
        if hasattr(self.model.linear, "close"):
            self.model.linear.close()
        if self.model.ipc is not None:
            self.model.ipc.destroy()


def worker(rank, args, init, pipe):
    torch.cuda.set_device(rank)
    if torch.cuda.get_device_capability() != (8, 9) or torch.cuda.mem_get_info()[0] < 40 * (1 << 30):
        raise RuntimeError("need an idle SM89 device on every rank")
    dist.init_process_group(
        "nccl", init_method=init, rank=rank, world_size=TP, device_id=torch.device("cuda", rank)
    )
    runner = None
    try:
        with torch.cuda.stream(torch.cuda.Stream()), torch.inference_mode():
            check_gpu(args.library)
            model = Muse(args, rank)
            runner = Runner(model, args.eager, args)
            if args.comm == "ipc":
                model.ipc_sizes = ((4, 12) if runner.long_decode else ()) + (8, 16, 32, 64, 128, 256, 512)
                with torch.inference_mode(False):
                    model.ipc = start_ipc(args.ipc_cache, model.ipc_sizes, model.device)
            if args.attention == "auto":
                model.varlen = torch.ops._vllm_fa2_C.varlen_fwd.default
                if len(model.varlen._schema.arguments) != 22:
                    raise RuntimeError("unexpected varlen FA2 ABI")
                check_dense(model, model.device)
            if args.vision == "cuda":
                # Do not let peers enter validation if the only tower failed to load.
                loaded = torch.zeros(1, device=model.device, dtype=torch.int32)
                try:
                    runner.vision = DeviceVision(args.model, rank, model.device)
                    loaded.fill_(1)
                finally:
                    dist.all_reduce(loaded, op=dist.ReduceOp.MIN)
                if not loaded.item():
                    raise RuntimeError("distributed vision initialization failed")
            if args.tune_linear:
                from linear import Linear

                model.linear = Linear(model)
                for rows in WIDTHS if runner.long_decode else (BLOCK,):
                    for field in ("qkv", "o", "gu", "down"):
                        model.linear.tune([getattr(w, field) for w in model.m.layers[:6]], rows)
            validate(model, args.oracle)
            if model.tree or model.rescue:
                check_tree(model)
            runner.select_prefill()
            if runner.tune_kv:
                tune_history(model, runner.limits(), WIDTHS if runner.long_decode else (8, BLOCK))
            runner.warm([s for s in (1, 2, 4, 8, 16) if s <= args.slots])
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            pipe.send(("ready", torch.cuda.mem_get_info()[0]))
            while (cmd := pipe.recv()) is not None:
                value = runner(cmd)
                if rank == 0:
                    pipe.send(value)
    finally:
        if runner is not None:
            runner.close()
        pipe.close()
        dist.destroy_process_group()


def check_tree(m):
    """Compare each leaf against a separate causal replay with its own suffix."""
    from pages import Address, PAGE

    device = m.device
    gen = torch.Generator(device=device).manual_seed(511)

    def normal(*dims):
        return torch.randn(*dims, dtype=BF, device=device, generator=gen)

    edges = [0, 2, 0, 4, 1, 3, 6, 1] if m.ranked else [0, 6, 0, 2] if m.rescue else [0, 1, 2, 3]
    parents = torch.tensor(edges, device=device, dtype=torch.int32)
    size = 8 + len(edges)
    q = normal(1, size, 8, 128) * 3.87
    k, v = normal(1, size, 1, 128), normal(1, size, 1, 128)
    table = torch.randperm(18, device=device, dtype=torch.int32, generator=gen)[None]
    base = normal(2, 18, PAGE, 1, 128)
    for offset in (1, 255, 3069):
        loc = torch.arange(offset, offset + size, device=device)
        rows = table[0].index_select(0, loc // PAGE).long() * PAGE + loc % PAGE

        def addr(n):
            return Address(rows[:n], torch.tensor([offset + n], device=device, dtype=torch.int32), table)

        for local, plan in ((True, 0), (False, 0), (False, 64), (False, 128)):
            got = m.attend(q, k, v, base.clone(), addr(size), local, True, plan, parents).float()
            ref = m.attend(q[:, :8], k[:, :8], v[:, :8], base.clone(), addr(8), local, True)
            torch.testing.assert_close(got[:8], ref.float(), rtol=0.025, atol=0.006)
            for i, edge in enumerate(edges):
                seq = [*range(edge + 1), 8 + i]
                ref = m.attend(q[:, seq], k[:, seq], v[:, seq], base.clone(), addr(edge + 2), local, True)
                torch.testing.assert_close(got[8 + i], ref[-1].float(), rtol=0.025, atol=0.006)
    print("tree: paged, local, folded and leaf replays passed", len(edges), m.rank, flush=True)


def validate(model, oracle):
    """Reject unsupported paged attention or incorrect graph inputs before listening."""
    import json

    info = json.loads(Path(oracle).read_text(encoding="utf8"))
    ids = info["ids"]
    if not 1 <= len(ids) <= 24:
        raise ValueError("invalid oracle")
    t = torch.zeros(1, dtype=torch.int32, device=model.device)
    x = t.new_tensor(ids)
    model.kv.bind(0, [1])
    scores, picks = model.forward(x, t, 1, limit=len(ids))
    if int(picks[0, 0]) != info["top"] or not scores.isfinite().all():
        raise RuntimeError("CPU oracle mismatch")
    anchor = picks[0, :1].contiguous()
    _, inc = model.forward(anchor, t + len(ids), 1, limit=len(ids) + 1)
    _, full = model.forward(torch.cat((x, anchor)), t, 1)
    if inc[0, 0] != full[0, 0]:
        raise RuntimeError("paged KV continuation mismatch")
    if model.kv.slots > 1:
        model.kv.bind(1, [0])
        model.forward(x.flip(0), t, 1, t + 1)
        slots = t.new_tensor([1, 0])
        anchors = torch.cat((t + 50, anchor))
        settings = torch.tensor([[0.0, 0.95, 64.0]] * 2, device=model.device)
        result = model.step(anchors, t.expand(2) + len(ids), slots, 8192, settings)
        if result[1, 1] != inc[0, 0]:
            raise RuntimeError("batched greedy correction mismatch")


@contextmanager
def workers(args):
    ctx = torch.multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory() as temp:
        group, pipes = [], []
        scheduler = None
        try:
            for rank in range(TP):
                parent, child = ctx.Pipe()
                p = ctx.Process(target=worker, args=(rank, args, (Path(temp) / "init").as_uri(), child))
                p.start()
                child.close()
                group.append(p)
                pipes.append(parent)

            def receive(pipe, timeout):
                if not pipe.poll(timeout):
                    raise TimeoutError("TP worker timed out")
                return pipe.recv()

            for rank, pipe in enumerate(pipes):
                state, free = receive(pipe, 480)
                if state != "ready":
                    raise RuntimeError("unexpected worker response")
                print("rank", rank, "free bytes after warmup", free, flush=True)

            def dispatch(cmd):
                peers = cmd
                if cmd[0] == "prefill" and cmd[-1] is not None and len(cmd[-1]) == 4:
                    peers = (*cmd[:-1], (*cmd[-1][:3], None))
                for i, pipe in enumerate(pipes):
                    pipe.send(cmd if i == 0 else peers)
                return receive(pipes[0], 120)

            scheduler = Scheduler(args, dispatch)
            scheduler.thread.start()
            yield scheduler
        finally:
            if scheduler:
                scheduler.closed.set()
                scheduler.thread.join(timeout=10)
            for pipe in pipes:
                try:
                    pipe.send(None)
                except OSError:
                    pass
                pipe.close()
            for p in group:
                p.join(timeout=10)
                if p.is_alive():
                    p.terminate()
                    p.join(timeout=5)
