"""TP4 execution for the isolated Muse server. One control pipe per rank."""

import tempfile
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.distributed as dist

from model import Muse
from parity import check_gpu
from scheduler import Scheduler
from weights import BF, H, TP


class Runner:
    def __init__(self, model, eager):
        self.model = model
        self.dev = model.device
        self.eager = eager
        self.graphs = {}
        # Counter = absolute prediction position. Rejected drafts cannot advance another stream's RNG.
        self.draws = torch.zeros((model.kv.slots, model.capacity), dtype=torch.float32, device=self.dev)

    def decode(self, rows):
        b = len(rows)
        limit = 8192 if max(r[1] for r in rows) < 8192 else self.model.capacity
        data = torch.tensor([(s, p, a, *opts) for s, p, a, opts in rows], dtype=torch.float32, device=self.dev)

        def step(buf):
            slot, pos, anchor = buf[:, :3].int().T.contiguous()
            return self.model.step(anchor, pos, slot, limit, buf[:, 3:], self.draws)

        # Keep graph storage bounded. Don't capture on live KV: capture/replay also writes cache.
        if self.eager or (b, limit) not in self.graphs:
            return step(data)
        graph, buf, out = self.graphs[b, limit]
        buf.copy_(data)
        graph.replay()
        return out

    def warm(self, sizes):
        m = self.model
        for i in range(max(sizes)):
            m.kv.bind(i, [i])
        if self.eager:
            return
        # Graphs use dynamic slot IDs, settings, actual lengths and block tables.
        for b in sizes:
            limit = 8192
            buf = torch.tensor([(i, 0, 1, 1.0, 0.95, 64.0) for i in range(b)], device=self.dev)

            def step():
                slot, pos, anchor = buf[:, :3].int().T.contiguous()
                return m.step(anchor, pos, slot, limit, buf[:, 3:], self.draws)

            for _ in range(3):
                step()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                out = step()
            self.graphs[b, limit] = graph, buf, out
        torch.cuda.synchronize()

    def __call__(self, command):
        kind, *args = command
        m = self.model
        if kind == "bind":
            m.kv.bind(*args)
            return None
        if kind == "prefill":
            slot, off, tokens, last, keep, sampling, seed, count, media = args
            vision = None
            if media is not None:
                idx, raw = media
                vision = (
                    torch.tensor(idx, device=self.dev),
                    torch.frombuffer(bytearray(raw), dtype=BF).view(-1, H).to(self.dev),
                )

            def ints(v):
                return torch.tensor(v, device=self.dev, dtype=torch.int32)

            out = m.forward(ints(tokens), ints([off]), int(last), ints([slot]), off + len(tokens), vision, keep)
            if last:
                offset = off + len(tokens) - 1
                gen = None if seed is None else torch.Generator(device=self.dev).manual_seed(seed)
                row = self.draws[slot, offset : offset + count + 16]
                row.uniform_(generator=gen)
                settings = torch.cat((torch.tensor([sampling], device=self.dev), row[:1, None]), 1)
                return m.sample(out, settings).item()
            torch.cuda.current_stream().synchronize()
            return None
        if kind == "decode":
            return self.decode(*args).tolist()
        raise RuntimeError("unknown worker command")

    def close(self):
        torch.cuda.synchronize()
        for graph, _, _ in self.graphs.values():
            graph.reset()
        self.graphs.clear()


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
            runner = Runner(model, args.eager)
            validate(model, args.oracle)
            runner.warm([s for s in (1, 2, 4) if s <= args.slots])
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
                for pipe in pipes:
                    pipe.send(cmd)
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
