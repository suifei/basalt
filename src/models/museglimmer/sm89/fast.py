"""Small reductions and prefill attention for the SM89 execution path."""

import math

import torch
import torch.distributed as dist

from pages import PAGE, WINDOW
from weights import BF, D, H


def start_ipc(path, sizes, device):
    # Match the stream ownership protocol of the installed PCIe workspace.
    from flashinfer.comm import PcieIpcAllReduceWorkspace

    group = dist.new_group(backend="gloo")
    sizes = sorted(set(sizes))
    ipc = PcieIpcAllReduceWorkspace(
        group=dist.group.WORLD, max_numel=max(sizes) * H, dtype=BF, tune_batches=sizes, tune_cache=str(path)
    )
    try:
        torch.cuda.synchronize(device)
        ipc.rebind_stream()
        ipc.tune([H], dtype=BF, tune_group=group)
        ipc.prepare([(n, H) for n in sizes], dtype=BF)
        torch.cuda.synchronize(device)
        ipc.rebind_stream()
        # All ranks must agree, including on every graph shape, before serving.
        for n in sizes:
            x = torch.full((n, H), float(dist.get_rank() + 1), device=device, dtype=BF)
            y = ipc.all_reduce(x)
            ok = (y == 10).all().int()
            dist.all_reduce(ok, op=dist.ReduceOp.MIN)
            if not ok.item():
                raise RuntimeError(f"PCIe IPC rank sum failed for {n} rows")
        print("IPC tuned and validated", sizes, flush=True)
        return ipc
    except BaseException:
        ipc.destroy()
        raise


def tune_history(m, limits, widths):
    """Compare against paged FA2 before the first request owns any cache pages."""
    import statistics

    from pages import Address, pages
    from weights import BLOCK

    bins = [n for n in limits if n > 131072]
    if not bins:
        return
    device = m.device
    gen = torch.Generator(device=device).manual_seed(5125)
    # Unowned KV is scratch during warmup. Bind deliberately noncontiguous pages.
    cache = m.kv.full[0]
    count = pages(max(bins) + BLOCK)
    cache[:, :count].normal_(generator=gen)
    table = torch.randperm(count, device=device, dtype=torch.int32, generator=gen)[None]
    options = (0, 32, 64, 128)
    for limit in bins:
        start = 280319 if limit == 393216 else limit - 257
        blocks = table[:, : pages(limit + BLOCK)]
        for n in widths:

            def data(heads):
                return torch.randn((1, n, heads, D), device=device, dtype=BF, generator=gen)

            q, k, v = data(8) * 3.87, data(1), data(1)
            # Force a visible causal suffix even for a million random keys.
            k[0, 0, 0].copy_(q[0, 0, 0] * 0.15)
            k[0, -1, 0].copy_(q[0, 0, 1] * 0.15)

            def at(pos):
                logical = torch.arange(pos, pos + n, device=device)
                pages_used = blocks[0].index_select(0, logical // PAGE).long()
                return Address(
                    pages_used * PAGE + logical % PAGE,
                    torch.tensor([pos + n], dtype=torch.int32, device=device),
                    blocks,
                )

            example = at(start)

            def run(plan, addr=example):
                return m.attend(q, k, v, cache, addr, False, True, plan)

            checks = [(addr, run(0, addr)) for addr in (example, at(limit - 1))]
            costs = []
            for plan in options:
                valid = True
                for addr, reference in checks:
                    try:
                        y = run(plan, addr)
                        torch.testing.assert_close(y.float(), reference.float(), rtol=0.025, atol=0.004)
                    except (AssertionError, IndexError):
                        valid = False
                        break
                if not valid:
                    costs.append(float("inf"))
                    continue
                times = []
                for _ in range(5):
                    a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                    a.record()
                    run(plan)
                    b.record()
                    b.synchronize()
                    times.append(a.elapsed_time(b))
                costs.append(statistics.median(times))
            worst = torch.tensor(costs, device=device)
            dist.all_reduce(worst, op=dist.ReduceOp.MAX)
            costs = worst.tolist()
            win = min(range(len(costs)), key=costs.__getitem__)
            if not math.isfinite(costs[0]):
                raise RuntimeError("invalid paged attention reference")
            choice = options[win] if costs[win] < costs[0] * 0.95 else 0
            if choice:
                m.kv_plans[limit, n] = choice
            if m.rank == 0:
                print("KV plan", limit, n, "max-rank ms", costs, "split", choice, flush=True)


class Span:
    """One causal prefill chunk, represented by an exact contiguous KV view."""

    def __init__(self, start, previous, length, device):
        self.start = start
        self.n = length
        self.end = previous + length
        # cu_seqlens are shared by every layer using this logical range.
        self.q = torch.tensor([0, length], dtype=torch.int32, device=device)
        self.k = torch.tensor([0, self.end], dtype=torch.int32, device=device)

    def run(self, op, q, k, v, cache, local):
        kv = cache.flatten(1, 2)[:, self.start : self.start + self.end]
        kv[0, -self.n :].copy_(k[0])
        kv[1, -self.n :].copy_(v[0])
        # Separate the Q and KV cumulative lengths for bottom-right causality.
        out = op(
            q[0],
            kv[0],
            kv[1],
            None,
            self.q,
            self.k,
            None,
            None,
            None,
            None,
            self.n,
            self.end,
            0.0,
            1 / math.sqrt(D),
            False,
            True,
            WINDOW - 1 if local else -1,
            0,
            0.0,
            False,
            0,
            None,
        )[0]
        return out.reshape(self.n, -1)


def spans(kv, slot, off, n, device):
    # Only the visible window needs to be contiguous. A wrapped or fragmented
    # range uses the paged path and retains the same absolute rotary positions.
    first = kv.linear[slot]
    full = None if first is None else Span(first * PAGE, off, n, device)
    width = kv.ring * PAGE
    base = max(0, off - WINDOW + 1) // PAGE * PAGE
    relative = off - base
    origin = base % width
    local = None
    if origin + relative + n <= width:
        local = Span(slot * width + origin, relative, n, device)
    return full, local
