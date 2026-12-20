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
