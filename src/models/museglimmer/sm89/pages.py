"""Page ownership and physical addressing for Muse's mixed attention layers."""

from collections import deque
from dataclasses import dataclass

import torch

from weights import BF, BLOCK, D

PAGE = 256
WINDOW = 2048
MAX_CONTEXT = 1 << 20


def pages(tokens):
    return (tokens + PAGE - 1) // PAGE


class Pool:
    """Reserve all global pages up front. A blocked oldest job cannot starve."""

    def __init__(self, slots, tokens):
        self.slots = deque(range(slots))
        self.free = deque(range(pages(tokens)))
        self.used = {}

    def acquire(self, tokens):
        count = pages(tokens + BLOCK)
        if not self.slots or count > len(self.free):
            return None
        slot = self.slots.popleft()
        self.used[slot] = [self.free.popleft() for _ in range(count)]
        return slot, self.used[slot]

    def release(self, slot):
        self.free.extend(self.used.pop(slot))
        self.slots.append(slot)


@dataclass
class Address:
    rows: torch.Tensor
    lengths: torch.Tensor
    table: torch.Tensor


class Cache:
    def __init__(self, context, slots, tokens, chunk, draft, device):
        if not 1 <= context <= MAX_CONTEXT or tokens < context + BLOCK:
            raise ValueError("global page budget cannot hold one full request")
        if not 1 <= slots <= 32 or not BLOCK <= chunk <= 8192:
            raise ValueError("invalid slot or chunk count")
        self.context = context
        self.slots = slots
        self.tokens = tokens
        self.chunk = chunk
        self.linear = [None] * slots
        self.ring = pages(WINDOW + chunk + PAGE)
        self.table = torch.zeros((slots, pages(context + BLOCK)), device=device, dtype=torch.int32)
        self.seq = torch.arange(self.ring, device=device, dtype=torch.int32)
        self.offset = torch.arange(chunk, device=device, dtype=torch.int32)

        def storage(layers, count, heads):
            return torch.empty((layers, 2, count, PAGE, heads, D), device=device, dtype=BF)

        self.full = storage(13, pages(tokens), 1)
        self.local = storage(39, slots * self.ring, 1)
        self.draft = storage(5, slots * self.ring, 2) if draft else None

    def nbytes(self):
        return sum(x.nbytes for x in (self.full, self.local, self.draft) if x is not None)

    def bind(self, slot, frames):
        if len(frames) > self.table.size(1):
            raise ValueError("oversized page reservation")
        self.linear[slot] = frames[0] if all(f == frames[0] + j for j, f in enumerate(frames)) else None
        self.table[slot].zero_()
        self.table[slot, : len(frames)].copy_(self.table.new_tensor(frames))

    def address(self, slots, pos, n, limit):
        # End positions are logical lengths, never the padded allocation.
        # The oldest local page may include up to PAGE-1 extra masked keys.
        if not 1 <= n <= self.chunk:
            raise ValueError("microbatch exceeds local ring")
        logical = pos[:, None] + self.offset[:n]
        first = (pos - WINDOW + 1).clamp_min(0) // PAGE
        local = (slots[:, None] * self.ring + (first[:, None] + self.seq) % self.ring).contiguous()
        relative = logical - first[:, None] * PAGE
        width = min(self.table.size(1), pages(limit + BLOCK))
        full = torch.index_select(self.table[:, :width], 0, slots)

        def address(table, rows, end):
            physical = table.gather(1, (rows // PAGE).long()) * PAGE + rows % PAGE
            return Address(physical.flatten().long(), end, table)

        return (
            logical.flatten().long(),
            address(full, logical, pos + n),
            address(local, relative, pos + n - first * PAGE),
        )
