"""First-GPU-run checks at real dimensions, before recording performance."""

from types import SimpleNamespace
import torch

from check import Reference
from model import rope_table
from native import Kernels
from weights import H, V, BF


def check_gpu(library):
    op = Kernels(library)
    gen = torch.Generator().manual_seed(7359)

    def normal(*shape):
        return torch.randn(*shape, generator=gen)

    def near(x, y, tol=0.009):
        actual = x.float().cpu()
        torch.testing.assert_close(actual, y.float(), atol=2.0e-5, rtol=tol)

    for n in (1, 16, 257):
        fused = normal(n, 2304).to(BF)
        for table in (None, rope_table(n, "cpu")):
            expect = Reference.qkv(fused, table)
            actual = op.qkv(fused.cuda(), table.cuda() if table is not None else None)
            for x, y in zip(actual, expect):
                near(x, y)
            if n > 1:
                one = op.qkv(fused[-1:].cuda(), table[-1:].cuda() if table is not None else None)
                for x, y in zip(one, actual):
                    assert torch.equal(x, y[:, -1:])
        attn = normal(n, 1024).to(BF)
        near(op.gate(fused.cuda(), attn.cuda()), Reference.gate(fused, attn))
        gu = normal(n, 9984).to(BF)
        near(op.gate(gu.cuda()), Reference.gate(gu))
        x, delta = normal(n, H), normal(n, H).to(BF)
        post, nxt = normal(H), normal(H)
        g = x.cuda()
        near(op.residual(g, delta.cuda(), post.cuda(), nxt.cuda()), Reference.residual(x, delta, post, nxt))
        near(g, x, 1.0e-4)
        scores = normal(n, 64)
        near(op.cap(scores.cuda()), Reference.cap(scores), 1.0e-5)
    # At a synthetic zero hidden projection every edge has zero coupling.
    # The existing Basalt path must then follow the raw best candidates.
    zeros = torch.zeros(V, 256, device="cuda", dtype=BF)
    book = SimpleNamespace(pred=zeros, succ=zeros)
    logits = normal(15, V)
    ids = torch.arange(15) * 51 + 1
    logits[torch.arange(15), ids] = 30.0
    anchor = torch.tensor([7], device="cuda", dtype=torch.int32)
    chosen = op.select(logits.cuda(), torch.zeros(15, 256, device="cuda"), book, anchor)
    assert torch.equal(chosen.cpu(), ids.int())
    for batch in (1, 2):
        scores, cand = logits.cuda().topk(16)
        out = op.shortlist(
            scores.repeat(batch, 1),
            cand.int().repeat(batch, 1),
            torch.zeros(batch * 15, 256, device="cuda"),
            book,
            anchor.repeat(batch),
        )
        assert torch.equal(out, chosen.expand(batch, -1))
    # Verify measured draw probabilities with a zero-coupling selector.
    for batch, n in ((1, 15), (2, 7)):
        nrow = batch * n
        cand = torch.arange(16, device="cuda", dtype=torch.int32).expand(nrow, -1).contiguous()
        scores = normal(nrow, 16).cuda()
        cond = (
            torch.arange(batch, device="cuda", dtype=torch.int64) + 13,
            torch.arange(batch, device="cuda", dtype=torch.int32) + 1024,
            torch.ones(batch, device="cuda"),
        )
        chosen, qids, q, random = op.shortlist(
            scores, cand, torch.zeros(nrow, 256, device="cuda"), book, anchor.repeat(batch), cond
        )
        torch.testing.assert_close(q.view(nrow, 16), scores.softmax(-1), rtol=1e-4, atol=1e-6)
        assert qids.view(nrow, 16).equal(cand) and chosen.min() >= 0 and chosen.max() < 16
        assert ((random >= 0) & (random < 1)).all()
        assert op.shortlist(
            scores, cand, torch.zeros(nrow, 256, device="cuda"), book, anchor.repeat(batch), cond
        )[0].equal(chosen)
    print("SM89 parity passed on rank", torch.cuda.current_device(), flush=True)


def check_dense(m, device):
    """Compare attention after a page boundary and after dropping a local prefix."""
    from fast import spans
    from pages import Cache
    from model import Muse

    gen = torch.Generator().manual_seed(713)
    n = 67
    kv = Cache(8192, 1, 8704, 4096, False, "meta")
    kv.linear = [2]
    kv.seq = torch.arange(kv.ring, dtype=torch.int32, device=device)
    kv.offset = torch.arange(kv.chunk, dtype=torch.int32, device=device)
    kv.table = torch.arange(2, 2 + kv.table.size(1), dtype=torch.int32, device=device)[None, :]

    def rand(*shape):
        return torch.randn(*shape, generator=gen).to(device=device, dtype=BF)

    # Verify the previous prefix, the newly populated cache and the current attention.
    for off in (0, 2357):
        slots = torch.zeros(1, dtype=torch.int32, device=device)
        _, full, local = kv.address(slots, slots + off, n, off + n)
        dense = spans(kv, 0, off, n, device)
        for is_local, addr in ((False, full), (True, local)):
            q = rand(1, n, 8, 128)
            k, v = rand(1, n, 1, 128), rand(1, n, 1, 128)
            cache = rand(2, kv.ring + 4, 256, 1, 128)
            copy = cache.clone()
            ref = Muse.attend(m, q, k, v, cache, addr, is_local, True)
            got = dense[int(is_local)].run(m.varlen, q, k, v, copy, is_local)
            assert torch.equal(cache, copy)
            torch.testing.assert_close(got.float(), ref.float(), atol=0.004, rtol=0.025)
    assert spans(kv, 0, kv.ring * 256 - 8, n, device)[1] is None
    kv.linear = [None]
    assert spans(kv, 0, 0, n, device)[0] is None
    print("dense vs paged: initial, cached, masked, wrapped and fragmented paths OK", device, flush=True)
