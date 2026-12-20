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
    def near(x, y, tol=.009):
        actual = x.float().cpu()
        torch.testing.assert_close(actual, y.float(), atol=2.e-5, rtol=tol)
    for n in (1, 16, 257):
        fused = normal(n,2304).to(BF)
        for table in (None, rope_table(n,"cpu")):
            expect = Reference.qkv(fused,table)
            actual = op.qkv(fused.cuda(),table.cuda() if table is not None else None)
            for x,y in zip(actual,expect):
                near(x,y)
            if n > 1:
                one = op.qkv(fused[-1:].cuda(),table[-1:].cuda() if table is not None else None)
                for x,y in zip(one,actual):
                    assert torch.equal(x,y[:,-1:])
        attn = normal(n,1024).to(BF)
        near(op.gate(fused.cuda(),attn.cuda()), Reference.gate(fused,attn))
        gu = normal(n,9984).to(BF)
        near(op.gate(gu.cuda()),Reference.gate(gu))
        x, delta = normal(n,H), normal(n,H).to(BF)
        post, nxt = normal(H),normal(H)
        g = x.cuda()
        near(op.residual(g,delta.cuda(),post.cuda(),nxt.cuda()),Reference.residual(x,delta,post,nxt))
        near(g,x,1.e-4)
        scores = normal(n,64)
        near(op.cap(scores.cuda()),Reference.cap(scores),1.e-5)
    # At a synthetic zero hidden projection every edge has zero coupling.
    # The existing Basalt path must then follow the raw best candidates.
    zeros = torch.zeros(V,256,device="cuda",dtype=BF)
    book = SimpleNamespace(pred=zeros,succ=zeros)
    logits = normal(15,V)
    ids = torch.arange(15)*51+1
    logits[torch.arange(15),ids] = 30.
    anchor = torch.tensor([7], device="cuda", dtype=torch.int32)
    chosen = op.select(logits.cuda(), torch.zeros(15,256,device="cuda"), book, anchor)
    assert torch.equal(chosen.cpu(),ids.int())
    for batch in (1,2):
        scores, cand = logits.cuda().topk(16)
        out = op.shortlist(scores.repeat(batch,1), cand.int().repeat(batch,1),
                           torch.zeros(batch*15,256,device="cuda"), book, anchor.repeat(batch))
        assert torch.equal(out, chosen.expand(batch,-1))
    print("SM89 parity passed on rank",torch.cuda.current_device(),flush=True)
