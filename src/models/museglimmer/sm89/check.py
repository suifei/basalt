"""Offline SM89 checkpoint and CPU reference tests. Does not initialize CUDA."""
import argparse
import json
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F

from weights import H, V, BF, TP, bounds, load
from model import Muse, accepted_window, rotate, rope_table, grouped, choose
from native import attention_op, Kernels


class Reference:
    @staticmethod
    def qkv(fused, cs):
        q, _, k, v = fused.split((1024,1024,128,128), -1)
        def prepare(x, scale=1.):
            x = x.reshape(len(x),-1,128).float()
            x = F.rms_norm(x, (128,), eps=1e-5) * scale
            return (rotate(x, cs) if cs is not None else x.to(BF))[None]
        return prepare(q,3.87), prepare(k), v[None,:,None].contiguous()

    @staticmethod
    def gate(fused, attn=None):
        if attn is None:
            a, b = fused.float().chunk(2,-1)
            return (F.silu(a) * b).to(BF)
        return (fused[:,1024:2048].float().sigmoid() * attn).to(BF)

    @staticmethod
    def residual(x, delta, post, nxt):
        x.add_(F.rms_norm(delta.float(), (H,), post, eps=1e-8))
        return F.rms_norm(x, (H,), nxt, eps=1e-5).to(BF)

    @staticmethod
    def cap(scores):
        return 20 * (scores * (0.19611613513818404 / 20)).tanh()

    @staticmethod
    def fa(q, kc, vc, k, v, pos, *args):
        assert k is None and v is None
        n = q.shape[1]
        p = int(pos[0]) - n
        query = torch.arange(p, p+n)[:,None]
        keys = torch.arange(p+n)[None,:]
        mask = torch.ones((n,p+n), dtype=torch.bool)
        if args[8]:
            mask &= keys <= query
        if args[9] >= 0:
            mask &= keys >= query - args[9]
        def heads(t):
            return t[:,:p+n].transpose(1,2).float().repeat_interleave(q.shape[2]//kc.shape[2],1)
        y = F.scaled_dot_product_attention(q.transpose(1,2).float(), heads(kc), heads(vc), attn_mask=mask)
        return (y.transpose(1,2).to(BF).contiguous(),)


def contracts(args):
    assert [bounds(r,2) for r in range(TP)] == [(0,1),(0,1),(1,2),(1,2)]
    assert [bounds(r,32) for r in range(TP)] == [(0,8),(8,16),(16,24),(24,32)]
    for rank in range(TP):
        for draft in (False,True):
            m = load(args.draft if draft else args.model,rank,"meta",draft)
            assert m.num_tensors == (81 if draft else 627)
            for w in m.layers:
                assert w.qkv.shape == (1536 if draft else 2304,H)
                assert w.gu.shape == (9984,H) and w.down.shape == (H,4992)
                assert w.o.shape == (H,1024)
    a = torch.tensor([10,11,12,13],dtype=torch.int32)
    for b, count in (([4,5,6,7],1),([11,2,13,1],2),([11,12,13,1],4)):
        assert accepted_window(a, a.new_tensor(b)).tolist() == [count]+b
    assert accepted_window(a[:1], a[:1]).tolist() == [1,10]
    t = torch.randn(16,64)
    c = torch.randn(16,2,4)
    base = torch.randn(2,64)
    z = grouped(t,c,base)
    ref = torch.stack([sum((base[j] + c[i,j].repeat_interleave(16))*t[i-j]
                           for j in range(min(i+1,2))) for i in range(16)])
    torch.testing.assert_close(z,ref)
    scores = torch.tensor([[1.,-50.]]).repeat(128,1)
    assert (choose(scores, torch.tensor([[5,7]]).repeat(128,1), False) == 5).all()
    # Some FA2 builds reject append. After a rejection the discarded part must
    # be invisible even if high-valued rows remain in the physical storage.
    m = Muse.__new__(Muse)
    m.fa = Reference.fa
    cache = torch.full((2,1,12,1,128), 999., dtype=BF)
    cache[:, :, :2].zero_()
    for n, causal in ((5, True), (2, False), (1, True)):
        loc = torch.arange(2,2+n)
        q = torch.zeros(1,n,8,128,dtype=BF)
        k = torch.zeros(1,n,1,128,dtype=BF)
        v = torch.full_like(k, 3.)
        end = torch.tensor([2+n],dtype=torch.int32)
        result = m.attend(q,k,v,cache,loc,end,True,causal)
        scores = torch.arange(1,n+1) if causal else torch.full((n,),n)
        expected = (3.*scores/(scores+2)).to(BF)
        torch.testing.assert_close(result, expected[:,None].expand_as(result))
    assert cache[1,0,7,0,0] == 999.
    # A fast mean must never hide one slow decode or an early EOS.
    from bench import summary
    good = dict(prompt=3000, generated=384, prefill_seconds=.59, decode_seconds=2.)
    six = [good] * 6
    assert summary(six)["goals_met"] and not summary(six[:5])["eligible"]
    assert not summary(six[:5]+[dict(good,decode_seconds=2.2)])["goals_met"]
    assert not summary(six[:5]+[dict(good,generated=383)])["eligible"]
    assert not summary([dict(good,prefill_seconds=.61)]*6)["goals_met"]
    lib = Kernels(args.library)
    assert lib.lib.sm89_scratch(15,V)>0
    print("contracts: four ranks, 627+81 BF16 tensors, window boundaries, grouped conv, sampling, C ABI",
          attention_op()._schema, "CUDA initialized", torch.cuda.is_initialized(), flush=True)


def cpu_rank(rank, args, store, ids, outfile):
    torch.set_num_threads(2)
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=TP)
    try:
        with torch.inference_mode():
            model = Muse.__new__(Muse)
            model.device, model.rank, model.greedy = "cpu", rank, True
            model.native, model.fa = Reference(), Reference.fa
            model.capacity = len(ids) + 16
            model.rope = rope_table(model.capacity, "cpu")
            model.range = torch.arange(model.capacity)
            model.kv = model.cache(52,1)
            model.m = load(args.model,rank,"cpu")
            model.d = load(args.draft,rank,"cpu",True)
            model.dk = model.cache(5,2)
            model.mask = torch.full((15,),201818,dtype=torch.int32)
            ids = torch.tensor(ids,dtype=torch.int32)
            t = torch.tensor([0],dtype=torch.int32)
            scores, picks = model.forward(ids,t,1)
            # Exercise every draft layer on CPU. The native selector is validated on GPU.
            model.native.select = lambda x,h,m,a: x.argmax(-1).int()
            proposal = model.propose(picks[0,:1], t+len(ids))
            assert proposal.shape == (16,) and (proposal>=0).all() and (proposal<V).all()
            if rank == 0:
                print("TP4 CPU top5",picks[0,:5].tolist(),scores[0,:5].tolist(),flush=True)
                Path(outfile).write_text(json.dumps([picks[0].tolist(),scores[0].tolist()]),encoding="utf8")
            assert not torch.cuda.is_initialized()
    finally:
        dist.destroy_process_group()


def reference(folder, ids):
    from safetensors import safe_open
    from transformers import MuseGlimmerTextConfig, MuseGlimmerTextModel
    torch.set_num_threads(8)
    cfg = MuseGlimmerTextConfig(**json.loads((folder/"config.json").read_text(encoding="utf8"))["text_config"])
    cfg._attn_implementation = "eager"
    with torch.device("meta"):
        ref = MuseGlimmerTextModel(cfg)
    # Build the tiny RoPE buffers on CPU rather than inheriting meta tensors.
    ref.rotary_emb = type(ref.rotary_emb)(cfg)
    names = json.loads((folder/"model.safetensors.index.json").read_text(encoding="utf8"))["weight_map"]
    prefix = "model.language_model."
    weights = {}
    for fname in sorted(set(names.values())):
        with safe_open(str(folder/fname), framework="pt", device="cpu") as f:
            for name in f.keys():
                if name.startswith(prefix):
                    weights[name[len(prefix):]] = f.get_tensor(name)
                if name == "lm_head.weight":
                    head = f.get_tensor(name)
    ref.load_state_dict(weights, strict=True, assign=True)
    ref.eval()
    with torch.inference_mode():
        last = ref(input_ids=torch.tensor([ids]), use_cache=False).last_hidden_state[0,-1]
        return Reference.cap(F.linear(last,head).float())


def cpu_check(args):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    ids = tok.encode("The capital of France is", add_special_tokens=True)
    if not 1 <= len(ids) <= 24:
        raise ValueError("unexpected probe length")
    with tempfile.TemporaryDirectory() as work:
        dest = Path(work)/"result.json"
        torch.multiprocessing.spawn(cpu_rank, args=(args,(Path(work)/"store").as_uri(),ids,dest),nprocs=4)
        picks, scores = json.loads(dest.read_text(encoding="utf8"))
    logits = reference(Path(args.model),ids)
    top = logits.topk(64).indices.tolist()
    overlap = len(set(top).intersection(picks))
    print("reference top5", top[:5], "TP4", picks[:5], "top64 overlap", overlap,
          "max error on TP4 top64", (logits[picks]-torch.tensor(scores)).abs().max().item(),
          "input", ids, "next token", repr(tok.decode([picks[0]])), flush=True)
    assert torch.isfinite(logits).all() and top[0] == picks[0] and overlap >= 48
    if args.oracle:
        Path(args.oracle).write_text(json.dumps(dict(ids=ids,top=top[0]))+"\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for opt in ("model","draft","library"):
        p.add_argument("--"+opt, required=True)
    p.add_argument("--oracle")
    p.add_argument("--cpu-forward",action="store_true")
    args = p.parse_args()
    contracts(args)
    if args.cpu_forward:
        cpu_check(args)
    assert not torch.cuda.is_initialized()
