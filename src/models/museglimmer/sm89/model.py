"""Experimental Muse BF16 tensor parallel backend with batched speculative verification."""
import math

import torch
import torch.distributed as dist
import torch.nn.functional as F

from pages import Cache, WINDOW, pages
from native import Kernels, attention_op
from weights import H, D, TP, BLOCK, TAPS, MASK, BF, load


def rope_table(n, device):
    phase = torch.outer(torch.arange(n, device=device, dtype=torch.float32),
                        500000. ** (-torch.arange(0, D, 2, device=device).float() / D))
    return torch.cat((phase.cos(), phase.sin()), -1)


def rotate(x, cs):
    left, right = x.float().chunk(2, -1)
    cos, sin = cs[:,None].chunk(2, -1)
    return torch.cat((left*cos - right*sin, right*cos + left*sin), -1).to(BF)


def norm(x, w=None):
    return F.rms_norm(x.float(), (x.size(-1),), w, eps=1e-5).to(BF)


def grouped(x, coeff, base):
    # One block per active stream. Never convolve across requests.
    c = base + coeff.repeat_interleave(16, -1)
    shifted = F.pad(x.view(-1,BLOCK,x.size(-1))[:,:-1], (0,0,1,0)).view_as(x)
    return c[:,0] * x + c[:,1] * shifted


def preconv(x, params):
    delta = F.linear(x, params[0]).view(len(x), 2, 2, H//16)
    return grouped(x, delta[:,0], params[1][0]), delta[:,1]


def reduce_sum(x):
    dist.all_reduce(x)
    return x


def gather_head(shard):
    n, cols = shard.shape
    gathered = shard.new_empty((TP*n, cols))
    dist.all_gather_single(gathered, shard.contiguous())
    return gathered.view(TP,n,cols).transpose(0,1).reshape(n,TP*cols)


def top_candidates(shard, rank, k=64):
    # Exchange only k values and ids per position. Ids fit exactly in float32.
    values, ids = shard.float().topk(k)
    local = torch.stack((values, (ids + rank*shard.size(1)).float()), -1)
    merged = gather_head(local.flatten(1)).view(len(values), -1, 2)
    best, idx = merged[:,:,0].topk(k)
    return best, merged[:,:,1].gather(1, idx).int()


def choose(scores, ids, greedy, settings=None):
    if greedy:
        return ids[:,0].contiguous()
    # Muse generation_config: T=1, top_k=64, top_p=.95. Keep the crossing token.
    if settings is None:
        p = .95
    else:
        temp, p, k = settings[:,:3].split(1, dim=1)
        mask = torch.arange(scores.size(1), device=scores.device) >= k
        scores = (scores / temp.clamp_min(1e-5)).masked_fill(mask, -torch.inf)
    probs = scores.softmax(-1)
    probs = probs.masked_fill((probs.cumsum(-1) - probs) >= p, 0.)
    if settings is not None and settings.size(1) == 4:
        cdf = probs.cumsum(-1)
        idx = (cdf <= cdf[:,-1:] * settings[:,3:]).sum(-1, keepdim=True).clamp_max(probs.size(1)-1)
    else:
        idx = (probs / torch.empty_like(probs).exponential_()).argmax(-1, keepdim=True)
    if settings is not None:
        idx = torch.where(temp == 0, 0, idx)
    return ids.gather(1, idx).flatten()


def accepted_window(proposal, target):
    # Row i predicts proposal[i+1]. Include the first correction, or the bonus after a full match.
    matches = (proposal[...,1:] == target[...,:-1]).int()
    count = 1 + matches.cumprod(-1).sum(-1, keepdim=True)
    return torch.cat((count.int(), target), -1)


class Muse:
    def __init__(self, args, rank):
        self.device = torch.device("cuda", rank)
        self.rank = rank
        self.greedy = args.greedy
        self.native = Kernels(args.library)
        self.fa = attention_op()
        self.m = load(args.model, rank, self.device)
        self.d = load(args.draft, rank, self.device, True) if args.draft else None
        self.setup(args)

    def setup(self, args):
        self.capacity = args.context + BLOCK
        slots = getattr(args, "slots", 1)
        budget = getattr(args, "budget", self.capacity)
        self.kv = Cache(args.context, slots, budget, max(BLOCK,args.chunk), bool(self.d), self.device)
        self.rope = rope_table(self.capacity, self.device)
        self.single = torch.zeros(1, device=self.device, dtype=torch.int32)
        if slots == 1:
            self.kv.bind(0, list(range(pages(self.capacity))))
        if self.d:
            self.mask = torch.full((BLOCK-1,), MASK, dtype=torch.int32, device=self.device)

    def attend(self, q, k, v, cache, addr, window, causal):
        # The wheel can read a paged cache but may be compiled without append.
        # Hide stale rejected rows past the logical end, including after wrap.
        b = len(addr.lengths)
        for dst, src in zip(cache.unbind(0), (k,v)):
            dst.flatten(0,1).index_copy_(0, addr.rows, src.flatten(0,1))
        q = q.view(b,-1,*q.shape[-2:])
        out = self.fa(q, cache[0], cache[1], None, None, addr.lengths, None, None,
                      None, None, addr.table, None, None, 1/math.sqrt(D), causal,
                      WINDOW-1 if window else -1, 0 if causal else -1, 0., False, 0)[0]
        return out.reshape(b*q.shape[1], -1)

    def commit_draft(self, taps, loc, cs):
        d = self.d
        x = norm(F.linear(torch.cat(taps, -1), d.fc), d.hidden)
        for i, w in enumerate(d.layers):
            k, v = F.linear(x, w.kv).view(len(x), 2, 2, D).unbind(1)
            cache = self.kv.draft[i]
            cache[0].flatten(0,1).index_copy_(0, loc, rotate(norm(k, w.kn), cs))
            cache[1].flatten(0,1).index_copy_(0, loc, v)

    def forward(self, tokens, pos, head, slots=None, limit=None, vision=None, keep=None):
        m, op = self.m, self.native
        slots = self.single if slots is None else slots
        loc, full_addr, local_addr = self.kv.address(slots, pos, tokens.numel()//len(pos), limit or self.capacity)
        cs = self.rope.index_select(0, loc)
        x = F.rms_norm(F.embedding(tokens.flatten(), m.emb).float(), (H,), eps=1e-5)
        if vision is not None:
            x.index_copy_(0, vision[0], vision[1].float())
        keep = len(x) if keep is None else keep
        act = norm(x, m.layers[0].pre)
        taps = []
        for i, w in enumerate(m.layers):
            local = i % 4 != 3
            fused = F.linear(act, w.qkv)
            q,k,v = op.qkv(fused, cs if local else None)
            cache = self.kv.local[i-i//4] if local else self.kv.full[i//4]
            att = self.attend(q, k, v, cache, local_addr if local else full_addr, local, True)
            update = reduce_sum(F.linear(op.gate(fused, att), w.o))
            act = op.residual(x, update, w.post, w.mid)
            update = reduce_sum(F.linear(op.gate(F.linear(act, w.gu)), w.down))
            nxt = m.layers[i+1].pre if i+1 < len(m.layers) else m.norm
            act = op.residual(x, update, w.end, nxt)
            if self.d and keep and i in TAPS:
                taps.append(x[-keep:].to(BF))
        if self.d and keep:
            self.commit_draft(taps, local_addr.rows[-keep:], cs[-keep:])
        if not head:
            return None
        raw = F.linear(act[-head:], m.head)
        scores, ids = top_candidates(raw, self.rank)
        return self.native.cap(scores), ids

    def sample(self, candidates, settings=None):
        result = choose(*candidates, self.greedy, settings)
        dist.broadcast(result, src=0)
        return result

    def propose(self, anchor, pos, slots=None, limit=None):
        d = self.d
        slots = self.single if slots is None else slots
        b = len(pos)
        tokens = torch.cat((anchor[:,None], self.mask.expand(b,-1)), 1)
        x = F.embedding(tokens.flatten(), self.m.emb)
        loc, _, addr = self.kv.address(slots, pos, BLOCK, limit or self.capacity)
        cs = self.rope.index_select(0, loc)
        for i, w in enumerate(d.layers):
            a, post = preconv(norm(x, w.pre), w.attention_conv)
            q,k,v = F.linear(a, w.qkv).view(-1,12,D).split((8,2,2), 1)
            q = rotate(norm(q, w.qn), cs)
            k = rotate(norm(k, w.kn), cs)
            att = self.attend(q[None], k[None], v.contiguous()[None], self.kv.draft[i], addr, True, False)
            y = reduce_sum(F.linear(att, w.o))
            x = x + grouped(y, post, w.attention_conv[1][1])
            ff, post = preconv(norm(x, w.post), w.mlp_conv)
            y = reduce_sum(F.linear(self.native.gate(F.linear(ff, w.gu)), w.down))
            x = x + grouped(y, post, w.mlp_conv[1][1])
        hidden = norm(x.view(b,BLOCK,H)[:,1:].reshape(-1,H), d.norm)
        # The global top 16 must be among the 16 winners of each shard.
        scores, ids = top_candidates(F.linear(hidden, self.m.head), self.rank, 16)
        sel = F.linear(hidden, d.sel).float()
        guesses = self.native.shortlist(scores, ids, sel, d, anchor)
        return torch.cat((anchor[:,None], guesses), 1).flatten()

    def step(self, anchor, pos, slots=None, limit=None, settings=None, draws=None):
        b = len(pos)
        proposal = self.propose(anchor, pos, slots, limit) if self.d else anchor
        if settings is not None:
            settings = settings.repeat_interleave(len(proposal)//b, dim=0)
        if draws is not None:
            cols = pos[:,None] + self.kv.offset[:len(proposal)//b]
            uniform = draws[slots[:,None],cols].reshape(-1,1)
            settings = torch.cat((settings,uniform),1)
        target = self.sample(self.forward(proposal, pos, len(proposal), slots, limit), settings)
        result = accepted_window(proposal.view(b,-1), target.view(b,-1))
        return result.flatten() if slots is None else result
