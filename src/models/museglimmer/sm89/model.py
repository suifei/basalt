"""Experimental Muse BF16 tensor parallel backend for the single-stream benchmark."""
import math

import torch
import torch.distributed as dist
import torch.nn.functional as F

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
    # One full block. Neither convolution reads a previous block.
    c = base + coeff.repeat_interleave(16, -1)
    shifted = F.pad(x[:-1], (0,0,1,0))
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


def top_candidates(shard, rank):
    # Only exchange 64 values and 64 ids per position on the target. Ids fit exactly in float32.
    values, ids = shard.float().topk(64)
    local = torch.stack((values, (ids + rank*shard.size(1)).float()), -1)
    merged = gather_head(local.flatten(1)).view(len(values), -1, 2)
    best, idx = merged[:,:,0].topk(64)
    return best, merged[:,:,1].gather(1, idx).int()


def choose(scores, ids, greedy):
    if greedy:
        return ids[:,0].contiguous()
    # Muse generation_config: T=1, top_k=64, top_p=.95. Keep the crossing token.
    probs = scores.softmax(-1)
    probs = probs.masked_fill((probs.cumsum(-1) - probs) >= 0.95, 0.)
    idx = (probs / torch.empty_like(probs).exponential_()).argmax(-1, keepdim=True)
    return ids.gather(1, idx).flatten()


def accepted_window(proposal, target):
    # Row i predicts proposal[i+1]. Include the first correction, or the bonus after a full match.
    matches = (proposal[1:] == target[:-1]).int()
    count = 1 + matches.cumprod(0).sum()
    return torch.cat((count.to(torch.int32).view(1), target))


class Muse:
    def __init__(self, args, rank):
        self.device = torch.device("cuda", rank)
        self.rank = rank
        self.greedy = args.greedy
        self.native = Kernels(args.library)
        self.fa = attention_op()
        self.m = load(args.model, rank, self.device)
        self.d = load(args.draft, rank, self.device, True) if args.draft else None
        self.capacity = args.context + BLOCK
        self.rope = rope_table(self.capacity, self.device)
        self.range = torch.arange(self.capacity, device=self.device, dtype=torch.long)
        self.kv = self.cache(52,1)
        if self.d:
            self.dk = self.cache(5,2)
            self.mask = torch.full((BLOCK-1,), MASK, dtype=torch.int32, device=self.device)

    def cache(self, layers, heads):
        return torch.empty((layers,2,1,self.capacity,heads,D), dtype=BF, device=self.device)

    def positions(self, pos, n):
        loc = self.range[:n] + pos
        return loc, self.rope.index_select(0, loc)

    def attend(self, q, k, v, cache, loc, end, window, causal):
        # The wheel can read a KV cache but may be compiled without append.
        # Scatter only the current window and hide stale rejected rows past end.
        cache[0].index_copy_(1, loc, k)
        cache[1].index_copy_(1, loc, v)
        out = self.fa(q, cache[0], cache[1], None, None, end, None, None, None,
                      None, None, None, None, 1/math.sqrt(D), causal,
                      2047 if window else -1, 0 if causal else -1, 0., False, 0)[0]
        return out.reshape(q.shape[1], -1)

    def commit_draft(self, taps, loc, cs):
        d = self.d
        x = norm(F.linear(torch.cat(taps, -1), d.fc), d.hidden)
        for i, w in enumerate(d.layers):
            k, v = F.linear(x, w.kv).view(len(x), 2, 2, D).unbind(1)
            self.dk[i,0,0].index_copy_(0, loc, rotate(norm(k, w.kn), cs))
            self.dk[i,1,0].index_copy_(0, loc, v)

    def forward(self, tokens, pos, head):
        m, op = self.m, self.native
        loc, cs = self.positions(pos, len(tokens))
        end = pos + len(tokens)
        x = F.rms_norm(F.embedding(tokens, m.emb).float(), (H,), eps=1e-5)
        act = norm(x, m.layers[0].pre)
        taps = []
        for i, w in enumerate(m.layers):
            local = i % 4 != 3
            fused = F.linear(act, w.qkv)
            q,k,v = op.qkv(fused, cs if local else None)
            att = self.attend(q, k, v, self.kv[i], loc, end, local, True)
            update = reduce_sum(F.linear(op.gate(fused, att), w.o))
            act = op.residual(x, update, w.post, w.mid)
            update = reduce_sum(F.linear(op.gate(F.linear(act, w.gu)), w.down))
            nxt = m.layers[i+1].pre if i+1 < len(m.layers) else m.norm
            act = op.residual(x, update, w.end, nxt)
            if self.d and i in TAPS:
                taps.append(x.to(BF))
        if self.d:
            self.commit_draft(taps, loc, cs)
        if not head:
            return None
        raw = F.linear(act[-head:], m.head)
        scores, ids = top_candidates(raw, self.rank)
        return self.native.cap(scores), ids

    def sample(self, candidates):
        result = choose(*candidates, self.greedy)
        dist.broadcast(result, src=0)
        return result

    def propose(self, anchor, pos):
        d = self.d
        tokens = torch.cat((anchor, self.mask))
        x = F.embedding(tokens, self.m.emb)
        loc, cs = self.positions(pos, BLOCK)
        end = pos + BLOCK
        for i, w in enumerate(d.layers):
            a, post = preconv(norm(x, w.pre), w.attention_conv)
            q,k,v = F.linear(a, w.qkv).view(BLOCK,12,D).split((8,2,2), 1)
            q = rotate(norm(q, w.qn), cs)
            k = rotate(norm(k, w.kn), cs)
            att = self.attend(q[None], k[None], v.contiguous()[None], self.dk[i], loc, end, True, False)
            y = reduce_sum(F.linear(att, w.o))
            x = x + grouped(y, post, w.attention_conv[1][1])
            b, post = preconv(norm(x, w.post), w.mlp_conv)
            y = reduce_sum(F.linear(self.native.gate(F.linear(b, w.gu)), w.down))
            x = x + grouped(y, post, w.mlp_conv[1][1])
        hidden = norm(x[1:], d.norm)
        # Basalt's DFlash 2 walk takes the raw, unsoftcapped head and 256 selector channels.
        logits = gather_head(F.linear(hidden, self.m.head)).float().contiguous()
        sel = F.linear(hidden, d.sel).float()
        guesses = self.native.select(logits, sel, d, anchor)
        return torch.cat((anchor, guesses))

    def step(self, anchor, pos):
        proposal = self.propose(anchor, pos) if self.d else anchor
        target = self.sample(self.forward(proposal, pos, len(proposal)))
        return accepted_window(proposal, target)
