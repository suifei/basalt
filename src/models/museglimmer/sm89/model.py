"""Experimental Muse BF16 tensor parallel backend with batched speculative verification."""

import math

import torch
import torch.distributed as dist
import torch.nn.functional as F

from pages import Cache, WINDOW, pages
from native import Kernels, attention_op
from weights import H, D, TP, BLOCK, TAPS, MASK, BF, load


def rope_table(n, device):
    phase = torch.outer(
        torch.arange(n, device=device, dtype=torch.float32),
        500000.0 ** (-torch.arange(0, D, 2, device=device).float() / D),
    )
    return torch.cat((phase.cos(), phase.sin()), -1)


def rotate(x, cs):
    left, right = x.float().chunk(2, -1)
    cos, sin = cs[:, None].chunk(2, -1)
    return torch.cat((left * cos - right * sin, right * cos + left * sin), -1).to(BF)


def norm(x, w=None):
    return F.rms_norm(x.float(), (x.size(-1),), w, eps=1e-5).to(BF)


def grouped(x, coeff, base):
    # One block per active stream. Never convolve across requests.
    c = base + coeff.repeat_interleave(16, -1)
    shifted = F.pad(x.view(-1, BLOCK, x.size(-1))[:, :-1], (0, 0, 1, 0)).view_as(x)
    return c[:, 0] * x + c[:, 1] * shifted


def preconv(x, params):
    delta = F.linear(x, params[0]).view(len(x), 2, 2, H // 16)
    return grouped(x, delta[:, 0], params[1][0]), delta[:, 1]


def reduce_sum(x):
    dist.all_reduce(x)
    return x


def gather_head(shard):
    n, cols = shard.shape
    gathered = shard.new_empty((TP * n, cols))
    dist.all_gather_single(gathered, shard.contiguous())
    return gathered.view(TP, n, cols).transpose(0, 1).reshape(n, TP * cols)


def top_candidates(shard, rank, k=64):
    # Exchange only k values and ids per position. Ids fit exactly in float32.
    values, ids = shard.float().topk(k)
    local = torch.stack((values, (ids + rank * shard.size(1)).float()), -1)
    merged = gather_head(local.flatten(1)).view(len(values), -1, 2)
    best, idx = merged[:, :, 0].topk(k)
    return best, merged[:, :, 1].gather(1, idx).int()


def probabilities(scores, settings):
    # Preserve the model's top-k and top-p, including the crossing token.
    if settings is None:
        p = 0.95
    else:
        temp, p, k = settings[:, :3].split(1, dim=1)
        mask = torch.arange(scores.size(1), device=scores.device) >= k
        scores = (scores / temp.clamp_min(1e-5)).masked_fill(mask, -torch.inf)
    probs = scores.softmax(-1)
    probs = probs.masked_fill((probs.cumsum(-1) - probs) >= p, 0.0)
    if settings is not None:
        probs = torch.where(temp == 0, (torch.arange(scores.size(1), device=scores.device) == 0).float(), probs)
    return probs


def inverse_cdf(weights, uniform):
    cdf = weights.cumsum(-1)
    # First positive interval containing the sample. Do not select padded zeros.
    return (cdf > cdf[..., -1:] * uniform).int().argmax(-1, keepdim=True)


def choose(scores, ids, greedy, settings=None):
    if greedy:
        return ids[:, 0].contiguous()
    probs = probabilities(scores, settings)
    if settings is not None and settings.size(1) == 4:
        idx = inverse_cdf(probs, settings[:, 3:])
    else:
        idx = (probs / torch.empty_like(probs).exponential_()).argmax(-1, keepdim=True)
    return ids.gather(1, idx).flatten()


def verify_draw(proposed, draft_ids, draft_probs, uniforms, ids, p, ratios=None):
    """Accept with min(1, p(x)/q(x)), else draw from the normalized positive residual.

    The last row has no proposal and always draws from the unmodified target.
    No dense vocabulary tensor or host readback is needed.
    """
    b, width, _ = ids.shape
    q = draft_probs
    p = p / p.sum(-1, keepdim=True)
    matches = ids[:, :-1, :, None] == draft_ids[:, :, None, :]
    q_on_p = (matches * q[:, :, None, :]).sum(-1)
    pick = proposed[:, :, None]
    qx = ((draft_ids == pick) * q).sum(-1)
    px = ((ids[:, :-1] == pick) * p[:, :-1]).sum(-1)
    accept = (qx > 0) & (uniforms[:, :-1, 0] * qx < px)
    weights = torch.cat(((p[:, :-1] - q_on_p).clamp_min(0), p[:, -1:]), 1)
    indices = inverse_cdf(weights, uniforms[:, :, 1:])
    correction = ids.gather(-1, indices).view(b, width)
    selected = torch.where(accept, proposed, correction[:, :-1])
    target = torch.cat((selected, correction[:, -1:]), 1).flatten()
    if ratios is None:
        return target
    from decode_policy import overlap_scores

    return target, overlap_scores(matches, p, q, ratios, accept)


def accepted_window(proposal, target):
    # Row i predicts proposal[i+1]. Include the first correction, or the bonus after a full match.
    matches = (proposal[..., 1:] == target[..., :-1]).int()
    count = 1 + matches.cumprod(-1).sum(-1, keepdim=True)
    return torch.cat((count.int(), target), -1)


def branch_tokens(info):
    # One sibling on each of the first four edges, conditioned on the
    # original sampled prefix. No change to the sampled path's distribution.
    proposal, ids, q, _ = info
    other = q[:, :4].masked_fill(ids[:, :4] == proposal[:, :4, None], -1).argmax(-1, keepdim=True)
    return ids[:, :4].gather(-1, other).flatten()


def ranked_leaves(info, n=8):
    # Prioritize plausible alternatives on likely-to-be-reached, uncertain edges.
    # Several siblings may share one parent. The primary draw is never resampled.
    proposal, ids, q, _ = info
    chosen = ids[0] == proposal[0, :, None]
    depth = torch.arange(len(q[0]), device=q.device)
    priority = (q[0] * (0.73**depth)[:, None]).masked_fill(chosen, -1)
    pick = priority.flatten().topk(n).indices
    return ids.flatten().index_select(0, pick), (pick // ids.size(2)).int()


def branch_result(result, leaves, ids, p, uniforms, parents=None):
    # A hit permits one independent bonus from the leaf's own conditional draw.
    count = result[:, 0].long()
    if parents is None:
        parents = torch.arange(len(leaves), device=leaves.device, dtype=torch.int32)
    matches = (parents == count - 1) & (leaves == result[0].index_select(0, count))
    hit, edge = matches.int().max(0, keepdim=True)
    which = inverse_cdf(p.index_select(0, edge), uniforms[:, -1, 1:])
    bonus = ids.index_select(0, edge).gather(-1, which).flatten()
    dest = (count + 1).clamp_max(result.size(1) - 1)
    result[0].scatter_(0, dest, torch.where(hit.bool(), bonus, result[0].index_select(0, dest)))
    result[:, 0].add_(hit)
    return hit.view(1, 1), edge.int().view(1, 1)


def commit_branch(kv, full, local, result, hit, edge):
    # The correction now precedes the bonus. Skip the physical move on a miss.
    dst = (result[:, 0].long() - 1).clamp(1, 7)
    src = torch.where(hit.flatten().bool(), edge.flatten().long() + 8, dst)
    for cache, rows in ((kv.full, full), (kv.local, local), (kv.draft, local)):
        cells = cache.flatten(2, 3)
        cells.index_copy_(2, rows.index_select(0, dst), cells.index_select(2, rows.index_select(0, src)))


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
        self.kv_plans = {}
        self.ranked = getattr(args, "adaptive_tree", False)
        self.rescue = getattr(args, "rescue_tree", False)
        self.tree = getattr(args, "draft_tree", False) or self.ranked
        self.ipc, self.ipc_sizes = None, ()
        self.varlen = None
        self.linear = F.linear
        self.capacity = args.context + BLOCK
        slots = getattr(args, "slots", 1)
        budget = getattr(args, "budget", self.capacity)
        self.kv = Cache(args.context, slots, budget, max(BLOCK, args.chunk), bool(self.d), self.device)
        self.rope = rope_table(self.capacity, self.device)
        self.single = torch.zeros(1, device=self.device, dtype=torch.int32)
        if slots == 1:
            self.kv.bind(0, list(range(pages(self.capacity))))
        if self.d:
            self.mask = torch.full((BLOCK - 1,), MASK, dtype=torch.int32, device=self.device)

    def reduce(self, x):
        if self.ipc is not None and len(x) in self.ipc_sizes and x.dtype == BF and x.is_contiguous():
            return self.ipc.all_reduce(x)
        return reduce_sum(x)

    def attend(self, q, k, v, cache, addr, window, causal, fold=0, tree=False):
        # The wheel can read a paged cache but may be compiled without append.
        # Hide stale rejected rows past the logical end, including after wrap.
        b = len(addr.lengths)
        for dst, src in zip(cache.unbind(0), (k, v)):
            dst.flatten(0, 1).index_copy_(0, addr.rows, src.flatten(0, 1))
        q = q.view(b, -1, *q.shape[-2:])
        length = addr.lengths
        if window and tree is not False and self.rescue:
            # Query all primary and alternate parents in one sliding-window
            # call. Each row then merges its own key, never a sibling's.
            n = q.shape[1]
            ends = length - n + torch.cat((self.kv.offset[:8], tree + 1))
            hist, lse = self.fa(
                q.view(n, 1, 8, D),
                cache[0],
                cache[1],
                None,
                None,
                ends,
                None,
                None,
                None,
                None,
                addr.table.expand(n, -1).contiguous(),
                None,
                None,
                1 / math.sqrt(D),
                True,
                WINDOW - 2,
                0,
                0.0,
                False,
                0,
            )[:2]
            return self.native.merge(q, k, v, hist.contiguous().view(1, n * 8, 1, D), lse, -1).reshape(n, -1)
        query = q
        if fold:
            assert causal and not window and b == 1 and q.shape[2] == 8
            # All query heads see the same historical KV. Only the new
            # positions require a distinct causal mask for each query.
            query = q.view(1, -1, 1, D)
            length = length - q.shape[1]
        result = self.fa(
            query,
            cache[0],
            cache[1],
            None,
            None,
            length,
            None,
            None,
            None,
            None,
            addr.table,
            None,
            None,
            1 / math.sqrt(D),
            causal and not fold,
            WINDOW - 1 if window else -1,
            0 if causal and not fold else -1,
            0.0,
            False,
            fold,
        )
        if fold:
            out = (
                self.native.merge(q, k, v, *result[:2], 8, tree)
                if tree is not False
                else self.native.merge(q, k, v, *result[:2])
            )
        else:
            out = result[0]
            if tree is not False:
                # Each alternative uses its own prefix length. The FA2 read
                # stops at its parent. Merge self separately without siblings.
                n = len(tree)
                ends = addr.lengths - (8 + n) + tree + 1
                leaf = q[:, 8:].view(n, 1, 8, D)
                hist, lse = self.fa(
                    leaf,
                    cache[0],
                    cache[1],
                    None,
                    None,
                    ends,
                    None,
                    None,
                    None,
                    None,
                    addr.table.expand(n, -1).contiguous(),
                    None,
                    None,
                    1 / math.sqrt(D),
                    True,
                    WINDOW - 2 if window else -1,
                    0,
                    0.0,
                    False,
                    0,
                )[:2]
                out[:, 8:].copy_(
                    self.native.merge(
                        q[:, 8:], k[:, 8:], v[:, 8:], hist.contiguous().view(1, n * 8, 1, D), lse, -1
                    )
                )
        return out.reshape(b * q.shape[1], -1)

    def commit_draft(self, taps, loc, cs):
        d = self.d
        x = norm(F.linear(torch.cat(taps, -1), d.fc), d.hidden)
        for i, w in enumerate(d.layers):
            k, v = F.linear(x, w.kv).view(len(x), 2, 2, D).unbind(1)
            cache = self.kv.draft[i]
            cache[0].flatten(0, 1).index_copy_(0, loc, rotate(norm(k, w.kn), cs))
            cache[1].flatten(0, 1).index_copy_(0, loc, v)

    def attention_block(self, i, w, act, cs, full, ring, dense, fold=0, tree=False):
        local = i % 4 != 3
        fused = self.linear(act, w.qkv)
        q, k, v = self.native.qkv(fused, cs if local else None)
        cache = self.kv.local[i - i // 4] if local else self.kv.full[i // 4]
        span = dense[int(local)]
        if span is not None:
            att = span.run(self.varlen, q, k, v, cache, local)
        else:
            att = self.attend(q, k, v, cache, ring if local else full, local, True, 0 if local else fold, tree)
        return self.linear(self.native.gate(fused, att), w.o)

    def prefill_overlap(self, tokens, slot, off, head, vision, keep, lanes):
        """Alternate causal tiles. Only wait when the reduced output is consumed."""
        from fast import spans
        from types import SimpleNamespace

        step = math.ceil(len(tokens) / (lanes * 128)) * 128
        x = F.rms_norm(F.embedding(tokens, self.m.emb).float(), (H,), eps=1e-5)
        if vision is not None:
            x.index_copy_(0, vision[0], vision[1].float())
        jobs = []
        slots = tokens.new_tensor([slot])
        for a in range(0, len(tokens), step):
            chunk = x[a : a + step]
            n = len(chunk)
            pos = off + a
            loc, full, ring = self.kv.address(slots, tokens.new_tensor([pos]), n, pos + n)
            dense = spans(self.kv, slot, pos, n, self.device) if self.varlen is not None else (None, None)
            jobs.append(
                SimpleNamespace(
                    x=chunk,
                    keep=max(0, a + n - max(a, len(x) - keep)),
                    taps=[],
                    full=full,
                    ring=ring,
                    cs=self.rope.index_select(0, loc),
                    dense=dense,
                )
            )

        def queue(job, result):
            job.update = result
            job.work = dist.all_reduce(result, async_op=True)

        def finish(job, post, pre):
            job.work.wait()
            return self.native.residual(job.x, job.update, post, pre)

        layers = self.m.layers
        for i, w in enumerate(layers):
            # Write earlier KV rows before later tiles, including after a ring wrap.
            for j in jobs:
                act = finish(j, layers[i - 1].end, w.pre) if i else norm(j.x, w.pre)
                if i and self.d and j.keep and i - 1 in TAPS:
                    j.taps.append(j.x[-j.keep :].to(BF))
                queue(j, self.attention_block(i, w, act, j.cs, j.full, j.ring, j.dense))
            for j in jobs:
                act = finish(j, w.post, w.mid)
                queue(j, F.linear(self.native.gate(F.linear(act, w.gu)), w.down))
        for j in jobs:
            act = finish(j, layers[-1].end, self.m.norm)
            if self.d and j.keep:
                if len(layers) - 1 in TAPS:
                    j.taps.append(j.x[-j.keep :].to(BF))
                self.commit_draft(j.taps, j.ring.rows[-j.keep :], j.cs[-j.keep :])
        if head:
            scores, ids = top_candidates(F.linear(act[-1:], self.m.head), self.rank)
            return self.native.cap(scores), ids

    def forward(
        self,
        tokens,
        pos,
        head,
        slots=None,
        limit=None,
        vision=None,
        keep=None,
        dense=(None, None),
        fold=0,
        tree=False,
    ):
        m, op = self.m, self.native
        slots = self.single if slots is None else slots
        loc, full_addr, local_addr = self.kv.address(
            slots, pos, tokens.numel() // len(pos), limit or self.capacity
        )
        if tree is not False:
            loc = torch.cat((loc[:8], loc.index_select(0, tree + 1)))
        cs = self.rope.index_select(0, loc)
        x = F.rms_norm(F.embedding(tokens.flatten(), m.emb).float(), (H,), eps=1e-5)
        if vision is not None:
            x.index_copy_(0, vision[0], vision[1].float())
        keep = len(x) if keep is None else keep
        act = norm(x, m.layers[0].pre)
        taps = []
        for i, w in enumerate(m.layers):
            update = self.reduce(self.attention_block(i, w, act, cs, full_addr, local_addr, dense, fold, tree))
            act = op.residual(x, update, w.post, w.mid)
            update = self.reduce(self.linear(op.gate(self.linear(act, w.gu)), w.down))
            nxt = m.layers[i + 1].pre if i + 1 < len(m.layers) else m.norm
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

    def propose(self, anchor, pos, slots=None, limit=None, width=BLOCK, draw=None):
        d = self.d
        slots = self.single if slots is None else slots
        b = len(pos)
        tokens = torch.cat((anchor[:, None], self.mask.expand(b, -1)), 1)
        x = F.embedding(tokens.flatten(), self.m.emb)
        loc, _, addr = self.kv.address(slots, pos, BLOCK, limit or self.capacity)
        cs = self.rope.index_select(0, loc)
        for i, w in enumerate(d.layers):
            a, post = preconv(norm(x, w.pre), w.attention_conv)
            q, k, v = F.linear(a, w.qkv).view(-1, 12, D).split((8, 2, 2), 1)
            q = rotate(norm(q, w.qn), cs)
            k = rotate(norm(k, w.kn), cs)
            att = self.attend(q[None], k[None], v.contiguous()[None], self.kv.draft[i], addr, True, False)
            y = self.reduce(self.linear(att, w.o))
            x = x + grouped(y, post, w.attention_conv[1][1])
            ff, post = preconv(norm(x, w.post), w.mlp_conv)
            y = self.reduce(self.linear(self.native.gate(self.linear(ff, w.gu)), w.down))
            x = x + grouped(y, post, w.mlp_conv[1][1])
        hidden = norm(x.view(b, BLOCK, H)[:, 1:width].reshape(-1, H), d.norm)
        # The global top 16 must be among the 16 winners of each shard.
        scores, ids = top_candidates(F.linear(hidden, self.m.head), self.rank, 16)
        sel = F.linear(hidden, d.sel).float()
        if draw is not None:
            if len(draw) == 4:
                # Rescale both terms of the selector score. Draw and verify
                # with the same post-scaling q, leaving all target logits intact.
                scale = draw[3].view(3, 1)
                scores[:3].mul_(scale)
                sel[:3].mul_(scale)
                draw = draw[:3]
            guesses, qids, q, uniforms = self.native.shortlist(scores, ids, sel, d, anchor, draw)
            return torch.cat((anchor[:, None], guesses), 1).flatten(), (guesses, qids, q, uniforms)
        guesses = self.native.shortlist(scores, ids, sel, d, anchor)
        return torch.cat((anchor[:, None], guesses), 1).flatten()

    def step(
        self,
        anchor,
        pos,
        slots=None,
        limit=None,
        settings=None,
        draws=None,
        width=BLOCK,
        seeds=None,
        draft_temperature=1.0,
        ratios=None,
        rescue=False,
    ):
        b = len(pos)
        sampled = seeds is not None and self.d and not self.greedy
        if ratios is not None and not sampled:
            raise ValueError("calibration requires a sampled proposal")
        if sampled:
            if getattr(self, "ranked", False) and b == 1 and ratios is not None:
                temperature = (settings[:, 0] * draft_temperature[:, 2]).contiguous()
                scale = draft_temperature[:, 2:] / draft_temperature
            else:
                temperature = (settings[:, 0] * draft_temperature).contiguous()
                scale = None
            proposal, info = self.propose(
                anchor,
                pos,
                slots,
                limit,
                width,
                (seeds, pos, temperature) if scale is None else (seeds, pos, temperature, scale),
            )
        else:
            proposal = self.propose(anchor, pos, slots, limit, width) if self.d else anchor
        tree = sampled and b == 1 and width == 8 and (rescue or getattr(self, "tree", False))
        inputs = proposal
        if tree:
            if self.ranked or rescue:
                leaves, parents = ranked_leaves(info, 4 if rescue else 8)
            else:
                leaves = branch_tokens(info)
                parents = self.kv.offset[:4].int()
            # Ties in a top-k must resolve identically across ranks.
            paths = torch.stack((leaves, parents))
            dist.broadcast(paths, src=0)
            leaves, parents = paths.unbind(0)
            inputs = torch.cat((proposal, leaves))
        if settings is not None:
            settings = settings.repeat_interleave(len(inputs) // b, dim=0)
        fold = self.kv_plans.get((limit, len(inputs)), 0) if b == 1 and self.d else 0
        if tree:
            candidates = self.forward(inputs, pos, len(inputs), slots, limit, fold=fold, tree=parents)
        else:
            candidates = self.forward(inputs, pos, len(inputs), slots, limit, fold=fold)
        if sampled:
            scores, ids = candidates
            probs = probabilities(scores, settings)
            p = probs[: b * width].view(b, width, -1)
            target = verify_draw(*info, ids[: b * width].view(b, width, -1), p, ratios)
            if ratios is not None:
                target, diagnostics = target
            dist.broadcast(target, src=0)
        else:
            if draws is not None:
                cols = pos[:, None] + self.kv.offset[: len(proposal) // b]
                uniform = draws[slots[:, None], cols].reshape(-1, 1)
                settings = torch.cat((settings, uniform), 1)
            target = self.sample(candidates, settings)
        result = accepted_window(proposal.view(b, -1), target.view(b, -1))
        if tree:
            hit, edge = branch_result(result, leaves, ids[width:], probs[width:], info[3], parents)
            packet = torch.cat((result, hit, edge), 1)
            dist.broadcast(packet, src=0)
            _, full, local = self.kv.address(slots, pos, len(inputs), limit)
            commit_branch(self.kv, full.rows, local.rows, packet, packet[:, -2:-1], packet[:, -1:])
            result = packet[:, :-1]
        if ratios is not None:
            result = torch.cat((result, diagnostics), 1)
        return result.flatten() if slots is None else result
