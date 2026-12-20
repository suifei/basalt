"""Offline SM89 checkpoint and CPU reference tests. Does not initialize CUDA."""

import argparse
import json
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F

from pages import Cache, MAX_CONTEXT, Pool, PAGE, pages
from weights import H, V, BF, TP, bounds, load
from model import Muse, accepted_window, rotate, grouped, choose
from native import attention_op, Kernels


class Reference:
    @staticmethod
    def qkv(fused, cs):
        q, _, k, v = fused.split((1024, 1024, 128, 128), -1)

        def prepare(x, scale=1.0):
            x = x.reshape(len(x), -1, 128).float()
            x = F.rms_norm(x, (128,), eps=1e-5) * scale
            return (rotate(x, cs) if cs is not None else x.to(BF))[None]

        return prepare(q, 3.87), prepare(k), v[None, :, None].contiguous()

    @staticmethod
    def gate(fused, attn=None):
        if attn is None:
            a, b = fused.float().chunk(2, -1)
            return (F.silu(a) * b).to(BF)
        return (fused[:, 1024:2048].float().sigmoid() * attn).to(BF)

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
        table = args[4]
        out = []
        for slot in range(len(q)):
            n = q.shape[1]
            end = int(pos[slot])
            query = torch.arange(end - n, end)[:, None]
            keys = torch.arange(end)[None, :]
            mask = torch.ones((n, end), dtype=torch.bool)
            if args[8]:
                mask &= keys <= query
            if args[9] >= 0:
                mask &= keys >= query - args[9]

            def heads(t):
                rows = t.index_select(0, table[slot, : pages(end)]).flatten(0, 1)[:end]
                return rows.transpose(0, 1).float().repeat_interleave(q.shape[2] // kc.shape[2], 0)

            y = F.scaled_dot_product_attention(
                q[slot].transpose(0, 1).float(), heads(kc), heads(vc), attn_mask=mask
            )
            out.append(y.transpose(0, 1))
        return (torch.stack(out).to(BF).contiguous(),)


def cache_contracts():
    budget = 2 * (MAX_CONTEXT + PAGE)
    plan = Cache(MAX_CONTEXT, 32, budget, 2048, True, "meta")
    print("TP4 KV per device bytes", plan.nbytes(), "pages", plan.full.shape[2], "ring", plan.ring)
    large = Cache(MAX_CONTEXT, 32, budget + 262144, 4096, True, "meta")
    reserve = Pool(32, large.tokens)
    mixed = [reserve.acquire(length) for length in [MAX_CONTEXT] * 2 + [8192] * 30]
    assert all(mixed) and len(reserve.free) == 34 and len(set(sum([m[1] for m in mixed], []))) == 9184
    assert large.nbytes() - plan.nbytes() == 3232 * (1 << 20)
    print(
        "expanded KV per device bytes",
        large.nbytes(),
        "pages",
        large.full.shape[2],
        "ring",
        large.ring,
        "mixed reservations",
        len(mixed),
        "spare pages",
        len(reserve.free),
    )
    # Two independent reservations must round up to a page each.
    pool = Pool(32, 2 * (MAX_CONTEXT + PAGE))
    a, b = pool.acquire(MAX_CONTEXT), pool.acquire(MAX_CONTEXT)
    assert not set(a[1]).intersection(b[1]) and pool.acquire(1) is None
    pool.release(a[0])
    jobs = [pool.acquire(4096) for _ in range(31)]
    assert all(jobs) and pool.acquire(1) is None
    for slot, _ in jobs + [b]:
        pool.release(slot)
    assert not pool.used and len(set(pool.free)) == 2 * pages(MAX_CONTEXT + 16)
    # Exercise the actual address arithmetic up to 1M without allocating 1M dense attention.
    cache = Cache(MAX_CONTEXT, 2, MAX_CONTEXT + PAGE, 2048, True, "meta")
    cache.table = torch.arange(pages(MAX_CONTEXT + 16), dtype=torch.int32).repeat(2, 1)
    cache.seq = torch.arange(cache.ring, dtype=torch.int32)
    cache.offset = torch.arange(cache.chunk, dtype=torch.int32)
    slots = torch.tensor([1, 0], dtype=torch.int32)
    for p in list(range(0, MAX_CONTEXT, 2048)) + [2046, 2047, 2048, 2302, 2303, 4095, 65535, MAX_CONTEXT - 1]:
        pos = torch.tensor([p, p // 2], dtype=torch.int32)
        n = 2048 if p % 2048 == 0 else 16
        loc, full, local = cache.address(slots, pos, n, MAX_CONTEXT)
        assert torch.equal(full.rows, loc)
        width = cache.ring * PAGE
        assert torch.equal(local.rows.view(2, -1), loc.view(2, -1) % width + slots[:, None] * width)
        assert int(local.lengths.max()) <= width
        for i in range(2):
            logical = torch.arange(max(0, int(pos[i]) - 2047), int(pos[i]) + n)
            rel = logical - (full.lengths[i] - local.lengths[i])
            assert torch.equal(
                local.table[i, rel // PAGE] * PAGE + rel % PAGE, logical % width + slots[i] * width
            )
    print("page ownership, 32 slots, wrap, stale rows and 1M offsets OK")


def optimized_contracts():
    from types import SimpleNamespace
    from model import verify_draw, probabilities, inverse_cdf
    from parity import check_dense
    from scheduler import Job

    def dense(q, k, v, out, cu_q, cu_k, *rest):
        assert out is None and cu_q.tolist() == [0, len(q)] and cu_k.tolist() == [0, len(k)]
        assert rest[4:6] == (len(q), len(k)) and rest[9] and rest[11] == 0
        qpos = torch.arange(len(k) - len(q), len(k))[:, None]
        kpos = torch.arange(len(k))[None, :]
        mask = kpos <= qpos
        if rest[10] >= 0:
            mask &= kpos >= qpos - rest[10]
        a, b, c = (x.transpose(0, 1).float() for x in (q, k, v))
        y = F.scaled_dot_product_attention(a, b, c, attn_mask=mask, enable_gqa=True)
        return (y.transpose(0, 1).to(BF),)

    check_dense(SimpleNamespace(varlen=dense, fa=Reference.fa), "cpu")
    job = Job([10, 20], 32, (1.0, 0.95, 64))
    assert job.verification_width() == 16
    job.recent.extend([1] * 8)
    job.windows = 8
    assert job.verification_width() == 8
    job.windows = 16
    assert job.verification_width() == 16
    job.recent.extend([5] * 8)
    job.windows = 18
    assert job.verification_width() == 16

    # Four target tokens, three draft tokens with a different order and one extra ID.
    # Test both a nonzero residual and an all-accepted bonus row.
    gen = torch.Generator().manual_seed(59071)
    b = 100000
    p = torch.tensor([0.50, 0.25, 0.15, 0.10])
    q = torch.tensor([0.30, 0.60, 0.10])
    ids = torch.tensor([0, 1, 2, 3], dtype=torch.int32).expand(b, 2, 4)
    qids = torch.tensor([1, 0, 4], dtype=torch.int32).expand(b, 1, 3)
    proposed = qids.gather(-1, inverse_cdf(q.expand(b, 1, 3), torch.rand(b, 1, 1, generator=gen))).squeeze(-1)
    u = torch.rand(b, 2, 2, generator=gen)
    picked = verify_draw(proposed, qids, q.expand(b, 1, 3), u, ids, p.expand(b, 2, 4)).view(b, 2)
    empirical = torch.stack([torch.bincount(x.long(), minlength=4) / b for x in picked.T])
    acceptance = (proposed.flatten() == picked[:, 0]).float().mean().item()
    torch.testing.assert_close(empirical, p.expand(2, 4), atol=0.006, rtol=0)
    assert abs(acceptance - 0.75) < 0.006
    forced = probabilities(
        torch.tensor([[2.0, 1.0, 0.2], [5.0, 4.0, 2.0]]), torch.tensor([[0.0, 1.0, 3.0], [1.0, 0.5, 2.0]])
    )
    assert torch.equal(forced[:, 1:], torch.zeros(2, 2))
    p0 = torch.tensor([[[0.3, 0.7], [0.6, 0.4]]])
    ix = torch.tensor([[[1, 2], [2, 3]]], dtype=torch.int32)
    for chosen in (1, 2):
        result = verify_draw(torch.tensor([[chosen]]), ix[:, :1], p0[:, :1], torch.zeros(1, 2, 2), ix, p0)
        assert result.tolist() == [chosen, 2]
    print(
        "100000 simulated proposals, target and bonus distributions",
        empirical.tolist(),
        "empirical acceptance",
        acceptance,
        "expected",
        0.75,
        flush=True,
    )


def contracts(args):
    optimized_contracts()
    cache_contracts()
    assert [bounds(r, 2) for r in range(TP)] == [(0, 1), (0, 1), (1, 2), (1, 2)]
    assert [bounds(r, 32) for r in range(TP)] == [(0, 8), (8, 16), (16, 24), (24, 32)]
    for rank in range(TP):
        for draft in (False, True):
            m = load(args.draft if draft else args.model, rank, "meta", draft)
            assert m.num_tensors == (81 if draft else 627)
            for w in m.layers:
                assert w.qkv.shape == (1536 if draft else 2304, H)
                assert w.gu.shape == (9984, H) and w.down.shape == (H, 4992)
                assert w.o.shape == (H, 1024)
    a = torch.tensor([10, 11, 12, 13], dtype=torch.int32)
    for b, count in (([4, 5, 6, 7], 1), ([11, 2, 13, 1], 2), ([11, 12, 13, 1], 4)):
        assert accepted_window(a, a.new_tensor(b)).tolist() == [count] + b
    assert accepted_window(a[:1], a[:1]).tolist() == [1, 10]
    t = torch.randn(16, 64)
    c = torch.randn(16, 2, 4)
    base = torch.randn(2, 64)
    z = grouped(t, c, base)
    ref = torch.stack(
        [
            sum((base[j] + c[i, j].repeat_interleave(16)) * t[i - j] for j in range(min(i + 1, 2)))
            for i in range(16)
        ]
    )
    torch.testing.assert_close(z, ref)
    scores = torch.tensor([[1.0, -50.0]]).repeat(128, 1)
    assert (choose(scores, torch.tensor([[5, 7]]).repeat(128, 1), False) == 5).all()
    # Some FA2 builds reject append. After a rejection the discarded part must
    # be invisible even if high-valued rows remain in the physical storage.
    m = Muse.__new__(Muse)
    m.fa = Reference.fa
    cache = torch.full((2, 1, PAGE, 1, 128), 999.0, dtype=BF)
    cache[:, :, :2].zero_()
    for n, causal in ((5, True), (2, False), (1, True)):
        loc = torch.arange(2, 2 + n)
        q = torch.zeros(1, n, 8, 128, dtype=BF)
        k = torch.zeros(1, n, 1, 128, dtype=BF)
        v = torch.full_like(k, 3.0)
        end = torch.tensor([2 + n], dtype=torch.int32)
        from pages import Address

        addr = Address(loc, end, torch.tensor([[0]], dtype=torch.int32))
        result = m.attend(q, k, v, cache, addr, True, causal)
        scores = torch.arange(1, n + 1) if causal else torch.full((n,), n)
        expected = (3.0 * scores / (scores + 2)).to(BF)
        torch.testing.assert_close(result, expected[:, None].expand_as(result))
    assert cache[1, 0, 7, 0, 0] == 999.0
    # Replay an actual local page wrap with different positions, physical pages
    # and stale rejected values. The valid keys all have constant, distinct values.
    kv = Cache(8192, 2, 16384, 32, False, "meta")
    kv.table = torch.arange(kv.table.numel(), dtype=torch.int32).view_as(kv.table)
    kv.seq = torch.arange(kv.ring, dtype=torch.int32)
    kv.offset = torch.arange(kv.chunk, dtype=torch.int32)
    slots = torch.tensor([1, 0], dtype=torch.int32)
    pos = torch.tensor([kv.ring * PAGE - 3, 257], dtype=torch.int32)
    _, _, ring = kv.address(slots, pos, 16, 8192)
    data = torch.zeros(2, kv.ring * 2, PAGE, 1, 128, dtype=BF)
    data[1, : kv.ring] = 3.0
    data[1, kv.ring :] = 5.0
    query = torch.zeros(1, 32, 8, 128, dtype=BF)
    keys = torch.zeros(1, 32, 1, 128, dtype=BF)
    values = torch.cat((torch.full_like(keys[:, :16], 5.0), torch.full_like(keys[:, :16], 3.0)), 1)
    got = m.attend(query, keys, values, data, ring, True, True)
    torch.testing.assert_close(got, values.view(32, -1).repeat(1, 8))
    draws = torch.tensor(
        [[1.0, 1.0, 2.0, 0.0], [1.0, 1.0, 2.0, 0.99], [0.0, 1.0, 2.0, 0.99], [1.0, 0.4, 2.0, 0.99]]
    )
    equal = torch.tensor([[5, 7]], dtype=torch.int32).repeat(4, 1)
    assert choose(torch.zeros(4, 2), equal, False, draws).tolist() == [5, 7, 5, 5]
    # A fast mean must never hide one slow decode or an early EOS.
    from bench import summary

    good = dict(prompt=3000, generated=384, prefill_seconds=0.59, decode_seconds=2.0)
    six = [good] * 6
    assert summary(six)["goals_met"] and not summary(six[:5])["eligible"]
    assert not summary(six[:5] + [dict(good, decode_seconds=2.2)])["goals_met"]
    assert not summary(six[:5] + [dict(good, generated=383)])["eligible"]
    assert not summary([dict(good, prefill_seconds=0.61)] * 6)["goals_met"]
    lib = Kernels(args.library)
    assert lib.lib.sm89_scratch(15, V) > 0
    print(
        "contracts: four ranks, 627+81 BF16 tensors, window boundaries, grouped conv, sampling, C ABI",
        attention_op()._schema,
        "CUDA initialized",
        torch.cuda.is_initialized(),
        flush=True,
    )


def cpu_rank(rank, args, store, ids, outfile, vision, packet):
    torch.set_num_threads(2)
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=TP)
    try:
        with torch.inference_mode():
            if packet is not None:
                from media import DeviceVision

                encoder = DeviceVision(args.model, rank, "cpu")
                idx, payload = packet
                mid = len(idx) // 2
                assert mid and idx.equal(vision[0])
                halves = []
                for start, end in [(0, mid), (mid, len(idx))]:
                    data = payload if not start and rank == 0 else None
                    rows, v = encoder.chunk(1, (idx[start:end].tolist(), start, len(idx), data))
                    assert rows.equal(idx[start:end])
                    halves.append(v)
                assert not encoder.saved and torch.cat(halves).equal(vision[1])
                vision = idx, torch.cat(halves)
                print("TP vision row parity", rank, len(idx), flush=True)
                del encoder
            model = Muse.__new__(Muse)
            model.device, model.rank, model.greedy = "cpu", rank, True
            model.native, model.fa = Reference(), Reference.fa
            model.m = load(args.model, rank, "cpu")
            model.d = load(args.draft, rank, "cpu", True)
            from types import SimpleNamespace

            model.setup(SimpleNamespace(context=512, chunk=256, slots=2, budget=1100))
            model.kv.bind(0, [3, 2, 0])
            model.kv.bind(1, [4, 1])
            ids = torch.tensor(ids, dtype=torch.int32)
            t = torch.tensor([0], dtype=torch.int32)
            scores, picks = model.forward(ids, t, 1, vision=vision)
            # Exercise every draft layer on CPU. The native selector is validated on GPU.
            model.native.shortlist = lambda s, i, h, m, a: i[:, 0].view(len(a), -1)
            proposal = model.propose(picks[0, :1], t + len(ids))
            assert proposal.shape == (16,) and (proposal >= 0).all() and (proposal < V).all()
            # Reverse live slot order. A batched continuation must preserve both anchors.
            model.forward(ids.flip(0), t, 1, slots=t + 1)
            model.forward(ids, t, 1, vision=vision)
            anchors = torch.tensor([50, int(picks[0, 0])], dtype=torch.int32)
            captured = []

            def record(candidates, settings=None):
                scores, indices = candidates
                captured.append((scores[::16].clone(), indices[::16].clone()))
                return Muse.sample(model, candidates, settings)

            model.sample = record
            batch = model.step(anchors, t.expand(2) + len(ids), torch.tensor([1, 0], dtype=torch.int32))
            for i, slot in enumerate((1, 0)):
                single = model.step(anchors[i : i + 1], t + len(ids), t + slot)
                bs, bi = captured[0]
                ss, si = captured[-1]
                same = len(set(bi[i].tolist()).intersection(si[0].tolist()))
                if rank == 0:
                    print(
                        "slot",
                        slot,
                        "batched",
                        bi[i, :4].tolist(),
                        bs[i, :4].tolist(),
                        "single",
                        si[0, :4].tolist(),
                        ss[0, :4].tolist(),
                        "overlap",
                        same,
                        flush=True,
                    )
                assert batch[i, 1].item() == single[0, 1].item()
            # The assistant still processes its full masked block. Only its prefix is verified.
            short = model.step(
                anchors, t.expand(2) + len(ids), torch.tensor([1, 0], dtype=torch.int32), width=8
            )
            assert short.shape == (2, 9) and short[:, 1].equal(batch[:, 1])
            # Run the service command boundary, including device draws and media serialization.
            from worker import Runner

            runner = Runner(model, True)
            raw = (
                None if vision is None else (vision[0].tolist(), vision[1].view(torch.uint8).numpy().tobytes())
            )
            first = runner(("prefill", 0, 0, ids.tolist(), True, len(ids), (0.0, 0.95, 64), 17, 40, raw))
            assert first == picks[0, 0].item()
            rows = [(slot, len(ids), int(anchors[i]), (0.0, 0.95, 64)) for i, slot in enumerate((1, 0))]
            reply = runner(("decode", rows))
            assert [r[1] for r in reply] == batch[:, 1].tolist()
            if rank == 0:
                print("service prefill and batched decode agree, first", first, flush=True)
                print("batched TP4 and single-slot first corrections", batch[:, 1].tolist(), flush=True)
                print("TP4 CPU top5", picks[0, :5].tolist(), scores[0, :5].tolist(), flush=True)
                Path(outfile).write_text(json.dumps([picks[0].tolist(), scores[0].tolist()]), encoding="utf8")
            assert not torch.cuda.is_initialized()
    finally:
        dist.destroy_process_group()


def reference(folder, ids, vision):
    from safetensors import safe_open
    from transformers import MuseGlimmerTextConfig, MuseGlimmerTextModel

    torch.set_num_threads(8)
    cfg = MuseGlimmerTextConfig(
        **json.loads((folder / "config.json").read_text(encoding="utf8"))["text_config"]
    )
    cfg._attn_implementation = "eager"
    with torch.device("meta"):
        ref = MuseGlimmerTextModel(cfg)
    # Build the tiny RoPE buffers on CPU rather than inheriting meta tensors.
    ref.rotary_emb = type(ref.rotary_emb)(cfg)
    names = json.loads((folder / "model.safetensors.index.json").read_text(encoding="utf8"))["weight_map"]
    prefix = "model.language_model."
    weights = {}
    for fname in sorted(set(names.values())):
        with safe_open(str(folder / fname), framework="pt", device="cpu") as f:
            for name in f.keys():
                if name.startswith(prefix):
                    weights[name[len(prefix) :]] = f.get_tensor(name)
                if name == "lm_head.weight":
                    head = f.get_tensor(name)
    ref.load_state_dict(weights, strict=True, assign=True)
    ref.eval()
    with torch.inference_mode():
        embed = ref.get_input_embeddings()(torch.tensor([ids]))
        if vision is not None:
            embed[0].index_copy_(0, vision[0], vision[1].to(embed.dtype))
        last = ref(inputs_embeds=embed, use_cache=False).last_hidden_state[0, -1]
        return Reference.cap(F.linear(last, head).float())


def cpu_check(args):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    ids = tok.encode("The capital of France is", add_special_tokens=True)
    vision = packet = None
    if args.media_forward:
        from media import Media
        from serve.engine.image_source import ImageSources
        from PIL import Image

        media = Media(args.model, ImageSources(remote_only=True))
        data = media.processor(
            text="<|begin_of_text|><|patch|>Color?",
            images=[Image.new("RGB", (64, 64), "blue")],
            return_tensors="pt",
            add_special_tokens=False,
        )
        ids = data.pop("input_ids")[0].tolist()
        vision = media.encode(ids, data)
        print("media rows", vision[0].tolist(), vision[1].shape, flush=True)
        media.deferred = True
        packet = media.encode(ids, data)
        del media
    if not 1 <= len(ids) <= 24:
        raise ValueError("unexpected probe length")
    with tempfile.TemporaryDirectory() as work:
        dest = Path(work) / "result.json"
        torch.multiprocessing.spawn(
            cpu_rank, args=(args, (Path(work) / "store").as_uri(), ids, dest, vision, packet), nprocs=4
        )
        picks, scores = json.loads(dest.read_text(encoding="utf8"))
    logits = reference(Path(args.model), ids, vision)
    top = logits.topk(64).indices.tolist()
    overlap = len(set(top).intersection(picks))
    print(
        "reference top5",
        top[:5],
        "TP4",
        picks[:5],
        "top64 overlap",
        overlap,
        "max error on TP4 top64",
        (logits[picks] - torch.tensor(scores)).abs().max().item(),
        "input",
        ids,
        "next token",
        repr(tok.decode([picks[0]])),
        flush=True,
    )
    assert torch.isfinite(logits).all() and top[0] == picks[0] and overlap >= 48
    if args.oracle and not args.media_forward:
        Path(args.oracle).write_text(json.dumps(dict(ids=ids, top=top[0])) + "\n", encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for opt in ("model", "draft", "library"):
        p.add_argument("--" + opt, required=True)
    p.add_argument("--oracle")
    p.add_argument("--cpu-forward", action="store_true")
    p.add_argument("--media-forward", action="store_true")
    args = p.parse_args()
    contracts(args)
    if args.cpu_forward or args.media_forward:
        cpu_check(args)
    assert not torch.cuda.is_initialized()
