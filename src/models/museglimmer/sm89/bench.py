"""Single-stream offline benchmark for the Muse SM89 backend. Never binds an API port."""
import argparse
import json
from pathlib import Path
import tempfile
import time

import torch
import torch.distributed as dist

from model import Muse
from pages import WINDOW, MAX_CONTEXT
from weights import TP, BLOCK


def requests(args):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    jobs = []
    for line in Path(args.prompts).read_text(encoding="utf8").splitlines():
        if not line.strip():
            continue
        req = json.loads(line)
        ids = tokenizer.apply_chat_template([{"role":"user","content":req["prompt"]}],
                                             tokenize=True, add_generation_prompt=True,
                                             reasoning_effort="xhigh", return_dict=False)
        if not ids or not all(type(t) is int and 0 <= t < 202048 for t in ids):
            raise ValueError("expected a text-only Muse prompt")
        if len(ids) + args.tokens > args.context:
            raise ValueError("request exceeds allocated context")
        jobs.append((ids, int(req.get("seed", 1157))))
    if not jobs:
        raise ValueError("no prompts")
    return jobs


class Step:
    """Capture a fixed decode/verification shape. Position and anchor change on device."""
    def __init__(self, model, eager):
        self.m = model
        self.graph = None
        self.anchor = torch.zeros(1, dtype=torch.int32, device=model.device)
        self.pos = torch.zeros_like(self.anchor)
        if not eager:
            for _ in range(3):
                model.step(self.anchor, self.pos)
            torch.cuda.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                self.out = model.step(self.anchor, self.pos)

    def __call__(self, anchor, pos):
        self.anchor.fill_(anchor)
        self.pos.fill_(pos)
        if self.graph is None:
            result = self.m.step(self.anchor, self.pos)
        else:
            self.graph.replay()
            result = self.out
        # One small D2H per window. Never transfer full logits to the host.
        return result.tolist()


def generate(model, step, ids, seed, limit, chunk):
    torch.cuda.manual_seed(seed)
    dev = model.device
    tokens = torch.tensor(ids, device=dev, dtype=torch.int32)
    pos = torch.zeros(1, dtype=torch.int32, device=dev)
    dist.barrier()
    torch.cuda.synchronize()
    start = time.perf_counter()
    n = len(ids)
    for off in range(0,n,chunk):
        pos.fill_(off)
        end = min(n,off+chunk)
        keep = max(0,end-max(off,n-WINDOW))
        candidates = model.forward(tokens[off:end], pos, int(end == n), limit=end, keep=keep)
    first = model.sample(candidates).item()
    ready = time.perf_counter()
    generated = [first]
    windows = accepted = 0
    while len(generated) < limit and generated[-1] not in (200001,200008):
        count, *result = step(generated[-1], n+len(generated)-1)
        if not 1 <= count <= len(result):
            raise RuntimeError("invalid accepted prefix")
        windows += 1
        accepted += count-1
        for token in result[:count]:
            generated.append(token)
            if token in (200001,200008) or len(generated) >= limit:
                break
    done = time.perf_counter()
    return dict(prompt=n, generated=len(generated), prefill_seconds=ready-start,
                decode_seconds=done-ready, input_tps=n/(ready-start),
                output_tps=(len(generated)-1)/max(1e-9,done-ready),
                windows=windows, accepted=accepted,
                drafted=windows*(BLOCK-1) if model.d else 0,
                ms_per_window=1000*(done-ready)/max(1,windows),
                first_ids=generated[:12], hit_limit=len(generated)==limit)


def summary(rows):
    pp = sum(r["prompt"] for r in rows)/sum(r["prefill_seconds"] for r in rows)
    dec = sum(r["generated"]-1 for r in rows)/max(1e-9,sum(r["decode_seconds"] for r in rows))
    worst = min((r["generated"]-1)/max(1e-9, r["decode_seconds"]) for r in rows)
    valid = len(rows) >= 6 and all(r["generated"]>=384 and r["prompt"]>=2800 for r in rows)
    return dict(samples=len(rows), input_tps=pp, output_tps=dec, min_output_tps=worst,
                eligible=valid, goals_met=valid and pp>=5000 and worst>=180)

def worker(rank, args, jobs, oracle, init):
    torch.cuda.set_device(rank)
    if torch.cuda.get_device_capability() != (8,9):
        raise RuntimeError("Muse SM89 requires four SM89 devices")
    if torch.cuda.mem_get_info()[0] < 32 * (1<<30):
        raise RuntimeError("insufficient free memory for the isolated benchmark")
    dist.init_process_group("nccl",init_method=init,rank=rank,world_size=TP,device_id=torch.device("cuda",rank))
    step = None
    try:
        with torch.cuda.stream(torch.cuda.Stream()), torch.inference_mode():
            from parity import check_gpu
            check_gpu(args.library)
            model = Muse(args,rank)
            # Verify a short continuation including incremental KV after a prompt.
            probe = torch.tensor(oracle["ids"], device=model.device, dtype=torch.int32)
            pos = torch.zeros(1,device=model.device,dtype=torch.int32)
            scores, ids = model.forward(probe,pos,1)
            if ids[0,0].item() != oracle["top"] or not scores.isfinite().all():
                raise RuntimeError("failed CPU / SM89 next-token check")
            anchor = ids[0,0].item()
            continuation = torch.tensor([anchor],dtype=torch.int32,device=model.device)
            _, inc = model.forward(continuation,pos+len(probe),1)
            _, full = model.forward(torch.cat((probe,continuation)),pos,1)
            if inc[0,0].item() != full[0,0].item():
                raise RuntimeError("incremental and full prompt disagree")
            step = Step(model,args.eager)
            # Reuse a real prefix for parity before timing.
            model.forward(probe,pos,1)
            greedy = model.greedy
            model.greedy = True
            sample = model.step(continuation,pos+len(probe)).tolist()
            if sample[1] != inc[0,0].item():
                raise RuntimeError("greedy verification disagrees with next token")
            model.greedy = greedy
            generate(model,step,probe.tolist(),1157,24,args.chunk)
            rows = []
            for index,(prompt,seed) in enumerate(jobs):
                result = generate(model,step,prompt,seed,args.tokens,args.chunk)
                rows.append(result)
                if rank == 0:
                    print(json.dumps(dict(case=index,**result)),flush=True)
            if rank == 0:
                stats = summary(rows)
                stats["goals_met"] &= not args.greedy
                print(json.dumps(dict(profile="sm89-tp4",draft=bool(model.d),graph=not args.eager,
                                      sampling="greedy" if args.greedy else "xhigh-default",
                                      **stats)),flush=True)
    finally:
        # Graphs retain captured NCCL communicators. Drop them on every rank
        # before teardown, or ncclCommFinalize may wait for a live graph.
        if step is not None and step.graph is not None:
            torch.cuda.synchronize()
            step.graph.reset()
            del step
        dist.destroy_process_group()
        print("rank", rank, "released", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model","prompts","library","oracle"):
        p.add_argument("--"+key,required=True)
    p.add_argument("--draft")
    p.add_argument("--context",type=int,default=8192)
    p.add_argument("--tokens",type=int,default=384)
    p.add_argument("--chunk",type=int,default=4096)
    p.add_argument("--greedy",action="store_true")
    p.add_argument("--eager",action="store_true")
    p.add_argument("--run-gpu",action="store_true")
    args = p.parse_args()
    if not (128 <= args.context <= MAX_CONTEXT and 1 <= args.chunk <= 8192 and 2 <= args.tokens <= args.context):
        p.error("invalid benchmark bounds")
    jobs = requests(args)
    oracle = json.loads(Path(args.oracle).read_text(encoding="utf8"))
    if not (1 <= len(oracle["ids"]) <= 24 and all(0 <= t < 202048 for t in oracle["ids"])):
        p.error("invalid reference tokens")
    print(json.dumps(dict(prompt_lengths=[len(j[0]) for j in jobs], tokens=args.tokens,
                          context=args.context, tp=TP, cuda_initialized=torch.cuda.is_initialized(),
                          run_gpu=args.run_gpu)),flush=True)
    if not args.run_gpu:
        return
    if torch.cuda.device_count() != TP:
        p.error("expose exactly four idle GPUs")
    with tempfile.TemporaryDirectory() as temp:
        torch.multiprocessing.spawn(worker,args=(args,jobs,oracle,(Path(temp)/"init").as_uri()),nprocs=TP)


if __name__ == "__main__":
    main()
