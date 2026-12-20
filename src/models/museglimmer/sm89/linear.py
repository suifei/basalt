"""Select BF16 projections on the real checkpoint before CUDA graph capture."""

import ctypes as ct
import statistics
import torch
import torch.distributed as dist
import torch.nn.functional as F

from weights import BF


class Linear:
    def __init__(self, model):
        self.lib = lib = model.native.lib
        p, num, size = ct.c_void_p, ct.c_int, ct.c_size_t
        lib.sm89_plan.argtypes = (num, num, num, size, ct.POINTER(num))
        lib.sm89_plan.restype = p
        lib.sm89_mm.argtypes = (p, num, p, p, p, p, size, p)
        lib.sm89_mm.restype = num
        lib.sm89_free_plan.argtypes = (p,)
        lib.sm89_free_plan.restype = None
        self.plans = {}
        self.workspace = torch.empty(16 << 20, dtype=torch.uint8, device=model.device)

    def close(self):
        for plan, _ in self.plans.values():
            self.lib.sm89_free_plan(plan)
        self.plans.clear()

    def call(self, plan, index, x, w, y):
        return self.lib.sm89_mm(
            plan,
            index,
            x.data_ptr(),
            w.data_ptr(),
            y.data_ptr(),
            self.workspace.data_ptr(),
            self.workspace.nbytes,
            torch.cuda.current_stream().cuda_stream,
        )

    def __call__(self, x, w):
        entry = self.plans.get((len(x), *w.shape))
        if entry is None or not x.is_contiguous() or not w.is_contiguous():
            return F.linear(x, w)
        assert x.dtype == w.dtype == BF and x.shape == (len(x), w.shape[1])
        out = x.new_empty(len(x), len(w))
        if self.call(*entry, x, w, out):
            raise RuntimeError("tuned BF16 projection failed")
        return out

    def tune(self, weights, m=16):
        # Alternate real weights so repeated reads cannot be served from L2.
        n, k = weights[0].shape
        device = self.workspace.device
        key = m, n, k
        count = ct.c_int()
        plan = self.lib.sm89_plan(m, n, k, self.workspace.nbytes, ct.byref(count))
        length = torch.tensor(count.value, device=device)
        dist.all_reduce(length, op=dist.ReduceOp.MIN)
        chosen = None
        try:
            gen = torch.Generator(device=device).manual_seed(2369)
            x = torch.randn(m, k, dtype=BF, device=device, generator=gen)
            y = x.new_empty(m, n)
            ref = [F.linear(x, w) for w in weights]

            def probe(index):
                for w in weights:
                    if index < 0:
                        torch.mm(x, w.T, out=y)
                    elif self.call(plan, index, x, w, y):
                        raise RuntimeError("BF16 timing failed")

            def bench(index):
                samples = []
                probe(index)
                for _ in range(3):
                    a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                    a.record()
                    probe(index)
                    b.record()
                    b.synchronize()
                    samples.append(a.elapsed_time(b) * 1000 / len(weights))
                return statistics.median(samples)

            # Compare several layers exactly. Keep the original operator for every
            # unsupported or numerically different candidate, on all four devices.
            times = [bench(-1)]
            for i in range(length.item()):
                ok = all(
                    not self.call(plan, i, x, w, y) and torch.equal(y, v)
                    for w, v in zip(weights, ref, strict=True)
                )
                times.append(bench(i) if ok else float("inf"))
            results = torch.tensor(times, device=device)
            dist.all_reduce(results, op=dist.ReduceOp.MAX)
            times = results.tolist()
            best = min(range(len(times)), key=times.__getitem__)
            if times[best] < 0.97 * times[0]:
                chosen = best - 1
                self.plans[key] = (plan, chosen)
            if dist.get_rank() == 0:
                print(
                    "BF16 projection",
                    key,
                    "exact",
                    sum(t < float("inf") for t in times[1:]),
                    "of",
                    len(times) - 1,
                    "us",
                    round(times[0], 2),
                    round(times[best], 2),
                    "plan",
                    chosen,
                    flush=True,
                )
        finally:
            if chosen is None:
                self.lib.sm89_free_plan(plan)
