"""Bindings for the four SM89 cubins. All work follows PyTorch's current stream."""

import ctypes as ct
from importlib.util import find_spec
from pathlib import Path

import torch

from weights import BF, H, V


def attention_op():
    # Load only the packaged FA2 CUDA library. No vLLM worker or model runner.
    pkg = find_spec("vllm")
    if pkg is None:
        raise ImportError("the vendored FA2 ABI is required")
    folder = Path(pkg.origin).parent / "vllm_flash_attn"
    (so,) = folder.glob("_vllm_fa2_C*.so")
    torch.ops.load_library(str(so))
    op = torch.ops._vllm_fa2_C.fwd_kvcache.default
    if len(op._schema.arguments) != 20:
        raise RuntimeError(f"unexpected FlashAttention 2 ABI: {op._schema}")
    return op


class Kernels:
    def __init__(self, library):
        lib = self.lib = ct.CDLL(str(Path(library).resolve()))
        for name, nptr, nint in (
            ("qkv", 5, 1),
            ("merge_paths", 7, 2),
            ("gate", 3, 1),
            ("residual", 5, 1),
            ("cap", 2, 2),
            ("select", 7, 2),
            ("shortlist", 7, 2),
            ("draft", 12, 2),
        ):
            fn = getattr(lib, "sm89_" + name)
            fn.argtypes = [ct.c_void_p] * nptr + [ct.c_int] * nint + [ct.c_void_p]
            fn.restype = ct.c_int
        lib.sm89_scratch.argtypes = (ct.c_int, ct.c_int)
        lib.sm89_scratch.restype = ct.c_int

    @staticmethod
    def _call(fn, tensors, *dims):
        args = [x.data_ptr() if x is not None else None for x in tensors]
        rc = fn(*args, *dims, torch.cuda.current_stream().cuda_stream)
        if rc:
            raise RuntimeError(f"{fn.__name__} failed with CUDA status {rc}")

    def qkv(self, fused, cs):
        n = len(fused)
        assert fused.is_contiguous() and fused.dtype == BF and fused.shape == (n, 2304)
        assert cs is None or (cs.dtype == torch.float32 and cs.is_contiguous() and cs.shape == (n, 128))
        q = fused.new_empty((1, n, 8, 128))
        k = fused.new_empty((1, n, 1, 128))
        v = torch.empty_like(k)
        self._call(self.lib.sm89_qkv, (fused, cs, q, k, v), n)
        return q, k, v

    def merge(self, q, k, v, history, lse, branch=0, parents=None):
        n = q.shape[1]
        assert q.shape == (1, n, 8, 128) and k.shape == v.shape == (1, n, 1, 128)
        assert history.shape == (1, n * 8, 1, 128) and lse.numel() == n * 8 and lse.dtype == torch.float32
        assert all(x.dtype == BF and x.is_contiguous() for x in (q, k, v, history))
        out = torch.empty_like(q)
        if branch > 0:
            assert parents.shape == (n - branch,) and parents.dtype == torch.int32 and parents.is_contiguous()
        self._call(self.lib.sm89_merge_paths, (q, k, v, history, lse.contiguous(), out, parents), n, branch)
        return out

    def gate(self, fused, attn=None):
        n = len(fused)
        assert fused.is_contiguous() and fused.dtype == BF
        assert fused.shape == (n, 9984 if attn is None else 2304)
        assert attn is None or (attn.dtype == BF and attn.is_contiguous() and attn.numel() == n * 1024)
        out = fused.new_empty((n, 4992 if attn is None else 1024))
        self._call(self.lib.sm89_gate, (fused, attn, out), n)
        return out

    def residual(self, x, delta, post, nxt):
        assert x.dtype == post.dtype == nxt.dtype == torch.float32
        assert x.shape == delta.shape == (len(x), H) and post.shape == nxt.shape == (H,)
        assert x.is_contiguous() and delta.is_contiguous() and post.is_contiguous() and nxt.is_contiguous()
        out = torch.empty_like(x, dtype=BF)
        self._call(self.lib.sm89_residual, (x, delta.float(), post, nxt, out), len(x))
        return out

    def cap(self, x):
        assert x.ndim == 2 and x.is_contiguous() and x.dtype == torch.float32
        y = torch.empty_like(x)
        self._call(self.lib.sm89_cap, (x, y), *x.shape)
        return y

    def select(self, logits, hidden, m, anchor):
        n = len(logits)
        assert logits.shape == (n, V) and hidden.shape == (n, 256)
        assert logits.dtype == hidden.dtype == torch.float32 and anchor.dtype == torch.int32
        assert m.pred.shape == m.succ.shape == (V, 256) and m.pred.dtype == m.succ.dtype == BF
        assert all(x.is_contiguous() for x in (logits, hidden, m.pred, m.succ, anchor))
        scratch = logits.new_empty(self.lib.sm89_scratch(n, V))
        ids = anchor.new_zeros(n)
        self._call(self.lib.sm89_select, (logits, hidden, m.pred, m.succ, anchor, ids, scratch), n, V)
        return ids

    def shortlist(self, scores, ids, hidden, m, anchor, draw=None):
        b = anchor.numel()
        n = len(scores) // b
        assert scores.shape == ids.shape == (b * n, 16) and hidden.shape == (b * n, 256)
        assert scores.dtype == hidden.dtype == torch.float32 and ids.dtype == anchor.dtype == torch.int32
        assert m.pred.shape == m.succ.shape == (V, 256) and m.pred.dtype == m.succ.dtype == BF
        assert all(t.is_contiguous() for t in (hidden, m.pred, m.succ, anchor))
        rows = scores.new_empty((b * n, 34))
        rows.view(torch.int32)[:, 2::2].copy_(ids)
        rows[:, 3::2].copy_(scores)
        out = anchor.new_empty((b, n))
        if draw is not None:
            seeds, pos, temp = draw
            assert seeds.shape == pos.shape == temp.shape == (b,)
            assert seeds.dtype == torch.int64 and pos.dtype == torch.int32 and temp.dtype == torch.float32
            assert all(t.is_contiguous() for t in draw)
            probs = scores.new_empty((b, n, 16))
            uniforms = scores.new_empty((b, n + 1, 2))
            scratch = scores.new_empty(b * (16 + n))
            self._call(
                self.lib.sm89_draft,
                (rows, hidden, m.pred, m.succ, anchor, out, scratch, seeds, pos, temp, probs, uniforms),
                n,
                b,
            )
            return out, ids.view(b, n, 16), probs, uniforms
        scratch = scores.new_empty(max(n * b, self.lib.sm89_scratch(n, 16)))
        self._call(self.lib.sm89_shortlist, (rows, hidden, m.pred, m.succ, anchor, out, scratch), n, b)
        return out
