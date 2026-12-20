"""Muse BF16 checkpoint slicing. Dry-run validates every tensor using only safetensors headers."""
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace as Ns
import json

import torch
from safetensors import safe_open

H, F, V, D, TP = 6656, 19968, 202048, 128, 4
TAPS = (1, 13, 25, 37, 49)
BLOCK = 16
MASK = 201818
BF = torch.bfloat16


def bounds(rank, heads):
    if not 0 <= rank < TP or heads not in (2, 8, 32):
        raise ValueError("invalid rank or head count")
    start = rank * heads // TP
    return start, start + max(1, heads // TP)


def check_config(folder, draft):
    config = json.loads((folder / "config.json").read_text(encoding="utf8"))
    cfg = config if draft else config["text_config"]
    expected = dict(max_position_embeddings=1048576, hidden_size=H, intermediate_size=F, vocab_size=V, head_dim=D,
                    num_attention_heads=32, num_key_value_heads=8 if draft else 2,
                    num_hidden_layers=5 if draft else 52, sliding_window=2048,
                    rms_norm_eps=1e-5, attention_bias=False, hidden_act="silu")
    if not draft:
        expected.pop("hidden_act")
        expected.update(hidden_activation="silu", post_norm_eps=1e-8, qk_scale_factor=3.87,
                        output_multiplier=0.19611613513818404, final_logit_softcapping=20.,
                        layer_rope_theta=[500000., 500000., 500000., 0] * 13,
                        layer_types=(["sliding_attention"] * 3 + ["full_attention"]) * 13)
    else:
        expected["layer_types"] = ["sliding_attention"] * 5
        d = cfg["dflash_config"]
        if (d["block_size"], d["mask_token_id"], tuple(d["target_layer_ids"]),
            d["conv_kernel_size"], d["conv_group_size"], d["selector_rank"],
            d["selector_top_k"], d.get("input_embedding_scale", 1)) != (16, MASK, TAPS, 2, 16, 256, 16, 1):
            raise ValueError("incompatible DFlash 2 checkpoint")
    expected["rope_parameters"] = dict(rope_theta=500000., rope_type="default")
    for k, v in expected.items():
        if cfg.get(k) != v:
            raise ValueError(f"unsupported {k}={cfg.get(k)}")


def load(folder, rank, device, draft=False):
    folder = Path(folder).resolve()
    check_config(folder, draft)
    prefix = "" if draft else "model.language_model."
    mapping = {} if draft else json.loads(
        (folder / "model.safetensors.index.json").read_text(encoding="utf8"))["weight_map"]
    weights = Ns(layers=[])
    files, seen = {}, set()
    with ExitStack() as stack:
        def get(name, shape, part=None, fp32=False):
            path = folder / ("model.safetensors" if draft else mapping[name])
            if path.parent.resolve() != folder:
                raise ValueError("weight shard outside checkpoint")
            if path not in files:
                files[path] = stack.enter_context(safe_open(str(path), framework="pt", device="cpu"))
            view = files[path].get_slice(name)
            if tuple(view.get_shape()) != shape or view.get_dtype() != "BF16":
                raise ValueError(f"{name} requires BF16 {shape}")
            seen.add(name)
            if device == "meta":
                t = torch.empty(shape, device=device, dtype=BF)
                return (t if part is None else t[part]).to(torch.float32 if fp32 else BF).contiguous()
            raw = view[:] if part is None else view[part]
            return raw.to(device=device, dtype=torch.float32 if fp32 else BF).contiguous()

        def shard(name, rows, cols, axis=0):
            step = (rows, cols)[axis] // TP
            s = slice(rank * step, (rank+1) * step)
            return get(name, (rows, cols), s if axis == 0 else (slice(None), s))

        if draft:
            weights.fc = get("fc.weight", (H, H*5))
            weights.hidden = get("hidden_norm.weight", (H,), fp32=True)
            weights.sel = get("candidate_selector.hidden_projection.weight", (256, H))
            weights.pred, weights.succ = [
                get("candidate_selector." + key + "_codebook", (V, 256))
                for key in ("predecessor", "successor")]
        else:
            weights.emb = get(prefix+"embed_tokens.weight", (V, H))
            weights.head = shard("lm_head.weight", V, H)
        weights.norm = get(prefix+"norm.weight", (H,), fp32=True)
        for layer in range(5 if draft else 52):
            p = f"{prefix}layers.{layer}."
            a = p + "self_attn."
            w = Ns()
            kv = 8 if draft else 2
            lo, hi = bounds(rank, kv)
            q = shard(a+"q_proj.weight", 4096, H)
            kk, vv = [get(a+x+"_proj.weight", (kv*D,H), slice(lo*D,hi*D)) for x in ("k","v")]
            if draft:
                w.kv = torch.cat((kk, vv))
                w.qkv = torch.cat((q, w.kv))
                w.qn, w.kn = [get(a+x+"_norm.weight", (D,), fp32=True) for x in ("q","k")]
                for kind in ("attention_conv", "mlp_conv"):
                    setattr(w, kind, (get(p+kind+".kernel_projection.weight", (1664, H)),
                                      get(p+kind+".base_kernel", (2,2,H))))
            else:
                w.qkv = torch.cat((q, shard(a+"gate_proj.weight", 4096, H), kk, vv))
            w.o = shard(a+"o_proj.weight", H, 4096, 1)
            w.gu = torch.cat([shard(p+"mlp."+x+"_proj.weight", F,H) for x in ("gate","up")])
            w.down = shard(p+"mlp.down_proj.weight", H,F,1)
            def norm(name):
                v = get(p+name+"_layernorm.weight", (H,), fp32=True)
                return v if draft else 1.0 + v
            w.pre = norm("input")
            w.post = norm("post_attention")
            if not draft:
                w.mid = norm("pre_feedforward")
                w.end = norm("post_feedforward")
            weights.layers.append(w)
        weights.num_tensors = len(seen)
    return weights
