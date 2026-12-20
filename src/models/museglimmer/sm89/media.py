"""Local Muse media processing. CPU input validation, single-owner projection."""

import io
import json
import tempfile
import threading
from pathlib import Path

import torch
from PIL import Image
from safetensors import safe_open

from serve import frontend
from serve.engine.image_source import load_image, IMAGE, VIDEO
from weights import BF, H


def rgb(raw):
    with Image.open(io.BytesIO(raw)) as image:
        if image.width * image.height > 24_000_000:
            raise ValueError("image too large")
        return image.convert("RGB")


def video(raw):
    """Sample at most 32 frames. Never hand a client URL or file path to the decoder."""
    import cv2
    import numpy as np

    if raw[4:8] != b"ftyp":
        raise ValueError("expected an MP4 video")
    with tempfile.NamedTemporaryFile(suffix=".mp4") as temp:
        temp.write(raw)
        temp.flush()
        cap = cv2.VideoCapture(temp.name, cv2.CAP_FFMPEG)
        try:
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            if not (0 < n <= 200000 and 0 < fps <= 1000):
                raise ValueError("invalid video metadata")
            if cap.get(cv2.CAP_PROP_FRAME_WIDTH) * cap.get(cv2.CAP_PROP_FRAME_HEIGHT) > 4096 * 2160:
                raise ValueError("video too large")
            indices = np.linspace(0, n - 1, min(n, 32), dtype=int)
            frames = []
            for i in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
                ok, frame = cap.read()
                if not ok:
                    raise ValueError("unreadable video")
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            return np.stack(frames), dict(total_num_frames=n, fps=fps, frames_indices=indices.tolist())
        finally:
            cap.release()


def tower(folder):
    folder = Path(folder)
    from transformers import AutoConfig
    from transformers.models.muse_glimmer.modeling_muse_glimmer import (
        MuseGlimmerVisionModel,
        MuseGlimmerVisionAdapter,
        MuseGlimmerRMSNorm,
    )

    cfg = AutoConfig.from_pretrained(folder, local_files_only=True)
    vision = cfg.vision_config
    vision._attn_implementation = "sdpa"
    net = torch.nn.Module()
    with torch.device("meta"):
        net.vision_tower = MuseGlimmerVisionModel(vision)
        net.vision_adapter = MuseGlimmerVisionAdapter(cfg)
        net.vision_projection = torch.nn.Linear(cfg.projector_hidden_size, H, bias=False)
    net.vision_tower.rotary_emb = type(net.vision_tower.rotary_emb)(vision)
    net.perception_emb_norm = MuseGlimmerRMSNorm(eps=cfg.text_config.rms_norm_eps, with_scale=False)
    files = json.loads((folder / "model.safetensors.index.json").read_text(encoding="utf8"))["weight_map"]
    names = {name: files["model." + name] for name in net.state_dict()}
    weights = {}
    for shard in set(names.values()):
        with safe_open(str(folder / shard), framework="pt", device="cpu") as f:
            for name, path in names.items():
                if path == shard:
                    weights[name] = f.get_tensor("model." + name)
    net.load_state_dict(weights, strict=True, assign=True)
    return net.eval()


class Media:
    def __init__(self, folder, allowed, deferred=False):
        self.deferred = deferred
        from transformers import AutoProcessor

        self.folder = Path(folder)
        self.processor = AutoProcessor.from_pretrained(folder, local_files_only=True)
        self.tokenizer = self.processor.tokenizer
        self.allowed = allowed
        self.lock = threading.Lock()
        self.net = None

    def prepare(self, text, messages):
        parts = frontend.media_of(messages)
        if not parts:
            return self.tokenizer.encode(text, add_special_tokens=False), None
        with self.lock:
            images, videos, metadata = [], [], []
            for item in parts:
                if item["type"] == "image":
                    images.append(rgb(load_image(item["source"], self.allowed, IMAGE)))
                else:
                    if videos:
                        raise ValueError("only one video per request")
                    frames, meta = video(load_image(item["source"], self.allowed, VIDEO))
                    videos.append(frames)
                    metadata.append(meta)
            kwargs = dict(videos=videos, video_metadata=metadata, do_sample_frames=False) if videos else {}
            result = self.processor(
                text=text, images=images or None, return_tensors="pt", add_special_tokens=False, **kwargs
            )
            return result.pop("input_ids")[0].tolist(), result

    @torch.inference_mode()
    def encode(self, ids, inputs):
        if inputs is None:
            return None
        with self.lock:
            locations, parts = [], []
            for kind, token, field in (
                ("image", self.processor.image_token_id, "pixel_values"),
                ("video", self.processor.video_token_id, "pixel_values_videos"),
            ):
                if field not in inputs:
                    continue
                grid = inputs[kind + "_grid_thw"]
                rows = int(grid.prod(-1).sum()) // self.processor.image_processor.merge_size**2
                idx = (torch.as_tensor(ids) == token).nonzero().flatten()
                if rows != len(idx) or not rows:
                    raise ValueError("invalid placeholder count")
                locations.append(idx)
                parts.append((inputs[field].to(BF).contiguous(), grid))
            indices, order = torch.cat(locations).sort()
            if self.deferred:
                return indices, (parts, order)
            if self.net is None:
                self.net = tower(self.folder)
            return indices, project(self.net, (parts, order), "cpu")


def project(net, payload, device):
    """Run the tower, adapter, projection and normalization on the same device."""
    parts, order = payload
    features = []
    for pixels, grid in parts:
        v = net.vision_tower(pixel_values=pixels.to(device), grid_thw=grid.to(device))
        emb = net.perception_emb_norm(net.vision_projection(net.vision_adapter(v.last_hidden_state)))
        features.append(emb.to(BF))
    joined = torch.cat(features, 0)
    if joined.shape != (len(order), H) or not torch.isfinite(joined).all():
        raise ValueError("invalid media embedding")
    return joined.index_select(0, order.to(device)).contiguous()


class DeviceVision:
    """Rank zero owns the tower. Only projected BF16 rows cross the TP group."""

    def __init__(self, folder, rank, device):
        self.rank, self.device = rank, device
        self.saved = {}
        self.net = tower(folder).to(device) if rank == 0 else None

    def forget(self, slot):
        self.saved.pop(slot, None)

    def chunk(self, slot, packet):
        import torch.distributed as dist

        offsets, start, total, payload = packet
        stop = start + len(offsets)
        if self.rank == 0:
            if start == 0:
                features = project(self.net, payload, self.device)
                if stop < total:
                    # Bound retained device storage across concurrent long-media requests.
                    held = sum(v.nbytes for v in self.saved.values() if v.is_cuda)
                    self.saved[slot] = features if held + features.nbytes <= (512 << 20) else features.cpu()
            else:
                features = self.saved[slot]
            chunk = features[start:stop].to(self.device)
            if stop == total:
                self.forget(slot)
        else:
            chunk = torch.empty((len(offsets), H), dtype=BF, device=self.device)
        dist.broadcast(chunk, src=0)
        return torch.tensor(offsets, device=self.device), chunk
