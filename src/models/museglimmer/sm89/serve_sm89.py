"""Start the isolated SM89 candidate only with an explicit GPU flag."""

import argparse
import json
from pathlib import Path

import torch

from api import app_for, key_bytes
from media import Media
from pages import Cache, MAX_CONTEXT, PAGE
from serve.engine.image_source import image_sources_of
from weights import TP, check_config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "draft", "library", "oracle", "api-key-file"):
        p.add_argument("--" + key, required=True)
    p.add_argument("--alias", action="append", required=True)
    p.add_argument("--media-host", action="append", default=[])
    p.add_argument("--port", type=int, default=18089)
    p.add_argument("--context", type=int, default=MAX_CONTEXT)
    p.add_argument("--budget", type=int, default=2 * (MAX_CONTEXT + PAGE))
    p.add_argument("--slots", type=int, default=32)
    p.add_argument("--chunk", type=int, default=2048)
    p.add_argument("--tune-linear", action="store_true")
    p.add_argument(
        "--tiles", type=int, choices=(-1, 1, 2, 3, 4), default=-1, help="-1 benchmarks 1-4 prefill tiles"
    )
    p.add_argument("--vision", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--comm", choices=("nccl", "ipc"), default="ipc")
    p.add_argument("--ipc-cache", type=Path, default=Path("build/pcie-muse.json"))
    p.add_argument("--speculative", choices=("match", "rejection"), default="rejection")
    p.add_argument("--attention", choices=("paged", "auto"), default="auto")
    p.add_argument("--draft-temperature", type=float, default=1.0)
    p.add_argument("--adaptive", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--long-decode", action="store_true")
    p.add_argument("--verify-width", type=int, default=0, choices=(0, 4, 8, 12, 16))
    p.add_argument("--calibrate-draft", action="store_true")
    p.add_argument("--tune-kv", action="store_true")
    p.add_argument("--draft-tree", action="store_true")
    p.add_argument("--adaptive-tree", action="store_true")
    p.add_argument("--rescue-tree", action="store_true")
    p.add_argument("--eager", action="store_true")
    p.add_argument("--run-gpu", action="store_true")
    args = p.parse_args()
    if args.port in (8080, 18081) or not 1024 <= args.port <= 65535 or args.context < 8192:
        p.error("choose an isolated test port and a context of at least 8192")
    if args.slots < 2 or args.budget > 3 * MAX_CONTEXT or len(set(args.alias)) != len(args.alias):
        p.error("invalid reservation, slot count or duplicate aliases")
    if not 0.1 <= args.draft_temperature <= 3.0:
        p.error("draft temperature must be in [0.1, 3]")
    if (args.verify_width or args.calibrate_draft) and not args.long_decode:
        p.error("candidate widths and calibration require --long-decode")
    if args.long_decode and (not args.adaptive or args.speculative != "rejection"):
        p.error("dynamic decoding requires adaptive rejection sampling")
    if args.draft_tree and (not args.long_decode or args.verify_width != 8):
        p.error("the branch experiment requires single-stream width 8")
    if args.adaptive_tree and (args.draft_tree or not args.calibrate_draft or not args.long_decode):
        p.error("adaptive tree requires long decode and calibrated drafts without a fixed tree")
    if args.rescue_tree and (
        args.verify_width
        or args.adaptive_tree
        or args.draft_tree
        or not args.long_decode
        or not args.calibrate_draft
    ):
        p.error("rescue tree requires calibrated long decode without fixed widths or other tree modes")
    args.greedy = False
    check_config(Path(args.model), False)
    check_config(Path(args.draft), True)
    if not Path(args.library).is_file() or not Path(args.oracle).is_file():
        p.error("missing compiled library or CPU oracle")
    key = key_bytes(args.api_key_file)
    del args.api_key_file
    cache = Cache(args.context, args.slots, args.budget, args.chunk, True, "meta")
    print(
        json.dumps(
            dict(
                aliases=len(args.alias),
                slots=args.slots,
                chunk=args.chunk,
                tiles=args.tiles,
                tune_linear=args.tune_linear,
                vision=args.vision,
                communication=args.comm,
                attention=args.attention,
                speculative=args.speculative,
                adaptive=args.adaptive,
                draft_temperature=args.draft_temperature,
                long_decode=args.long_decode,
                verify_width=args.verify_width,
                calibrate_draft=args.calibrate_draft,
                tune_kv=args.tune_kv,
                draft_tree=args.draft_tree,
                adaptive_tree=args.adaptive_tree,
                rescue_tree=args.rescue_tree,
                context=args.context,
                kv_bytes_per_rank=cache.nbytes(),
                gpu_requested=args.run_gpu,
                cuda_initialized=torch.cuda.is_initialized(),
            )
        ),
        flush=True,
    )
    if not args.run_gpu:
        return
    if args.comm == "ipc":
        args.ipc_cache.parent.mkdir(parents=True, exist_ok=True)
    import uvicorn
    from worker import workers

    if torch.cuda.device_count() != TP:
        p.error("expose exactly four idle SM89 GPUs")
    torch.set_num_threads(4)
    media = Media(
        args.model, image_sources_of(hosts=args.media_host, remote_only=True), deferred=args.vision == "cuda"
    )
    with workers(args) as scheduler:
        app = app_for(scheduler, media, args.alias, key)
        uvicorn.run(app, host="127.0.0.1", port=args.port, access_log=False, proxy_headers=False)


if __name__ == "__main__":
    main()
