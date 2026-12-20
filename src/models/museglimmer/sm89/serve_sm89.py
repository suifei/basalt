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
    p.add_argument("--eager", action="store_true")
    p.add_argument("--run-gpu", action="store_true")
    args = p.parse_args()
    if args.port in (8080, 18081) or not 1024 <= args.port <= 65535 or args.context < 8192:
        p.error("choose an isolated test port and a context of at least 8192")
    if args.slots < 2 or args.budget > 3 * MAX_CONTEXT or len(set(args.alias)) != len(args.alias):
        p.error("invalid reservation, slot count or duplicate aliases")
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
    import uvicorn
    from worker import workers

    if torch.cuda.device_count() != TP:
        p.error("expose exactly four idle SM89 GPUs")
    torch.set_num_threads(4)
    media = Media(args.model, image_sources_of(hosts=args.media_host, remote_only=True))
    with workers(args) as scheduler:
        app = app_for(scheduler, media, args.alias, key)
        uvicorn.run(app, host="127.0.0.1", port=args.port, access_log=False, proxy_headers=False)


if __name__ == "__main__":
    main()
