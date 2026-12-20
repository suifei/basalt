# Muse Glimmer 1.5 BF16 on four SM89 GPUs

Experimental four-way BF16 backend with a loopback-only HTTP candidate. Build it separately from the
Blackwell binaries. The original single-request text benchmark ran on four L20 cards. Its timings
do not measure this paged, multi-request server. Do not promote from CPU checks or offline rates.

The backend reads BF16 safetensors directly. A four-way column split combines Q, gate, K and V in
one projection. Each rank holds eight queries and one KV head, with ranks 0/1 and 2/3 sharing logical
KV heads. A row split reduces the output and down projections over NCCL. Local attention uses a
2,048-position mask. Global layers use 256-position pages. Local layers and the five assistant
layers use rotating page tables. Absolute RoPE positions never wrap. Reserve the request's input,
output limit and one 16-token verification block before admitting it.

The code uses Basalt's Muse residual plus norm and logits softcap kernels, the DFlash 2 selector
and its multi-slot walk. SM89 kernels fuse query/key normalization with rotation and fuse the projection
gates. PyTorch drives BF16 GEMMs and collectives. Attention uses only the external FlashAttention 2
CUDA operator from the installed vLLM wheel. No vLLM model worker or service is started.
The optional BF16 assistant proposes 15 tokens per anchor. Verification uses a linear path, including
the first mismatch or a bonus token on full agreement. The target samples each conditional independently.
Draft shards exchange 16 (score, id) pairs per prediction. Exact ties at the shortlist boundary
can change the draft. The final tokens always come from the verified target. During prefill only
the last 2,048 target states need the assistant projections. Tree verification is unsupported.

## Build and check

Use a dedicated Python environment with Torch 2.14, safetensors, Transformers with Muse support,
and the vLLM FlashAttention 2 operator exposing the 20-argument fwd_kvcache schema. Build with
CMake 3.24+, Ninja, and a CUDA toolkit supporting sm_89. The offline checks were run on Linux using
CUDA 13.2, Torch 2.14.0+cu132 and Transformers 5.25.1. Set MODEL and DRAFT to local checkpoint
directories. No conversion or re-quantization is required. Run from the repository root.

~~~bash
src=src/models/museglimmer/sm89
lib=build-sm89/libbasalt_muse_sm89.so
CUDA_VISIBLE_DEVICES="" cmake -S "$src" -B build-sm89 -G Ninja -DCMAKE_BUILD_TYPE=Release
CUDA_VISIBLE_DEVICES="" cmake --build build-sm89 -j 3
CUDA_VISIBLE_DEVICES="" python -B "$src/check.py" --model "$MODEL" --draft "$DRAFT" --library "$lib"
~~~

The optional CPU reference test is memory intensive. Allow 150 GiB available RAM. It uses four
Gloo ranks, independent CPU operators, a real target forward, and a short assistant shape check
with a simple argmax in place of the native GPU selector. It compares the first prediction against
Transformers and writes a small oracle outside the checkout.

~~~bash
CUDA_VISIBLE_DEVICES="" python -B "$src/check.py" --model "$MODEL" --draft "$DRAFT" \
    --library "$lib" --cpu-forward --oracle "$ORACLE"
~~~

## Benchmark

PROMPTS points to a UTF-8 JSONL file with one object per line containing a prompt string and
an optional integer seed. The following command tokenizes only. It defaults to the xhigh template,
temperature 1, top-k 64 and top-p 0.95.

~~~bash
python -B "$src/bench.py" --model "$MODEL" --draft "$DRAFT" --library "$lib" \
    --oracle "$ORACLE" --prompts "$PROMPTS" --tokens 384 --context 8192
~~~

Only append `--run-gpu` on four idle SM89 cards. The benchmark requires at least 32 GiB free per
card for the short profile. It first checks the native kernels, next-token prediction, incremental KV
and greedy verification. Omit `--draft` to measure the target alone. Use `--eager` for diagnosis
without CUDA graph capture. The benchmark does not stop, restart or route traffic to any service.
The installed FA2 build needs a separate KV scatter followed by a read-only attention call. A
shorter verified prefix masks stale speculative rows. Release captured graphs before tearing down NCCL.

Report all samples. Each prefill starts with an empty logical cache and is timed from the first
forward through the host receiving the first token. Generation excludes the first token and
includes verification and device-to-host synchronization. This is a standalone wall-clock
measurement, distinct from a server's internal counters. Throughput uses total tokens divided
by total elapsed time for each phase. The acceptance gate requires at least six non-greedy
requests of at least 2,800 input and 384 generated tokens each, aggregate input at least
5,000 tok/s and each individual output rate at least 180 tok/s. Stops at EOS remain in the report.

## Prior contiguous-cache benchmark (8b170fa), 2026-12-21

Four L20 cards, BF16 weights with a merged Heretic v2 adapter, BF16 KV, DFlash 2, CUDA graph,
8,192 allocated positions, default xhigh sampled decoding. Two independent batches comprised 6
and 12 distinct input and seed pairs. Across 53,258 input and 6,912 output tokens, elapsed-time
weighted input was 3,500.43 tok/s and output was 131.62 tok/s. The 18 individual decode rates
ranged from 99.06 to 204.78 tok/s. Only one case reached 180 tok/s. The run missed both goals.
The first six-prompt attempt that required termination at process-group teardown is excluded.
The rerun and the subsequent 12-prompt run both exited cleanly. These timings include sampling
and verification and exclude HTTP serialization and transport.


## Isolated service candidate

Run from the repository root with the upstream Python serve package and data/flags.toml available.
Use the same Python dependencies as the benchmark, plus FastAPI, Uvicorn, Pillow, Tokenizers,
TorchVision, OpenCV for MP4 input, and httpx for the CPU test client. The key file must contain
one key, be a regular file and have no group or other access. Repeat --alias for every accepted ID.
The server reads aliases as a single equivalence set, with no implicit length changes.

~~~bash
export PYTHONPATH="$PWD"
CUDA_VISIBLE_DEVICES="" python -B "$src/check_api.py" "$MODEL"
CUDA_VISIBLE_DEVICES="" python -B "$src/check.py" --model "$MODEL" --draft "$DRAFT" \
    --library "$lib" --media-forward
python -B "$src/serve_sm89.py" --model "$MODEL" --draft "$DRAFT" --library "$lib" \
    --oracle "$ORACLE" --api-key-file "$KEY_FILE" --alias "$MODEL_ID" --alias "$COMPAT_ID"
~~~

The last command checks the plan only. Add `--run-gpu` only for an isolated hardware test.
The candidate binds 127.0.0.1 on port 18089 by default. It never starts a proxy, stops another
process or changes a running service. It requires four idle SM89 GPUs with at least 40 GiB free
each at startup. First verify eager mode if CUDA graph capture fails. Stop on any parity failure.

- The default plan allows 1,048,576 tokens per sequence including output. The 8,194-page global
  pool fits two maximum reservations or up to 32 shorter active requests. The 39 local and five
  assistant layers reserve 17 pages per slot with 2,048-token chunks. The KV tensors require
  17,455,906,816 bytes per GPU. This excludes weights, RoPE, sampling, graphs and runtime scratch.
  These are layout bounds. Actual memory, queueing, long-context accuracy and speed require GPU tests.
- One round-robin prefill chunk alternates with one batched verification of all decoding slots.
  A request cannot consume another's reservation. Waiting is FIFO. An older long request can
  delay smaller jobs. Finished text slots can reuse a whole matching prompt prefix with the
  same cache salt if the sliding state still fits. Images and videos always bypass reuse.
  Short decode batches of 1, 2 and 4 can replay graphs. Longer sequences and other sizes run eagerly.
- The CPU vision tower reads the checkpoint's BF16 tensors directly. The processor expands media
  placeholders before counting. The TP ranks scatter the projected embeddings into their own
  prefill chunks. Use inline images or one inline MP4 sampled to at most 32 frames. Remote URLs
  need explicit --media-host entries. Local client file paths are disabled.
- The service uses Basalt's Glimmer parser and API serializers. It supports Chat Completions,
  single-prompt Completions, stateless Responses, Messages, Messages token counts, tokenize,
  detokenize, models and SSE. Use Bearer or x-api-key except for health. Tools are returned to
  the caller, never executed. Named tool prompts are not grammar-enforced. These routes do not
  imply support for every optional field. Only one choice, top-k 1 through 64, temperature 0
  through 2 and top-p (0,1] are supported. Non-default penalties and logprobs are unsupported.
- The CPU API test scripts the token source. It exercises auth, real templates, real vision
  processing, typed tool arguments, SSE, isolation, cancellation, queueing and full-capacity
  address plans. The separate CPU media forward uses the real BF16 model and independent
  Transformers reference. Neither validates native GPU execution, generated tool quality,
  one-million-token attention or performance.

Before promotion, verify model identities, rejected credentials, arithmetic, image and video
answers, tool arguments, streamed events, concurrent isolation and cancellations on real GPUs.
Compare the same uncached prompts and seeds over HTTP. Record per-request time to first visible
token, prompt and generated tokens per second, minimum single-stream rate, queue time, batch
throughput, EOS and memory high water marks. Measure full-length capacity separately.
