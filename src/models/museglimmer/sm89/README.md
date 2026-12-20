# Muse Glimmer 1.5 BF16 on four SM89 GPUs

Experimental four-way BF16 backend with a loopback-only HTTP candidate. Build it separately from the
Blackwell binaries. The original single-request text benchmark ran on four L20 cards. Its timings
do not measure this paged, multi-request server. Do not promote from CPU checks or offline rates.

The backend reads BF16 safetensors directly. A four-way column split combines Q, gate, K and V in
one projection. Each rank holds eight queries and one KV head, with ranks 0/1 and 2/3 sharing logical
KV heads. Row-parallel output and down projections use tuned PCIe IPC or NCCL reductions. Local attention uses a
2,048-position mask. Global layers use 256-position pages. Local layers and the five assistant
layers use rotating page tables. Absolute RoPE positions never wrap. Reserve the request's input,
output limit and one 16-token verification block before admitting it.

The code uses Basalt's Muse residual plus norm and logits softcap kernels, the DFlash 2 selector
and its multi-slot walk. SM89 kernels fuse query/key normalization with rotation and fuse the projection
gates. PyTorch drives BF16 GEMMs and collectives. Attention uses only the external FlashAttention 2
CUDA operator from the installed vLLM wheel. No vLLM model worker or service is started.
The BF16 assistant processes a 16-token masked block. By default the server verifies a prefix of 7 or 15 guesses
per anchor. It draws from the selector distribution, accepts with min(1,p/q) and on rejection
samples from normalized positive (p-q). A full match adds one target draw. The standalone benchmark
keeps the earlier independent-match verifier. Seeds and token counters are local to each request.
Draft shards exchange 16 (score, id) pairs per prediction. Exact ties at the shortlist boundary
can change the draft. The final tokens always come from the verified target. During prefill only
the last 2,048 target states need the assistant projections. The long-context experiment below adds an optional tree.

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
  Short decode batches of 1, 2, 4, 8 and 16 can replay graphs. One active slot has additional
  graphs through 131,072 and the context ceiling. Uncaptured shapes run eagerly.
- The processor expands media placeholders on CPU. Rank zero owns the BF16 vision tower, adapter,
  projection and norm on its GPU. Only projected rows are broadcast. Unconsumed rows beyond a
  shared 512 MiB retention budget are held in host memory. Use --vision cpu for comparison.
  Use inline images or one inline MP4 sampled to at most 32 frames. Remote URLs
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

## Tuning the isolated TP group

- Set `--chunk 4096 --budget 2359808 --slots 32` for 9,218 global pages, a 25-page rolling
  cache per slot, and 20,844,904,448 bytes of BF16 KV per rank. Two maximum reservations and
  thirty 8,192-token reservations fit arithmetically. This does not predict throughput at that load.
  Check rank zero's free memory after warming graphs and a representative image before increasing it.
- `--comm ipc` requires FlashInfer with PcieIpcAllReduceWorkspace and working peer access. It
  tunes 8 through 512 power-of-two rows, verifies each sum and uses NCCL for other shapes.
  Set --ipc-cache to a writable machine-specific JSON path. Use --comm nccl to bypass IPC.
- `--attention auto` requires the 22-argument FA2 varlen_fwd schema. Contiguous KV ranges get
  exact bounds and bottom-right causal masking. Fragmented global ranges and wrapped local
  windows use paged attention. Use --attention paged to force the latter.
- `--tiles -1` compares 1 to 4 ordered prefill tiles at startup. It checks top candidates,
  then uses the fastest worst-rank time. With multiple tiles, attention updates the KV in order
  while the preceding tile's reductions run asynchronously. Small chunks stay on the direct path.
  Use --tiles 1 for comparison. Tile boundaries can change BF16 rounding and sampled continuations.
- `--speculative rejection --adaptive` probes the full block every 16 windows and shortens
  verification after eight windows averaging fewer than three accepted guesses. --no-adaptive
  fixes the width at 16. --draft-temperature only scales proposal temperature. --speculative match
  uses the legacy verifier. Compare output tokens per window and latency alongside acceptance.
  Accepted counts include verified positions even if the response ends partway through a window.
- `--tune-linear` screens cuBLASLt BF16 projections against six real weight matrices per shape.
  A plan must agree exactly on these probes on every rank and beat the worst-rank default by
  at least 3%. Other shapes use PyTorch. This is a sampled check, not a guarantee for all inputs.

## Four-L20 HTTP experiment, 2026-12-21

The same 18 uncached xhigh prompts and seeds generated 384 tokens each (53,258 input, 6,912
output including reasoning). Target temperature was 1, top-p 0.95, top-k 64. Input divides total
prompt tokens by summed time to first visible content or reasoning. Output excludes each first
token and divides the remaining tokens by summed stream durations after it. The concurrency
column counts total output tokens per wall second for a separate synchronized burst of 32 clients,
including prompt time. No workload used prefix cache hits for the speed figures.

| Configuration | Input tok/s | Output tok/s | Range per request | At least 180 | 32-client tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prior paged service, CPU vision, match | 3364.21 | 127.33 | 84.88–217.12 | 1/18 | 262.26 |
| IPC, GPU vision, rejection, adaptive, one tile | 3186.19 | 155.15 | 106.36–201.51 | 6/18 | 281.97 |
| Three tiles, fixed 16 | 5270.84 | 144.48 | 110.72–199.06 | 2/18 | 382.40 |
| Three tiles, adaptive | 5272.61 | 146.10 | 122.80–185.90 | 1/18 | 379.06 |
| Three tiles, adaptive, proposal scale 0.8 | 5270.34 | 150.24 | 120.06–173.76 | 0/18 | 374.28 |

All new runs used 4,096-token chunks, 2,359,808 global tokens, 32 slots, BF16 weights (merged
adapter), BF16 KV and the DFlash 2 assistant. The final two tested --tune-linear. No custom
matrix plan met the admission criteria. Retain --tiles 1 as a decode-oriented alternative.
The prefill goal passed on the three-tile runs. The stable single-stream output goal remains
open. These are sequential samples, not an ABBA test or evidence of model quality parity.

Repeat the server invocation above with these additional flags for the combined configuration.

~~~bash
--chunk 4096 --budget 2359808 --slots 32 --tiles 3 --comm ipc --attention auto \
    --vision cuda --speculative rejection --adaptive --draft-temperature 0.8 --tune-linear
~~~

With that configuration the 224-square green PNG request took 0.581 s and the eight-frame
red MP4 request took 0.606 s after warmup, down from 9.855 s and 9.825 s with CPU vision.
Both returned the requested color. A tool call round trip returned the injected result.
A separate deterministic retrieval request with 130,816 input tokens recovered two markers
in order. Its 4,989.92 prompt and 221.33 generated tokens/s are specific to that task.

## Long-context decoder experiment

The opt-in candidate keeps the full bidirectional proposal block. A job can vary
the number of positions passed to the verifier. It estimates the expected number
of emitted tokens from the conditional prefix survival probabilities and divides
by the median cost of each width. The last untested position in a short window
does not count as a miss. Every job starts fresh. Multi-request batches retain
the original width and temperature.

For temperature calibration the sampler scores alternatives using the overlap of
the normalized target and reweighted draft on reached positions. Only future
windows can use the new temperature. The current draw and rejection correction
always use the same proposal. The target temperature, top-k and top-p stay fixed.

The long-context attention candidate views the eight local queries per position
as rows sharing one historical KV head. A separate warp per query merges that
prefix with the causal suffix using the prefix log-sum-exp. Startup compares
the result with paged attention on shuffled pages and at bucket boundaries.
Selection uses the maximum of the four rank medians and requires a 5% margin.
Numerical agreement on these probes does not establish model-level parity.

Run `check_long_decode.py` for CPU checks. The optional scalar diagnostics count
positions reached and accepted, windows per temperature band and per-width cost
and output counts before stop truncation. They describe single-stream verification
only. Use the overall scheduler timings for actual throughput.

The long-context candidate adds `--long-decode --calibrate-draft --tune-kv`
to the combined flags. With `--long-decode`, a completed text slot with a
matching salt can grow its global page allocation. The scheduler replays the
last matching row for new logits. It allows a changed suffix only within the
sliding ring's remaining history, including earlier writes and the speculative
tail. The new prompt must reach the prior prompt length. Only idle entries can
be evicted. Multi-turn hit rates depend on the actual shared tokens and the
generation length. Long generations and media can still preclude reuse.

For a separate single-stream experiment, add `--verify-width 8 --draft-tree`.
Rebuild the shared library for the branch-aware merge ABI. Mixing a stale
library with this binding fails at startup. The fixed-width primary path has seven guesses plus an anchor. Each
of the first four edges gets one alternative. An alternate matching a sampled
rejection correction allows one more target draw. The four ranks repair the
selected KV row before the next window. Startup checks each leaf against an
independent causal replay. The request log counts all eleven guesses per window
and includes rescued tokens in the accepted total. `branch_candidates` and
`branch_hits` isolate the four extra branches. The per-position and per-width
policy counters describe only the primary path.

## Four-L20 long inputs, 2026-12-21

One paired sequential run with six synthetic xhigh fixtures (277,346 or
283,318 input tokens) used the combined configuration, temperature 1, top-p
0.95, top-k 64, seeds 3500–3505 and 1,536 generated tokens per case. Each
request used a new cache salt. The baseline used the original path in the
same experimental binary. Both configurations were single-stream.

| Configuration | Input tok/s | Output tok/s | Output range | Over 100 | Accepted / verified | ms/window |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Combined | 4214.76 | 100.84 | 71.14–163.27 | 3/6 | 7092/23170 | 42.80 |
| Long decode, calibration, tuned KV | 4215.51 | 115.84 | 86.14–175.20 | 3/6 | 6915/22903 | 34.37 |

The fourth case fell from 145.33 to 89.45 tok/s. Sampling can diverge even
with identical seeds. These results do not establish production throughput,
distributional equivalence or a stable lower bound. Paired quality testing
and an ABBA comparison remain open.

The fixed-width branch experiment ran only the first case. It measured
4235.90 input and 96.52 output tok/s, with 97 hits in 1,740 extra candidates.
The adaptive single path reached 86.14 on that case. Changing width and adding
branches together leaves their individual contributions unresolved.

In a separate cache trace, two growing turns reused 99.62% of the input
each. A same-length-or-longer tail revision reused 279,434 of 279,468 tokens.
Its first nonempty stream event took 0.454 s versus 66.754 s with a new salt.
The two greedy runs returned identical decoded text over 96 generated tokens.

## Adaptive branches on long inputs

Add `--adaptive-tree` to `--long-decode --calibrate-draft --tune-kv` on
the combined configuration for this opt-in experiment. Rebuild the library
with the matching `sm89_merge_paths` binding. The fixed tree flag and this
experiment are mutually exclusive. The default path stays unchanged.

The scheduler separately calibrates the first three proposal positions. The
third temperature also applies to the remaining suffix. At width eight, it
ranks alternatives by proposal probability times a depth discount of 0.73
per edge. Eight siblings may share parents. All ranks use the same parent
indices for positions, attention and KV repair. The scheduler credits the
observed rescue rate when comparing expected tokens per second across widths.
For this mode the temperature histogram describes the first position only.

On four L20s the same six uncached long fixtures and seeds used above produced
4,215.83 input and 106.36 output tok/s, ranging from 93.28 to 166.29. Three
passed 100 tok/s. The prior single-path configuration measured 4,215.51 and
115.84. The three previously slow cases improved together from 89.02 to 96.87
output tok/s. The other three fell from 165.79 to 117.91. Splitting by prior
speed is retrospective and does not supply a routing rule for future traffic.

Only 47 of 2,473 windows selected the tree. Of 376 extra candidates, 12 were
used. Across all widths 6,755 of 28,243 proposals were accepted. The first
position fell from 77.52% to 74.57%. Sampling paths can diverge. These two
runs do not isolate the effects of calibration, window choice and branch
selection. Retain the prior configuration for serving.

## Production request metrics

Set `BASALT_PERF_LOG` to a private, local, writable JSONL file on Linux. Leave it unset
to disable logging. Each server should own its own file. The scheduler writes one record
at the end of each inference job. It keeps five rotated backups of 16 MiB each plus the
active file, with mode 0600. Only numeric counters, durations, a completion timestamp,
a process ID and fixed status labels are allowed. No text, client identifiers, token
IDs, tool payloads, request headers or credentials are included.

Use `stop` and `length` for completed generation statistics. Count `cancel`, `full` and
`error` separately. An early client-side stop can also cancel outstanding engine work.
Rejected authentication, invalid HTTP payloads, tokenization and health requests never
become inference jobs.

- `prompt_n` excludes reused tokens. `prompt_ms` measures admission through the first
  generated token, including any on-device vision work. `queue_ms` covers scheduler
  wait through slot assignment, including binding. It excludes HTTP and tokenization.
- Aggregate prompt speed as 1,000 times total prompt_n divided by total prompt_ms.
  For decode, use total predicted_n minus one per eligible request divided by total
  predicted_ms in seconds. These rates reflect time per request, including overlap.
- `draft_acceptance` is the fraction of verified draft candidates accepted. Sum
  draft_accepted and draft_verified separately before dividing across requests.
  Missing measurements use JSON null. See tokens_per_window for actual yield.
- `concurrency_start` and `concurrency_peak` count active slots including the job.
  `decode_batch_mean` averages the batch size across that job's verification windows.
