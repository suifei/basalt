# Muse Glimmer 1.5 BF16 on four SM89 GPUs

Experimental, single-request text benchmark for the 30B checkpoint. This target builds separately from
the Blackwell binaries. It does not register a model with the HTTP server. The Linux SM89 target was
checked on four L20 cards. The benchmark is an offline measurement.

The backend reads BF16 safetensors directly. A four-way column split combines Q, gate, K and V in
one projection. Each rank holds eight queries and one KV head, with ranks 0/1 and 2/3 sharing logical
KV heads. A row split reduces the output and down projections over NCCL. Local attention uses a
2,048-position mask. The KV allocation is contiguous for short benchmarks, with one extra block
to overwrite rejected drafts safely. The benchmark accepts contexts up to 65,536 positions.

The code uses Basalt's Muse residual plus norm and logits softcap kernels, the row log probabilities
and DFlash 2 selector. SM89 kernels fuse query/key normalization with rotation and fuse the projection
gates. PyTorch drives BF16 GEMMs and collectives. Attention uses only the external FlashAttention 2
CUDA operator from the installed vLLM wheel. No vLLM model worker or service is started.
The optional BF16 assistant proposes 15 tokens per anchor. Verification uses a linear path, including
the first mismatch or a bonus token on full agreement. The target samples each conditional independently.
This implementation does not support tree verification, image input, serving, or concurrent requests.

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

## Hardware run, 2026-12-21

Four L20 cards, BF16 weights with a merged Heretic v2 adapter, BF16 KV, DFlash 2, CUDA graph,
8,192 allocated positions, default xhigh sampled decoding. Two independent batches comprised 6
and 12 distinct input and seed pairs. Across 53,258 input and 6,912 output tokens, elapsed-time
weighted input was 3,500.43 tok/s and output was 131.62 tok/s. The 18 individual decode rates
ranged from 99.06 to 204.78 tok/s. Only one case reached 180 tok/s. The run missed both goals.
The first six-prompt attempt that required termination at process-group teardown is excluded.
The rerun and the subsequent 12-prompt run both exited cleanly. These timings include sampling
and verification and exclude HTTP serialization and transport.
