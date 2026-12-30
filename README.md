<p align="center">
  <img src="assets/social-preview.png" alt="NemoChonk-Volta: dedicated Volta (sm_70) inference engine for Mistral 5 Nano, 2x Tesla V100" width="100%">
</p>

# nemochonk-volta

**nemochonk-volta** is a dedicated NVIDIA Volta (`sm_70`) inference engine for **Mistral 5 Nano**
(`NemoChonk-Nano-95B-A7B-Preview`), a 95B-parameter Mixture-of-Experts model with about 6.7B active
parameters per token. It is written for one model on one GPU generation, so the weights, kernels and
memory layout are all tuned for **2x NVIDIA Tesla V100 32 GB**.

The engine lives in `fn/nemochonk/`. It builds against a small slice of MIT-licensed code borrowed from
Chinook / FNFL (the GGUF reader in `fn/borrowed/`) and from llama.cpp/ggml (the tokenizer and the CPU
GGUF/ggml base library). It does not use the ggml CUDA backend.

## Hardware

- **GPUs:** 2x NVIDIA Volta, compute capability 7.0 (`sm_70`), 32 GB each (Tesla V100 32 GB / PG500-216).
  Other GPU architectures are not supported.
- **Layout:** tensor parallel across the two cards (TP=2). Every heavy weight matrix is split across both
  V100s, with PCIe peer-to-peer (P2P) transfers between them. Without P2P the engine falls back to
  host-staged transfers, which is slower.
- **Optional third card:** the parity/benchmark tool accepts `--kv-gpu <id>`, which moves the KV and
  indexer caches onto a third V100. The default is the 2-GPU mode, and the server runs in 2-GPU mode.
- **VRAM (2-GPU mode, trunk + MTP):** peak about 29.2 GiB per card at 128K context, 30.7 GiB at 256K and
  31.7 GiB at 352K (of 31.73 GiB). With `--kv-gpu`, the two compute cards peak at about 27.7 GiB each
  regardless of context length, and at 1M the KV card holds about 11.6 GiB.
- **Toolchain used for development:** Linux x86_64, CUDA Toolkit 12.8, GCC/G++ 13, CMake 3.23 or newer.

## Features

- **Depth-3 MTP speculative decoding.** The model's multi-token-prediction head (`blk.40`) drafts up to 3
  tokens, which are verified in one batch. Verification is exact, so greedy output is identical to
  running without MTP.
- **Sparse indexer attention.** 8 of the 40 trunk layers (plus the MTP block) use DeepSeek-style
  lightning-indexer attention. The indexer picks the top 2,048 tokens, and the selection is
  deterministic, so results don't depend on GPU scheduling order. The other 32 layers are gated
  delta-product (GDP) linear-attention layers.
- **Long context up to 1M tokens.** The model is trained for 1,048,576 tokens. On 2x V100 32 GB the
  engine has been run up to a 352,000-token prompt; 1M context has been run with the KV and indexer
  caches moved to a third V100 (`--kv-gpu`, see below). If `max_ctx` does not fit in GPU memory, loading
  fails with a clear out-of-memory error instead of running.
- **Prefix cache.** The server reuses the KV cache and 512-aligned recurrent-state checkpoints of a
  repeated prompt prefix, so a follow-up turn skips most of the prefill. Cached output is byte-identical
  to a cold prefill. It is on by default (`--no-prefix-cache` turns it off).
- **OpenAI-compatible server** (`fnfl-nemochonk-server`) with `/v1/chat/completions` (including streaming,
  tools and `reasoning_effort`), `/v1/completions`, `/v1/models` and `/health`.
- **Lossless parity testing** (`fnfl-nemochonk-parity`). It compares greedy output against a reference and
  checks MTP-on against MTP-off token by token. It also runs prefill, decode and long-context needle
  benchmarks. `fnfl-nemochonk-test` runs single-GPU kernel tests.

## Performance

Measured on Tesla V100 32 GB (PG500-216) with the trunk + MTP loaded and depth-3 MTP on, unless noted.
The numbers are from the performance work on top of the initial release (`00508ea`) and the later prefill
update, measured on physical GPUs 1-2 (TP=2), with physical GPU 0 as the third card for `--kv-gpu` runs.

### Prefill and decode vs the initial release

| Test | Initial release (`00508ea`) | Previous (`1f7174f`) | Current (default) | Setup |
| --- | --- | --- | --- | --- |
| pp512 prefill | 1,494 tok/s | 1,889 tok/s | 2,502 tok/s | Parity tool, `--bench-pp` |
| pp4096 prefill | 1,428 tok/s | 2,754 tok/s | 2,988 tok/s | Parity tool, `--bench-pp` |
| pp16384 prefill | 1,293 tok/s | 2,398 tok/s | 2,498 tok/s | Parity tool, `--bench-pp` |
| 8K long-context prefill | 1,300 tok/s | 2,304 tok/s | 2,437 tok/s | Parity tool, `--bench-longctx 8192` |
| Greedy MTP decode, 512 / 4K / 16K context | about 123 / 88 / 89 tok/s | about 124 / 89 / 89 tok/s | about 124 / 89 / 89 tok/s (unchanged by the prefill update) | Parity tool, `tg128` |
| Greedy MTP decode at 8K | 120.7 tok/s | 118.4 tok/s | 118.7 tok/s (unchanged by the prefill update) | Parity tool, long-context benchmark |
| Server decode, temperature 1.0, top_p 0.95 | 63.2 tok/s | 88.7-95.2 tok/s | not re-measured | OpenAI server |

The earlier prefill gains came from Volta Tensor Core (WMMA) kernels for the MXFP4 MoE, the GDP prefill
(chunkwise WY form) and the MQA attention (flash-style), plus a larger prefill batch (2,048 tokens).
The previous-column numbers were re-measured in the same session as the current ones (pp512 varies by
about 10% between runs, so treat small pp512 differences with care).
Sampled server requests used to fall back to plain decoding without MTP. They now use MTP with
lossless speculative rejection sampling, which keeps the output distribution of ordinary sampling.
Greedy decode is essentially unchanged by the prefill work. The later decode update
(December 29, 2026, below) speeds it up.

Greedy MTP decoding was rechecked against MTP-off after these changes: 64/64 tokens identical at 8K and at 64K
(`--bench-longctx N --longctx-lossless`).

### Prefill update: faster MXFP4 MoE kernels and overlap

The current default adds three prefill changes, all on by default:

- **MXFP4 MoE prefill kernel with a GPU tile plan.** A small planning kernel on the GPU splits each
  expert's token rows into M16, M32 or M64 tiles, so experts with few tokens no longer run mostly
  empty 128-row tiles. The tiles are computed with native Volta `mma.sync.m8n8k4` Tensor Core
  instructions on 128-wide N tiles, and each MXFP4 weight tile is dequantized once and reused across
  the tile's rows. The separate deterministic reduce over the top-10 experts is kept, so the MoE output
  does not depend on atomic ordering. `NEMOCHONK_MOE_MMA=0` goes back to the earlier WMMA MoE kernels.
- **Dual-stream overlap in the MoE layers.** In the 36 MoE layers the routed-expert branch reads the
  residual from before attention, so it does not depend on attention/GDP, the attention all-reduce or
  the shared expert. It now runs on a second, low-priority stream while those run on the main stream.
  The results are joined before the MoE all-reduce, and the math is unchanged.
- **Cheaper conversions.** The Q8_0 to FP16 dequant and the FP32 to FP16 conversion before the cuBLAS
  GEMMs are vectorized, one repeated conversion is skipped, and GEMM batch sizes are padded to a
  multiple of 8 for the Tensor Cores.

An optional **FP16 P2P all-reduce** (`NEMOCHONK_PF_AR_FP16=1`) sends the prefill all-reduce payload as
FP16 with a double-buffered, single-barrier exchange. It is off by default because it is not
bit-exact (see Numerical precision).

The ideas of sizing expert tiles to the token count, planning tiles on the GPU and overlapping
independent work on a second stream were inspired by the published work of
[IKISUGI](https://github.com/kuraneko1/IKISUGI) and [Strata](https://github.com/Niko1221/Strata); the
implementation here is our own.

Measured on 2x V100 (TP=2), parity tool, defaults unless noted:

| Prefill test | Previous (`1f7174f`) | Current default (bit-exact vs previous) | FP16 all-reduce opt-in |
| --- | ---: | ---: | ---: |
| pp512 | 1,889 tok/s | 2,502 tok/s (1.32x) | 2,742 tok/s (1.45x) |
| pp4096 | 2,754 tok/s | 2,988 tok/s (1.09x) | 3,315 tok/s (1.20x) |
| pp16384 | 2,398 tok/s | 2,498 tok/s (1.04x) | 2,748 tok/s (1.15x) |
| 8K long-context | 2,304 tok/s | 2,437 tok/s (1.06x) | 2,654 tok/s (1.15x) |
| 64K long-context | 2,103 tok/s | 2,175 tok/s (1.03x) | 2,365 tok/s (1.12x) |

The prefill update leaves decode unchanged: greedy `tg128` about 124 / 89 / 89 tok/s at 512 / 4K / 16K context, greedy MTP
about 115 tok/s at 512 and 93 tok/s at 4K, and MTP decode at 64K about 109 tok/s.

### Decode update (December 29, 2026)

Five changes to decode are now on `main`, all bit-exact:

- **MTP P2P sentinel fix** ([#1](https://github.com/theMadCatter/NemoChonk-Volta/pull/1)). `nemochonk_mtp.cu` defined its own P2P sentinel (`0xDEADBEEF`), which shadowed the shared one, so the MTP verify4 greedy sync could treat a freshly initialized ring slot as arrived data. In a load test, MTP diverged from greedy decode in 72 of 100 runs before the fix and in 0 of 200 runs after it.
- **Parallel top-k reduce** ([#2](https://github.com/theMadCatter/NemoChonk-Volta/pull/2)): +6.95% decode. The serial scan that finds the bin holding the k-th score is split across the block.
- **Two-stage MQA attention** ([#3](https://github.com/theMadCatter/NemoChonk-Volta/pull/3)): +10.17% decode. Decode and verify4 attention scores are computed in parallel, then accumulated in the original order.
- **MoE verify4 slot grid** ([#4](https://github.com/theMadCatter/NemoChonk-Volta/pull/4)): +3.63% decode. The verify4 MXFP4 MoE grids are sized by the routed slots instead of all 512 experts. This affects MTP verify only.
- **Indexer grid cap** ([#5](https://github.com/theMadCatter/NemoChonk-Volta/pull/5)): +4.77% decode, measured on top of the other three. The lightning-indexer grid is capped and each block strides over positions, so a large `max_ctx` no longer launches mostly empty blocks.

The Thermite Judge measured the four kernel fixes together at +28.31% decode at 1M max-ctx
(p=3.8e-8), bit-exact. On the live engine on 3x V100 (TP=2 plus a KV GPU, 1M max-ctx), greedy decode
went from 82.7 to 101.6 tok/s and MTP decode from 113.4 to 151.1 tok/s, with the logit hash unchanged.
The decode figures in the tables above and below were measured before this update and have not been
re-run.

An FP16 all-reduce was left out because it is not bit-exact (KLD 0.00084 against the default FP32
all-reduce).

### Long context

Parity tool, `--mtp --draft-k 3 --bench-longctx N`, `max_ctx = N + 2048`. The needle is the
`COBALT-V100-7394-NEBULA` retrieval check. "Near start" is the default placement (around tokens 20-50).

| Prompt tokens | Setup | Prefill time | Prefill | MTP decode (`tg128`) | Acceptance | Peak free VRAM per compute card | Needle |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 65,536 | 2 GPUs | 31.2 s | 2,104 tok/s | 107.5 tok/s | 45% | 3.26 GiB | found, near start |
| 131,072 | 2 GPUs | 67.7 s | 1,937 tok/s | 111.8 tok/s | 53% | 2.53 GiB | found, near start |
| 200,000 | 2 GPUs | 111.7 s | 1,790 tok/s | 104.1 tok/s | 51% | 1.75 GiB | found, near start |
| 262,144 | 2 GPUs | 156.3 s | 1,677 tok/s | 97.3 tok/s | 50% | 1.06 GiB | found, near start |
| 262,144 | 2 GPUs | 156.1 s | 1,679 tok/s | 97.4 tok/s | 50% | 1.06 GiB | found, 50% depth |
| 262,144 | 2 GPUs | 155.9 s | 1,681 tok/s | 92.2 tok/s | 46% | 1.06 GiB | found, 90% depth |
| 320,000 | 2 GPUs | 201.9 s | 1,585 tok/s | 99.3 tok/s | 56% | 0.41 GiB | found, near start |
| 352,000 | 2 GPUs | 228.8 s | 1,538 tok/s | 101.3 tok/s | 59% | 0.05 GiB | found, near start |
| 368,000 | 2 GPUs |  | does not fit: loading fails with an out-of-memory error | | | 0 | |
| 131,072 | 3 GPUs, `--kv-gpu` | 64.3 s | 2,039 tok/s | 90.8 tok/s | 46% | 4.06 GiB | found, near start |
| 524,288 | 3 GPUs, `--kv-gpu` | 321.6 s | 1,630 tok/s | 94.4 tok/s | 73% | 4.06 GiB | found, near start |
| 1,000,000 | 3 GPUs, `--kv-gpu` | 757.2 s | 1,321 tok/s | 72.5 tok/s | 71% | 4.06 GiB | found, near start |
| 1,000,000 | 3 GPUs, `--kv-gpu` | 757.0 s | 1,321 tok/s | 74.4 tok/s | 73% | 4.06 GiB | found, 50% depth |
| 1,000,000 | 3 GPUs, `--kv-gpu` | 757.6 s | 1,320 tok/s | 60.6 tok/s | 54% | 4.06 GiB | found, 90% depth |

The rows from 128K up were measured before the prefill update and were not re-run. At 64K the current
default measures 2,175 tok/s (30.1 s), and 2,365 tok/s (27.7 s) with the FP16 all-reduce opt-in; the
needle was found and MTP-on matched MTP-off 64/64 in both cases. The MTP decode figures in this table
are from before the December 29, 2026 decode update.

The 2-GPU limit is VRAM. Each card holds the TP=2 weights plus its share of the caches and prefill
workspace, and the per-token caches (8 DSA layers plus the MTP block, KV and indexer K, plus indexer
score buffers) grow with `max_ctx`. At 352K only about 0.05 GiB per card is left at peak, and 368K
runs out. Moving the KV and indexer caches to a third card (`--kv-gpu`) frees that memory on the
compute cards, which is how 512K and 1M fit. Decode with `--kv-gpu` is somewhat slower at 128K
(90.8 vs 111.8 tok/s).

### Numerical precision

The Tensor Core prefill paths are not bit-exact against the initial release. In the 16K parity check
the last token is 1032, where the earlier kernels gave 1048. For bit-exact results, turn the three
Tensor Core paths off:

```bash
NEMOCHONK_MOE_WMMA=0 NEMOCHONK_GDP_WY=0 NEMOCHONK_MQA_WMMA=0 ./build/bin/fnfl-nemochonk-parity ...
```

The bit-exact fallback still runs pp4096 at 2,005 tok/s.

The prefill update keeps the default path bit-exact against the previous version (`1f7174f`): the
full-vocabulary logits after prefill were identical (0 differing values out of 262,144) for 64, 512,
2,048 and 4,096-token prompts. The FP16 all-reduce opt-in is not bit-exact: logits moved by up to about
0.44 (mean about 0.04-0.06), and at 2,048 tokens the top-1 token changed where the top two logits were
almost tied (margin 0.003). It also slightly changes MTP acceptance. Use it only when a small chance of
different output on near-ties is acceptable.

### Multi-slot serving (greedy stage)

`fnfl-nemochonk-server --kv-gpu <id> --slots 4 --max-ctx 262144` serves up to four requests at once, each
with its own `--max-ctx` context. The default is `--slots 1`, which keeps the single-request path unchanged.

- Each slot has its own KV and indexer caches, GDP recurrent state and prefix cache. A new request goes to the
  idle slot with the longest reusable prefix.
- Active slots decode together in one batched pass. Weight-sharing work uses the bit-exact verify kernels;
  GDP, KV append, indexer and attention use per-row copies of the single-sequence kernels. Every slot's greedy
  output is token-identical to running that request alone.
- A lone request uses the original single-sequence decode path.
- While one request is being prefilled, the other slots keep decoding between groups of prefill layers.
  Prefill chunk sizes are unchanged.
- MTP is disabled when `--slots` is greater than 1. Requests with temperature above 0 are sampled per slot.
- `/health` reports `slots`, `busy_slots` and `queued`, and `/slots` lists each slot's state.
- `fnfl-nemochonk-multislot --model <gguf> --corpus <text>` checks parity and measures throughput.

Greedy decode on three V100s (TP=2 plus `--kv-gpu`), 4 x 256K slots, tok/s per request / aggregate:

| Context | 1 slot | 2 slots | 3 slots | 4 slots |
| --- | --- | --- | --- | --- |
| 512 | 117.2 | 97.7 / 195.5 | 90.6 / 271.7 | 81.6 / 326.4 |
| 4,096 | 96.1 | 81.0 / 162.0 | 73.0 / 218.9 | 65.5 / 262.1 |
| 16,384 | 95.3 | 78.4 / 156.8 | 70.3 / 210.8 | 62.8 / 251.2 |

A mixed batch of 240K, 20K, 5K and 700-token contexts decodes at 59.8 tok/s per request (239.4 aggregate).
The batched indexer uses a capped, strided grid so that shorter slots do not pay for the longest one.

### Environment flags and options

| Flag | Default | Effect |
| --- | --- | --- |
| `NEMOCHONK_MOE_WMMA=0` | on | Use the bit-exact MXFP4 MoE prefill kernels instead of the WMMA ones |
| `NEMOCHONK_GDP_WY=0` | on | Use the earlier GDP Householder prefill instead of the chunkwise WY Tensor Core path |
| `NEMOCHONK_MQA_WMMA=0` | on | Use the earlier MQA prefill attention instead of the flash-style WMMA kernel |
| `NEMOCHONK_MOE_MMA=0` | on | Use the earlier WMMA MXFP4 MoE prefill kernels instead of the `mma.sync` kernels with the GPU tile plan |
| `NEMOCHONK_PF_OVERLAP=0` | on | Run the routed MoE branch in sequence instead of overlapping it with attention/GDP, the attention all-reduce and the shared expert |
| `NEMOCHONK_PF_AR_FP16=1` | off | Opt in to the FP16 P2P all-reduce for prefill (faster, not bit-exact; see Numerical precision) |
| `NEMOCHONK_PF_AR_DB=0/1` | follows FP16 | Double-buffered single-barrier all-reduce. Default on only when `NEMOCHONK_PF_AR_FP16=1`; it gave no gain for FP32 |
| `NEMOCHONK_NEEDLE_DEPTH=<0..100>` | unset | Parity tool only: put the long-context needle at that depth (percent) in the prompt. Unset keeps it near the start |
| `--kv-gpu <id>` | off | Parity tool only: put the KV and indexer caches on a third V100 (index within `CUDA_VISIBLE_DEVICES`) |
| `--slots <N>` | 1 | Server only: concurrent request slots (1-4), each `--max-ctx` long. Needs `--kv-gpu`; disables MTP |
| `NEMOCHONK_MS_INTERLEAVE=<x>` | 1.0 | Multi-slot only: decode time given per unit of prefill time while both run. 0 turns interleaving off |
| `NEMOCHONK_GPU0_BOOST=0` | on | Turn off the KV-GPU boost keeper (only used with `--kv-gpu`) |

If `max_ctx` is too large for GPU memory, `load()` or the MTP load fails and the tool exits with a
message such as `MTP load failed: out of GPU memory for max_ctx=...`. The long-context benchmark also
refuses a prompt that does not fit in `max_ctx`.

**GPU0 boost keeper (125K decode fix):** with a faster prefill, the KV/indexer card can be too lightly loaded
to raise its clock to full boost before decode starts, which left 125K decode at about 88 tok/s. A low-priority
background kernel now keeps that card busy during prefill, and a short warm-up runs before decode if the card
has gone idle, so 125K decode is back to about 91 tok/s. It only applies when the KV cache is on a separate
GPU (`--kv-gpu`). Set `NEMOCHONK_GPU0_BOOST=0` to turn it off.
Tuning knobs (defaults in parentheses): `NEMOCHONK_GPU0_BOOST_IDLE_MS` (1000), `NEMOCHONK_GPU0_BOOST_WARM_MS`
(1000), `NEMOCHONK_GPU0_BOOST_GAP_US` (2000), `NEMOCHONK_GPU0_BOOST_ITERS` (20000),
`NEMOCHONK_GPU0_BOOST_BLOCKS` (80), and `NEMOCHONK_GPU0_BOOST_LOG=1` to print its decisions to stderr.

### Remaining bottlenecks

From an Nsight Systems profile of prefill after these changes, the largest shares of GPU kernel time are:

- the MXFP4 MoE WMMA up and down kernels, about 29% together (before the prefill update);
- cuBLAS Tensor Core GEMMs, about 15%;
- the GDP WY prep and recurrence kernels, about 15% together;
- P2P allreduce waits, about 7%. Counting the P2P transfers as well, the TP=2 all-reduce takes roughly
  a quarter of prefill time, which is why sending it as FP16 helps;
- the DSA indexer (exact refine and top-k), about 8%.


### Other V100 engines

Other projects run the same model on 2x V100. Their numbers below are the ones published by those
projects, not measured here, and setups and test conditions differ, so treat the comparison as rough.

| Engine | Prefill | Decode | Notes |
| --- | --- | --- | --- |
| nemochonk-volta (this repo) | 2,988 tok/s (pp4096), 2,437 tok/s (8K long-context); 3,315 and 2,654 tok/s with the FP16 all-reduce opt-in | about 124 tok/s greedy MTP at 512 context, 118 tok/s at 8K (before the Dec 29, 2026 decode update) | TP=2 |
| [Project Maya](https://github.com/mw00/project-maya) | 2,580 tok/s at 2K, 2,885 tok/s at 8K | 124.3 tok/s | TP=2 |
| [ninfer TP2](https://github.com/odyssey1794/ninfer-all-nemochonk-tp2) | 2,609 tok/s | 115.1 tok/s | TP=2 |
| [IKISUGI](https://github.com/kuraneko1/IKISUGI) | 4,499 tok/s | 103.4 tok/s | Volta fork of [Strata](https://github.com/Niko1221/Strata), layer split |

On prefill, this engine is ahead of ninfer's published 2,609 tok/s and ahead of Maya at 2K, while Maya
is ahead at 8K (2,885 vs 2,437 tok/s; 2,654 tok/s with the FP16 opt-in, still below Maya). IKISUGI's
published prefill (4,499 tok/s) is well ahead. On
decode, this engine is close to Maya and ninfer and ahead of IKISUGI's published 103.4 tok/s.

<p align="center">
  <img src="assets/model-card.png" alt="NemoChonk-Volta model card: 95B MoE with about 6.7B active per token, 2x V100, 1M token context, decode and performance highlights" width="600">
</p>

## Build and run

Full instructions, including how to get and convert the model weights, are in
[QUICKSTART.md](QUICKSTART.md). In short:

```bash
git clone https://github.com/theMadCatter/NemoChonk-Volta nemochonk-volta
cd nemochonk-volta
cmake -S . -B build \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc \
    -DCMAKE_CUDA_ARCHITECTURES=70 \
    -DGGML_CUDA=OFF
cmake --build build -j

export NEMOCHONK_MODEL_DIR=/path/to/models
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0,1
./build/bin/fnfl-nemochonk-server \
    --model "$NEMOCHONK_MODEL_DIR/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-Q8_0.gguf" \
    --mtp-path "$NEMOCHONK_MODEL_DIR/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf" \
    --gpus 0,1 --max-ctx 131072 --draft-k 3 \
    --host 127.0.0.1 --port 8099
```

The server listens on localhost by default and has no API-key option, so keep it on 127.0.0.1 or put it
behind your own authenticated proxy.

## Repository layout

| Path | Contents |
| --- | --- |
| `fn/nemochonk/` | The nemochonk-volta engine: loader, Volta kernels, prefill, MTP, and kernel tests |
| `fn/borrowed/` | GGUF reader borrowed from Chinook / FNFL |
| `fn/fnfl.h`, `fn/cache_settings.h` | Engine interface header and cache settings |
| `tools/fnfl-nemochonk-server/` | OpenAI-compatible server |
| `tools/fnfl-nemochonk-parity/` | Parity checks and benchmarks |
| `tools/fnfl-nemochonk-multislot/` | Multi-slot parity checks and throughput benchmarks |
| `src/`, `ggml/`, `include/` | llama.cpp tokenizer and ggml CPU base library |
| `vendor/` | cpp-httplib and nlohmann/json |
| `ARCHITECTURE.md` | Model architecture and tensor layout notes |
| `LONGCTX_NOTES.md` | Long-context measurements, including the earlier 128K/256K runs |

## License

The nemochonk-volta additions (Copyright (c) 2026 Chris / KD0CQ - TheMadCatter) are licensed
under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE), `SPDX-License-Identifier: LicenseRef-MITNC-1.0`.
MITNC-1.0 is the MIT terms for everyone except Anthropic, PBC. It is source-available and
not OSI-approved. Code borrowed from other projects (llama.cpp/ggml, Chinook/FNFL and the
vendored libraries) keeps its own MIT license and original notices; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [NOTICE](NOTICE). Releases up to and
including v0.1.0 were published under the MIT License.

**Model weights are not included.** No weights or GGUF files are in this repository. Mistral 5 Nano is
released by Mistral under the Mistral 5 Ecosystem Open-Weight License, which applies to the weights
separately.

## Credits

- **Mistral AI** for releasing Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) and its MTP head.
- **Chinook** ([danexpo/chinook](https://github.com/danexpo/chinook)) and **FNFL**
  ([bitexploder/fnfl-v100](https://github.com/bitexploder/fnfl-v100)) for the MIT-licensed GGUF reader
  and Volta groundwork this engine borrows from.
- **llama.cpp / ggml** ([ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)) for the tokenizer and
  CPU base library, and llama.cpp PR #35028 for the `nemochonk` architecture reference.
- **Other V100 engines for this model**, whose published results are compared above:
  [Project Maya](https://github.com/mw00/project-maya),
  [ninfer TP2](https://github.com/odyssey1794/ninfer-all-nemochonk-tp2),
  [IKISUGI](https://github.com/kuraneko1/IKISUGI) and [Strata](https://github.com/Niko1221/Strata).
