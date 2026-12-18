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
- **VRAM:** about 28.7 GiB per card at 128K context (`max_ctx=131072`, trunk + MTP). 256K peaks at about
  30.3 GiB per card.
- **Toolchain used for development:** Linux x86_64, CUDA Toolkit 12.8, GCC/G++ 13, CMake 3.23 or newer.

## Features

- **Depth-3 MTP speculative decoding.** The model's multi-token-prediction head (`blk.40`) drafts up to 3
  tokens, which are verified in one batch. Verification is exact, so greedy output is identical to
  running without MTP.
- **Sparse indexer attention.** 8 of the 40 trunk layers (plus the MTP block) use DeepSeek-style
  lightning-indexer attention. The indexer picks the top 2,048 tokens, and the selection is
  deterministic, so results don't depend on GPU scheduling order. The other 32 layers are gated
  delta-product (GDP) linear-attention layers.
- **Long context up to 1M tokens.** The model is trained for 1,048,576 tokens, and the engine has been
  run at 1M context on 2x V100 32 GB (see below).
- **Prefix cache.** The server reuses the KV cache and 512-aligned recurrent-state checkpoints of a
  repeated prompt prefix, so a follow-up turn skips most of the prefill. Cached output is byte-identical
  to a cold prefill. It is on by default (`--no-prefix-cache` turns it off).
- **OpenAI-compatible server** (`fnfl-nemochonk-server`) with `/v1/chat/completions` (including streaming,
  tools and `reasoning_effort`), `/v1/completions`, `/v1/models` and `/health`.
- **Lossless parity testing** (`fnfl-nemochonk-parity`). It compares greedy output against a reference and
  checks MTP-on against MTP-off token by token. It also runs prefill, decode and long-context needle
  benchmarks. `fnfl-nemochonk-test` runs single-GPU kernel tests.

## Performance

Measured on 2x Tesla V100 32 GB with the trunk + MTP loaded and depth-3 MTP on, unless noted.
Greedy decoding.

| Workload | Result | Setup |
| --- | --- | --- |
| Short prompts, server decode | about 122-167 tok/s | OpenAI server, 25-28 token prompts, 35-200 generated tokens, greedy |
| ~110K prompt, cold prefill | 94.0 s (about 1,170 tok/s) | OpenAI server, 110,011 token prompt |
| ~110K prompt, warm prefix-cache hit | 0.43 s | Same prompt repeated; 109,568 tokens reused from the cache |
| ~110K prompt, decode | about 110-111 tok/s | OpenAI server, after the ~110K prompt |
| 125K prompt, cold prefill | about 105.5 s (about 1,185 tok/s) | Parity tool, 125,000 token prompt, `max_ctx=131072`, KV cache on a separate GPU (`--kv-gpu`) |
| 125K prompt, decode (`tg128`) | 91.2 tok/s | Same run; the GPU0 boost keeper keeps the KV GPU clock boosted; 64/64 bit-exact vs MTP-off, needle found |
| 256K prompt | prefill 228.4 s (1,121 tok/s), decode 97.0 tok/s | Parity tool, 256,000 token prompt, `max_ctx=262144`; 64/64 bit-exact, needle found |
| 512K prompt | prefill 491.1 s (1,043 tok/s), decode 92.9 tok/s | Parity tool, 512,000 token prompt, `max_ctx=524288`; 64/64 bit-exact, needle found |
| 1M prompt | prefill 1,096.6 s (912 tok/s), decode 76.1 tok/s | Parity tool, 1,000,000 token prompt, `max_ctx=1048576`; 64/64 bit-exact, needle found |

The needle is the `COBALT-V100-7394-NEBULA` retrieval check, placed near the start of the long prompt.

**GPU0 boost keeper (125K decode fix):** with a faster prefill, the KV/indexer card can be too lightly loaded
to raise its clock to full boost before decode starts, which left 125K decode at about 88 tok/s. A low-priority
background kernel now keeps that card busy during prefill, and a short warm-up runs before decode if the card
has gone idle, so 125K decode is back to about 91 tok/s. It only applies when the KV cache is on a separate
GPU (`--kv-gpu`). Output is unchanged and stays bit-exact. Set `NEMOCHONK_GPU0_BOOST=0` to turn it off.
Tuning knobs (defaults in parentheses): `NEMOCHONK_GPU0_BOOST_IDLE_MS` (1000), `NEMOCHONK_GPU0_BOOST_WARM_MS`
(1000), `NEMOCHONK_GPU0_BOOST_GAP_US` (2000), `NEMOCHONK_GPU0_BOOST_ITERS` (20000),
`NEMOCHONK_GPU0_BOOST_BLOCKS` (80), and `NEMOCHONK_GPU0_BOOST_LOG=1` to print its decisions to stderr.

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
| `src/`, `ggml/`, `include/` | llama.cpp tokenizer and ggml CPU base library |
| `vendor/` | cpp-httplib and nlohmann/json |
| `ARCHITECTURE.md` | Model architecture and tensor layout notes |
| `LONGCTX_NOTES.md` | Earlier 128K/256K long-context measurements |

## License

MIT, including the nemochonk-volta additions (Copyright (c) 2026 Defiantic LLC). See [LICENSE](LICENSE)
and [NOTICE](NOTICE).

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
