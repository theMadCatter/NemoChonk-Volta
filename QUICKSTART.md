# nemochonk-volta quickstart

Short setup guide for trying nemochonk-volta. A full README is being written separately.

nemochonk-volta is a dedicated CUDA engine for **Mistral 5 Nano**
(NemoChonk-Nano-95B-A7B-Preview, 95.2B total / about 6.7B active parameters,
MXFP4 MoE experts with a Q8_0 trunk and a depth-3 MTP draft head). It runs the
model tensor-parallel across **2x NVIDIA Tesla V100 32 GB**.

## 1. Hardware and software requirements

- **GPUs:** 2x NVIDIA Volta, compute capability 7.0 (sm_70), 32 GB each, e.g. Tesla V100 32 GB / PG500-216.
  Other GPU architectures are not supported by this engine.
- **PCIe peer-to-peer (P2P)** between the two cards is recommended. Without P2P the engine falls back to host-staged transfers, which is slower.
- **VRAM (2-GPU mode, trunk + MTP):** measured peak about 29.2 GiB per card at 128K context, 30.7 GiB at 256K and 31.7 GiB at 352K (of 31.73 GiB). A 352,000-token prompt is the largest long-context run measured on two cards; 368K does not fit and loading fails with an out-of-memory error. Longer contexts (512K, 1M) were run with the parity tool option `--kv-gpu <id>`, which puts the KV and indexer caches on a third V100.
- **Bit-exact fallback:** the Tensor Core prefill paths are on by default and are not bit-exact. Set `NEMOCHONK_MOE_WMMA=0 NEMOCHONK_GDP_WY=0 NEMOCHONK_MQA_WMMA=0` for the bit-exact kernels (see README).
- **Disk:** about 57 GB for the two GGUF files (53.4 GB trunk + 3.5 GB MTP), plus the original safetensors (about 63 GB) if you convert them yourself.
- **Host RAM:** 64 GB or more recommended (the weights are read through host memory at load time).
- **Toolchain used for development:** Linux x86_64, CUDA Toolkit **12.8** (nvcc), GCC/G++ 13, CMake 3.23 or newer, GNU Make.

## 2. Get the model files

The engine needs these two GGUF files:

- NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-Q8_0.gguf (53,382,819,040 bytes, sha256 188e0f2573a92891b2f8d58adb7a0878ae96839352e162ae42003c08caa4fe67)
- mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf (3,530,486,560 bytes, sha256 93eb27bb2847894d3fe7763ba2683af3610735c9a413a26b0eaaa3d135a9422a)

These exact files were **converted locally** from Mistral's original release and, as of
Dec 18 2026, were not found as a public download under these names (checked the
Hugging Face repos for this model; the public MTP Q8_0 file in
unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF has a different size and hash, and the
public MXFP4_MOE files are split shards without the Q8_0 trunk naming).
To reproduce them:

1. Download the original weights from https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview
   (consolidated-*.safetensors, params.json, tekken.json; Mistral 5 Ecosystem Open-Weight License).
2. Use llama.cpp with NemoChonk support (upstream PR #35028, merged Dec 17 2026) and convert:

       python convert_hf_to_gguf.py /path/to/mistralai-NemoChonk-Nano-95B-A7B-Preview --mistral-format --outtype q8_0 \
           --outfile /path/to/models/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-Q8_0.gguf
       python convert_hf_to_gguf.py /path/to/mistralai-NemoChonk-Nano-95B-A7B-Preview --mistral-format --outtype q8_0 --mtp \
           --outfile /path/to/models/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf

   Compare sha256 with the values above. Public GGUF builds from other uploaders
   have not been tested with this engine.

Before loading any downloaded model, scan it (for example with gguf-radar) and
avoid uploaders known for tampered GGUFs.

## 3. Build

    git clone <this repo> nemochonk-volta
    cd nemochonk-volta
    cmake -S . -B build \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc \
        -DCMAKE_CUDA_ARCHITECTURES=70 \
        -DGGML_CUDA=OFF
    cmake --build build --target fnfl-nemochonk-server fnfl-nemochonk-parity fnfl-nemochonk-test -j

Binaries land in build/bin/. `cmake --build build -j` builds the same three targets.
No extra libraries beyond the CUDA toolkit are needed (UCX and the separate pinned ggml
build used by the inherited Chinook code are no longer required).

## 4. Run the OpenAI-compatible server

    export NEMOCHONK_MODEL_DIR=/path/to/models      # folder holding the two GGUF files
    export CUDA_DEVICE_ORDER=PCI_BUS_ID
    export CUDA_VISIBLE_DEVICES=0,1                 # the two V100s to use
    ./build/bin/fnfl-nemochonk-server \
        --model "$NEMOCHONK_MODEL_DIR/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-Q8_0.gguf" \
        --mtp-path "$NEMOCHONK_MODEL_DIR/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf" \
        --gpus 0,1 \
        --max-ctx 131072 \
        --draft-k 3 \
        --host 127.0.0.1 --port 8099

--gpus are indices within CUDA_VISIBLE_DEVICES. The server binds to localhost by
default and has no API-key option, so keep it on 127.0.0.1 or behind your own
authenticated proxy. Prefix caching of repeated prompt prefixes is on by default
(--no-prefix-cache disables it). Use --no-mtp to turn off speculative decoding.

    curl http://127.0.0.1:8099/health
    curl http://127.0.0.1:8099/v1/chat/completions -H 'Content-Type: application/json' \
      -d '{"messages":[{"role":"user","content":"Say hello in one sentence."}],"max_tokens":64,"temperature":0}'

## 5. Quick benchmark

    export NEMOCHONK_MODEL_DIR=/path/to/models
    # Prefill scaling (pp512, pp4096, pp16384) plus tg128
    ./build/bin/fnfl-nemochonk-parity --gpus 0,1 --max-ctx 16640 --bench-pp

    # Depth-3 MTP decode benchmark
    ./build/bin/fnfl-nemochonk-parity --gpus 0,1 --max-ctx 4608 --draft-k 3 --bench-mtp

    # Long-context prefill, decode and needle check (run from the repo root)
    ./build/bin/fnfl-nemochonk-parity --gpus 0,1 --max-ctx 131072 --draft-k 3 --bench-longctx 125000

The long-context benchmark builds its prompt from this repository's own source
files, so run it from the repo root (or set NEMOCHONK_SRC_DIR to the checkout).
Editing those source files changes the benchmark prompt.

Single-GPU kernel tests: ./build/bin/fnfl-nemochonk-test

## 6. License

The nemochonk-volta additions (Copyright (c) 2026 Chris / KD0CQ - TheMadCatter) are licensed
under the MIT + NO CLAUDE License (MITNC-1.0, SPDX-License-Identifier: LicenseRef-MITNC-1.0);
see LICENSE. MITNC-1.0 is the MIT terms for everyone except Anthropic, PBC. It is
source-available and not OSI-approved. Code borrowed from other projects keeps its own MIT
license and original notices; see THIRD_PARTY_NOTICES.md and NOTICE. Releases up to and
including v0.1.0 were published under the MIT License.

Model weights are not included in this repository and are covered separately by the
Mistral 5 Ecosystem Open-Weight License.
