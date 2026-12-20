# Long-Context Benchmarks & 3rd-Card / 1M Context Analysis (`nemochonk-volta`)

Measured on a development server with 2x Tesla PG500-216 / V100-32GB (TP=2, `PIX` P2P, MTP `draft_k=3`, CUDA Graphs ON). The other GPUs in the server were not used by these runs.

## Part A: Measured 256K & 128K Results (TP=2 on GPUs 1-2)

| `max_ctx` | Prompt (real C++/CUDA code + needle) | Load (trunk + MTP) | Peak VRAM / card (`nvidia-smi`) | Prefill time & speed | `tg128` MTP | `tg128` MTP-off | MTP speedup | Mean emit / acc | Needle retrieval (tok ~20-50) | Lossless greedy (`MTP-on == MTP-off`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **262,144** | 65,536 toks | 35.65 s + 4.67 s | **31,062 MiB (30.33 GiB)** / 32,768 MiB (1.40 GiB free) | 102.83 s (**637.3 tok/s**) | **85.8 tok/s** | 71.6 tok/s | **1.20x** | 2.41 / 1.41/3 (46.9%) | **FOUND** (`COBALT-V100-7394-NEBULA`) | **100% BIT-EXACT (64/64)** |
| **262,144** | 250,000 toks | 35.66 s + 4.76 s | **31,042 MiB (30.31 GiB)** / 32,768 MiB (1.42 GiB free) | 684.32 s (**365.3 tok/s**) | **52.6 tok/s** | - | - | 2.50 / 1.50/3 (50.0%) | Quoted opening audit record verbatim from tok ~20 (249,980 toks back; hit 128-tok cap inside `[THINK]`) | Verified at 64K & 125K sparse |
| **131,072** | 125,000 toks | 35.82 s + 4.80 s | **29,352 MiB (28.66 GiB)** / 32,768 MiB (3.07 GiB free) | 243.46 s (**513.4 tok/s**) | **72.6 tok/s** | 56.3 tok/s | **1.29x** | 2.50 / 1.50/3 (50.0%) | **FOUND** (`COBALT-V100-7394-NEBULA`) | **100% BIT-EXACT (64/64)** |

### Root Cause Found & Fixed During Long-Context Testing
- **Sparse DSA top-k non-determinism (`DIFF at idx 44` @ 125K before fix)**:
  - `k_indexer_topk_radix`, `k_indexer_topk_radix_dev`, `k_idx_topk4_dev`, and `k_indexer_topk_radix_batch` used `atomicAdd(&s_out_cnt, 1)` to write the 2,048 selected `top_pos` indices. That emitted the exact same 2,048 indices in non-deterministic warp-scheduling order, which changed the warp-striped floating-point accumulation order in `k_nope_mqa_decode` / `k_nope_mqa_verify4_sparse_dev` by 1 ULP and flipped token 44 at 125K.
  - **Fix**: Replaced `atomicAdd` emission with deterministic warp-ballot (`__ballot_sync` + `__popc`) + 8-warp prefix-sum compaction in strict ascending `i` order (`0..n_kv-1`), and locked `__fmul_rn` / `__fmaf_rn` ordering in `k_nope_mqa_verify4_sparse_dev`. Re-running 125K immediately achieved **`100% BIT-EXACT (64/64 tokens identical)`** and increased MTP acceptance from `40.9%` to `50.0%` (`72.6 tok/s`, `1.29x`).

## Part B: Exact Per-Token VRAM Accounting (`nemochonk_engine.cpp`)
Per card (TP=2), each context token allocates:
- **8 DSA trunk layers** (`k_cache[256]` + `v_cache[256]` + `idx_k_cache[128]` in FP16): `8 * 640 * 2 B = 10,240 B/tok` (10.00 KiB/tok)
- **1 MTP layer (`blk.40`, DSA_MOE)**: `640 * 2 B = 1,280 B/tok` (1.25 KiB/tok)
- **Decode indexer scores (`d_idx_scores`)**: `4 B/tok`
- **Prefill indexer scores (`d_pf_idx_scores`, `PF_MAX_B = 512`)**: `512 * 4 B = 2,048 B/tok` (2.00 KiB/tok)
- **Total**: **`13,572 B/tok` (`13.254 KiB/tok`)** per card -> `1.66 GiB` @ 128K, `3.31 GiB` @ 256K, **`13.25 GiB` @ 1M** (`11.25 GiB` KV/idx_K + `2.00 GiB` prefill scratch).

## Part C: Long-Context Results After the 2026-12-19 Performance Work

Parity tool, `--mtp --draft-k 3 --bench-longctx N`, `max_ctx = N + 2048`. TP=2 on physical GPUs 1-2; the 3-GPU runs put the KV and indexer caches on physical GPU 0 (`CUDA_VISIBLE_DEVICES=1,2,0 --kv-gpu 2`). "Near start" is the default needle placement.

| Prompt tokens | Setup | Prefill | MTP decode (`tg128`) | Acceptance | Peak free VRAM per compute card | Needle |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 65,536 | 2 GPUs | 2,104 tok/s | 107.5 tok/s | 45% | 3.26 GiB | found, near start |
| 131,072 | 2 GPUs | 1,937 tok/s | 111.8 tok/s | 53% | 2.53 GiB | found, near start |
| 200,000 | 2 GPUs | 1,790 tok/s | 104.1 tok/s | 51% | 1.75 GiB | found, near start |
| 262,144 | 2 GPUs | 1,677 tok/s | 97.3 tok/s | 50% | 1.06 GiB | found, near start |
| 262,144 | 2 GPUs | 1,679 tok/s | 97.4 tok/s | 50% | 1.06 GiB | found, 50% depth |
| 262,144 | 2 GPUs | 1,681 tok/s | 92.2 tok/s | 46% | 1.06 GiB | found, 90% depth |
| 320,000 | 2 GPUs | 1,585 tok/s | 99.3 tok/s | 56% | 0.41 GiB | found, near start |
| 352,000 | 2 GPUs | 1,538 tok/s | 101.3 tok/s | 59% | 0.05 GiB | found, near start |
| 368,000 | 2 GPUs | does not fit | | | 0 | |
| 131,072 | 3 GPUs, `--kv-gpu` | 2,039 tok/s | 90.8 tok/s | 46% | 4.06 GiB | found, near start |
| 524,288 | 3 GPUs, `--kv-gpu` | 1,630 tok/s | 94.4 tok/s | 73% | 4.06 GiB | found, near start |
| 1,000,000 | 3 GPUs, `--kv-gpu` | 1,321 tok/s | 72.5 tok/s | 71% | 4.06 GiB | found, near start |
| 1,000,000 | 3 GPUs, `--kv-gpu` | 1,321 tok/s | 74.4 tok/s | 73% | 4.06 GiB | found, 50% depth |
| 1,000,000 | 3 GPUs, `--kv-gpu` | 1,320 tok/s | 60.6 tok/s | 54% | 4.06 GiB | found, 90% depth |

Needle depth is set with `NEMOCHONK_NEEDLE_DEPTH=<percent>` (parity tool only).

The 2-GPU limit is VRAM: at 352K only about 0.05 GiB per card is free at peak. Before this change, a
`max_ctx` that did not fit (368K on 2 GPUs) loaded anyway, because failed `cudaMalloc` calls were not
checked, and the run produced `<unk>` output. Loading now fails with an out-of-memory error that names
`max_ctx`, and the long-context benchmark refuses a prompt that does not fit in `max_ctx`.

## Part D: 64K Prefill After the Prefill Update

Same tool and setup as Part C (--mtp --draft-k 3 --bench-longctx 65536 --longctx-lossless, TP=2 on physical GPUs 1-2). Longer contexts were not re-run after this update.

| Prompt tokens | Setup | Build | Prefill | MTP decode (tg128) | Needle | MTP-on vs MTP-off |
| ---: | --- | --- | ---: | ---: | --- | --- |
| 65,536 | 2 GPUs | previous (1f7174f) | 2,103 tok/s (31.16 s) | 109.5 tok/s | found | 64/64 identical |
| 65,536 | 2 GPUs | current default (bit-exact vs previous) | 2,177 tok/s (30.11 s) | 109.3 tok/s | found | 64/64 identical |
| 65,536 | 2 GPUs | NEMOCHONK_PF_AR_FP16=1 (opt-in, not bit-exact) | 2,362 tok/s (27.75 s) | 111.4 tok/s | found | 64/64 identical |
