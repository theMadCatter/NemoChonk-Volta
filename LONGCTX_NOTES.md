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
