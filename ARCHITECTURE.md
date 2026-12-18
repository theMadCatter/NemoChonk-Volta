# Nemochonk-Volta Architecture & Engineering Specification

Dedicated Volta (`sm_70`) inference engine for **Mistral 5 Nano** (`nemochonk`, 95.2B total / 6.7B active parameters, `MXFP4` MoE + `Q8_0` trunk + optional depth-3 MTP head), built on Chinook's MIT-licensed `fn/` Volta infrastructure (`fn/runtime`, `fn/xchg`, `fn/borrowed`, `fn/kernels`, `fn/glue`).

---

## 1. Model Parameters & Exact Layer Map

From `NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE-Q8_0.gguf` (53.38 GB, 1,048 tensors) and `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` (3.53 GB, 29 tensors):

| Parameter | Value | GGUF Key |
| --- | --- | --- |
| Architecture | `nemochonk` | `general.architecture` |
| Layers (trunk / MTP) | 40 trunk (`0..39`) + 1 MTP (`40`) | `nemochonk.block_count` |
| Embedding dim `n_embd` | 3,072 | `nemochonk.embedding_length` |
| Vocab size `n_vocab` | 262,144 (`tekken-num3`) | `nemochonk.vocab_size` |
| Context length | 1,048,576 | `nemochonk.context_length` |
| Static Hyper-Connections `n_stream` | 3 | `nemochonk.hyper_connection.count` |
| RMSNorm eps / LayerNorm eps | `1e-5` / `1e-6` | `attention.layer_norm_{rms_,}epsilon` |
| Dense FFN width | 12,288 (layers `0, 1, 38, 39`) | `nemochonk.feed_forward_length` |
| Routed experts / active / shared | 512 / top-10 / 1 shared | `expert_count`, `expert_used_count`, `expert_shared_count` |
| MoE latent dim `d_lat` / expert FFN `f_exp` | 768 / 4,096 | `moe_latent_size`, `expert_feed_forward_length` |
| MoE gating | Sigmoid + score-space bias + norm + scale `3.16` | `expert_gating_func=2`, `router_bias_space=score` |
| FFN / MoE activation | Soft-capped ReLU² (`clamp = 16.0`) | `hparams.relu_clamp = 16.0f` |
| GDP (Householder Delta Net) | 24 heads, `d_qk = 128`, `d_v = 64` (`d_inner = 1536`), `r = 3` Householder steps, `conv_k = 4` | `ssm.{group_count,state_size,inner_size,conv_kernel}` |
| DSA NoPE MQA Attention | 16 Q heads, 1 KV head, `d_head = 256` (NoPE) | `attention.{head_count,head_count_kv,key_length,value_length}` |
| DeepSeek Lightning Indexer | 4 heads, `d_idx = 128`, `top_k = 2048` | `attention.indexer.{head_count,key_length,top_k}` |

### Exact 40-Layer Topology (+ Block 40 MTP)

| Pattern | Layer Indices | Count | Sublayers | Size / Layer |
| --- | --- | ---: | --- | ---: |
| **#0: GDP + Dense FFN** | `0, 1, 38, 39` | 4 | 3-step GDP + Dense soft-capped ReLU² FFN (12,288) | 146.01 MB |
| **#1: GDP Only** | `2, 6, 11, 16, 21, 26, 31, 35` | 8 | 3-step GDP only (no FFN / MoE) | 65.78 MB |
| **#2: DSA MQA + LatentMoE** | `3, 7, 12, 17, 22, 27, 32, 36` | 8 | Lightning Indexer DSA NoPE MQA + Shortcut LatentMoE | 1,779.94 MB |
| **#3: GDP + LatentMoE** | `4, 5, 8, 9, 10, 13, 14, 15, 18, 19, 20, 23, 24, 25, 28, 29, 30, 33, 34, 37` | 20 | 3-step GDP + Shortcut LatentMoE | 1,815.13 MB |
| **MTP Block 40** (separate GGUF) | `40` | 1 | `nextn.{enorm,hnorm,eh_proj}` + DSA MQA + LatentMoE + `shared_head_norm` (no HC) | 1,800.03 MB |

### Global Tensors (Main GGUF)
- `token_embd.weight`: `[3072, 262144]` `Q8_0` (855.64 MB)
- `output.weight`: `[3072, 262144]` `Q8_0` (855.64 MB)
- `output_norm.weight`: `[3072]` `F32` (0.01 MB)
- `hc_head_read.weight`: `[3]` `F32`

### Per-Layer Tensor Inventory
- **Static Hyper-Connections** (trunk layers `0..39`):
  - Attention/GDP HC: `hc_attn_read [3]`, `hc_attn_write [3]`, `hc_attn_mix [3, 3]` (`F32`)
  - FFN/MoE HC (when FFN/MoE present): `hc_ffn_read [3]`, `hc_ffn_write [3]`, `hc_ffn_mix [3, 3]` (`F32`)
  - Shortcut-MoE pre-attn HC (MoE layers only): `hc_moe_read [3]` (`F32`)
- **GDP Sublayer** (32 layers: patterns #0, #1, #3):
  - `attn_norm [3072]` F32
  - `attn_q [3072, 3072]` Q8_0 (10.03 MB), `attn_k [3072, 9216]` Q8_0 (30.08 MB), `attn_v [3072, 4608]` Q8_0 (15.04 MB)
  - `attn_gate [3072, 1536]` Q8_0 (5.01 MB), `attn_output [1536, 3072]` Q8_0 (5.01 MB)
  - `ssm_alpha [3072, 24]` Q8_0 (0.08 MB), `ssm_beta [3072, 72]` Q8_0 (0.24 MB)
  - `ssm_conv1d [4, 16896]` F32 (0.27 MB), `ssm_a [24]` F32, `ssm_dt.bias [24]` F32, `ssm_norm [1536]` F32
- **DSA NoPE MQA Sublayer** (8 trunk layers + MTP block 40):
  - `attn_norm [3072]` F32
  - `attn_q [3072, 4096]` Q8_0 (13.37 MB), `attn_k [3072, 256]` Q8_0 (0.84 MB), `attn_v [3072, 256]` Q8_0 (0.84 MB), `attn_output [4096, 3072]` Q8_0 (13.37 MB)
  - `indexer.q_norm.{weight,bias} [3072]` F32, `indexer.k_norm.{weight,bias} [128]` F32
  - `indexer.attn_q_b [3072, 512]` Q8_0 (1.67 MB), `indexer.attn_k [3072, 128]` Q8_0 (0.42 MB), `indexer.proj [3072, 4]` F32 (0.05 MB)
- **Dense FFN Sublayer** (4 layers: `0, 1, 38, 39`):
  - `ffn_norm [3072]` F32, `ffn_up [3072, 12288]` Q8_0 (40.11 MB), `ffn_down [12288, 3072]` Q8_0 (40.11 MB)
- **LatentMoE Sublayer** (28 trunk layers + MTP block 40):
  - `ffn_norm [3072]` F32, `ffn_pre_exp_norm [3072]` F32, `ffn_routed_norm [768]` F32
  - `ffn_gate_inp [3072, 512]` F32 (6.29 MB), `exp_probs_b.bias [512]` F32
  - `ffn_latent_down [3072, 768]` Q8_0 (2.51 MB), `ffn_latent_up [768, 3072]` Q8_0 (2.51 MB)
  - `ffn_up_exps [768, 4096, 512]` **MXFP4** (855.64 MB), `ffn_down_exps [4096, 768, 512]` **MXFP4** (855.64 MB)
  - `ffn_up_shexp [3072, 4096]` Q8_0 (13.37 MB), `ffn_down_shexp [4096, 3072]` Q8_0 (13.37 MB)

---

## 2. Exact Mathematical Specification (Verified Against `llama.cpp` PR `#35028`)

### 2.1 Static 3-Stream Hyper-Connections
Initialize `S[3, D]` by repeating the token embedding `x[D]` across all 3 streams (`S[s, :] = x[:]`).
- **Read**: `read(w[3], norm[D]) = RMSNorm(sum_{s=0..2} w[s] * S[s, :], norm, eps=1e-5)`
- **Write**: `S_new[s, :] = sum_{j=0..2} M[s, j] * S[j, :] + w_write[s] * u[:]`
- **Shortcut-MoE ordering (critical)**: On MoE layers, `shortcut = read(hc_moe_read, ffn_pre_exp_norm)` is computed from `S` **before** the attention/GDP `write` updates `S`. After attention/GDP updates `S`, `x_shared = read(hc_ffn_read, ffn_norm)` feeds the shared expert, while `shortcut` feeds both the router `ffn_gate_inp` and `ffn_latent_down`.
- **Final head**: `h_final = read(hc_head_read, output_norm)`, `logits = output.weight * h_final`.

### 2.2 Soft-Capped ReLU² Activation (`relu_clamp = 16.0`)
Used in Dense FFN, MoE shared expert, and MoE routed experts (no gate matrix):
$$\text{act}(x) = \left(\max\left(0,\; 16 \cdot \tanh\left(\frac{x}{16}\right)\right)\right)^2$$
(Note: `llama.cpp` PR `#35028` implements `build_relu_clamp` with `tanh` soft-capping, NOT hard `min(x, 16)`.)

### 2.3 MXFP4 Format (E2M1 + UE8M0, Block-32)
Each `block_mxfp4` is **17 bytes** encoding 32 weights:
- `uint8_t e`: UE8M0 exponent; half-scale `d = (e < 2) ? bitcast_f32(0x00200000u << e) : bitcast_f32((e - 1) << 23)`.
- `uint8_t qs[16]`: **split-half** nibble layout!
  - Element `j` (`0..15`): `kvalues[qs[j] & 0x0F] * d`
  - Element `j + 16` (`16..31`): `kvalues[qs[j] >> 4] * d`
  - `kvalues[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}` (`2 * E2M1`).

### 2.4 LatentMoE Routing & Compute
Given `routed[3072]` (shortcut) and `x[3072]` (post-attn):
1. `logits[e] = dot(ffn_gate_inp[e], routed)`, `e in 0..511`
2. `probs[e] = sigmoid(logits[e])`
3. `sel[e] = probs[e] + exp_probs_b[e]` (bias added in **score** space)
4. `idx[0..9] = topk(sel, k=10)`
5. `w[k] = probs[idx[k]]`; `w_sum = max(sum_k w[k], 6.103515625e-5f)`; `w[k] = 3.16f * (w[k] / w_sum)`
6. `z = ffn_latent_down * routed` (`[768]`)
7. `y_lat = sum_{k=0..9} w[k] * (W_down[idx[k]] * act(W_up[idx[k]] * z))` (`768 -> 4096 -> 768`, MXFP4)
8. `y_lat = RMSNorm(y_lat, ffn_routed_norm, eps=1e-5)`
9. `y_shared = ffn_down_shexp * act(ffn_up_shexp * x)` (`3072 -> 4096 -> 3072`, Q8_0)
10. `y_moe = y_shared + ffn_latent_up * y_lat`

### 2.5 3-Step Householder GDP (Gated Delta Product)
Per layer: `H = 24` heads, `D = 128`, `V = 64`, `R = 3`, `K_conv = 4`, `C = H*(D + R*(D+V)) = 16,896`.
1. `qkv = concat(wq*x [3072], wk*x [9216], wv*x [4608])` (`[16896]`)
2. Causal depthwise `conv1d(k=4)` with 3-slot ring state, followed by `SiLU` -> `mixed[16896]`:
   - `q[h, i] = mixed[h*128 + i]` (`0..3071`)
   - `k[r, h, i] = mixed[3072 + (r*24 + h)*128 + i]` (`3072..12287`)
   - `v[r, h, j] = mixed[12288 + (r*24 + h)*64 + j]` (`12288..16895`)
3. L2-norm (`eps = 1e-6`): `q[h] /= sqrt(||q[h]||^2 + 1e-6)`, `k[r, h] /= sqrt(||k[r, h]||^2 + 1e-6)`
4. `g[h] = softplus((ssm_alpha*x)[h] + ssm_dt.bias[h]) * ssm_a[h]`
5. `beta[r, h] = sigmoid((ssm_beta*x)[r*24 + h])`
6. **Rectangular state `S[h][V=64][D=128]`** (half the size/FLOPs of `llama.cpp`'s padded `128x128` state!):
   - **Step 0 (with decay)**: `S *= exp(g[h])`; `delta[j] = (v[0,h,j] - dot(S[j], k[0,h])) * beta[0,h]`; `S[j] += delta[j] * k[0,h]`
   - **Step 1 (no decay)**: `delta[j] = (v[1,h,j] - dot(S[j], k[1,h])) * beta[1,h]`; `S[j] += delta[j] * k[1,h]`
   - **Step 2 (no decay + read)**: `delta[j] = (v[2,h,j] - dot(S[j], k[2,h])) * beta[2,h]`; `S[j] += delta[j] * k[2,h]`;
     `y[h, j] = dot(S[j], q[h]) * (1 / sqrt(128))`
7. **Post-gate BEFORE RMSNorm**:
   - `y[h, j] *= silu((wg * x)[h*64 + j])`
   - Per-head RMSNorm over `V=64` (`eps = 1e-5`): `y[h, j] = (y[h, j] / rms(y[h])) * ssm_norm[h*64 + j]`
   - `out = wo * y`

### 2.6 DeepSeek Lightning Indexer DSA + NoPE MQA Attention
- `Q = wq * x` (`[16, 256]`), `K = wk * x` (`[1, 256]`), `V = wv * x` (`[1, 256]`) — **NoPE** (no RoPE!).
- Indexer:
  - `k_idx = LayerNorm(indexer.attn_k * x, k_norm, eps=1e-6)` (`[128]`), appended to indexer K cache.
  - When `n_kv <= 2048`: full causal MQA attention (indexer mask skipped).
  - When `n_kv > 2048`: `q_idx = reshape(indexer.attn_q_b * LayerNorm(x, q_norm, eps=1e-6), [4, 128])`, `w_idx = (indexer.proj * x) / sqrt(512)` (`[4]`),
    `score[t] = sum_{h=0..3} max(0, dot(q_idx[h], k_idx_cache[t])) * w_idx[h] + causal_mask[t]`,
    select top-2048 `t` positions, run sparse MQA attention with `scale = 1 / sqrt(256) = 1/16`, then `wo * attn_out`.

---

## 3. 2-GPU V100 TP=2 Sharding Plan & Performance Projection

Unlike `llama.cpp` PR `#35028` (where row-split fails on CUDA and layer-split leaves one V100 idle at **66.1 tok/s**), `nemochonk-volta` shards **every heavy weight matrix TP=2 across two V100s** using Chinook's `fn/xchg` A3 sentinel P2P allreduce (~2 µs fixed + 6+ GB/s):

| Component | Sharding Strategy (TP=2) | Allreduce per Sublayer | Active Bytes / Card / Token |
| --- | --- | --- | ---: |
| **GDP (32 layers)** | Head-split: 12 heads/card (`wq, wk, wv, wg, conv1d, ssm_alpha, ssm_beta, state` split 12/12; `wo` row-split `768 -> 3072`) | 1 × `3072` F32 (12 KB) | 32.88 MB × 32 = 1,052 MB |
| **DSA MQA (8 layers)** | Q-head-split: 8 Q heads/card (`wq` col-split, `wo` row-split `2048 -> 3072`); 1 KV head & indexer K replicated | 1 × `3072` F32 (12 KB) | 17.2 MB × 8 = 138 MB |
| **Dense FFN (4 layers)** | FFN-split `12288 -> 6144`/card (`ffn_up` col-split, `ffn_down` row-split) | 1 × `3072` F32 (12 KB) | 40.11 MB × 4 = 160 MB |
| **LatentMoE (28 layers)** | Routed experts split `f_exp: 4096 -> 2048`/card; shared expert split `4096 -> 2048`/card; router & `latent_{down,up}` replicated or split | 1 × `768` F32 (3 KB, before `routed_norm`) + 1 × `3072` F32 (12 KB) | ~39–41 MB × 28 = 1,092–1,160 MB |
| **LM Head** | Vocab-split: `131,072` rows/card + `fn/xchg` `T-GREEDY` 2-word sync | 8 B (`T-GREEDY`) | 427.8 MB |
| **Total / Token** | **Both V100s 100% active in parallel** | ~100 tiny P2P syncs (~0.35 ms) | **~2.87 GB / card / token** |

### VRAM Budget (2× V100 32 GB)
- **Weights per card (TP=2)**: `53.36 GB / 2 ≈ 26.7 GB` (leaves **~5.3 GB/card** free).
- **GDP recurrent state (32 layers, rectangular `64x128` FP32, 12 heads/card)**: only **12 MB/card**!
- **DSA MQA KV cache + indexer K cache (8 layers, 1 KV head, F16)**:
  - 256k context = `2.15 GB (KV) + 0.54 GB (indexer K) = 2.69 GB` total (fits comfortably in 5.3 GB headroom!).
- **Phase 3 MTP block 40**: `+0.90 GB/card` (shares `token_embd` and `output.weight` with trunk — no duplication!).

### Decode Throughput Projection (2× V100, ~900 GB/s Peak / ~750 GB/s Sustainable per Card)
- **HBM2 floor**: `2.87 GB / 750 GB/s = 3.83 ms/token` (**~261 tok/s** raw HBM2 ceiling).
- **With P2P sync (~0.35 ms) + CUDA graph launch overhead (~0.6–1.2 ms)**:
  - **Phase 2 target (no MTP, TP=2 + CUDA graphs)**: **130–180 tok/s** (~2.0×–2.7× `llama.cpp`'s 66.1 tok/s).
  - **Phase 3 target (fused CUDA-graph depth-3 MTP @ ~62% greedy acceptance, ~2.2 tok/step)**: **210–300+ tok/s**.

