// SPDX-License-Identifier: LicenseRef-MITNC-1.0
#pragma once

// Public host-side interface for fn/nemochonk/ (no CUDA headers; obeys fn/tools/check-includes.py).

#include "fn/nemochonk/nemochonk_types.h"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace fn::nemochonk {

// Read and validate all Nemochonk GGUF hyperparameters and expected tensors (both trunk and MTP GGUFs).
bool load_manifest(const std::string & gguf_path, NemochonkManifest & out, std::string & err);

// Human-readable one-paragraph summary of a loaded manifest.
std::string format_manifest_summary(const NemochonkManifest & m);

struct MtpStats {
    int64_t steps = 0;
    int64_t total_drafted = 0;
    int64_t total_accepted = 0;
    int64_t total_emitted = 0;
    double  ms_draft = 0.0;
    double  ms_verify = 0.0;
    double  ms_commit = 0.0;
};

// 2-GPU TP=2 Volta (sm_70) Trunk Engine for Mistral 5 Nano (40 layers, MXFP4 LatentMoE + Q8_0 trunk).
class NemochonkEngine {
public:
    NemochonkEngine();
    ~NemochonkEngine();
    NemochonkEngine(const NemochonkEngine &) = delete;
    NemochonkEngine & operator=(const NemochonkEngine &) = delete;

    // Load & TP=2-shard the 40-layer GGUF across CUDA devices gpu0 and gpu1 (with max_ctx KV/indexer budget).
    bool load(const std::string & gguf_path, int gpu0, int gpu1, int max_ctx, std::string & err, int kv_gpu = -1);

    // Clear all GDP recurrent states, conv states, and KV/indexer caches (position resets to 0).
    void reset();

    // Run one token through all 40 trunk layers in TP=2 and return the greedy next token ID.
    // Call sequentially with pos = 0, 1, 2, ... (prefill tokens + decode tokens).
    int32_t step_greedy(int32_t token_id, int pos);
    // Batched Tensor-Core prefill from pos=0 (or continuing at pos0); returns greedy next token after last prompt token.
    int32_t prefill_batch(const int32_t * tokens, int n_tokens, int pos0 = 0);
    void    enable_prefix_cache(bool on, int checkpoint_stride = 4096);
    int32_t prefill_cached(const int32_t * tokens, int n_tokens, int * out_reused_tokens = nullptr);
    // Compute full vocab logits [n_vocab] from the last step/prefill normalized hidden state (for stochastic sampling).
    void compute_last_logits(std::vector<float> & out_logits);

    // Load & TP=2-shard the depth-1 (rolled K<=3) MTP draft head (blk.40) from its GGUF.
    bool load_mtp(const std::string & mtp_gguf_path, std::string & err);
    bool mtp_loaded() const;

    // Run one lossless greedy MTP speculative step (draft K in 1..3, bit-exact B=4 verify + GDP snapshot commit).
    // Appends the a+1 newly emitted tokens (a accepted drafts + 1 bonus/correction token) to out_tokens.
    int step_greedy_mtp(int32_t last_tok, int cur_pos, int draft_k, std::vector<int32_t> & out_tokens);
    // Lossless speculative rejection sampling MTP step for temperature > 0 (Leviathan et al. 2023).
    // Uses exact same (temperature, top_p, top_k) filter as server sampling; rng_state is updated in-place.
    int step_sampled_mtp(int32_t last_tok, int cur_pos, int draft_k,
                         float temperature, float top_p, int top_k, uint64_t & rng_state,
                         std::vector<int32_t> & out_tokens);
    void set_prompt_lookup(bool on);
    long prompt_lookup_hits() const;
    void set_splitkv(bool on);
    void set_overlap_allreduce(bool on);
    void set_adaptive_mtp(bool on);
    void reset_mtp_stats();
    MtpStats mtp_stats() const;

    // ---- Multi-slot serving (3-GPU layout with --kv-gpu, no MTP) ----
    // Allocate n-1 extra sequence slots (each max_ctx long) plus private decode scratch. n in 1..4.
    bool init_slots(int n, std::string & err);
    int  n_slots() const;
    // Bind slot s to the single-sequence API (reset, prefill_*, step_greedy).
    void select_slot(int s);
    int  active_slot() const;
    // Length of the prompt prefix slot s could reuse from its prefix cache.
    int  slot_cached_prefix(int s, const int32_t * tokens, int n_tokens) const;
    // One joint greedy decode step over B (1..4) distinct slots. Row b feeds tokens[b] at pos[b] on slots[b]
    // and receives the greedy next token in out[b]. Uses only private scratch, so it may run from the prefill hook.
    void step_greedy_multi(int B, const int * slots, const int32_t * tokens, const int * pos, int32_t * out);
    // Full-vocab logits for row b of the last step_greedy_multi call.
    void compute_multi_logits(int b, std::vector<float> & out_logits);
    // Called on the engine thread before each trunk layer of prefill_batch (il in 0..n_layer-1).
    void set_prefill_hook(std::function<void(int il, int chunk_tokens)> hook);

    const NemochonkConfig & config() const;
    bool p2p_enabled() const;
    void enable_profile(bool on);
    void enable_cuda_graph(bool on);
    void reset_profile();
    std::string profile_summary() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace fn::nemochonk
