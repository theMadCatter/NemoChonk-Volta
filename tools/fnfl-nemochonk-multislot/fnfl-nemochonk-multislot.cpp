// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Multi-slot greedy parity and throughput harness for nemochonk-volta.
// Usage: fnfl-nemochonk-multislot --model <gguf> --corpus <text file> [--max-ctx 262144] [--gpus 1,2] [--kv-gpu 0]
//        [--gen 128] [--bench-ctx 512,4096,16384] [--parity-ctx 300,2000,4096,9000] [--no-parity] [--no-bench]
#include "fn/fnfl.h"
#include "llama.h"

#include <cuda_runtime.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using fn::nemochonk::NemochonkEngine;
using clk = std::chrono::steady_clock;
static double ms(clk::time_point t) { return std::chrono::duration<double, std::milli>(clk::now() - t).count(); }

static std::vector<int> parse_list(const char * s) {
    std::vector<int> v; std::stringstream ss(s); std::string x;
    while (std::getline(ss, x, ',')) v.push_back(std::atoi(x.c_str()));
    return v;
}
static uint64_t hash_logits(const std::vector<float> & l) {
    uint64_t h = 1469598103934665603ull;
    const uint32_t * p = reinterpret_cast<const uint32_t *>(l.data());
    for (size_t i = 0; i < l.size(); ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

int main(int argc, char ** argv) {
    std::string model, corpus_path;
    int max_ctx = 262144, g0 = 1, g1 = 2, kvg = 0, gen = 128;
    std::vector<int> bench_ctx = {512, 4096, 16384}, par_ctx = {300, 2000, 4096, 9000};
    bool do_par = true, do_bench = true;
    int long_ctx = 0;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() { return argv[++i]; };
        if (a == "--model") model = nx();
        else if (a == "--corpus") corpus_path = nx();
        else if (a == "--max-ctx") max_ctx = std::atoi(nx());
        else if (a == "--gpus") std::sscanf(nx(), "%d,%d", &g0, &g1);
        else if (a == "--kv-gpu") kvg = std::atoi(nx());
        else if (a == "--gen") gen = std::atoi(nx());
        else if (a == "--bench-ctx") bench_ctx = parse_list(nx());
        else if (a == "--parity-ctx") par_ctx = parse_list(nx());
        else if (a == "--no-parity") do_par = false;
        else if (a == "--no-bench") do_bench = false;
        else if (a == "--long") { long_ctx = std::atoi(nx()); do_par = do_bench = false; }
        else { std::fprintf(stderr, "unknown arg %s\n", a.c_str()); return 1; }
    }
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    llama_vocab * vocab = llama_vocab_load_from_file(model.c_str());
    std::ifstream ifs(corpus_path); std::stringstream ss; ss << ifs.rdbuf();
    std::string text = ss.str();
    std::vector<int32_t> corpus(text.size() + 16);
    int nt = llama_tokenize(vocab, text.c_str(), (int) text.size(), corpus.data(), (int) corpus.size(), false, false);
    if (nt <= 0) { std::fprintf(stderr, "empty corpus\n"); return 1; }
    corpus.resize((size_t) nt);
    auto prompt = [&](int len, int k) {
        std::vector<int32_t> p(1, 1);
        size_t off = (size_t) k * 7919u;
        for (int i = 1; i < len; ++i) p.push_back(corpus[(off + (size_t) i) % corpus.size()]);
        return p;
    };

    NemochonkEngine e; std::string err;
    if (!e.load(model, g0, g1, max_ctx, err, kvg) || !e.init_slots(4, err)) { std::fprintf(stderr, "load failed: %s\n", err.c_str()); return 1; }
    for (int d : {g0, g1, kvg}) {
        cudaSetDevice(d); size_t f, t; cudaMemGetInfo(&f, &t);
        std::printf("VRAM dev%d used=%.2fGiB free=%.2fGiB total=%.2fGiB\n", d, (t - f) / 1073741824.0, f / 1073741824.0, t / 1073741824.0);
    }
    int failures = 0;
    std::vector<float> lg;

    if (do_par) {
        const int NP = (int) par_ctx.size();
        const int G = 96;
        std::vector<std::vector<int32_t>> P, ref;
        std::vector<std::vector<uint64_t>> rh;
        for (int k = 0; k < NP; ++k) {
            P.push_back(prompt(par_ctx[(size_t) k], k));
            e.select_slot(0); e.reset();
            std::vector<int32_t> o; std::vector<uint64_t> h;
            int32_t t = e.prefill_batch(P.back().data(), par_ctx[(size_t) k], 0);
            o.push_back(t); e.compute_last_logits(lg); h.push_back(hash_logits(lg));
            for (int i = 1; i < G; ++i) {
                t = e.step_greedy(t, par_ctx[(size_t) k] + i - 1);
                o.push_back(t); e.compute_last_logits(lg); h.push_back(hash_logits(lg));
            }
            ref.push_back(o); rh.push_back(h);
            std::printf("REF k=%d ctx=%d first=%d last=%d\n", k, par_ctx[(size_t) k], o.front(), o.back());
        }
        // Solo path on the other slots.
        for (int s = 1; s < 4; ++s) {
            int k = s % NP; e.select_slot(s); e.reset();
            int32_t t = e.prefill_batch(P[(size_t) k].data(), par_ctx[(size_t) k], 0);
            int bad = (t != ref[(size_t) k][0]);
            for (int i = 1; i < 32; ++i) { t = e.step_greedy(t, par_ctx[(size_t) k] + i - 1); bad += (t != ref[(size_t) k][(size_t) i]); }
            std::printf("PARITY solo-on-slot%d k=%d mismatches=%d\n", s, k, bad); failures += bad;
        }
        for (int B = 1; B <= 4; ++B) {
            int sl[4], ks[4], ps[4]; int32_t tk[4], out[4];
            for (int b = 0; b < B; ++b) {
                sl[b] = (b + B) % 4; ks[b] = (b + B - 1) % NP;
                e.select_slot(sl[b]); e.reset();
                tk[b] = e.prefill_batch(P[(size_t) ks[b]].data(), par_ctx[(size_t) ks[b]], 0);
                ps[b] = par_ctx[(size_t) ks[b]];
            }
            int badt = 0, badh = 0;
            for (int i = 1; i < G; ++i) {
                e.step_greedy_multi(B, sl, tk, ps, out);
                for (int b = 0; b < B; ++b) {
                    e.compute_multi_logits(b, lg);
                    badt += (out[b] != ref[(size_t) ks[b]][(size_t) i]);
                    badh += (hash_logits(lg) != rh[(size_t) ks[b]][(size_t) i]);
                    tk[b] = ref[(size_t) ks[b]][(size_t) i]; ps[b]++;
                }
            }
            std::printf("PARITY multi B=%d steps=%d token_mismatches=%d logit_hash_mismatches=%d\n", B, (G - 1) * B, badt, badh);
            failures += badt + badh;
        }
        // Prefill of one slot interleaved with decode of the others.
        {
            int sl[3] = {1, 2, 3}, ks[3] = {0, 1 % NP, 2 % NP}, ps[3]; int32_t tk[3], out[3];
            for (int b = 0; b < 3; ++b) {
                e.select_slot(sl[b]); e.reset();
                tk[b] = e.prefill_batch(P[(size_t) ks[b]].data(), par_ctx[(size_t) ks[b]], 0); ps[b] = par_ctx[(size_t) ks[b]];
            }
            int step = 1, bad = 0;
            e.set_prefill_hook([&](int il, int) {
                if (il % 4 != 0 || step >= G) return;
                e.step_greedy_multi(3, sl, tk, ps, out);
                for (int b = 0; b < 3; ++b) {
                    e.compute_multi_logits(b, lg);
                    bad += (out[b] != ref[(size_t) ks[b]][(size_t) step]) + (hash_logits(lg) != rh[(size_t) ks[b]][(size_t) step]);
                    tk[b] = ref[(size_t) ks[b]][(size_t) step]; ps[b]++;
                }
                step++;
            });
            int k = NP - 1; e.select_slot(0); e.reset();
            int32_t t = e.prefill_batch(P[(size_t) k].data(), par_ctx[(size_t) k], 0);
            e.set_prefill_hook(nullptr);
            e.compute_last_logits(lg);
            int badp = (t != ref[(size_t) k][0]) + (hash_logits(lg) != rh[(size_t) k][0]);
            for (int i = 1; i < G; ++i) { t = e.step_greedy(t, par_ctx[(size_t) k] + i - 1); badp += (t != ref[(size_t) k][(size_t) i]); }
            std::printf("PARITY interleaved decode_steps=%d decode_mismatches=%d prefill_mismatches=%d\n", step - 1, bad, badp);
            failures += bad + badp;
        }
        // Per-slot prefix cache.
        e.enable_prefix_cache(true, 2048);
        for (int s = 0; s < 4; ++s) { e.select_slot(s); e.reset(); }
        int k = NP - 1;
        e.select_slot(2); e.prefill_cached(P[(size_t) k].data(), par_ctx[(size_t) k]);
        e.select_slot(1); e.prefill_cached(P[0].data(), par_ctx[0]);
        int c2 = e.slot_cached_prefix(2, P[(size_t) k].data(), par_ctx[(size_t) k]);
        int c0 = e.slot_cached_prefix(0, P[(size_t) k].data(), par_ctx[(size_t) k]);
        e.select_slot(2); int reused = 0;
        int32_t t = e.prefill_cached(P[(size_t) k].data(), par_ctx[(size_t) k], &reused);
        int badc = (t != ref[(size_t) k][0]) + (reused != c2) + (c0 != 0);
        std::printf("PARITY prefix-cache slot2_cached=%d reused=%d slot0_cached=%d mismatches=%d\n", c2, reused, c0, badc);
        failures += badc;
        for (int s = 0; s < 4; ++s) { e.select_slot(s); e.reset(); }
        e.enable_prefix_cache(false);
        std::printf("PARITY_RESULT %s (%d)\n", failures ? "FAIL" : "PASS", failures);
    }

    if (long_ctx > 0) {
        const int G = 64;
        const int lens[4] = {long_ctx, 700, 5000, 20000};
        std::vector<std::vector<int32_t>> P, ref(4);
        for (int k = 0; k < 4; ++k) {
            P.push_back(prompt(lens[k], k));
            e.select_slot(0); e.reset();
            auto t0 = clk::now();
            int32_t t = e.prefill_batch(P.back().data(), lens[k], 0);
            double pp = ms(t0);
            ref[(size_t) k].push_back(t);
            t0 = clk::now();
            for (int i = 1; i < G; ++i) { t = e.step_greedy(t, lens[k] + i - 1); ref[(size_t) k].push_back(t); }
            std::printf("LONG solo ctx=%d prefill=%.1f decode=%.1f\n", lens[k], 1000.0 * lens[k] / pp, 1000.0 * (G - 1) / ms(t0));
        }
        int sl[4] = {3, 2, 1, 0}, ps[4]; int32_t tk[4], out[4]; int bad = 0;
        for (int k = 0; k < 4; ++k) {
            e.select_slot(sl[k]); e.reset();
            tk[k] = e.prefill_batch(P[(size_t) k].data(), lens[k], 0); ps[k] = lens[k];
            bad += (tk[k] != ref[(size_t) k][0]);
        }
        auto t0 = clk::now();
        for (int i = 1; i < G; ++i) {
            e.step_greedy_multi(4, sl, tk, ps, out);
            for (int k = 0; k < 4; ++k) { bad += (out[k] != ref[(size_t) k][(size_t) i]); tk[k] = out[k]; ps[k]++; }
        }
        double per = 1000.0 * (G - 1) / ms(t0);
        std::printf("LONG multi B=4 per_req=%.1f agg=%.1f mismatches=%d\n", per, 4 * per, bad);
        failures += bad;
    }

    if (do_bench) {
        for (int C : bench_ctx) {
            for (int B = 1; B <= 4; ++B) {
                int sl[4], ps[4]; int32_t tk[4], out[4];
                double pp = 0;
                for (int b = 0; b < B; ++b) {
                    auto p = prompt(C, b); sl[b] = b; ps[b] = C;
                    e.select_slot(b); e.reset();
                    auto t0 = clk::now();
                    tk[b] = e.prefill_batch(p.data(), C, 0);
                    pp += ms(t0);
                }
                // warm-up steps
                auto run = [&](int n) {
                    for (int i = 0; i < n; ++i) {
                        if (B == 1) { e.select_slot(0); tk[0] = e.step_greedy(tk[0], ps[0]++); }
                        else { e.step_greedy_multi(B, sl, tk, ps, out); for (int b = 0; b < B; ++b) { tk[b] = out[b]; ps[b]++; } }
                    }
                };
                run(8);
                auto t0 = clk::now(); run(gen); double dt = ms(t0);
                double per = 1000.0 * gen / dt;
                std::printf("BENCH ctx=%d B=%d step_ms=%.2f per_req=%.1f agg=%.1f prefill=%.1f\n", C, B, dt / gen, per, per * B, 1000.0 * C * B / pp);
                if (B == 1) {
                    e.select_slot(0); e.reset(); auto p = prompt(C, 0);
                    tk[0] = e.prefill_batch(p.data(), C, 0); ps[0] = C;
                    auto t1 = clk::now();
                    for (int i = 0; i < gen; ++i) { e.step_greedy_multi(1, sl, tk, ps, out); tk[0] = out[0]; ps[0]++; }
                    double d1 = ms(t1);
                    std::printf("BENCH ctx=%d B=1(multi-path) step_ms=%.2f per_req=%.1f\n", C, d1 / gen, 1000.0 * gen / d1);
                }
            }
        }
    }
    llama_vocab_free(vocab);
    return failures ? 2 : 0;
}
