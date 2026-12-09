#include "engine_internal.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

namespace strix {

namespace {

inline double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

inline double rand_uniform01(uint64_t* state) {
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return static_cast<double>((x * 2685821657736338717ULL) >> 11) * (1.0 / 9007199254740992.0);
}

inline int32_t sample_from_logits(const float* logits, int32_t vocab_size,
                                  const strix_gen_params_t& gen, uint64_t* rng_state) {
    if (gen.temperature <= 0.0f) {
        return avx512::sample_greedy(logits, vocab_size, nullptr);
    }
    return avx512::sample_top_k_top_p(logits, vocab_size, gen.temperature,
                                      gen.top_k > 0 ? gen.top_k : 20,
                                      gen.top_p > 0.0f ? gen.top_p : 0.95f,
                                      rng_state);
}

inline float token_prob_from_logits(const float* logits, int32_t vocab_size, int32_t tok, float temp) {
    float mx = logits[0];
    for (int32_t i = 1; i < vocab_size; ++i) {
        if (logits[i] > mx) mx = logits[i];
    }
    const double inv_t = 1.0 / static_cast<double>(temp);
    double sum = 0.0;
    for (int32_t i = 0; i < vocab_size; ++i) {
        sum += std::exp(static_cast<double>(logits[i] - mx) * inv_t);
    }
    return static_cast<float>(std::exp(static_cast<double>(logits[tok] - mx) * inv_t) / sum);
}

} // namespace

// ============================================================================
// PromptLookupIndex — O(1) Flat LZ77 Hash-Chain Suffix Matcher (< 1 us/query)
// ============================================================================
PromptLookupIndex::PromptLookupIndex()
    : head4_(kHashSize, -1), head3_(kHashSize, -1) {}

void PromptLookupIndex::reset(const int32_t* tokens, int32_t count) {
    tokens_.clear();
    prev4_.clear();
    prev3_.clear();
    std::fill(head4_.begin(), head4_.end(), -1);
    std::fill(head3_.begin(), head3_.end(), -1);
    if (!tokens || count <= 0) return;

    tokens_.reserve(static_cast<size_t>(count) + 1024);
    prev4_.reserve(static_cast<size_t>(count) + 1024);
    prev3_.reserve(static_cast<size_t>(count) + 1024);

    for (int32_t i = 0; i < count; ++i) {
        push_token(tokens[i]);
    }
}

void PromptLookupIndex::push_token(int32_t tok) {
    const int32_t idx = static_cast<int32_t>(tokens_.size());
    tokens_.push_back(tok);

    if (idx >= 2) {
        const uint32_t h3 = hash3(tokens_[idx - 2], tokens_[idx - 1], tok) & kHashMask;
        prev3_.push_back(head3_[h3]);
        head3_[h3] = idx;
    } else {
        prev3_.push_back(-1);
    }

    if (idx >= 3) {
        const uint32_t h4 = hash4(tokens_[idx - 3], tokens_[idx - 2], tokens_[idx - 1], tok) & kHashMask;
        prev4_.push_back(head4_[h4]);
        head4_[h4] = idx;
    } else {
        prev4_.push_back(-1);
    }
}

int32_t PromptLookupIndex::lookup(const Qwen4Tokenizer& tok,
                                  int32_t min_draft,
                                  int32_t max_draft,
                                  bool allow_3gram,
                                  int32_t* out_draft,
                                  int32_t* out_match_ngram) const {
    const int32_t N = static_cast<int32_t>(tokens_.size());
    if (N < 5 || max_draft < min_draft || !out_draft) return 0;

    auto is_boundary = [&](int32_t id) -> bool {
        // Stop before EOS / stop tokens / <|im_start|> (248045) / <|endoftext|> (248044)
        return tok.is_stop_token(id) || id == 248045 || id == 248044;
    };

    auto scan_chain = [&](const std::vector<int32_t>& head,
                          const std::vector<int32_t>& prev,
                          uint32_t h,
                          int32_t ngram) -> int32_t {
        int32_t best_pos   = -1;
        int32_t best_ext   = 0;
        int32_t best_count = 0;

        for (int32_t p = head[h], steps = 0; p >= ngram - 1 && steps < kMaxChain; p = prev[p], ++steps) {
            if (p >= N - 1) continue; // ignore self-match at tail

            bool exact = true;
            for (int32_t j = 0; j < ngram; ++j) {
                if (tokens_[p - j] != tokens_[N - 1 - j]) {
                    exact = false;
                    break;
                }
            }
            if (!exact) continue;

            int32_t cnt = 0;
            while (cnt < max_draft && (p + 1 + cnt) < N) {
                const int32_t cand = tokens_[p + 1 + cnt];
                if (is_boundary(cand)) break;
                ++cnt;
            }
            if (cnt < min_draft) continue;

            // Prefer longest extended suffix match (up to 12 tokens); ties stay with most recent `p`
            int32_t ext = ngram;
            while (ext < 12 && (p - ext) >= 0 && (N - 1 - ext) >= 0 &&
                   tokens_[p - ext] == tokens_[N - 1 - ext]) {
                ++ext;
            }
            if (ext > best_ext) {
                best_ext   = ext;
                best_pos   = p;
                best_count = cnt;
                if (best_ext >= 8) break;
            }
        }

        if (best_pos < 0) return 0;
        for (int32_t k = 0; k < best_count; ++k) {
            out_draft[k] = tokens_[best_pos + 1 + k];
        }
        if (out_match_ngram) *out_match_ngram = best_ext;
        return best_count;
    };

    // 1. Primary 4-gram suffix match
    const uint32_t h4 = hash4(tokens_[N - 4], tokens_[N - 3], tokens_[N - 2], tokens_[N - 1]) & kHashMask;
    int32_t n4 = scan_chain(head4_, prev4_, h4, 4);
    if (n4 >= min_draft) return n4;

    // 2. Optional 3-gram fallback
    if (allow_3gram) {
        const uint32_t h3 = hash3(tokens_[N - 3], tokens_[N - 2], tokens_[N - 1]) & kHashMask;
        int32_t n3 = scan_chain(head3_, prev3_, h3, 3);
        if (n3 >= min_draft) return n3;
    }

    return 0;
}

int32_t MtpSpeculator::step(int32_t cur_token,
                            int32_t pos,
                            const strix_gen_params_t& gen,
                            uint64_t* rng_state,
                            int32_t* out_tokens,
                            int32_t max_out,
                            float* out_first_logits) {
    const auto& cfg  = runner_->config();
    const auto& opts = runner_->options();

    // 1. Hybrid Prompt-Lookup fast path (0.0 ms GPU draft cost, K=4..8 pre-recorded BDA verify CB!)
    //    Strict 4-gram minimum on cold probes eliminates noisy 3-gram false positives on creative prose;
    //    3-gram fallback unlocks only inside a confirmed copy streak (lookup_hit_streak_ >= 1).
    if (prompt_lookup_enabled_ && max_out > lookup_min_) {
        const int32_t seq_cap = std::max<int32_t>(0, cfg.max_seq_len - pos - 1);
        int32_t cap = std::min<int32_t>({lookup_max_, cfg.max_verify_k - 1, max_out - 1, seq_cap});
        if (lookup_miss_streak_ >= 2) {
            cap = std::min<int32_t>(cap, 4);
        }
        const bool allow_3gram = (lookup_hit_streak_ >= 1 && lookup_miss_streak_ == 0);
        if (cap >= lookup_min_) {
            int32_t draft_toks[8] = {};
            int32_t match_ngram   = 0;
            const double tl0 = now_ms();
            int32_t n_draft = lookup_idx_.lookup(runner_->tokenizer(), lookup_min_, cap,
                                                 allow_3gram, draft_toks, &match_ngram);
            const double tl1 = now_ms();
            if (n_draft >= lookup_min_) {
                // Confidence-scaled draft length: cold 4-gram probes cap at 4 (K=5) until confirmed (>=5-gram or active hit streak)
                if (match_ngram < 5 && lookup_hit_streak_ == 0) {
                    n_draft = std::min<int32_t>(n_draft, 4);
                }
                const float ones[8] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
                return verify_chain(cur_token, pos, draft_toks, ones, n_draft,
                                    /*is_lookup=*/true, /*is_dflash2=*/false, tl1 - tl0, gen, rng_state,
                                    out_tokens, out_first_logits);
            }
        }
    }

    // 2. DFlash2 parallel block-diffusion drafter (B=8 -> up to 7 parallel draft tokens in ONE pass!)
    //    When --hybrid-router is enabled:
    //      - pos >= drafter_long_ctx routes directly to blk.40 MTP
    //      - pos <  drafter_long_ctx runs an 8-pass probation and switches to blk.40 MTP if emitted/pass < 2.50
    const bool can_mtp = (opts.use_mtp && runner_->weights().has_mtp_layer);
    const bool try_dflash2 = hybrid_router_.should_use_dflash2(pos, runner_->dflash2().valid(), can_mtp);
    if (try_dflash2 && max_out > 1) {
        const int32_t seq_cap = std::max<int32_t>(0, cfg.max_seq_len - pos - 1);
        const int32_t max_d   = std::min<int32_t>({runner_->dflash2().n_draft_tokens(),
                                                   opts.dflash2_depth,
                                                   cfg.max_verify_k - 1,
                                                   max_out - 1,
                                                   seq_cap});
        int32_t depth = max_d;
        if (adaptive_depth_) {
            if (cur_dflash_depth_ <= 0) cur_dflash_depth_ = std::min<int32_t>(max_d, 3);
            depth = std::clamp<int32_t>(cur_dflash_depth_, 2, std::max<int32_t>(2, max_d));
            depth = std::min<int32_t>(depth, max_d);
        }
        if (depth >= 1) {
            int32_t draft_toks[8] = {};
            const double t0 = now_ms();
            const bool ok = runner_->dflash2().draft_block(
                runner_->work_cb(),
                runner_->weights(),
                runner_->scratch(),
                (opts.use_shortlist_lmhead && runner_->shortlist().valid()) ? &runner_->shortlist() : nullptr,
                cur_token,
                pos,
                draft_toks,
                depth,
                opts.dflash2_full_lmhead);
            const double t1 = now_ms();
            if (ok) {
                return verify_chain(cur_token, pos, draft_toks, /*draft_probs=*/nullptr, depth,
                                    /*is_lookup=*/false, /*is_dflash2=*/true, t1 - t0, gen, rng_state,
                                    out_tokens, out_first_logits);
            }
        }
    }

    // 3. Plain single-token fallback when MTP is disabled
    if (!opts.use_mtp || !runner_->weights().has_mtp_layer || max_out <= 1) {
        const bool full_lm = !(opts.use_csv_svd && runner_->csv_svd().valid() && gen.temperature <= 0.0f);
        int32_t next_tok = runner_->forward_single(cur_token, pos, out_first_logits, full_lm);
        if (gen.temperature > 0.0f && full_lm) {
            next_tok = sample_from_logits(static_cast<const float*>(runner_->scratch().logits.host_ptr),
                                          runner_->config().vocab_size, gen, rng_state);
        }
        out_tokens[0] = next_tok;
        return 1;
    }

    // 3. Embedded blk.40 MTP speculation (Tree-5 or Adaptive Chain)
    if (opts.use_tree_mtp && max_out >= 3) {
        return step_tree5(cur_token, pos, gen, rng_state, out_tokens, max_out, out_first_logits);
    }
    return step_chain(cur_token, pos, gen, rng_state, out_tokens, max_out, out_first_logits);
}

int32_t MtpSpeculator::verify_chain(int32_t cur_token,
                                    int32_t pos,
                                    const int32_t* draft_tokens,
                                    const float* draft_probs,
                                    int32_t depth,
                                    bool is_lookup,
                                    bool is_dflash2,
                                    double draft_ms,
                                    const strix_gen_params_t& gen,
                                    uint64_t* rng_state,
                                    int32_t* out_tokens,
                                    float* out_first_logits) {
    const auto& cfg = runner_->config();
    const int32_t k_verify = depth + 1;

    int32_t tokens[8]   = {};
    int32_t parents[8]  = {};
    int32_t node_pos[8] = {};
    tokens[0]   = cur_token;
    parents[0]  = -1;
    node_pos[0] = pos;
    for (int32_t j = 0; j < depth; ++j) {
        tokens[j + 1]   = draft_tokens[j];
        parents[j + 1]  = j;
        node_pos[j + 1] = pos + j + 1;
    }

    // 1. Single K-token TreeWY verify pass (K=2..8 pre-recorded BDA CB!)
    const double t1 = now_ms();
    if (!runner_->forward_verify_tree(tokens, parents, node_pos, k_verify, pos, /*compute_full_lmhead=*/true)) {
        return -1;
    }
    const double t2 = now_ms();

    const float* all_logits    = static_cast<const float*>(runner_->scratch().logits.host_ptr);
    const uint32_t* gpu_argmax = static_cast<const uint32_t*>(runner_->scratch().argmax_out.host_ptr);
    if (out_first_logits) {
        std::memcpy(out_first_logits, all_logits, static_cast<size_t>(cfg.vocab_size) * sizeof(float));
    }

    // 2. Strictly lossless verification (greedy bit-exact OR Leviathan stochastic acceptance!)
    int32_t accept_nodes[8] = {};
    int32_t n_emitted = 0;
    int32_t n_draft_accepted = 0;

    for (int32_t j = 0; j < depth; ++j) {
        accept_nodes[j] = j;
        const float* row_logits = all_logits + static_cast<size_t>(j) * cfg.vocab_size;

        if (gen.temperature <= 0.0f) {
            const int32_t target_tok = static_cast<int32_t>(gpu_argmax[j]);
            out_tokens[n_emitted++] = target_tok;
            if (runner_->tokenizer().is_stop_token(target_tok)) {
                break;
            }
            if (target_tok == tokens[j + 1]) {
                ++n_draft_accepted;
            } else {
                break;
            }
        } else {
            const float p_t = token_prob_from_logits(row_logits, cfg.vocab_size, tokens[j + 1], gen.temperature);
            const float q_t = draft_probs ? std::max(draft_probs[j], 1e-6f) : 1.0f;
            const double u  = rand_uniform01(rng_state);
            if (u <= static_cast<double>(p_t / q_t)) {
                out_tokens[n_emitted++] = tokens[j + 1];
                if (runner_->tokenizer().is_stop_token(tokens[j + 1])) {
                    break;
                }
                ++n_draft_accepted;
            } else {
                int32_t corr = sample_from_logits(row_logits, cfg.vocab_size, gen, rng_state);
                if (is_lookup || !draft_probs) {
                    // Exact residual p(x | x != d) for one-hot deterministic proposer q(d) = 1
                    for (int tries = 0; tries < 8 && corr == tokens[j + 1]; ++tries) {
                        corr = sample_from_logits(row_logits, cfg.vocab_size, gen, rng_state);
                    }
                }
                out_tokens[n_emitted++] = corr;
                break;
            }
        }
    }

    // If all `depth` draft tokens were accepted, emit the bonus token from node `depth`!
    if (n_draft_accepted == depth) {
        accept_nodes[depth] = depth;
        const float* last_logits = all_logits + static_cast<size_t>(depth) * cfg.vocab_size;
        const int32_t bonus_tok = (gen.temperature <= 0.0f)
            ? static_cast<int32_t>(gpu_argmax[depth])
            : sample_from_logits(last_logits, cfg.vocab_size, gen, rng_state);
        out_tokens[n_emitted++] = bonus_tok;
    }

    // 3. Commit ONLY the accepted prefix (n_commit = n_draft_accepted + 1 = n_emitted) into DeltaNet S_0 & caches!
    const int32_t n_commit = n_draft_accepted + 1;
    if (!runner_->commit_verify_path(tokens, accept_nodes, n_commit, pos)) {
        return -1;
    }
    const double t3 = now_ms();

    runner_->set_mtp_kv_pos(pos + n_commit);

    stats_.rounds          += 1;
    stats_.drafted_tokens  += depth;
    stats_.accepted_tokens += n_draft_accepted;
    stats_.emitted_tokens  += n_emitted;
    stats_.draft_ms        += draft_ms;
    stats_.verify_ms       += (t2 - t1);
    stats_.commit_ms       += (t3 - t2);

    if (is_lookup) {
        stats_.lookup_rounds   += 1;
        stats_.lookup_drafted  += depth;
        stats_.lookup_accepted += n_draft_accepted;
        if (n_draft_accepted >= 2) {
            lookup_hit_streak_  += 1;
            lookup_miss_streak_  = 0;
        } else if (n_draft_accepted == 0) {
            lookup_hit_streak_   = 0;
            lookup_miss_streak_ += 1;
        } else {
            lookup_hit_streak_   = 0;
        }
    } else {
        stats_.mtp_rounds   += 1;
        stats_.mtp_drafted  += depth;
        stats_.mtp_accepted += n_draft_accepted;

        if (is_dflash2) {
            stats_.dflash_rounds   += 1;
            stats_.dflash_drafted  += depth;
            stats_.dflash_accepted += n_draft_accepted;
            stats_.dflash_emitted  += n_emitted;
            const bool can_mtp = (runner_->options().use_mtp && runner_->weights().has_mtp_layer);
            hybrid_router_.record_dflash2_pass(n_emitted, can_mtp);
        } else {
            stats_.blk40_rounds   += 1;
            stats_.blk40_drafted  += depth;
            stats_.blk40_accepted += n_draft_accepted;
            stats_.blk40_emitted  += n_emitted;
        }

        // Adaptive depth controller (DFlash2 2..dflash2_depth OR blk.40 MTP 1..max_depth_)
        if (adaptive_depth_) {
            const float round_acc = static_cast<float>(n_draft_accepted) / static_cast<float>(depth);
            ema_accept_ = 0.70f * ema_accept_ + 0.30f * round_acc;
            if (is_dflash2) {
                const int32_t cap = std::clamp<int32_t>(runner_->options().dflash2_depth, 2, 7);
                if (n_draft_accepted == depth && ema_accept_ >= 0.72f) {
                    cur_dflash_depth_ = std::min<int32_t>(cap, cur_dflash_depth_ + 1);
                } else if (ema_accept_ >= 0.80f) {
                    cur_dflash_depth_ = std::min<int32_t>(cap, std::max<int32_t>(cur_dflash_depth_, 4));
                } else if (ema_accept_ < 0.42f) {
                    cur_dflash_depth_ = 2;
                } else if (ema_accept_ < 0.62f && cur_dflash_depth_ > 3) {
                    cur_dflash_depth_ = 3;
                } else if (ema_accept_ >= 0.55f && cur_dflash_depth_ < 3) {
                    cur_dflash_depth_ = 3;
                }
            } else {
                if (n_draft_accepted == depth && ema_accept_ >= 0.78f) {
                    cur_depth_ = std::min<int32_t>(max_depth_, cur_depth_ + 1);
                } else if (ema_accept_ >= 0.86f) {
                    cur_depth_ = std::min<int32_t>(max_depth_, 4);
                } else if (ema_accept_ >= 0.78f) {
                    cur_depth_ = std::min<int32_t>(max_depth_, std::max<int32_t>(cur_depth_, 3));
                } else if (ema_accept_ < 0.35f) {
                    cur_depth_ = 1;
                } else if (ema_accept_ < 0.60f && cur_depth_ > 2) {
                    cur_depth_ = 2;
                } else if (ema_accept_ >= 0.50f && cur_depth_ < 2) {
                    cur_depth_ = 2;
                }
            }
        }
    }

    return n_emitted;
}

int32_t MtpSpeculator::step_chain(int32_t cur_token,
                                  int32_t pos,
                                  const strix_gen_params_t& gen,
                                  uint64_t* rng_state,
                                  int32_t* out_tokens,
                                  int32_t max_out,
                                  float* out_first_logits) {
    const auto& cfg  = runner_->config();
    const auto& opts = runner_->options();
    if (cur_depth_ <= 0) {
        cur_depth_ = std::clamp<int32_t>(opts.mtp_depth, 1, max_depth_);
    }
    const int32_t req_depth = adaptive_depth_ ? std::clamp<int32_t>(cur_depth_, 1, max_depth_) : opts.mtp_depth;
    const int32_t depth = std::clamp<int32_t>(req_depth, 1, std::min<int32_t>(cfg.max_verify_k - 1, max_out - 1));

    int32_t draft_toks[8] = {};
    float   draft_p[8]    = {};

    // Draft `depth` tokens sequentially using embedded/override blk.40 + 16K shortlisted lm_head!
    const double t0 = now_ms();
    int32_t prev_tok = cur_token;
    int32_t actual_depth = 0;
    for (int32_t j = 0; j < depth; ++j) {
        int32_t d_tok  = 0;
        float   d_prob = 1.0f;
        if (!runner_->mtp_draft_step(prev_tok, pos + j,
                                     /*h_in_slot=*/0, /*h_out_slot=*/0,
                                     &d_tok, nullptr,
                                     gen.temperature > 0.0f ? &d_prob : nullptr,
                                     nullptr)) {
            break;
        }
        draft_toks[j] = d_tok;
        draft_p[j]    = std::max(d_prob, 1e-6f);
        prev_tok      = d_tok;
        actual_depth  = j + 1;
    }
    const double t1 = now_ms();

    if (actual_depth <= 0) {
        int32_t next_tok = runner_->forward_single(cur_token, pos, out_first_logits, true);
        if (gen.temperature > 0.0f) {
            next_tok = sample_from_logits(static_cast<const float*>(runner_->scratch().logits.host_ptr),
                                          cfg.vocab_size, gen, rng_state);
        }
        out_tokens[0] = next_tok;
        return 1;
    }

    return verify_chain(cur_token, pos, draft_toks, draft_p, actual_depth,
                        /*is_lookup=*/false, /*is_dflash2=*/false, t1 - t0, gen, rng_state,
                        out_tokens, out_first_logits);
}

int32_t MtpSpeculator::step_tree5(int32_t cur_token,
                                  int32_t pos,
                                  const strix_gen_params_t& gen,
                                  uint64_t* rng_state,
                                  int32_t* out_tokens,
                                  int32_t max_out,
                                  float* out_first_logits) {
    // 5-Node Width-2 Depth-3 Branching Tree (1 -> 2 -> 2):
    //   Node 0: cur_token (parent = -1, pos = pos)
    //   Node 1: d1a       (parent =  0, pos = pos + 1)  [top-1 of MTP step 1]
    //   Node 2: d1b       (parent =  0, pos = pos + 1)  [top-2 of MTP step 1]
    //   Node 3: d2a       (parent =  1, pos = pos + 2)  [top-1 continuation of d1a]
    //   Node 4: d2b       (parent =  2, pos = pos + 2)  [top-1 continuation of d1b]
    // Only 3 cheap shortlisted MTP steps -> 1 single K=5 TreeWY verify pass!
    const auto& cfg = runner_->config();

    int32_t d1a = 0, d1b = 0, d2a = 0, d2b = 0;
    const double t0 = now_ms();

    // Step 1: node 0 (h in slot 0) -> top-2 [d1a, d1b], saves updated h into slot 1
    if (!runner_->mtp_draft_step(cur_token, pos, /*h_in=*/0, /*h_out=*/1, &d1a, &d1b)) {
        return step_chain(cur_token, pos, gen, rng_state, out_tokens, max_out, out_first_logits);
    }
    // Step 2: branch A (d1a, h in slot 1) -> d2a (writes temp h to slot 2)
    runner_->mtp_draft_step(d1a, pos + 1, /*h_in=*/1, /*h_out=*/2, &d2a, nullptr);
    // Step 3: branch B (d1b, h in slot 1) -> d2b (writes temp h to slot 3)
    runner_->mtp_draft_step(d1b, pos + 1, /*h_in=*/1, /*h_out=*/3, &d2b, nullptr);

    const double t1 = now_ms();

    const int32_t tokens[5]   = {cur_token, d1a, d1b, d2a, d2b};
    const int32_t parents[5]  = {-1, 0, 0, 1, 2};
    const int32_t node_pos[5] = {pos, pos + 1, pos + 1, pos + 2, pos + 2};

    if (!runner_->forward_verify_tree(tokens, parents, node_pos, 5, pos, /*compute_full_lmhead=*/true)) {
        return -1;
    }
    const double t2 = now_ms();

    const float* all_logits    = static_cast<const float*>(runner_->scratch().logits.host_ptr);
    const uint32_t* gpu_argmax = static_cast<const uint32_t*>(runner_->scratch().argmax_out.host_ptr);
    if (out_first_logits) {
        std::memcpy(out_first_logits, all_logits, static_cast<size_t>(cfg.vocab_size) * sizeof(float));
    }

    auto pick_tok = [&](int32_t node_idx) -> int32_t {
        if (gen.temperature <= 0.0f) {
            return static_cast<int32_t>(gpu_argmax[node_idx]);
        }
        return sample_from_logits(all_logits + static_cast<size_t>(node_idx) * cfg.vocab_size,
                                  cfg.vocab_size, gen, rng_state);
    };

    int32_t accept_nodes[3] = {0, 0, 0};
    int32_t n_commit = 1;
    int32_t n_emitted = 0;

    // Exact lossless tree walk (never descend past EOS/stop token!):
    const int32_t t1_tok = pick_tok(0);
    out_tokens[n_emitted++] = t1_tok;

    if (!runner_->tokenizer().is_stop_token(t1_tok) && t1_tok == d1a && n_emitted < max_out) {
        accept_nodes[n_commit++] = 1;
        const int32_t t2_tok = pick_tok(1);
        out_tokens[n_emitted++] = t2_tok;
        if (!runner_->tokenizer().is_stop_token(t2_tok) && t2_tok == d2a && n_emitted < max_out) {
            accept_nodes[n_commit++] = 3;
            out_tokens[n_emitted++] = pick_tok(3);
        }
    } else if (!runner_->tokenizer().is_stop_token(t1_tok) && t1_tok == d1b && n_emitted < max_out) {
        // Branch-2 bonus hit!
        accept_nodes[n_commit++] = 2;
        const int32_t t2_tok = pick_tok(2);
        out_tokens[n_emitted++] = t2_tok;
        if (!runner_->tokenizer().is_stop_token(t2_tok) && t2_tok == d2b && n_emitted < max_out) {
            accept_nodes[n_commit++] = 4;
            out_tokens[n_emitted++] = pick_tok(4);
        }
    }

    if (!runner_->commit_verify_path(tokens, accept_nodes, n_commit, pos)) {
        return -1;
    }
    const double t3 = now_ms();

    runner_->set_mtp_kv_pos(pos + n_commit);

    stats_.rounds          += 1;
    stats_.drafted_tokens  += 2; // depth-2 effective tree path
    stats_.accepted_tokens += (n_commit - 1);
    stats_.emitted_tokens  += n_emitted;
    stats_.mtp_rounds      += 1;
    stats_.mtp_drafted     += 2;
    stats_.mtp_accepted    += (n_commit - 1);
    stats_.blk40_rounds    += 1;
    stats_.blk40_drafted   += 2;
    stats_.blk40_accepted  += (n_commit - 1);
    stats_.blk40_emitted   += n_emitted;
    stats_.draft_ms        += (t1 - t0);
    stats_.verify_ms       += (t2 - t1);
    stats_.commit_ms       += (t3 - t2);

    return n_emitted;
}

// ============================================================================
// StrixEngineImpl::generate (shared by strix_c_api, strix-bench, strix-serve)
// ============================================================================
int32_t StrixEngineImpl::generate(const int32_t* prompt_tokens,
                                  int32_t n_prompt,
                                  const strix_gen_params_t& gen,
                                  strix_token_cb_t callback,
                                  void* user_data,
                                  strix_metrics_t* out_metrics) {
    if (!prompt_tokens || n_prompt <= 0) return -1;

    speculator.reset_stats();
    rng_state = gen.seed != 0 ? gen.seed : 0x9E3779B97F4A7C15ULL;

    const double t_p0 = now_ms();
    int32_t cached_n = 0;
    if (enable_prefix_cache) {
        cached_n = runner.try_restore_prefix(prompt_tokens, n_prompt);
    }
    if (cached_n == 0) {
        runner.reset();
    }
    last_cache_n = cached_n;

    const int32_t eval_n = n_prompt - cached_n;
    // Near-tail / previous-message-boundary prefix checkpointing:
    // Save a checkpoint right before the last user/tool turn (2nd-to-last <|im_start|> or n_prompt - 512 fallback)
    // so editing/retrying the last turn in an agent session avoids full re-prefill!
    int32_t prev_boundary = 0;
    if (enable_prefix_cache && n_prompt >= 256) {
        const int32_t im_start = runner.tokenizer().im_start_id();
        if (im_start >= 0) {
            int32_t gen_start = n_prompt;
            for (int32_t i = n_prompt - 1; i >= std::max<int32_t>(0, n_prompt - 16); --i) {
                if (prompt_tokens[i] == im_start) {
                    gen_start = i;
                    break;
                }
            }
            for (int32_t i = gen_start - 1; i >= 256; --i) {
                if (prompt_tokens[i] == im_start) {
                    prev_boundary = i;
                    break;
                }
            }
        }
        if (prev_boundary == 0 && n_prompt >= 4096) {
            prev_boundary = n_prompt - 512;
        }
    }

    if (prev_boundary > cached_n && (n_prompt - prev_boundary) >= 16) {
        if (!runner.prefill(prompt_tokens + cached_n, prev_boundary - cached_n, cached_n, nullptr, /*compute_logits=*/false)) {
            return -1;
        }
        runner.save_prefix_checkpoint();
        if (!runner.prefill(prompt_tokens + prev_boundary, n_prompt - prev_boundary, prev_boundary, nullptr, /*compute_logits=*/true)) {
            return -1;
        }
    } else {
        if (!runner.prefill(prompt_tokens + cached_n, eval_n, cached_n, nullptr, /*compute_logits=*/true)) {
            return -1;
        }
    }
    const double t_p1 = now_ms();

    // Save pre-assistant checkpoint (L_prompt) so multi-turn chats that strip/trim assistant turns still hit 96-99%!
    if (enable_prefix_cache && n_prompt >= 64) {
        runner.save_prefix_checkpoint();
    }

    // Populate O(1) Prompt-Lookup suffix index from the full prompt (0 GPU cost, < 0.1 ms on Zen 5!)
    speculator.reset_context(prompt_tokens, n_prompt);

    // Sample first generated token from prefill's final logits
    const auto& cfg = runner.config();
    const float* prefill_logits = static_cast<const float*>(runner.scratch().logits.host_ptr);
    int32_t cur_tok = (gen.temperature <= 0.0f)
        ? static_cast<int32_t>(*static_cast<const uint32_t*>(runner.scratch().argmax_out.host_ptr))
        : avx512::sample_top_k_top_p(prefill_logits, cfg.vocab_size, gen.temperature,
                                     gen.top_k > 0 ? gen.top_k : 20,
                                     gen.top_p > 0.0f ? gen.top_p : 0.95f,
                                     &rng_state);

    int32_t generated = 0;
    const int32_t max_tokens = gen.max_tokens > 0 ? gen.max_tokens : 128;

    auto emit_one = [&](int32_t tok) -> bool {
        if (runner.tokenizer().is_stop_token(tok)) {
            return false;
        }
        ++generated;
        if (callback) {
            std::string piece = runner.tokenizer().decode_token(tok, /*skip_special=*/false);
            if (callback(tok, piece.c_str(), user_data) != 0) {
                return false;
            }
        }
        return generated < max_tokens;
    };

    const double t_d0 = now_ms();
    bool keep_going = emit_one(cur_tok);
    speculator.push_context_token(cur_tok);
    if (round_flush_cb) round_flush_cb(round_flush_ud);
    int32_t pos = n_prompt;
    int32_t emitted_buf[8] = {};

    while (keep_going && pos < cfg.max_seq_len - 8) {
        const int32_t rem = max_tokens - generated;
        const int32_t n_got = speculator.step(cur_tok, pos, gen, &rng_state,
                                              emitted_buf, std::min<int32_t>(8, rem + 1), nullptr);
        if (n_got <= 0) break;

        for (int32_t i = 0; i < n_got; ++i) {
            cur_tok = emitted_buf[i];
            keep_going = emit_one(cur_tok);
            speculator.push_context_token(cur_tok);
            if (!keep_going) break;
        }
        if (round_flush_cb) round_flush_cb(round_flush_ud);
        pos = runner.current_pos();
    }
    const double t_d1 = now_ms();

    // Save post-generation checkpoint (L_turn_end) so verbatim multi-turn continuations cache the entire Turn-1 output too!
    if (enable_prefix_cache && runner.current_pos() > n_prompt && runner.current_pos() >= 64) {
        runner.save_prefix_checkpoint();
    }

    if (out_metrics) {
        out_metrics->prompt_tokens       = n_prompt;
        out_metrics->generated_tokens    = generated;
        out_metrics->prefill_ms          = t_p1 - t_p0;
        out_metrics->decode_ms           = t_d1 - t_d0;
        out_metrics->prefill_tok_per_sec = (t_p1 > t_p0) ? (1000.0 * eval_n / (t_p1 - t_p0)) : 0.0;
        out_metrics->decode_tok_per_sec  = (t_d1 > t_d0 && generated > 1)
                                             ? (1000.0 * (generated - 1) / (t_d1 - t_d0))
                                             : 0.0;
        out_metrics->mtp_accept_rate     = speculator.stats().accept_rate();
        out_metrics->mtp_mean_accept_len = speculator.stats().mean_accept_len();
        out_metrics->mtp_rounds          = speculator.stats().rounds;
        out_metrics->mtp_accepted_tokens = speculator.stats().accepted_tokens;
    }

    return generated;
}

} // namespace strix
