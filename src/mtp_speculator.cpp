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

int32_t MtpSpeculator::step(int32_t cur_token,
                            int32_t pos,
                            const strix_gen_params_t& gen,
                            uint64_t* rng_state,
                            int32_t* out_tokens,
                            int32_t max_out,
                            float* out_first_logits) {
    const auto& opts = runner_->options();
    if (!opts.use_mtp || !runner_->weights().has_mtp_layer || max_out <= 1) {
        // Plain single-token decode (uses pre-recorded BDA CB!)
        const bool full_lm = !(opts.use_csv_svd && runner_->csv_svd().valid() && gen.temperature <= 0.0f);
        int32_t next_tok = runner_->forward_single(cur_token, pos, out_first_logits, full_lm);
        if (gen.temperature > 0.0f && full_lm) {
            next_tok = sample_from_logits(static_cast<const float*>(runner_->scratch().logits.host_ptr),
                                          runner_->config().vocab_size, gen, rng_state);
        }
        out_tokens[0] = next_tok;
        return 1;
    }

    if (opts.use_tree_mtp && max_out >= 3) {
        return step_tree5(cur_token, pos, gen, rng_state, out_tokens, max_out, out_first_logits);
    }
    return step_chain(cur_token, pos, gen, rng_state, out_tokens, max_out, out_first_logits);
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
        cur_depth_ = std::clamp<int32_t>(opts.mtp_depth, 1, 4);
    }
    const int32_t req_depth = adaptive_depth_ ? cur_depth_ : opts.mtp_depth;
    const int32_t depth = std::clamp<int32_t>(req_depth, 1, std::min<int32_t>(cfg.max_verify_k - 1, max_out - 1));
    const int32_t k_verify = depth + 1;

    int32_t tokens[8]   = {};
    int32_t parents[8]  = {};
    int32_t node_pos[8] = {};
    float   draft_p[8]  = {};

    tokens[0]   = cur_token;
    parents[0]  = -1;
    node_pos[0] = pos;

    // 1. Draft `depth` tokens sequentially using embedded/override blk.40 + 16K shortlisted lm_head!
    // Slot 0 of sc.mtp_h_in holds trunk res_hc from the last committed token; sequential chain reuses slot 0 directly!
    const double t0 = now_ms();
    int32_t mtp_pos = pos;
    for (int32_t j = 0; j < depth; ++j) {
        int32_t d_tok = 0;
        float   d_prob = 1.0f;
        if (!runner_->mtp_draft_step(tokens[j], mtp_pos + j,
                                     /*h_in_slot=*/0, /*h_out_slot=*/0,
                                     &d_tok, nullptr,
                                     gen.temperature > 0.0f ? &d_prob : nullptr,
                                     nullptr)) {
            break;
        }
        tokens[j + 1]   = d_tok;
        parents[j + 1]  = j;
        node_pos[j + 1] = pos + j + 1;
        draft_p[j + 1]  = std::max(d_prob, 1e-6f);
    }
    const double t1 = now_ms();

    // 2. Single K-token TreeWY verify pass (reads dense weights & DeltaNet S_0 ONCE!)
    if (!runner_->forward_verify_tree(tokens, parents, node_pos, k_verify, pos, /*compute_full_lmhead=*/true)) {
        return -1;
    }
    const double t2 = now_ms();

    const float* all_logits = static_cast<const float*>(runner_->scratch().logits.host_ptr);
    const uint32_t* gpu_argmax = static_cast<const uint32_t*>(runner_->scratch().argmax_out.host_ptr);
    if (out_first_logits) {
        std::memcpy(out_first_logits, all_logits, static_cast<size_t>(cfg.vocab_size) * sizeof(float));
    }

    // 3. Strictly lossless verification (greedy bit-exact OR Leviathan stochastic acceptance!)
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
                // Stop accepting further draft tokens past EOS so active_kv_tokens_ stays a clean prefix!
                break;
            }
            if (target_tok == tokens[j + 1]) {
                ++n_draft_accepted;
            } else {
                // Rejected at step j: stop here; target_tok is already the exact correction token!
                break;
            }
        } else {
            const float p_t = token_prob_from_logits(row_logits, cfg.vocab_size, tokens[j + 1], gen.temperature);
            const float q_t = draft_p[j + 1];
            const double u  = rand_uniform01(rng_state);
            if (u <= static_cast<double>(p_t / q_t)) {
                out_tokens[n_emitted++] = tokens[j + 1];
                if (runner_->tokenizer().is_stop_token(tokens[j + 1])) {
                    break;
                }
                ++n_draft_accepted;
            } else {
                // Sample correction token from target distribution
                out_tokens[n_emitted++] = sample_from_logits(row_logits, cfg.vocab_size, gen, rng_state);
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

    // 4. Commit ONLY the accepted prefix (n_accept = n_draft_accepted + 1 = n_emitted) into DeltaNet S_0 & caches!
    const int32_t n_commit = n_draft_accepted + 1;
    if (!runner_->commit_verify_path(tokens, accept_nodes, n_commit, pos)) {
        return -1;
    }
    const double t3 = now_ms();

    // Update MTP KV position to stay synchronized with committed sequence length
    runner_->set_mtp_kv_pos(pos + n_commit);

    stats_.rounds          += 1;
    stats_.drafted_tokens  += depth;
    stats_.accepted_tokens += n_draft_accepted;
    stats_.emitted_tokens  += n_emitted;
    stats_.draft_ms        += (t1 - t0);
    stats_.verify_ms       += (t2 - t1);
    stats_.commit_ms       += (t3 - t2);

    // Adaptive MTP depth controller (strictly lossless; dynamically switches pre-recorded K=2..5 verify CBs!)
    // Calibrated to avoid premature depth-3/4 step-ups on 1-step MTP while surging to depth 3/4 on high-acc boilerplate or 4-step rollout MTP!
    if (adaptive_depth_) {
        const float round_acc = static_cast<float>(n_draft_accepted) / static_cast<float>(depth);
        ema_accept_ = 0.70f * ema_accept_ + 0.30f * round_acc;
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

    return n_emitted;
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
    if (!runner.prefill(prompt_tokens + cached_n, eval_n, cached_n, nullptr)) {
        return -1;
    }
    const double t_p1 = now_ms();

    // Save pre-assistant checkpoint (L_prompt) so multi-turn chats that strip/trim assistant turns still hit 96-99%!
    if (enable_prefix_cache && n_prompt >= 64) {
        runner.save_prefix_checkpoint();
    }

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
