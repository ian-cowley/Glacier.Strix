#include "engine_internal.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

// Minimal self-contained JSON helpers for reading /tmp/strix_golden/*.json
std::string read_file_str(const std::string& path) {
    std::ifstream f(path);
    if (!f) return "";
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

std::vector<int32_t> extract_int_array(const std::string& json, const std::string& key) {
    std::vector<int32_t> out;
    const std::string needle = "\"" + key + "\"";
    size_t p = json.find(needle);
    if (p == std::string::npos) return out;
    p = json.find('[', p + needle.size());
    if (p == std::string::npos) return out;
    ++p;
    while (p < json.size()) {
        while (p < json.size() && (json[p] == ' ' || json[p] == '\n' || json[p] == '\r' || json[p] == '\t' || json[p] == ',')) ++p;
        if (p >= json.size() || json[p] == ']') break;
        char* endp = nullptr;
        long v = std::strtol(json.c_str() + p, &endp, 10);
        if (endp == json.c_str() + p) break;
        out.push_back(static_cast<int32_t>(v));
        p = static_cast<size_t>(endp - json.c_str());
    }
    return out;
}

struct GoldenLogprob {
    int32_t id = 0;
    float   logprob = 0.0f;
};

std::vector<GoldenLogprob> extract_first_top64(const std::string& json) {
    std::vector<GoldenLogprob> out;
    size_t p = json.find("\"first_token_top64\"");
    if (p == std::string::npos) return out;
    size_t arr_start = json.find('[', p);
    if (arr_start == std::string::npos) return out;
    size_t arr_end = json.find(']', arr_start);
    if (arr_end == std::string::npos) return out;
    std::string sub = json.substr(arr_start, arr_end - arr_start + 1);

    size_t cur = 0;
    while (true) {
        size_t id_pos = sub.find("\"id\"", cur);
        if (id_pos == std::string::npos) break;
        size_t colon1 = sub.find(':', id_pos);
        int32_t id = std::atoi(sub.c_str() + colon1 + 1);
        size_t lp_pos = sub.find("\"logprob\"", colon1);
        if (lp_pos == std::string::npos) break;
        size_t colon2 = sub.find(':', lp_pos);
        float lp = std::strtof(sub.c_str() + colon2 + 1, nullptr);
        out.push_back({id, lp});
        cur = colon2 + 1;
    }
    return out;
}

double compute_logsoftmax_cosine(const float* logits, int32_t vocab,
                                 const std::vector<GoldenLogprob>& ref,
                                 float* out_max_abs_rel_err) {
    if (ref.empty()) return 0.0;
    float mx = logits[0];
    for (int32_t i = 1; i < vocab; ++i) {
        if (logits[i] > mx) mx = logits[i];
    }
    double lse = 0.0;
    for (int32_t i = 0; i < vocab; ++i) {
        lse += std::exp(static_cast<double>(logits[i] - mx));
    }
    const double log_z = static_cast<double>(mx) + std::log(lse);

    // Compare relative logits (logprob[i] - logprob[0]) and absolute logprobs
    double dot = 0.0, na = 0.0, nb = 0.0;
    float max_err = 0.0f;
    const double our0 = static_cast<double>(logits[ref[0].id]) - log_z;
    const double ref0 = static_cast<double>(ref[0].logprob);

    for (const auto& g : ref) {
        if (g.id < 0 || g.id >= vocab) continue;
        const double our_lp  = static_cast<double>(logits[g.id]) - log_z;
        const double our_rel = our_lp - our0;
        const double ref_rel = static_cast<double>(g.logprob) - ref0;
        dot += our_lp * g.logprob;
        na  += our_lp * our_lp;
        nb  += static_cast<double>(g.logprob) * g.logprob;
        const float err = static_cast<float>(std::fabs(our_rel - ref_rel));
        if (err > max_err) max_err = err;
    }
    if (out_max_abs_rel_err) *out_max_abs_rel_err = max_err;
    return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
}

void print_usage(const char* prog) {
    std::printf(
        "Usage: %s -m <trunk.gguf> [options]\n"
        "  --engram <path>        PLE Engram GGUF file\n"
        "  --mtp-gguf <path>      Optional standalone MTP GGUF (default: embedded blk.40)\n"
        "  --mtp-override <path>  Override embedded blk.40.* MTP weights with external GGUF patch\n"
        "  --shortlist <path>     16K Q4_K shortlist sidecar (.bin)\n"
        "  --csv-svd <path>       CSV-SVD exact verify sidecar (.bin)\n"
        "  --shader-dir <dir>     SPIR-V shader directory\n"
        "  --ctx <N>              Max sequence length (default: 8192)\n"
        "  --batch <N>            Max prefill chunk size (default: 256)\n"
        "  --mtp <0|1>            Enable native MTP drafting (default: 1)\n"
        "  --mtp-depth <1..4>     MTP chain draft depth (default: 2)\n"
        "  --mtp-adaptive         Dynamically adapt MTP depth (1..4) from rolling acceptance rate\n"
        "  --prompt-lookup        Enable O(1) Prompt-Lookup suffix matcher (0 ms draft, K=4..8 verify; ON w/ MTP)\n"
        "  --no-prompt-lookup     Disable Prompt-Lookup suffix matcher\n"
        "  --lookup-max <3..7>    Max verbatim draft tokens per Prompt-Lookup round (default: 6)\n"
        "  --tree                 Enable 5-node Width-2 Depth-3 branching tree + TreeWY\n"
        "  --cpu-shortlist        Run 16K Q4_K shortlist on Zen 5 L3 AVX-512 instead of GPU\n"
        "  --use-csv-svd          Enable CSV-SVD branch-and-bound verify lm_head\n"
        "  --no-prerecord         Disable pre-recorded single-token BDA CB\n"
        "  --bf16-gdn             Tier 2: BF16 DeltaNet recurrent state\n"
        "  --hadamard             Tier 2: Enable online FWHT for Hadamard-repacked weights\n"
        "  --adaptive-k <thresh>  Tier 2: Adaptive Top-k prob threshold (e.g. 0.88)\n"
        "  --adaptive-k-min <k>   Tier 2: Min experts kept for Adaptive-k (default: 5)\n"
        "  --moe-spec <B>         Tier 2: MoE-Spec verify expert budget per layer (e.g. 16)\n"
        "  --verify-golden <dir>  Verify Stage 0 parity against golden JSON dir (e.g. /tmp/strix_golden)\n"
        "  --bench                Run controlled pp715/pp2608 + tg128 benchmark\n"
        "  --prompt <text>        Run interactive generation on prompt\n"
        "  --prompt-file <path>   Read interactive prompt text from file\n"
        "  --max-tokens <N>       Max tokens to generate (default: 128)\n",
        prog);
}

} // namespace

int main(int argc, char** argv) {
    std::string model_path;
    std::string mtp_override_path;
    std::string golden_dir;
    std::string prompt_text;
    std::string prompt_file;
    bool run_bench = false;
    bool mtp_adaptive = false;
    int  prompt_lookup_flag = -1; // -1 = auto (ON when use_mtp=true), 0 = force OFF, 1 = force ON
    int32_t lookup_max = 6;
    int32_t max_tokens = 128;

    strix::RuntimeOptions opts{};
    opts.max_seq_len = 8192;
    opts.max_batch   = 256;
    opts.use_mtp     = true;
    opts.mtp_depth   = 2;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_val = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "-m" || a == "--model")           model_path = next_val();
        else if (a == "--engram" || a == "--ple")  opts.engram_gguf_path = next_val();
        else if (a == "--mtp-gguf")                opts.mtp_gguf_path = next_val();
        else if (a == "--mtp-override")            mtp_override_path = next_val();
        else if (a == "--shortlist")               opts.shortlist_path = next_val();
        else if (a == "--csv-svd")                 opts.csv_svd_path = next_val();
        else if (a == "--shader-dir")              opts.shader_dir = next_val();
        else if (a == "--ctx" || a == "-c")        opts.max_seq_len = std::atoi(next_val().c_str());
        else if (a == "--batch" || a == "-b")      opts.max_batch = std::atoi(next_val().c_str());
        else if (a == "--mtp")                     opts.use_mtp = (std::atoi(next_val().c_str()) != 0);
        else if (a == "--mtp-depth")               opts.mtp_depth = std::atoi(next_val().c_str());
        else if (a == "--mtp-adaptive")            { opts.use_mtp = true; mtp_adaptive = true; }
        else if (a == "--prompt-lookup")           prompt_lookup_flag = 1;
        else if (a == "--no-prompt-lookup")        prompt_lookup_flag = 0;
        else if (a == "--lookup-max")              lookup_max = std::atoi(next_val().c_str());
        else if (a == "--tree")                    { opts.use_mtp = true; opts.use_tree_mtp = true; }
        else if (a == "--cpu-shortlist")           opts.use_cpu_shortlist = true;
        else if (a == "--no-shortlist")            opts.use_shortlist_lmhead = false;
        else if (a == "--use-csv-svd")             opts.use_csv_svd = true;
        else if (a == "--no-prerecord")            opts.use_prerecorded_cb = false;
        else if (a == "--bf16-gdn")                opts.use_bf16_deltanet_state = true;
        else if (a == "--hadamard")                opts.use_hadamard_tier2 = true;
        else if (a == "--adaptive-k")              opts.adaptive_k_threshold = std::strtof(next_val().c_str(), nullptr);
        else if (a == "--adaptive-k-min")          opts.adaptive_k_min = std::atoi(next_val().c_str());
        else if (a == "--moe-spec")                opts.moe_spec_budget = std::atoi(next_val().c_str());
        else if (a == "--verify-golden")           golden_dir = next_val();
        else if (a == "--bench")                   run_bench = true;
        else if (a == "--prompt" || a == "-p")     prompt_text = next_val();
        else if (a == "--prompt-file")             prompt_file = next_val();
        else if (a == "--max-tokens" || a == "-n") max_tokens = std::atoi(next_val().c_str());
        else if (a == "-h" || a == "--help")       { print_usage(argv[0]); return 0; }
        else { std::fprintf(stderr, "Unknown arg: %s\n", a.c_str()); print_usage(argv[0]); return 2; }
    }

    if (model_path.empty()) {
        print_usage(argv[0]);
        return 2;
    }

    strix::StrixEngineImpl engine;
    if (!mtp_override_path.empty()) {
        engine.runner.set_mtp_override_path(mtp_override_path);
    }
    const bool enable_prompt_lookup = (prompt_lookup_flag >= 0) ? (prompt_lookup_flag != 0) : opts.use_mtp;
    engine.speculator.set_adaptive_depth(mtp_adaptive, 4);
    engine.speculator.set_prompt_lookup(enable_prompt_lookup, lookup_max, 3);
    std::string err;
    const auto t_load0 = std::chrono::steady_clock::now();
    if (!engine.runner.init(opts, model_path, &err)) {
        std::fprintf(stderr, "[strix-bench] INIT FAILED: %s\n", err.c_str());
        return 1;
    }
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
    std::printf("[strix-bench] Loaded %s in %.2fs | GPU=%s | PLE=%s | Shortlist=%s | CSV-SVD=%s | Hadamard=%s | MTP=%s(depth=%d,tree=%d,adaptive=%d) | Lookup=%s(max=%d)\n",
                model_path.c_str(), load_s,
                engine.runner.vk_rt().caps().device_name.c_str(),
                engine.runner.ple().is_enabled() ? "ON" : "OFF",
                engine.runner.shortlist().valid() ? "ON" : "OFF",
                engine.runner.csv_svd().valid() ? "ON" : "OFF",
                engine.runner.options().use_hadamard_tier2 ? "ON" : "OFF",
                opts.use_mtp ? "ON" : "OFF", opts.mtp_depth, opts.use_tree_mtp ? 1 : 0, mtp_adaptive ? 1 : 0,
                engine.speculator.prompt_lookup_enabled() ? "ON" : "OFF", engine.speculator.lookup_max());

    // ── Mode 1: Stage 0 Golden Parity Verification ──────────────────────────
    if (!golden_dir.empty()) {
        const char* files[3] = {"p1_smoke.json", "p2_code.json", "p3_long2300.json"};
        bool all_pass = true;
        std::vector<float> first_logits(engine.runner.config().vocab_size);

        for (const char* fname : files) {
            const std::string fpath = golden_dir + "/" + fname;
            const std::string raw = read_file_str(fpath);
            if (raw.empty()) {
                std::fprintf(stderr, "[golden] SKIP missing %s\n", fpath.c_str());
                all_pass = false;
                continue;
            }
            const auto prompt_ids = extract_int_array(raw, "prompt_tokens");
            const auto ref_gen    = extract_int_array(raw, "generated_tokens");
            const auto top64      = extract_first_top64(raw);

            engine.runner.reset();
            engine.speculator.reset_stats();

            const auto tp0 = std::chrono::steady_clock::now();
            engine.runner.prefill(prompt_ids.data(), static_cast<int32_t>(prompt_ids.size()), 0, first_logits.data());
            const double pp_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
            engine.speculator.reset_context(prompt_ids.data(), static_cast<int32_t>(prompt_ids.size()));

            float max_rel_err = 0.0f;
            const double cos_sim = compute_logsoftmax_cosine(first_logits.data(), engine.runner.config().vocab_size, top64, &max_rel_err);
            int32_t cur_tok = strix::avx512::sample_greedy(first_logits.data(), engine.runner.config().vocab_size);
            engine.speculator.push_context_token(cur_tok);

            std::vector<int32_t> our_gen;
            our_gen.reserve(ref_gen.size());
            our_gen.push_back(cur_tok);

            strix_gen_params_t gp{};
            gp.max_tokens  = static_cast<int32_t>(ref_gen.size());
            gp.temperature = 0.0f;

            const auto td0 = std::chrono::steady_clock::now();
            int32_t pos = static_cast<int32_t>(prompt_ids.size());
            int32_t buf[8] = {};
            while (our_gen.size() < ref_gen.size() && pos < engine.runner.config().max_seq_len - 8) {
                const int32_t rem = static_cast<int32_t>(ref_gen.size() - our_gen.size());
                const int32_t n = engine.speculator.step(cur_tok, pos, gp, &engine.rng_state,
                                                         buf, std::min<int32_t>(8, rem + 1), nullptr);
                if (n <= 0) break;
                for (int32_t k = 0; k < n && our_gen.size() < ref_gen.size(); ++k) {
                    cur_tok = buf[k];
                    our_gen.push_back(cur_tok);
                    engine.speculator.push_context_token(cur_tok);
                }
                pos = engine.runner.current_pos();
            }
            const double tg_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();

            int32_t exact_prefix = 0;
            int32_t exact_total  = 0;
            int32_t first_diff   = -1;
            const size_t cmp_n = std::min(our_gen.size(), ref_gen.size());
            for (size_t k = 0; k < cmp_n; ++k) {
                if (our_gen[k] == ref_gen[k]) {
                    ++exact_total;
                    if (first_diff < 0) ++exact_prefix;
                } else if (first_diff < 0) {
                    first_diff = static_cast<int32_t>(k);
                }
            }

            const double pp_tps = 1000.0 * prompt_ids.size() / std::max(pp_ms, 1e-3);
            const double tg_tps = 1000.0 * std::max<size_t>(1, our_gen.size() - 1) / std::max(tg_ms, 1e-3);
            const bool pass = (cos_sim >= 0.99995 && exact_prefix == static_cast<int32_t>(cmp_n));
            if (!pass) all_pass = false;

            const auto& st = engine.speculator.stats();
            std::printf("[golden] %-16s | %s | n_prompt=%4zu | cos=%.6f max_rel_err=%.4f | exact=%d/%zu (prefix=%d) | pp=%6.1f t/s | tg=%5.2f t/s | acc=%.1f%% len=%.2f (d=%.1f v=%.1f c=%.1f ms/r) | lookup=%lld(%lld/%lld) mtp=%lld(%lld/%lld)\n",
                        fname, pass ? "PASS" : "FAIL", prompt_ids.size(), cos_sim, max_rel_err,
                        exact_total, cmp_n, exact_prefix, pp_tps, tg_tps,
                        100.0 * st.accept_rate(),
                        st.mean_accept_len(),
                        st.rounds > 0 ? st.draft_ms / st.rounds : 0.0,
                        st.rounds > 0 ? st.verify_ms / st.rounds : 0.0,
                        st.rounds > 0 ? st.commit_ms / st.rounds : 0.0,
                        static_cast<long long>(st.lookup_rounds), static_cast<long long>(st.lookup_accepted), static_cast<long long>(st.lookup_drafted),
                        static_cast<long long>(st.mtp_rounds), static_cast<long long>(st.mtp_accepted), static_cast<long long>(st.mtp_drafted));
            if (!pass) {
                // Print top-5 logprob comparison for fast parity debugging
                float mx = first_logits[0];
                for (int32_t vi = 1; vi < engine.runner.config().vocab_size; ++vi)
                    if (first_logits[vi] > mx) mx = first_logits[vi];
                double lse = 0.0;
                for (int32_t vi = 0; vi < engine.runner.config().vocab_size; ++vi)
                    lse += std::exp(static_cast<double>(first_logits[vi] - mx));
                double log_z = static_cast<double>(mx) + std::log(lse);
                std::printf("         top5 logprobs (id: ours vs ref): ");
                for (size_t k = 0; k < std::min<size_t>(5, top64.size()); ++k) {
                    double olp = static_cast<double>(first_logits[top64[k].id]) - log_z;
                    std::printf("[%d: %.3f vs %.3f] ", top64[k].id, olp, top64[k].logprob);
                }
                std::printf("\n");
            }
            if (first_diff >= 0) {
                std::printf("         first mismatch at step %d: ours=%d ref=%d\n",
                            first_diff, our_gen[first_diff], ref_gen[first_diff]);
            }
        }
        return all_pass ? 0 : 1;
    }

    // ── Mode 2: Controlled Benchmark (pp715 / pp2608 + tg128) ───────────────
    if (run_bench) {
        auto run_case = [&](int32_t n_prompt, int32_t n_gen) {
            std::vector<int32_t> toks(n_prompt);
            // Realistic deterministic English/code prompt pattern
            const std::string seed_txt =
                "def fibonacci(n: int) -> int:\n"
                "    if n <= 1:\n        return n\n"
                "    a, b = 0, 1\n"
                "    for _ in range(2, n + 1):\n"
                "        a, b = b, a + b\n"
                "    return b\n\n";
            auto base = engine.runner.tokenizer().encode(seed_txt, false);
            if (base.empty()) base = {785, 220, 16};
            for (int32_t i = 0; i < n_prompt; ++i) toks[i] = base[i % base.size()];

            strix_gen_params_t gp{};
            gp.max_tokens  = n_gen;
            gp.temperature = 0.0f;
            strix_metrics_t m{};
            engine.generate(toks.data(), n_prompt, gp, nullptr, nullptr, &m);
            const auto& st = engine.speculator.stats();
            std::printf("[bench] pp%d = %6.1f tok/s (%.1f ms) | tg%d = %6.2f tok/s (%.1f ms) | acc=%.1f%% mean_len=%.2f | lookup=%lld(%lld/%lld) mtp=%lld(%lld/%lld)\n",
                        n_prompt, m.prefill_tok_per_sec, m.prefill_ms,
                        m.generated_tokens, m.decode_tok_per_sec, m.decode_ms,
                        100.0 * m.mtp_accept_rate, m.mtp_mean_accept_len,
                        static_cast<long long>(st.lookup_rounds), static_cast<long long>(st.lookup_accepted), static_cast<long long>(st.lookup_drafted),
                        static_cast<long long>(st.mtp_rounds), static_cast<long long>(st.mtp_accepted), static_cast<long long>(st.mtp_drafted));
        };
        run_case(715, max_tokens);
        run_case(2608, max_tokens);
        return 0;
    }

    // ── Mode 3: Interactive single prompt ───────────────────────────────────
    if (!prompt_file.empty()) {
        prompt_text = read_file_str(prompt_file);
        if (prompt_text.empty()) {
            std::fprintf(stderr, "[strix-bench] Failed to read --prompt-file: %s\n", prompt_file.c_str());
            return 2;
        }
    }
    if (prompt_text.empty()) {
        prompt_text = "Write a concise Python function to check if a number is prime.";
    }
    std::vector<strix::ChatMessage> msgs = {{"user", prompt_text}};
    const std::string formatted = engine.runner.tokenizer().apply_chat_template(msgs, true, false, "");
    const auto ids = engine.runner.tokenizer().encode(formatted, true);

    strix_gen_params_t gp{};
    gp.max_tokens  = max_tokens;
    gp.temperature = 0.0f;
    strix_metrics_t m{};

    auto cb = [](int32_t /*id*/, const char* piece, void* /*ud*/) -> int {
        std::fputs(piece, stdout);
        std::fflush(stdout);
        return 0;
    };
    engine.generate(ids.data(), static_cast<int32_t>(ids.size()), gp, cb, nullptr, &m);
    const auto& st = engine.speculator.stats();
    std::printf("\n\n[stats] prompt=%d (%.1f tok/s) | gen=%d (%.2f tok/s) | acc=%.1f%% mean_len=%.2f | lookup=%lld(%lld/%lld) mtp=%lld(%lld/%lld)\n",
                m.prompt_tokens, m.prefill_tok_per_sec,
                m.generated_tokens, m.decode_tok_per_sec,
                100.0 * m.mtp_accept_rate, m.mtp_mean_accept_len,
                static_cast<long long>(st.lookup_rounds), static_cast<long long>(st.lookup_accepted), static_cast<long long>(st.lookup_drafted),
                static_cast<long long>(st.mtp_rounds), static_cast<long long>(st.mtp_accepted), static_cast<long long>(st.mtp_drafted));
    return 0;
}
