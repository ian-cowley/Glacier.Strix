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
        "  --engram-direct        Stream PLE Engram rows directly from SSD (bounded OS page cache)\n"
        "  --no-engram-direct     Force mmap mode for PLE Engram shard\n"
        "  --mtp-gguf <path>      Optional standalone MTP GGUF (default: embedded blk.40)\n"
        "  --mtp-override <path>  Override embedded blk.40.* MTP weights with external GGUF patch\n"
        "  --steer <path>         Rank-1 steering binary file\n"
        "  --dflash2 <path>       Enable DFlash2 block-diffusion drafter GGUF (B=8 parallel draft)\n"
        "  --dflash2-bf16         Keep DFlash2 weights in BF16 (disable on-the-fly Q8_0 quant)\n"
        "  --dflash2-full-lmhead  Use full 248K Q6_K lm_head for DFlash2 instead of 16K shortlist\n"
        "  --hybrid-router        Enable Safe-Fallback Hybrid Drafter Router (ON by default when DFlash2+MTP loaded)\n"
        "  --no-hybrid-router     Disable Hybrid Drafter Router (stay on DFlash2)\n"
        "  --drafter-long-ctx <N> Route pos >= N directly to blk.40 MTP (default: 8192)\n"
        "  --shortlist <path>     16K Q4_K shortlist sidecar (.bin)\n"
        "  --csv-svd <path>       CSV-SVD exact verify sidecar (.bin)\n"
        "  --shader-dir <dir>     SPIR-V shader directory\n"
        "  --ctx <N>              Max sequence length (default: 8192)\n"
        "  --batch <N>            Max prefill chunk size (default: 512)\n"
        "  --kv <fp16|int8>       QSA + MTP KV cache precision (default: fp16)\n"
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
        "  --moe-cpu-layers <N>   Tiered MoE: Keep tail N trunk routed MoE layers on CPU (default: 0)\n"
        "  --vram-budget-gb <GB>  Tiered MoE: Auto-pick tail CPU MoE layers to fit VRAM budget in GiB\n"
        "  --verify-golden <dir>  Verify Stage 0 parity against golden JSON dir (e.g. /tmp/strix_golden)\n"
        "  --bench                Run controlled pp715/pp2608 + tg128 benchmark\n"
        "  --needle-bench         Run 3-needle long-context verification benchmark (default: 32K,128K)\n"
        "  --needle-ctx <list>    Comma-separated context lengths for --needle-bench (e.g. 32768,131072)\n"
        "  --prefix-bench         Benchmark prefix save/restore & near-tail turn-edit cache hit\n"
        "  --prompt <text>        Run interactive generation on prompt\n"
        "  --prompt-file <path>   Read interactive prompt text from file\n"
        "  --max-tokens <N>       Max tokens to generate (default: 128)\n",
        prog);
}

} // namespace

int main(int argc, char** argv) {
    std::string model_path;
    std::string mtp_override_path;
    std::string steer_path;
    std::string golden_dir;
    std::string prompt_text;
    std::string prompt_file;
    bool run_bench = false;
    bool run_needle_bench = false;
    bool run_prefix_bench = false;
    std::vector<int32_t> needle_ctxs;
    bool mtp_adaptive = false;
    int  prompt_lookup_flag = -1; // -1 = auto (ON when use_mtp=true), 0 = force OFF, 1 = force ON
    int  hybrid_router_flag = -1; // -1 = auto (ON when both DFlash2 and MTP loaded), 0 = OFF, 1 = ON
    int32_t lookup_max = 6;
    int32_t max_tokens = 128;

    strix::RuntimeOptions opts{};
    opts.max_seq_len = 8192;
    opts.max_batch   = 512;
    opts.use_mtp     = true;
    opts.mtp_depth   = 2;
    if (const char* e = std::getenv("STRIX_ENGRAM_DIRECT")) {
        opts.engram_direct = (std::atoi(e) != 0) ? 1 : 0;
    }
    if (const char* e = std::getenv("STRIX_HYBRID_ROUTER")) {
        hybrid_router_flag = (std::atoi(e) != 0) ? 1 : 0;
        if (hybrid_router_flag == 1) opts.use_mtp = true;
    }
    if (const char* e = std::getenv("STRIX_DRAFTER_LONG_CTX")) {
        const int32_t v = std::atoi(e);
        if (v > 0) opts.drafter_long_ctx = v;
    }
    if (const char* e = std::getenv("STRIX_MOE_CPU_LAYERS")) {
        const int32_t v = std::atoi(e);
        if (v >= 0) opts.moe_cpu_layers = v;
    }
    if (const char* e = std::getenv("STRIX_VRAM_BUDGET_GB")) {
        const float v = std::strtof(e, nullptr);
        if (v > 0.0f) opts.vram_budget_gb = v;
    }

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_val = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "-m" || a == "--model")           model_path = next_val();
        else if (a == "--engram" || a == "--ple")  opts.engram_gguf_path = next_val();
        else if (a == "--engram-direct")           opts.engram_direct = 1;
        else if (a == "--no-engram-direct")        opts.engram_direct = 0;
        else if (a == "--mtp-gguf")                opts.mtp_gguf_path = next_val();
        else if (a == "--mtp-override")            mtp_override_path = next_val();
        else if (a == "--steer")                   steer_path = next_val();
        else if (a == "--dflash2")                 opts.dflash2_gguf_path = next_val();
        else if (a == "--dflash2-bf16")            opts.dflash2_quant_mode = 0;
        else if (a == "--dflash2-q8")              opts.dflash2_quant_mode = 1;
        else if (a == "--dflash2-q4k")             opts.dflash2_quant_mode = 2;
        else if (a == "--dflash2-full-lmhead")     opts.dflash2_full_lmhead = true;
        else if (a == "--dflash2-depth")           opts.dflash2_depth = std::clamp(std::atoi(next_val().c_str()), 1, 7);
        else if (a == "--hybrid-router")           { hybrid_router_flag = 1; opts.use_mtp = true; }
        else if (a == "--no-hybrid-router")        hybrid_router_flag = 0;
        else if (a == "--drafter-long-ctx")        opts.drafter_long_ctx = std::max(0, std::atoi(next_val().c_str()));
        else if (a == "--shortlist")               opts.shortlist_path = next_val();
        else if (a == "--csv-svd")                 opts.csv_svd_path = next_val();
        else if (a == "--shader-dir")              opts.shader_dir = next_val();
        else if (a == "--ctx" || a == "-c")        opts.max_seq_len = std::atoi(next_val().c_str());
        else if (a == "--batch" || a == "-b")      opts.max_batch = std::atoi(next_val().c_str());
        else if (a == "--kv") {
            std::string kv = next_val();
            if (kv == "int8" || kv == "q8" || kv == "q8_0") opts.use_int8_kv = true;
            else if (kv == "fp16" || kv == "f16") opts.use_int8_kv = false;
            else { std::fprintf(stderr, "Invalid --kv value '%s' (expected fp16|int8)\n", kv.c_str()); return 2; }
        }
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
        else if (a == "--moe-cpu-layers")          opts.moe_cpu_layers = std::max(0, std::atoi(next_val().c_str()));
        else if (a == "--vram-budget-gb")          opts.vram_budget_gb = std::max(0.0f, std::strtof(next_val().c_str(), nullptr));
        else if (a == "--verify-golden")           golden_dir = next_val();
        else if (a == "--bench")                   run_bench = true;
        else if (a == "--needle-bench")            run_needle_bench = true;
        else if (a == "--prefix-bench")            run_prefix_bench = true;
        else if (a == "--needle-ctx") {
            run_needle_bench = true;
            std::stringstream ss(next_val());
            std::string item;
            while (std::getline(ss, item, ',')) {
                int32_t v = std::atoi(item.c_str());
                if (v > 0) needle_ctxs.push_back(v);
            }
        }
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

    if (run_needle_bench) {
        if (needle_ctxs.empty()) {
            needle_ctxs = {32768, 131072};
        }
        int32_t max_need = 0;
        for (int32_t c : needle_ctxs) max_need = std::max(max_need, c);
        if (opts.max_seq_len < max_need + 512) {
            opts.max_seq_len = max_need + 512;
        }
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
    if (!steer_path.empty()) {
        int n_steer = engine.runner.load_steering_file(steer_path);
        if (n_steer <= 0) {
            std::fprintf(stderr, "[strix] WARNING: failed to load --steer %s\n", steer_path.c_str());
        }
    }
    const bool both_drafters = engine.runner.dflash2().valid() && opts.use_mtp && engine.runner.weights().has_mtp_layer;
    opts.hybrid_router = (hybrid_router_flag >= 0) ? (hybrid_router_flag != 0) : both_drafters;
    engine.speculator.set_hybrid_router(opts.hybrid_router, opts.drafter_long_ctx);
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
    const double weight_gib = static_cast<double>(engine.runner.weights().weight_arena.total_slab_bytes()) / (1024.0 * 1024.0 * 1024.0);
    const double state_gib  = static_cast<double>(engine.runner.scratch().state_arena.total_slab_bytes()) / (1024.0 * 1024.0 * 1024.0);
    std::printf("[strix-bench] Loaded %s in %.2fs | GPU=%s | KV=%s | Batch=%d | Ctx=%d | UMA=%.2f GiB (W=%.2f + S=%.2f) | MoE-CPU=%d | PLE=%s | Shortlist=%s | Hadamard=%s | MTP=%s(depth=%d,tree=%d,adaptive=%d) | Lookup=%s(max=%d) | HybridRouter=%s(long_ctx=%d)\n",
                model_path.c_str(), load_s,
                engine.runner.vk_rt().caps().device_name.c_str(),
                opts.use_int8_kv ? "INT8" : "FP16",
                engine.runner.config().max_batch,
                engine.runner.config().max_seq_len,
                weight_gib + state_gib, weight_gib, state_gib,
                engine.runner.config().moe_cpu_layers,
                engine.runner.ple().is_enabled() ? (engine.runner.ple().is_direct() ? "DIRECT" : "ON") : "OFF",
                engine.runner.shortlist().valid() ? "ON" : "OFF",
                engine.runner.options().use_hadamard_tier2 ? "ON" : "OFF",
                opts.use_mtp ? "ON" : "OFF", opts.mtp_depth, opts.use_tree_mtp ? 1 : 0, mtp_adaptive ? 1 : 0,
                engine.speculator.prompt_lookup_enabled() ? "ON" : "OFF", engine.speculator.lookup_max(),
                engine.speculator.hybrid_router_enabled() ? "ON" : "OFF", engine.speculator.drafter_long_ctx());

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
            std::printf("[bench] pp%d = %6.1f tok/s (%.1f ms) | tg%d = %6.2f tok/s (%.1f ms) | acc=%.1f%% mean_len=%.2f | lookup=%lld(%lld/%lld) mtp=%lld(%lld/%lld) df=%lld(%lld/%lld) blk40=%lld(%lld/%lld) router=%s\n",
                        n_prompt, m.prefill_tok_per_sec, m.prefill_ms,
                        m.generated_tokens, m.decode_tok_per_sec, m.decode_ms,
                        100.0 * m.mtp_accept_rate, m.mtp_mean_accept_len,
                        static_cast<long long>(st.lookup_rounds), static_cast<long long>(st.lookup_accepted), static_cast<long long>(st.lookup_drafted),
                        static_cast<long long>(st.mtp_rounds), static_cast<long long>(st.mtp_accepted), static_cast<long long>(st.mtp_drafted),
                        static_cast<long long>(st.dflash_rounds), static_cast<long long>(st.dflash_accepted), static_cast<long long>(st.dflash_drafted),
                        static_cast<long long>(st.blk40_rounds), static_cast<long long>(st.blk40_accepted), static_cast<long long>(st.blk40_drafted),
                        engine.speculator.hybrid_router().state_name());
        };
        run_case(715, max_tokens);
        run_case(2608, max_tokens);
        if (!run_needle_bench && !run_prefix_bench) return 0;
    }

    // ── Mode 2B: 3-Needle Long-Context Verification Benchmark ───────────────
    if (run_needle_bench) {
        const std::string needle1 = "cobalt-falcon-7492";
        const std::string needle2 = "amber-glacier-3851";
        const std::string needle3 = "crimson-prism-9164";
        const char* nodes[4] = {"alpha-1", "beta-2", "gamma-3", "delta-4"};
        bool all_needles_ok = true;

        for (int32_t target_ctx : needle_ctxs) {
            const int32_t usable_budget = std::min<int32_t>(target_ctx, engine.runner.config().max_seq_len - 256);
            const std::string q_tail =
                "\nRead the archive log above carefully and output ONLY the exact values of "
                "ARCHIVE_ALPHA_KEY, ARCHIVE_BETA_KEY, and ARCHIVE_GAMMA_KEY in the format:\n"
                "ALPHA=<value>\nBETA=<value>\nGAMMA=<value>";

            // Build varied non-repetitive log lines up to ~usable_budget tokens
            std::vector<std::string> lines;
            lines.reserve(8192);
            const int32_t approx_lines = std::max<int32_t>(64, (usable_budget - 128) / 28);
            const int32_t pos1 = std::max<int32_t>(1, approx_lines * 15 / 100);
            const int32_t pos2 = std::max<int32_t>(pos1 + 1, approx_lines * 50 / 100);
            const int32_t pos3 = std::max<int32_t>(pos2 + 1, approx_lines * 85 / 100);

            std::string body;
            body.reserve(static_cast<size_t>(usable_budget) * 5);
            for (int32_t li = 0; li < approx_lines; ++li) {
                char buf[256];
                if (li == pos1) {
                    std::snprintf(buf, sizeof(buf), "RECORD #%05d [CRITICAL_SECRET]: ARCHIVE_ALPHA_KEY=\"%s\"\n", li, needle1.c_str());
                } else if (li == pos2) {
                    std::snprintf(buf, sizeof(buf), "RECORD #%05d [CRITICAL_SECRET]: ARCHIVE_BETA_KEY=\"%s\"\n", li, needle2.c_str());
                } else if (li == pos3) {
                    std::snprintf(buf, sizeof(buf), "RECORD #%05d [CRITICAL_SECRET]: ARCHIVE_GAMMA_KEY=\"%s\"\n", li, needle3.c_str());
                } else {
                    uint32_t h = static_cast<uint32_t>(li) * 2654435761u;
                    std::snprintf(buf, sizeof(buf),
                                  "Log #%05d [shard=%02u, node=%s]: status=OK csum=%06x lat=%.1fms qd=%u\n",
                                  li, (h >> 8) & 63u, nodes[(h >> 16) & 3u], h & 0xFFFFFFu,
                                  1.5 + static_cast<double>((h >> 4) & 255u) * 0.1, (h >> 20) & 15u);
                }
                body += buf;
            }
            body += q_tail;

            std::vector<strix::ChatMessage> msgs = {{"user", body}};
            std::string formatted = engine.runner.tokenizer().apply_chat_template(msgs, true, false, "");
            auto ids = engine.runner.tokenizer().encode(formatted, true);
            while (static_cast<int32_t>(ids.size()) > engine.runner.config().max_seq_len - 192) {
                // Trim middle excess? Faster: trim body proportionally if slightly over
                break;
            }
            if (static_cast<int32_t>(ids.size()) > engine.runner.config().max_seq_len - 160) {
                // Re-encode with tighter line count
                const double ratio = static_cast<double>(engine.runner.config().max_seq_len - 256) / static_cast<double>(ids.size());
                const int32_t adj_lines = std::max<int32_t>(32, static_cast<int32_t>(approx_lines * ratio));
                const int32_t ap1 = adj_lines * 15 / 100;
                const int32_t ap2 = adj_lines * 50 / 100;
                const int32_t ap3 = adj_lines * 85 / 100;
                body.clear();
                for (int32_t li = 0; li < adj_lines; ++li) {
                    char buf[256];
                    if (li == ap1) std::snprintf(buf, sizeof(buf), "RECORD #%05d [CRITICAL_SECRET]: ARCHIVE_ALPHA_KEY=\"%s\"\n", li, needle1.c_str());
                    else if (li == ap2) std::snprintf(buf, sizeof(buf), "RECORD #%05d [CRITICAL_SECRET]: ARCHIVE_BETA_KEY=\"%s\"\n", li, needle2.c_str());
                    else if (li == ap3) std::snprintf(buf, sizeof(buf), "RECORD #%05d [CRITICAL_SECRET]: ARCHIVE_GAMMA_KEY=\"%s\"\n", li, needle3.c_str());
                    else {
                        uint32_t h = static_cast<uint32_t>(li) * 2654435761u;
                        std::snprintf(buf, sizeof(buf),
                                      "Log #%05d [shard=%02u, node=%s]: status=OK csum=%06x lat=%.1fms qd=%u\n",
                                      li, (h >> 8) & 63u, nodes[(h >> 16) & 3u], h & 0xFFFFFFu,
                                      1.5 + static_cast<double>((h >> 4) & 255u) * 0.1, (h >> 20) & 15u);
                    }
                    body += buf;
                }
                body += q_tail;
                msgs = {{"user", body}};
                formatted = engine.runner.tokenizer().apply_chat_template(msgs, true, false, "");
                ids = engine.runner.tokenizer().encode(formatted, true);
            }

            engine.runner.reset();
            strix_gen_params_t gp{};
            gp.max_tokens  = std::min<int32_t>(max_tokens, 128);
            gp.temperature = 0.0f;
            strix_metrics_t m{};
            std::string reply;
            auto cb = [](int32_t /*id*/, const char* piece, void* ud) -> int {
                static_cast<std::string*>(ud)->append(piece);
                return 0;
            };
            engine.generate(ids.data(), static_cast<int32_t>(ids.size()), gp, cb, &reply, &m);

            const bool hit1 = (reply.find(needle1) != std::string::npos);
            const bool hit2 = (reply.find(needle2) != std::string::npos);
            const bool hit3 = (reply.find(needle3) != std::string::npos);
            const int hits = (hit1 ? 1 : 0) + (hit2 ? 1 : 0) + (hit3 ? 1 : 0);
            if (hits < 3) all_needles_ok = false;

            const double uma_gib = static_cast<double>(
                engine.runner.weights().weight_arena.total_slab_bytes() +
                engine.runner.scratch().state_arena.total_slab_bytes() +
                engine.runner.prefix_cache_allocated_bytes()) / (1024.0 * 1024.0 * 1024.0);
            std::printf("[needle] target=%6d prompt=%6d | KV=%s | UMA=%.2f GiB | pp=%6.1f t/s (%.0f ms) | tg=%5.2f t/s (%d tok, %.0f ms) | needles=%d/3 [A=%d B=%d G=%d]\n",
                        target_ctx, m.prompt_tokens, opts.use_int8_kv ? "INT8" : "FP16", uma_gib,
                        m.prefill_tok_per_sec, m.prefill_ms,
                        m.decode_tok_per_sec, m.generated_tokens, m.decode_ms,
                        hits, hit1 ? 1 : 0, hit2 ? 1 : 0, hit3 ? 1 : 0);
            if (hits < 3) {
                std::printf("         reply: %s\n", reply.c_str());
            }
        }
        if (!run_prefix_bench) return all_needles_ok ? 0 : 1;
    }

    // ── Mode 2C: Multi-Turn Prefix Save / Restore & Turn-Edit Benchmark ─────
    if (run_prefix_bench) {
        engine.enable_prefix_cache = true;
        engine.runner.clear_prefix_cache();
        engine.runner.reset();

        std::string sys_doc;
        for (int i = 0; i < 400; ++i) {
            char buf[160];
            std::snprintf(buf, sizeof(buf), "Section %03d: System policy token stream checksum=%06x.\n", i, i * 7919);
            sys_doc += buf;
        }
        std::vector<strix::ChatMessage> t1 = {
            {"system", sys_doc},
            {"user", "Summarize Section 010 in one sentence."}
        };
        auto ids1 = engine.runner.tokenizer().encode(
            engine.runner.tokenizer().apply_chat_template(t1, true, false, ""), true);

        strix_gen_params_t gp{};
        gp.max_tokens  = 32;
        gp.temperature = 0.0f;
        strix_metrics_t m1{}, m2{}, m3{};
        std::string out1, out2, out3;
        auto app = [](int32_t, const char* p, void* ud) -> int { static_cast<std::string*>(ud)->append(p); return 0; };

        engine.generate(ids1.data(), static_cast<int32_t>(ids1.size()), gp, app, &out1, &m1);
        const int32_t c1 = engine.last_cache_n;

        // Turn 2: edit the last user message (should hit L_prev_msg boundary!)
        std::vector<strix::ChatMessage> t2_edit = {
            {"system", sys_doc},
            {"user", "Instead of Section 010, summarize Section 025 in one sentence."}
        };
        auto ids2 = engine.runner.tokenizer().encode(
            engine.runner.tokenizer().apply_chat_template(t2_edit, true, false, ""), true);
        engine.generate(ids2.data(), static_cast<int32_t>(ids2.size()), gp, app, &out2, &m2);
        const int32_t c2 = engine.last_cache_n;

        // Cross-session eviction + GPU qsa_buf restore test
        std::vector<strix::ChatMessage> side = {{"user", "Say hello in 3 words."}};
        auto ids_side = engine.runner.tokenizer().encode(
            engine.runner.tokenizer().apply_chat_template(side, true, false, ""), true);
        engine.generate(ids_side.data(), static_cast<int32_t>(ids_side.size()), gp, app, &out3, &m3);

        strix_metrics_t m4{};
        std::string out4;
        std::vector<strix::ChatMessage> t2_cont = t2_edit;
        t2_cont.push_back({"assistant", out2});
        t2_cont.push_back({"user", "Now summarize Section 030."});
        auto ids4 = engine.runner.tokenizer().encode(
            engine.runner.tokenizer().apply_chat_template(t2_cont, true, false, ""), true);
        engine.generate(ids4.data(), static_cast<int32_t>(ids4.size()), gp, app, &out4, &m4);
        const int32_t c4 = engine.last_cache_n;

        const double pfx_mib = static_cast<double>(engine.runner.prefix_cache_allocated_bytes()) / (1024.0 * 1024.0);
        std::printf("[prefix-bench] cold=%d (cache=%d, %.1f ms) | turn_edit=%d (cache=%d %.1f%%, %.1f ms) | cross_restore=%d (cache=%d %.1f%%, %.1f ms) | prefix_uma=%.1f MiB\n",
                    m1.prompt_tokens, c1, m1.prefill_ms,
                    m2.prompt_tokens, c2, 100.0 * c2 / std::max(1, m2.prompt_tokens), m2.prefill_ms,
                    m4.prompt_tokens, c4, 100.0 * c4 / std::max(1, m4.prompt_tokens), m4.prefill_ms,
                    pfx_mib);
        return (c2 > 0 && c4 > 0) ? 0 : 1;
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
    std::printf("\n\n[stats] prompt=%d (%.1f tok/s) | gen=%d (%.2f tok/s) | acc=%.1f%% mean_len=%.2f | lookup=%lld(%lld/%lld) mtp=%lld(%lld/%lld) df=%lld(%lld/%lld) blk40=%lld(%lld/%lld) router=%s | draft=%.2fms verify=%.2fms commit=%.2fms\n",
                m.prompt_tokens, m.prefill_tok_per_sec,
                m.generated_tokens, m.decode_tok_per_sec,
                100.0 * m.mtp_accept_rate, m.mtp_mean_accept_len,
                static_cast<long long>(st.lookup_rounds), static_cast<long long>(st.lookup_accepted), static_cast<long long>(st.lookup_drafted),
                static_cast<long long>(st.mtp_rounds), static_cast<long long>(st.mtp_accepted), static_cast<long long>(st.mtp_drafted),
                static_cast<long long>(st.dflash_rounds), static_cast<long long>(st.dflash_accepted), static_cast<long long>(st.dflash_drafted),
                static_cast<long long>(st.blk40_rounds), static_cast<long long>(st.blk40_accepted), static_cast<long long>(st.blk40_drafted),
                engine.speculator.hybrid_router().state_name(),
                st.rounds > 0 ? st.draft_ms / st.rounds : 0.0,
                st.rounds > 0 ? st.verify_ms / st.rounds : 0.0,
                st.rounds > 0 ? st.commit_ms / st.rounds : 0.0);
    return 0;
}
