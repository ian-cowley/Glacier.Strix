#include "strix/strix_api.h"
#include "strix/avx512_kernels.h"
#include "engine_internal.h"

#include <algorithm>
#include <cstring>
#include <exception>
#include <memory>
#include <string>

struct strix_engine_t {
    strix::StrixEngineImpl impl;
};

namespace {

static void write_err(char* err_buf, size_t err_buf_len, const std::string& msg) {
    if (!err_buf || err_buf_len == 0) return;
    const size_t n = std::min(msg.size(), err_buf_len - 1);
    std::memcpy(err_buf, msg.data(), n);
    err_buf[n] = '\0';
}

} // anonymous namespace

extern "C" {

STRIX_API void strix_default_load_params(strix_load_params_t* params) {
    if (!params) return;
    std::memset(params, 0, sizeof(*params));
    params->device_ordinal       = 0;
    params->max_seq_len          = 8192;
    params->max_batch            = 512;
    params->use_mtp              = 1;
    params->mtp_depth            = 2;
    params->use_tree_mtp         = 0;
    params->use_csv_svd          = 0;
    params->use_cpu_shortlist    = 0;
    params->adaptive_k_threshold = 1.0f;
    params->adaptive_k_min       = 8;
    params->moe_spec_budget      = 0;
    params->use_int8_kv          = 0;
}

STRIX_API void strix_default_gen_params(strix_gen_params_t* params) {
    if (!params) return;
    std::memset(params, 0, sizeof(*params));
    params->max_tokens      = 512;
    params->temperature     = 0.0f;
    params->top_k           = 20;
    params->top_p           = 0.95f;
    params->seed            = 0;
    params->enable_thinking = 0;
}

STRIX_API strix_engine_t* strix_load(const strix_load_params_t* params, char* err_buf, size_t err_buf_len) {
    if (!params || !params->model_gguf_path || params->model_gguf_path[0] == '\0') {
        write_err(err_buf, err_buf_len, "strix_load: model_gguf_path is required.");
        return nullptr;
    }

    try {
        auto eng = std::make_unique<strix_engine_t>();

        strix::RuntimeOptions opts{};
        opts.device_ordinal       = params->device_ordinal;
        opts.max_seq_len          = params->max_seq_len > 0 ? params->max_seq_len : 8192;
        opts.max_batch            = params->max_batch > 0 ? params->max_batch : 512;
        opts.use_int8_kv          = params->use_int8_kv != 0;
        if (params->shader_dir && params->shader_dir[0] != '\0') opts.shader_dir = params->shader_dir;
        if (params->engram_gguf_path && params->engram_gguf_path[0] != '\0') opts.engram_gguf_path = params->engram_gguf_path;
        if (params->mtp_gguf_path && params->mtp_gguf_path[0] != '\0') opts.mtp_gguf_path = params->mtp_gguf_path;
        if (params->shortlist_path && params->shortlist_path[0] != '\0') opts.shortlist_path = params->shortlist_path;
        if (params->csv_svd_path && params->csv_svd_path[0] != '\0') opts.csv_svd_path = params->csv_svd_path;

        opts.use_mtp              = params->use_mtp != 0;
        opts.mtp_depth            = params->mtp_depth > 0 ? params->mtp_depth : 2;
        opts.use_tree_mtp         = params->use_tree_mtp != 0;
        opts.use_shortlist_lmhead = !opts.shortlist_path.empty();
        opts.use_cpu_shortlist    = params->use_cpu_shortlist != 0;
        opts.use_csv_svd          = params->use_csv_svd != 0;
        opts.adaptive_k_threshold = params->adaptive_k_threshold > 0.0f ? params->adaptive_k_threshold : 1.0f;
        opts.adaptive_k_min       = params->adaptive_k_min > 0 ? params->adaptive_k_min : 8;
        opts.moe_spec_budget      = params->moe_spec_budget > 0 ? params->moe_spec_budget : 0;

        std::string err;
        if (!eng->impl.runner.init(opts, params->model_gguf_path, &err)) {
            write_err(err_buf, err_buf_len, err.empty() ? "Qwen4Runner::init failed." : err);
            return nullptr;
        }
        return eng.release();
    } catch (const std::exception& ex) {
        write_err(err_buf, err_buf_len, ex.what());
        return nullptr;
    } catch (...) {
        write_err(err_buf, err_buf_len, "Unknown C++ exception in strix_load.");
        return nullptr;
    }
}

STRIX_API void strix_free(strix_engine_t* engine) {
    if (!engine) return;
    try {
        engine->impl.runner.destroy();
    } catch (...) {
    }
    delete engine;
}

STRIX_API void strix_reset(strix_engine_t* engine) {
    if (!engine) return;
    engine->impl.runner.reset();
    engine->impl.speculator.reset_stats();
}

STRIX_API int32_t strix_prefill(strix_engine_t* engine,
                      const int32_t* tokens,
                      int32_t n_tokens,
                      int32_t start_pos,
                      float* out_logits) {
    if (!engine || (!tokens && n_tokens > 0) || n_tokens < 0) return -1;
    if (n_tokens == 0) return 0;
    try {
        return engine->impl.runner.prefill(tokens, n_tokens, start_pos, out_logits) ? 0 : -2;
    } catch (...) {
        return -3;
    }
}

STRIX_API int32_t strix_step(strix_engine_t* engine,
                   int32_t token_id,
                   int32_t pos,
                   const strix_gen_params_t* gen_params,
                   int32_t* out_tokens,
                   int32_t max_out,
                   float* out_logits) {
    if (!engine || !out_tokens || max_out <= 0) return -1;
    try {
        strix_gen_params_t gp{};
        if (gen_params) {
            gp = *gen_params;
        } else {
            strix_default_gen_params(&gp);
        }
        if (gp.seed != 0) {
            engine->impl.rng_state = gp.seed;
        }

        if (engine->impl.runner.options().use_mtp && max_out > 1 && engine->impl.runner.weights().has_mtp_layer) {
            return engine->impl.speculator.step(
                token_id, pos, gp, &engine->impl.rng_state, out_tokens, max_out, out_logits);
        }

        const int32_t greedy_tok = engine->impl.runner.forward_single(token_id, pos, out_logits, true);
        if (greedy_tok < 0) return -2;

        if (gp.temperature <= 1e-6f || gp.top_k == 1) {
            out_tokens[0] = greedy_tok;
        } else {
            const float* logits = out_logits
                ? out_logits
                : static_cast<const float*>(engine->impl.runner.scratch().logits.host_ptr);
            out_tokens[0] = strix::avx512::sample_top_k_top_p(
                logits, engine->impl.runner.config().vocab_size,
                gp.temperature, gp.top_k, gp.top_p, &engine->impl.rng_state);
        }
        return 1;
    } catch (...) {
        return -3;
    }
}

STRIX_API int32_t strix_generate(strix_engine_t* engine,
                       const int32_t* prompt_tokens,
                       int32_t n_prompt,
                       const strix_gen_params_t* gen_params,
                       strix_token_cb_t callback,
                       void* user_data,
                       strix_metrics_t* out_metrics) {
    if (!engine || !prompt_tokens || n_prompt <= 0) return -1;
    try {
        strix_gen_params_t gp{};
        if (gen_params) {
            gp = *gen_params;
        } else {
            strix_default_gen_params(&gp);
        }
        return engine->impl.generate(prompt_tokens, n_prompt, gp, callback, user_data, out_metrics);
    } catch (...) {
        return -3;
    }
}

STRIX_API int32_t strix_vocab_size(const strix_engine_t* engine) {
    if (!engine) return 0;
    return engine->impl.runner.config().vocab_size;
}

STRIX_API int32_t strix_eos_token(const strix_engine_t* engine) {
    if (!engine) return 248046;
    return engine->impl.runner.tokenizer().eos_id();
}

STRIX_API int32_t strix_encode(const strix_engine_t* engine,
                     const char* utf8_text,
                     int32_t parse_special,
                     int32_t* out_ids,
                     int32_t max_ids) {
    if (!engine || !utf8_text) return -1;
    try {
        auto ids = engine->impl.runner.tokenizer().encode(utf8_text, parse_special != 0);
        const int32_t total = static_cast<int32_t>(ids.size());
        if (!out_ids || max_ids <= 0) return total;
        const int32_t n = std::min(total, max_ids);
        std::memcpy(out_ids, ids.data(), static_cast<size_t>(n) * sizeof(int32_t));
        return n;
    } catch (...) {
        return -2;
    }
}

STRIX_API int32_t strix_decode(const strix_engine_t* engine,
                     const int32_t* ids,
                     int32_t n_ids,
                     char* out_utf8,
                     int32_t max_bytes) {
    if (!engine || (!ids && n_ids > 0) || n_ids < 0) return -1;
    try {
        std::string s = engine->impl.runner.tokenizer().decode(ids, static_cast<size_t>(n_ids), false);
        const int32_t total = static_cast<int32_t>(s.size());
        if (!out_utf8 || max_bytes <= 0) return total;
        const int32_t n = std::min(total, max_bytes - 1);
        std::memcpy(out_utf8, s.data(), static_cast<size_t>(n));
        out_utf8[n] = '\0';
        return n;
    } catch (...) {
        return -2;
    }
}

STRIX_API const char* strix_version(void) {
    return STRIX_VERSION_STRING;
}

STRIX_API int32_t strix_abi_version(void) {
    return STRIX_ABI_VERSION;
}

} // extern "C"
