#include "engine_internal.h"

#ifndef STRIX_DEFAULT_SHADER_DIR
#define STRIX_DEFAULT_SHADER_DIR "build/shaders"
#endif

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <tuple>

namespace strix {

namespace {

inline void fill_step_ctrl(StepControlBlock* ctrl, uint32_t pos, uint32_t mtp_pos, uint32_t batch_size, uint32_t flags = 0u) {
    ctrl->pos             = pos;
    ctrl->kv_len          = pos + 1;
    ctrl->n_complete_blks = (pos + 1) / 4;
    ctrl->tail_start      = ctrl->n_complete_blks * 4;
    ctrl->tail_len        = (pos + 1) - ctrl->tail_start;
    ctrl->qsa_active      = (ctrl->kv_len > 2051) ? 1u : 0u;
    ctrl->mtp_pos         = mtp_pos;
    ctrl->mtp_kv_len      = mtp_pos + 1;
    ctrl->batch_size      = batch_size;
    ctrl->flags           = flags;
}

inline void softmax_top2(const float* logits, int32_t n,
                         int32_t* out_i1, int32_t* out_i2,
                         float* out_p1, float* out_p2) {
    int32_t i1 = 0, i2 = (n > 1 ? 1 : 0);
    float v1 = -1e30f, v2 = -1e30f;
    for (int32_t i = 0; i < n; ++i) {
        const float v = logits[i];
        if (v > v1) {
            v2 = v1; i2 = i1;
            v1 = v;  i1 = i;
        } else if (v > v2) {
            v2 = v;  i2 = i;
        }
    }
    if (out_i1) *out_i1 = i1;
    if (out_i2) *out_i2 = i2;
    if (out_p1 || out_p2) {
        double sum = 0.0;
        for (int32_t i = 0; i < n; ++i) {
            sum += std::exp(static_cast<double>(logits[i] - v1));
        }
        if (out_p1) *out_p1 = static_cast<float>(1.0 / sum);
        if (out_p2) *out_p2 = static_cast<float>(std::exp(static_cast<double>(v2 - v1)) / sum);
    }
}

size_t detect_total_system_ram_bytes() {
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (::GlobalMemoryStatusEx(&ms)) {
        return static_cast<size_t>(ms.ullTotalPhys);
    }
    return 0;
#else
    const long pages = ::sysconf(_SC_PHYS_PAGES);
    const long page_sz = ::sysconf(_SC_PAGESIZE);
    if (pages > 0 && page_sz > 0) {
        return static_cast<size_t>(pages) * static_cast<size_t>(page_sz);
    }
    return 0;
#endif
}

inline bool is_strict_prefix(const std::vector<int32_t>& prefix, const std::vector<int32_t>& full) {
    if (prefix.empty() || prefix.size() >= full.size()) return false;
    return std::memcmp(prefix.data(), full.data(), prefix.size() * sizeof(int32_t)) == 0;
}

// Pure prefix-cache eviction/match policy shared between live Qwen4Runner and run_prefix_cache_selftest().
struct PolicyCkptView {
    bool                 valid         = false;
    bool                 is_boundary   = false;
    bool                 has_end_state = false;
    uint8_t              steer_tag     = 0;
    int32_t              vram_slot     = -1;
    uint32_t             hit_count     = 0;
    uint64_t             lru_tick      = 0;
    size_t               host_bytes    = 0;
    std::vector<int32_t> tokens;
};

template <typename CkptArray, typename VramArray>
int32_t select_vram_victim_slot(const CkptArray& ckpts,
                                const VramArray& vram_slots,
                                int32_t n_vram_slots,
                                const std::vector<int32_t>& incoming_tokens,
                                uint8_t incoming_steer_tag = 0) {
    int32_t longest_slot = 0;
    size_t  longest_len  = 0;
    for (int32_t v = 0; v < n_vram_slots; ++v) {
        const int32_t cidx = vram_slots[v].ckpt_idx;
        if (cidx < 0) return v;
        if (ckpts[cidx].tokens.size() > longest_len) {
            longest_len  = ckpts[cidx].tokens.size();
            longest_slot = v;
        }
    }
    auto rank = [&](int32_t v) -> std::tuple<int, int, int, int, uint64_t> {
        const auto& c = ckpts[vram_slots[v].ckpt_idx];
        const int same_lin_b = (c.is_boundary && c.steer_tag == incoming_steer_tag &&
                                is_strict_prefix(c.tokens, incoming_tokens)) ? 1 : 0;
        const int is_b       = c.is_boundary ? 1 : 0;
        const int is_long    = (v == longest_slot) ? 1 : 0;
        const int is_multi   = (c.hit_count > 0) ? 1 : 0;
        return {same_lin_b, is_b, is_long, is_multi, c.lru_tick};
    };
    int32_t best = 0;
    for (int32_t v = 1; v < n_vram_slots; ++v) {
        if (rank(v) < rank(best)) best = v;
    }
    return best;
}

template <typename CkptArray>
int32_t select_host_victim_ckpt(const CkptArray& ckpts,
                                int32_t n_ckpts,
                                const std::vector<int32_t>& incoming_tokens,
                                bool incoming_is_boundary,
                                uint8_t incoming_steer_tag = 0) {
    int32_t longest_idx = -1;
    size_t  longest_len = 0;
    for (int32_t i = 0; i < n_ckpts; ++i) {
        const auto& c = ckpts[i];
        if (!c.valid || c.vram_slot >= 0) continue;
        if (c.tokens.size() > longest_len) {
            longest_len = c.tokens.size();
            longest_idx = i;
        }
    }
    auto rank = [&](int32_t i) -> std::tuple<int, int, int, int, uint64_t> {
        const auto& c = ckpts[i];
        const int same_lin_b = (!incoming_is_boundary && c.is_boundary &&
                                c.steer_tag == incoming_steer_tag &&
                                is_strict_prefix(c.tokens, incoming_tokens)) ? 1 : 0;
        const int is_b       = c.is_boundary ? 1 : 0;
        const int is_long    = (i == longest_idx) ? 1 : 0;
        const int is_multi   = (c.hit_count > 0) ? 1 : 0;
        return {same_lin_b, is_b, is_long, is_multi, c.lru_tick};
    };
    int32_t best = -1;
    for (int32_t i = 0; i < n_ckpts; ++i) {
        const auto& c = ckpts[i];
        if (!c.valid || c.vram_slot >= 0) continue;
        if (best < 0 || rank(i) < rank(best)) best = i;
    }
    return best;
}

} // namespace

Qwen4Runner::~Qwen4Runner() {
    destroy();
}

bool Qwen4Runner::init(const RuntimeOptions& opts,
                       const std::string& trunk_gguf_path,
                       std::string* err) {
    destroy();
    opts_ = opts;

    if (!rt_.init(opts_.device_ordinal, err)) {
        return false;
    }

    if (!load_qwen4_weights(rt_, trunk_gguf_path, opts_, weights_, err)) {
        destroy();
        return false;
    }

    // Optional external GGUF override for blk.40.* MTP weights (e.g. external fine-tuned MTP rollout patch)
    if (!mtp_override_path_.empty()) {
        GgufArchive ov_arch;
        if (!ov_arch.open(mtp_override_path_, err)) {
            destroy();
            return false;
        }
        const std::string pfx_main = "blk." + std::to_string(weights_.cfg.n_layers) + ".";
        const std::string pfx_alt  = "blk.0.";
        int32_t replaced = 0;

        auto maybe_override = [&](TensorRef& dst, const char* suffix) -> bool {
            const GgufTensorInfo* ti = ov_arch.find_tensor(pfx_main + suffix);
            if (!ti) ti = ov_arch.find_tensor(pfx_alt + suffix);
            if (!ti) return true;
            VkBufferRef buf = weights_.weight_arena.alloc_copy(ti->host_ptr, ti->byte_size, 256);
            if (!buf.valid()) {
                if (err) *err = std::string("GPU allocation failed for MTP override tensor: ") + suffix;
                return false;
            }
            dst.bda      = buf.bda;
            dst.host_ptr = buf.host_ptr;
            dst.type     = ti->type;
            for (int d = 0; d < 4; ++d) dst.ne[d] = static_cast<uint32_t>(ti->ne[d]);
            dst.bytes    = ti->byte_size;
            ++replaced;
            return true;
        };

        auto& lw = weights_.mtp_layer;
        lw.layer_idx    = weights_.cfg.n_layers;
        lw.is_recurrent = false;
        lw.has_ple      = false;
        lw.gdn_slot     = -1;
        lw.qsa_slot     = weights_.n_qsa_layers;

        bool ok = true;
        ok = ok && maybe_override(lw.hc_attn_norm,        "hc_attn_norm.weight");
        ok = ok && maybe_override(lw.hc_attn_down_inject, "hc_attn_down_inject.weight");
        ok = ok && maybe_override(lw.hc_attn_down,        "hc_attn_down.weight");
        ok = ok && maybe_override(lw.hc_attn_inject,      "hc_attn_inject.weight");
        ok = ok && maybe_override(lw.hc_attn_up,          "hc_attn_up.weight");
        ok = ok && maybe_override(lw.hc_ffn_norm,         "hc_ffn_norm.weight");
        ok = ok && maybe_override(lw.hc_ffn_down_inject,  "hc_ffn_down_inject.weight");
        ok = ok && maybe_override(lw.hc_ffn_down,         "hc_ffn_down.weight");
        ok = ok && maybe_override(lw.hc_ffn_inject,       "hc_ffn_inject.weight");
        ok = ok && maybe_override(lw.hc_ffn_up,           "hc_ffn_up.weight");
        ok = ok && maybe_override(lw.attn_q,              "attn_q.weight");
        ok = ok && maybe_override(lw.attn_k,              "attn_k.weight");
        ok = ok && maybe_override(lw.attn_v,              "attn_v.weight");
        ok = ok && maybe_override(lw.attn_output,         "attn_output.weight");
        ok = ok && maybe_override(lw.attn_q_norm,         "attn_q_norm.weight");
        ok = ok && maybe_override(lw.attn_k_norm,         "attn_k_norm.weight");
        ok = ok && maybe_override(lw.idx_q_proj,          "indexer.q_proj.weight");
        ok = ok && maybe_override(lw.idx_k_proj,          "indexer.k_proj.weight");
        ok = ok && maybe_override(lw.idx_q_norm,          "indexer.q_norm.weight");
        ok = ok && maybe_override(lw.idx_k_norm,          "indexer.k_norm.weight");
        ok = ok && maybe_override(lw.ffn_gate_inp,        "ffn_gate_inp.weight");
        ok = ok && maybe_override(lw.ffn_gate_exps,       "ffn_gate_exps.weight");
        ok = ok && maybe_override(lw.ffn_up_exps,         "ffn_up_exps.weight");
        ok = ok && maybe_override(lw.ffn_down_exps,       "ffn_down_exps.weight");
        ok = ok && maybe_override(lw.ffn_gate_inp_shexp,  "ffn_gate_inp_shexp.weight");
        ok = ok && maybe_override(lw.ffn_gate_shexp,      "ffn_gate_shexp.weight");
        ok = ok && maybe_override(lw.ffn_up_shexp,        "ffn_up_shexp.weight");
        ok = ok && maybe_override(lw.ffn_down_shexp,      "ffn_down_shexp.weight");
        ok = ok && maybe_override(lw.nextn_eh_proj,       "nextn.eh_proj.weight");
        ok = ok && maybe_override(lw.nextn_enorm,         "nextn.enorm.weight");
        ok = ok && maybe_override(lw.nextn_hnorm,         "nextn.hnorm.weight");
        ok = ok && maybe_override(lw.nextn_hc_head_norm,  "nextn.hc_head_norm.weight");
        ok = ok && maybe_override(lw.nextn_hc_head_down,  "nextn.hc_head_down.weight");
        ok = ok && maybe_override(lw.nextn_hc_head_up,    "nextn.hc_head_up.weight");
        if (!ok) {
            destroy();
            return false;
        }
        if (lw.ffn_gate_exps.valid()) {
            lw.gate_exp_stride = static_cast<uint64_t>(weights_.cfg.moe_ffn) * ggml_row_bytes(lw.ffn_gate_exps.type, weights_.cfg.d_model);
        }
        if (lw.ffn_up_exps.valid()) {
            lw.up_exp_stride   = static_cast<uint64_t>(weights_.cfg.moe_ffn) * ggml_row_bytes(lw.ffn_up_exps.type, weights_.cfg.d_model);
        }
        if (lw.ffn_down_exps.valid()) {
            lw.down_exp_stride = static_cast<uint64_t>(weights_.cfg.d_model) * ggml_row_bytes(lw.ffn_down_exps.type, weights_.cfg.moe_ffn);
        }
        if (lw.nextn_eh_proj.valid() && lw.attn_q.valid() && lw.ffn_gate_exps.valid()) {
            weights_.has_mtp_layer = true;
            weights_.cfg.has_mtp   = true;
        }
        std::fprintf(stderr, "[strix] MTP override loaded: %s (%d tensors replaced on blk.%d)\n",
                     mtp_override_path_.c_str(), replaced, weights_.cfg.n_layers);
    }

    // Auto-detect Tier 2 Hadamard rotation metadata from GGUF (explicit per-site GGUF KV takes precedence over CLI --hadamard!)
    {
        const bool gguf_had = weights_.archive.get_bool("strix.hadamard", false);
        hadamard_attn_   = weights_.archive.has_kv("strix.hadamard_attn")
            ? weights_.archive.get_bool("strix.hadamard_attn", false)
            : (opts_.use_hadamard_tier2 || gguf_had);
        hadamard_moe_in_ = weights_.archive.has_kv("strix.hadamard_moe_in")
            ? weights_.archive.get_bool("strix.hadamard_moe_in", false)
            : (opts_.use_hadamard_tier2 || gguf_had);
        if (hadamard_attn_ || hadamard_moe_in_) {
            opts_.use_hadamard_tier2 = true;
        }
    }

    if (!alloc_qwen4_scratch(rt_, weights_.cfg, opts_, scratch_, err)) {
        destroy();
        return false;
    }

    const std::string shader_dir = opts_.shader_dir.empty()
        ? std::string(STRIX_DEFAULT_SHADER_DIR)
        : opts_.shader_dir;
    if (!vk_.init(&rt_, shader_dir, err)) {
        destroy();
        return false;
    }

    if (!tokenizer_.init(weights_.archive, err)) {
        destroy();
        return false;
    }

    // Initialize PLE 3-gram Engram engine if engram shard was attached
    if (weights_.archive.find_tensor("per_layer_token_embd.weight") != nullptr) {
        std::string ple_err;
        if (!ple_.init(weights_.archive, weights_.cfg.ple, &ple_err)) {
            std::fprintf(stderr, "[strix] WARN: PLE init failed (%s) — continuing without PLE\n", ple_err.c_str());
        }
    }

    // Load optional 16K Q4_K shortlist sidecar for ultra-fast MTP drafting
    if (!opts_.shortlist_path.empty()) {
        std::string sl_err;
        if (!shortlist_.load(rt_, opts_.shortlist_path, &sl_err)) {
            std::fprintf(stderr, "[strix] WARN: Shortlist load failed (%s) — MTP will use full lm_head\n", sl_err.c_str());
        }
    }

    // Load optional CSV-SVD exact branch-and-bound sidecar
    if (!opts_.csv_svd_path.empty() && opts_.use_csv_svd) {
        std::string csv_err;
        if (!csv_svd_.load(opts_.csv_svd_path, &csv_err)) {
            std::fprintf(stderr, "[strix] WARN: CSV-SVD load failed (%s) — using full lm_head\n", csv_err.c_str());
        }
    }

    work_cb_        = rt_.alloc_command_buffer();
    single_cb_      = rt_.alloc_command_buffer();
    single_nolm_cb_ = rt_.alloc_command_buffer();
    for (int i = 0; i < 7; ++i) {
        verify_cb_[i] = rt_.alloc_command_buffer();
    }
    for (int i = 0; i < 4; ++i) {
        mtp_cb_cache_[i] = {};
        mtp_cb_cache_[i].cb = rt_.alloc_command_buffer();
    }

    const int32_t n_gdn = weights_.n_gdn_layers;
    ple_conv_backup_.resize(9ULL * 8192ULL, 0.0f);
    gdn_conv_backup_.resize(static_cast<size_t>(n_gdn) * 3ULL * 8192ULL, 0.0f);
    qsa_k_tmp_.resize(static_cast<size_t>(weights_.cfg.max_verify_k) * weights_.cfg.qsa_kv_stride_bytes());
    qsa_v_tmp_.resize(qsa_k_tmp_.size());
    qsa_idx_tmp_.resize(static_cast<size_t>(weights_.cfg.max_verify_k) * weights_.cfg.idx_head_dim);
    cpu_shortlist_logits_.resize(16384);

    // Initialize Tiered Multi-Slot Prefix State Cache (up to 6 hot VRAM slots + Host-RAM spillover!)
    {
        auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };
        ple_conv_floats_ = scratch_.ple_conv_hist.valid()
            ? static_cast<uint32_t>(scratch_.ple_conv_hist.size / sizeof(float)) : 0u;
        gdn_conv_floats_ = (n_gdn > 0 && scratch_.gdn_conv_state[0].valid())
            ? static_cast<uint32_t>(scratch_.gdn_conv_state[0].size / sizeof(float)) : 0u;
        gdn_rec_floats_  = (n_gdn > 0 && scratch_.gdn_rec_state[0].valid())
            ? static_cast<uint32_t>(scratch_.gdn_rec_state[0].size / sizeof(float)) : 0u;

        size_t slot_bytes = 0;
        slot_bytes += align256(static_cast<size_t>(ple_conv_floats_) * sizeof(float));
        slot_bytes += static_cast<size_t>(n_gdn) * align256(static_cast<size_t>(gdn_conv_floats_) * sizeof(float));
        slot_bytes += static_cast<size_t>(n_gdn) * align256(static_cast<size_t>(gdn_rec_floats_) * sizeof(float));
        prefix_slot_bytes_ = align256(slot_bytes);

        // Precompute per-layer offsets inside each slot's lazy QSA + MTP KV & Lightning Indexer backup buffer
        const size_t n_qsa_total = scratch_.k_cache.size(); // 10 trunk + 1 MTP blk.40 = 11
        qsa_k_off_.assign(n_qsa_total, 0);
        qsa_v_off_.assign(n_qsa_total, 0);
        qsa_raw_off_.assign(n_qsa_total, 0);
        qsa_pool_off_.assign(n_qsa_total, 0);
        size_t qoff = 0;
        for (size_t q = 0; q < n_qsa_total; ++q) {
            qsa_k_off_[q]    = qoff; qoff += align256(scratch_.k_cache[q].size);
            qsa_v_off_[q]    = qoff; qoff += align256(scratch_.v_cache[q].size);
            qsa_raw_off_[q]  = qoff; qoff += align256(scratch_.idx_k_raw_cache[q].size);
            qsa_pool_off_[q] = qoff; qoff += align256(scratch_.idx_k_pool_cache[q].size);
        }
        prefix_qsa_bytes_ = align256(qoff);

        // Memory-aware hot VRAM slot count (6 when <= 1 GiB/slot on >=48 GiB UMA, 4 up to 2 GiB/slot, 3 up to 4 GiB, 2 above)
        if (rt_.caps().device_local_bytes >= (48ULL << 30) && prefix_qsa_bytes_ <= (1ULL << 30)) {
            prefix_max_slots_ = 6;
        } else if (rt_.caps().device_local_bytes >= (48ULL << 30) || prefix_qsa_bytes_ <= (2ULL << 30)) {
            prefix_max_slots_ = 4;
        } else if (prefix_qsa_bytes_ <= (4ULL << 30)) {
            prefix_max_slots_ = 3;
        } else {
            prefix_max_slots_ = 2;
        }
        prefix_max_slots_ = std::min(prefix_max_slots_, kMaxVramPrefixSlots);

        // Generous Host-RAM spillover budget leaving OS headroom
        int32_t ram_mb = opts_.prefix_cache_ram_mb;
        if (ram_mb < 0) {
            if (const char* e = std::getenv("STRIX_PREFIX_RAM_MB")) {
                ram_mb = std::atoi(e);
            }
        }
        if (ram_mb == 0) {
            host_ram_budget_bytes_ = 0;
        } else if (ram_mb > 0) {
            host_ram_budget_bytes_ = static_cast<size_t>(ram_mb) << 20;
        } else {
            const size_t sys_ram = detect_total_system_ram_bytes();
            if (sys_ram > (12ULL << 30)) {
                host_ram_budget_bytes_ = std::min<size_t>(sys_ram / 4, 24ULL << 30);
            } else if (sys_ram > 0) {
                host_ram_budget_bytes_ = sys_ram / 6;
            } else {
                host_ram_budget_bytes_ = 2ULL << 30;
            }
        }
        host_ram_used_bytes_ = 0;

        for (auto& vs : vram_slots_) vs = {};
        for (auto& ck : prefix_ckpts_) ck = {};

        if (prefix_slot_bytes_ > 0) {
            prefix_state_pool_ = rt_.alloc_buffer(prefix_slot_bytes_ * static_cast<size_t>(prefix_max_slots_),
                                                  /*host_cached=*/false, /*device_only=*/true);
            if (prefix_state_pool_.valid()) {
                for (int32_t s = 0; s < prefix_max_slots_; ++s) {
                    vram_slots_[s].ckpt_idx     = -1;
                    vram_slots_[s].gpu_base_bda = prefix_state_pool_.bda + static_cast<uint64_t>(s) * prefix_slot_bytes_;
                }
            }
        }
    }

    if (!opts_.dflash2_gguf_path.empty()) {
        const std::string sdir = opts_.shader_dir.empty() ? std::string(STRIX_DEFAULT_SHADER_DIR) : opts_.shader_dir;
        if (!dflash2_.init(&rt_, &vk_, opts_.dflash2_gguf_path, sdir,
                           weights_.cfg.max_batch, opts_.dflash2_quant_mode, err)) {
            return false;
        }
    }

    probe_hidden_buf_ = rt_.alloc_buffer(static_cast<size_t>(weights_.cfg.n_layers) * static_cast<size_t>(weights_.cfg.d_model) * sizeof(float), /*host_cached=*/true);
    steer_buf_        = rt_.alloc_buffer(static_cast<size_t>(kMaxSteerLayers * 2) * kSteerSlotBytes, /*host_cached=*/true);
    if (steer_buf_.host_ptr) {
        std::memset(steer_buf_.host_ptr, 0, static_cast<size_t>(kMaxSteerLayers * 2) * kSteerSlotBytes);
    }

    if (opts_.use_prerecorded_cb) {
        record_prerecorded_single_cb();
    }

    // Reclaim upload staging buffer now that static weights/scratch/DFlash2 are loaded.
    rt_.release_staging_buffer();

    initialized_ = true;
    reset();
    return true;
}

void Qwen4Runner::destroy() {
    if (!initialized_ && rt_.device() == VK_NULL_HANDLE) return;
    if (rt_.device() != VK_NULL_HANDLE) {
        rt_.wait_idle();
    }
    dflash2_.destroy();
    shortlist_.destroy(rt_);
    for (auto& vs : vram_slots_) {
        if (vs.qsa_buf.valid()) {
            rt_.free_buffer(vs.qsa_buf);
        }
        if (vs.dflash2_kv_buf.valid()) {
            rt_.free_buffer(vs.dflash2_kv_buf);
        }
        vs = {};
    }
    if (spill_staging_buf_.valid()) {
        rt_.free_buffer(spill_staging_buf_);
    }
    if (end_state_read_buf_.valid()) {
        rt_.free_buffer(end_state_read_buf_);
    }
    if (prefix_state_pool_.valid()) {
        rt_.free_buffer(prefix_state_pool_);
    }
    if (probe_hidden_buf_.valid()) { rt_.free_buffer(probe_hidden_buf_); }
    if (steer_buf_.valid())        { rt_.free_buffer(steer_buf_); }
    clear_prefix_cache();
    if (work_cb_ != VK_NULL_HANDLE)        { rt_.free_command_buffer(work_cb_);        work_cb_ = VK_NULL_HANDLE; }
    if (single_cb_ != VK_NULL_HANDLE)      { rt_.free_command_buffer(single_cb_);      single_cb_ = VK_NULL_HANDLE; }
    if (single_nolm_cb_ != VK_NULL_HANDLE) { rt_.free_command_buffer(single_nolm_cb_); single_nolm_cb_ = VK_NULL_HANDLE; }
    for (int i = 0; i < 7; ++i) {
        if (verify_cb_[i] != VK_NULL_HANDLE) {
            rt_.free_command_buffer(verify_cb_[i]);
            verify_cb_[i] = VK_NULL_HANDLE;
        }
    }
    for (int i = 0; i < 4; ++i) {
        if (mtp_cb_cache_[i].cb != VK_NULL_HANDLE) {
            rt_.free_command_buffer(mtp_cb_cache_[i].cb);
        }
        mtp_cb_cache_[i] = {};
    }
    vk_.destroy();
    scratch_.state_arena.destroy();
    weights_.weight_arena.destroy();
    weights_.archive.close();
    rt_.destroy();
    single_cb_valid_ = false;
    initialized_     = false;
}

void Qwen4Runner::reset() {
    if (!initialized_) return;
    // Reset LIVE working state ONLY — keep independent multi-slot GPU prefix backups intact across side-requests!
    reset_qwen4_state(rt_, scratch_);
    ple_.reset();
    shortlist_.reset_dynamic();
    cur_pos_             = 0;
    mtp_kv_pos_          = 0;
    high_water_pos_      = 0;
    active_kv_steer_tag_ = prefix_steer_tag_;
    active_kv_tokens_.clear();
}

void Qwen4Runner::clear_prefix_cache() {
    for (auto& vs : vram_slots_) {
        vs.ckpt_idx = -1;
    }
    for (auto& c : prefix_ckpts_) {
        c.valid           = false;
        c.is_boundary     = false;
        c.has_end_state   = false;
        c.steer_tag       = 0;
        c.vram_slot       = -1;
        c.hit_count       = 0;
        c.lru_tick        = 0;
        c.mtp_kv_pos      = 0;
        c.argmax_tok      = 0;
        c.tokens.clear();
        c.final_hidden_0.clear();
        c.mtp_h_in_0.clear();
        free_host_spill(c);
    }
    host_ram_used_bytes_ = 0;
}

size_t Qwen4Runner::prefix_cache_allocated_bytes() const {
    size_t total = prefix_state_pool_.valid() ? prefix_state_pool_.size : 0;
    for (const auto& vs : vram_slots_) {
        if (vs.qsa_buf.valid()) total += vs.qsa_buf.size;
        if (vs.dflash2_kv_buf.valid()) total += vs.dflash2_kv_buf.size;
    }
    if (spill_staging_buf_.valid()) total += spill_staging_buf_.size;
    total += host_ram_used_bytes_;
    return total;
}

void Qwen4Runner::free_host_spill(PrefixCheckpoint& ckpt) {
    if (ckpt.host_spill.valid) {
        const size_t sz = ckpt.host_spill.total_bytes();
        host_ram_used_bytes_ = (host_ram_used_bytes_ >= sz) ? (host_ram_used_bytes_ - sz) : 0;
    }
    ckpt.host_spill.valid      = false;
    ckpt.host_spill.qsa_kv_len = 0;
    std::vector<uint8_t>().swap(ckpt.host_spill.gdn_ple_blob);
    std::vector<uint8_t>().swap(ckpt.host_spill.qsa_blob);
    std::vector<uint8_t>().swap(ckpt.host_spill.dflash2_blob);
}

namespace {

struct GpuCopySeg {
    VkBuffer buf   = VK_NULL_HANDLE;
    size_t   off   = 0;
    size_t   bytes = 0;
};

bool ensure_spill_staging(VkRuntime& rt, VkBufferRef& staging) {
    if (staging.valid() && staging.host_ptr) return true;
    staging = rt.alloc_buffer(64ULL * 1024ULL * 1024ULL, /*host_cached=*/true, /*device_only=*/false);
    if (!staging.valid() || !staging.host_ptr) {
        if (staging.valid()) rt.free_buffer(staging);
        staging = rt.alloc_buffer(16ULL * 1024ULL * 1024ULL, /*host_cached=*/true, /*device_only=*/false);
    }
    if (!staging.valid() || !staging.host_ptr) {
        if (staging.valid()) rt.free_buffer(staging);
        return false;
    }
    return true;
}

bool copy_gpu_segs_to_host(VkRuntime& rt,
                           VkCommandBuffer cb,
                           VkBufferRef& staging,
                           const std::vector<GpuCopySeg>& segs,
                           std::vector<uint8_t>& out) {
    size_t total_bytes = 0;
    for (const auto& s : segs) total_bytes += s.bytes;
    out.resize(total_bytes);
    if (total_bytes == 0) return true;
    if (!ensure_spill_staging(rt, staging)) return false;

    const size_t cap = staging.size;
    size_t out_cursor = 0;
    size_t stg_cursor = 0;
    bool cb_open = false;

    auto flush_batch = [&]() {
        if (!cb_open) return;
        rt.cmd_barrier_host_read(cb);
        rt.end_cmd(cb);
        rt.submit_and_wait(cb);
        std::memcpy(out.data() + out_cursor, staging.host_ptr, stg_cursor);
        out_cursor += stg_cursor;
        stg_cursor = 0;
        cb_open = false;
    };

    for (const auto& seg : segs) {
        size_t seg_off = 0;
        while (seg_off < seg.bytes) {
            if (!cb_open) {
                rt.begin_cmd(cb, true);
                cb_open = true;
            }
            const size_t avail = cap - stg_cursor;
            const size_t take  = std::min(avail, seg.bytes - seg_off);
            VkBufferCopy cpy{seg.off + seg_off, staging.offset + stg_cursor, take};
            vkCmdCopyBuffer(cb, seg.buf, staging.buffer, 1, &cpy);
            stg_cursor += take;
            seg_off    += take;
            if (stg_cursor == cap) flush_batch();
        }
    }
    flush_batch();
    return true;
}

bool copy_host_to_gpu_segs(VkRuntime& rt,
                           VkCommandBuffer cb,
                           VkBufferRef& staging,
                           const std::vector<uint8_t>& src,
                           const std::vector<GpuCopySeg>& segs) {
    size_t total_bytes = 0;
    for (const auto& s : segs) total_bytes += s.bytes;
    if (total_bytes == 0) return true;
    if (src.size() < total_bytes) return false;
    if (!ensure_spill_staging(rt, staging)) return false;

    const size_t cap = staging.size;
    size_t src_cursor = 0;
    size_t seg_idx    = 0;
    size_t seg_off    = 0;
    while (src_cursor < total_bytes) {
        const size_t batch = std::min(cap, total_bytes - src_cursor);
        std::memcpy(staging.host_ptr, src.data() + src_cursor, batch);
        rt.begin_cmd(cb, true);
        size_t stg_off = 0;
        while (stg_off < batch && seg_idx < segs.size()) {
            const auto& seg = segs[seg_idx];
            const size_t take = std::min(batch - stg_off, seg.bytes - seg_off);
            VkBufferCopy cpy{staging.offset + stg_off, seg.off + seg_off, take};
            vkCmdCopyBuffer(cb, staging.buffer, seg.buf, 1, &cpy);
            stg_off += take;
            seg_off += take;
            if (seg_off >= seg.bytes) {
                ++seg_idx;
                seg_off = 0;
            }
        }
        rt.cmd_barrier_transfer_to_compute(cb);
        rt.end_cmd(cb);
        rt.submit_and_wait(cb);
        src_cursor += batch;
    }
    return true;
}

} // namespace

bool Qwen4Runner::spill_vram_slot_to_host(int32_t vram_slot) {
    if (vram_slot < 0 || vram_slot >= prefix_max_slots_) return false;
    auto& vs = vram_slots_[vram_slot];
    if (vs.ckpt_idx < 0 || vs.ckpt_idx >= kMaxPrefixCheckpoints) {
        vs.ckpt_idx = -1;
        return true;
    }
    auto& ckpt = prefix_ckpts_[vs.ckpt_idx];
    if (!ckpt.valid || ckpt.tokens.empty()) {
        ckpt.vram_slot = -1;
        vs.ckpt_idx = -1;
        return true;
    }
    if (ckpt.host_spill.valid) {
        ckpt.vram_slot = -1;
        vs.ckpt_idx = -1;
        return true;
    }

    const auto& cfg = weights_.cfg;
    const size_t L = ckpt.tokens.size();
    const size_t n_qsa_total = scratch_.k_cache.size();
    const size_t kv_bytes   = L * cfg.qsa_kv_stride_bytes();
    const size_t raw_bytes  = L * static_cast<size_t>(cfg.idx_head_dim) * sizeof(uint16_t);
    const size_t pool_bytes = (L / static_cast<size_t>(cfg.idx_kpool)) * static_cast<size_t>(cfg.idx_head_dim) * sizeof(uint16_t);
    const size_t qsa_need   = vs.qsa_buf.valid() ? n_qsa_total * (2 * kv_bytes + raw_bytes + pool_bytes) : 0;
    const size_t df_need    = (dflash2_.valid() && vs.dflash2_kv_buf.valid()) ? dflash2_.kv_backup_bytes() : 0;
    const size_t need_bytes = prefix_slot_bytes_ + qsa_need + df_need;

    if (host_ram_budget_bytes_ == 0 || need_bytes > host_ram_budget_bytes_) {
        return false;
    }

    // Evict lowest-priority already-spilled checkpoints if needed to stay within host RAM budget
    while (host_ram_used_bytes_ + need_bytes > host_ram_budget_bytes_) {
        const int32_t hv = select_host_victim_ckpt(prefix_ckpts_, kMaxPrefixCheckpoints,
                                                   ckpt.tokens, ckpt.is_boundary, ckpt.steer_tag);
        if (hv < 0) return false;
        free_host_spill(prefix_ckpts_[hv]);
        prefix_ckpts_[hv].valid     = false;
        prefix_ckpts_[hv].steer_tag = 0;
        prefix_ckpts_[hv].tokens.clear();
        prefix_ckpts_[hv].final_hidden_0.clear();
        prefix_ckpts_[hv].mtp_h_in_0.clear();
    }

    // Copy GDN + PLE state slice
    std::vector<GpuCopySeg> gdn_segs{
        {prefix_state_pool_.buffer,
         prefix_state_pool_.offset + static_cast<size_t>(vram_slot) * prefix_slot_bytes_,
         prefix_slot_bytes_}
    };
    if (!copy_gpu_segs_to_host(rt_, work_cb_, spill_staging_buf_, gdn_segs, ckpt.host_spill.gdn_ple_blob)) {
        free_host_spill(ckpt);
        return false;
    }

    // Copy active [0..L-1] QSA + MTP KV & Indexer slices
    if (qsa_need > 0) {
        std::vector<GpuCopySeg> qsa_segs;
        qsa_segs.reserve(n_qsa_total * 4);
        for (size_t q = 0; q < n_qsa_total; ++q) {
            qsa_segs.push_back({vs.qsa_buf.buffer, vs.qsa_buf.offset + qsa_k_off_[q], kv_bytes});
            qsa_segs.push_back({vs.qsa_buf.buffer, vs.qsa_buf.offset + qsa_v_off_[q], kv_bytes});
            qsa_segs.push_back({vs.qsa_buf.buffer, vs.qsa_buf.offset + qsa_raw_off_[q], raw_bytes});
            if (pool_bytes > 0) {
                qsa_segs.push_back({vs.qsa_buf.buffer, vs.qsa_buf.offset + qsa_pool_off_[q], pool_bytes});
            }
        }
        if (!copy_gpu_segs_to_host(rt_, work_cb_, spill_staging_buf_, qsa_segs, ckpt.host_spill.qsa_blob)) {
            free_host_spill(ckpt);
            return false;
        }
    }

    // Copy DFlash2 ring KV if active
    if (df_need > 0) {
        std::vector<GpuCopySeg> df_segs{
            {vs.dflash2_kv_buf.buffer, vs.dflash2_kv_buf.offset, df_need}
        };
        if (!copy_gpu_segs_to_host(rt_, work_cb_, spill_staging_buf_, df_segs, ckpt.host_spill.dflash2_blob)) {
            free_host_spill(ckpt);
            return false;
        }
    }

    ckpt.host_spill.valid      = true;
    ckpt.host_spill.qsa_kv_len = L;
    host_ram_used_bytes_ += ckpt.host_spill.total_bytes();
    ckpt.vram_slot = -1;
    vs.ckpt_idx    = -1;
    return true;
}

void Qwen4Runner::save_prefix_checkpoint(bool is_boundary, bool has_end_state, int32_t steer_tag) {
    if (!initialized_ || !prefix_state_pool_.valid() || cur_pos_ <= 0) return;
    if (static_cast<int32_t>(active_kv_tokens_.size()) != cur_pos_) return;
    if (prefix_max_slots_ <= 0) return;
    const uint8_t tag = (steer_tag >= 0) ? static_cast<uint8_t>(steer_tag) : prefix_steer_tag_;
    if (active_kv_steer_tag_ != tag) return;

    const auto& cfg = weights_.cfg;
    auto& sc = scratch_;

    auto capture_end_state_host = [&](PrefixCheckpoint& dst) {
        if (!has_end_state) return;
        dst.final_hidden_0.resize(static_cast<size_t>(cfg.d_model));
        if (sc.final_hidden.host_ptr) {
            std::memcpy(dst.final_hidden_0.data(), sc.final_hidden.host_ptr,
                        static_cast<size_t>(cfg.d_model) * sizeof(float));
        }
        if (end_state_read_buf_.valid() && end_state_read_buf_.host_ptr) {
            dst.mtp_h_in_0.resize(static_cast<size_t>(cfg.hc_dim()));
            std::memcpy(dst.mtp_h_in_0.data(), end_state_read_buf_.host_ptr,
                        static_cast<size_t>(cfg.hc_dim()) * sizeof(float));
        }
        if (sc.argmax_out.host_ptr) {
            dst.argmax_tok = static_cast<int32_t>(*static_cast<const uint32_t*>(sc.argmax_out.host_ptr));
        }
        dst.has_end_state = true;
    };

    // 1. If an identical checkpoint with matching steer_tag already exists (in VRAM or Host RAM), refresh LRU/flags (0 ms!)
    for (int32_t i = 0; i < kMaxPrefixCheckpoints; ++i) {
        auto& c = prefix_ckpts_[i];
        if (c.valid && c.steer_tag == tag && static_cast<int32_t>(c.tokens.size()) == cur_pos_ &&
            std::memcmp(c.tokens.data(), active_kv_tokens_.data(),
                        static_cast<size_t>(cur_pos_) * sizeof(int32_t)) == 0) {
            c.lru_tick     = ++prefix_lru_tick_;
            c.is_boundary  = c.is_boundary || is_boundary;
            if (has_end_state && !c.has_end_state) {
                if (!end_state_read_buf_.valid()) {
                    end_state_read_buf_ = rt_.alloc_buffer(static_cast<size_t>(cfg.hc_dim()) * sizeof(float),
                                                           /*host_cached=*/true, /*device_only=*/false);
                }
                if (end_state_read_buf_.valid()) {
                    rt_.begin_cmd(work_cb_, true);
                    VkBufferCopy rc{sc.mtp_h_in.offset, end_state_read_buf_.offset,
                                    static_cast<size_t>(cfg.hc_dim()) * sizeof(float)};
                    vkCmdCopyBuffer(work_cb_, sc.mtp_h_in.buffer, end_state_read_buf_.buffer, 1, &rc);
                    rt_.cmd_barrier_host_read(work_cb_);
                    rt_.end_cmd(work_cb_);
                    rt_.submit_and_wait(work_cb_);
                }
                capture_end_state_host(c);
            }
            return;
        }
    }

    // Inherit hit_count from strict-prefix lineage (matching steer_tag) so multi-turn chats keep priority
    uint32_t inherited_hits = 0;
    for (int32_t i = 0; i < kMaxPrefixCheckpoints; ++i) {
        const auto& c = prefix_ckpts_[i];
        if (c.valid && c.steer_tag == tag && is_strict_prefix(c.tokens, active_kv_tokens_)) {
            if (c.hit_count > inherited_hits) inherited_hits = c.hit_count;
        }
    }

    // 2. Pick a hot VRAM slot (free slot first, else spill victim slot to Host RAM!)
    int32_t vram_slot = -1;
    for (int32_t v = 0; v < prefix_max_slots_; ++v) {
        if (vram_slots_[v].ckpt_idx < 0) {
            vram_slot = v;
            break;
        }
    }
    if (vram_slot < 0) {
        vram_slot = select_vram_victim_slot(prefix_ckpts_, vram_slots_, prefix_max_slots_, active_kv_tokens_, tag);
        const int32_t victim_cidx = vram_slots_[vram_slot].ckpt_idx;
        if (!spill_vram_slot_to_host(vram_slot)) {
            // Host RAM unavailable/full: never allow a non-boundary L_turn_end to evict a boundary checkpoint from its own lineage!
            if (victim_cidx >= 0 && !is_boundary &&
                prefix_ckpts_[victim_cidx].is_boundary &&
                prefix_ckpts_[victim_cidx].steer_tag == tag &&
                is_strict_prefix(prefix_ckpts_[victim_cidx].tokens, active_kv_tokens_)) {
                return;
            }
            if (victim_cidx >= 0) {
                auto& vc = prefix_ckpts_[victim_cidx];
                vc.valid         = false;
                vc.is_boundary   = false;
                vc.has_end_state = false;
                vc.steer_tag     = 0;
                vc.vram_slot     = -1;
                vc.tokens.clear();
                vc.final_hidden_0.clear();
                vc.mtp_h_in_0.clear();
                free_host_spill(vc);
            }
            vram_slots_[vram_slot].ckpt_idx = -1;
        }
    }

    // 3. Pick a logical checkpoint slot in [0..kMaxPrefixCheckpoints-1]
    int32_t cidx = -1;
    for (int32_t i = 0; i < kMaxPrefixCheckpoints; ++i) {
        if (!prefix_ckpts_[i].valid) { cidx = i; break; }
    }
    if (cidx < 0) {
        cidx = select_host_victim_ckpt(prefix_ckpts_, kMaxPrefixCheckpoints, active_kv_tokens_, is_boundary, tag);
        if (cidx < 0) return;
        if (!is_boundary && prefix_ckpts_[cidx].is_boundary &&
            prefix_ckpts_[cidx].steer_tag == tag &&
            is_strict_prefix(prefix_ckpts_[cidx].tokens, active_kv_tokens_)) {
            return;
        }
        free_host_spill(prefix_ckpts_[cidx]);
        prefix_ckpts_[cidx] = {};
    }

    auto& vs  = vram_slots_[vram_slot];
    auto& dst = prefix_ckpts_[cidx];
    // Lazily allocate this VRAM slot's independent GPU QSA + MTP KV & Indexer backup buffer on first use
    if (!vs.qsa_buf.valid() && prefix_qsa_bytes_ > 0) {
        vs.qsa_buf = rt_.alloc_buffer(prefix_qsa_bytes_, /*host_cached=*/false, /*device_only=*/true);
    }
    if (dflash2_.valid() && !vs.dflash2_kv_buf.valid() && dflash2_.kv_backup_bytes() > 0) {
        vs.dflash2_kv_buf = rt_.alloc_buffer(dflash2_.kv_backup_bytes(), /*host_cached=*/false, /*device_only=*/true);
    }
    if (has_end_state && !end_state_read_buf_.valid()) {
        end_state_read_buf_ = rt_.alloc_buffer(static_cast<size_t>(cfg.hc_dim()) * sizeof(float),
                                               /*host_cached=*/true, /*device_only=*/false);
    }

    const int32_t n_gdn = weights_.n_gdn_layers;
    const size_t n_qsa_total = sc.k_cache.size();
    const size_t L = static_cast<size_t>(cur_pos_);
    const size_t kv_bytes   = L * cfg.qsa_kv_stride_bytes();
    const size_t raw_bytes  = L * static_cast<size_t>(cfg.idx_head_dim) * sizeof(uint16_t);
    const size_t pool_blks  = L / static_cast<size_t>(cfg.idx_kpool);
    const size_t pool_bytes = pool_blks * static_cast<size_t>(cfg.idx_head_dim) * sizeof(uint16_t);
    auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };

    // Single GPU CB: copy ONLY active [0..L-1] QSA+MTP KV & Indexer (vkCmdCopyBuffer) + GDN/PLE states (cmd_copy_f32)!
    rt_.begin_cmd(work_cb_, true);
    {
        VkMemoryBarrier mb{};
        mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(work_cb_,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    if (vs.qsa_buf.valid()) {
        for (size_t q = 0; q < n_qsa_total; ++q) {
            VkBufferCopy rk{sc.k_cache[q].offset, qsa_k_off_[q], kv_bytes};
            vkCmdCopyBuffer(work_cb_, sc.k_cache[q].buffer, vs.qsa_buf.buffer, 1, &rk);
            VkBufferCopy rv{sc.v_cache[q].offset, qsa_v_off_[q], kv_bytes};
            vkCmdCopyBuffer(work_cb_, sc.v_cache[q].buffer, vs.qsa_buf.buffer, 1, &rv);
            VkBufferCopy rr{sc.idx_k_raw_cache[q].offset, qsa_raw_off_[q], raw_bytes};
            vkCmdCopyBuffer(work_cb_, sc.idx_k_raw_cache[q].buffer, vs.qsa_buf.buffer, 1, &rr);
            if (pool_bytes > 0) {
                VkBufferCopy rp{sc.idx_k_pool_cache[q].offset, qsa_pool_off_[q], pool_bytes};
                vkCmdCopyBuffer(work_cb_, sc.idx_k_pool_cache[q].buffer, vs.qsa_buf.buffer, 1, &rp);
            }
        }
    }

    uint64_t off = 0;
    if (ple_conv_floats_ > 0 && sc.ple_conv_hist.valid()) {
        vk_.cmd_copy_f32(work_cb_, sc.ple_conv_hist.bda, vs.gpu_base_bda + off, ple_conv_floats_);
        off += align256(static_cast<size_t>(ple_conv_floats_) * sizeof(float));
    }
    const size_t gconv_stride = align256(static_cast<size_t>(gdn_conv_floats_) * sizeof(float));
    for (int32_t g = 0; g < n_gdn; ++g) {
        vk_.cmd_copy_f32(work_cb_, sc.gdn_conv_state[g].bda, vs.gpu_base_bda + off, gdn_conv_floats_);
        off += gconv_stride;
    }
    const size_t grec_stride = align256(static_cast<size_t>(gdn_rec_floats_) * sizeof(float));
    for (int32_t g = 0; g < n_gdn; ++g) {
        vk_.cmd_copy_f32(work_cb_, sc.gdn_rec_state[g].bda, vs.gpu_base_bda + off, gdn_rec_floats_);
        off += grec_stride;
    }
    if (dflash2_.valid() && vs.dflash2_kv_buf.valid()) {
        dflash2_.cmd_backup_kv(work_cb_, vs.dflash2_kv_buf.bda);
    }
    if (has_end_state && end_state_read_buf_.valid()) {
        VkBufferCopy rc{sc.mtp_h_in.offset, end_state_read_buf_.offset,
                        static_cast<size_t>(cfg.hc_dim()) * sizeof(float)};
        vkCmdCopyBuffer(work_cb_, sc.mtp_h_in.buffer, end_state_read_buf_.buffer, 1, &rc);
    }

    {
        VkMemoryBarrier mb{};
        mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(work_cb_,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }
    rt_.end_cmd(work_cb_);
    rt_.submit_and_wait(work_cb_);

    free_host_spill(dst);
    dst.tokens          = active_kv_tokens_;
    dst.ple_prev_window = ple_.save_prev_window();
    dst.mtp_kv_pos      = mtp_kv_pos_;
    dst.hit_count       = inherited_hits;
    dst.lru_tick        = ++prefix_lru_tick_;
    dst.is_boundary     = is_boundary;
    dst.has_end_state   = false;
    dst.steer_tag       = tag;
    dst.vram_slot       = vram_slot;
    dst.valid           = true;
    vs.ckpt_idx         = cidx;
    if (has_end_state) {
        capture_end_state_host(dst);
    }
}

int32_t Qwen4Runner::try_restore_prefix(const int32_t* prompt_tokens, int32_t n_prompt, int32_t steer_tag) {
    if (!initialized_ || !prefix_state_pool_.valid() || !prompt_tokens || n_prompt <= 1) return 0;
    const uint8_t tag = (steer_tag >= 0) ? static_cast<uint8_t>(steer_tag) : prefix_steer_tag_;

    int32_t best_idx = -1;
    int32_t best_len = 0;
    bool    best_live_kv_intact = false;

    for (int32_t i = 0; i < kMaxPrefixCheckpoints; ++i) {
        const auto& c = prefix_ckpts_[i];
        if (!c.valid || c.steer_tag != tag || c.tokens.empty()) continue;
        const int32_t L = static_cast<int32_t>(c.tokens.size());
        // Allow L <= n_prompt when end-state (final_hidden_0 + mtp_h_in_0 + argmax_tok) is saved; else L < n_prompt
        const bool len_ok = c.has_end_state ? (L <= n_prompt) : (L < n_prompt);
        if (!len_ok) continue;
        if (L < best_len) continue;
        if (L == best_len && (best_idx >= 0 && (prefix_ckpts_[best_idx].vram_slot >= 0 || c.vram_slot < 0))) continue;
        if (std::memcmp(c.tokens.data(), prompt_tokens,
                        static_cast<size_t>(L) * sizeof(int32_t)) != 0) continue;

        const bool live_ok = (active_kv_steer_tag_ == tag &&
                              L <= static_cast<int32_t>(active_kv_tokens_.size()) &&
                              std::memcmp(c.tokens.data(), active_kv_tokens_.data(),
                                          static_cast<size_t>(L) * sizeof(int32_t)) == 0);
        const bool has_vram_backup = (c.vram_slot >= 0 && vram_slots_[c.vram_slot].qsa_buf.valid());
        const bool has_host_backup = c.host_spill.valid;
        if (c.vram_slot < 0 && !has_host_backup) continue;
        if (!live_ok && !has_vram_backup && !has_host_backup) continue;

        best_idx            = i;
        best_len            = L;
        best_live_kv_intact = live_ok;
    }
    if (best_idx < 0) return 0;

    auto& src = prefix_ckpts_[best_idx];
    auto& sc  = scratch_;
    const auto& cfg = weights_.cfg;
    const int32_t n_gdn = weights_.n_gdn_layers;
    const size_t n_qsa_total = sc.k_cache.size();
    const size_t L = static_cast<size_t>(best_len);
    const size_t kv_stride_b  = cfg.qsa_kv_stride_bytes();
    const size_t raw_stride_b = static_cast<size_t>(cfg.idx_head_dim) * sizeof(uint16_t);
    const size_t kv_bytes     = L * kv_stride_b;
    const size_t raw_bytes    = L * raw_stride_b;
    const size_t pool_blks    = L / static_cast<size_t>(cfg.idx_kpool);
    const size_t pool_bytes   = pool_blks * raw_stride_b;
    auto align256 = [](size_t n) -> size_t { return (n + 255ULL) & ~255ULL; };

    const auto t0 = std::chrono::steady_clock::now();
    bool promoted_from_host = false;

    // If checkpoint was spilled to Host RAM, promote it back into a hot VRAM slot first!
    if (src.vram_slot < 0) {
        if (!src.host_spill.valid) return 0;
        int32_t target_vs = -1;
        for (int32_t v = 0; v < prefix_max_slots_; ++v) {
            if (vram_slots_[v].ckpt_idx < 0) { target_vs = v; break; }
        }
        if (target_vs < 0) {
            std::vector<int32_t> incoming(prompt_tokens, prompt_tokens + n_prompt);
            target_vs = select_vram_victim_slot(prefix_ckpts_, vram_slots_, prefix_max_slots_, incoming, tag);
            const int32_t victim_cidx = vram_slots_[target_vs].ckpt_idx;
            if (!spill_vram_slot_to_host(target_vs)) {
                if (victim_cidx >= 0) {
                    auto& vc = prefix_ckpts_[victim_cidx];
                    vc.valid = false;
                    vc.steer_tag = 0;
                    vc.vram_slot = -1;
                    vc.tokens.clear();
                    free_host_spill(vc);
                }
                vram_slots_[target_vs].ckpt_idx = -1;
            }
        }

        auto& vs = vram_slots_[target_vs];
        if (!vs.qsa_buf.valid() && prefix_qsa_bytes_ > 0) {
            vs.qsa_buf = rt_.alloc_buffer(prefix_qsa_bytes_, /*host_cached=*/false, /*device_only=*/true);
        }
        if (dflash2_.valid() && !vs.dflash2_kv_buf.valid() && dflash2_.kv_backup_bytes() > 0) {
            vs.dflash2_kv_buf = rt_.alloc_buffer(dflash2_.kv_backup_bytes(), /*host_cached=*/false, /*device_only=*/true);
        }

        std::vector<GpuCopySeg> gdn_segs{
            {prefix_state_pool_.buffer,
             prefix_state_pool_.offset + static_cast<size_t>(target_vs) * prefix_slot_bytes_,
             prefix_slot_bytes_}
        };
        if (!copy_host_to_gpu_segs(rt_, work_cb_, spill_staging_buf_, src.host_spill.gdn_ple_blob, gdn_segs)) {
            return 0;
        }
        if (!src.host_spill.qsa_blob.empty() && vs.qsa_buf.valid()) {
            std::vector<GpuCopySeg> qsa_segs;
            qsa_segs.reserve(n_qsa_total * 4);
            for (size_t q = 0; q < n_qsa_total; ++q) {
                qsa_segs.push_back({vs.qsa_buf.buffer, vs.qsa_buf.offset + qsa_k_off_[q], kv_bytes});
                qsa_segs.push_back({vs.qsa_buf.buffer, vs.qsa_buf.offset + qsa_v_off_[q], kv_bytes});
                qsa_segs.push_back({vs.qsa_buf.buffer, vs.qsa_buf.offset + qsa_raw_off_[q], raw_bytes});
                if (pool_bytes > 0) {
                    qsa_segs.push_back({vs.qsa_buf.buffer, vs.qsa_buf.offset + qsa_pool_off_[q], pool_bytes});
                }
            }
            if (!copy_host_to_gpu_segs(rt_, work_cb_, spill_staging_buf_, src.host_spill.qsa_blob, qsa_segs)) {
                return 0;
            }
        }
        if (!src.host_spill.dflash2_blob.empty() && vs.dflash2_kv_buf.valid()) {
            std::vector<GpuCopySeg> df_segs{
                {vs.dflash2_kv_buf.buffer, vs.dflash2_kv_buf.offset, src.host_spill.dflash2_blob.size()}
            };
            if (!copy_host_to_gpu_segs(rt_, work_cb_, spill_staging_buf_, src.host_spill.dflash2_blob, df_segs)) {
                return 0;
            }
        }
        free_host_spill(src);
        src.vram_slot  = target_vs;
        vs.ckpt_idx    = best_idx;
        promoted_from_host = true;
    }

    const auto& vs = vram_slots_[src.vram_slot];
    if (!best_live_kv_intact && !vs.qsa_buf.valid()) return 0;

    rt_.begin_cmd(work_cb_, true);
    {
        VkMemoryBarrier mb{};
        mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(work_cb_,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    // Cross-session restore: GPU-copy [0..L-1] QSA + MTP KV & Indexer back from vs.qsa_buf (zero CPU WC reads!)
    if (!best_live_kv_intact) {
        for (size_t q = 0; q < n_qsa_total; ++q) {
            VkBufferCopy rk{qsa_k_off_[q], sc.k_cache[q].offset, kv_bytes};
            vkCmdCopyBuffer(work_cb_, vs.qsa_buf.buffer, sc.k_cache[q].buffer, 1, &rk);
            VkBufferCopy rv{qsa_v_off_[q], sc.v_cache[q].offset, kv_bytes};
            vkCmdCopyBuffer(work_cb_, vs.qsa_buf.buffer, sc.v_cache[q].buffer, 1, &rv);
            VkBufferCopy rr{qsa_raw_off_[q], sc.idx_k_raw_cache[q].offset, raw_bytes};
            vkCmdCopyBuffer(work_cb_, vs.qsa_buf.buffer, sc.idx_k_raw_cache[q].buffer, 1, &rr);
            if (pool_bytes > 0) {
                VkBufferCopy rp{qsa_pool_off_[q], sc.idx_k_pool_cache[q].offset, pool_bytes};
                vkCmdCopyBuffer(work_cb_, vs.qsa_buf.buffer, sc.idx_k_pool_cache[q].buffer, 1, &rp);
            }
        }
        // Clear any leftover MTP blk.40 tail [L .. high_water_pos_) written by an evicted longer side-request
        if (high_water_pos_ > best_len && n_qsa_total > static_cast<size_t>(weights_.n_qsa_layers)) {
            const size_t qm = static_cast<size_t>(weights_.n_qsa_layers);
            const size_t tail_toks = static_cast<size_t>(high_water_pos_ - best_len);
            vkCmdFillBuffer(work_cb_, sc.k_cache[qm].buffer, sc.k_cache[qm].offset + kv_bytes, tail_toks * kv_stride_b, 0u);
            vkCmdFillBuffer(work_cb_, sc.v_cache[qm].buffer, sc.v_cache[qm].offset + kv_bytes, tail_toks * kv_stride_b, 0u);
            vkCmdFillBuffer(work_cb_, sc.idx_k_raw_cache[qm].buffer, sc.idx_k_raw_cache[qm].offset + raw_bytes, tail_toks * raw_stride_b, 0u);
            const size_t hw_pool_blks = (static_cast<size_t>(high_water_pos_) + static_cast<size_t>(cfg.idx_kpool) - 1ULL)
                                      / static_cast<size_t>(cfg.idx_kpool);
            if (hw_pool_blks > pool_blks) {
                vkCmdFillBuffer(work_cb_, sc.idx_k_pool_cache[qm].buffer,
                                sc.idx_k_pool_cache[qm].offset + pool_bytes,
                                (hw_pool_blks - pool_blks) * raw_stride_b, 0u);
            }
        }
    }

    uint64_t off = 0;
    if (ple_conv_floats_ > 0 && sc.ple_conv_hist.valid()) {
        vk_.cmd_copy_f32(work_cb_, vs.gpu_base_bda + off, sc.ple_conv_hist.bda, ple_conv_floats_);
        off += align256(static_cast<size_t>(ple_conv_floats_) * sizeof(float));
    }
    const size_t gconv_stride = align256(static_cast<size_t>(gdn_conv_floats_) * sizeof(float));
    for (int32_t g = 0; g < n_gdn; ++g) {
        vk_.cmd_copy_f32(work_cb_, vs.gpu_base_bda + off, sc.gdn_conv_state[g].bda, gdn_conv_floats_);
        off += gconv_stride;
    }
    const size_t grec_stride = align256(static_cast<size_t>(gdn_rec_floats_) * sizeof(float));
    for (int32_t g = 0; g < n_gdn; ++g) {
        vk_.cmd_copy_f32(work_cb_, vs.gpu_base_bda + off, sc.gdn_rec_state[g].bda, gdn_rec_floats_);
        off += grec_stride;
    }
    // Always restore DFlash2 sliding-window KV ring (~20 MB, 0.18 ms) since ring slots wrap every 2048 tokens!
    if (dflash2_.valid() && vs.dflash2_kv_buf.valid()) {
        dflash2_.cmd_restore_kv(work_cb_, vs.dflash2_kv_buf.bda);
    }

    {
        VkMemoryBarrier mb{};
        mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(work_cb_,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }
    rt_.end_cmd(work_cb_);
    rt_.submit_and_wait(work_cb_);

    // Restore exact-length end-state (L == n_prompt) when matched
    if (best_len == n_prompt && src.has_end_state) {
        if (!src.final_hidden_0.empty() && sc.final_hidden.host_ptr) {
            std::memcpy(sc.final_hidden.host_ptr, src.final_hidden_0.data(),
                        src.final_hidden_0.size() * sizeof(float));
        }
        if (sc.argmax_out.host_ptr) {
            *static_cast<uint32_t*>(sc.argmax_out.host_ptr) = static_cast<uint32_t>(src.argmax_tok);
        }
        if (!src.mtp_h_in_0.empty()) {
            rt_.upload_to_buffer(sc.mtp_h_in, src.mtp_h_in_0.data(),
                                 src.mtp_h_in_0.size() * sizeof(float), 0);
        }
    }

    const double restore_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    ple_.restore_prev_window(src.ple_prev_window);
    if (best_live_kv_intact) {
        active_kv_tokens_.resize(static_cast<size_t>(best_len));
    } else {
        active_kv_tokens_ = src.tokens;
        // Re-register restored session's tokens into dynamic 16K MTP shortlist after side-request reset
        if (shortlist_.valid()) {
            shortlist_.ensure_tokens(src.tokens.data(), best_len, weights_.output);
        }
        const double copied_mb = static_cast<double>(n_qsa_total * (2 * kv_bytes + raw_bytes + pool_bytes) + prefix_slot_bytes_) / (1024.0 * 1024.0);
        std::printf("[strix-cache] %s restore: ckpt=%d vram=%d len=%d (%.1f MiB) in %.2f ms\n",
                    promoted_from_host ? "Host-RAM->GPU" : "Cross-session GPU",
                    best_idx, src.vram_slot, best_len, copied_mb, restore_ms);
        std::fflush(stdout);
    }

    cur_pos_             = best_len;
    mtp_kv_pos_          = src.mtp_kv_pos;
    high_water_pos_      = std::max(high_water_pos_, best_len);
    active_kv_steer_tag_ = tag;
    src.hit_count       += 1;
    src.lru_tick         = ++prefix_lru_tick_;
    return best_len;
}

bool Qwen4Runner::eval_lm_head_from_final_hidden(float* out_logits) {
    if (!initialized_) return false;
    const auto& cfg = weights_.cfg;
    auto& sc = scratch_;
    rt_.begin_cmd(work_cb_, true);
    rt_.cmd_barrier_transfer_to_compute(work_cb_);
    vk_.cmd_lm_head_and_argmax(work_cb_, weights_.output, sc, cfg, 1);
    rt_.cmd_barrier_host_read(work_cb_);
    rt_.end_cmd(work_cb_);
    rt_.submit_and_wait(work_cb_);
    if (out_logits) {
        std::memcpy(out_logits, sc.logits.host_ptr, static_cast<size_t>(cfg.vocab_size) * sizeof(float));
    }
    return true;
}

void Qwen4Runner::record_layer(VkCommandBuffer cb,
                               const Qwen4LayerWeights& lw,
                               uint32_t start_pos,
                               uint32_t batch,
                               bool use_ctrl_block,
                               bool is_mtp,
                               bool is_tree_verify,
                               bool ffn_last_token_only,
                               bool skip_ffn,
                               uint32_t ffn_tail_tokens) {
    const auto& cfg = weights_.cfg;
    auto& sc = scratch_;

    // 1. Optional PLE 3-gram Engram injection (blk.1 only, BEFORE hc_attn_mix!)
    if (lw.has_ple && ple_.is_enabled()) {
        vk_.cmd_ple_inject(cb, lw, sc, cfg, batch, /*update_history=*/!is_tree_verify);
        rt_.cmd_barrier_compute(cb);
    }

    // 2. Pre-Attention Hyper-Connections mix: res_hc [B, 4, 2048] -> mixed [B, 2048] + inject [B, 4]
    vk_.cmd_hc_mix(cb,
                   lw.hc_attn_norm,
                   lw.hc_attn_down_inject,
                   lw.hc_attn_down,
                   lw.hc_attn_inject,
                   lw.hc_attn_up,
                   sc.res_hc.bda, sc.hc_xn.bda, sc.hc_lo_inj.bda, sc.hc_up.bda,
                   sc.q8_act_q.bda, sc.q8_act_ds.bda, sc.mixed.bda,
                   static_cast<uint32_t>(cfg.d_model),
                   static_cast<uint32_t>(cfg.hc_count),
                   static_cast<uint32_t>(cfg.hc_low_rank),
                   cfg.rms_eps, batch, /*has_inject=*/true);
    rt_.cmd_barrier_compute(cb);

    if (!is_mtp && probe_active_ && lw.layer_idx >= 0 && lw.layer_idx < cfg.n_layers && probe_hidden_buf_.bda != 0) {
        const uint64_t src_off = static_cast<uint64_t>(batch - 1u) * static_cast<uint64_t>(cfg.d_model) * sizeof(float);
        const uint64_t dst_off = static_cast<uint64_t>(lw.layer_idx) * static_cast<uint64_t>(cfg.d_model) * sizeof(float);
        vk_.cmd_copy_f32(cb, sc.mixed.bda + src_off, probe_hidden_buf_.bda + dst_off, static_cast<uint32_t>(cfg.d_model));
    }

    if (!is_mtp && dflash2_.valid()) {
        const int32_t tap_slot = dflash2_.target_layer_slot(lw.layer_idx);
        if (tap_slot >= 0) {
            dflash2_.cmd_record_tap(cb, sc.mixed.bda, tap_slot, batch);
            if (hadamard_attn_) {
                rt_.cmd_barrier_compute(cb);
            }
        }
    }

    if (hadamard_attn_ && !is_mtp) {
        vk_.cmd_fwht(cb, sc.mixed.bda, static_cast<uint32_t>(cfg.d_model), batch * static_cast<uint32_t>(cfg.d_model));
        rt_.cmd_barrier_compute(cb);
    }

    // 3. Attention Sub-Block (30x Gated DeltaNet vs 10x QSA + MTP blk.40)
    // Note: vk_kernels cmd_linear now uses Direct-FP32 activations (zero quantize_q8_1 overhead!)
    if (lw.is_recurrent) {
        if (lw.attn_qkv_gate.valid()) {
            vk_.cmd_linear(cb, lw.attn_qkv_gate, sc.mixed.bda, sc.q8_act_q.bda, sc.q8_act_ds.bda,
                           sc.gdn_qkvz.bda, batch, /*x_already_q8=*/true);
        } else {
            vk_.cmd_linear(cb, lw.attn_qkv, sc.mixed.bda, sc.q8_act_q.bda, sc.q8_act_ds.bda,
                           sc.gdn_qkvz.bda, batch, true);
            vk_.cmd_linear(cb, lw.attn_gate, sc.mixed.bda, sc.q8_act_q.bda, sc.q8_act_ds.bda,
                           sc.gdn_qkvz.bda + 8192ULL * sizeof(float), batch, true);
        }

        if (lw.ssm_beta_alpha.valid()) {
            vk_.cmd_linear(cb, lw.ssm_beta_alpha, sc.mixed.bda, sc.q8_act_q.bda, sc.q8_act_ds.bda,
                           sc.gdn_ba.bda, batch, true);
        } else {
            vk_.cmd_linear(cb, lw.ssm_beta, sc.mixed.bda, sc.q8_act_q.bda, sc.q8_act_ds.bda,
                           sc.gdn_ba.bda, batch, true);
            vk_.cmd_linear(cb, lw.ssm_alpha, sc.mixed.bda, sc.q8_act_q.bda, sc.q8_act_ds.bda,
                           sc.gdn_ba.bda + 32ULL * sizeof(float), batch, true);
        }
        rt_.cmd_barrier_compute(cb);

        // Conv1d (k=4) + SiLU + per-head L2 norm (1e-6) + beta/decay gates
        vk_.cmd_gdn_conv_silu_l2(cb, lw, sc, cfg, batch, /*update_conv_state=*/!is_tree_verify);
        rt_.cmd_barrier_compute(cb);

        // Recurrence + fused RMSNorm * sigmoid(z) -> sc.gdn_y [batch, 4096]
        if (is_tree_verify) {
            vk_.cmd_gdn_tree_wy_verify(cb, lw, sc, cfg, batch, opts_.use_bf16_deltanet_state);
        } else {
            vk_.cmd_gdn_recurrence(cb, lw, sc, cfg, batch, opts_.use_bf16_deltanet_state);
        }
        rt_.cmd_barrier_compute(cb);

        // Output projection: ssm_out [4096 -> 2048] -> proj_out
        vk_.cmd_linear(cb, lw.ssm_out, sc.gdn_y.bda, sc.q8_act_q.bda, sc.q8_act_ds.bda,
                       sc.proj_out.bda, batch, /*x_already_q8=*/false);
        rt_.cmd_barrier_compute(cb);
    } else {
        // QSA + Lightning Indexer (all 5 projections run concurrently on Direct-FP32 mixed!)
        vk_.cmd_linear(cb, lw.attn_q, sc.mixed.bda, sc.q8_act_q.bda, sc.q8_act_ds.bda, sc.q_full.bda, batch, true);
        vk_.cmd_linear(cb, lw.attn_k, sc.mixed.bda, sc.q8_act_q.bda, sc.q8_act_ds.bda, sc.k_cur.bda, batch, true);
        vk_.cmd_linear(cb, lw.attn_v, sc.mixed.bda, sc.q8_act_q.bda, sc.q8_act_ds.bda, sc.v_cur.bda, batch, true);
        if (lw.idx_q_proj.valid()) {
            vk_.cmd_linear(cb, lw.idx_q_proj, sc.mixed.bda, sc.q8_act_q.bda, sc.q8_act_ds.bda, sc.idx_q.bda, batch, true);
            vk_.cmd_linear(cb, lw.idx_k_proj, sc.mixed.bda, sc.q8_act_q.bda, sc.q8_act_ds.bda, sc.idx_k_raw.bda, batch, true);
        }
        rt_.cmd_barrier_compute(cb);

        vk_.cmd_qsa_qkv_rope_and_index(cb, lw, sc, cfg, start_pos, batch, use_ctrl_block, is_mtp);
        rt_.cmd_barrier_compute(cb);
        vk_.cmd_qsa_indexer_topk(cb, lw, sc, cfg, start_pos, batch, use_ctrl_block, is_mtp);
        rt_.cmd_barrier_compute(cb);
        vk_.cmd_qsa_attention(cb, lw, sc, cfg, start_pos, batch, use_ctrl_block, is_mtp, is_tree_verify);
        rt_.cmd_barrier_compute(cb);

        vk_.cmd_linear(cb, lw.attn_output, sc.attn_out.bda, sc.q8_act_q.bda, sc.q8_act_ds.bda,
                       sc.proj_out.bda, batch, /*x_already_q8=*/false);
        rt_.cmd_barrier_compute(cb);
    }

    if (!is_mtp && steer_enabled_ && lw.layer_idx >= 0 && lw.layer_idx < kMaxSteerLayers && steer_slot_active_[lw.layer_idx * 2]) {
        vk_.cmd_rank1_steer(cb, sc.proj_out.bda,
                            steer_buf_.bda + static_cast<uint64_t>(lw.layer_idx * 2) * kSteerSlotBytes,
                            static_cast<uint32_t>(cfg.d_model), batch);
        rt_.cmd_barrier_compute(cb);
    }

    // 4. Post-Attention Hyper-Connections combine
    vk_.cmd_hc_combine(cb, sc.res_hc.bda, sc.proj_out.bda, sc.hc_lo_inj.bda,
                       static_cast<uint32_t>(cfg.hc_low_rank),
                       static_cast<uint32_t>(cfg.hc_low_rank + cfg.hc_count),
                       static_cast<uint32_t>(cfg.d_model),
                       static_cast<uint32_t>(cfg.hc_count),
                       batch);
    rt_.cmd_barrier_compute(cb);

    if (skip_ffn) {
        return;
    }

    const uint32_t eff_ffn_tail = (ffn_tail_tokens > 0u) ? ffn_tail_tokens : (ffn_last_token_only ? 1u : 0u);
    const uint32_t ffn_batch = (eff_ffn_tail > 0u && eff_ffn_tail < batch) ? eff_ffn_tail : batch;
    const uint64_t ffn_res_bda = (ffn_batch < batch)
        ? (sc.res_hc.bda + static_cast<uint64_t>(batch - ffn_batch) * static_cast<uint64_t>(cfg.hc_dim()) * sizeof(float))
        : sc.res_hc.bda;

    // 5. Pre-FFN Hyper-Connections mix
    vk_.cmd_hc_mix(cb,
                   lw.hc_ffn_norm,
                   lw.hc_ffn_down_inject,
                   lw.hc_ffn_down,
                   lw.hc_ffn_inject,
                   lw.hc_ffn_up,
                   ffn_res_bda, sc.hc_xn.bda, sc.hc_lo_inj.bda, sc.hc_up.bda,
                   sc.q8_act_q.bda, sc.q8_act_ds.bda, sc.mixed.bda,
                   static_cast<uint32_t>(cfg.d_model),
                   static_cast<uint32_t>(cfg.hc_count),
                   static_cast<uint32_t>(cfg.hc_low_rank),
                   cfg.rms_eps, ffn_batch, /*has_inject=*/true);
    rt_.cmd_barrier_compute(cb);

    if (hadamard_moe_in_ && !is_mtp) {
        vk_.cmd_fwht(cb, sc.mixed.bda, static_cast<uint32_t>(cfg.d_model), ffn_batch * static_cast<uint32_t>(cfg.d_model));
        rt_.cmd_barrier_compute(cb);
    }

    // 6. MoE FFN (256 experts Top-8 + 1 gated shared expert)
    vk_.cmd_moe_router(cb, lw, sc, cfg, ffn_batch,
                       opts_.adaptive_k_threshold,
                       opts_.adaptive_k_min,
                       is_tree_verify ? opts_.moe_spec_budget : 0);
    if (!vk_.shared_overlap_enabled()) {
        rt_.cmd_barrier_compute(cb);
    }
    vk_.cmd_moe_ffn(cb, lw, sc, cfg, ffn_batch);
    rt_.cmd_barrier_compute(cb);

    if (!is_mtp && steer_enabled_ && lw.layer_idx >= 0 && lw.layer_idx < kMaxSteerLayers && steer_slot_active_[lw.layer_idx * 2 + 1]) {
        vk_.cmd_rank1_steer(cb, sc.proj_out.bda,
                            steer_buf_.bda + static_cast<uint64_t>(lw.layer_idx * 2 + 1) * kSteerSlotBytes,
                            static_cast<uint32_t>(cfg.d_model), ffn_batch);
        rt_.cmd_barrier_compute(cb);
    }

    // 7. Post-FFN Hyper-Connections combine
    vk_.cmd_hc_combine(cb, ffn_res_bda, sc.proj_out.bda, sc.hc_lo_inj.bda,
                       static_cast<uint32_t>(cfg.hc_low_rank),
                       static_cast<uint32_t>(cfg.hc_low_rank + cfg.hc_count),
                       static_cast<uint32_t>(cfg.d_model),
                       static_cast<uint32_t>(cfg.hc_count),
                       ffn_batch);
    rt_.cmd_barrier_compute(cb);
}

void Qwen4Runner::record_prerecorded_single_cb() {
    const auto& cfg = weights_.cfg;
    auto& sc = scratch_;

    auto build_one = [&](VkCommandBuffer cb, bool include_lm_head) {
        rt_.begin_cmd(cb, /*one_time_submit=*/false);
        rt_.cmd_barrier_transfer_to_compute(cb);

        vk_.cmd_hc_broadcast(cb, sc.emb_in.bda, sc.res_hc.bda,
                             static_cast<uint32_t>(cfg.d_model),
                             static_cast<uint32_t>(cfg.hc_count), 1);
        rt_.cmd_barrier_compute(cb);

        for (int32_t il = 0; il < cfg.n_layers; ++il) {
            record_layer(cb, weights_.layers[il], /*start_pos=*/0, /*batch=*/1,
                         /*use_ctrl_block=*/true, /*is_mtp=*/false, /*is_tree_verify=*/false);
        }

        // Tap trunk res_hc [4, 2048] BEFORE final output_hc collapse for native MTP!
        vk_.cmd_copy_f32(cb, sc.res_hc.bda, sc.mtp_h_in.bda, static_cast<uint32_t>(cfg.hc_dim()));

        // Final HC collapse (no inject) -> sc.final_hidden [2048]
        vk_.cmd_hc_mix(cb,
                       weights_.output_hc_norm, TensorRef{},
                       weights_.output_hc_down, TensorRef{},
                       weights_.output_hc_up,
                       sc.res_hc.bda, sc.hc_xn.bda, sc.hc_lo_inj.bda, sc.hc_up.bda,
                       sc.q8_act_q.bda, sc.q8_act_ds.bda, sc.final_hidden.bda,
                       static_cast<uint32_t>(cfg.d_model),
                       static_cast<uint32_t>(cfg.hc_count),
                       static_cast<uint32_t>(cfg.hc_low_rank),
                       cfg.rms_eps, 1, /*has_inject=*/false);
        rt_.cmd_barrier_compute(cb);

        if (include_lm_head) {
            vk_.cmd_lm_head_and_argmax(cb, weights_.output, sc, cfg, 1);
        }

        rt_.cmd_barrier_host_read(cb);
        rt_.end_cmd(cb);
    };

    build_one(single_cb_, true);
    build_one(single_nolm_cb_, false);

    auto build_verify = [&](VkCommandBuffer cb, uint32_t k_nodes) {
        rt_.begin_cmd(cb, /*one_time_submit=*/false);
        rt_.cmd_barrier_transfer_to_compute(cb);
        vk_.cmd_hc_broadcast(cb, sc.emb_in.bda, sc.res_hc.bda,
                             static_cast<uint32_t>(cfg.d_model),
                             static_cast<uint32_t>(cfg.hc_count), k_nodes);
        rt_.cmd_barrier_compute(cb);
        for (int32_t il = 0; il < cfg.n_layers; ++il) {
            record_layer(cb, weights_.layers[il], /*start_pos=*/0, k_nodes,
                         /*use_ctrl_block=*/true, /*is_mtp=*/false, /*is_tree_verify=*/true);
        }
        vk_.cmd_copy_f32(cb, sc.res_hc.bda, sc.mtp_h_in.bda, k_nodes * static_cast<uint32_t>(cfg.hc_dim()));
        vk_.cmd_hc_mix(cb, weights_.output_hc_norm, TensorRef{},
                       weights_.output_hc_down, TensorRef{}, weights_.output_hc_up,
                       sc.res_hc.bda, sc.hc_xn.bda, sc.hc_lo_inj.bda, sc.hc_up.bda,
                       sc.q8_act_q.bda, sc.q8_act_ds.bda, sc.final_hidden.bda,
                       static_cast<uint32_t>(cfg.d_model), static_cast<uint32_t>(cfg.hc_count),
                       static_cast<uint32_t>(cfg.hc_low_rank), cfg.rms_eps, k_nodes, false);
        rt_.cmd_barrier_compute(cb);
        vk_.cmd_lm_head_and_argmax(cb, weights_.output, sc, cfg, k_nodes);
        rt_.cmd_barrier_host_read(cb);
        rt_.end_cmd(cb);
    };
    for (uint32_t k = 2u; k <= 8u; ++k) {
        build_verify(verify_cb_[k - 2u], k);
    }

    single_cb_valid_ = true;
}

bool Qwen4Runner::prefill(const int32_t* tokens, int32_t n_tokens, int32_t start_pos, float* out_logits,
                          bool compute_logits) {
    if (!initialized_ || !tokens || n_tokens <= 0) return false;
    const auto& cfg = weights_.cfg;
    auto& sc = scratch_;

    // Ensure StepControlBlock.flags is cleared so QSA shaders do not inherit tree-verify flags from prior turns
    static_cast<StepControlBlock*>(sc.step_ctrl.host_ptr)->flags = 0u;
    if (start_pos == 0) {
        active_kv_steer_tag_ = prefix_steer_tag_;
    }

    // Dynamically register prompt tokens in the 16K MTP shortlist so prompt-specific identifiers draft accurately!
    if (shortlist_.valid()) {
        shortlist_.ensure_tokens(tokens, n_tokens, weights_.output);
    }

    int32_t offset = 0;
    while (offset < n_tokens) {
        const int32_t chunk = std::min<int32_t>(cfg.max_batch, n_tokens - offset);
        const bool is_last_chunk = (offset + chunk == n_tokens);
        const uint32_t chunk_pos = static_cast<uint32_t>(start_pos + offset);

        // Determine blk.40 MTP kv_only catch-up tail window on the final chunk so MTP is warm on token 0
        int32_t mtp_catchup_b0 = chunk;
        if (is_last_chunk && compute_logits && opts_.use_mtp && weights_.has_mtp_layer && chunk >= 2) {
            int32_t catchup_max = 64;
            if (const char* e = std::getenv("STRIX_MTP_CATCHUP_TOKENS")) {
                catchup_max = std::max<int32_t>(0, std::atoi(e));
            }
            if (catchup_max > 0) {
                int32_t b0 = std::max<int32_t>(1, chunk - catchup_max);
                const int32_t abs0 = static_cast<int32_t>(chunk_pos) + b0;
                if (abs0 >= 4 && (abs0 & 3) != 0) {
                    const int32_t aligned_b0 = b0 + (4 - (abs0 & 3));
                    if (aligned_b0 < chunk) {
                        b0 = aligned_b0;
                    }
                }
                mtp_catchup_b0 = b0;
            }
        }
        const uint32_t il39_ffn_tail = (mtp_catchup_b0 < chunk)
            ? static_cast<uint32_t>(chunk - (mtp_catchup_b0 - 1))
            : ((is_last_chunk && compute_logits) ? 1u : 0u);

        // Extract embeddings directly into persistently mapped Vulkan UMA staging buffer
        float* emb_dst = static_cast<float*>(sc.emb_in.host_ptr);
        for (int32_t b = 0; b < chunk; ++b) {
            avx512::extract_embedding_row(weights_.tok_embd_type, weights_.tok_embd_host_ptr,
                                          tokens[offset + b], cfg.d_model,
                                          emb_dst + static_cast<size_t>(b) * cfg.d_model);
        }

        // Gather PLE 3-gram Engram rows for the whole chunk (advancing rolling predecessor window)
        if (ple_.is_enabled()) {
            ple_.gather_batch(tokens + offset, chunk, static_cast<float*>(sc.ple_emb.host_ptr), /*advance_state=*/true);
        }

        // Record & submit prefill chunk; split large chunks across smaller CBs so no single
        // GPU submission ever exceeds Linux amdgpu or Windows WDDM ~2s compute TDR timeout.
        int32_t layers_per_cb = cfg.n_layers;
        if (!rt_.caps().has_coop_matrix_f16 && chunk >= 64) {
            layers_per_cb = (chunk >= 128) ? 8 : 10;
        } else if (chunk >= 512) {
            layers_per_cb = 10;
        }
        if (const char* e = std::getenv("STRIX_PREFILL_LAYERS_PER_CB")) {
            const int32_t v = std::atoi(e);
            if (v >= 1 && v <= cfg.n_layers) layers_per_cb = v;
        }
        rt_.begin_cmd(work_cb_, true);
        rt_.cmd_barrier_transfer_to_compute(work_cb_);

        vk_.cmd_hc_broadcast(work_cb_, sc.emb_in.bda, sc.res_hc.bda,
                             static_cast<uint32_t>(cfg.d_model),
                             static_cast<uint32_t>(cfg.hc_count),
                             static_cast<uint32_t>(chunk));
        rt_.cmd_barrier_compute(work_cb_);

        for (int32_t il = 0; il < cfg.n_layers; ++il) {
            // Tail pruning on final layer il=39: compute post-FFN states only for tokens read by MTP catch-up + head!
            const bool is_last_layer = (il == cfg.n_layers - 1);
            const bool skip_ffn      = is_last_layer && (!is_last_chunk || !compute_logits);
            const bool ffn_last_only = is_last_layer && is_last_chunk && compute_logits && (chunk > 1);
            record_layer(work_cb_, weights_.layers[il], chunk_pos, static_cast<uint32_t>(chunk),
                         /*use_ctrl_block=*/false, /*is_mtp=*/false, /*is_tree_verify=*/false,
                         ffn_last_only, skip_ffn, is_last_layer ? il39_ffn_tail : 0u);
            if ((il + 1) < cfg.n_layers && ((il + 1) % layers_per_cb) == 0) {
                rt_.cmd_barrier_host_read(work_cb_);
                rt_.end_cmd(work_cb_);
                rt_.submit_and_wait(work_cb_);
                rt_.begin_cmd(work_cb_, true);
                rt_.cmd_barrier_transfer_to_compute(work_cb_);
            }
        }

        if (dflash2_.valid()) {
            rt_.cmd_barrier_compute(work_cb_);
            dflash2_.cmd_inject_context(work_cb_, chunk_pos, static_cast<uint32_t>(chunk));
        }

        if (is_last_chunk && compute_logits) {
            // Warm blk.40 MTP QSA KV + Lightning Indexer cache on the prompt tail (kv_only: zero perturbation to sc.res_hc!)
            if (mtp_catchup_b0 < chunk) {
                const auto& mtp_lw = weights_.mtp_layer;
                const int32_t catchup_n = chunk - mtp_catchup_b0;
                const uint32_t D = static_cast<uint32_t>(cfg.d_model);
                const uint32_t HCD = static_cast<uint32_t>(cfg.hc_dim());
                // Stash tail embeddings in dead sc.gdn_qkvz before mini-batches overwrite sc.emb_in[0..7]
                const uint64_t emb_tail_src = sc.emb_in.bda + static_cast<uint64_t>(mtp_catchup_b0) * D * sizeof(float);
                vk_.cmd_copy_f32(work_cb_, emb_tail_src, sc.gdn_qkvz.bda, static_cast<uint32_t>(catchup_n) * D);
                rt_.cmd_barrier_compute(work_cb_);

                const int32_t max_k = std::max<int32_t>(1, cfg.max_verify_k);
                for (int32_t off = 0; off < catchup_n; off += max_k) {
                    const uint32_t mb = static_cast<uint32_t>(std::min<int32_t>(max_k, catchup_n - off));
                    const int32_t b0  = mtp_catchup_b0 + off;
                    const uint64_t res_src = sc.res_hc.bda + static_cast<uint64_t>(b0 - 1) * HCD * sizeof(float);
                    const uint64_t emb_src = sc.gdn_qkvz.bda + static_cast<uint64_t>(off) * D * sizeof(float);
                    vk_.cmd_copy_f32(work_cb_, res_src, sc.mtp_h_in.bda, mb * HCD);
                    vk_.cmd_copy_f32(work_cb_, emb_src, sc.emb_in.bda, mb * D);
                    rt_.cmd_barrier_compute(work_cb_);

                    vk_.cmd_mtp_eh_prep(work_cb_, mtp_lw, sc, cfg, mb);
                    rt_.cmd_barrier_compute(work_cb_);

                    vk_.cmd_hc_mix(work_cb_,
                                   mtp_lw.hc_attn_norm,
                                   mtp_lw.hc_attn_down_inject,
                                   mtp_lw.hc_attn_down,
                                   mtp_lw.hc_attn_inject,
                                   mtp_lw.hc_attn_up,
                                   sc.mtp_res_hc.bda, sc.hc_xn.bda, sc.hc_lo_inj.bda, sc.hc_up.bda,
                                   sc.q8_act_q.bda, sc.q8_act_ds.bda, sc.mixed.bda,
                                   D, static_cast<uint32_t>(cfg.hc_count),
                                   static_cast<uint32_t>(cfg.hc_low_rank),
                                   cfg.rms_eps, mb, /*has_inject=*/false);
                    rt_.cmd_barrier_compute(work_cb_);

                    vk_.cmd_linear(work_cb_, mtp_lw.attn_k, sc.mixed.bda, sc.q8_act_q.bda, sc.q8_act_ds.bda,
                                   sc.k_cur.bda, mb, false);
                    vk_.cmd_linear(work_cb_, mtp_lw.attn_v, sc.mixed.bda, sc.q8_act_q.bda, sc.q8_act_ds.bda,
                                   sc.v_cur.bda, mb, false);
                    if (mtp_lw.idx_k_proj.valid()) {
                        vk_.cmd_linear(work_cb_, mtp_lw.idx_k_proj, sc.mixed.bda, sc.q8_act_q.bda, sc.q8_act_ds.bda,
                                       sc.idx_k_raw.bda, mb, false);
                    }
                    rt_.cmd_barrier_compute(work_cb_);

                    vk_.cmd_qsa_qkv_rope_and_index(work_cb_, mtp_lw, sc, cfg,
                                                   chunk_pos + static_cast<uint32_t>(b0), mb,
                                                   /*use_ctrl_block=*/false, /*is_mtp_ctrl=*/true);
                    rt_.cmd_barrier_compute(work_cb_);
                }
            }

            // Tap final prompt token's res_hc [4, 2048] into sc.mtp_h_in[0] for immediate MTP drafting!
            const uint64_t last_hc_off = static_cast<uint64_t>(chunk - 1) * cfg.hc_dim() * sizeof(float);
            vk_.cmd_copy_f32(work_cb_, sc.res_hc.bda + last_hc_off, sc.mtp_h_in.bda, static_cast<uint32_t>(cfg.hc_dim()));

            // Collapse ONLY the final prompt token (batch=1 on last_hc_off!) -> sc.final_hidden[0]
            vk_.cmd_hc_mix(work_cb_,
                           weights_.output_hc_norm, TensorRef{},
                           weights_.output_hc_down, TensorRef{},
                           weights_.output_hc_up,
                           sc.res_hc.bda + last_hc_off, sc.hc_xn.bda, sc.hc_lo_inj.bda, sc.hc_up.bda,
                           sc.q8_act_q.bda, sc.q8_act_ds.bda, sc.final_hidden.bda,
                           static_cast<uint32_t>(cfg.d_model),
                           static_cast<uint32_t>(cfg.hc_count),
                           static_cast<uint32_t>(cfg.hc_low_rank),
                           cfg.rms_eps, 1, /*has_inject=*/false);
            rt_.cmd_barrier_compute(work_cb_);

            vk_.cmd_lm_head_and_argmax(work_cb_, weights_.output, sc, cfg, 1);
        }

        rt_.cmd_barrier_host_read(work_cb_);
        rt_.end_cmd(work_cb_);
        rt_.submit_and_wait(work_cb_);

        offset += chunk;
    }

    cur_pos_ = start_pos + n_tokens;
    mtp_kv_pos_ = cur_pos_;
    high_water_pos_ = std::max(high_water_pos_, cur_pos_);
    if (static_cast<int32_t>(active_kv_tokens_.size()) > start_pos) {
        active_kv_tokens_.resize(static_cast<size_t>(start_pos));
    }
    active_kv_tokens_.insert(active_kv_tokens_.end(), tokens, tokens + n_tokens);
    if (out_logits && compute_logits) {
        std::memcpy(out_logits, sc.logits.host_ptr, static_cast<size_t>(cfg.vocab_size) * sizeof(float));
    }
    return true;
}

int32_t Qwen4Runner::forward_single(int32_t token_id, int32_t pos, float* out_logits, bool compute_full_lmhead) {
    const auto& cfg = weights_.cfg;
    auto& sc = scratch_;

    // 1. Issue PLE MADV_WILLNEED prefetch immediately, then extract embedding + gather PLE into UMA staging
    int64_t ple_rows[16];
    if (ple_.is_enabled()) {
        ple_.hash_token(token_id, ple_rows);
        ple_.prefetch_rows(ple_rows);
    }

    avx512::extract_embedding_row(weights_.tok_embd_type, weights_.tok_embd_host_ptr,
                                  token_id, cfg.d_model, static_cast<float*>(sc.emb_in.host_ptr));

    if (ple_.is_enabled()) {
        ple_.gather_to_host(ple_rows, static_cast<float*>(sc.ple_emb.host_ptr), /*parallel_cold=*/false);
        ple_.push_token(token_id);
    }

    if (shortlist_.valid()) {
        shortlist_.ensure_token(token_id, weights_.output);
    }

    // 2. Update host-visible StepControlBlock and submit pre-recorded BDA CB!
    auto* ctrl = static_cast<StepControlBlock*>(sc.step_ctrl.host_ptr);
    fill_step_ctrl(ctrl, static_cast<uint32_t>(pos), static_cast<uint32_t>(mtp_kv_pos_), 1);

    if (opts_.use_prerecorded_cb && single_cb_valid_) {
        rt_.submit_and_wait(compute_full_lmhead ? single_cb_ : single_nolm_cb_);
        if (dflash2_.valid()) {
            rt_.begin_cmd(work_cb_, true);
            rt_.cmd_barrier_transfer_to_compute(work_cb_);
            dflash2_.cmd_inject_context(work_cb_, static_cast<uint32_t>(pos), 1u);
            rt_.cmd_barrier_host_read(work_cb_);
            rt_.end_cmd(work_cb_);
            rt_.submit_and_wait(work_cb_);
        }
    } else {
        rt_.begin_cmd(work_cb_, true);
        rt_.cmd_barrier_transfer_to_compute(work_cb_);
        vk_.cmd_hc_broadcast(work_cb_, sc.emb_in.bda, sc.res_hc.bda,
                             static_cast<uint32_t>(cfg.d_model), static_cast<uint32_t>(cfg.hc_count), 1);
        rt_.cmd_barrier_compute(work_cb_);
        for (int32_t il = 0; il < cfg.n_layers; ++il) {
            record_layer(work_cb_, weights_.layers[il], static_cast<uint32_t>(pos), 1,
                         false, false, false);
        }
        if (dflash2_.valid()) {
            rt_.cmd_barrier_compute(work_cb_);
            dflash2_.cmd_inject_context(work_cb_, static_cast<uint32_t>(pos), 1u);
        }
        vk_.cmd_copy_f32(work_cb_, sc.res_hc.bda, sc.mtp_h_in.bda, static_cast<uint32_t>(cfg.hc_dim()));
        vk_.cmd_hc_mix(work_cb_, weights_.output_hc_norm, TensorRef{},
                       weights_.output_hc_down, TensorRef{}, weights_.output_hc_up,
                       sc.res_hc.bda, sc.hc_xn.bda, sc.hc_lo_inj.bda, sc.hc_up.bda,
                       sc.q8_act_q.bda, sc.q8_act_ds.bda, sc.final_hidden.bda,
                       static_cast<uint32_t>(cfg.d_model), static_cast<uint32_t>(cfg.hc_count),
                       static_cast<uint32_t>(cfg.hc_low_rank), cfg.rms_eps, 1, false);
        rt_.cmd_barrier_compute(work_cb_);
        if (compute_full_lmhead) {
            vk_.cmd_lm_head_and_argmax(work_cb_, weights_.output, sc, cfg, 1);
        }
        rt_.cmd_barrier_host_read(work_cb_);
        rt_.end_cmd(work_cb_);
        rt_.submit_and_wait(work_cb_);
    }

    cur_pos_ = pos + 1;
    high_water_pos_ = std::max(high_water_pos_, cur_pos_);
    if (static_cast<int32_t>(active_kv_tokens_.size()) > pos) {
        active_kv_tokens_.resize(static_cast<size_t>(pos));
    }
    active_kv_tokens_.push_back(token_id);

    if (!compute_full_lmhead && opts_.use_csv_svd && csv_svd_.valid()) {
        auto r = csv_svd_.eval_exact_greedy(rt_, vk_, work_cb_, weights_.output, sc, cfg,
                                            static_cast<const float*>(sc.final_hidden.host_ptr),
                                            sc.final_hidden.bda, nullptr, 0, out_logits);
        return r.top1_id;
    }

    if (out_logits) {
        std::memcpy(out_logits, sc.logits.host_ptr, static_cast<size_t>(cfg.vocab_size) * sizeof(float));
    }
    return static_cast<int32_t>(*static_cast<const uint32_t*>(sc.argmax_out.host_ptr));
}

bool Qwen4Runner::forward_verify_tree(const int32_t* tokens,
                                      const int32_t* parents,
                                      const int32_t* node_pos,
                                      int32_t n_nodes,
                                      int32_t start_pos,
                                      bool compute_full_lmhead) {
    if (!initialized_ || n_nodes <= 0 || n_nodes > weights_.cfg.max_verify_k) return false;
    const auto& cfg = weights_.cfg;
    auto& sc = scratch_;

    // 1. Snapshot ONLY the 2-int PLE rolling predecessor window on CPU!
    // GPU conv states (ple_conv_hist, gdn_conv_state[0..29]) and DeltaNet S_0 (63 MB) are NEVER mutated
    // during verify (update_history=false, update_conv_state=false, TreeWY read-only), so ZERO copies needed!
    ple_prev_snap_ = ple_.save_prev_window();

    // 2. Write embeddings, tree PLE Engrams, and tree parent indices into UMA staging
    float* emb_dst = static_cast<float*>(sc.emb_in.host_ptr);
    for (int32_t i = 0; i < n_nodes; ++i) {
        avx512::extract_embedding_row(weights_.tok_embd_type, weights_.tok_embd_host_ptr,
                                      tokens[i], cfg.d_model,
                                      emb_dst + static_cast<size_t>(i) * cfg.d_model);
    }
    if (ple_.is_enabled()) {
        ple_.gather_tree(tokens, parents, n_nodes, static_cast<float*>(sc.ple_emb.host_ptr));
    }
    std::memcpy(sc.tree_parents.host_ptr, parents, static_cast<size_t>(n_nodes) * sizeof(int32_t));
    // Populate sc.tok_ids[0..n_nodes-1] with exact logical tree RoPE positions (or start_pos + i fallback)
    auto* pos_dst = static_cast<uint32_t*>(sc.tok_ids.host_ptr);
    if (node_pos) {
        for (int32_t i = 0; i < n_nodes; ++i) {
            pos_dst[i] = static_cast<uint32_t>(node_pos[i]);
        }
    } else {
        for (int32_t i = 0; i < n_nodes; ++i) {
            pos_dst[i] = static_cast<uint32_t>(start_pos + i);
        }
    }

    // Set StepControlBlock.flags bit 0 (is_tree_verify = 1) for BOTH pre-recorded AND dynamic paths!
    // QSA RoPE & Lightning Indexer shaders read ctrl->flags to rotate at sc.tok_ids[b], skip Mode 2
    // mutation, and pool newly completed tree blocks on-the-fly along each node's ancestor branch.
    auto* ctrl = static_cast<StepControlBlock*>(sc.step_ctrl.host_ptr);
    fill_step_ctrl(ctrl, static_cast<uint32_t>(start_pos), static_cast<uint32_t>(mtp_kv_pos_),
                   static_cast<uint32_t>(n_nodes), /*flags=*/1u);

    // 3. Submit pre-recorded verify CB for K=2..8 (ZERO CPU CB recording overhead!) or dynamic fallback
    high_water_pos_ = std::max(high_water_pos_, start_pos + n_nodes);
    if (opts_.use_prerecorded_cb && single_cb_valid_ && compute_full_lmhead && n_nodes >= 2 && n_nodes <= 8) {
        rt_.submit_and_wait(verify_cb_[n_nodes - 2]);
        return true;
    }

    rt_.begin_cmd(work_cb_, true);
    rt_.cmd_barrier_transfer_to_compute(work_cb_);

    vk_.cmd_hc_broadcast(work_cb_, sc.emb_in.bda, sc.res_hc.bda,
                         static_cast<uint32_t>(cfg.d_model),
                         static_cast<uint32_t>(cfg.hc_count),
                         static_cast<uint32_t>(n_nodes));
    rt_.cmd_barrier_compute(work_cb_);

    for (int32_t il = 0; il < cfg.n_layers; ++il) {
        record_layer(work_cb_, weights_.layers[il],
                     static_cast<uint32_t>(start_pos),
                     static_cast<uint32_t>(n_nodes),
                     /*use_ctrl_block=*/false, /*is_mtp=*/false, /*is_tree_verify=*/true);
    }

    // Tap ALL n_nodes res_hc vectors [n_nodes, 8192] into sc.mtp_h_in for zero-recompute next MTP round!
    vk_.cmd_copy_f32(work_cb_, sc.res_hc.bda, sc.mtp_h_in.bda,
                     static_cast<uint32_t>(n_nodes * cfg.hc_dim()));

    // Collapse all n_nodes -> sc.final_hidden [n_nodes, 2048]
    vk_.cmd_hc_mix(work_cb_,
                   weights_.output_hc_norm, TensorRef{},
                   weights_.output_hc_down, TensorRef{},
                   weights_.output_hc_up,
                   sc.res_hc.bda, sc.hc_xn.bda, sc.hc_lo_inj.bda, sc.hc_up.bda,
                   sc.q8_act_q.bda, sc.q8_act_ds.bda, sc.final_hidden.bda,
                   static_cast<uint32_t>(cfg.d_model),
                   static_cast<uint32_t>(cfg.hc_count),
                   static_cast<uint32_t>(cfg.hc_low_rank),
                   cfg.rms_eps, static_cast<uint32_t>(n_nodes), /*has_inject=*/false);
    rt_.cmd_barrier_compute(work_cb_);

    if (compute_full_lmhead) {
        vk_.cmd_lm_head_and_argmax(work_cb_, weights_.output, sc, cfg, static_cast<uint32_t>(n_nodes));
    }

    rt_.cmd_barrier_host_read(work_cb_);
    rt_.end_cmd(work_cb_);
    rt_.submit_and_wait(work_cb_);
    return true;
}

bool Qwen4Runner::commit_verify_path(const int32_t* tokens,
                                     const int32_t* accept_nodes,
                                     int32_t n_accept,
                                     int32_t start_pos) {
    if (!initialized_ || n_accept <= 0) return false;
    const auto& cfg = weights_.cfg;
    auto& sc = scratch_;

    // 1. Write accepted node indices for TreeWY DeltaNet commit
    std::memcpy(sc.tree_accept_path.host_ptr, accept_nodes, static_cast<size_t>(n_accept) * sizeof(int32_t));

    // Check if accepted path is non-contiguous (e.g. branching tree took branch 2: [0, 2, 4])
    bool contiguous = true;
    for (int32_t i = 0; i < n_accept; ++i) {
        if (accept_nodes[i] != i) {
            contiguous = false;
            break;
        }
    }

    // 2. Advance CPU PLE rolling predecessor window strictly along the accepted path!
    const int32_t last_node = accept_nodes[n_accept - 1];
    ple_.restore_prev_window(ple_prev_snap_);
    for (int32_t i = 0; i < n_accept; ++i) {
        ple_.push_token(tokens[accept_nodes[i]]);
    }

    // 3. If branching tree took a non-contiguous path, compact QSA KV & raw indexer cells into [start_pos .. start_pos+n_accept-1]
    const bool qsa_host_mapped = (weights_.n_qsa_layers > 0 && sc.k_cache[0].host_ptr != nullptr);
    if (!contiguous && qsa_host_mapped) {
        const size_t kv_stride_b = cfg.qsa_kv_stride_bytes();
        const size_t idx_stride  = static_cast<size_t>(cfg.idx_head_dim); // 128 f16
        for (int32_t q = 0; q < weights_.n_qsa_layers; ++q) {
            auto* k_base = static_cast<uint8_t*>(sc.k_cache[q].host_ptr);
            auto* v_base = static_cast<uint8_t*>(sc.v_cache[q].host_ptr);
            auto* r_base = static_cast<uint16_t*>(sc.idx_k_raw_cache[q].host_ptr);
            for (int32_t i = 0; i < n_accept; ++i) {
                const int32_t src_slot = start_pos + accept_nodes[i];
                std::memcpy(qsa_k_tmp_.data() + i * kv_stride_b, k_base + src_slot * kv_stride_b, kv_stride_b);
                std::memcpy(qsa_v_tmp_.data() + i * kv_stride_b, v_base + src_slot * kv_stride_b, kv_stride_b);
                std::memcpy(qsa_idx_tmp_.data() + i * idx_stride, r_base + src_slot * idx_stride, idx_stride * sizeof(uint16_t));
            }
            std::memcpy(k_base + start_pos * kv_stride_b, qsa_k_tmp_.data(), n_accept * kv_stride_b);
            std::memcpy(v_base + start_pos * kv_stride_b, qsa_v_tmp_.data(), n_accept * kv_stride_b);
            std::memcpy(r_base + start_pos * idx_stride, qsa_idx_tmp_.data(), n_accept * idx_stride * sizeof(uint16_t));
        }
    }

    // Check whether any accepted token completes a 4-token Lightning Indexer block ((p & 3) == 3)
    bool has_completed_qsa_blk = false;
    for (int32_t p = start_pos; p < start_pos + n_accept; ++p) {
        if ((p & 3) == 3) {
            has_completed_qsa_blk = true;
            break;
        }
    }

    // 4. Single GPU commit CB (ALL copies & QSA block pooling on GPU @ 110 GB/s — ZERO slow CPU WC reads!):
    //    - Commit 30 DeltaNet TreeWY states into S_0
    //    - Copy accepted post-conv snapshots from gdn_conv_snap & ple_conv_snap on GPU
    //    - Compact QSA KV & raw indexer cells on GPU when device_only (!qsa_host_mapped)
    //    - Pool any newly completed 4-token Lightning Indexer blocks into idx_k_pool_cache via ctrl->flags = 2u
    //    - Copy last accepted node's tapped res_hc into sc.mtp_h_in[0]
    auto* ctrl = static_cast<StepControlBlock*>(sc.step_ctrl.host_ptr);
    ctrl->flags = has_completed_qsa_blk ? 2u : 0u;

    rt_.begin_cmd(work_cb_, true);
    rt_.cmd_barrier_transfer_to_compute(work_cb_);

    if (!contiguous && !qsa_host_mapped) {
        // Topological tree order guarantees accept_nodes[i] >= i and strictly increasing,
        // so copying in ascending i order with per-step transfer barriers never clobbers future sources.
        const size_t kv_stride_b  = cfg.qsa_kv_stride_bytes();
        const size_t raw_stride_b = static_cast<size_t>(cfg.idx_head_dim) * sizeof(uint16_t);
        bool did_copy = false;
        for (int32_t i = 0; i < n_accept; ++i) {
            if (accept_nodes[i] == i) continue;
            const size_t src_slot = static_cast<size_t>(start_pos + accept_nodes[i]);
            const size_t dst_slot = static_cast<size_t>(start_pos + i);
            for (int32_t q = 0; q < weights_.n_qsa_layers; ++q) {
                VkBufferCopy rk{sc.k_cache[q].offset + src_slot * kv_stride_b,
                                sc.k_cache[q].offset + dst_slot * kv_stride_b, kv_stride_b};
                vkCmdCopyBuffer(work_cb_, sc.k_cache[q].buffer, sc.k_cache[q].buffer, 1, &rk);
                VkBufferCopy rv{sc.v_cache[q].offset + src_slot * kv_stride_b,
                                sc.v_cache[q].offset + dst_slot * kv_stride_b, kv_stride_b};
                vkCmdCopyBuffer(work_cb_, sc.v_cache[q].buffer, sc.v_cache[q].buffer, 1, &rv);
                VkBufferCopy rr{sc.idx_k_raw_cache[q].offset + src_slot * raw_stride_b,
                                sc.idx_k_raw_cache[q].offset + dst_slot * raw_stride_b, raw_stride_b};
                vkCmdCopyBuffer(work_cb_, sc.idx_k_raw_cache[q].buffer, sc.idx_k_raw_cache[q].buffer, 1, &rr);
            }
            VkMemoryBarrier mb{};
            mb.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(work_cb_,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 1, &mb, 0, nullptr, 0, nullptr);
            did_copy = true;
        }
        if (did_copy) {
            rt_.cmd_barrier_transfer_to_compute(work_cb_);
        }
    }

    if (ple_.is_enabled() && sc.ple_conv_hist.valid() && sc.ple_conv_snap.valid()) {
        const uint64_t snap_off = static_cast<uint64_t>(last_node) * 9ULL * 8192ULL * sizeof(float);
        vk_.cmd_copy_f32(work_cb_, sc.ple_conv_snap.bda + snap_off, sc.ple_conv_hist.bda, 9u * 8192u);
    }

    for (int32_t il = 0; il < cfg.n_layers; ++il) {
        if (weights_.layers[il].is_recurrent) {
            const int32_t g = weights_.layers[il].gdn_slot;
            vk_.cmd_gdn_tree_wy_commit(work_cb_, weights_.layers[il], sc, cfg,
                                       static_cast<uint32_t>(n_accept), opts_.use_bf16_deltanet_state);
            const uint64_t snap_off = (static_cast<uint64_t>(g) * cfg.max_verify_k + last_node)
                                    * 3ULL * 8192ULL * sizeof(float);
            vk_.cmd_copy_f32(work_cb_, sc.gdn_conv_snap.bda + snap_off,
                             sc.gdn_conv_state[g].bda, 3u * 8192u);
        } else if (has_completed_qsa_blk && weights_.layers[il].idx_q_proj.valid()) {
            // Mode 0 & Mode 1 auto-skip on ctrl->flags bit 1 (commit_pool_only); Mode 2 pools newly completed blocks!
            vk_.cmd_qsa_qkv_rope_and_index(work_cb_, weights_.layers[il], sc, cfg,
                                           static_cast<uint32_t>(start_pos), static_cast<uint32_t>(n_accept),
                                           /*use_ctrl_block=*/false, /*is_mtp_ctrl=*/false);
        }
    }

    if (last_node != 0) {
        const uint64_t src_off = static_cast<uint64_t>(last_node) * cfg.hc_dim() * sizeof(float);
        vk_.cmd_copy_f32(work_cb_, sc.mtp_h_in.bda + src_off, sc.mtp_h_in.bda, static_cast<uint32_t>(cfg.hc_dim()));
    }

    if (dflash2_.valid() && contiguous) {
        dflash2_.cmd_inject_context(work_cb_, static_cast<uint32_t>(start_pos), static_cast<uint32_t>(n_accept));
    }

    rt_.cmd_barrier_host_read(work_cb_);
    rt_.end_cmd(work_cb_);
    rt_.submit_and_wait(work_cb_);
    ctrl->flags = 0u;

    cur_pos_ = start_pos + n_accept;
    high_water_pos_ = std::max(high_water_pos_, cur_pos_);
    if (static_cast<int32_t>(active_kv_tokens_.size()) > start_pos) {
        active_kv_tokens_.resize(static_cast<size_t>(start_pos));
    }
    for (int32_t i = 0; i < n_accept; ++i) {
        active_kv_tokens_.push_back(tokens[accept_nodes[i]]);
    }
    return true;
}

bool Qwen4Runner::mtp_draft_step(int32_t token_id,
                                 int32_t mtp_pos,
                                 int32_t h_in_slot,
                                 int32_t h_out_slot,
                                 int32_t* out_top1,
                                 int32_t* out_top2,
                                 float* out_top1_prob,
                                 float* out_top2_prob) {
    if (!initialized_ || !weights_.has_mtp_layer) return false;
    const auto& cfg = weights_.cfg;
    auto& sc = scratch_;

    avx512::extract_embedding_row(weights_.tok_embd_type, weights_.tok_embd_host_ptr,
                                  token_id, cfg.d_model, static_cast<float*>(sc.emb_in.host_ptr));

    const bool use_shortlist = opts_.use_shortlist_lmhead && shortlist_.valid();
    const bool use_cpu_sl    = use_shortlist && opts_.use_cpu_shortlist;
    const bool need_probs    = (out_top2 != nullptr || out_top1_prob != nullptr || out_top2_prob != nullptr);
    const int32_t lm_mode    = use_cpu_sl ? 2 : (use_shortlist ? (need_probs ? 1 : 0) : (need_probs ? 4 : 3));

    auto record_mtp_cb = [&](VkCommandBuffer cb, bool one_time, bool use_ctrl) {
        rt_.begin_cmd(cb, one_time);
        rt_.cmd_barrier_transfer_to_compute(cb);

        // Ensure requested h_in_slot is at mtp_h_in[0] for cmd_mtp_eh_prep
        if (h_in_slot != 0) {
            const uint64_t src_off = static_cast<uint64_t>(h_in_slot) * cfg.hc_dim() * sizeof(float);
            vk_.cmd_copy_f32(cb, sc.mtp_h_in.bda + src_off, sc.mtp_h_in.bda, static_cast<uint32_t>(cfg.hc_dim()));
            rt_.cmd_barrier_compute(cb);
        }

        // 1. MTP input fusion: e_norm + h_norm[0..3] -> eh_proj -> mtp_res_hc [4, 2048] -> copy to res_hc
        vk_.cmd_mtp_eh_prep(cb, weights_.mtp_layer, sc, cfg, 1);
        rt_.cmd_barrier_compute(cb);
        vk_.cmd_copy_f32(cb, sc.mtp_res_hc.bda, sc.res_hc.bda, static_cast<uint32_t>(cfg.hc_dim()));
        rt_.cmd_barrier_compute(cb);

        // 2. Run blk.40 (QSA + MoE on dedicated qsa_slot=10 reading StepControlBlock::mtp_pos when use_ctrl==true)
        record_layer(cb, weights_.mtp_layer, static_cast<uint32_t>(mtp_pos), 1,
                     /*use_ctrl_block=*/use_ctrl, /*is_mtp=*/true, /*is_tree_verify=*/false);

        // 3. Save updated res_hc into h_out_slot for chained/branching MTP depth j+1
        {
            const uint64_t dst_off = static_cast<uint64_t>(h_out_slot) * cfg.hc_dim() * sizeof(float);
            vk_.cmd_copy_f32(cb, sc.res_hc.bda, sc.mtp_h_in.bda + dst_off, static_cast<uint32_t>(cfg.hc_dim()));
        }

        // 4. Collapse MTP res_hc via nextn_hc_head_{norm,down,up} -> sc.final_hidden[0]
        vk_.cmd_hc_mix(cb,
                       weights_.mtp_layer.nextn_hc_head_norm, TensorRef{},
                       weights_.mtp_layer.nextn_hc_head_down, TensorRef{},
                       weights_.mtp_layer.nextn_hc_head_up,
                       sc.res_hc.bda, sc.hc_xn.bda, sc.hc_lo_inj.bda, sc.hc_up.bda,
                       sc.q8_act_q.bda, sc.q8_act_ds.bda, sc.final_hidden.bda,
                       static_cast<uint32_t>(cfg.d_model),
                       static_cast<uint32_t>(cfg.hc_count),
                       static_cast<uint32_t>(cfg.hc_low_rank),
                       cfg.rms_eps, 1, /*has_inject=*/false);
        rt_.cmd_barrier_compute(cb);

        // 5. LM head scoring (GPU 16K Q4_K shortlist OR CPU L3 shortlist OR full Q6_K fallback)
        if (use_shortlist && !use_cpu_sl) {
            vk_.cmd_lm_head_shortlist(cb,
                                      shortlist_.weights_bda(),
                                      shortlist_.active_count(),
                                      sc.final_hidden.bda,
                                      sc.q8_act_q.bda,
                                      sc.q8_act_ds.bda,
                                      sc.shortlist_logits.bda,
                                      static_cast<uint32_t>(cfg.d_model));
            if (!need_probs) {
                rt_.cmd_barrier_compute(cb);
                vk_.cmd_argmax(cb, sc.shortlist_logits.bda, shortlist_.active_count(), 1,
                               sc.argmax_out.bda, sc.argmax_val.bda);
            }
        } else if (!use_shortlist) {
            if (!need_probs) {
                vk_.cmd_lm_head_and_argmax(cb, weights_.output, sc, cfg, 1);
            } else {
                vk_.cmd_lm_head_full(cb, weights_.output, sc, cfg, 1);
            }
        }

        rt_.cmd_barrier_host_read(cb);
        rt_.end_cmd(cb);
    };

    if (opts_.use_prerecorded_cb) {
        auto* ctrl = static_cast<StepControlBlock*>(sc.step_ctrl.host_ptr);
        fill_step_ctrl(ctrl, static_cast<uint32_t>(cur_pos_), static_cast<uint32_t>(mtp_pos), 1u, 0u);

        int32_t slot_i = 0;
        if (h_in_slot == 0 && h_out_slot == 0) slot_i = 0;
        else if (h_in_slot == 0 && h_out_slot == 1) slot_i = 1;
        else if (h_in_slot == 1 && h_out_slot == 2) slot_i = 2;
        else slot_i = 3;

        auto& slot = mtp_cb_cache_[slot_i];
        const bool uses_gpu_sl = (use_shortlist && !use_cpu_sl);
        const uint32_t cur_sl_count = uses_gpu_sl ? shortlist_.active_count() : 0u;
        if (!slot.valid || slot.h_in != h_in_slot || slot.h_out != h_out_slot ||
            slot.lm_mode != lm_mode || (uses_gpu_sl && slot.sl_count != cur_sl_count)) {
            record_mtp_cb(slot.cb, /*one_time=*/false, /*use_ctrl=*/true);
            slot.h_in     = h_in_slot;
            slot.h_out    = h_out_slot;
            slot.lm_mode  = lm_mode;
            slot.sl_count = cur_sl_count;
            slot.valid    = true;
        }
        rt_.submit_and_wait(slot.cb);
    } else {
        record_mtp_cb(work_cb_, /*one_time=*/true, /*use_ctrl=*/false);
        rt_.submit_and_wait(work_cb_);
    }
    high_water_pos_ = std::max(high_water_pos_, mtp_pos + 1);

    if (use_cpu_sl) {
        const uint32_t n_sl = shortlist_.active_count();
        int32_t s1 = 0;
        float v1 = 0.0f;
        // Copy 8 KB final_hidden out of WC GPU memory into L1-cached stack buffer ONCE before 12T AVX-512!
        alignas(64) float h_cached[4096];
        std::memcpy(h_cached, sc.final_hidden.host_ptr, static_cast<size_t>(cfg.d_model) * sizeof(float));
        avx512::shortlist_lmhead_q4_k(shortlist_.weights_host(),
                                      static_cast<int32_t>(n_sl),
                                      cfg.d_model,
                                      h_cached,
                                      cpu_shortlist_logits_.data(),
                                      &s1, &v1);
        if (out_top2 || out_top1_prob || out_top2_prob) {
            int32_t idx1 = 0, idx2 = 0;
            softmax_top2(cpu_shortlist_logits_.data(), static_cast<int32_t>(n_sl),
                         &idx1, &idx2, out_top1_prob, out_top2_prob);
            if (out_top1) *out_top1 = shortlist_.slot_to_token(idx1);
            if (out_top2) *out_top2 = shortlist_.slot_to_token(idx2);
        } else {
            if (out_top1) *out_top1 = shortlist_.slot_to_token(s1);
        }
    } else if (use_shortlist) {
        const uint32_t n_sl = shortlist_.active_count();
        if (out_top2 || out_top1_prob || out_top2_prob) {
            int32_t idx1 = 0, idx2 = 0;
            softmax_top2(static_cast<const float*>(sc.shortlist_logits.host_ptr),
                         static_cast<int32_t>(n_sl),
                         &idx1, &idx2, out_top1_prob, out_top2_prob);
            if (out_top1) *out_top1 = shortlist_.slot_to_token(idx1);
            if (out_top2) *out_top2 = shortlist_.slot_to_token(idx2);
        } else {
            const int32_t s1 = static_cast<int32_t>(*static_cast<const uint32_t*>(sc.argmax_out.host_ptr));
            if (out_top1) *out_top1 = shortlist_.slot_to_token(s1);
        }
    } else {
        if (out_top2 || out_top1_prob || out_top2_prob) {
            softmax_top2(static_cast<const float*>(sc.logits.host_ptr),
                         cfg.vocab_size, out_top1, out_top2, out_top1_prob, out_top2_prob);
        } else {
            if (out_top1) *out_top1 = static_cast<int32_t>(*static_cast<const uint32_t*>(sc.argmax_out.host_ptr));
        }
    }

    return true;
}

bool run_prefix_cache_selftest(std::string* report) {
    struct MockVramSlot { int32_t ckpt_idx = -1; };
    constexpr int32_t kVramSlots = 4;
    constexpr int32_t kTotalSlots = 32;

    std::array<PolicyCkptView, kTotalSlots> ckpts{};
    std::array<MockVramSlot, kVramSlots>    vram{};
    uint64_t lru = 0;
    size_t host_budget = 256ULL * 1024ULL * 1024ULL;
    size_t host_used   = 0;

    auto spill_vram = [&](int32_t vs) -> bool {
        const int32_t ci = vram[vs].ckpt_idx;
        if (ci < 0) return true;
        auto& c = ckpts[ci];
        if (c.host_bytes == 0) c.host_bytes = 64ULL * 1024ULL + c.tokens.size() * 512ULL;
        if (host_budget == 0 || c.host_bytes > host_budget) return false;
        while (host_used + c.host_bytes > host_budget) {
            const int32_t hv = select_host_victim_ckpt(ckpts, kTotalSlots, c.tokens, c.is_boundary, c.steer_tag);
            if (hv < 0) return false;
            host_used -= ckpts[hv].host_bytes;
            ckpts[hv] = {};
        }
        host_used += c.host_bytes;
        c.vram_slot = -1;
        vram[vs].ckpt_idx = -1;
        return true;
    };

    auto save = [&](const std::vector<int32_t>& toks, bool is_boundary, bool has_end_state,
                    uint8_t steer_tag = 0) -> bool {
        for (int32_t i = 0; i < kTotalSlots; ++i) {
            if (ckpts[i].valid && ckpts[i].steer_tag == steer_tag && ckpts[i].tokens == toks) {
                ckpts[i].lru_tick = ++lru;
                ckpts[i].is_boundary |= is_boundary;
                ckpts[i].has_end_state |= has_end_state;
                return true;
            }
        }
        uint32_t inh = 0;
        for (int32_t i = 0; i < kTotalSlots; ++i) {
            if (ckpts[i].valid && ckpts[i].steer_tag == steer_tag && is_strict_prefix(ckpts[i].tokens, toks)) {
                inh = std::max(inh, ckpts[i].hit_count);
            }
        }
        int32_t vs = -1;
        for (int32_t v = 0; v < kVramSlots; ++v) {
            if (vram[v].ckpt_idx < 0) { vs = v; break; }
        }
        if (vs < 0) {
            vs = select_vram_victim_slot(ckpts, vram, kVramSlots, toks, steer_tag);
            const int32_t vc = vram[vs].ckpt_idx;
            if (!spill_vram(vs)) {
                if (vc >= 0 && !is_boundary && ckpts[vc].is_boundary &&
                    ckpts[vc].steer_tag == steer_tag && is_strict_prefix(ckpts[vc].tokens, toks)) {
                    return false;
                }
                if (vc >= 0) ckpts[vc] = {};
                vram[vs].ckpt_idx = -1;
            }
        }
        int32_t ci = -1;
        for (int32_t i = 0; i < kTotalSlots; ++i) {
            if (!ckpts[i].valid) { ci = i; break; }
        }
        if (ci < 0) {
            ci = select_host_victim_ckpt(ckpts, kTotalSlots, toks, is_boundary, steer_tag);
            if (ci < 0) return false;
            host_used -= ckpts[ci].host_bytes;
            ckpts[ci] = {};
        }
        ckpts[ci].valid         = true;
        ckpts[ci].is_boundary   = is_boundary;
        ckpts[ci].has_end_state = has_end_state;
        ckpts[ci].steer_tag     = steer_tag;
        ckpts[ci].vram_slot     = vs;
        ckpts[ci].hit_count     = inh;
        ckpts[ci].lru_tick      = ++lru;
        ckpts[ci].tokens        = toks;
        vram[vs].ckpt_idx       = ci;
        return true;
    };

    auto restore = [&](const std::vector<int32_t>& prompt, bool* was_host_spilled = nullptr,
                       uint8_t steer_tag = 0) -> int32_t {
        int32_t best_ci = -1, best_len = 0;
        const int32_t np = static_cast<int32_t>(prompt.size());
        for (int32_t i = 0; i < kTotalSlots; ++i) {
            const auto& c = ckpts[i];
            if (!c.valid || c.steer_tag != steer_tag || c.tokens.empty()) continue;
            const int32_t L = static_cast<int32_t>(c.tokens.size());
            if (!(c.has_end_state ? (L <= np) : (L < np))) continue;
            if (L < best_len) continue;
            if (L == best_len && (best_ci >= 0 && (ckpts[best_ci].vram_slot >= 0 || c.vram_slot < 0))) continue;
            if (std::memcmp(c.tokens.data(), prompt.data(), static_cast<size_t>(L) * sizeof(int32_t)) != 0) continue;
            best_ci = i; best_len = L;
        }
        if (best_ci < 0) return 0;
        if (was_host_spilled) *was_host_spilled = (ckpts[best_ci].vram_slot < 0);
        if (ckpts[best_ci].vram_slot < 0) {
            int32_t vs = -1;
            for (int32_t v = 0; v < kVramSlots; ++v) {
                if (vram[v].ckpt_idx < 0) { vs = v; break; }
            }
            if (vs < 0) {
                vs = select_vram_victim_slot(ckpts, vram, kVramSlots, prompt, steer_tag);
                if (!spill_vram(vs)) {
                    const int32_t vc = vram[vs].ckpt_idx;
                    if (vc >= 0) ckpts[vc] = {};
                    vram[vs].ckpt_idx = -1;
                }
            }
            host_used -= ckpts[best_ci].host_bytes;
            ckpts[best_ci].host_bytes = 0;
            ckpts[best_ci].vram_slot  = vs;
            vram[vs].ckpt_idx         = best_ci;
        }
        ckpts[best_ci].hit_count += 1;
        ckpts[best_ci].lru_tick   = ++lru;
        return best_len;
    };

    auto make_seq = [](int32_t seed, int32_t len) {
        std::vector<int32_t> v(static_cast<size_t>(len));
        for (int32_t i = 0; i < len; ++i) v[i] = seed * 100000 + i;
        return v;
    };

    // 1. Fill all 4 VRAM slots with prior sessions (code, prose, 4K cold, d1 multi-turn)
    save(make_seq(1, 258), false, false);
    save(make_seq(2, 312), false, false);
    save(make_seq(3, 4033), true, true);
    auto d1_p = make_seq(4, 82);
    save(d1_p, true, true);
    restore(make_seq(4, 288)); // d1 gets hit_count=1

    // 2. Run (d2) Turn 1: L_prompt=1000 (pre-<think>) then L_turn_end=1250 (<think>...</think> + answer)
    auto d2_prompt = make_seq(5, 1000);
    save(d2_prompt, true, true);
    auto d2_turn_end = d2_prompt;
    for (int i = 0; i < 250; ++i) d2_turn_end.push_back(900000 + i);
    save(d2_turn_end, false, false);

    // 3. Run 6 more unrelated prompts (forces Host-RAM spillover beyond 4 VRAM slots!)
    for (int s = 10; s < 16; ++s) {
        save(make_seq(s, 300 + s * 10), true, true);
    }

    // 4. Turn 2 of (d2) arrives with <think>...</think> stripped + 60 new answer/user tokens (1060 total)
    auto d2_turn2 = d2_prompt;
    for (int i = 0; i < 60; ++i) d2_turn2.push_back(700000 + i); // diverges right after L_prompt=1000!
    bool spilled = false;
    const int32_t hit_len = restore(d2_turn2, &spilled);
    const double hit_pct = 100.0 * static_cast<double>(hit_len) / static_cast<double>(d2_turn2.size());

    // 5. Exact-length replay (L == n_prompt)
    const int32_t exact_hit = restore(d2_prompt);

    // 6. Test VRAM-only mode (host_budget=0): L_turn_end MUST NOT evict same-lineage L_prompt!
    std::fill(ckpts.begin(), ckpts.end(), PolicyCkptView{});
    std::fill(vram.begin(), vram.end(), MockVramSlot{});
    host_budget = 0;
    host_used   = 0;
    for (int s = 20; s < 23; ++s) save(make_seq(s, 200 + s), true, true);
    auto sess_p = make_seq(30, 500);
    save(sess_p, true, true);
    auto sess_end = sess_p;
    for (int i = 0; i < 120; ++i) sess_end.push_back(800000 + i);
    save(sess_end, false, false);
    auto sess_t2 = sess_p;
    for (int i = 0; i < 40; ++i) sess_t2.push_back(750000 + i);
    const int32_t no_spill_hit = restore(sess_t2);

    // 7. Toggling steer_tag (0 <-> 1) retains BOTH unsteered ("off") and steered ("low") lineages without wiping!
    std::fill(ckpts.begin(), ckpts.end(), PolicyCkptView{});
    std::fill(vram.begin(), vram.end(), MockVramSlot{});
    host_budget = 256ULL * 1024ULL * 1024ULL;
    host_used   = 0;

    auto shared_sys = make_seq(40, 400);
    auto off_p = shared_sys;
    off_p.push_back(990001); // </think>
    auto off_end = off_p;
    for (int i = 0; i < 120; ++i) off_end.push_back(910000 + i);

    auto low_p = shared_sys;
    auto low_end = low_p;
    for (int i = 0; i < 150; ++i) low_end.push_back(920000 + i);

    // Save same shared prefix under BOTH steer_tag=0 (unsteered) and steer_tag=1 (steered)
    save(shared_sys, true, true, 0);
    save(off_p, true, true, 0);
    save(off_end, false, false, 0);

    save(low_p, true, true, 1);
    save(low_end, false, false, 1);

    // Force spillover across both tags
    for (int s = 50; s < 56; ++s) {
        save(make_seq(s, 250 + s), true, true, static_cast<uint8_t>(s & 1));
    }

    auto off_t2 = off_p;
    for (int i = 0; i < 40; ++i) off_t2.push_back(710000 + i);
    auto low_t2 = low_p;
    for (int i = 0; i < 40; ++i) low_t2.push_back(720000 + i);

    const int32_t steer_off_hit   = restore(off_t2, nullptr, 0);
    const int32_t steer_low_hit   = restore(low_t2, nullptr, 1);
    const int32_t steer_exact_0   = restore(shared_sys, nullptr, 0);
    const int32_t steer_exact_1   = restore(shared_sys, nullptr, 1);
    const int32_t steer_cross_off = restore(low_t2, nullptr, 0); // matches shared_sys (400, steer_tag=0), NOT low_end (steer_tag=1)

    const bool ok = (hit_len == 1000) && (hit_pct > 90.0) && spilled &&
                    (exact_hit == 1000) && (no_spill_hit == 500) &&
                    (steer_off_hit == 401) && (steer_low_hit == 400) &&
                    (steer_exact_0 == 400) && (steer_exact_1 == 400) &&
                    (steer_cross_off == 400);
    if (report) {
        std::ostringstream oss;
        oss << "turn2_stripped_hit=" << hit_len << "/" << d2_turn2.size()
            << " (" << hit_pct << "%, from_host_spill=" << (spilled ? "yes" : "no") << ")"
            << ", exact_len_hit=" << exact_hit << "/" << d2_prompt.size()
            << ", vram_only_lineage_hit=" << no_spill_hit << "/" << sess_t2.size()
            << ", steer_toggle_off=" << steer_off_hit << "/" << off_t2.size()
            << ", steer_toggle_low=" << steer_low_hit << "/" << low_t2.size();
        *report = oss.str();
    }
    return ok;
}

bool Qwen4Runner::dump_probe_hidden(const std::string& out_path) const {
    if (!probe_hidden_buf_.host_ptr) return false;
    FILE* f = std::fopen(out_path.c_str(), "wb");
    if (!f) return false;
    const size_t n_floats = static_cast<size_t>(weights_.cfg.n_layers) * static_cast<size_t>(weights_.cfg.d_model);
    const size_t written = std::fwrite(probe_hidden_buf_.host_ptr, sizeof(float), n_floats, f);
    std::fclose(f);
    return written == n_floats;
}

void Qwen4Runner::set_steering_clamp(float clamp_frac) {
    if (!steer_enabled_ || !steer_buf_.host_ptr) return;
    const int32_t D = weights_.cfg.d_model;
    float* base = static_cast<float*>(steer_buf_.host_ptr);
    for (int slot = 0; slot < kMaxSteerLayers * 2; ++slot) {
        if (steer_slot_active_[slot]) {
            base[static_cast<size_t>(slot) * kSteerSlotFloats + static_cast<size_t>(D) + 3u] = clamp_frac;
        }
    }
    clear_prefix_cache();
}

void Qwen4Runner::set_steering_paused(bool paused) {
    if (!steer_enabled_ || !steer_buf_.host_ptr) return;
    const int32_t D = weights_.cfg.d_model;
    float* base = static_cast<float*>(steer_buf_.host_ptr);
    for (int slot = 0; slot < kMaxSteerLayers * 2; ++slot) {
        if (steer_slot_active_[slot]) {
            base[static_cast<size_t>(slot) * kSteerSlotFloats + static_cast<size_t>(D) + 2u] = paused ? 0.0f : 1.0f;
        }
    }
}

void Qwen4Runner::clear_steering() {
    steer_enabled_ = false;
    std::memset(steer_slot_active_, 0, sizeof(steer_slot_active_));
    if (steer_buf_.host_ptr) {
        std::memset(steer_buf_.host_ptr, 0, static_cast<size_t>(kMaxSteerLayers * 2) * kSteerSlotBytes);
    }
    clear_prefix_cache();
    if (opts_.use_prerecorded_cb) {
        record_prerecorded_single_cb();
    }
}

int Qwen4Runner::load_steering_file(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f || !steer_buf_.host_ptr) {
        if (f) std::fclose(f);
        return -1;
    }
    std::memset(steer_slot_active_, 0, sizeof(steer_slot_active_));
    std::memset(steer_buf_.host_ptr, 0, static_cast<size_t>(kMaxSteerLayers * 2) * kSteerSlotBytes);

    struct EntryHdr { int32_t layer; int32_t target; float alpha; float beta; };
    const int32_t D = weights_.cfg.d_model;
    std::vector<float> vec(static_cast<size_t>(D));
    int count = 0;
    EntryHdr hdr{};
    while (std::fread(&hdr, sizeof(hdr), 1, f) == 1) {
        if (std::fread(vec.data(), sizeof(float), static_cast<size_t>(D), f) != static_cast<size_t>(D)) break;
        if (hdr.layer < 0 || hdr.layer >= kMaxSteerLayers || hdr.layer >= weights_.cfg.n_layers) continue;
        auto write_slot = [&](int slot) {
            float* dst = static_cast<float*>(steer_buf_.host_ptr) + static_cast<size_t>(slot) * kSteerSlotFloats;
            std::memcpy(dst, vec.data(), static_cast<size_t>(D) * sizeof(float));
            dst[D]     = hdr.alpha;
            dst[D + 1] = hdr.beta;
            dst[D + 2] = 1.0f;
            steer_slot_active_[slot] = true;
            ++count;
        };
        if (hdr.target == 0 || hdr.target == 2) write_slot(hdr.layer * 2);
        if (hdr.target == 1 || hdr.target == 2) write_slot(hdr.layer * 2 + 1);
    }
    std::fclose(f);
    steer_enabled_ = (count > 0);
    clear_prefix_cache();
    if (opts_.use_prerecorded_cb) {
        record_prerecorded_single_cb();
    }
    std::fprintf(stderr, "[strix-steer] loaded %d active steering slot(s) from %s\n", count, path.c_str());
    return count;
}

} // namespace strix
