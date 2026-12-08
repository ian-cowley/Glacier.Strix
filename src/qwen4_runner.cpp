#include "engine_internal.h"

#ifndef STRIX_DEFAULT_SHADER_DIR
#define STRIX_DEFAULT_SHADER_DIR "build/shaders"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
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

    const int32_t n_gdn = weights_.n_gdn_layers;
    ple_conv_backup_.resize(9ULL * 8192ULL, 0.0f);
    gdn_conv_backup_.resize(static_cast<size_t>(n_gdn) * 3ULL * 8192ULL, 0.0f);
    qsa_k_tmp_.resize(static_cast<size_t>(weights_.cfg.max_verify_k) * weights_.cfg.qsa_kv_stride_bytes());
    qsa_v_tmp_.resize(qsa_k_tmp_.size());
    qsa_idx_tmp_.resize(static_cast<size_t>(weights_.cfg.max_verify_k) * weights_.cfg.idx_head_dim);
    cpu_shortlist_logits_.resize(16384);

    // Initialize GPU-resident Multi-Slot Prefix State Cache (GDN+PLE pool upfront + lazy per-slot QSA+MTP KV backup!)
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

        // Memory-aware slot count: allow 4 slots when per-slot QSA backup <= 2 GiB (e.g. 128K INT8 or 64K FP16),
        // 3 slots up to 4 GiB/slot (e.g. 128K FP16 or 256K INT8), and 2 slots above 4 GiB/slot (e.g. 256K FP16).
        if (rt_.caps().device_local_bytes >= (48ULL << 30) || prefix_qsa_bytes_ <= (2ULL << 30)) {
            prefix_max_slots_ = kMaxPrefixCheckpoints;
        } else if (prefix_qsa_bytes_ <= (4ULL << 30)) {
            prefix_max_slots_ = 3;
        } else {
            prefix_max_slots_ = 2;
        }

        if (prefix_slot_bytes_ > 0) {
            prefix_state_pool_ = rt_.alloc_buffer(prefix_slot_bytes_ * static_cast<size_t>(prefix_max_slots_), /*host_cached=*/false);
            if (prefix_state_pool_.valid()) {
                for (int32_t s = 0; s < kMaxPrefixCheckpoints; ++s) {
                    prefix_ckpts_[s] = {};
                    if (s < prefix_max_slots_) {
                        prefix_ckpts_[s].gpu_base_bda = prefix_state_pool_.bda + static_cast<uint64_t>(s) * prefix_slot_bytes_;
                    }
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

    if (opts_.use_prerecorded_cb) {
        record_prerecorded_single_cb();
    }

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
    for (auto& c : prefix_ckpts_) {
        if (c.qsa_buf.valid()) {
            rt_.free_buffer(c.qsa_buf);
        }
        if (c.dflash2_kv_buf.valid()) {
            rt_.free_buffer(c.dflash2_kv_buf);
        }
    }
    if (prefix_state_pool_.valid()) {
        rt_.free_buffer(prefix_state_pool_);
    }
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
    cur_pos_        = 0;
    mtp_kv_pos_     = 0;
    high_water_pos_ = 0;
    active_kv_tokens_.clear();
}

void Qwen4Runner::clear_prefix_cache() {
    for (auto& c : prefix_ckpts_) {
        c.valid     = false;
        c.hit_count = 0;
        c.lru_tick  = 0;
        c.tokens.clear();
    }
}

size_t Qwen4Runner::prefix_cache_allocated_bytes() const {
    size_t total = prefix_state_pool_.valid() ? prefix_state_pool_.size : 0;
    for (const auto& c : prefix_ckpts_) {
        if (c.qsa_buf.valid()) total += c.qsa_buf.size;
        if (c.dflash2_kv_buf.valid()) total += c.dflash2_kv_buf.size;
    }
    return total;
}

void Qwen4Runner::save_prefix_checkpoint() {
    if (!initialized_ || !prefix_state_pool_.valid() || cur_pos_ <= 0) return;
    if (static_cast<int32_t>(active_kv_tokens_.size()) != cur_pos_) return;

    const int32_t n_slots = std::min(prefix_max_slots_, kMaxPrefixCheckpoints);
    if (n_slots <= 0) return;

    // 1. If an identical checkpoint already exists, refresh LRU tick (0 ms!)
    for (int32_t s = 0; s < n_slots; ++s) {
        auto& c = prefix_ckpts_[s];
        if (c.valid && static_cast<int32_t>(c.tokens.size()) == cur_pos_ &&
            std::memcmp(c.tokens.data(), active_kv_tokens_.data(),
                        static_cast<size_t>(cur_pos_) * sizeof(int32_t)) == 0) {
            c.lru_tick = ++prefix_lru_tick_;
            return;
        }
    }

    // Check which existing slots are strict prefixes of active_kv_tokens_ (same conversation!)
    int32_t same_sess_count    = 0;
    int32_t same_sess_shortest = -1;
    uint32_t inherited_hits    = 0;
    for (int32_t s = 0; s < n_slots; ++s) {
        const auto& c = prefix_ckpts_[s];
        if (!c.valid || c.tokens.empty()) continue;
        if (c.tokens.size() < active_kv_tokens_.size() &&
            std::memcmp(c.tokens.data(), active_kv_tokens_.data(),
                        c.tokens.size() * sizeof(int32_t)) == 0) {
            ++same_sess_count;
            if (c.hit_count > inherited_hits) inherited_hits = c.hit_count;
            if (same_sess_shortest < 0 || c.tokens.size() < prefix_ckpts_[same_sess_shortest].tokens.size()) {
                same_sess_shortest = s;
            }
        }
    }

    // 2. Pick target slot with same-session cap (<=3 slots/session when >=3 slots available so
    //    L_prev_msg + L_prompt + L_turn_end coexist) + longest/multi-turn protection!
    const int32_t same_sess_cap = (n_slots >= 3) ? 3 : 2;
    int32_t slot_idx = -1;
    if (same_sess_count >= same_sess_cap && same_sess_shortest >= 0) {
        // Supersede older shorter checkpoint of the SAME active session
        slot_idx = same_sess_shortest;
    }
    if (slot_idx < 0) {
        for (int32_t s = 0; s < n_slots; ++s) {
            if (!prefix_ckpts_[s].valid) { slot_idx = s; break; }
        }
    }
    if (slot_idx < 0) {
        // All slots occupied: protect the longest valid session AND multi-turn slots (hit_count > 0) over 1-shot side-requests!
        int32_t longest_idx = 0;
        for (int32_t s = 1; s < n_slots; ++s) {
            if (prefix_ckpts_[s].tokens.size() > prefix_ckpts_[longest_idx].tokens.size()) {
                longest_idx = s;
            }
        }
        auto evict_rank = [&](int32_t s) -> std::tuple<int, int, uint64_t> {
            const auto& c = prefix_ckpts_[s];
            const int is_longest = (s == longest_idx) ? 1 : 0;
            const int is_multi   = (c.hit_count > 0) ? 1 : 0;
            return {is_longest, is_multi, c.lru_tick};
        };
        slot_idx = 0;
        for (int32_t s = 1; s < n_slots; ++s) {
            if (evict_rank(s) < evict_rank(slot_idx)) slot_idx = s;
        }
    }

    auto& dst = prefix_ckpts_[slot_idx];
    // Lazily allocate this slot's independent GPU QSA + MTP KV & Indexer backup buffer on first use
    if (!dst.qsa_buf.valid() && prefix_qsa_bytes_ > 0) {
        dst.qsa_buf = rt_.alloc_buffer(prefix_qsa_bytes_, /*host_cached=*/false);
    }
    if (dflash2_.valid() && !dst.dflash2_kv_buf.valid() && dflash2_.kv_backup_bytes() > 0) {
        dst.dflash2_kv_buf = rt_.alloc_buffer(dflash2_.kv_backup_bytes(), /*host_cached=*/false);
    }

    auto& sc  = scratch_;
    const auto& cfg = weights_.cfg;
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

    if (dst.qsa_buf.valid()) {
        for (size_t q = 0; q < n_qsa_total; ++q) {
            VkBufferCopy rk{sc.k_cache[q].offset, qsa_k_off_[q], kv_bytes};
            vkCmdCopyBuffer(work_cb_, sc.k_cache[q].buffer, dst.qsa_buf.buffer, 1, &rk);
            VkBufferCopy rv{sc.v_cache[q].offset, qsa_v_off_[q], kv_bytes};
            vkCmdCopyBuffer(work_cb_, sc.v_cache[q].buffer, dst.qsa_buf.buffer, 1, &rv);
            VkBufferCopy rr{sc.idx_k_raw_cache[q].offset, qsa_raw_off_[q], raw_bytes};
            vkCmdCopyBuffer(work_cb_, sc.idx_k_raw_cache[q].buffer, dst.qsa_buf.buffer, 1, &rr);
            if (pool_bytes > 0) {
                VkBufferCopy rp{sc.idx_k_pool_cache[q].offset, qsa_pool_off_[q], pool_bytes};
                vkCmdCopyBuffer(work_cb_, sc.idx_k_pool_cache[q].buffer, dst.qsa_buf.buffer, 1, &rp);
            }
        }
    }

    uint64_t off = 0;
    if (ple_conv_floats_ > 0 && sc.ple_conv_hist.valid()) {
        vk_.cmd_copy_f32(work_cb_, sc.ple_conv_hist.bda, dst.gpu_base_bda + off, ple_conv_floats_);
        off += align256(static_cast<size_t>(ple_conv_floats_) * sizeof(float));
    }
    const size_t gconv_stride = align256(static_cast<size_t>(gdn_conv_floats_) * sizeof(float));
    for (int32_t g = 0; g < n_gdn; ++g) {
        vk_.cmd_copy_f32(work_cb_, sc.gdn_conv_state[g].bda, dst.gpu_base_bda + off, gdn_conv_floats_);
        off += gconv_stride;
    }
    const size_t grec_stride = align256(static_cast<size_t>(gdn_rec_floats_) * sizeof(float));
    for (int32_t g = 0; g < n_gdn; ++g) {
        vk_.cmd_copy_f32(work_cb_, sc.gdn_rec_state[g].bda, dst.gpu_base_bda + off, gdn_rec_floats_);
        off += grec_stride;
    }
    if (dflash2_.valid() && dst.dflash2_kv_buf.valid()) {
        dflash2_.cmd_backup_kv(work_cb_, dst.dflash2_kv_buf.bda);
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

    const bool replacing_same_session = (same_sess_count >= same_sess_cap && slot_idx == same_sess_shortest);
    dst.tokens          = active_kv_tokens_;
    dst.ple_prev_window = ple_.save_prev_window();
    dst.mtp_kv_pos      = mtp_kv_pos_;
    dst.hit_count       = replacing_same_session ? std::max(dst.hit_count, inherited_hits) : inherited_hits;
    dst.lru_tick        = ++prefix_lru_tick_;
    dst.valid           = true;
}

int32_t Qwen4Runner::try_restore_prefix(const int32_t* prompt_tokens, int32_t n_prompt) {
    if (!initialized_ || !prefix_state_pool_.valid() || !prompt_tokens || n_prompt <= 1) return 0;

    const int32_t n_slots = std::min(prefix_max_slots_, kMaxPrefixCheckpoints);
    int32_t best_idx = -1;
    int32_t best_len = 0;
    bool    best_live_kv_intact = false;

    for (int32_t s = 0; s < n_slots; ++s) {
        const auto& c = prefix_ckpts_[s];
        if (!c.valid || c.tokens.empty()) continue;
        const int32_t L = static_cast<int32_t>(c.tokens.size());
        // Require L < n_prompt so at least 1 suffix token runs through prefill (fresh logits + argmax + mtp_h_in!)
        if (L >= n_prompt || L <= best_len) continue;
        if (std::memcmp(c.tokens.data(), prompt_tokens,
                        static_cast<size_t>(L) * sizeof(int32_t)) != 0) continue;

        const bool live_ok = (L <= static_cast<int32_t>(active_kv_tokens_.size()) &&
                              std::memcmp(c.tokens.data(), active_kv_tokens_.data(),
                                          static_cast<size_t>(L) * sizeof(int32_t)) == 0);
        // If live QSA KV was overwritten by another session, we need this slot's GPU qsa_buf backup!
        if (!live_ok && !c.qsa_buf.valid()) continue;

        best_idx            = s;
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

    // Cross-session restore: GPU-copy [0..L-1] QSA + MTP KV & Indexer back from slot.qsa_buf (zero CPU WC reads!)
    if (!best_live_kv_intact) {
        for (size_t q = 0; q < n_qsa_total; ++q) {
            VkBufferCopy rk{qsa_k_off_[q], sc.k_cache[q].offset, kv_bytes};
            vkCmdCopyBuffer(work_cb_, src.qsa_buf.buffer, sc.k_cache[q].buffer, 1, &rk);
            VkBufferCopy rv{qsa_v_off_[q], sc.v_cache[q].offset, kv_bytes};
            vkCmdCopyBuffer(work_cb_, src.qsa_buf.buffer, sc.v_cache[q].buffer, 1, &rv);
            VkBufferCopy rr{qsa_raw_off_[q], sc.idx_k_raw_cache[q].offset, raw_bytes};
            vkCmdCopyBuffer(work_cb_, src.qsa_buf.buffer, sc.idx_k_raw_cache[q].buffer, 1, &rr);
            if (pool_bytes > 0) {
                VkBufferCopy rp{qsa_pool_off_[q], sc.idx_k_pool_cache[q].offset, pool_bytes};
                vkCmdCopyBuffer(work_cb_, src.qsa_buf.buffer, sc.idx_k_pool_cache[q].buffer, 1, &rp);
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
        vk_.cmd_copy_f32(work_cb_, src.gpu_base_bda + off, sc.ple_conv_hist.bda, ple_conv_floats_);
        off += align256(static_cast<size_t>(ple_conv_floats_) * sizeof(float));
    }
    const size_t gconv_stride = align256(static_cast<size_t>(gdn_conv_floats_) * sizeof(float));
    for (int32_t g = 0; g < n_gdn; ++g) {
        vk_.cmd_copy_f32(work_cb_, src.gpu_base_bda + off, sc.gdn_conv_state[g].bda, gdn_conv_floats_);
        off += gconv_stride;
    }
    const size_t grec_stride = align256(static_cast<size_t>(gdn_rec_floats_) * sizeof(float));
    for (int32_t g = 0; g < n_gdn; ++g) {
        vk_.cmd_copy_f32(work_cb_, src.gpu_base_bda + off, sc.gdn_rec_state[g].bda, gdn_rec_floats_);
        off += grec_stride;
    }
    // Always restore DFlash2 sliding-window KV ring (~20 MB, 0.18 ms) since ring slots wrap every 2048 tokens!
    if (dflash2_.valid() && src.dflash2_kv_buf.valid()) {
        dflash2_.cmd_restore_kv(work_cb_, src.dflash2_kv_buf.bda);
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
        std::printf("[strix-cache] Cross-session GPU restore: slot=%d len=%d (%.1f MiB) in %.2f ms\n",
                    best_idx, best_len, copied_mb, restore_ms);
        std::fflush(stdout);
    }

    cur_pos_        = best_len;
    mtp_kv_pos_     = src.mtp_kv_pos;
    high_water_pos_ = std::max(high_water_pos_, best_len);
    src.hit_count  += 1;
    src.lru_tick    = ++prefix_lru_tick_;
    return best_len;
}

void Qwen4Runner::record_layer(VkCommandBuffer cb,
                               const Qwen4LayerWeights& lw,
                               uint32_t start_pos,
                               uint32_t batch,
                               bool use_ctrl_block,
                               bool is_mtp,
                               bool is_tree_verify) {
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

    // 4. Post-Attention Hyper-Connections combine
    vk_.cmd_hc_combine(cb, sc.res_hc.bda, sc.proj_out.bda, sc.hc_lo_inj.bda,
                       static_cast<uint32_t>(cfg.hc_low_rank),
                       static_cast<uint32_t>(cfg.hc_low_rank + cfg.hc_count),
                       static_cast<uint32_t>(cfg.d_model),
                       static_cast<uint32_t>(cfg.hc_count),
                       batch);
    rt_.cmd_barrier_compute(cb);

    // 5. Pre-FFN Hyper-Connections mix
    vk_.cmd_hc_mix(cb,
                   lw.hc_ffn_norm,
                   lw.hc_ffn_down_inject,
                   lw.hc_ffn_down,
                   lw.hc_ffn_inject,
                   lw.hc_ffn_up,
                   sc.res_hc.bda, sc.hc_xn.bda, sc.hc_lo_inj.bda, sc.hc_up.bda,
                   sc.q8_act_q.bda, sc.q8_act_ds.bda, sc.mixed.bda,
                   static_cast<uint32_t>(cfg.d_model),
                   static_cast<uint32_t>(cfg.hc_count),
                   static_cast<uint32_t>(cfg.hc_low_rank),
                   cfg.rms_eps, batch, /*has_inject=*/true);
    rt_.cmd_barrier_compute(cb);

    if (hadamard_moe_in_ && !is_mtp) {
        vk_.cmd_fwht(cb, sc.mixed.bda, static_cast<uint32_t>(cfg.d_model), batch * static_cast<uint32_t>(cfg.d_model));
        rt_.cmd_barrier_compute(cb);
    }

    // 6. MoE FFN (256 experts Top-8 + 1 gated shared expert)
    vk_.cmd_moe_router(cb, lw, sc, cfg, batch,
                       opts_.adaptive_k_threshold,
                       opts_.adaptive_k_min,
                       is_tree_verify ? opts_.moe_spec_budget : 0);
    rt_.cmd_barrier_compute(cb);
    vk_.cmd_moe_ffn(cb, lw, sc, cfg, batch);
    rt_.cmd_barrier_compute(cb);

    // 7. Post-FFN Hyper-Connections combine
    vk_.cmd_hc_combine(cb, sc.res_hc.bda, sc.proj_out.bda, sc.hc_lo_inj.bda,
                       static_cast<uint32_t>(cfg.hc_low_rank),
                       static_cast<uint32_t>(cfg.hc_low_rank + cfg.hc_count),
                       static_cast<uint32_t>(cfg.d_model),
                       static_cast<uint32_t>(cfg.hc_count),
                       batch);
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
            vk_.cmd_lm_head_full(cb, weights_.output, sc, cfg, 1);
            rt_.cmd_barrier_compute(cb);
            vk_.cmd_argmax(cb, sc.logits.bda, static_cast<uint32_t>(cfg.vocab_size), 1,
                           sc.argmax_out.bda, sc.argmax_val.bda);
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
        vk_.cmd_lm_head_full(cb, weights_.output, sc, cfg, k_nodes);
        rt_.cmd_barrier_compute(cb);
        vk_.cmd_argmax(cb, sc.logits.bda, static_cast<uint32_t>(cfg.vocab_size), k_nodes,
                       sc.argmax_out.bda, sc.argmax_val.bda);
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

    // Dynamically register prompt tokens in the 16K MTP shortlist so prompt-specific identifiers draft accurately!
    if (shortlist_.valid()) {
        shortlist_.ensure_tokens(tokens, n_tokens, weights_.output);
    }

    int32_t offset = 0;
    while (offset < n_tokens) {
        const int32_t chunk = std::min<int32_t>(cfg.max_batch, n_tokens - offset);
        const bool is_last_chunk = (offset + chunk == n_tokens);
        const uint32_t chunk_pos = static_cast<uint32_t>(start_pos + offset);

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

        // Record & submit prefill chunk; split large chunks (>=512) across 10-layer CBs so no single
        // GPU submission ever exceeds Linux amdgpu's ~2s compute TDR timeout (even at 128K-256K ctx!).
        const int32_t layers_per_cb = (chunk >= 512) ? 10 : cfg.n_layers;
        rt_.begin_cmd(work_cb_, true);
        rt_.cmd_barrier_transfer_to_compute(work_cb_);

        vk_.cmd_hc_broadcast(work_cb_, sc.emb_in.bda, sc.res_hc.bda,
                             static_cast<uint32_t>(cfg.d_model),
                             static_cast<uint32_t>(cfg.hc_count),
                             static_cast<uint32_t>(chunk));
        rt_.cmd_barrier_compute(work_cb_);

        for (int32_t il = 0; il < cfg.n_layers; ++il) {
            record_layer(work_cb_, weights_.layers[il], chunk_pos, static_cast<uint32_t>(chunk),
                         /*use_ctrl_block=*/false, /*is_mtp=*/false, /*is_tree_verify=*/false);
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

            vk_.cmd_lm_head_full(work_cb_, weights_.output, sc, cfg, 1);
            rt_.cmd_barrier_compute(work_cb_);
            vk_.cmd_argmax(work_cb_, sc.logits.bda, static_cast<uint32_t>(cfg.vocab_size), 1,
                           sc.argmax_out.bda, sc.argmax_val.bda);
        }

        rt_.cmd_barrier_host_read(work_cb_);
        rt_.end_cmd(work_cb_);
        rt_.submit_and_wait(work_cb_);

        offset += chunk;
    }

    cur_pos_ = start_pos + n_tokens;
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
            vk_.cmd_lm_head_full(work_cb_, weights_.output, sc, cfg, 1);
            rt_.cmd_barrier_compute(work_cb_);
            vk_.cmd_argmax(work_cb_, sc.logits.bda, static_cast<uint32_t>(cfg.vocab_size), 1,
                           sc.argmax_out.bda, sc.argmax_val.bda);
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
        vk_.cmd_lm_head_full(work_cb_, weights_.output, sc, cfg, static_cast<uint32_t>(n_nodes));
        rt_.cmd_barrier_compute(work_cb_);
        vk_.cmd_argmax(work_cb_, sc.logits.bda, static_cast<uint32_t>(cfg.vocab_size),
                       static_cast<uint32_t>(n_nodes), sc.argmax_out.bda, sc.argmax_val.bda);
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
    if (!contiguous) {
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
    //    - Pool any newly completed 4-token Lightning Indexer blocks into idx_k_pool_cache via ctrl->flags = 2u
    //    - Copy last accepted node's tapped res_hc into sc.mtp_h_in[0]
    auto* ctrl = static_cast<StepControlBlock*>(sc.step_ctrl.host_ptr);
    ctrl->flags = has_completed_qsa_blk ? 2u : 0u;

    rt_.begin_cmd(work_cb_, true);
    rt_.cmd_barrier_transfer_to_compute(work_cb_);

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

    rt_.begin_cmd(work_cb_, true);
    rt_.cmd_barrier_transfer_to_compute(work_cb_);

    // Ensure requested h_in_slot is at mtp_h_in[0] for cmd_mtp_eh_prep
    if (h_in_slot != 0) {
        const uint64_t src_off = static_cast<uint64_t>(h_in_slot) * cfg.hc_dim() * sizeof(float);
        vk_.cmd_copy_f32(work_cb_, sc.mtp_h_in.bda + src_off, sc.mtp_h_in.bda, static_cast<uint32_t>(cfg.hc_dim()));
        rt_.cmd_barrier_compute(work_cb_);
    }

    // 1. MTP input fusion: e_norm + h_norm[0..3] -> eh_proj -> mtp_res_hc [4, 2048] -> copy to res_hc
    vk_.cmd_mtp_eh_prep(work_cb_, weights_.mtp_layer, sc, cfg, 1);
    rt_.cmd_barrier_compute(work_cb_);
    vk_.cmd_copy_f32(work_cb_, sc.mtp_res_hc.bda, sc.res_hc.bda, static_cast<uint32_t>(cfg.hc_dim()));
    rt_.cmd_barrier_compute(work_cb_);

    // 2. Run blk.40 (QSA + MoE on dedicated qsa_slot=10 at mtp_pos)
    record_layer(work_cb_, weights_.mtp_layer, static_cast<uint32_t>(mtp_pos), 1,
                 /*use_ctrl_block=*/false, /*is_mtp=*/true, /*is_tree_verify=*/false);

    // 3. Save updated res_hc into h_out_slot for chained/branching MTP depth j+1
    {
        const uint64_t dst_off = static_cast<uint64_t>(h_out_slot) * cfg.hc_dim() * sizeof(float);
        vk_.cmd_copy_f32(work_cb_, sc.res_hc.bda, sc.mtp_h_in.bda + dst_off, static_cast<uint32_t>(cfg.hc_dim()));
    }

    // 4. Collapse MTP res_hc via nextn_hc_head_{norm,down,up} -> sc.final_hidden[0]
    vk_.cmd_hc_mix(work_cb_,
                   weights_.mtp_layer.nextn_hc_head_norm, TensorRef{},
                   weights_.mtp_layer.nextn_hc_head_down, TensorRef{},
                   weights_.mtp_layer.nextn_hc_head_up,
                   sc.res_hc.bda, sc.hc_xn.bda, sc.hc_lo_inj.bda, sc.hc_up.bda,
                   sc.q8_act_q.bda, sc.q8_act_ds.bda, sc.final_hidden.bda,
                   static_cast<uint32_t>(cfg.d_model),
                   static_cast<uint32_t>(cfg.hc_count),
                   static_cast<uint32_t>(cfg.hc_low_rank),
                   cfg.rms_eps, 1, /*has_inject=*/false);
    rt_.cmd_barrier_compute(work_cb_);

    // 5. LM head scoring (GPU 16K Q4_K shortlist OR CPU L3 shortlist OR full Q6_K fallback)
    if (use_shortlist && !use_cpu_sl) {
        vk_.cmd_lm_head_shortlist(work_cb_,
                                  shortlist_.weights_bda(),
                                  shortlist_.active_count(),
                                  sc.final_hidden.bda,
                                  sc.q8_act_q.bda,
                                  sc.q8_act_ds.bda,
                                  sc.shortlist_logits.bda,
                                  static_cast<uint32_t>(cfg.d_model));
        if (!out_top2 && !out_top1_prob) {
            rt_.cmd_barrier_compute(work_cb_);
            vk_.cmd_argmax(work_cb_, sc.shortlist_logits.bda, shortlist_.active_count(), 1,
                           sc.argmax_out.bda, sc.argmax_val.bda);
        }
    } else if (!use_shortlist) {
        vk_.cmd_lm_head_full(work_cb_, weights_.output, sc, cfg, 1);
        if (!out_top2 && !out_top1_prob) {
            rt_.cmd_barrier_compute(work_cb_);
            vk_.cmd_argmax(work_cb_, sc.logits.bda, static_cast<uint32_t>(cfg.vocab_size), 1,
                           sc.argmax_out.bda, sc.argmax_val.bda);
        }
    }

    rt_.cmd_barrier_host_read(work_cb_);
    rt_.end_cmd(work_cb_);
    rt_.submit_and_wait(work_cb_);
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

} // namespace strix
