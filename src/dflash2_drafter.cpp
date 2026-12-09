#include "strix/dflash2.h"
#include "engine_internal.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <immintrin.h>
#include <limits>
#include <thread>

namespace strix {

namespace {

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_fp16(float x) {
    // Hardware F16C instruction: exact IEEE-754 FP16 with full subnormal support & RNE!
    return static_cast<uint16_t>(_cvtss_sh(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
}

inline float fp16_to_f32(uint16_t h) {
    return _cvtsh_ss(h);
}

// Quantize a [rows, cols] BF16 matrix into canonical GGML Q4_K (144 bytes per 256 elements).
void quantize_bf16_to_q4_k(const uint16_t* src, uint8_t* dst, uint32_t rows, uint32_t cols) {
    const uint32_t nb = cols / 256u;
    const size_t row_bytes = static_cast<size_t>(nb) * 144u;
    const uint32_t n_threads = std::min<uint32_t>(16u, std::max<uint32_t>(1u, std::thread::hardware_concurrency()));
    auto worker = [&](uint32_t r0, uint32_t r1) {
        float x[256];
        for (uint32_t r = r0; r < r1; ++r) {
            const uint16_t* srow = src + static_cast<size_t>(r) * cols;
            uint8_t* drow = dst + static_cast<size_t>(r) * row_bytes;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint16_t* sb_src = srow + b * 256u;
                for (int i = 0; i < 256; ++i) x[i] = bf16_to_f32(sb_src[i]);
                uint8_t* out = drow + static_cast<size_t>(b) * 144u;

                float scales[8], mins[8];
                float max_scale = 0.0f, max_min = 0.0f;
                for (int sb = 0; sb < 8; ++sb) {
                    float mn = 0.0f, mx = 0.0f;
                    for (int i = 0; i < 32; ++i) {
                        float v = x[sb * 32 + i];
                        if (v < mn) mn = v;
                        if (v > mx) mx = v;
                    }
                    mins[sb]   = -mn;
                    scales[sb] = (mx - mn) / 15.0f;
                    if (scales[sb] > max_scale) max_scale = scales[sb];
                    if (mins[sb] > max_min)     max_min   = mins[sb];
                }
                const uint16_t d_h    = f32_to_fp16(max_scale > 0.0f ? max_scale / 63.0f : 0.0f);
                const uint16_t dmin_h = f32_to_fp16(max_min > 0.0f ? max_min / 63.0f : 0.0f);
                const float df        = fp16_to_f32(d_h);
                const float dmf       = fp16_to_f32(dmin_h);
                std::memcpy(out + 0, &d_h, 2);
                std::memcpy(out + 2, &dmin_h, 2);

                uint8_t sc_q[8], mn_q[8];
                for (int sb = 0; sb < 8; ++sb) {
                    int sq = df > 0.0f ? static_cast<int>(std::lrintf(scales[sb] / df)) : 0;
                    int mq = dmf > 0.0f ? static_cast<int>(std::lrintf(mins[sb] / dmf)) : 0;
                    sc_q[sb] = static_cast<uint8_t>(std::clamp(sq, 0, 63));
                    mn_q[sb] = static_cast<uint8_t>(std::clamp(mq, 0, 63));
                }
                uint8_t* sc_bytes = out + 4;
                for (int j = 0; j < 4; ++j) {
                    sc_bytes[j]     = static_cast<uint8_t>((sc_q[j] & 0x3Fu) | ((sc_q[j + 4] >> 4) << 6));
                    sc_bytes[j + 4] = static_cast<uint8_t>((mn_q[j] & 0x3Fu) | ((mn_q[j + 4] >> 4) << 6));
                    sc_bytes[j + 8] = static_cast<uint8_t>((sc_q[j + 4] & 0x0Fu) | ((mn_q[j + 4] & 0x0Fu) << 4));
                }
                uint8_t* qs = out + 16;
                for (int k = 0; k < 4; ++k) {
                    const float esc0 = df * static_cast<float>(sc_q[2 * k]);
                    const float emn0 = dmf * static_cast<float>(mn_q[2 * k]);
                    const float esc1 = df * static_cast<float>(sc_q[2 * k + 1]);
                    const float emn1 = dmf * static_cast<float>(mn_q[2 * k + 1]);
                    for (int i = 0; i < 32; ++i) {
                        int q0 = esc0 > 0.0f ? static_cast<int>(std::lrintf((x[(2 * k) * 32 + i] + emn0) / esc0)) : 0;
                        int q1 = esc1 > 0.0f ? static_cast<int>(std::lrintf((x[(2 * k + 1) * 32 + i] + emn1) / esc1)) : 0;
                        q0 = std::clamp(q0, 0, 15);
                        q1 = std::clamp(q1, 0, 15);
                        qs[k * 32 + i] = static_cast<uint8_t>(q0 | (q1 << 4));
                    }
                }
            }
        }
    };
    if (rows < 128u || n_threads <= 1u) { worker(0, rows); return; }
    std::vector<std::thread> ts;
    uint32_t chunk = (rows + n_threads - 1u) / n_threads;
    for (uint32_t t = 0; t < n_threads; ++t) {
        uint32_t r0 = t * chunk;
        uint32_t r1 = std::min(rows, r0 + chunk);
        if (r0 < r1) ts.emplace_back(worker, r0, r1);
    }
    for (auto& th : ts) th.join();
}

// Quantize a [rows, cols] BF16 matrix into GGML Q8_0 (34 bytes per 32 elements: fp16 d + 32 x int8).
void quantize_bf16_to_q8_0(const uint16_t* src, uint8_t* dst, uint32_t rows, uint32_t cols) {
    const uint32_t nb = cols / 32u;
    const size_t row_bytes = static_cast<size_t>(nb) * 34u;
    const uint32_t n_threads = std::min<uint32_t>(16u, std::max<uint32_t>(1u, std::thread::hardware_concurrency()));
    auto worker = [&](uint32_t r0, uint32_t r1) {
        for (uint32_t r = r0; r < r1; ++r) {
            const uint16_t* srow = src + static_cast<size_t>(r) * cols;
            uint8_t* drow = dst + static_cast<size_t>(r) * row_bytes;
            for (uint32_t b = 0; b < nb; ++b) {
                const uint16_t* sb = srow + b * 32u;
                float vals[32];
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    float v = bf16_to_f32(sb[i]);
                    vals[i] = v;
                    float av = std::fabs(v);
                    if (av > amax) amax = av;
                }
                const float d = amax / 127.0f;
                const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
                uint8_t* db = drow + static_cast<size_t>(b) * 34u;
                const uint16_t d16 = f32_to_fp16(d);
                std::memcpy(db, &d16, 2);
                int8_t* qs = reinterpret_cast<int8_t*>(db + 2);
                for (int i = 0; i < 32; ++i) {
                    int q = static_cast<int>(std::lrintf(vals[i] * inv_d));
                    if (q > 127) q = 127;
                    if (q < -127) q = -127;
                    qs[i] = static_cast<int8_t>(q);
                }
            }
        }
    };
    if (rows < 128u || n_threads <= 1u) {
        worker(0, rows);
        return;
    }
    std::vector<std::thread> ts;
    uint32_t chunk = (rows + n_threads - 1u) / n_threads;
    for (uint32_t t = 0; t < n_threads; ++t) {
        uint32_t r0 = t * chunk;
        uint32_t r1 = std::min(rows, r0 + chunk);
        if (r0 < r1) ts.emplace_back(worker, r0, r1);
    }
    for (auto& th : ts) th.join();
}

struct DFlashOpsPC {
    uint64_t a_addr;
    uint64_t b_addr;
    uint64_t c_addr;
    uint64_t d_addr;
    uint64_t e_addr;
    uint32_t mode;
    uint32_t p0;
    uint32_t p1;
    uint32_t p2;
    float    f0;
};

struct DFlashAttnPC {
    uint64_t q_addr;
    uint64_t k_blk_addr;
    uint64_t v_blk_addr;
    uint64_t k_ring_addr;
    uint64_t v_ring_addr;
    uint64_t out_addr;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t start_pos;
    uint32_t block_size;
    uint32_t ring_len;
    uint32_t causal;
    float    scale;
};

} // namespace

DFlash2Drafter::~DFlash2Drafter() {
    destroy();
}

void DFlash2Drafter::destroy() {
    if (rt_) {
        rt_->destroy_pipeline(p_ops_);
        rt_->destroy_pipeline(p_attn_);
    }
    arena_.destroy();
    archive_.close();
    layers_.clear();
    kv_k_.clear();
    kv_v_.clear();
    target_layers_.clear();
    sel_hidden_bf16_ = nullptr;
    sel_prev_bf16_   = nullptr;
    sel_next_bf16_   = nullptr;
    loaded_ = false;
}

TensorRef DFlash2Drafter::upload_weight(const std::string& name, int32_t target_quant, std::string* err) {
    const GgufTensorInfo* ti = archive_.find_tensor(name);
    if (!ti) {
        if (err) *err = "DFlash2 missing tensor: " + name;
        return {};
    }
    TensorRef ref{};
    for (int d = 0; d < 4; ++d) ref.ne[d] = static_cast<uint32_t>(ti->ne[d]);

    const int32_t eff_q = std::min(target_quant, quant_mode_);
    if (eff_q == 2 && ti->type == GgmlType::BF16 && (ti->ne[0] % 256 == 0)) {
        const uint32_t cols = static_cast<uint32_t>(ti->ne[0]);
        const uint32_t rows = static_cast<uint32_t>(ti->ne[1]);
        const size_t q4_bytes = static_cast<size_t>(rows) * (cols / 256u) * 144u;
        VkBufferRef buf = arena_.alloc(q4_bytes, 256);
        if (!buf.valid()) {
            if (err) *err = "DFlash2 GPU alloc failed for Q4_K tensor: " + name;
            return {};
        }
        quantize_bf16_to_q4_k(reinterpret_cast<const uint16_t*>(ti->host_ptr),
                              static_cast<uint8_t*>(buf.host_ptr), rows, cols);
        ref.bda      = buf.bda;
        ref.host_ptr = buf.host_ptr;
        ref.type     = GgmlType::Q4_K;
        ref.bytes    = q4_bytes;
        return ref;
    }

    if (eff_q >= 1 && ti->type == GgmlType::BF16 && (ti->ne[0] % 32 == 0)) {
        const uint32_t cols = static_cast<uint32_t>(ti->ne[0]);
        const uint32_t rows = static_cast<uint32_t>(ti->ne[1]);
        const size_t q8_bytes = static_cast<size_t>(rows) * (cols / 32u) * 34u;
        VkBufferRef buf = arena_.alloc(q8_bytes, 256);
        if (!buf.valid()) {
            if (err) *err = "DFlash2 GPU alloc failed for Q8_0 tensor: " + name;
            return {};
        }
        quantize_bf16_to_q8_0(reinterpret_cast<const uint16_t*>(ti->host_ptr),
                              static_cast<uint8_t*>(buf.host_ptr), rows, cols);
        ref.bda      = buf.bda;
        ref.host_ptr = buf.host_ptr;
        ref.type     = GgmlType::Q8_0;
        ref.bytes    = q8_bytes;
        return ref;
    }

    VkBufferRef buf = arena_.alloc_copy(ti->host_ptr, ti->byte_size, 256);
    if (!buf.valid()) {
        if (err) *err = "DFlash2 GPU alloc failed for tensor: " + name;
        return {};
    }
    ref.bda      = buf.bda;
    ref.host_ptr = buf.host_ptr;
    ref.type     = ti->type;
    ref.bytes    = ti->byte_size;
    return ref;
}

bool DFlash2Drafter::init(VkRuntime* rt,
                          VkKernelDispatch* vk,
                          const std::string& gguf_path,
                          const std::string& shader_dir,
                          int32_t max_target_batch,
                          int32_t quant_mode,
                          std::string* err) {
    destroy();
    rt_               = rt;
    vk_               = vk;
    quant_mode_       = quant_mode;
    max_target_batch_ = std::max<int32_t>(8, max_target_batch);

    if (!archive_.open(gguf_path, err)) return false;

    n_layers_       = static_cast<int32_t>(archive_.get_u32("dflash.block_count", 5));
    d_model_        = static_cast<int32_t>(archive_.get_u32("dflash.embedding_length", 2048));
    ffn_dim_        = static_cast<int32_t>(archive_.get_u32("dflash.feed_forward_length", 6144));
    n_heads_        = static_cast<int32_t>(archive_.get_u32("dflash.attention.head_count", 16));
    n_kv_heads_     = static_cast<int32_t>(archive_.get_u32("dflash.attention.head_count_kv", 2));
    head_dim_       = static_cast<int32_t>(archive_.get_u32("dflash.attention.key_length", 128));
    block_size_     = static_cast<int32_t>(archive_.get_u32("dflash.block_size", 8));
    mask_token_id_  = static_cast<int32_t>(archive_.get_u32("tokenizer.ggml.mask_token_id", 248077));
    conv_kernel_    = static_cast<int32_t>(archive_.get_u32("dflash.conv_kernel_size", 2));
    conv_group_     = static_cast<int32_t>(archive_.get_u32("dflash.conv_group_size", 16));
    selector_rank_  = static_cast<int32_t>(archive_.get_u32("dflash.selector_rank", 256));
    selector_top_k_ = static_cast<int32_t>(archive_.get_u32("dflash.selector_top_k", 16));
    sliding_window_ = static_cast<int32_t>(archive_.get_u32("dflash.attention.sliding_window", 2048));
    causal_         = archive_.get_bool("dflash.attention.causal", true) ? 1 : 0;
    rms_eps_        = archive_.get_f32("dflash.attention.layer_norm_rms_epsilon", 1e-6f);
    rope_theta_     = archive_.get_f32("dflash.rope.freq_base", 10000000.0f);

    target_layers_.clear();
    {
        auto tl_i32 = archive_.get_i32_arr("dflash.target_layers");
        if (!tl_i32.empty()) {
            target_layers_ = tl_i32;
        } else {
            auto tl_u32 = archive_.get_u32_arr("dflash.target_layers");
            for (uint32_t v : tl_u32) target_layers_.push_back(static_cast<int32_t>(v));
        }
        if (target_layers_.empty()) {
            target_layers_ = {20, 24, 28, 32, 36};
        }
    }

    const std::string sdir = shader_dir.empty() ? std::string(STRIX_DEFAULT_SHADER_DIR) : shader_dir;
    p_ops_ = rt_->create_pipeline_from_file(sdir + "/dflash_ops.spv", sizeof(DFlashOpsPC), 32, {}, err);
    if (!p_ops_.valid()) return false;
    p_attn_ = rt_->create_pipeline_from_file(sdir + "/dflash_gqa_attn.spv", sizeof(DFlashAttnPC), 32, {}, err);
    if (!p_attn_.valid()) return false;

    arena_.init(rt_, 256ULL * 1024ULL * 1024ULL, /*host_cached=*/false);

    fc_       = upload_weight("fc.weight", 1, err);
    enc_norm_ = upload_weight("enc.output_norm.weight", 0, err);
    out_norm_ = upload_weight("output_norm.weight", 0, err);
    if (!fc_.valid() || !enc_norm_.valid() || !out_norm_.valid()) return false;

    layers_.resize(n_layers_);
    for (int32_t i = 0; i < n_layers_; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        auto& lw = layers_[i];
        lw.attn_norm      = upload_weight(p + "attn_norm.weight", 0, err);
        lw.attn_conv_base = upload_weight(p + "attn_conv_base", 0, err);
        lw.attn_conv_proj = upload_weight(p + "attn_conv_proj.weight", 1, err);
        lw.attn_q         = upload_weight(p + "attn_q.weight", 2, err);
        lw.attn_k         = upload_weight(p + "attn_k.weight", 1, err);
        lw.attn_v         = upload_weight(p + "attn_v.weight", 1, err);
        lw.attn_output    = upload_weight(p + "attn_output.weight", 2, err);
        lw.attn_q_norm    = upload_weight(p + "attn_q_norm.weight", 0, err);
        lw.attn_k_norm    = upload_weight(p + "attn_k_norm.weight", 0, err);
        lw.ffn_norm       = upload_weight(p + "ffn_norm.weight", 0, err);
        lw.ffn_conv_base  = upload_weight(p + "ffn_conv_base", 0, err);
        lw.ffn_conv_proj  = upload_weight(p + "ffn_conv_proj.weight", 1, err);
        lw.ffn_gate       = upload_weight(p + "ffn_gate.weight", 2, err);
        lw.ffn_up         = upload_weight(p + "ffn_up.weight", 2, err);
        lw.ffn_down       = upload_weight(p + "ffn_down.weight", 2, err);
        if (!lw.attn_norm.valid() || !lw.attn_q.valid() || !lw.ffn_down.valid()) return false;
    }

    // Host mmap pointers for CPU candidate selector
    const GgufTensorInfo* ti_sh = archive_.find_tensor("selector_hidden.weight");
    const GgufTensorInfo* ti_sp = archive_.find_tensor("selector_predecessor.weight");
    const GgufTensorInfo* ti_sn = archive_.find_tensor("selector_successor.weight");
    if (!ti_sh || !ti_sp || !ti_sn) {
        if (err) *err = "DFlash2 missing selector tensors";
        return false;
    }
    sel_hidden_bf16_ = reinterpret_cast<const uint16_t*>(ti_sh->host_ptr);
    sel_prev_bf16_   = reinterpret_cast<const uint16_t*>(ti_sp->host_ptr);
    sel_next_bf16_   = reinterpret_cast<const uint16_t*>(ti_sn->host_ptr);
    sel_hidden_f32_.resize(static_cast<size_t>(selector_rank_) * static_cast<size_t>(d_model_));
    for (size_t i = 0; i < sel_hidden_f32_.size(); ++i) {
        sel_hidden_f32_[i] = bf16_to_f32(sel_hidden_bf16_[i]);
    }
    h_norm_cache_.resize(static_cast<size_t>(block_size_) * static_cast<size_t>(d_model_));
    vocab_size_      = static_cast<int32_t>(ti_sp->ne[1]);

    // Allocate GPU scratch & KV ring buffers
    const size_t n_taps = target_layers_.size();
    const size_t enc_dim = n_taps * static_cast<size_t>(d_model_);
    taps_      = arena_.alloc(static_cast<size_t>(max_target_batch_) * enc_dim * sizeof(float));
    inj_h_     = arena_.alloc(static_cast<size_t>(max_target_batch_) * d_model_ * sizeof(float));
    inj_k_     = arena_.alloc(static_cast<size_t>(max_target_batch_) * n_kv_heads_ * head_dim_ * sizeof(float));
    inj_v_     = arena_.alloc(static_cast<size_t>(max_target_batch_) * n_kv_heads_ * head_dim_ * sizeof(float));

    blk_h_     = arena_.alloc(static_cast<size_t>(block_size_) * d_model_ * sizeof(float));
    blk_norm_  = arena_.alloc(static_cast<size_t>(block_size_) * d_model_ * sizeof(float));
    blk_conv_  = arena_.alloc(static_cast<size_t>(block_size_) * d_model_ * sizeof(float));
    blk_dyn_   = arena_.alloc(static_cast<size_t>(block_size_) * 512u * sizeof(float));
    blk_q_     = arena_.alloc(static_cast<size_t>(block_size_) * n_heads_ * head_dim_ * sizeof(float));
    blk_k_     = arena_.alloc(static_cast<size_t>(block_size_) * n_kv_heads_ * head_dim_ * sizeof(float));
    blk_v_     = arena_.alloc(static_cast<size_t>(block_size_) * n_kv_heads_ * head_dim_ * sizeof(float));
    blk_attn_  = arena_.alloc(static_cast<size_t>(block_size_) * n_heads_ * head_dim_ * sizeof(float));
    blk_out_   = arena_.alloc(static_cast<size_t>(block_size_) * d_model_ * sizeof(float));
    blk_gate_  = arena_.alloc(static_cast<size_t>(block_size_) * ffn_dim_ * sizeof(float));
    blk_up_    = arena_.alloc(static_cast<size_t>(block_size_) * ffn_dim_ * sizeof(float));
    blk_act_   = arena_.alloc(static_cast<size_t>(block_size_) * ffn_dim_ * sizeof(float));
    blk_logits_= arena_.alloc(static_cast<size_t>(block_size_ - 1) * 16384u * sizeof(float));
    topk_ids_  = arena_.alloc(static_cast<size_t>(block_size_ - 1) * 32u * sizeof(uint32_t));
    topk_vals_ = arena_.alloc(static_cast<size_t>(block_size_ - 1) * 32u * sizeof(float));
    q8_q_      = arena_.alloc(static_cast<size_t>(max_target_batch_) * enc_dim);
    q8_ds_     = arena_.alloc(static_cast<size_t>(max_target_batch_) * (enc_dim / 32u) * 2u * sizeof(float));

    kv_k_.resize(n_layers_);
    kv_v_.resize(n_layers_);
    const size_t kv_layer_bytes = static_cast<size_t>(sliding_window_) * n_kv_heads_ * head_dim_ * sizeof(float);
    for (int32_t i = 0; i < n_layers_; ++i) {
        kv_k_[i] = arena_.alloc_zeroed(kv_layer_bytes);
        kv_v_[i] = arena_.alloc_zeroed(kv_layer_bytes);
    }

    loaded_ = true;
    std::fprintf(stderr,
                 "[strix] DFlash2 loaded: %s (%dL, block=%d, taps=[%d..%d], weights=%s, GPU=%.1f MB)\n",
                 gguf_path.c_str(), n_layers_, block_size_,
                 target_layers_.front(), target_layers_.back(),
                 quant_mode_ == 2 ? "Q4_K+Q8_0" : (quant_mode_ == 1 ? "Q8_0" : "BF16"),
                 static_cast<double>(arena_.total_allocated_bytes()) / (1024.0 * 1024.0));
    return true;
}

int32_t DFlash2Drafter::target_layer_slot(int32_t layer_idx) const {
    if (!loaded_) return -1;
    for (size_t i = 0; i < target_layers_.size(); ++i) {
        if (target_layers_[i] == layer_idx) return static_cast<int32_t>(i);
    }
    return -1;
}

void DFlash2Drafter::cmd_record_tap(VkCommandBuffer cb, uint64_t mixed_bda, int32_t tap_slot, uint32_t batch) {
    if (!loaded_ || tap_slot < 0) return;
    DFlashOpsPC pc{};
    pc.a_addr = mixed_bda;
    pc.b_addr = taps_.bda;
    pc.mode   = 5u;
    pc.p0     = static_cast<uint32_t>(d_model_);
    pc.p1     = static_cast<uint32_t>(tap_slot);
    pc.p2     = static_cast<uint32_t>(target_layers_.size());
    pc.f0     = static_cast<float>(batch);
    const uint32_t total = batch * static_cast<uint32_t>(d_model_);
    rt_->cmd_dispatch(cb, p_ops_, &pc, sizeof(pc), (total + 255u) / 256u);
}

void DFlash2Drafter::cmd_inject_context(VkCommandBuffer cb, uint32_t start_pos, uint32_t n_tokens) {
    if (!loaded_ || n_tokens == 0) return;
    const bool use_le8 = vk_->dflash_le8_enabled() && (n_tokens <= 8u);
    // 1. inp_g = RMSNorm(taps @ fc^T, enc_norm) — pass 0ul q8 to avoid stale VkKernelDispatch q8_cache!
    if (use_le8 && fc_.type == GgmlType::Q8_0) {
        vk_->cmd_dflash_le8_linear(cb, fc_, taps_.bda, inj_h_.bda, n_tokens);
    } else {
        vk_->cmd_linear(cb, fc_, taps_.bda, 0ul, 0ul, inj_h_.bda, n_tokens, false);
    }
    rt_->cmd_barrier_compute(cb);

    {
        DFlashOpsPC pc{};
        pc.a_addr = inj_h_.bda;
        pc.b_addr = enc_norm_.bda;
        pc.c_addr = inj_h_.bda;
        pc.mode   = 0u;
        pc.p0     = static_cast<uint32_t>(d_model_);
        pc.f0     = rms_eps_;
        rt_->cmd_dispatch(cb, p_ops_, &pc, sizeof(pc), n_tokens);
        rt_->cmd_barrier_compute(cb);
    }

    // 2. Project K, V for all 5 layers and write into sliding-window ring KV cache
    for (int32_t il = 0; il < n_layers_; ++il) {
        const auto& lw = layers_[il];
        if (use_le8 && lw.attn_k.type == GgmlType::Q8_0) {
            vk_->cmd_dflash_le8_linear(cb, lw.attn_k, inj_h_.bda, inj_k_.bda, n_tokens);
        } else {
            vk_->cmd_linear(cb, lw.attn_k, inj_h_.bda, 0ul, 0ul, inj_k_.bda, n_tokens, false);
        }
        if (use_le8 && lw.attn_v.type == GgmlType::Q8_0) {
            vk_->cmd_dflash_le8_linear(cb, lw.attn_v, inj_h_.bda, inj_v_.bda, n_tokens);
        } else {
            vk_->cmd_linear(cb, lw.attn_v, inj_h_.bda, 0ul, 0ul, inj_v_.bda, n_tokens, false);
        }
        rt_->cmd_barrier_compute(cb);

        DFlashOpsPC pc{};
        pc.a_addr = inj_k_.bda;
        pc.b_addr = lw.attn_k_norm.bda;
        pc.c_addr = kv_k_[il].bda;
        pc.d_addr = inj_v_.bda;
        pc.e_addr = kv_v_[il].bda;
        pc.mode   = 2u;
        pc.p0     = static_cast<uint32_t>(n_kv_heads_);
        pc.p1     = start_pos;
        pc.p2     = static_cast<uint32_t>(sliding_window_);
        pc.f0     = rope_theta_;
        rt_->cmd_dispatch(cb, p_ops_, &pc, sizeof(pc), static_cast<uint32_t>(n_kv_heads_), n_tokens);
        rt_->cmd_barrier_compute(cb);
    }
}

bool DFlash2Drafter::draft_block(VkCommandBuffer cb,
                                 const Qwen4Weights& target_w,
                                 Qwen4Scratch& target_sc,
                                 ShortlistLmHead* shortlist,
                                 int32_t anchor_tok,
                                 int32_t start_pos,
                                 int32_t* out_draft,
                                 int32_t max_draft,
                                 bool use_full_lmhead) {
    if (!loaded_ || !out_draft) return false;
    const uint32_t B = static_cast<uint32_t>(block_size_);
    const uint32_t D = static_cast<uint32_t>(d_model_);
    const uint32_t n_draft = static_cast<uint32_t>(std::clamp<int32_t>(max_draft, 1, block_size_ - 1));

    // 1. Write [anchor_tok, MASK, MASK, ..., MASK] target embeddings into blk_h_ (UMA zero-copy!)
    float* h_host = static_cast<float*>(blk_h_.host_ptr);
    avx512::extract_embedding_row(target_w.tok_embd_type, target_w.tok_embd_host_ptr,
                                  anchor_tok, d_model_, h_host);
    // Extract MASK embedding once and replicate across slots 1..7
    avx512::extract_embedding_row(target_w.tok_embd_type, target_w.tok_embd_host_ptr,
                                  mask_token_id_, d_model_, h_host + D);
    for (uint32_t b = 2; b < B; ++b) {
        std::memcpy(h_host + b * D, h_host + D, static_cast<size_t>(D) * sizeof(float));
    }

    const bool use_shortlist = (!use_full_lmhead && shortlist && shortlist->valid());
    const bool use_le8 = vk_->dflash_le8_enabled() && (B <= 8u);
    auto dflash_linear = [&](const TensorRef& w, uint64_t x_bda, uint64_t y_bda) {
        if (use_le8 && w.type == GgmlType::Q8_0) {
            vk_->cmd_dflash_le8_linear(cb, w, x_bda, y_bda, B);
        } else {
            vk_->cmd_linear(cb, w, x_bda, 0ul, 0ul, y_bda, B, false);
        }
    };

    // 2. Single command buffer for all 5 DFlash2 layers + final norm + draft LM head!
    rt_->begin_cmd(cb, true);
    rt_->cmd_barrier_transfer_to_compute(cb);

    for (int32_t il = 0; il < n_layers_; ++il) {
        const auto& lw = layers_[il];

        // 2a. Pre-attention RMSNorm: blk_h_ -> blk_norm_
        {
            DFlashOpsPC pc{};
            pc.a_addr = blk_h_.bda;
            pc.b_addr = lw.attn_norm.bda;
            pc.c_addr = blk_norm_.bda;
            pc.mode   = 0u;
            pc.p0     = D;
            pc.f0     = rms_eps_;
            rt_->cmd_dispatch(cb, p_ops_, &pc, sizeof(pc), B);
            rt_->cmd_barrier_compute(cb);
        }

        // 2b. Dynamic conv projection + pre-attn conv (side=0): blk_norm_ -> blk_conv_
        dflash_linear(lw.attn_conv_proj, blk_norm_.bda, blk_dyn_.bda);
        rt_->cmd_barrier_compute(cb);
        {
            DFlashOpsPC pc{};
            pc.a_addr = blk_norm_.bda;
            pc.b_addr = blk_dyn_.bda;
            pc.c_addr = lw.attn_conv_base.bda;
            pc.d_addr = blk_conv_.bda;
            pc.mode   = 1u;
            pc.p0     = D;
            pc.p1     = 0u; // side 0
            pc.p2     = static_cast<uint32_t>(conv_group_);
            pc.f0     = static_cast<float>(B);
            rt_->cmd_dispatch(cb, p_ops_, &pc, sizeof(pc), (B * D + 255u) / 256u);
            rt_->cmd_barrier_compute(cb);
        }

        // 2c. Q, K, V projections
        dflash_linear(lw.attn_q, blk_conv_.bda, blk_q_.bda);
        dflash_linear(lw.attn_k, blk_conv_.bda, blk_k_.bda);
        dflash_linear(lw.attn_v, blk_conv_.bda, blk_v_.bda);
        rt_->cmd_barrier_compute(cb);

        // 2d. Q/K per-head RMSNorm + NeoX RoPE (ring_len=0 -> in-place only!)
        {
            DFlashOpsPC pc{};
            pc.a_addr = blk_q_.bda;
            pc.b_addr = lw.attn_q_norm.bda;
            pc.mode   = 2u;
            pc.p0     = static_cast<uint32_t>(n_heads_);
            pc.p1     = static_cast<uint32_t>(start_pos);
            pc.p2     = 0u;
            pc.f0     = rope_theta_;
            rt_->cmd_dispatch(cb, p_ops_, &pc, sizeof(pc), static_cast<uint32_t>(n_heads_), B);

            pc.a_addr = blk_k_.bda;
            pc.b_addr = lw.attn_k_norm.bda;
            pc.p0     = static_cast<uint32_t>(n_kv_heads_);
            rt_->cmd_dispatch(cb, p_ops_, &pc, sizeof(pc), static_cast<uint32_t>(n_kv_heads_), B);
            rt_->cmd_barrier_compute(cb);
        }

        // 2e. Sliding-window causal GQA attention
        {
            DFlashAttnPC pc{};
            pc.q_addr      = blk_q_.bda;
            pc.k_blk_addr  = blk_k_.bda;
            pc.v_blk_addr  = blk_v_.bda;
            pc.k_ring_addr = kv_k_[il].bda;
            pc.v_ring_addr = kv_v_[il].bda;
            pc.out_addr    = blk_attn_.bda;
            pc.n_heads     = static_cast<uint32_t>(n_heads_);
            pc.n_kv_heads  = static_cast<uint32_t>(n_kv_heads_);
            pc.start_pos   = static_cast<uint32_t>(start_pos);
            pc.block_size  = B;
            pc.ring_len    = static_cast<uint32_t>(sliding_window_);
            pc.causal      = static_cast<uint32_t>(causal_);
            pc.scale       = 1.0f / std::sqrt(static_cast<float>(head_dim_));
            rt_->cmd_dispatch(cb, p_attn_, &pc, sizeof(pc), static_cast<uint32_t>(n_heads_), B);
            rt_->cmd_barrier_compute(cb);
        }

        // 2f. O projection + post-attn conv (side=1) + residual add into blk_h_
        dflash_linear(lw.attn_output, blk_attn_.bda, blk_out_.bda);
        rt_->cmd_barrier_compute(cb);
        {
            DFlashOpsPC pc{};
            pc.a_addr = blk_out_.bda;
            pc.b_addr = blk_dyn_.bda;
            pc.c_addr = lw.attn_conv_base.bda;
            pc.d_addr = blk_conv_.bda;
            pc.mode   = 1u;
            pc.p0     = D;
            pc.p1     = 1u; // side 1
            pc.p2     = static_cast<uint32_t>(conv_group_);
            pc.f0     = static_cast<float>(B);
            rt_->cmd_dispatch(cb, p_ops_, &pc, sizeof(pc), (B * D + 255u) / 256u);
            rt_->cmd_barrier_compute(cb);

            DFlashOpsPC add_pc{};
            add_pc.a_addr = blk_h_.bda;
            add_pc.b_addr = blk_conv_.bda;
            add_pc.mode   = 4u;
            add_pc.p0     = B * D;
            rt_->cmd_dispatch(cb, p_ops_, &add_pc, sizeof(add_pc), (B * D + 255u) / 256u);
            rt_->cmd_barrier_compute(cb);
        }

        // 2g. Pre-FFN RMSNorm + ffn conv (side=0) + SwiGLU MLP + post-FFN conv (side=1) + residual add
        {
            DFlashOpsPC pc{};
            pc.a_addr = blk_h_.bda;
            pc.b_addr = lw.ffn_norm.bda;
            pc.c_addr = blk_norm_.bda;
            pc.mode   = 0u;
            pc.p0     = D;
            pc.f0     = rms_eps_;
            rt_->cmd_dispatch(cb, p_ops_, &pc, sizeof(pc), B);
            rt_->cmd_barrier_compute(cb);
        }
        dflash_linear(lw.ffn_conv_proj, blk_norm_.bda, blk_dyn_.bda);
        rt_->cmd_barrier_compute(cb);
        {
            DFlashOpsPC pc{};
            pc.a_addr = blk_norm_.bda;
            pc.b_addr = blk_dyn_.bda;
            pc.c_addr = lw.ffn_conv_base.bda;
            pc.d_addr = blk_conv_.bda;
            pc.mode   = 1u;
            pc.p0     = D;
            pc.p1     = 0u;
            pc.p2     = static_cast<uint32_t>(conv_group_);
            pc.f0     = static_cast<float>(B);
            rt_->cmd_dispatch(cb, p_ops_, &pc, sizeof(pc), (B * D + 255u) / 256u);
            rt_->cmd_barrier_compute(cb);
        }

        if (use_le8 && lw.ffn_gate.type == GgmlType::Q8_0 && lw.ffn_up.type == GgmlType::Q8_0) {
            vk_->cmd_dflash_le8_swiglu(cb, lw.ffn_gate, lw.ffn_up, blk_conv_.bda, blk_act_.bda, B);
            rt_->cmd_barrier_compute(cb);
        } else {
            dflash_linear(lw.ffn_gate, blk_conv_.bda, blk_gate_.bda);
            dflash_linear(lw.ffn_up,   blk_conv_.bda, blk_up_.bda);
            rt_->cmd_barrier_compute(cb);
            {
                DFlashOpsPC pc{};
                pc.a_addr = blk_gate_.bda;
                pc.b_addr = blk_up_.bda;
                pc.c_addr = blk_act_.bda;
                pc.mode   = 3u;
                pc.p0     = B * static_cast<uint32_t>(ffn_dim_);
                rt_->cmd_dispatch(cb, p_ops_, &pc, sizeof(pc), (pc.p0 + 255u) / 256u);
                rt_->cmd_barrier_compute(cb);
            }
        }
        dflash_linear(lw.ffn_down, blk_act_.bda, blk_out_.bda);
        rt_->cmd_barrier_compute(cb);
        {
            DFlashOpsPC pc{};
            pc.a_addr = blk_out_.bda;
            pc.b_addr = blk_dyn_.bda;
            pc.c_addr = lw.ffn_conv_base.bda;
            pc.d_addr = blk_conv_.bda;
            pc.mode   = 1u;
            pc.p0     = D;
            pc.p1     = 1u;
            pc.p2     = static_cast<uint32_t>(conv_group_);
            pc.f0     = static_cast<float>(B);
            rt_->cmd_dispatch(cb, p_ops_, &pc, sizeof(pc), (B * D + 255u) / 256u);
            rt_->cmd_barrier_compute(cb);

            DFlashOpsPC add_pc{};
            add_pc.a_addr = blk_h_.bda;
            add_pc.b_addr = blk_conv_.bda;
            add_pc.mode   = 4u;
            add_pc.p0     = B * D;
            rt_->cmd_dispatch(cb, p_ops_, &add_pc, sizeof(add_pc), (B * D + 255u) / 256u);
            rt_->cmd_barrier_compute(cb);
        }
    }

    // 3. Final RMSNorm: blk_h_ -> blk_norm_
    {
        DFlashOpsPC pc{};
        pc.a_addr = blk_h_.bda;
        pc.b_addr = out_norm_.bda;
        pc.c_addr = blk_norm_.bda;
        pc.mode   = 0u;
        pc.p0     = D;
        pc.f0     = rms_eps_;
        rt_->cmd_dispatch(cb, p_ops_, &pc, sizeof(pc), B);
        rt_->cmd_barrier_compute(cb);
    }

    // 4. Draft LM head on masked positions 1..7 (7 rows!) + GPU Top-K (zero WC VRAM scan!)
    const uint64_t masked_h_bda = blk_norm_.bda + static_cast<uint64_t>(D) * sizeof(float);
    uint32_t lm_vocab = 0;
    uint64_t lm_logits_bda = 0;
    if (use_shortlist) {
        lm_vocab = shortlist->active_count();
        TensorRef sl_w{};
        sl_w.bda   = shortlist->weights_bda();
        sl_w.type  = GgmlType::Q4_K;
        sl_w.ne[0] = D;
        sl_w.ne[1] = lm_vocab;
        vk_->cmd_linear(cb, sl_w, masked_h_bda, 0ul, 0ul, blk_logits_.bda, n_draft, false);
        lm_logits_bda = blk_logits_.bda;
    } else {
        lm_vocab = static_cast<uint32_t>(target_w.cfg.vocab_size);
        vk_->cmd_linear(cb, target_w.output, masked_h_bda, 0ul, 0ul, target_sc.logits.bda, n_draft, false);
        lm_logits_bda = target_sc.logits.bda;
    }
    rt_->cmd_barrier_compute(cb);
    {
        DFlashOpsPC pc{};
        pc.a_addr = lm_logits_bda;
        pc.b_addr = topk_ids_.bda;
        pc.c_addr = topk_vals_.bda;
        pc.mode   = 6u;
        pc.p0     = lm_vocab;
        pc.p1     = static_cast<uint32_t>(selector_top_k_);
        rt_->cmd_dispatch(cb, p_ops_, &pc, sizeof(pc), n_draft);
    }

    rt_->cmd_barrier_host_read(cb);
    rt_->end_cmd(cb);
    rt_->submit_and_wait(cb);

    // 5. CPU Candidate Selector (reads ONLY 112 top-K entries + 1 memcpy of blk_norm_ out of WC VRAM!)
    const int32_t K = selector_top_k_;
    const int32_t R = selector_rank_;
    std::memcpy(h_norm_cache_.data(), blk_norm_.host_ptr, static_cast<size_t>(B) * D * sizeof(float));
    uint32_t topk_ids_local[8 * 32];
    float    topk_vals_local[8 * 32];
    std::memcpy(topk_ids_local, topk_ids_.host_ptr, static_cast<size_t>(n_draft) * K * sizeof(uint32_t));
    std::memcpy(topk_vals_local, topk_vals_.host_ptr, static_cast<size_t>(n_draft) * K * sizeof(float));

    int32_t cand_ids[8 * 32];
    float   cand_unary[8 * 32];
    for (uint32_t i = 0; i < n_draft; ++i) {
        for (int32_t j = 0; j < K; ++j) {
            const int32_t raw_idx = static_cast<int32_t>(topk_ids_local[i * K + j]);
            cand_ids[i * K + j]   = use_shortlist ? shortlist->slot_to_token(raw_idx) : raw_idx;
            cand_unary[i * K + j] = topk_vals_local[i * K + j];
        }
    }

    // Greedy walk over positions 0..n_draft-1 (corresponding to block positions 1..7)
    int32_t prev_tok = anchor_tok;
    float gate[512];
    float cond[512];
    for (uint32_t i = 0; i < n_draft; ++i) {
        const float* hi = h_norm_cache_.data() + static_cast<size_t>(i + 1u) * D;
        for (int32_t r = 0; r < R; ++r) {
            const float* wrow = sel_hidden_f32_.data() + static_cast<size_t>(r) * D;
            float acc = 0.0f;
            for (uint32_t d = 0; d < D; ++d) {
                acc += hi[d] * wrow[d];
            }
            gate[r] = acc;
        }
        const uint16_t* prev_row = sel_prev_bf16_ + static_cast<size_t>(prev_tok) * R;
        for (int32_t r = 0; r < R; ++r) {
            cond[r] = bf16_to_f32(prev_row[r]) * gate[r];
        }

        int32_t best_tok = cand_ids[i * K];
        float   best_sc  = -1e30f;
        for (int32_t k = 0; k < K; ++k) {
            const int32_t cid = cand_ids[i * K + k];
            if (cid < 0 || cid >= vocab_size_) continue;
            const uint16_t* next_row = sel_next_bf16_ + static_cast<size_t>(cid) * R;
            float dot = 0.0f;
            for (int32_t r = 0; r < R; ++r) {
                dot += cond[r] * bf16_to_f32(next_row[r]);
            }
            const float sc = cand_unary[i * K + k] + dot;
            if (sc > best_sc) {
                best_sc  = sc;
                best_tok = cid;
            }
        }
        out_draft[i] = best_tok;
        prev_tok     = best_tok;
    }
    return true;
}

size_t DFlash2Drafter::kv_backup_bytes() const {
    if (!loaded_) return 0;
    return static_cast<size_t>(n_layers_) * 2u * static_cast<size_t>(sliding_window_)
         * static_cast<size_t>(n_kv_heads_) * static_cast<size_t>(head_dim_) * sizeof(float);
}

void DFlash2Drafter::cmd_backup_kv(VkCommandBuffer cb, uint64_t dst_bda) {
    if (!loaded_) return;
    const uint32_t layer_floats = static_cast<uint32_t>(sliding_window_ * n_kv_heads_ * head_dim_);
    uint64_t off = 0;
    for (int32_t i = 0; i < n_layers_; ++i) {
        vk_->cmd_copy_f32(cb, kv_k_[i].bda, dst_bda + off, layer_floats);
        off += static_cast<uint64_t>(layer_floats) * sizeof(float);
        vk_->cmd_copy_f32(cb, kv_v_[i].bda, dst_bda + off, layer_floats);
        off += static_cast<uint64_t>(layer_floats) * sizeof(float);
    }
}

void DFlash2Drafter::cmd_restore_kv(VkCommandBuffer cb, uint64_t src_bda) {
    if (!loaded_) return;
    const uint32_t layer_floats = static_cast<uint32_t>(sliding_window_ * n_kv_heads_ * head_dim_);
    uint64_t off = 0;
    for (int32_t i = 0; i < n_layers_; ++i) {
        vk_->cmd_copy_f32(cb, src_bda + off, kv_k_[i].bda, layer_floats);
        off += static_cast<uint64_t>(layer_floats) * sizeof(float);
        vk_->cmd_copy_f32(cb, src_bda + off, kv_v_[i].bda, layer_floats);
        off += static_cast<uint64_t>(layer_floats) * sizeof(float);
    }
}

} // namespace strix
