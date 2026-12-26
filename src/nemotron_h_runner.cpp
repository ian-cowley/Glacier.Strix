#include "nemotron_h_runner.h"

#ifndef STRIX_DEFAULT_SHADER_DIR
#define STRIX_DEFAULT_SHADER_DIR "build/shaders"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

namespace strix {

namespace {

inline double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

inline float fp16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t man = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0u) {
        if (man == 0u) {
            bits = sign;
        } else {
            exp = 127u - 14u;
            while ((man & 0x0400u) == 0u) {
                man <<= 1;
                --exp;
            }
            man &= 0x03FFu;
            bits = sign | (exp << 23) | (man << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (man << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline float bf16_to_f32(uint16_t b) noexcept {
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline void dequant_q8_0_row(const uint8_t* src, int32_t dim, float* dst) noexcept {
    const int32_t nb = dim / 32;
    for (int32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + static_cast<size_t>(b) * 34u;
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, blk, 2);
        const float d = fp16_to_f32(d_bits);
        const auto* qs = reinterpret_cast<const int8_t*>(blk + 2);
        float* o = dst + b * 32;
        for (int i = 0; i < 32; ++i) {
            o[i] = d * static_cast<float>(qs[i]);
        }
    }
}

inline void extract_embd_row_generic(GgmlType type, const uint8_t* base, int32_t tok_id, int32_t dim, float* dst) noexcept {
    if (!base || !dst || tok_id < 0 || dim <= 0) return;
    if (type == GgmlType::Q5_0) {
        const size_t row_bytes = static_cast<size_t>(dim / 32) * 22u;
        dequant_q5_0_row(base + static_cast<size_t>(tok_id) * row_bytes, dim, dst);
        return;
    }
    if (type == GgmlType::Q8_0) {
        const size_t row_bytes = static_cast<size_t>(dim / 32) * 34u;
        dequant_q8_0_row(base + static_cast<size_t>(tok_id) * row_bytes, dim, dst);
        return;
    }
    if (type == GgmlType::F32) {
        const size_t row_bytes = static_cast<size_t>(dim) * sizeof(float);
        std::memcpy(dst, base + static_cast<size_t>(tok_id) * row_bytes, row_bytes);
        return;
    }
    if (type == GgmlType::F16) {
        const auto* row = reinterpret_cast<const uint16_t*>(base + static_cast<size_t>(tok_id) * static_cast<size_t>(dim) * 2u);
        for (int32_t i = 0; i < dim; ++i) dst[i] = fp16_to_f32(row[i]);
        return;
    }
    if (type == GgmlType::BF16) {
        const auto* row = reinterpret_cast<const uint16_t*>(base + static_cast<size_t>(tok_id) * static_cast<size_t>(dim) * 2u);
        for (int32_t i = 0; i < dim; ++i) dst[i] = bf16_to_f32(row[i]);
        return;
    }
    std::memset(dst, 0, static_cast<size_t>(dim) * sizeof(float));
}

inline int32_t sample_logits_cpu(const float* logits, int32_t vocab_size,
                                 float temperature, int32_t top_k, float top_p,
                                 uint64_t* rng_state) {
    if (!logits || vocab_size <= 0) return 0;
    if (temperature <= 0.0f) {
        int32_t best = 0;
        float best_v = logits[0];
        for (int32_t i = 1; i < vocab_size; ++i) {
            if (logits[i] > best_v) {
                best_v = logits[i];
                best = i;
            }
        }
        return best;
    }
    const int32_t k = (top_k > 0 && top_k < vocab_size) ? top_k : std::min<int32_t>(vocab_size, 40);
    std::vector<std::pair<float, int32_t>> cand;
    cand.reserve(static_cast<size_t>(vocab_size));
    for (int32_t i = 0; i < vocab_size; ++i) {
        cand.emplace_back(logits[i], i);
    }
    std::nth_element(cand.begin(), cand.begin() + k, cand.end(),
                     [](const auto& a, const auto& b) { return a.first > b.first; });
    cand.resize(static_cast<size_t>(k));
    std::sort(cand.begin(), cand.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });

    const float inv_t = 1.0f / temperature;
    const float max_l = cand[0].first;
    std::vector<float> probs(cand.size());
    float sum = 0.0f;
    for (size_t i = 0; i < cand.size(); ++i) {
        probs[i] = std::exp((cand[i].first - max_l) * inv_t);
        sum += probs[i];
    }
    const float inv_sum = 1.0f / std::max(sum, 1e-12f);
    for (float& p : probs) p *= inv_sum;

    size_t keep = probs.size();
    if (top_p > 0.0f && top_p < 1.0f) {
        float cum = 0.0f;
        for (size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i];
            if (cum >= top_p) {
                keep = i + 1;
                break;
            }
        }
    }
    float keep_sum = 0.0f;
    for (size_t i = 0; i < keep; ++i) keep_sum += probs[i];

    uint64_t x = rng_state ? *rng_state : 0x9E3779B97F4A7C15ULL;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    if (rng_state) *rng_state = x;
    const double u = static_cast<double>((x * 2685821657736338717ULL) >> 11) * (1.0 / 9007199254740992.0);
    const float target = static_cast<float>(u) * keep_sum;
    float acc = 0.0f;
    for (size_t i = 0; i < keep; ++i) {
        acc += probs[i];
        if (acc >= target) return cand[i].second;
    }
    return cand[keep - 1].second;
}

// Push-constant structs matching GLSL std430 layouts exactly
struct PcQuantQ8 {
    uint64_t x_addr;
    uint64_t xq_addr;
    uint64_t xds_addr;
    uint32_t K;
    uint32_t B;
};
static_assert(sizeof(PcQuantQ8) == 32);

struct PcGemvQ {
    uint64_t w_addr;
    uint64_t xq_addr;
    uint64_t xds_addr;
    uint64_t y_addr;
    uint32_t K;
    uint32_t N;
    uint32_t B;
    uint32_t flags;
};
static_assert(sizeof(PcGemvQ) == 48);

struct PcGemvF {
    uint64_t w_addr;
    uint64_t x_addr;
    uint64_t y_addr;
    uint32_t K;
    uint32_t N;
    uint32_t B;
    uint32_t flags;
};
static_assert(sizeof(PcGemvF) == 40);

struct PcArgmax {
    uint64_t logits_addr;
    uint64_t out_ids_addr;
    uint64_t out_vals_addr;
    uint32_t n_cols;
    uint32_t batch;
};
static_assert(sizeof(PcArgmax) == 32);

struct PcMamba2 {
    uint64_t a_addr;
    uint64_t b_addr;
    uint64_t c_addr;
    uint64_t d_addr;
    uint64_t e_addr;
    uint64_t f_addr;
    uint64_t g_addr;
    uint32_t batch;
    uint32_t p0;
    uint32_t p1;
    uint32_t p2;
    uint32_t p3;
    uint32_t p4;
    float    eps;
    uint32_t _pad;
};
static_assert(sizeof(PcMamba2) == 88);

struct PcNemotronMoe {
    uint64_t a_addr;
    uint64_t b_addr;
    uint64_t c_addr;
    uint64_t d_addr;
    uint64_t e_addr;
    uint64_t f_addr;
    uint64_t g_addr;
    uint64_t h_addr;
    uint64_t exp_stride;
    uint32_t K;
    uint32_t N;
    uint32_t batch;
    uint32_t n_experts;
    uint32_t top_k;
    float    w_scale;
    uint32_t flags;
    uint32_t _pad;
};
static_assert(sizeof(PcNemotronMoe) == 104);

struct PcNemotronOps {
    uint64_t a_addr;
    uint64_t b_addr;
    uint64_t c_addr;
    uint64_t d_addr;
    uint64_t e_addr;
    uint64_t f_addr;
    uint64_t ctrl_addr;
    uint32_t p0;
    uint32_t p1;
    uint32_t p2;
    uint32_t p3;
    float    f0;
    uint32_t _pad;
};
static_assert(sizeof(PcNemotronOps) == 80);

inline bool parse_env_bool(const char* name, bool def_val) {
    const char* v = std::getenv(name);
    if (!v || v[0] == '\0') return def_val;
    if (v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
    return true;
}

} // namespace

// ============================================================================
// Pure CPU Helpers (unit-testable without Vulkan ICD)
// ============================================================================

void dequant_q5_0_row(const uint8_t* src, int32_t dim, float* dst) noexcept {
    if (!src || !dst || dim <= 0) return;
    const int32_t nb = dim / 32;
    for (int32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + static_cast<size_t>(b) * 22u;
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, blk, 2);
        const float d = fp16_to_f32(d_bits);
        uint32_t qh = 0;
        std::memcpy(&qh, blk + 2, 4);
        const uint8_t* qs = blk + 6;
        float* o = dst + b * 32;
        for (int j = 0; j < 16; ++j) {
            const uint8_t byte = qs[j];
            const int q0 = static_cast<int>((byte & 0x0Fu) | (((qh >> j) & 1u) << 4u)) - 16;
            const int q1 = static_cast<int>((byte >> 4u)   | (((qh >> (j + 16)) & 1u) << 4u)) - 16;
            o[j]      = d * static_cast<float>(q0);
            o[j + 16] = d * static_cast<float>(q1);
        }
    }
}

void nemotron_h_router_topk_cpu(const float* logits,
                                const float* bias,
                                int32_t n_experts,
                                int32_t top_k,
                                bool norm_weights,
                                float w_scale,
                                uint32_t* out_ids,
                                float* out_weights) noexcept {
    if (!logits || !out_ids || !out_weights || n_experts <= 0 || top_k <= 0) return;
    std::vector<float> prob(static_cast<size_t>(n_experts));
    std::vector<float> sel(static_cast<size_t>(n_experts));
    for (int32_t e = 0; e < n_experts; ++e) {
        const float p = 1.0f / (1.0f + std::exp(-logits[e]));
        prob[e] = p;
        sel[e]  = p + (bias ? bias[e] : 0.0f);
    }
    float wsum = 0.0f;
    for (int32_t k = 0; k < top_k; ++k) {
        int32_t best = 0;
        float best_v = -3.4e38f;
        for (int32_t e = 0; e < n_experts; ++e) {
            if (sel[e] > best_v) {
                best_v = sel[e];
                best   = e;
            }
        }
        out_ids[k] = static_cast<uint32_t>(best);
        sel[best]  = -3.4e38f;
        wsum += prob[best];
    }
    const float inv_sum = norm_weights ? (1.0f / std::max(wsum, 6.103515625e-5f)) : 1.0f;
    const float scale   = inv_sum * w_scale;
    for (int32_t k = 0; k < top_k; ++k) {
        out_weights[k] = prob[out_ids[k]] * scale;
    }
}

// ============================================================================
// NemotronHConfig::from_archive
// ============================================================================

bool NemotronHConfig::from_archive(const GgufArchive& archive,
                                   int32_t max_seq_len,
                                   int32_t max_batch,
                                   bool kv_int8,
                                   NemotronHConfig& out_cfg,
                                   std::string* err) {
    out_cfg = {};
    const std::string arch = archive.get_str("general.architecture");
    if (arch != "nemotron_h_moe" && arch != "nemotron_h") {
        if (err) *err = "Expected general.architecture == 'nemotron_h_moe' or 'nemotron_h', got '" + arch + "'";
        return false;
    }
    out_cfg.arch_name  = arch;
    out_cfg.model_name = archive.get_str("general.name", arch);
    const std::string p = arch + ".";

    out_cfg.n_layers       = static_cast<int32_t>(archive.get_u32(p + "block_count", 0));
    out_cfg.d_model        = static_cast<int32_t>(archive.get_u32(p + "embedding_length", 0));
    out_cfg.context_length = static_cast<int32_t>(archive.get_u32(p + "context_length", 1048576));
    out_cfg.rms_eps        = archive.get_f32(p + "attention.layer_norm_rms_epsilon", 1e-5f);
    out_cfg.n_heads        = static_cast<int32_t>(archive.get_u32(p + "attention.head_count", 0));
    out_cfg.head_dim       = static_cast<int32_t>(archive.get_u32(p + "attention.key_length", 128));

    if (out_cfg.n_layers <= 0 || out_cfg.d_model <= 0 || (out_cfg.d_model % 32) != 0) {
        if (err) *err = "Invalid nemotron_h dimensions (n_layers=" + std::to_string(out_cfg.n_layers) +
                        ", d_model=" + std::to_string(out_cfg.d_model) + ")";
        return false;
    }

    // Per-layer arrays (fall back to scalar if single-valued)
    auto read_per_layer_u32 = [&](const std::string& key, int32_t fallback) -> std::vector<int32_t> {
        std::vector<int32_t> res(static_cast<size_t>(out_cfg.n_layers), fallback);
        auto uarr = archive.get_u32_arr(key);
        if (!uarr.empty()) {
            for (int32_t i = 0; i < out_cfg.n_layers && i < static_cast<int32_t>(uarr.size()); ++i) {
                res[i] = static_cast<int32_t>(uarr[i]);
            }
            return res;
        }
        auto iarr = archive.get_i32_arr(key);
        if (!iarr.empty()) {
            for (int32_t i = 0; i < out_cfg.n_layers && i < static_cast<int32_t>(iarr.size()); ++i) {
                res[i] = iarr[i];
            }
            return res;
        }
        if (archive.has_kv(key)) {
            int32_t scalar = static_cast<int32_t>(archive.get_u32(key, static_cast<uint32_t>(fallback)));
            std::fill(res.begin(), res.end(), scalar);
        }
        return res;
    };

    out_cfg.n_kv_heads_per_layer = read_per_layer_u32(p + "attention.head_count_kv", 0);
    out_cfg.ffn_len_per_layer    = read_per_layer_u32(p + "feed_forward_length", 0);

    // Mamba-2 SSM parameters
    out_cfg.ssm_d_conv  = static_cast<int32_t>(archive.get_u32(p + "ssm.conv_kernel", 4));
    out_cfg.ssm_d_state = static_cast<int32_t>(archive.get_u32(p + "ssm.state_size", 128));
    out_cfg.ssm_n_group = static_cast<int32_t>(archive.get_u32(p + "ssm.group_count", 8));
    out_cfg.ssm_d_inner = static_cast<int32_t>(archive.get_u32(p + "ssm.inner_size", 4096));
    out_cfg.ssm_n_head  = static_cast<int32_t>(archive.get_u32(p + "ssm.time_step_rank", 64));

    // MoE parameters
    out_cfg.n_experts            = static_cast<int32_t>(archive.get_u32(p + "expert_count", 0));
    out_cfg.n_experts_used       = static_cast<int32_t>(archive.get_u32(p + "expert_used_count", 0));
    out_cfg.moe_ffn              = static_cast<int32_t>(archive.get_u32(p + "expert_feed_forward_length", 0));
    out_cfg.shared_ffn           = static_cast<int32_t>(archive.get_u32(p + "expert_shared_feed_forward_length", 0));
    out_cfg.expert_weights_norm  = archive.get_bool(p + "expert_weights_norm", true);
    out_cfg.expert_weights_scale = archive.get_f32(p + "expert_weights_scale", 1.0f);

    const auto* emb_t = archive.find_tensor("token_embd.weight");
    out_cfg.vocab_size = static_cast<int32_t>(archive.get_u32(p + "vocab_size", emb_t ? static_cast<uint32_t>(emb_t->ne[1]) : 0u));
    if (out_cfg.vocab_size <= 0 && emb_t) {
        out_cfg.vocab_size = static_cast<int32_t>(emb_t->ne[1]);
    }

    // Classify every block and assign compact state slots
    out_cfg.layer_kind.resize(static_cast<size_t>(out_cfg.n_layers));
    out_cfg.mamba_slot.assign(static_cast<size_t>(out_cfg.n_layers), -1);
    out_cfg.attn_slot.assign(static_cast<size_t>(out_cfg.n_layers), -1);

    for (int32_t il = 0; il < out_cfg.n_layers; ++il) {
        if (out_cfg.n_kv_heads_per_layer[il] > 0) {
            out_cfg.layer_kind[il] = NemotronHLayerKind::Attention;
            out_cfg.attn_slot[il]  = out_cfg.n_attn_layers++;
        } else if (out_cfg.ffn_len_per_layer[il] == 0) {
            out_cfg.layer_kind[il] = NemotronHLayerKind::Mamba2;
            out_cfg.mamba_slot[il] = out_cfg.n_mamba_layers++;
        } else {
            const std::string gate_name = "blk." + std::to_string(il) + ".ffn_gate_inp.weight";
            if (out_cfg.n_experts > 0 && archive.find_tensor(gate_name) != nullptr) {
                out_cfg.layer_kind[il] = NemotronHLayerKind::MoeFfn;
                ++out_cfg.n_moe_layers;
            } else {
                out_cfg.layer_kind[il] = NemotronHLayerKind::DenseFfn;
                ++out_cfg.n_dense_layers;
            }
        }
    }

    out_cfg.max_seq_len = std::max<int32_t>(64, max_seq_len);
    out_cfg.max_batch   = std::clamp<int32_t>(max_batch, 1, 128);
    out_cfg.kv_int8     = kv_int8;
    return true;
}

// ============================================================================
// NemotronHRunner Lifecycle
// ============================================================================

NemotronHRunner::~NemotronHRunner() {
    destroy();
}

void NemotronHRunner::destroy_pipelines() {
#if STRIX_HAS_VULKAN
    auto d = [&](VkComputePipeline& p) { rt_.destroy_pipeline(p); };
    d(pipes_.quantize_q8_1);
    d(pipes_.argmax);
    for (int i = 0; i < 3; ++i) {
        d(pipes_.gemv_q5_0_fp32[i]);
        d(pipes_.gemv_q5_0_dp4a[i]);
        d(pipes_.gemv_q8_0_fp32[i]);
        d(pipes_.gemv_q8_0_dp4a[i]);
        d(pipes_.gemv_q4_k_dp4a[i]);
        d(pipes_.gemv_q5_k_dp4a[i]);
        d(pipes_.gemv_q6_k_dp4a[i]);
        d(pipes_.gemv_bf16[i]);
        d(pipes_.gemv_f32[i]);
    }
    d(pipes_.gemm_wmma_q5_0);
    d(pipes_.gemm_wmma_q8_0);
    d(pipes_.gemm_wmma_q4_k);
    d(pipes_.gemm_wmma_q5_k);
    d(pipes_.gemm_wmma_q6_k);
    d(pipes_.mamba_conv1d);
    d(pipes_.mamba_ssm_scan);
    d(pipes_.mamba_group_norm);
    d(pipes_.moe_router);
    d(pipes_.moe_up_q5_0_fp32);
    d(pipes_.moe_up_q5_0_dp4a);
    d(pipes_.moe_down_q5_0_fp32);
    d(pipes_.moe_down_q5_0_dp4a);
    d(pipes_.moe_down_q8_0_fp32);
    d(pipes_.moe_down_q8_0_dp4a);
    d(pipes_.moe_group_sort);
    d(pipes_.moe_up_q5_0_grp);
    d(pipes_.moe_down_q5_0_grp);
    d(pipes_.moe_down_q8_0_grp);
    d(pipes_.moe_combine);
    d(pipes_.op_rmsnorm);
    d(pipes_.op_relu2);
    d(pipes_.op_add);
    d(pipes_.op_add2);
    d(pipes_.op_kv_write);
    d(pipes_.op_nope_attn);
#endif
}

void NemotronHRunner::destroy() {
#if STRIX_HAS_VULKAN
    if (rt_.device() != VK_NULL_HANDLE) {
        rt_.wait_idle();
        if (work_cb_ != VK_NULL_HANDLE)   { rt_.free_command_buffer(work_cb_);   work_cb_ = VK_NULL_HANDLE; }
        if (single_cb_ != VK_NULL_HANDLE) { rt_.free_command_buffer(single_cb_); single_cb_ = VK_NULL_HANDLE; }
        destroy_pipelines();
    }
    sc_.conv_state.clear();
    sc_.ssm_state.clear();
    sc_.k_cache.clear();
    sc_.v_cache.clear();
    sc_.k_scale.clear();
    sc_.v_scale.clear();
    sc_.state_arena.destroy();
    weight_arena_.destroy();
    rt_.destroy();
#endif
    layers_.clear();
    archive_.close();
    tok_embd_host_ptr_ = nullptr;
    single_cb_valid_   = false;
    initialized_       = false;
    cur_pos_           = 0;
}

bool NemotronHRunner::init_pipelines(const std::string& shader_dir, std::string* err) {
#if !STRIX_HAS_VULKAN
    (void)shader_dir;
    if (err) *err = "NemotronHRunner requires Vulkan backend (STRIX_HAS_VULKAN=1)";
    return false;
#else
    const std::string dir = shader_dir.empty() ? std::string(STRIX_DEFAULT_SHADER_DIR) : shader_dir;
    const uint32_t sg = rt_.caps().has_subgroup_size_ctrl ? 32u : 0u;

    auto load = [&](VkComputePipeline& dst, const char* name, uint32_t pc_bytes,
                    const std::vector<VkSpecEntry>& specs = {}) -> bool {
        const std::string path = dir + "/" + name + ".spv";
        dst = rt_.create_pipeline_from_file(path, pc_bytes, sg, specs, err);
        return dst.valid();
    };

    if (!load(pipes_.quantize_q8_1, "quantize_q8_1", sizeof(PcQuantQ8))) return false;
    if (!load(pipes_.argmax,        "argmax",        sizeof(PcArgmax)))  return false;

    const uint32_t bs[3] = {1u, 4u, 8u};
    for (int i = 0; i < 3; ++i) {
        const uint32_t b = bs[i];
        if (!load(pipes_.gemv_q5_0_fp32[i], "gemv_q5_0", sizeof(PcGemvQ), {{0, b}, {1, 0u}})) return false;
        if (!load(pipes_.gemv_q5_0_dp4a[i], "gemv_q5_0", sizeof(PcGemvQ), {{0, b}, {1, 1u}})) return false;
        if (!load(pipes_.gemv_q8_0_fp32[i], "gemv_q8_0", sizeof(PcGemvQ), {{0, b}, {1, 0u}})) return false;
        if (!load(pipes_.gemv_q8_0_dp4a[i], "gemv_q8_0", sizeof(PcGemvQ), {{0, b}, {1, 1u}})) return false;
        if (!load(pipes_.gemv_q4_k_dp4a[i], "gemv_q4_k", sizeof(PcGemvQ), {{0, b}, {1, 0u}, {2, 1u}})) return false;
        if (!load(pipes_.gemv_q5_k_dp4a[i], "gemv_q5_k", sizeof(PcGemvQ), {{0, b}, {1, 1u}})) return false;
        if (!load(pipes_.gemv_q6_k_dp4a[i], "gemv_q6_k", sizeof(PcGemvQ), {{0, b}, {1, 1u}})) return false;
        if (!load(pipes_.gemv_bf16[i],      "gemv_bf16", sizeof(PcGemvF), {{0, b}})) return false;
        if (!load(pipes_.gemv_f32[i],       "gemv_f32",  sizeof(PcGemvF), {{0, b}})) return false;
    }

    if (rt_.caps().has_coop_matrix_f16) {
        if (!load(pipes_.gemm_wmma_q5_0, "gemm_wmma_q5_0", sizeof(PcGemvQ))) return false;
        if (!load(pipes_.gemm_wmma_q8_0, "gemm_wmma_q8_0", sizeof(PcGemvQ))) return false;
        if (!load(pipes_.gemm_wmma_q4_k, "gemm_wmma_q4_k", sizeof(PcGemvQ))) return false;
        if (!load(pipes_.gemm_wmma_q5_k, "gemm_wmma_q5_k", sizeof(PcGemvQ))) return false;
        if (!load(pipes_.gemm_wmma_q6_k, "gemm_wmma_q6_k", sizeof(PcGemvQ))) return false;
    }

    if (!load(pipes_.mamba_conv1d,     "nemotron_h_mamba2", sizeof(PcMamba2), {{0, 0u}})) return false;
    if (!load(pipes_.mamba_ssm_scan,   "nemotron_h_mamba2", sizeof(PcMamba2), {{0, 1u}})) return false;
    if (!load(pipes_.mamba_group_norm, "nemotron_h_mamba2", sizeof(PcMamba2), {{0, 2u}})) return false;

    if (!load(pipes_.moe_router,         "nemotron_h_moe", sizeof(PcNemotronMoe), {{0, 0u}, {1, 0u}})) return false;
    if (!load(pipes_.moe_up_q5_0_fp32,   "nemotron_h_moe", sizeof(PcNemotronMoe), {{0, 1u}, {1, 0u}})) return false;
    if (!load(pipes_.moe_up_q5_0_dp4a,   "nemotron_h_moe", sizeof(PcNemotronMoe), {{0, 1u}, {1, 1u}})) return false;
    if (!load(pipes_.moe_down_q5_0_fp32, "nemotron_h_moe", sizeof(PcNemotronMoe), {{0, 2u}, {1, 0u}})) return false;
    if (!load(pipes_.moe_down_q5_0_dp4a, "nemotron_h_moe", sizeof(PcNemotronMoe), {{0, 2u}, {1, 1u}})) return false;
    if (!load(pipes_.moe_down_q8_0_fp32, "nemotron_h_moe", sizeof(PcNemotronMoe), {{0, 3u}, {1, 0u}})) return false;
    if (!load(pipes_.moe_down_q8_0_dp4a, "nemotron_h_moe", sizeof(PcNemotronMoe), {{0, 3u}, {1, 1u}})) return false;
    if (!load(pipes_.moe_group_sort,     "nemotron_h_moe", sizeof(PcNemotronMoe), {{0, 4u}, {1, 0u}})) return false;
    if (!load(pipes_.moe_up_q5_0_grp,    "nemotron_h_moe", sizeof(PcNemotronMoe), {{0, 5u}, {1, 1u}})) return false;
    if (!load(pipes_.moe_down_q5_0_grp,  "nemotron_h_moe", sizeof(PcNemotronMoe), {{0, 6u}, {1, 1u}})) return false;
    if (!load(pipes_.moe_down_q8_0_grp,  "nemotron_h_moe", sizeof(PcNemotronMoe), {{0, 7u}, {1, 1u}})) return false;
    if (!load(pipes_.moe_combine,        "nemotron_h_moe", sizeof(PcNemotronMoe), {{0, 8u}, {1, 0u}})) return false;

    const uint32_t kv_i8 = cfg_.kv_int8 ? 1u : 0u;
    if (!load(pipes_.op_rmsnorm,   "nemotron_h_ops", sizeof(PcNemotronOps), {{0, 0u}, {1, kv_i8}})) return false;
    if (!load(pipes_.op_relu2,     "nemotron_h_ops", sizeof(PcNemotronOps), {{0, 1u}, {1, kv_i8}})) return false;
    if (!load(pipes_.op_add,       "nemotron_h_ops", sizeof(PcNemotronOps), {{0, 2u}, {1, kv_i8}})) return false;
    if (!load(pipes_.op_add2,      "nemotron_h_ops", sizeof(PcNemotronOps), {{0, 3u}, {1, kv_i8}})) return false;
    if (!load(pipes_.op_kv_write,  "nemotron_h_ops", sizeof(PcNemotronOps), {{0, 4u}, {1, kv_i8}})) return false;
    if (!load(pipes_.op_nope_attn, "nemotron_h_ops", sizeof(PcNemotronOps), {{0, 5u}, {1, kv_i8}})) return false;

    return true;
#endif
}

bool NemotronHRunner::alloc_scratch(std::string* err) {
#if !STRIX_HAS_VULKAN
    if (err) *err = "Vulkan backend disabled";
    return false;
#else
    const size_t mb   = static_cast<size_t>(cfg_.max_batch);
    const size_t D    = static_cast<size_t>(cfg_.d_model);
    const size_t topk = static_cast<size_t>(std::max<int32_t>(1, cfg_.n_experts_used));
    const size_t F    = static_cast<size_t>(std::max<int32_t>(32, cfg_.moe_ffn));
    const size_t SF   = static_cast<size_t>(std::max<int32_t>(32, cfg_.shared_ffn));
    const size_t max_q8_k = std::max<size_t>({D, static_cast<size_t>(cfg_.ssm_d_inner), SF,
                                              static_cast<size_t>(cfg_.n_heads) * static_cast<size_t>(cfg_.head_dim),
                                              topk * F});

    sc_.state_arena.init(&rt_, 256ULL * 1024ULL * 1024ULL, /*host_cached=*/false, /*device_only=*/false);

    auto alloc_z = [&](size_t bytes) { return sc_.state_arena.alloc_zeroed(std::max<size_t>(bytes, 256u)); };
    auto alloc_h = [&](size_t bytes) { return sc_.state_arena.alloc_host_zeroed(std::max<size_t>(bytes, 256u)); };

    sc_.step_ctrl = alloc_h(sizeof(StepControlBlock));
    sc_.x_res     = alloc_h(mb * D * sizeof(float));
    sc_.norm_out  = alloc_z(mb * D * sizeof(float));
    sc_.q8_q      = alloc_z(mb * max_q8_k);
    sc_.q8_ds     = alloc_z(mb * (max_q8_k / 32u) * 8u);

    // Mamba-2
    const size_t conv_dim = static_cast<size_t>(cfg_.ssm_conv_dim());
    const size_t in_dim   = static_cast<size_t>(cfg_.ssm_in_proj_dim());
    const size_t d_inner  = static_cast<size_t>(cfg_.ssm_d_inner);
    const size_t d_state  = static_cast<size_t>(cfg_.ssm_d_state);
    sc_.zx_bc_dt = alloc_z(mb * in_dim * sizeof(float));
    sc_.conv_out = alloc_z(mb * conv_dim * sizeof(float));
    sc_.mamba_y  = alloc_z(mb * d_inner * sizeof(float));
    sc_.proj_out = alloc_z(mb * D * sizeof(float));

    sc_.conv_state.resize(static_cast<size_t>(cfg_.n_mamba_layers));
    sc_.ssm_state.resize(static_cast<size_t>(cfg_.n_mamba_layers));
    for (int32_t i = 0; i < cfg_.n_mamba_layers; ++i) {
        sc_.conv_state[i] = alloc_z(static_cast<size_t>(cfg_.ssm_d_conv - 1) * conv_dim * sizeof(float));
        sc_.ssm_state[i]  = alloc_z(d_inner * d_state * sizeof(float));
    }

    // MoE
    const size_t n_exp = static_cast<size_t>(std::max<int32_t>(1, cfg_.n_experts));
    sc_.router_logits = alloc_z(mb * n_exp * sizeof(float));
    sc_.topk_ids      = alloc_z(mb * topk * sizeof(uint32_t));
    sc_.topk_weights  = alloc_z(mb * topk * sizeof(float));
    sc_.moe_act          = alloc_z(mb * topk * F * sizeof(float));
    sc_.moe_down_buf     = alloc_z(mb * topk * D * sizeof(float));
    sc_.moe_out          = alloc_z(mb * D * sizeof(float));
    sc_.moe_group_exp    = alloc_z(n_exp * sizeof(uint32_t));
    sc_.moe_group_start  = alloc_z(n_exp * sizeof(uint32_t));
    sc_.moe_group_count  = alloc_z(n_exp * sizeof(uint32_t));
    sc_.moe_sorted_pairs = alloc_z(mb * topk * sizeof(uint32_t));
    sc_.moe_sorted_toks  = alloc_z(mb * topk * sizeof(uint32_t));
    sc_.moe_indirect_cmd = alloc_z(8u * sizeof(uint32_t));
    sc_.sh_act           = alloc_z(mb * SF * sizeof(float));
    sc_.sh_q8_q          = alloc_z(mb * SF);
    sc_.sh_q8_ds         = alloc_z(mb * (SF / 32u) * 8u);
    sc_.sh_out           = alloc_z(mb * D * sizeof(float));

    // Attention & KV cache
    const size_t q_dim  = static_cast<size_t>(cfg_.n_heads) * static_cast<size_t>(cfg_.head_dim);
    const size_t kv_h   = static_cast<size_t>(std::max<int32_t>(1, cfg_.attn_kv_heads()));
    const size_t kv_dim = kv_h * static_cast<size_t>(cfg_.head_dim);
    sc_.attn_q   = alloc_z(mb * q_dim * sizeof(float));
    sc_.attn_k   = alloc_z(mb * kv_dim * sizeof(float));
    sc_.attn_v   = alloc_z(mb * kv_dim * sizeof(float));
    sc_.attn_out = alloc_z(mb * q_dim * sizeof(float));

    sc_.k_cache.resize(static_cast<size_t>(cfg_.n_attn_layers));
    sc_.v_cache.resize(static_cast<size_t>(cfg_.n_attn_layers));
    if (cfg_.kv_int8) {
        sc_.k_scale.resize(static_cast<size_t>(cfg_.n_attn_layers));
        sc_.v_scale.resize(static_cast<size_t>(cfg_.n_attn_layers));
    }
    const size_t kv_elem_sz = cfg_.kv_int8 ? 1u : 2u;
    const size_t kv_bytes   = static_cast<size_t>(cfg_.max_seq_len) * kv_dim * kv_elem_sz;
    const size_t sc_bytes   = static_cast<size_t>(cfg_.max_seq_len) * kv_h * sizeof(float);
    for (int32_t i = 0; i < cfg_.n_attn_layers; ++i) {
        sc_.k_cache[i] = alloc_z(kv_bytes);
        sc_.v_cache[i] = alloc_z(kv_bytes);
        if (cfg_.kv_int8) {
            sc_.k_scale[i] = alloc_z(sc_bytes);
            sc_.v_scale[i] = alloc_z(sc_bytes);
        }
    }

    // Output logits & argmax (host-visible for zero-copy CPU readback)
    sc_.logits     = alloc_h(static_cast<size_t>(cfg_.vocab_size) * sizeof(float));
    sc_.argmax_out = alloc_h(sizeof(uint32_t));
    sc_.argmax_val = alloc_h(sizeof(float));

    if (!sc_.x_res.valid() || !sc_.logits.valid() || !sc_.argmax_out.valid() || !sc_.step_ctrl.valid()) {
        if (err) *err = "Failed to allocate NemotronH Vulkan scratch buffers";
        return false;
    }
    return true;
#endif
}

bool NemotronHRunner::init(const NemotronHLoadOptions& opts,
                           const std::string& gguf_path,
                           std::string* err) {
    destroy();
    opts_ = opts;
#if !STRIX_HAS_VULKAN
    (void)gguf_path;
    if (err) *err = "NemotronHRunner requires Vulkan backend (STRIX_HAS_VULKAN=1)";
    return false;
#else
    const double t0 = now_ms();
    if (!archive_.open(gguf_path, err)) return false;
    if (!NemotronHConfig::from_archive(archive_, opts.max_seq_len, opts.max_batch, opts.use_int8_kv, cfg_, err)) {
        return false;
    }
    if (!tokenizer_.init(archive_, err)) return false;
    if (!rt_.init(opts.device_ordinal, err)) return false;
    if (!init_pipelines(opts.shader_dir, err)) return false;

    weight_arena_.init(&rt_, 1024ULL * 1024ULL * 1024ULL, /*host_cached=*/false, /*device_only=*/!rt_.caps().has_large_rebar_uma);

    auto upload_tensor = [&](const std::string& name, bool required, TensorRef& out) -> bool {
        const auto* ti = archive_.find_tensor(name);
        if (!ti) {
            if (required) {
                if (err) *err = "Missing required Nemotron-H GGUF tensor: " + name;
                return false;
            }
            out = {};
            return true;
        }
        VkBufferRef ref = weight_arena_.alloc_copy(ti->host_ptr, ti->byte_size, 256);
        if (!ref.valid()) {
            if (err) *err = "Failed to upload tensor to GPU: " + name;
            return false;
        }
        out.bda      = ref.bda;
        out.host_ptr = ref.host_ptr;
        out.type     = ti->type;
        out.bytes    = ti->byte_size;
        for (int d = 0; d < 4; ++d) out.ne[d] = static_cast<uint32_t>(ti->ne[d]);
        return true;
    };

    const auto* emb_ti = archive_.find_tensor("token_embd.weight");
    if (!emb_ti) {
        if (err) *err = "Missing required GGUF tensor: token_embd.weight";
        return false;
    }
    tok_embd_host_ptr_ = emb_ti->host_ptr;
    tok_embd_type_     = emb_ti->type;

    if (!upload_tensor("output_norm.weight", true, output_norm_)) return false;
    if (!upload_tensor("output.weight", true, output_)) return false;

    layers_.resize(static_cast<size_t>(cfg_.n_layers));
    for (int32_t il = 0; il < cfg_.n_layers; ++il) {
        auto& lw = layers_[il];
        lw.layer_idx  = il;
        lw.kind       = cfg_.layer_kind[il];
        lw.mamba_slot = cfg_.mamba_slot[il];
        lw.attn_slot  = cfg_.attn_slot[il];
        const std::string pfx = "blk." + std::to_string(il) + ".";

        if (!upload_tensor(pfx + "attn_norm.weight", true, lw.attn_norm)) return false;

        if (lw.kind == NemotronHLayerKind::Mamba2) {
            if (!upload_tensor(pfx + "ssm_in.weight",     true, lw.ssm_in)) return false;
            if (!upload_tensor(pfx + "ssm_out.weight",    true, lw.ssm_out)) return false;
            if (!upload_tensor(pfx + "ssm_conv1d.weight", true, lw.ssm_conv1d_w)) return false;
            if (!upload_tensor(pfx + "ssm_conv1d.bias",   true, lw.ssm_conv1d_b)) return false;
            if (!upload_tensor(pfx + "ssm_a",             true, lw.ssm_a)) return false;
            if (!upload_tensor(pfx + "ssm_d",             true, lw.ssm_d)) return false;
            if (!upload_tensor(pfx + "ssm_dt.bias",       true, lw.ssm_dt_b)) return false;
            if (!upload_tensor(pfx + "ssm_norm.weight",   true, lw.ssm_norm)) return false;
        } else if (lw.kind == NemotronHLayerKind::MoeFfn) {
            if (!upload_tensor(pfx + "ffn_gate_inp.weight",   true,  lw.ffn_gate_inp)) return false;
            if (!upload_tensor(pfx + "exp_probs_b.bias",      false, lw.exp_probs_b)) return false;
            if (!upload_tensor(pfx + "ffn_up_exps.weight",    true,  lw.ffn_up_exps)) return false;
            if (!upload_tensor(pfx + "ffn_down_exps.weight",  true,  lw.ffn_down_exps)) return false;
            if (!upload_tensor(pfx + "ffn_up_shexp.weight",   false, lw.ffn_up_shexp)) return false;
            if (!upload_tensor(pfx + "ffn_down_shexp.weight", false, lw.ffn_down_shexp)) return false;
            lw.up_exp_stride   = lw.ffn_up_exps.bytes / static_cast<uint64_t>(std::max<uint32_t>(1u, lw.ffn_up_exps.ne[2]));
            lw.down_exp_stride = lw.ffn_down_exps.bytes / static_cast<uint64_t>(std::max<uint32_t>(1u, lw.ffn_down_exps.ne[2]));
        } else if (lw.kind == NemotronHLayerKind::DenseFfn) {
            if (!upload_tensor(pfx + "ffn_up.weight",   true, lw.ffn_up_dense)) return false;
            if (!upload_tensor(pfx + "ffn_down.weight", true, lw.ffn_down_dense)) return false;
        } else if (lw.kind == NemotronHLayerKind::Attention) {
            if (!upload_tensor(pfx + "attn_q.weight",      true, lw.attn_q)) return false;
            if (!upload_tensor(pfx + "attn_k.weight",      true, lw.attn_k)) return false;
            if (!upload_tensor(pfx + "attn_v.weight",      true, lw.attn_v)) return false;
            if (!upload_tensor(pfx + "attn_output.weight", true, lw.attn_output)) return false;
        }
    }

    rt_.release_staging_buffer();

    if (!alloc_scratch(err)) return false;

    work_cb_   = rt_.alloc_command_buffer();
    single_cb_ = rt_.alloc_command_buffer();
    if (work_cb_ == VK_NULL_HANDLE || single_cb_ == VK_NULL_HANDLE) {
        if (err) *err = "Failed to allocate Vulkan command buffers for NemotronHRunner";
        return false;
    }

    if (!record_single_cb(err)) return false;

    initialized_ = true;
    cur_pos_     = 0;

    std::printf(
        "[nemotron-h] Loaded %s (%s) in %.2fs | layers=%d (Mamba2=%d, MoE=%d, Dense=%d, Attn=%d) "
        "d_model=%d vocab=%d experts=%d/%d kv=%s ctx=%d batch=%d | weights=%.2f GiB state=%.1f MiB | GPU=%s\n",
        cfg_.model_name.c_str(), cfg_.arch_name.c_str(), (now_ms() - t0) / 1000.0,
        cfg_.n_layers, cfg_.n_mamba_layers, cfg_.n_moe_layers, cfg_.n_dense_layers, cfg_.n_attn_layers,
        cfg_.d_model, cfg_.vocab_size, cfg_.n_experts_used, cfg_.n_experts,
        cfg_.kv_int8 ? "INT8" : "FP16", cfg_.max_seq_len, cfg_.max_batch,
        static_cast<double>(weight_arena_.total_allocated_bytes()) / (1024.0 * 1024.0 * 1024.0),
        static_cast<double>(sc_.state_arena.total_allocated_bytes()) / (1024.0 * 1024.0),
        rt_.caps().device_name.c_str());
    std::fflush(stdout);
    return true;
#endif
}

void NemotronHRunner::reset() {
#if STRIX_HAS_VULKAN
    if (!initialized_ || rt_.is_device_lost()) return;
    std::vector<VkBufferRef> to_zero;
    to_zero.reserve(sc_.conv_state.size() + sc_.ssm_state.size());
    for (const auto& r : sc_.conv_state) to_zero.push_back(r);
    for (const auto& r : sc_.ssm_state)  to_zero.push_back(r);
    rt_.zero_buffers(to_zero.data(), to_zero.size());
#endif
    cur_pos_ = 0;
}

// ============================================================================
// Vulkan Command Recording
// ============================================================================

void NemotronHRunner::cmd_quant_q8(VkCommandBuffer cb, uint64_t x_f32, uint64_t q_bda,
                                   uint64_t ds_bda, uint32_t k, uint32_t batch) {
#if STRIX_HAS_VULKAN
    PcQuantQ8 pc{x_f32, q_bda, ds_bda, k, batch};
    const uint32_t total_blk = batch * (k >> 5);
    rt_.cmd_dispatch(cb, pipes_.quantize_q8_1, &pc, sizeof(pc), (total_blk + 31u) >> 5);
    rt_.cmd_barrier_compute(cb);
#else
    (void)cb; (void)x_f32; (void)q_bda; (void)ds_bda; (void)k; (void)batch;
#endif
}

void NemotronHRunner::cmd_linear(VkCommandBuffer cb, const TensorRef& w,
                                 uint64_t x_f32, uint64_t x_q8_q, uint64_t x_q8_ds,
                                 uint64_t y_f32, uint32_t batch, bool prefer_dp4a, bool x_already_q8) {
#if !STRIX_HAS_VULKAN
    (void)cb; (void)w; (void)x_f32; (void)x_q8_q; (void)x_q8_ds; (void)y_f32;
    (void)batch; (void)prefer_dp4a; (void)x_already_q8;
#else
    const uint32_t K = w.in_dim();
    const uint32_t N = w.out_dim();
    if (w.bda == 0ul || y_f32 == 0ul || batch == 0u || K == 0u || N == 0u) return;

    const bool has_dp4a = rt_.caps().has_dp4a && (x_q8_q != 0ul) && (x_q8_ds != 0ul) && ((K & 31u) == 0u);
    const bool has_wmma = rt_.caps().has_coop_matrix_f16 && (x_f32 != 0ul);

    // Cooperative Matrix FP16 WMMA for prefill batches >= 16
    if (has_wmma && batch >= 16u) {
        const VkComputePipeline* wp = nullptr;
        if (w.type == GgmlType::Q5_0 && ((K & 31u) == 0u) && pipes_.gemm_wmma_q5_0.valid())  wp = &pipes_.gemm_wmma_q5_0;
        if (w.type == GgmlType::Q8_0 && ((K & 31u) == 0u) && pipes_.gemm_wmma_q8_0.valid())  wp = &pipes_.gemm_wmma_q8_0;
        if (w.type == GgmlType::Q4_K && ((K & 255u) == 0u) && pipes_.gemm_wmma_q4_k.valid()) wp = &pipes_.gemm_wmma_q4_k;
        if (w.type == GgmlType::Q5_K && ((K & 255u) == 0u) && pipes_.gemm_wmma_q5_k.valid()) wp = &pipes_.gemm_wmma_q5_k;
        if (w.type == GgmlType::Q6_K && ((K & 255u) == 0u) && pipes_.gemm_wmma_q6_k.valid()) wp = &pipes_.gemm_wmma_q6_k;
        if (wp) {
            PcGemvQ pc{w.bda, x_f32, 0ul, y_f32, K, N, batch, 0u};
            rt_.cmd_dispatch(cb, *wp, &pc, sizeof(pc), (batch + 63u) >> 6, (N + 127u) >> 7, 1u);
            return;
        }
    }

    // F32 / BF16 dense projections (e.g. ffn_gate_inp router)
    if (w.type == GgmlType::F32 || w.type == GgmlType::BF16) {
        if (x_f32 == 0ul) return;
        const auto* parr = (w.type == GgmlType::BF16) ? pipes_.gemv_bf16 : pipes_.gemv_f32;
        const uint32_t gx = (w.type == GgmlType::BF16) ? ((N + 3u) >> 2) : ((N + 1u) >> 1);
        for (uint32_t b0 = 0; b0 < batch; b0 += 8u) {
            const uint32_t nb = std::min(8u, batch - b0);
            const uint32_t pi = (nb == 1u) ? 0u : ((nb <= 4u) ? 1u : 2u);
            PcGemvF pc{w.bda, x_f32 + uint64_t(b0) * K * 4ul, y_f32 + uint64_t(b0) * N * 4ul, K, N, nb, 0u};
            rt_.cmd_dispatch(cb, parr[pi], &pc, sizeof(pc), gx);
        }
        return;
    }

    // Quantized GEMV (Q5_0, Q8_0, Q4_K, Q5_K, Q6_K)
    const bool use_dp4a = has_dp4a &&
        (w.type == GgmlType::Q4_K || w.type == GgmlType::Q5_K || w.type == GgmlType::Q6_K ||
         x_f32 == 0ul || prefer_dp4a);

    if (use_dp4a && !x_already_q8 && x_f32 != 0ul) {
        cmd_quant_q8(cb, x_f32, x_q8_q, x_q8_ds, K, batch);
    }

    const VkComputePipeline* parr = nullptr;
    bool use_2d_grid = false;
    if (w.type == GgmlType::Q5_0) {
        parr = use_dp4a ? pipes_.gemv_q5_0_dp4a : pipes_.gemv_q5_0_fp32;
        use_2d_grid = true;
    } else if (w.type == GgmlType::Q8_0) {
        parr = use_dp4a ? pipes_.gemv_q8_0_dp4a : pipes_.gemv_q8_0_fp32;
    } else if (w.type == GgmlType::Q4_K) {
        parr = pipes_.gemv_q4_k_dp4a;
    } else if (w.type == GgmlType::Q5_K) {
        parr = pipes_.gemv_q5_k_dp4a;
    } else if (w.type == GgmlType::Q6_K) {
        parr = pipes_.gemv_q6_k_dp4a;
        use_2d_grid = true;
    }
    if (!parr) return;

    const uint32_t wg_total = (N + 3u) >> 2;
    const uint32_t gx = use_2d_grid ? std::min(wg_total, 32768u) : wg_total;
    const uint32_t gy = use_2d_grid ? ((wg_total + 32767u) / 32768u) : 1u;

    for (uint32_t b0 = 0; b0 < batch; b0 += 8u) {
        const uint32_t nb = std::min(8u, batch - b0);
        const uint32_t pi = (nb == 1u) ? 0u : ((nb <= 4u) ? 1u : 2u);
        PcGemvQ pc{
            w.bda,
            use_dp4a ? (x_q8_q  + uint64_t(b0) * K)               : (x_f32 + uint64_t(b0) * K * 4ul),
            use_dp4a ? (x_q8_ds + uint64_t(b0) * (K >> 5) * 8ul)  : 0ul,
            y_f32 + uint64_t(b0) * N * 4ul,
            K, N, nb, 0u
        };
        rt_.cmd_dispatch(cb, parr[pi], &pc, sizeof(pc), gx, gy, 1u);
    }
#endif
}

void NemotronHRunner::cmd_record_layer(VkCommandBuffer cb, const LayerWeights& lw,
                                       uint32_t start_pos, uint32_t batch, bool use_ctrl) {
#if !STRIX_HAS_VULKAN
    (void)cb; (void)lw; (void)start_pos; (void)batch; (void)use_ctrl;
#else
    const uint32_t D = static_cast<uint32_t>(cfg_.d_model);
    const bool allow_dp4a = rt_.caps().has_dp4a && parse_env_bool("STRIX_NEMOTRON_DP4A", true);
    const bool q8_dp4a_b1 = allow_dp4a && parse_env_bool("STRIX_NEMOTRON_Q8_DP4A_B1", true);

    // 1. Pre-layer RMSNorm: sc_.x_res -> sc_.norm_out
    {
        PcNemotronOps pc{};
        pc.a_addr = sc_.x_res.bda;
        pc.b_addr = lw.attn_norm.bda;
        pc.c_addr = sc_.norm_out.bda;
        pc.p0     = D;
        pc.p1     = batch;
        pc.f0     = cfg_.rms_eps;
        rt_.cmd_dispatch(cb, pipes_.op_rmsnorm, &pc, sizeof(pc), batch);
        rt_.cmd_barrier_compute(cb);
    }

    if (lw.kind == NemotronHLayerKind::Mamba2) {
        const uint32_t d_inner     = static_cast<uint32_t>(cfg_.ssm_d_inner);
        const uint32_t n_head      = static_cast<uint32_t>(cfg_.ssm_n_head);
        const uint32_t d_state     = static_cast<uint32_t>(cfg_.ssm_d_state);
        const uint32_t n_group     = static_cast<uint32_t>(cfg_.ssm_n_group);
        const uint32_t conv_dim    = static_cast<uint32_t>(cfg_.ssm_conv_dim());
        const uint32_t in_proj_dim = static_cast<uint32_t>(cfg_.ssm_in_proj_dim());

        // ssm_in: [batch, D] -> [batch, in_proj_dim]
        cmd_linear(cb, lw.ssm_in, sc_.norm_out.bda, sc_.q8_q.bda, sc_.q8_ds.bda,
                   sc_.zx_bc_dt.bda, batch, allow_dp4a, false);
        rt_.cmd_barrier_compute(cb);

        // Mode 0: causal conv1d + bias + SiLU + update conv_state
        {
            PcMamba2 pc{};
            pc.a_addr = sc_.zx_bc_dt.bda;
            pc.b_addr = sc_.conv_state[lw.mamba_slot].bda;
            pc.c_addr = lw.ssm_conv1d_w.bda;
            pc.d_addr = lw.ssm_conv1d_b.bda;
            pc.e_addr = sc_.conv_out.bda;
            pc.batch  = batch;
            pc.p0     = conv_dim;
            pc.p1     = in_proj_dim;
            pc.p2     = d_inner;
            pc.p3     = static_cast<uint32_t>(cfg_.ssm_d_conv);
            rt_.cmd_dispatch(cb, pipes_.mamba_conv1d, &pc, sizeof(pc), (conv_dim + 127u) >> 7);
            rt_.cmd_barrier_compute(cb);
        }

        // Mode 1: Mamba-2 SSM scan + D*x skip + * silu(z)
        {
            PcMamba2 pc{};
            pc.a_addr = sc_.conv_out.bda;
            pc.b_addr = sc_.zx_bc_dt.bda;
            pc.c_addr = sc_.ssm_state[lw.mamba_slot].bda;
            pc.d_addr = lw.ssm_a.bda;
            pc.e_addr = lw.ssm_d.bda;
            pc.f_addr = lw.ssm_dt_b.bda;
            pc.g_addr = sc_.mamba_y.bda;
            pc.batch  = batch;
            pc.p0     = d_inner;
            pc.p1     = n_head;
            pc.p2     = d_state;
            pc.p3     = n_group;
            pc.p4     = in_proj_dim;
            rt_.cmd_dispatch(cb, pipes_.mamba_ssm_scan, &pc, sizeof(pc), d_inner);
            rt_.cmd_barrier_compute(cb);
        }

        // Mode 2: Grouped RMSNorm over [batch, n_group, d_inner/n_group]
        {
            PcMamba2 pc{};
            pc.a_addr = sc_.mamba_y.bda;
            pc.b_addr = lw.ssm_norm.bda;
            pc.c_addr = sc_.mamba_y.bda;
            pc.batch  = batch;
            pc.p0     = n_group;
            pc.p1     = d_inner / n_group;
            pc.eps    = cfg_.rms_eps;
            rt_.cmd_dispatch(cb, pipes_.mamba_group_norm, &pc, sizeof(pc), batch * n_group);
            rt_.cmd_barrier_compute(cb);
        }

        // ssm_out: [batch, d_inner] -> [batch, D]
        const bool out_dp4a = (batch > 1u) ? allow_dp4a : (lw.ssm_out.type != GgmlType::Q8_0 ? allow_dp4a : q8_dp4a_b1);
        cmd_linear(cb, lw.ssm_out, sc_.mamba_y.bda, sc_.q8_q.bda, sc_.q8_ds.bda,
                   sc_.proj_out.bda, batch, out_dp4a, false);
        rt_.cmd_barrier_compute(cb);

        // Residual add: x_res += proj_out
        {
            PcNemotronOps pc{};
            pc.a_addr = sc_.x_res.bda;
            pc.b_addr = sc_.proj_out.bda;
            pc.p0     = batch * D;
            rt_.cmd_dispatch(cb, pipes_.op_add, &pc, sizeof(pc), (batch * D + 127u) >> 7);
            rt_.cmd_barrier_compute(cb);
        }
        return;
    }

    if (lw.kind == NemotronHLayerKind::MoeFfn) {
        const uint32_t F    = static_cast<uint32_t>(cfg_.moe_ffn);
        const uint32_t SF   = static_cast<uint32_t>(cfg_.shared_ffn);
        const uint32_t nexp = static_cast<uint32_t>(cfg_.n_experts);
        const uint32_t topk = static_cast<uint32_t>(cfg_.n_experts_used);

        // 1. Router projection (strictly F32)
        cmd_linear(cb, lw.ffn_gate_inp, sc_.norm_out.bda, 0ul, 0ul,
                   sc_.router_logits.bda, batch, false, false);

        // Quantize norm_out -> Q8_1 ONCE for routed up_exps (Q5_0 DP4A) + shared up_shexp (if DP4A)
        if (allow_dp4a) {
            cmd_quant_q8(cb, sc_.norm_out.bda, sc_.q8_q.bda, sc_.q8_ds.bda, D, batch);
        } else {
            rt_.cmd_barrier_compute(cb);
        }

        // 2. Router Sigmoid + exp_probs_b top-K + renorm * scale
        {
            PcNemotronMoe pc{};
            pc.a_addr    = sc_.router_logits.bda;
            pc.b_addr    = lw.exp_probs_b.valid() ? lw.exp_probs_b.bda : 0ul;
            pc.c_addr    = sc_.topk_ids.bda;
            pc.d_addr    = sc_.topk_weights.bda;
            pc.batch     = batch;
            pc.n_experts = nexp;
            pc.top_k     = topk;
            pc.w_scale   = cfg_.expert_weights_scale;
            pc.flags     = cfg_.expert_weights_norm ? 1u : 0u;
            rt_.cmd_dispatch(cb, pipes_.moe_router, &pc, sizeof(pc), batch);
        }

        // Overlap shared expert up projection alongside router!
        const bool has_shared = lw.ffn_up_shexp.valid() && lw.ffn_down_shexp.valid();
        if (has_shared) {
            const bool sh_dp4a = (batch > 1u) ? allow_dp4a : q8_dp4a_b1;
            cmd_linear(cb, lw.ffn_up_shexp, sc_.norm_out.bda, sc_.q8_q.bda, sc_.q8_ds.bda,
                       sc_.sh_act.bda, batch, sh_dp4a, /*x_already_q8=*/allow_dp4a);
        }
        rt_.cmd_barrier_compute(cb);

        // 3. Routed experts: Token-Grouped 8-tok/tile DP4A for batch > 1, direct fused B=1 path for batch == 1!
        const bool use_grouped = (batch > 1u) && allow_dp4a;
        const bool down_is_q5  = (lw.ffn_down_exps.type == GgmlType::Q5_0);

        if (use_grouped) {
            // 3a. GPU expert histogram + sorted_pairs + VkDispatchIndirectCommand (overlapped with sh_act ReLU^2!)
            {
                PcNemotronMoe pc{};
                pc.a_addr    = sc_.topk_ids.bda;
                pc.b_addr    = sc_.moe_group_exp.bda;
                pc.c_addr    = sc_.moe_group_start.bda;
                pc.d_addr    = sc_.moe_group_count.bda;
                pc.e_addr    = sc_.moe_sorted_pairs.bda;
                pc.f_addr    = sc_.moe_sorted_toks.bda;
                pc.g_addr    = sc_.moe_indirect_cmd.bda;
                pc.K         = F;
                pc.N         = D;
                pc.batch     = batch;
                pc.n_experts = nexp;
                pc.top_k     = topk;
                rt_.cmd_dispatch(cb, pipes_.moe_group_sort, &pc, sizeof(pc), 1u);
            }
            if (has_shared) {
                PcNemotronOps pc{};
                pc.a_addr = sc_.sh_act.bda;
                pc.p0     = batch * SF;
                rt_.cmd_dispatch(cb, pipes_.op_relu2, &pc, sizeof(pc), (batch * SF + 127u) >> 7);
            }
            rt_.cmd_barrier_compute(cb);

            // 3b. Token-grouped up_exps (Q5_0 DP4A, 8 tokens sharing each expert weight row) + ReLU^2
            {
                PcNemotronMoe pc{};
                pc.a_addr     = lw.ffn_up_exps.bda;
                pc.b_addr     = sc_.q8_q.bda;
                pc.c_addr     = sc_.q8_ds.bda;
                pc.d_addr     = sc_.moe_group_exp.bda;
                pc.e_addr     = sc_.moe_group_start.bda;
                pc.f_addr     = sc_.moe_group_count.bda;
                pc.g_addr     = sc_.moe_sorted_pairs.bda;
                pc.h_addr     = sc_.moe_act.bda;
                pc.exp_stride = lw.up_exp_stride;
                pc.K          = D;
                pc.N          = F;
                pc.batch      = batch;
                pc.n_experts  = nexp;
                pc.top_k      = topk;
                rt_.cmd_dispatch_indirect(cb, pipes_.moe_up_q5_0_grp, &pc, sizeof(pc),
                                          sc_.moe_indirect_cmd.buffer, sc_.moe_indirect_cmd.offset + 0u);
            }
            // Overlap shared expert down WMMA alongside grouped routed up! (WMMA uses sh_act FP32, doesn't touch q8!)
            const bool sh_wmma = has_shared && rt_.caps().has_coop_matrix_f16 && (batch >= 16u);
            if (sh_wmma) {
                cmd_linear(cb, lw.ffn_down_shexp, sc_.sh_act.bda, 0ul, 0ul, sc_.sh_out.bda, batch, false, false);
            }
            rt_.cmd_barrier_compute(cb);

            // 3c. Quantize moe_act [batch * topk, F] -> Q8_1, then token-grouped down_exps
            cmd_quant_q8(cb, sc_.moe_act.bda, sc_.q8_q.bda, sc_.q8_ds.bda, F, batch * topk);
            {
                PcNemotronMoe pc{};
                pc.a_addr     = lw.ffn_down_exps.bda;
                pc.b_addr     = sc_.q8_q.bda;
                pc.c_addr     = sc_.q8_ds.bda;
                pc.d_addr     = sc_.moe_group_exp.bda;
                pc.e_addr     = sc_.moe_group_start.bda;
                pc.f_addr     = sc_.moe_group_count.bda;
                pc.g_addr     = sc_.moe_sorted_pairs.bda;
                pc.h_addr     = sc_.moe_down_buf.bda;
                pc.exp_stride = lw.down_exp_stride;
                pc.K          = F;
                pc.N          = D;
                pc.batch      = batch;
                pc.n_experts  = nexp;
                pc.top_k      = topk;
                const auto& pipe = down_is_q5 ? pipes_.moe_down_q5_0_grp : pipes_.moe_down_q8_0_grp;
                rt_.cmd_dispatch_indirect(cb, pipe, &pc, sizeof(pc),
                                          sc_.moe_indirect_cmd.buffer, sc_.moe_indirect_cmd.offset + 16u);
            }
            rt_.cmd_barrier_compute(cb);

            // 3d. Weighted combine over top_k + non-WMMA shared down if batch < 16
            {
                PcNemotronMoe pc{};
                pc.a_addr = sc_.moe_down_buf.bda;
                pc.b_addr = sc_.topk_weights.bda;
                pc.c_addr = sc_.moe_out.bda;
                pc.K      = D;
                pc.batch  = batch;
                pc.top_k  = topk;
                rt_.cmd_dispatch(cb, pipes_.moe_combine, &pc, sizeof(pc), (batch * D + 127u) >> 7);
            }
            if (has_shared && !sh_wmma) {
                cmd_linear(cb, lw.ffn_down_shexp, sc_.sh_act.bda, sc_.q8_q.bda, sc_.q8_ds.bda,
                           sc_.sh_out.bda, batch, allow_dp4a, false);
            }
            rt_.cmd_barrier_compute(cb);
        } else {
            // Fast B==1 fused path (no grouping overhead, zero moe_down_buf traffic!)
            {
                PcNemotronMoe pc{};
                pc.a_addr     = lw.ffn_up_exps.bda;
                pc.b_addr     = allow_dp4a ? sc_.q8_q.bda  : sc_.norm_out.bda;
                pc.c_addr     = allow_dp4a ? sc_.q8_ds.bda : 0ul;
                pc.d_addr     = sc_.topk_ids.bda;
                pc.e_addr     = sc_.moe_act.bda;
                pc.exp_stride = lw.up_exp_stride;
                pc.K          = D;
                pc.N          = F;
                pc.batch      = batch;
                pc.n_experts  = nexp;
                pc.top_k      = topk;
                const auto& pipe = allow_dp4a ? pipes_.moe_up_q5_0_dp4a : pipes_.moe_up_q5_0_fp32;
                rt_.cmd_dispatch(cb, pipe, &pc, sizeof(pc), (F + 3u) >> 2, topk, batch);
            }
            if (has_shared) {
                PcNemotronOps pc{};
                pc.a_addr = sc_.sh_act.bda;
                pc.p0     = batch * SF;
                rt_.cmd_dispatch(cb, pipes_.op_relu2, &pc, sizeof(pc), (batch * SF + 127u) >> 7);
            }
            rt_.cmd_barrier_compute(cb);

            const bool down_dp4a    = allow_dp4a && (down_is_q5 || batch > 1u || q8_dp4a_b1);
            const bool sh_down_dp4a = has_shared && ((batch > 1u) ? (allow_dp4a && batch < 16u) : q8_dp4a_b1);
            // Quantize moe_act and sh_act in parallel (disjoint q8 buffers -> single barrier!)
            if (down_dp4a) {
                PcQuantQ8 pc{sc_.moe_act.bda, sc_.q8_q.bda, sc_.q8_ds.bda, F, batch * topk};
                const uint32_t total_blk = batch * topk * (F >> 5);
                rt_.cmd_dispatch(cb, pipes_.quantize_q8_1, &pc, sizeof(pc), (total_blk + 31u) >> 5);
            }
            if (sh_down_dp4a) {
                PcQuantQ8 pc{sc_.sh_act.bda, sc_.sh_q8_q.bda, sc_.sh_q8_ds.bda, SF, batch};
                const uint32_t total_blk = batch * (SF >> 5);
                rt_.cmd_dispatch(cb, pipes_.quantize_q8_1, &pc, sizeof(pc), (total_blk + 31u) >> 5);
            }
            if (down_dp4a || sh_down_dp4a) {
                rt_.cmd_barrier_compute(cb);
            }
            {
                PcNemotronMoe pc{};
                pc.a_addr     = lw.ffn_down_exps.bda;
                pc.b_addr     = down_dp4a ? sc_.q8_q.bda  : sc_.moe_act.bda;
                pc.c_addr     = down_dp4a ? sc_.q8_ds.bda : 0ul;
                pc.d_addr     = sc_.topk_ids.bda;
                pc.e_addr     = sc_.topk_weights.bda;
                pc.f_addr     = sc_.moe_out.bda;
                pc.exp_stride = lw.down_exp_stride;
                pc.K          = F;
                pc.N          = D;
                pc.batch      = batch;
                pc.n_experts  = nexp;
                pc.top_k      = topk;
                const auto& pipe = down_is_q5
                    ? (down_dp4a ? pipes_.moe_down_q5_0_dp4a : pipes_.moe_down_q5_0_fp32)
                    : (down_dp4a ? pipes_.moe_down_q8_0_dp4a : pipes_.moe_down_q8_0_fp32);
                rt_.cmd_dispatch(cb, pipe, &pc, sizeof(pc), (D + 3u) >> 2, 1u, batch);
            }
            if (has_shared) {
                cmd_linear(cb, lw.ffn_down_shexp, sc_.sh_act.bda, sc_.sh_q8_q.bda, sc_.sh_q8_ds.bda,
                           sc_.sh_out.bda, batch, sh_down_dp4a, /*x_already_q8=*/sh_down_dp4a);
            }
            rt_.cmd_barrier_compute(cb);
        }

        // 5. Residual add: x_res += moe_out (+ sh_out)
        {
            PcNemotronOps pc{};
            pc.a_addr = sc_.x_res.bda;
            pc.b_addr = sc_.moe_out.bda;
            pc.c_addr = has_shared ? sc_.sh_out.bda : 0ul;
            pc.p0     = batch * D;
            rt_.cmd_dispatch(cb, has_shared ? pipes_.op_add2 : pipes_.op_add, &pc, sizeof(pc), (batch * D + 127u) >> 7);
            rt_.cmd_barrier_compute(cb);
        }
        return;
    }

    if (lw.kind == NemotronHLayerKind::DenseFfn) {
        const uint32_t F = lw.ffn_up_dense.out_dim();
        cmd_linear(cb, lw.ffn_up_dense, sc_.norm_out.bda, sc_.q8_q.bda, sc_.q8_ds.bda,
                   sc_.sh_act.bda, batch, allow_dp4a, false);
        rt_.cmd_barrier_compute(cb);
        {
            PcNemotronOps pc{};
            pc.a_addr = sc_.sh_act.bda;
            pc.p0     = batch * F;
            rt_.cmd_dispatch(cb, pipes_.op_relu2, &pc, sizeof(pc), (batch * F + 127u) >> 7);
            rt_.cmd_barrier_compute(cb);
        }
        cmd_linear(cb, lw.ffn_down_dense, sc_.sh_act.bda, sc_.q8_q.bda, sc_.q8_ds.bda,
                   sc_.proj_out.bda, batch, allow_dp4a, false);
        rt_.cmd_barrier_compute(cb);
        {
            PcNemotronOps pc{};
            pc.a_addr = sc_.x_res.bda;
            pc.b_addr = sc_.proj_out.bda;
            pc.p0     = batch * D;
            rt_.cmd_dispatch(cb, pipes_.op_add, &pc, sizeof(pc), (batch * D + 127u) >> 7);
            rt_.cmd_barrier_compute(cb);
        }
        return;
    }

    if (lw.kind == NemotronHLayerKind::Attention) {
        const uint32_t n_heads    = static_cast<uint32_t>(cfg_.n_heads);
        const uint32_t n_kv_heads = static_cast<uint32_t>(cfg_.n_kv_heads_per_layer[lw.layer_idx]);
        const uint32_t head_dim   = static_cast<uint32_t>(cfg_.head_dim);
        const int32_t  slot       = lw.attn_slot;

        // Quantize norm_out once for Q/K/V if DP4A
        if (allow_dp4a) {
            cmd_quant_q8(cb, sc_.norm_out.bda, sc_.q8_q.bda, sc_.q8_ds.bda, D, batch);
        }
        const bool q_dp4a  = (batch > 1u) ? allow_dp4a : (lw.attn_q.type != GgmlType::Q8_0 ? allow_dp4a : q8_dp4a_b1);
        const bool kv_dp4a = (batch > 1u) ? allow_dp4a : q8_dp4a_b1;
        cmd_linear(cb, lw.attn_q, sc_.norm_out.bda, sc_.q8_q.bda, sc_.q8_ds.bda, sc_.attn_q.bda, batch, q_dp4a, allow_dp4a);
        cmd_linear(cb, lw.attn_k, sc_.norm_out.bda, sc_.q8_q.bda, sc_.q8_ds.bda, sc_.attn_k.bda, batch, kv_dp4a, allow_dp4a);
        cmd_linear(cb, lw.attn_v, sc_.norm_out.bda, sc_.q8_q.bda, sc_.q8_ds.bda, sc_.attn_v.bda, batch, kv_dp4a, allow_dp4a);
        rt_.cmd_barrier_compute(cb);

        // Write K/V into cache (FP16 or INT8)
        {
            PcNemotronOps pc{};
            pc.a_addr    = sc_.attn_k.bda;
            pc.b_addr    = sc_.attn_v.bda;
            pc.c_addr    = sc_.k_cache[slot].bda;
            pc.d_addr    = sc_.v_cache[slot].bda;
            pc.e_addr    = cfg_.kv_int8 ? sc_.k_scale[slot].bda : 0ul;
            pc.f_addr    = cfg_.kv_int8 ? sc_.v_scale[slot].bda : 0ul;
            pc.ctrl_addr = use_ctrl ? sc_.step_ctrl.bda : 0ul;
            pc.p0        = n_kv_heads;
            pc.p1        = batch;
            pc.p2        = head_dim;
            pc.p3        = start_pos;
            rt_.cmd_dispatch(cb, pipes_.op_kv_write, &pc, sizeof(pc), batch * n_kv_heads);
            rt_.cmd_barrier_compute(cb);
        }

        // Pure NoPE Causal GQA Attention (4-wave split-K online softmax)
        {
            PcNemotronOps pc{};
            pc.a_addr    = sc_.attn_q.bda;
            pc.b_addr    = sc_.k_cache[slot].bda;
            pc.c_addr    = sc_.v_cache[slot].bda;
            pc.d_addr    = cfg_.kv_int8 ? sc_.k_scale[slot].bda : 0ul;
            pc.e_addr    = cfg_.kv_int8 ? sc_.v_scale[slot].bda : 0ul;
            pc.f_addr    = sc_.attn_out.bda;
            pc.ctrl_addr = use_ctrl ? sc_.step_ctrl.bda : 0ul;
            pc.p0        = n_kv_heads;
            pc.p1        = n_heads;
            pc.p2        = head_dim;
            pc.p3        = start_pos;
            pc.f0        = 1.0f / std::sqrt(static_cast<float>(head_dim));
            rt_.cmd_dispatch(cb, pipes_.op_nope_attn, &pc, sizeof(pc), n_heads, batch, 1u);
            rt_.cmd_barrier_compute(cb);
        }

        // Output projection + residual add
        cmd_linear(cb, lw.attn_output, sc_.attn_out.bda, sc_.q8_q.bda, sc_.q8_ds.bda,
                   sc_.proj_out.bda, batch, allow_dp4a, false);
        rt_.cmd_barrier_compute(cb);

        {
            PcNemotronOps pc{};
            pc.a_addr = sc_.x_res.bda;
            pc.b_addr = sc_.proj_out.bda;
            pc.p0     = batch * D;
            rt_.cmd_dispatch(cb, pipes_.op_add, &pc, sizeof(pc), (batch * D + 127u) >> 7);
            rt_.cmd_barrier_compute(cb);
        }
    }
#endif
}

bool NemotronHRunner::record_single_cb(std::string* err) {
#if !STRIX_HAS_VULKAN
    (void)err;
    return false;
#else
    (void)err;
    const uint32_t D = static_cast<uint32_t>(cfg_.d_model);
    const bool q8_dp4a_b1 = rt_.caps().has_dp4a && parse_env_bool("STRIX_NEMOTRON_Q8_DP4A_B1", true);

    rt_.begin_cmd(single_cb_, /*one_time_submit=*/false);
    rt_.cmd_barrier_transfer_to_compute(single_cb_);

    for (int32_t il = 0; il < cfg_.n_layers; ++il) {
        cmd_record_layer(single_cb_, layers_[il], 0u, 1u, /*use_ctrl=*/true);
    }

    // Final output_norm: x_res -> norm_out
    {
        PcNemotronOps pc{};
        pc.a_addr = sc_.x_res.bda;
        pc.b_addr = output_norm_.bda;
        pc.c_addr = sc_.norm_out.bda;
        pc.p0     = D;
        pc.p1     = 1u;
        pc.f0     = cfg_.rms_eps;
        rt_.cmd_dispatch(single_cb_, pipes_.op_rmsnorm, &pc, sizeof(pc), 1u);
        rt_.cmd_barrier_compute(single_cb_);
    }

    // LM head: norm_out -> logits
    cmd_linear(single_cb_, output_, sc_.norm_out.bda, sc_.q8_q.bda, sc_.q8_ds.bda,
               sc_.logits.bda, 1u, q8_dp4a_b1, false);
    rt_.cmd_barrier_compute(single_cb_);

    // Device argmax
    {
        PcArgmax pc{sc_.logits.bda, sc_.argmax_out.bda, sc_.argmax_val.bda, static_cast<uint32_t>(cfg_.vocab_size), 1u};
        rt_.cmd_dispatch(single_cb_, pipes_.argmax, &pc, sizeof(pc), 1u);
    }

    rt_.cmd_barrier_host_read(single_cb_);
    rt_.end_cmd(single_cb_);
    single_cb_valid_ = true;
    return true;
#endif
}

// ============================================================================
// Forward Pass: Prefill, Single-Token Decode, Generate
// ============================================================================

bool NemotronHRunner::prefill(const int32_t* tokens, int32_t n_tokens, int32_t start_pos,
                              float* out_logits, bool compute_logits) {
    if (!initialized_ || rt_.is_device_lost() || !tokens || n_tokens <= 0) return false;
#if !STRIX_HAS_VULKAN
    (void)start_pos; (void)out_logits; (void)compute_logits;
    return false;
#else
    if (start_pos + n_tokens > cfg_.max_seq_len) return false;

    const uint32_t D = static_cast<uint32_t>(cfg_.d_model);
    const bool q8_dp4a_b1 = rt_.caps().has_dp4a && parse_env_bool("STRIX_NEMOTRON_Q8_DP4A_B1", true);
    int32_t offset = 0;

    while (offset < n_tokens) {
        const int32_t chunk = std::min<int32_t>(cfg_.max_batch, n_tokens - offset);
        const uint32_t chunk_pos = static_cast<uint32_t>(start_pos + offset);
        const bool is_last = (offset + chunk == n_tokens);

        float* emb_dst = static_cast<float*>(sc_.x_res.host_ptr);
        for (int32_t i = 0; i < chunk; ++i) {
            extract_embd_row_generic(tok_embd_type_, tok_embd_host_ptr_, tokens[offset + i],
                                     cfg_.d_model, emb_dst + static_cast<size_t>(i) * D);
        }

        // Split long chunks into smaller CBs only if needed; 52 layers at batch<=64 fits well under TDR
        rt_.begin_cmd(work_cb_, true);
        rt_.cmd_barrier_transfer_to_compute(work_cb_);

        for (int32_t il = 0; il < cfg_.n_layers; ++il) {
            cmd_record_layer(work_cb_, layers_[il], chunk_pos, static_cast<uint32_t>(chunk), /*use_ctrl=*/false);
        }

        if (is_last && compute_logits) {
            const uint64_t last_x_bda = sc_.x_res.bda + static_cast<uint64_t>(chunk - 1) * D * sizeof(float);
            PcNemotronOps pc{};
            pc.a_addr = last_x_bda;
            pc.b_addr = output_norm_.bda;
            pc.c_addr = sc_.norm_out.bda;
            pc.p0     = D;
            pc.p1     = 1u;
            pc.f0     = cfg_.rms_eps;
            rt_.cmd_dispatch(work_cb_, pipes_.op_rmsnorm, &pc, sizeof(pc), 1u);
            rt_.cmd_barrier_compute(work_cb_);

            cmd_linear(work_cb_, output_, sc_.norm_out.bda, sc_.q8_q.bda, sc_.q8_ds.bda,
                       sc_.logits.bda, 1u, q8_dp4a_b1, false);
            rt_.cmd_barrier_compute(work_cb_);

            PcArgmax apc{sc_.logits.bda, sc_.argmax_out.bda, sc_.argmax_val.bda, static_cast<uint32_t>(cfg_.vocab_size), 1u};
            rt_.cmd_dispatch(work_cb_, pipes_.argmax, &apc, sizeof(apc), 1u);
        }

        rt_.cmd_barrier_host_read(work_cb_);
        rt_.end_cmd(work_cb_);
        rt_.submit_and_wait(work_cb_);
        if (rt_.is_device_lost()) return false;

        offset += chunk;
        cur_pos_ = start_pos + offset;
    }

    if (out_logits && compute_logits) {
        std::memcpy(out_logits, sc_.logits.host_ptr, static_cast<size_t>(cfg_.vocab_size) * sizeof(float));
    }
    return true;
#endif
}

int32_t NemotronHRunner::forward_single(int32_t token_id, int32_t pos, float* out_logits) {
    if (!initialized_ || rt_.is_device_lost() || pos < 0 || pos >= cfg_.max_seq_len) return -1;
#if !STRIX_HAS_VULKAN
    (void)token_id; (void)out_logits;
    return -1;
#else
    extract_embd_row_generic(tok_embd_type_, tok_embd_host_ptr_, token_id,
                             cfg_.d_model, static_cast<float*>(sc_.x_res.host_ptr));

    auto* ctrl = static_cast<StepControlBlock*>(sc_.step_ctrl.host_ptr);
    ctrl->pos        = static_cast<uint32_t>(pos);
    ctrl->kv_len     = static_cast<uint32_t>(pos + 1);
    ctrl->batch_size = 1u;

    if (single_cb_valid_) {
        rt_.submit_and_wait(single_cb_);
    } else {
        if (!prefill(&token_id, 1, pos, out_logits, true)) return -1;
        return static_cast<int32_t>(*static_cast<const uint32_t*>(sc_.argmax_out.host_ptr));
    }
    if (rt_.is_device_lost()) return -1;

    cur_pos_ = pos + 1;
    if (out_logits) {
        std::memcpy(out_logits, sc_.logits.host_ptr, static_cast<size_t>(cfg_.vocab_size) * sizeof(float));
    }
    return static_cast<int32_t>(*static_cast<const uint32_t*>(sc_.argmax_out.host_ptr));
#endif
}

int32_t NemotronHRunner::generate(const int32_t* prompt_tokens,
                                  int32_t n_prompt,
                                  const strix_gen_params_t& gen,
                                  strix_token_cb_t callback,
                                  void* user_data,
                                  strix_metrics_t* out_metrics) {
    if (!initialized_ || !prompt_tokens || n_prompt <= 0) return -1;
    if (rt_.is_device_lost()) return -2;

    rng_state_ = (gen.seed != 0) ? gen.seed : 0x9E3779B97F4A7C15ULL;
    reset();

    const double t_p0 = now_ms();
    if (!prefill(prompt_tokens, n_prompt, 0, nullptr, /*compute_logits=*/true)) {
        return rt_.is_device_lost() ? -2 : -1;
    }
    const double t_p1 = now_ms();

    const auto* logits_ptr = static_cast<const float*>(sc_.logits.host_ptr);
    int32_t cur_tok = (gen.temperature <= 0.0f)
        ? static_cast<int32_t>(*static_cast<const uint32_t*>(sc_.argmax_out.host_ptr))
        : sample_logits_cpu(logits_ptr, cfg_.vocab_size, gen.temperature,
                            gen.top_k > 0 ? gen.top_k : 40,
                            gen.top_p > 0.0f ? gen.top_p : 0.95f,
                            &rng_state_);

    const int32_t max_tokens = gen.max_tokens > 0 ? gen.max_tokens : 256;
    int32_t generated = 0;

    auto emit_one = [&](int32_t tok) -> bool {
        if (tokenizer_.is_stop_token(tok)) return false;
        ++generated;
        if (callback) {
            std::string piece = tokenizer_.decode_token(tok, /*skip_special=*/false);
            if (callback(tok, piece.c_str(), user_data) != 0) return false;
        }
        return generated < max_tokens;
    };

    const double t_d0 = now_ms();
    bool keep_going = emit_one(cur_tok);
    int32_t pos = n_prompt;

    while (keep_going && pos < cfg_.max_seq_len - 2) {
        const int32_t greedy_next = forward_single(cur_tok, pos, nullptr);
        if (greedy_next < 0) {
            return rt_.is_device_lost() ? -2 : generated;
        }
        ++pos;
        cur_tok = (gen.temperature <= 0.0f)
            ? greedy_next
            : sample_logits_cpu(logits_ptr, cfg_.vocab_size, gen.temperature,
                                gen.top_k > 0 ? gen.top_k : 40,
                                gen.top_p > 0.0f ? gen.top_p : 0.95f,
                                &rng_state_);
        keep_going = emit_one(cur_tok);
    }
    const double t_d1 = now_ms();

    if (out_metrics) {
        out_metrics->prompt_tokens       = n_prompt;
        out_metrics->generated_tokens    = generated;
        out_metrics->prefill_ms          = t_p1 - t_p0;
        out_metrics->decode_ms           = t_d1 - t_d0;
        out_metrics->prefill_tok_per_sec = (t_p1 > t_p0) ? (1000.0 * n_prompt / (t_p1 - t_p0)) : 0.0;
        out_metrics->decode_tok_per_sec  = (t_d1 > t_d0 && generated > 1)
                                             ? (1000.0 * (generated - 1) / (t_d1 - t_d0))
                                             : 0.0;
    }
    return generated;
}

} // namespace strix
