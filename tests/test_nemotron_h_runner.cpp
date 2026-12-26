#include "nemotron_h_runner.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_failures;
    }
}

uint16_t f32_to_fp16(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t man = (x >> 13) & 0x03FFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | man);
}

void test_q5_0_dequant_exact() {
    uint8_t blk[22]{};
    const uint16_t d16 = f32_to_fp16(0.5f);
    std::memcpy(blk, &d16, 2);

    // Construct known signed 5-bit values q[0..31] in [-16, +15]
    int expected_q[32];
    uint32_t qh = 0;
    for (int i = 0; i < 32; ++i) {
        expected_q[i] = (i - 16); // -16 .. +15
        uint32_t u = static_cast<uint32_t>(expected_q[i] + 16); // 0 .. 31
        if ((u >> 4u) & 1u) qh |= (1u << i);
        if (i < 16) {
            blk[6 + i] |= static_cast<uint8_t>(u & 0x0Fu);
        } else {
            blk[6 + (i - 16)] |= static_cast<uint8_t>((u & 0x0Fu) << 4u);
        }
    }
    std::memcpy(blk + 2, &qh, 4);

    float out[32]{};
    strix::dequant_q5_0_row(blk, 32, out);
    for (int i = 0; i < 32; ++i) {
        const float want = 0.5f * static_cast<float>(expected_q[i]);
        check(std::fabs(out[i] - want) < 1e-6f, "Q5_0 dequant element matches exact d*(q5-16)");
    }
}

void test_nemotron_h_router_topk_sigmoid_bias() {
    // 8 experts, top_k=2, sigmoid + bias selection, unbiased norm * scale=2.5
    float logits[8] = {-2.0f, 0.0f, 1.0f, 0.5f, -1.0f, 2.0f, -0.5f, 0.2f};
    // Huge positive bias on expert 0 forces selection of expert 0 (even though logit=-2 -> prob=0.1192)
    // and expert 5 (logit=2 -> prob=0.8808), while weights MUST use unbiased sigmoid probs!
    float bias[8] = {5.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t ids[2]{};
    float wts[2]{};
    strix::nemotron_h_router_topk_cpu(logits, bias, 8, 2, true, 2.5f, ids, wts);

    check(ids[0] == 0u, "router top-1 selects bias-boosted expert 0");
    check(ids[1] == 5u, "router top-2 selects highest-prob expert 5");
    const float p0 = 1.0f / (1.0f + std::exp(2.0f));
    const float p5 = 1.0f / (1.0f + std::exp(-2.0f));
    const float w0 = (p0 / (p0 + p5)) * 2.5f;
    const float w5 = (p5 / (p0 + p5)) * 2.5f;
    check(std::fabs(wts[0] - w0) < 1e-5f, "router weight[0] uses unbiased normalized sigmoid * 2.5");
    check(std::fabs(wts[1] - w5) < 1e-5f, "router weight[1] uses unbiased normalized sigmoid * 2.5");
    check(std::fabs((wts[0] + wts[1]) - 2.5f) < 1e-5f, "router normalized weights sum to expert_weights_scale");
}

// Build a minimal synthetic GGUF v3 buffer for nemotron_h_moe config parsing
void append_u32(std::vector<uint8_t>& b, uint32_t v) {
    uint8_t tmp[4]; std::memcpy(tmp, &v, 4); b.insert(b.end(), tmp, tmp + 4);
}
void append_u64(std::vector<uint8_t>& b, uint64_t v) {
    uint8_t tmp[8]; std::memcpy(tmp, &v, 8); b.insert(b.end(), tmp, tmp + 8);
}
void append_f32(std::vector<uint8_t>& b, float v) {
    uint8_t tmp[4]; std::memcpy(tmp, &v, 4); b.insert(b.end(), tmp, tmp + 4);
}
void append_str(std::vector<uint8_t>& b, const std::string& s) {
    append_u64(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}

void test_nemotron_h_config_from_archive() {
    std::vector<uint8_t> buf;
    // Header: magic "GGUF", version 3, tensor_count = 2 (token_embd + blk.1.ffn_gate_inp), kv_count = 15
    buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
    append_u32(buf, 3u);
    append_u64(buf, 2u);  // n_tensors
    append_u64(buf, 15u); // n_kv

    auto kv_str = [&](const std::string& k, const std::string& v) {
        append_str(buf, k); append_u32(buf, 8u); append_str(buf, v);
    };
    auto kv_u32 = [&](const std::string& k, uint32_t v) {
        append_str(buf, k); append_u32(buf, 4u); append_u32(buf, v);
    };
    auto kv_f32 = [&](const std::string& k, float v) {
        append_str(buf, k); append_u32(buf, 6u); append_f32(buf, v);
    };
    auto kv_u32_arr = [&](const std::string& k, const std::vector<uint32_t>& arr) {
        append_str(buf, k); append_u32(buf, 9u); append_u32(buf, 4u); append_u64(buf, arr.size());
        for (uint32_t v : arr) append_u32(buf, v);
    };

    kv_str("general.architecture", "nemotron_h_moe");
    kv_str("general.name", "Synthetic-Cascade3-Test");
    kv_u32("nemotron_h_moe.block_count", 3u);
    kv_u32("nemotron_h_moe.embedding_length", 2688u);
    kv_u32("nemotron_h_moe.attention.head_count", 32u);
    kv_u32("nemotron_h_moe.attention.key_length", 128u);
    kv_u32_arr("nemotron_h_moe.attention.head_count_kv", {0u, 0u, 2u});
    kv_u32_arr("nemotron_h_moe.feed_forward_length", {0u, 1856u, 0u});
    kv_u32("nemotron_h_moe.ssm.conv_kernel", 4u);
    kv_u32("nemotron_h_moe.ssm.state_size", 128u);
    kv_u32("nemotron_h_moe.ssm.group_count", 8u);
    kv_u32("nemotron_h_moe.ssm.inner_size", 4096u);
    kv_u32("nemotron_h_moe.ssm.time_step_rank", 64u);
    kv_u32("nemotron_h_moe.expert_count", 128u);
    kv_f32("nemotron_h_moe.expert_weights_scale", 2.5f);

    // Tensor 0: token_embd.weight [2688, 16] F32
    append_str(buf, "token_embd.weight");
    append_u32(buf, 2u);
    append_u64(buf, 2688u);
    append_u64(buf, 16u);
    append_u32(buf, 0u); // F32
    append_u64(buf, 0u);

    // Tensor 1: blk.1.ffn_gate_inp.weight [2688, 128] F32
    append_str(buf, "blk.1.ffn_gate_inp.weight");
    append_u32(buf, 2u);
    append_u64(buf, 2688u);
    append_u64(buf, 128u);
    append_u32(buf, 0u); // F32
    append_u64(buf, 2688u * 16u * 4u);

    // Pad to 32-byte alignment + dummy tensor payload
    while ((buf.size() % 32u) != 0u) buf.push_back(0u);
    buf.resize(buf.size() + 2688u * (16u + 128u) * 4u, 0u);

    strix::GgufArchive ar;
    std::string err;
    check(ar.open_buffer(buf.data(), buf.size(), &err), "open synthetic nemotron_h_moe GGUF");

    strix::NemotronHConfig cfg;
    check(strix::NemotronHConfig::from_archive(ar, 36864, 64, true, cfg, &err),
          "NemotronHConfig::from_archive succeeds");
    check(cfg.n_layers == 3, "n_layers == 3");
    check(cfg.d_model == 2688, "d_model == 2688");
    check(cfg.vocab_size == 16, "vocab_size derived from token_embd");
    check(cfg.n_mamba_layers == 1 && cfg.layer_kind[0] == strix::NemotronHLayerKind::Mamba2 && cfg.mamba_slot[0] == 0,
          "layer 0 classified as Mamba2 slot 0");
    check(cfg.n_moe_layers == 1 && cfg.layer_kind[1] == strix::NemotronHLayerKind::MoeFfn,
          "layer 1 classified as MoeFfn");
    check(cfg.n_attn_layers == 1 && cfg.layer_kind[2] == strix::NemotronHLayerKind::Attention && cfg.attn_slot[2] == 0,
          "layer 2 classified as Attention slot 0");
    check(cfg.ssm_conv_dim() == 6144 && cfg.ssm_in_proj_dim() == 10304,
          "Mamba-2 derived dims match Cascade-3 (6144 / 10304)");
    check(std::fabs(cfg.expert_weights_scale - 2.5f) < 1e-6f, "expert_weights_scale == 2.5");
    check(cfg.kv_int8, "kv_int8 propagated");
}

} // namespace

int main() {
    test_q5_0_dequant_exact();
    test_nemotron_h_router_topk_sigmoid_bias();
    test_nemotron_h_config_from_archive();

    if (g_failures > 0) {
        std::fprintf(stderr, "test_nemotron_h_runner FAILED (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("test_nemotron_h_runner PASSED\n");
    return 0;
}
