#include "strix/neuralese.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define EXPECT_TRUE(cond, msg)                                                              \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));          \
            ++g_failures;                                                                   \
        }                                                                                   \
    } while (0)

void test_nsl_mode_and_token_budget() {
    std::printf("[test] 1. NSL v1 mode parsing, auto activation & smart token budget...\n");
    using namespace strix::neuralese;

    EXPECT_TRUE(parse_neuralese_mode("off") == NeuraleseMode::Off, "parse off");
    EXPECT_TRUE(parse_neuralese_mode("") == NeuraleseMode::Off, "parse empty -> off");
    EXPECT_TRUE(parse_neuralese_mode("  NONE ") == NeuraleseMode::Off, "parse NONE -> off");
    EXPECT_TRUE(parse_neuralese_mode("shorthand") == NeuraleseMode::Shorthand, "parse shorthand");
    EXPECT_TRUE(parse_neuralese_mode("NSL") == NeuraleseMode::Shorthand, "parse NSL");
    EXPECT_TRUE(parse_neuralese_mode("nsl/1") == NeuraleseMode::Shorthand, "parse nsl/1");
    EXPECT_TRUE(parse_neuralese_mode("  Auto ") == NeuraleseMode::Auto, "parse Auto");

    EXPECT_TRUE(std::string(neuralese_mode_to_string(NeuraleseMode::Off)) == "off", "to_string off");
    EXPECT_TRUE(std::string(neuralese_mode_to_string(NeuraleseMode::Shorthand)) == "shorthand", "to_string shorthand");
    EXPECT_TRUE(std::string(neuralese_mode_to_string(NeuraleseMode::Auto)) == "auto", "to_string auto");

    // Auto activates for synthesis or multi-task fan-out, leaves single unsynthesized task untouched
    EXPECT_TRUE(!should_enable_nsl(NeuraleseMode::Off, true, 4), "Off never enables");
    EXPECT_TRUE(should_enable_nsl(NeuraleseMode::Shorthand, false, 1), "Shorthand always enables");
    EXPECT_TRUE(!should_enable_nsl(NeuraleseMode::Auto, false, 1), "Auto keeps single unsynthesized task untouched");
    EXPECT_TRUE(should_enable_nsl(NeuraleseMode::Auto, true, 1), "Auto enables when synthesize=true");
    EXPECT_TRUE(should_enable_nsl(NeuraleseMode::Auto, false, 2), "Auto enables when tasks>=2");

    // Token budget scaling
    EXPECT_TRUE(nsl_effective_max_tokens(0) == 112, "default budget when unspecified");
    EXPECT_TRUE(nsl_effective_max_tokens(-1) == 112, "default budget when negative");
    EXPECT_TRUE(nsl_effective_max_tokens(32) == 32, "explicit tiny override < 64 preserved");
    EXPECT_TRUE(nsl_effective_max_tokens(64) == 64, "floor 64 enforced");
    EXPECT_TRUE(nsl_effective_max_tokens(100) == 64, "100 * 0.55 clamped to floor 64");
    EXPECT_TRUE(nsl_effective_max_tokens(200) == 110, "200 -> 110 (~55%)");
    EXPECT_TRUE(nsl_effective_max_tokens(256) == 141, "256 -> 141 (~55%)");
    EXPECT_TRUE(nsl_effective_max_tokens(400) == 160, "400 clamped to ceiling 160");
    EXPECT_TRUE(nsl_effective_max_tokens(1024) == 160, "1024 clamped to ceiling 160");
}

void test_nsl_prompt_injection() {
    std::printf("[test] 2. NSL v1 worker system prompt & OpenAI messages JSON injection...\n");
    using namespace strix::neuralese;

    const std::string p1 = build_nsl_worker_system_prompt("", 110);
    EXPECT_TRUE(p1.find("[PROTOCOL: NSL/1]") != std::string::npos, "protocol marker present");
    EXPECT_TRUE(p1.find("@<topic>") != std::string::npos, "tuple syntax documented");
    EXPECT_TRUE(p1.find("110 tokens") != std::string::npos, "token budget included");

    const std::string p2 = build_nsl_worker_system_prompt("You are a storage architect.", 96);
    EXPECT_TRUE(p2.rfind("You are a storage architect.", 0) == 0, "existing system prompt preserved at head");
    EXPECT_TRUE(p2.find("[PROTOCOL: NSL/1]") != std::string::npos, "NSL rules appended");
    EXPECT_TRUE(p2.find("96 tokens") != std::string::npos, "96 token budget included");

    // Inject into messages JSON without system role -> prepends system message
    const std::string no_sys = R"([{"role":"user","content":"Design a job queue"}])";
    const std::string inj1   = inject_nsl_into_messages_json(no_sys, 112);
    EXPECT_TRUE(inj1.find(R"({"role":"system","content":")") == 1, "system message prepended");
    EXPECT_TRUE(inj1.find("[PROTOCOL: NSL/1]") != std::string::npos, "NSL directive in prepended system");
    EXPECT_TRUE(inj1.find(R"({"role":"user","content":"Design a job queue"})") != std::string::npos,
                "user message untouched");

    // Inject into messages JSON with existing system role -> augments in place
    const std::string with_sys =
        R"([{"role":"system","content":"Expert on \"WAL\" & Raft."},{"role":"user","content":"Explain fsync"}])";
    const std::string inj2 = inject_nsl_into_messages_json(with_sys, 120);
    EXPECT_TRUE(inj2.find(R"(Expert on \"WAL\" & Raft.)") != std::string::npos,
                "existing escaped system content preserved");
    EXPECT_TRUE(inj2.find("[PROTOCOL: NSL/1]") != std::string::npos, "NSL directive merged into existing system");
    EXPECT_TRUE(inj2.find("120 tokens") != std::string::npos, "120 token budget merged");
    // Ensure only ONE system message exists
    const size_t first_sys = inj2.find(R"("role":"system")");
    const size_t second_sys = inj2.find(R"("role":"system")", first_sys + 1);
    EXPECT_TRUE(first_sys != std::string::npos && second_sys == std::string::npos,
                "did not duplicate system message");
}

void test_nsl_compaction_synthesis_and_metrics() {
    std::printf("[test] 3. NSL v1 payload compaction, synthesizer prompt & metrics...\n");
    using namespace strix::neuralese;

    const std::string raw_verbose =
        "Sure, here is the requested design summary:\n"
        "\n"
        "```nsl\n"
        "## Partitioning & Storage\n"
        "\n"
        "- **@shard** | **algo**: `consistent_hash(job_id)` ; vnodes:128 -> balanced_load ; !hot_key_skew ; +adaptive_split\n"
        "- **@wal** | engine: `RocksDB` + `foo__bar` ; ack_p99: <5ms -> durable_queue ; !fsync_stall ; +group_commit_4ms\n"
        "---\n"
        "1. **@retry** | backoff: exp_jitter(100ms..30s) -> avoids_thundering_herd ; !poison_pill ; +dlq_after_5\n"
        "```\n"
        "\n"
        "Hope this helps! Let me know if you need anything else.\n";

    const std::string compact = compact_nsl_payload(raw_verbose);
    EXPECT_TRUE(!compact.empty(), "compact payload non-empty");
    EXPECT_TRUE(static_cast<double>(compact.size()) < static_cast<double>(raw_verbose.size()) * 0.78,
                "significant markdown/filler byte reduction");

    // Inline <think>...</think> block stripping while preserving NSL body
    const std::string with_think =
        "<think>Let me carefully consider partitioning and replication.</think>\n"
        "@raft | quorum:2f+1 -> linearizable_writes; !split_brain; +pre_vote";
    const std::string think_compact = compact_nsl_payload(with_think);
    EXPECT_TRUE(think_compact.find("<think>") == std::string::npos &&
                think_compact.find("quorum:2f+1->linearizable_writes") != std::string::npos,
                "inline <think> block stripped while preserving NSL tuple");
    EXPECT_TRUE(compact.find("Sure, here is") == std::string::npos, "intro filler stripped");
    EXPECT_TRUE(compact.find("Hope this helps") == std::string::npos, "outro filler stripped");
    EXPECT_TRUE(compact.find("```") == std::string::npos, "code fences stripped");
    EXPECT_TRUE(compact.find("**") == std::string::npos, "markdown bold stripped");
    EXPECT_TRUE(compact.find("##") == std::string::npos, "markdown heading hashes stripped");
    EXPECT_TRUE(compact.find("---") == std::string::npos, "horizontal rule stripped");
    // Technical substance strictly preserved
    EXPECT_TRUE(compact.find("consistent_hash(job_id)") != std::string::npos, "identifier preserved");
    EXPECT_TRUE(compact.find("foo__bar") != std::string::npos, "double-underscore identifier preserved");
    EXPECT_TRUE(compact.find("!hot_key_skew") != std::string::npos, "risk marker preserved");
    EXPECT_TRUE(compact.find("+group_commit_4ms") != std::string::npos, "mitigation marker preserved");
    EXPECT_TRUE(compact.find("->durable_queue") != std::string::npos, "causal arrow compacted and preserved");
    EXPECT_TRUE(compact.find("dlq_after_5") != std::string::npos, "numbered item content preserved");

    // Task packet formatting
    const std::string pkt_ok  = format_nsl_task_packet("storage", compact);
    const std::string pkt_err = format_nsl_task_packet("net", "", "worker-101", false, "timeout after 30s");
    EXPECT_TRUE(pkt_ok.rfind("@T:storage|", 0) == 0, "ok packet starts with @T:<id>|");
    EXPECT_TRUE(pkt_err.rfind("@T:net|src:worker-101|ERR:timeout after 30s", 0) == 0,
                "error packet packed cleanly");

    // Synthesizer prompt assembly
    std::vector<NslTaskPacket> packets(2);
    packets[0].id                = "storage";
    packets[0].member            = "beast-108";
    packets[0].ok                = true;
    packets[0].raw_content       = raw_verbose;
    packets[0].compact_content   = compact;
    packets[0].prompt_tokens     = 90;
    packets[0].completion_tokens = 72;

    packets[1].id                = "scheduler";
    packets[1].member            = "a7-177";
    packets[1].ok                = true;
    packets[1].raw_content       = "Certainly!\n\n- **@sched** | policy: `EDF` -> p99_sla<20ms ; !starvation ; +aging\n";
    packets[1].prompt_tokens     = 85;
    packets[1].completion_tokens = 38;

    const std::string synth_prompt = build_nsl_synthesizer_prompt("Produce a unified architecture memo.", packets);
    EXPECT_TRUE(synth_prompt.find("[DECODER: NSL/1]") != std::string::npos, "decoder header present");
    EXPECT_TRUE(synth_prompt.find("Produce a unified architecture memo.") != std::string::npos,
                "user synthesis prompt preserved");
    EXPECT_TRUE(synth_prompt.find("@T:storage|") != std::string::npos, "task 1 packet included");
    EXPECT_TRUE(synth_prompt.find("@T:scheduler|") != std::string::npos, "task 2 packet included");
    EXPECT_TRUE(synth_prompt.find("Do NOT output raw NSL/1 syntax") != std::string::npos,
                "synthesizer instructed to emit clean human prose");

    // Metrics computation & JSON serialization
    NslMetrics metrics = compute_nsl_metrics(NeuraleseMode::Shorthand, true, packets);
    metrics.raw_bytes_tx  = 2400;
    metrics.wire_bytes_tx = 960;
    metrics.raw_bytes_rx  = 1600;
    metrics.wire_bytes_rx = 640;

    EXPECT_TRUE(metrics.active && metrics.task_count == 2, "metrics task count");
    EXPECT_TRUE(metrics.compact_worker_chars < metrics.raw_worker_chars, "compact chars < raw chars");
    EXPECT_TRUE(metrics.char_saved_pct > 20.0, "measured char_saved_pct > 20%");
    EXPECT_TRUE(metrics.est_tokens_saved_pct > 20.0, "measured est_tokens_saved_pct > 20%");
    EXPECT_TRUE(metrics.worker_completion_tokens == 110, "completion token sum");
    EXPECT_TRUE(metrics.worker_prompt_tokens == 175, "prompt token sum");

    const std::string js = nsl_metrics_to_json(metrics);
    EXPECT_TRUE(js.find(R"("mode":"shorthand")") != std::string::npos, "json mode field");
    EXPECT_TRUE(js.find(R"("active":true)") != std::string::npos, "json active field");
    EXPECT_TRUE(js.find(R"("wire_compression_ratio":2.500)") != std::string::npos,
                "json wire_compression_ratio computed accurately");
    EXPECT_TRUE(js.find(R"("id":"storage")") != std::string::npos &&
                js.find(R"("id":"scheduler")") != std::string::npos,
                "json per_task entries present");
}

void test_nlat_roundtrip_compression_and_accuracy() {
    std::printf("[test] 4. NLAT v1 2048-dim Gaussian INT8 roundtrip, >=3.9x compression & >0.999 cosine...\n");
    using namespace strix::neuralese;

    constexpr uint32_t kDim = kDefaultLatentDim; // 2048
    std::mt19937 rng(42);
    std::normal_distribution<float> norm(0.0f, 1.0f);

    std::vector<std::vector<float>> orig_vecs(4, std::vector<float>(kDim));
    std::vector<const float*> ptrs;
    for (auto& v : orig_vecs) {
        for (uint32_t j = 0; j < kDim; ++j) v[j] = norm(rng);
        ptrs.push_back(v.data());
    }

    // 4a. Single vector (k=1) size reduction check (no anchors)
    {
        const std::vector<uint8_t> pkt1 = encode_latent_packet({orig_vecs[0].data()}, kDim);
        const size_t fp32_bytes = static_cast<size_t>(kDim) * sizeof(float); // 8192
        const double ratio = static_cast<double>(fp32_bytes) / static_cast<double>(pkt1.size());
        std::printf("    NLAT k=1 dim=%u: fp32=%zu B -> nlat=%zu B (%.3fx smaller)\n",
                    kDim, fp32_bytes, pkt1.size(), ratio);
        EXPECT_TRUE(ratio >= 3.9, "k=1 NLAT packet achieves >= 3.9x size reduction");
        EXPECT_TRUE(pkt1.size() >= 5 && pkt1[0] == 'N' && pkt1[1] == 'L' &&
                    pkt1[2] == 'A' && pkt1[3] == 'T' && pkt1[4] == 1,
                    "NLAT\\x01 magic + version header present");
    }

    // 4b. Multi-vector (k=4) + anchors + Base64 roundtrip
    const std::vector<std::pair<int32_t, float>> anchors = {
        {151643, 0.42f},
        {4096,   0.31f},
        {128,    0.15f},
        {-1,     0.02f}
    };
    const std::vector<uint8_t> pkt = encode_latent_packet(ptrs, kDim, anchors);
    const size_t fp32_total = 4u * static_cast<size_t>(kDim) * sizeof(float); // 32768
    const double ratio4 = static_cast<double>(fp32_total) / static_cast<double>(pkt.size());
    std::printf("    NLAT k=4 + 4 anchors: fp32=%zu B -> nlat=%zu B (%.3fx smaller)\n",
                fp32_total, pkt.size(), ratio4);
    EXPECT_TRUE(ratio4 >= 3.9, "k=4 NLAT packet achieves >= 3.9x size reduction");

    // Base64 encode/decode roundtrip
    const std::string b64 = base64_encode(pkt);
    std::vector<uint8_t> pkt_from_b64;
    std::string b64_err;
    EXPECT_TRUE(base64_decode(b64, pkt_from_b64, &b64_err), "base64 decode succeeds");
    EXPECT_TRUE(pkt_from_b64 == pkt, "base64 roundtrip is bit-exact");

    // Decode NLAT packet
    LatentPacket decoded;
    std::string dec_err;
    EXPECT_TRUE(decode_latent_packet(pkt_from_b64, decoded, &dec_err), "NLAT decode succeeds");
    EXPECT_TRUE(decoded.version == 1 && decoded.dim == kDim, "decoded header matches");
    EXPECT_TRUE(decoded.vectors.size() == 4 && decoded.scales.size() == 4, "decoded 4 vectors + scales");
    EXPECT_TRUE(decoded.anchors.size() == anchors.size(), "anchor count preserved");
    for (size_t i = 0; i < anchors.size(); ++i) {
        EXPECT_TRUE(decoded.anchors[i].first == anchors[i].first, "anchor token_id preserved");
        EXPECT_TRUE(std::fabs(decoded.anchors[i].second - anchors[i].second) < 1e-6f,
                    "anchor prob preserved");
    }

    float min_cos = 1.0f;
    for (size_t i = 0; i < orig_vecs.size(); ++i) {
        const float c = latent_cosine_similarity(orig_vecs[i].data(), decoded.vectors[i].data(), kDim);
        if (c < min_cos) min_cos = c;
        EXPECT_TRUE(c > 0.999f, "INT8 quantized vector retains cosine_similarity > 0.999");
    }
    std::printf("    NLAT k=4 min cosine_similarity = %.6f\n", static_cast<double>(min_cos));

    // 4c. All-zero vector edge case
    {
        std::vector<float> zeros(kDim, 0.0f);
        auto zpkt = encode_latent_packet({zeros.data()}, kDim);
        EXPECT_TRUE(!zpkt.empty(), "zero vector encodes cleanly");
        LatentPacket zdec;
        EXPECT_TRUE(decode_latent_packet(zpkt, zdec), "zero vector decodes cleanly");
        EXPECT_TRUE(zdec.scales.size() == 1 && zdec.scales[0] == 0.0f, "zero vector scale is 0");
        EXPECT_TRUE(latent_cosine_similarity(zeros.data(), zdec.vectors[0].data(), kDim) == 0.0f,
                    "zero vector cosine is 0.0f without NaN");
    }
}

void test_nlat_corruption_rejection_and_consensus() {
    std::printf("[test] 5. NLAT v1 corruption/truncation rejection & consensus similarity matrix...\n");
    using namespace strix::neuralese;

    constexpr uint32_t kDim = 256;
    std::mt19937 rng(1337);
    std::normal_distribution<float> norm(0.0f, 1.0f);

    std::vector<float> base(kDim);
    for (uint32_t j = 0; j < kDim; ++j) base[j] = norm(rng);

    const std::vector<uint8_t> good = encode_latent_packet({base.data()}, kDim, {{42, 0.9f}});
    EXPECT_TRUE(!good.empty(), "valid packet encoded");

    // Bad magic
    {
        auto bad = good;
        bad[0] = 'X';
        LatentPacket out;
        std::string err;
        EXPECT_TRUE(!decode_latent_packet(bad, out, &err), "corrupt magic rejected");
        EXPECT_TRUE(err.find("magic") != std::string::npos, "error mentions magic");
    }
    // Unsupported version
    {
        auto bad = good;
        bad[4] = 99;
        LatentPacket out;
        std::string err;
        EXPECT_TRUE(!decode_latent_packet(bad, out, &err), "unsupported version rejected");
    }
    // Truncated buffer
    {
        LatentPacket out;
        std::string err;
        EXPECT_TRUE(!decode_latent_packet(good.data(), good.size() - 5, out, &err),
                    "truncated buffer rejected");
        EXPECT_TRUE(!decode_latent_packet(good.data(), 8, out, &err),
                    "sub-header buffer rejected");
    }
    // Trailing garbage
    {
        auto bad = good;
        bad.push_back(0x00);
        LatentPacket out;
        std::string err;
        EXPECT_TRUE(!decode_latent_packet(bad, out, &err), "trailing bytes rejected");
    }
    // Single bit flip in payload caught by CRC32
    {
        auto bad = good;
        bad[kNlatHeaderBytes + 10] ^= 0x01;
        LatentPacket out;
        std::string err;
        EXPECT_TRUE(!decode_latent_packet(bad, out, &err), "single-bit payload corruption rejected by CRC32");
        EXPECT_TRUE(err.find("CRC32") != std::string::npos, "error mentions CRC32");
    }
    // Invalid encode inputs rejected
    {
        EXPECT_TRUE(encode_latent_packet({base.data()}, 0).empty(), "dim=0 rejected");
        std::vector<float> nan_vec = base;
        nan_vec[7] = std::nanf("");
        EXPECT_TRUE(encode_latent_packet({nan_vec.data()}, kDim).empty(), "NaN vector rejected");
    }
    // Invalid base64 rejected
    {
        std::vector<uint8_t> out;
        std::string err;
        EXPECT_TRUE(!base64_decode("!!!not_base64!!!", out, &err), "invalid base64 chars rejected");
        EXPECT_TRUE(!base64_decode("ABC", out, &err), "bad base64 length rejected");
    }

    // Consensus similarity matrix across 3 peers:
    // peer0 = base, peer1 = base + tiny noise (agreeing peer), peer2 = -base (disagreeing peer)
    std::vector<float> peer1(kDim), peer2(kDim);
    std::normal_distribution<float> tiny(0.0f, 0.05f);
    for (uint32_t j = 0; j < kDim; ++j) {
        peer1[j] = base[j] + tiny(rng);
        peer2[j] = -base[j];
    }

    const auto mat = latent_similarity_matrix({base.data(), peer1.data(), peer2.data()}, kDim);
    EXPECT_TRUE(mat.size() == 3 && mat[0].size() == 3, "3x3 consensus matrix");
    EXPECT_TRUE(std::fabs(mat[0][0] - 1.0f) < 1e-5f, "diagonal is 1.0");
    EXPECT_TRUE(std::fabs(mat[0][1] - mat[1][0]) < 1e-6f, "matrix is symmetric");
    EXPECT_TRUE(mat[0][1] > 0.99f, "agreeing peer has >0.99 similarity");
    EXPECT_TRUE(mat[0][2] < -0.999f, "opposite peer has <-0.999 similarity");

    // Packet-level similarity after INT8 roundtrip
    LatentPacket p0, p1, p2;
    EXPECT_TRUE(decode_latent_packet(encode_latent_packet({base.data()}, kDim), p0), "p0 decoded");
    EXPECT_TRUE(decode_latent_packet(encode_latent_packet({peer1.data()}, kDim), p1), "p1 decoded");
    EXPECT_TRUE(decode_latent_packet(encode_latent_packet({peer2.data()}, kDim), p2), "p2 decoded");
    EXPECT_TRUE(latent_packet_similarity(p0, p1) > 0.99f, "packet consensus similarity agrees");
    EXPECT_TRUE(latent_packet_similarity(p0, p2) < -0.99f, "packet consensus detects disagreement");
}

} // namespace

int main() {
    test_nsl_mode_and_token_budget();
    test_nsl_prompt_injection();
    test_nsl_compaction_synthesis_and_metrics();
    test_nlat_roundtrip_compression_and_accuracy();
    test_nlat_corruption_rejection_and_consensus();

    if (g_failures == 0) {
        std::printf("[PASS] All neuralese (NSL v1 + NLAT v1) unit tests passed!\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] %d neuralese test assertion(s) failed.\n", g_failures);
    return 1;
}
