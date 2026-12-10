#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace strix::neuralese {

// ============================================================================
// Layer 1: NSL v1 (Neural Shorthand Language) for Heterogeneous Multi-Agent
//          Dispatch (Qwen4, Qwen3.6, gpt-oss-20b, etc.)
// ============================================================================

enum class NeuraleseMode {
    Off,       // Disabled (standard verbose prompts)
    Shorthand, // Force NSL/1 compact symbolic worker outputs + decoded synthesis
    Auto       // Enable NSL/1 automatically on multi-task or synthesized dispatches
};

// Parse mode string (case-insensitive): "off"|"none"|"false"|"0",
// "shorthand"|"nsl"|"nsl1"|"nsl/1"|"on"|"true"|"1", "auto".
NeuraleseMode parse_neuralese_mode(const std::string& s);
const char*   neuralese_mode_to_string(NeuraleseMode m);

// Returns true when NSL/1 should be active for a /v1/team/dispatch call.
// In Auto mode, activates when synthesize == true or task_count >= 2.
bool should_enable_nsl(NeuraleseMode mode, bool synthesize, size_t task_count);

// Compute tightened worker completion token budget (~55% of verbose budget,
// floor 64, ceiling 160; respects explicit tiny user overrides < 64; defaults
// to 112 when requested_max_tokens <= 0).
int nsl_effective_max_tokens(int requested_max_tokens);

// Build worker system prompt with NSL/1 symbolic tuple output rules.
// Preserves existing_system (if non-empty) ahead of the NSL/1 directive.
std::string build_nsl_worker_system_prompt(const std::string& existing_system,
                                           int                target_max_tokens);

// Convenience helper for OpenAI JSON `messages` arrays:
// If the first system message exists, augments its content via
// build_nsl_worker_system_prompt; otherwise prepends a new system message.
// Returns the modified JSON array string (falls back safely if malformed).
std::string inject_nsl_into_messages_json(const std::string& messages_json,
                                          int                target_max_tokens);

// Post-process raw worker output: strip accidental markdown headers/bolding/
// code fences/bullets/filler intros & outros, collapse blank lines & excess
// whitespace around tuple delimiters into dense NSL/1 text.
std::string compact_nsl_payload(const std::string& raw_worker_output);

// Pack a single task output into `@T:<id>|<compact_body>` (or `@T:<id>|ERR:<error>`).
std::string format_nsl_task_packet(const std::string& task_id,
                                   const std::string& raw_or_compact_output,
                                   const std::string& member_id = "",
                                   bool               ok        = true,
                                   const std::string& error     = "");

struct NslTaskPacket {
    std::string id;
    std::string member;
    bool        ok = true;
    std::string raw_content;      // Raw worker output before compaction
    std::string compact_content;  // Optional; computed via compact_nsl_payload if empty
    std::string error;
    int         prompt_tokens     = 0;
    int         completion_tokens = 0;
};

// Build a combined NSL/1 decoder + synthesis prompt containing decoding rules,
// the caller's synthesis instruction, and all packed `@T:<id>|<compact_body>`
// task packets.
std::string build_nsl_synthesizer_prompt(const std::string&                user_synthesis_prompt,
                                         const std::vector<NslTaskPacket>& packets);

// Split-role variants for OpenAI `messages: [{role:system}, {role:user}]`:
std::string build_nsl_synthesizer_system_prompt(const std::string& user_synthesis_prompt);
std::string build_nsl_synthesizer_user_message(const std::vector<NslTaskPacket>& packets);

// Deterministic lightweight token estimator for telemetry (~4 chars/token with
// symbol/word boundary sensitivity).
size_t estimate_token_count(const std::string& text);

struct NslTaskMetrics {
    std::string id;
    size_t      raw_chars                = 0;
    size_t      compact_chars            = 0;
    size_t      est_raw_tokens           = 0;
    size_t      est_compact_tokens       = 0;
    double      char_reduction_pct       = 0.0;
    int         actual_completion_tokens = 0;
};

struct NslMetrics {
    NeuraleseMode               mode                     = NeuraleseMode::Off;
    bool                        active                   = false;
    size_t                      task_count               = 0;
    size_t                      raw_worker_chars         = 0;
    size_t                      compact_worker_chars     = 0;
    size_t                      est_raw_tokens           = 0;
    size_t                      est_compact_tokens       = 0;
    double                      char_saved_pct           = 0.0;
    double                      est_tokens_saved_pct     = 0.0;
    int                         worker_completion_tokens = 0;
    int                         worker_prompt_tokens     = 0;
    // Optional transport-level byte accounting (caller may populate from StrixLink/HTTP)
    uint64_t                    raw_bytes_tx             = 0;
    uint64_t                    wire_bytes_tx            = 0;
    uint64_t                    raw_bytes_rx             = 0;
    uint64_t                    wire_bytes_rx            = 0;
    std::vector<NslTaskMetrics> per_task;
};

NslMetrics compute_nsl_metrics(NeuraleseMode                     mode,
                               bool                              active,
                               const std::vector<NslTaskPacket>& packets);

// Serialize NslMetrics to a compact JSON object suitable for `/v1/team/dispatch`.
std::string nsl_metrics_to_json(const NslMetrics& metrics);

// ============================================================================
// Layer 2: NLAT v1 (Continuous Latent Thought Packet Codec) for Same-Model
//          Peers (e.g. Qwen4-35B-A3B d_model=2048)
//
// Binary wire layout (little-endian):
//   [0..3]   Magic "NLAT"
//   [4]      Version (0x01)
//   [5]      QuantType (0x01 = symmetric per-vector INT8)
//   [6..7]   uint16_t num_vectors (k)
//   [8..11]  uint32_t dim (d_model, e.g. 2048)
//   [12..13] uint16_t num_anchors (M)
//   [14..15] uint16_t flags (0)
//   For each vector i in [0..k):
//     float   scale        (4 bytes IEEE-754 LE)
//     int8_t  q[dim]       (dim bytes; dequant: v[j] = q[j] * scale)
//   For each anchor m in [0..M):
//     uint32_t token_id    (4 bytes LE; bit-preserved int32_t)
//     float    prob        (4 bytes IEEE-754 LE)
//   Trailer:
//     uint32_t crc32       (4 bytes LE, IEEE 802.3 CRC32 over all prior bytes)
// ============================================================================

inline constexpr uint8_t  kNlatVersion      = 1;
inline constexpr uint8_t  kNlatQuantInt8    = 1;
inline constexpr uint32_t kDefaultLatentDim = 2048;
inline constexpr uint32_t kMaxLatentDim     = 65536;
inline constexpr size_t   kNlatHeaderBytes  = 16;
inline constexpr size_t   kNlatTrailerBytes = 4;

struct LatentPacket {
    uint8_t                                version = kNlatVersion;
    uint32_t                               dim     = 0;
    std::vector<std::vector<float>>        vectors; // [k][dim] dequantized FP32 vectors
    std::vector<float>                     scales;  // [k] per-vector INT8 scales
    std::vector<std::pair<int32_t, float>> anchors; // [M] optional (token_id, prob) anchors
};

// Encode k float vectors of length `dim` (each quantized symmetrically to INT8:
// 2,052 B/vector at dim=2048 -> ~3.95x-4.0x smaller than FP32) plus optional
// semantic token-ID anchors. Returns empty vector on invalid inputs (dim == 0,
// dim > kMaxLatentDim, null pointer in vecs, or counts > 65535).
std::vector<uint8_t> encode_latent_packet(
    const std::vector<const float*>&              vecs,
    uint32_t                                      dim,
    const std::vector<std::pair<int32_t, float>>& anchors = {});

// Convenience overload accepting owning float vectors (all non-empty and same dim).
std::vector<uint8_t> encode_latent_packet(
    const std::vector<std::vector<float>>&        vecs,
    const std::vector<std::pair<int32_t, float>>& anchors = {});

// Decode and verify an NLAT v1 binary packet (checks magic, version, exact
// length, finite scales/probs, and CRC32). Returns false with optional error
// message on any corruption or truncation.
bool decode_latent_packet(const uint8_t* data,
                          size_t         len,
                          LatentPacket&  out,
                          std::string*   err = nullptr);

bool decode_latent_packet(const std::vector<uint8_t>& data,
                          LatentPacket&               out,
                          std::string*                err = nullptr);

// Cosine similarity in [-1, 1] between two float vectors of length `dim`.
// Returns 0.0f if dim == 0, either pointer is null, or either vector has zero norm.
float latent_cosine_similarity(const float* a, const float* b, uint32_t dim);

// Cosine similarity between two decoded LatentPackets (mean-pooled across their
// vectors if k > 1; returns 0.0f if dimensions differ or either packet is empty).
float latent_packet_similarity(const LatentPacket& a, const LatentPacket& b);

// Compute symmetric N x N cosine similarity matrix for consensus / dedup scoring.
std::vector<std::vector<float>> latent_similarity_matrix(
    const std::vector<const float*>& vecs,
    uint32_t                         dim);

// Standard RFC 4648 Base64 codec (for transporting NLAT v1 packets in JSON/headers).
std::string base64_encode(const uint8_t* data, size_t len);
std::string base64_encode(const std::vector<uint8_t>& data);
bool        base64_decode(const std::string&    b64,
                          std::vector<uint8_t>& out,
                          std::string*          err = nullptr);

} // namespace strix::neuralese
