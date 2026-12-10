#include "strix/neuralese.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <locale>
#include <sstream>
#include <string_view>

namespace strix::neuralese {

namespace {

// ---------------------------------------------------------------------------
// Internal string & formatting helpers
// ---------------------------------------------------------------------------
std::string trim_ws(std::string_view sv) {
    size_t b = 0;
    size_t e = sv.size();
    while (b < e && std::isspace(static_cast<unsigned char>(sv[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(sv[e - 1]))) --e;
    return std::string(sv.substr(b, e - b));
}

std::string to_lower_ascii(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (char c : sv) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    return out;
}

bool starts_with_ci(std::string_view text, std::string_view prefix) {
    if (text.size() < prefix.size()) return false;
    for (size_t i = 0; i < prefix.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(text[i])) !=
            std::tolower(static_cast<unsigned char>(prefix[i]))) {
            return false;
        }
    }
    return true;
}

std::string format_fixed(double v, int digits = 2) {
    if (!std::isfinite(v)) v = 0.0;
    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << std::fixed << std::setprecision(digits) << v;
    return oss.str();
}

std::string json_escape_str(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    static constexpr char kHex[] = "0123456789abcdef";
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    out += "\\u00";
                    out.push_back(kHex[(c >> 4) & 0x0F]);
                    out.push_back(kHex[c & 0x0F]);
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

void append_utf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7F) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
        out.push_back(static_cast<char>(0xC0 | ((cp >> 6) & 0x1F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out.push_back(static_cast<char>(0xE0 | ((cp >> 12) & 0x0F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0x10FFFF) {
        out.push_back(static_cast<char>(0xF0 | ((cp >> 18) & 0x07)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

bool parse_hex4(const std::string& s, size_t pos, uint32_t& val) {
    if (pos + 4 > s.size()) return false;
    val = 0;
    for (size_t i = 0; i < 4; ++i) {
        const char c = s[pos + i];
        uint32_t d = 0;
        if (c >= '0' && c <= '9')      d = static_cast<uint32_t>(c - '0');
        else if (c >= 'a' && c <= 'f') d = static_cast<uint32_t>(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') d = static_cast<uint32_t>(c - 'A' + 10);
        else return false;
        val = (val << 4) | d;
    }
    return true;
}

// Parses a JSON string starting at `pos` (which must point to '"').
// Advances `pos` past the closing '"'. Returns false if unterminated.
bool parse_json_string_at(const std::string& s, size_t& pos, std::string& out) {
    out.clear();
    if (pos >= s.size() || s[pos] != '"') return false;
    ++pos;
    while (pos < s.size()) {
        const char c = s[pos++];
        if (c == '"') return true;
        if (c == '\\') {
            if (pos >= s.size()) return false;
            const char e = s[pos++];
            switch (e) {
                case '"':  out.push_back('"');  break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/');  break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0;
                    if (!parse_hex4(s, pos, cp)) return false;
                    pos += 4;
                    if (cp >= 0xD800 && cp <= 0xDBFF && pos + 6 <= s.size() &&
                        s[pos] == '\\' && s[pos + 1] == 'u') {
                        uint32_t lo = 0;
                        if (parse_hex4(s, pos + 2, lo) && lo >= 0xDC00 && lo <= 0xDFFF) {
                            pos += 6;
                            cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                        }
                    }
                    append_utf8(out, cp);
                    break;
                }
                default:
                    out.push_back(e);
                    break;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

size_t find_matching_delim(const std::string& s, size_t open_pos, char open_ch, char close_ch) {
    if (open_pos >= s.size() || s[open_pos] != open_ch) return std::string::npos;
    int  depth  = 0;
    bool in_str = false;
    for (size_t i = open_pos; i < s.size(); ++i) {
        const char c = s[i];
        if (in_str) {
            if (c == '\\') {
                ++i;
            } else if (c == '"') {
                in_str = false;
            }
            continue;
        }
        if (c == '"') {
            in_str = true;
        } else if (c == open_ch) {
            ++depth;
        } else if (c == close_ch) {
            --depth;
            if (depth == 0) return i;
        }
    }
    return std::string::npos;
}

size_t skip_json_ws(const std::string& s, size_t pos) {
    while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
    return pos;
}

size_t skip_json_value(const std::string& s, size_t pos) {
    pos = skip_json_ws(s, pos);
    if (pos >= s.size()) return pos;
    const char c = s[pos];
    if (c == '"') {
        std::string tmp;
        if (!parse_json_string_at(s, pos, tmp)) return s.size();
        return pos;
    }
    if (c == '{') {
        const size_t end = find_matching_delim(s, pos, '{', '}');
        return (end == std::string::npos) ? s.size() : end + 1;
    }
    if (c == '[') {
        const size_t end = find_matching_delim(s, pos, '[', ']');
        return (end == std::string::npos) ? s.size() : end + 1;
    }
    while (pos < s.size() && s[pos] != ',' && s[pos] != '}' && s[pos] != ']' &&
           !std::isspace(static_cast<unsigned char>(s[pos]))) {
        ++pos;
    }
    return pos;
}

// Find a top-level string property inside a JSON object slice [obj_start..obj_end].
// Outputs value span [val_start, val_end) (including quotes) and decoded value.
bool find_object_string_field(const std::string& s,
                              size_t             obj_start,
                              size_t             obj_end,
                              std::string_view   target_key,
                              size_t&            val_start,
                              size_t&            val_end,
                              std::string&       val_decoded) {
    size_t pos = skip_json_ws(s, obj_start + 1);
    while (pos < obj_end) {
        pos = skip_json_ws(s, pos);
        if (pos >= obj_end || s[pos] == '}') break;
        if (s[pos] == ',') {
            ++pos;
            continue;
        }
        if (s[pos] != '"') return false;
        std::string key;
        if (!parse_json_string_at(s, pos, key)) return false;
        pos = skip_json_ws(s, pos);
        if (pos >= obj_end || s[pos] != ':') return false;
        pos = skip_json_ws(s, pos + 1);
        if (pos >= obj_end) return false;

        if (key == target_key) {
            if (s[pos] != '"') return false;
            val_start = pos;
            if (!parse_json_string_at(s, pos, val_decoded)) return false;
            val_end = pos;
            return true;
        }
        pos = skip_json_value(s, pos);
    }
    return false;
}

// ---------------------------------------------------------------------------
// Markdown & filler stripping helpers for compact_nsl_payload
// ---------------------------------------------------------------------------
bool is_horizontal_rule(std::string_view line) {
    if (line.size() < 3) return false;
    char rule_ch = 0;
    size_t count = 0;
    for (char c : line) {
        if (c == ' ' || c == '\t') continue;
        if (c == '-' || c == '*' || c == '_' || c == '=') {
            if (rule_ch == 0) rule_ch = c;
            if (c != rule_ch) return false;
            ++count;
        } else {
            return false;
        }
    }
    return count >= 3;
}

bool is_word_char(char c) {
    const unsigned char uc = static_cast<unsigned char>(c);
    return std::isalnum(uc) != 0 || c == '_';
}

// Strip matched `**text**`, `__text__` (at word boundaries), and inline `` `text` ``.
std::string strip_inline_markdown(const std::string& line) {
    std::string out;
    out.reserve(line.size());
    size_t i = 0;
    while (i < line.size()) {
        // Bold `**...**`
        if (i + 1 < line.size() && line[i] == '*' && line[i + 1] == '*') {
            const size_t close = line.find("**", i + 2);
            if (close != std::string::npos && close > i + 2 &&
                !std::isspace(static_cast<unsigned char>(line[i + 2])) &&
                !std::isspace(static_cast<unsigned char>(line[close - 1]))) {
                out.append(line, i + 2, close - (i + 2));
                i = close + 2;
                continue;
            }
        }
        // Bold `__...__` only at non-identifier boundaries (preserves foo__bar)
        if (i + 1 < line.size() && line[i] == '_' && line[i + 1] == '_') {
            const bool prev_ok = (i == 0 || !is_word_char(line[i - 1]));
            if (prev_ok) {
                const size_t close = line.find("__", i + 2);
                const bool next_ok = (close != std::string::npos &&
                                      (close + 2 == line.size() || !is_word_char(line[close + 2])));
                if (close != std::string::npos && close > i + 2 && next_ok &&
                    !std::isspace(static_cast<unsigned char>(line[i + 2])) &&
                    !std::isspace(static_cast<unsigned char>(line[close - 1]))) {
                    out.append(line, i + 2, close - (i + 2));
                    i = close + 2;
                    continue;
                }
            }
        }
        // Inline single backtick `` `code` ``
        if (line[i] == '`') {
            const size_t close = line.find('`', i + 1);
            if (close != std::string::npos && close > i + 1) {
                out.append(line, i + 1, close - (i + 1));
                i = close + 1;
                continue;
            }
        }
        out.push_back(line[i++]);
    }
    return out;
}

std::string strip_line_chrome(std::string_view raw_line) {
    std::string s = trim_ws(raw_line);
    if (s.empty()) return "";

    // Drop fenced code delimiters (``` or ~~~)
    if (s.rfind("```", 0) == 0 || s.rfind("~~~", 0) == 0) {
        return "";
    }
    if (is_horizontal_rule(s)) {
        return "";
    }

    // Strip leading blockquote markers (`> `)
    while (!s.empty() && s[0] == '>') {
        s = trim_ws(std::string_view(s).substr(1));
    }

    // Strip markdown heading hashes (`# `, `## `, ..., `###### `)
    if (!s.empty() && s[0] == '#') {
        size_t hashes = 0;
        while (hashes < s.size() && hashes < 6 && s[hashes] == '#') ++hashes;
        if (hashes < s.size() && std::isspace(static_cast<unsigned char>(s[hashes]))) {
            s = trim_ws(std::string_view(s).substr(hashes));
        }
    }

    // Strip leading bullet markers (`- `, `* `, UTF-8 `• `)
    if (s.size() >= 2 && (s[0] == '-' || s[0] == '*') &&
        std::isspace(static_cast<unsigned char>(s[1]))) {
        s = trim_ws(std::string_view(s).substr(2));
    } else if (s.size() >= 4 &&
               static_cast<unsigned char>(s[0]) == 0xE2 &&
               static_cast<unsigned char>(s[1]) == 0x80 &&
               static_cast<unsigned char>(s[2]) == 0xA2 &&
               std::isspace(static_cast<unsigned char>(s[3]))) {
        s = trim_ws(std::string_view(s).substr(4));
    } else {
        // Strip leading numbered list markers (`1. `, `12) `)
        size_t d = 0;
        while (d < s.size() && d < 3 && std::isdigit(static_cast<unsigned char>(s[d]))) ++d;
        if (d > 0 && d + 1 < s.size() && (s[d] == '.' || s[d] == ')') &&
            std::isspace(static_cast<unsigned char>(s[d + 1]))) {
            s = trim_ws(std::string_view(s).substr(d + 2));
        }
    }

    // Strip inline markdown wrappers (`**`, `__`, `` ` ``)
    s = strip_inline_markdown(s);

    // Collapse internal runs of whitespace to single space
    std::string collapsed;
    collapsed.reserve(s.size());
    bool prev_space = false;
    for (char c : s) {
        if (std::isspace(static_cast<unsigned char>(c))) {
            if (!prev_space) {
                collapsed.push_back(' ');
                prev_space = true;
            }
        } else {
            collapsed.push_back(c);
            prev_space = false;
        }
    }
    collapsed = trim_ws(collapsed);

    // Compact redundant spaces around NSL tuple delimiters: `|`, `;`, `->`
    std::string compact;
    compact.reserve(collapsed.size());
    for (size_t i = 0; i < collapsed.size(); ++i) {
        const char c = collapsed[i];
        if (c == ' ') {
            const bool next_delim =
                (i + 1 < collapsed.size() && (collapsed[i + 1] == '|' || collapsed[i + 1] == ';')) ||
                (i + 2 < collapsed.size() && collapsed[i + 1] == '-' && collapsed[i + 2] == '>');
            const bool prev_delim =
                (!compact.empty() && (compact.back() == '|' || compact.back() == ';')) ||
                (compact.size() >= 2 && compact[compact.size() - 2] == '-' && compact.back() == '>');
            if (next_delim || prev_delim) {
                continue;
            }
        }
        compact.push_back(c);
    }

    return trim_ws(compact);
}

bool looks_like_nsl_content(std::string_view line) {
    return line.find('|') != std::string_view::npos ||
           line.find("->") != std::string_view::npos ||
           line.find('@') != std::string_view::npos;
}

bool is_conversational_intro(std::string_view line) {
    if (line.size() > 120 || looks_like_nsl_content(line)) return false;
    static constexpr std::string_view kIntros[] = {
        "sure", "certainly", "of course", "absolutely", "okay", "ok,",
        "here is", "here's", "here are", "below is", "below are",
        "the following is", "in nsl"
    };
    for (auto p : kIntros) {
        if (starts_with_ci(line, p)) return true;
    }
    return false;
}

bool is_conversational_outro(std::string_view line) {
    if (line.size() > 140 || looks_like_nsl_content(line)) return false;
    static constexpr std::string_view kOutros[] = {
        "hope this helps", "let me know", "please let me know",
        "feel free to", "if you need", "happy to help", "do you want me to"
    };
    for (auto p : kOutros) {
        if (starts_with_ci(line, p)) return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Endian-independent LE binary & IEEE 802.3 CRC32 helpers for NLAT v1
// ---------------------------------------------------------------------------
void append_u16_le(std::vector<uint8_t>& buf, uint16_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}

void append_u32_le(std::vector<uint8_t>& buf, uint32_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

void append_f32_le(std::vector<uint8_t>& buf, float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    append_u32_le(buf, bits);
}

uint16_t read_u16_le(const uint8_t* p) {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) |
                                 (static_cast<uint16_t>(p[1]) << 8));
}

uint32_t read_u32_le(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

float read_f32_le(const uint8_t* p) {
    const uint32_t bits = read_u32_le(p);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

const std::array<uint32_t, 256>& crc32_table() {
    static const std::array<uint32_t, 256> kTable = []() {
        std::array<uint32_t, 256> tbl{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int bit = 0; bit < 8; ++bit) {
                c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            }
            tbl[i] = c;
        }
        return tbl;
    }();
    return kTable;
}

uint32_t compute_crc32(const uint8_t* data, size_t len) {
    const auto& tbl = crc32_table();
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc = tbl[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
    }
    return crc ^ 0xFFFFFFFFu;
}

std::string sanitize_id_token(const std::string& raw, const char* fallback) {
    std::string out = trim_ws(raw);
    for (char& c : out) {
        if (c == '\r' || c == '\n' || c == '|') c = '_';
    }
    return out.empty() ? std::string(fallback) : out;
}

} // namespace

// ============================================================================
// Layer 1: NSL v1 Implementation
// ============================================================================

NeuraleseMode parse_neuralese_mode(const std::string& s) {
    const std::string low = to_lower_ascii(trim_ws(s));
    if (low == "shorthand" || low == "nsl" || low == "nsl1" || low == "nsl/1" ||
        low == "nsl_v1" || low == "nsl-v1" || low == "on" || low == "true" || low == "1") {
        return NeuraleseMode::Shorthand;
    }
    if (low == "auto") {
        return NeuraleseMode::Auto;
    }
    return NeuraleseMode::Off;
}

const char* neuralese_mode_to_string(NeuraleseMode m) {
    switch (m) {
        case NeuraleseMode::Off:       return "off";
        case NeuraleseMode::Shorthand: return "shorthand";
        case NeuraleseMode::Auto:      return "auto";
    }
    return "off";
}

bool should_enable_nsl(NeuraleseMode mode, bool synthesize, size_t task_count) {
    switch (mode) {
        case NeuraleseMode::Off:       return false;
        case NeuraleseMode::Shorthand: return true;
        case NeuraleseMode::Auto:      return synthesize || (task_count >= 2);
    }
    return false;
}

int nsl_effective_max_tokens(int requested_max_tokens) {
    if (requested_max_tokens <= 0) {
        return 112;
    }
    if (requested_max_tokens < 64) {
        return requested_max_tokens;
    }
    const int scaled = (requested_max_tokens * 55 + 50) / 100;
    return std::clamp(scaled, 64, 160);
}

std::string build_nsl_worker_system_prompt(const std::string& existing_system,
                                           int                target_max_tokens) {
    std::ostringstream oss;
    const std::string base = trim_ws(existing_system);
    if (!base.empty()) {
        oss << base << "\n\n";
    }
    oss << "[PROTOCOL: NSL/1]\n"
        << "Emit ONLY compact machine-to-machine symbolic tuples for a downstream synthesizer.\n"
        << "Line syntax: @<topic> | <key>:<val>; <cause>-><effect>; !<risk>; +<mitigation>\n"
        << "Rules: NO greetings, NO markdown headers/bold/code-fences, NO prose filler, NO repeating the question. "
        << "Preserve ONLY exact technical identifiers, numbers, formulas, APIs, trade-offs, and failure modes.";
    if (target_max_tokens > 0) {
        oss << " Hard budget: <= " << target_max_tokens << " tokens.";
    }
    return oss.str();
}

std::string inject_nsl_into_messages_json(const std::string& messages_json,
                                          int                target_max_tokens) {
    const size_t open_arr = skip_json_ws(messages_json, 0);
    if (open_arr >= messages_json.size() || messages_json[open_arr] != '[') {
        return messages_json;
    }
    const size_t close_arr = find_matching_delim(messages_json, open_arr, '[', ']');
    if (close_arr == std::string::npos) {
        return messages_json;
    }

    // Scan top-level message objects to see if a system/developer message already exists
    size_t cur = skip_json_ws(messages_json, open_arr + 1);
    const bool array_is_empty = (cur >= close_arr || messages_json[cur] == ']');

    while (cur < close_arr) {
        cur = skip_json_ws(messages_json, cur);
        if (cur >= close_arr || messages_json[cur] == ']') break;
        if (messages_json[cur] == ',') {
            ++cur;
            continue;
        }
        if (messages_json[cur] != '{') {
            cur = skip_json_value(messages_json, cur);
            continue;
        }
        const size_t obj_end = find_matching_delim(messages_json, cur, '{', '}');
        if (obj_end == std::string::npos || obj_end > close_arr) {
            return messages_json;
        }

        size_t role_s = 0, role_e = 0;
        std::string role_val;
        if (find_object_string_field(messages_json, cur, obj_end, "role", role_s, role_e, role_val)) {
            const std::string role_low = to_lower_ascii(trim_ws(role_val));
            if (role_low == "system" || role_low == "developer") {
                size_t content_s = 0, content_e = 0;
                std::string content_val;
                if (find_object_string_field(messages_json, cur, obj_end, "content",
                                             content_s, content_e, content_val)) {
                    const std::string updated =
                        build_nsl_worker_system_prompt(content_val, target_max_tokens);
                    std::string out;
                    out.reserve(messages_json.size() + updated.size() + 32);
                    out.append(messages_json, 0, content_s);
                    out.push_back('"');
                    out.append(json_escape_str(updated));
                    out.push_back('"');
                    out.append(messages_json, content_e, std::string::npos);
                    return out;
                }
            }
        }
        cur = obj_end + 1;
    }

    // No existing string-content system message found -> prepend one
    const std::string sys_prompt = build_nsl_worker_system_prompt("", target_max_tokens);
    std::string sys_obj = "{\"role\":\"system\",\"content\":\"" + json_escape_str(sys_prompt) + "\"}";
    std::string out;
    out.reserve(messages_json.size() + sys_obj.size() + 4);
    out.append(messages_json, 0, open_arr + 1);
    out.append(sys_obj);
    if (!array_is_empty) {
        out.push_back(',');
    }
    out.append(messages_json, open_arr + 1, std::string::npos);
    return out;
}

std::string compact_nsl_payload(const std::string& raw_worker_output) {
    if (raw_worker_output.empty()) return "";

    // Strip any inline <think>...</think> reasoning blocks if substantive output remains outside them.
    std::string source = raw_worker_output;
    if (source.find("<think>") != std::string::npos) {
        std::string stripped;
        stripped.reserve(source.size());
        size_t cur = 0;
        while (cur < source.size()) {
            const size_t open = source.find("<think>", cur);
            if (open == std::string::npos) {
                stripped.append(source, cur, std::string::npos);
                break;
            }
            stripped.append(source, cur, open - cur);
            const size_t close = source.find("</think>", open + 7);
            if (close == std::string::npos) {
                break;
            }
            cur = close + 8;
        }
        if (!trim_ws(stripped).empty()) {
            source = std::move(stripped);
        }
    }

    std::vector<std::string> lines;
    size_t pos = 0;
    const size_t n = source.size();
    while (pos <= n) {
        size_t nl = source.find('\n', pos);
        if (nl == std::string::npos) nl = n;
        std::string_view line_sv(source.data() + pos, nl - pos);
        if (!line_sv.empty() && line_sv.back() == '\r') {
            line_sv.remove_suffix(1);
        }
        std::string cleaned = strip_line_chrome(line_sv);
        if (!cleaned.empty()) {
            lines.push_back(std::move(cleaned));
        }
        if (nl == n) break;
        pos = nl + 1;
    }

    // Strip conversational intro/outro lines only while keeping substantive content
    while (lines.size() > 1 && is_conversational_intro(lines.front())) {
        lines.erase(lines.begin());
    }
    while (lines.size() > 1 && is_conversational_outro(lines.back())) {
        lines.pop_back();
    }

    std::string out;
    size_t total_len = 0;
    for (const auto& l : lines) total_len += l.size() + 1;
    out.reserve(total_len);
    for (size_t i = 0; i < lines.size(); ++i) {
        if (i > 0) out.push_back('\n');
        out.append(lines[i]);
    }
    return out;
}

std::string format_nsl_task_packet(const std::string& task_id,
                                   const std::string& raw_or_compact_output,
                                   const std::string& member_id,
                                   bool               ok,
                                   const std::string& error) {
    const std::string clean_id = sanitize_id_token(task_id, "task");
    std::string header = "@T:" + clean_id + "|";
    if (!member_id.empty()) {
        header += "src:" + sanitize_id_token(member_id, "worker") + "|";
    }
    if (!ok) {
        std::string err_compact = compact_nsl_payload(error);
        for (char& c : err_compact) {
            if (c == '\n') c = ' ';
        }
        return header + "ERR:" + (err_compact.empty() ? "failed" : err_compact);
    }
    const std::string compact = compact_nsl_payload(raw_or_compact_output);
    return header + compact;
}

std::string build_nsl_synthesizer_system_prompt(const std::string& user_synthesis_prompt) {
    const std::string base = trim_ws(user_synthesis_prompt);
    std::ostringstream oss;
    oss << "[DECODER: NSL/1]\n"
        << "Specialist worker outputs are encoded in NSL/1 symbolic shorthand:\n"
        << "- @T:<id>|... delimits each specialist task packet (ERR: denotes failure).\n"
        << "- @<topic> names a subject; k:v are key-value facts; a->b is cause/flow/effect; "
        << "!risk marks a pitfall; +mitigation marks a safeguard.\n"
        << "Decode ALL NSL/1 tuples into a crisp, complete, well-structured, human-readable response "
        << "for the user. Retain all technical identifiers, metrics, and trade-offs. Do NOT output raw NSL/1 syntax.\n\n";
    if (!base.empty()) {
        oss << base;
    } else {
        oss << "You are the team lead. Synthesize the specialist packets into one clear, accurate, cohesive final answer.";
    }
    return oss.str();
}

std::string build_nsl_synthesizer_user_message(const std::vector<NslTaskPacket>& packets) {
    std::ostringstream oss;
    oss << "NSL/1 specialist packets:\n";
    for (size_t i = 0; i < packets.size(); ++i) {
        const auto& p = packets[i];
        if (i > 0) oss << "\n";
        const std::string& payload = !p.compact_content.empty() ? p.compact_content : p.raw_content;
        oss << format_nsl_task_packet(p.id, payload, p.member, p.ok, p.error);
    }
    return oss.str();
}

std::string build_nsl_synthesizer_prompt(const std::string&                user_synthesis_prompt,
                                         const std::vector<NslTaskPacket>& packets) {
    return build_nsl_synthesizer_system_prompt(user_synthesis_prompt) + "\n\n" +
           build_nsl_synthesizer_user_message(packets);
}

size_t estimate_token_count(const std::string& text) {
    if (text.empty()) return 0;
    return (text.size() + 3) / 4;
}

NslMetrics compute_nsl_metrics(NeuraleseMode                     mode,
                               bool                              active,
                               const std::vector<NslTaskPacket>& packets) {
    NslMetrics m;
    m.mode       = mode;
    m.active     = active;
    m.task_count = packets.size();
    m.per_task.reserve(packets.size());

    for (const auto& p : packets) {
        const std::string compact =
            !p.compact_content.empty() ? p.compact_content : compact_nsl_payload(p.raw_content);

        NslTaskMetrics tm;
        tm.id                       = p.id;
        tm.raw_chars                = p.raw_content.size();
        tm.compact_chars            = compact.size();
        tm.est_raw_tokens           = estimate_token_count(p.raw_content);
        tm.est_compact_tokens       = estimate_token_count(compact);
        tm.actual_completion_tokens = p.completion_tokens;
        if (tm.raw_chars > 0) {
            tm.char_reduction_pct =
                100.0 * (static_cast<double>(tm.raw_chars) - static_cast<double>(tm.compact_chars)) /
                static_cast<double>(tm.raw_chars);
        }

        m.raw_worker_chars         += tm.raw_chars;
        m.compact_worker_chars     += tm.compact_chars;
        m.est_raw_tokens           += tm.est_raw_tokens;
        m.est_compact_tokens       += tm.est_compact_tokens;
        m.worker_completion_tokens += p.completion_tokens;
        m.worker_prompt_tokens     += p.prompt_tokens;
        m.per_task.push_back(std::move(tm));
    }

    if (m.raw_worker_chars > 0) {
        m.char_saved_pct =
            100.0 * (static_cast<double>(m.raw_worker_chars) - static_cast<double>(m.compact_worker_chars)) /
            static_cast<double>(m.raw_worker_chars);
    }
    if (m.est_raw_tokens > 0) {
        m.est_tokens_saved_pct =
            100.0 * (static_cast<double>(m.est_raw_tokens) - static_cast<double>(m.est_compact_tokens)) /
            static_cast<double>(m.est_raw_tokens);
    }

    return m;
}

std::string nsl_metrics_to_json(const NslMetrics& m) {
    const uint64_t total_raw  = m.raw_bytes_tx + m.raw_bytes_rx;
    const uint64_t total_wire = m.wire_bytes_tx + m.wire_bytes_rx;
    const double   wire_ratio =
        (total_raw > 0 && total_wire > 0)
            ? static_cast<double>(total_raw) / static_cast<double>(total_wire)
            : 1.0;

    std::ostringstream oss;
    oss.imbue(std::locale::classic());
    oss << "{\"mode\":\"" << neuralese_mode_to_string(m.mode) << "\""
        << ",\"active\":" << (m.active ? "true" : "false")
        << ",\"task_count\":" << m.task_count
        << ",\"raw_worker_chars\":" << m.raw_worker_chars
        << ",\"compact_worker_chars\":" << m.compact_worker_chars
        << ",\"est_raw_tokens\":" << m.est_raw_tokens
        << ",\"est_compact_tokens\":" << m.est_compact_tokens
        << ",\"char_saved_pct\":" << format_fixed(m.char_saved_pct, 2)
        << ",\"est_tokens_saved_pct\":" << format_fixed(m.est_tokens_saved_pct, 2)
        << ",\"worker_completion_tokens\":" << m.worker_completion_tokens
        << ",\"worker_prompt_tokens\":" << m.worker_prompt_tokens
        << ",\"raw_bytes_tx\":" << m.raw_bytes_tx
        << ",\"wire_bytes_tx\":" << m.wire_bytes_tx
        << ",\"raw_bytes_rx\":" << m.raw_bytes_rx
        << ",\"wire_bytes_rx\":" << m.wire_bytes_rx
        << ",\"wire_compression_ratio\":" << format_fixed(wire_ratio, 3)
        << ",\"per_task\":[";
    for (size_t i = 0; i < m.per_task.size(); ++i) {
        const auto& t = m.per_task[i];
        if (i > 0) oss << ",";
        oss << "{\"id\":\"" << json_escape_str(t.id) << "\""
            << ",\"raw_chars\":" << t.raw_chars
            << ",\"compact_chars\":" << t.compact_chars
            << ",\"est_raw_tokens\":" << t.est_raw_tokens
            << ",\"est_compact_tokens\":" << t.est_compact_tokens
            << ",\"char_reduction_pct\":" << format_fixed(t.char_reduction_pct, 2)
            << ",\"completion_tokens\":" << t.actual_completion_tokens << "}";
    }
    oss << "]}";
    return oss.str();
}

// ============================================================================
// Layer 2: NLAT v1 Implementation
// ============================================================================

std::vector<uint8_t> encode_latent_packet(
    const std::vector<const float*>&              vecs,
    uint32_t                                      dim,
    const std::vector<std::pair<int32_t, float>>& anchors) {
    if (dim == 0 || dim > kMaxLatentDim) return {};
    if (vecs.size() > 65535 || anchors.size() > 65535) return {};

    for (const float* v : vecs) {
        if (!v) return {};
    }
    for (const auto& a : anchors) {
        if (!std::isfinite(a.second)) return {};
    }

    const size_t total_bytes =
        kNlatHeaderBytes +
        vecs.size() * (4u + static_cast<size_t>(dim)) +
        anchors.size() * 8u +
        kNlatTrailerBytes;

    std::vector<uint8_t> out;
    out.reserve(total_bytes);

    // Header (16 bytes)
    out.push_back('N');
    out.push_back('L');
    out.push_back('A');
    out.push_back('T');
    out.push_back(kNlatVersion);
    out.push_back(kNlatQuantInt8);
    append_u16_le(out, static_cast<uint16_t>(vecs.size()));
    append_u32_le(out, dim);
    append_u16_le(out, static_cast<uint16_t>(anchors.size()));
    append_u16_le(out, 0u); // flags

    // Per-vector symmetric INT8 quantization: float scale + int8_t[dim]
    for (const float* v : vecs) {
        float max_abs = 0.0f;
        for (uint32_t j = 0; j < dim; ++j) {
            const float x = v[j];
            if (!std::isfinite(x)) return {};
            const float ax = std::fabs(x);
            if (ax > max_abs) max_abs = ax;
        }
        const float scale     = (max_abs > 0.0f) ? (max_abs / 127.0f) : 0.0f;
        const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        append_f32_le(out, scale);

        for (uint32_t j = 0; j < dim; ++j) {
            int q = 0;
            if (scale > 0.0f) {
                q = static_cast<int>(std::lround(static_cast<double>(v[j]) * static_cast<double>(inv_scale)));
                q = std::clamp(q, -127, 127);
            }
            out.push_back(static_cast<uint8_t>(static_cast<int8_t>(q)));
        }
    }

    // Optional semantic token-ID anchors: uint32_t token_id + float prob
    for (const auto& [tok_id, prob] : anchors) {
        append_u32_le(out, static_cast<uint32_t>(tok_id));
        append_f32_le(out, prob);
    }

    // CRC32 trailer (4 bytes LE)
    const uint32_t crc = compute_crc32(out.data(), out.size());
    append_u32_le(out, crc);
    return out;
}

std::vector<uint8_t> encode_latent_packet(
    const std::vector<std::vector<float>>&        vecs,
    const std::vector<std::pair<int32_t, float>>& anchors) {
    if (vecs.empty() || vecs[0].empty() || vecs[0].size() > kMaxLatentDim) return {};
    const uint32_t dim = static_cast<uint32_t>(vecs[0].size());
    std::vector<const float*> ptrs;
    ptrs.reserve(vecs.size());
    for (const auto& v : vecs) {
        if (v.size() != dim) return {};
        ptrs.push_back(v.data());
    }
    return encode_latent_packet(ptrs, dim, anchors);
}

bool decode_latent_packet(const uint8_t* data,
                          size_t         len,
                          LatentPacket&  out,
                          std::string*   err) {
    auto fail = [&](const std::string& msg) {
        if (err) *err = msg;
        return false;
    };

    if (!data || len < kNlatHeaderBytes + kNlatTrailerBytes) {
        return fail("NLAT packet truncated (smaller than header+trailer)");
    }
    if (data[0] != 'N' || data[1] != 'L' || data[2] != 'A' || data[3] != 'T') {
        return fail("invalid NLAT magic header");
    }
    if (data[4] != kNlatVersion) {
        return fail("unsupported NLAT version: " + std::to_string(data[4]));
    }
    if (data[5] != kNlatQuantInt8) {
        return fail("unsupported NLAT quantization type: " + std::to_string(data[5]));
    }

    const uint16_t num_vecs    = read_u16_le(data + 6);
    const uint32_t dim         = read_u32_le(data + 8);
    const uint16_t num_anchors = read_u16_le(data + 12);
    const uint16_t flags       = read_u16_le(data + 14);

    if (dim == 0 || dim > kMaxLatentDim) {
        return fail("invalid NLAT dimension: " + std::to_string(dim));
    }
    if (flags != 0) {
        return fail("unsupported NLAT flags: " + std::to_string(flags));
    }

    const uint64_t expected_len =
        static_cast<uint64_t>(kNlatHeaderBytes) +
        static_cast<uint64_t>(num_vecs) * (4ULL + static_cast<uint64_t>(dim)) +
        static_cast<uint64_t>(num_anchors) * 8ULL +
        static_cast<uint64_t>(kNlatTrailerBytes);

    if (static_cast<uint64_t>(len) != expected_len) {
        return fail("NLAT packet length mismatch: got " + std::to_string(len) +
                    ", expected " + std::to_string(expected_len));
    }

    const uint32_t expected_crc = read_u32_le(data + len - kNlatTrailerBytes);
    const uint32_t actual_crc   = compute_crc32(data, len - kNlatTrailerBytes);
    if (expected_crc != actual_crc) {
        return fail("NLAT packet CRC32 checksum mismatch");
    }

    LatentPacket parsed;
    parsed.version = data[4];
    parsed.dim     = dim;
    parsed.vectors.reserve(num_vecs);
    parsed.scales.reserve(num_vecs);
    parsed.anchors.reserve(num_anchors);

    size_t pos = kNlatHeaderBytes;
    for (uint16_t i = 0; i < num_vecs; ++i) {
        const float scale = read_f32_le(data + pos);
        pos += 4;
        if (!std::isfinite(scale) || scale < 0.0f) {
            return fail("NLAT packet contains invalid scale");
        }
        parsed.scales.push_back(scale);
        std::vector<float> vec(dim);
        for (uint32_t j = 0; j < dim; ++j) {
            const int8_t q = static_cast<int8_t>(data[pos + j]);
            vec[j] = static_cast<float>(q) * scale;
        }
        pos += dim;
        parsed.vectors.push_back(std::move(vec));
    }

    for (uint16_t m = 0; m < num_anchors; ++m) {
        const int32_t tok_id = static_cast<int32_t>(read_u32_le(data + pos));
        pos += 4;
        const float prob = read_f32_le(data + pos);
        pos += 4;
        if (!std::isfinite(prob)) {
            return fail("NLAT packet contains non-finite anchor probability");
        }
        parsed.anchors.emplace_back(tok_id, prob);
    }

    out = std::move(parsed);
    return true;
}

bool decode_latent_packet(const std::vector<uint8_t>& data,
                          LatentPacket&               out,
                          std::string*                err) {
    return decode_latent_packet(data.data(), data.size(), out, err);
}

float latent_cosine_similarity(const float* a, const float* b, uint32_t dim) {
    if (!a || !b || dim == 0) return 0.0f;
    double dot = 0.0;
    double na  = 0.0;
    double nb  = 0.0;
    for (uint32_t i = 0; i < dim; ++i) {
        const double va = static_cast<double>(a[i]);
        const double vb = static_cast<double>(b[i]);
        dot += va * vb;
        na  += va * va;
        nb  += vb * vb;
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0f;
    const double denom = std::sqrt(na) * std::sqrt(nb);
    if (denom <= 0.0 || !std::isfinite(denom)) return 0.0f;
    const double sim = std::clamp(dot / denom, -1.0, 1.0);
    return static_cast<float>(sim);
}

float latent_packet_similarity(const LatentPacket& a, const LatentPacket& b) {
    if (a.dim == 0 || a.dim != b.dim || a.vectors.empty() || b.vectors.empty()) {
        return 0.0f;
    }
    if (a.vectors.size() == 1 && b.vectors.size() == 1) {
        return latent_cosine_similarity(a.vectors[0].data(), b.vectors[0].data(), a.dim);
    }
    auto mean_pool = [](const LatentPacket& p) {
        std::vector<float> avg(p.dim, 0.0f);
        const float inv = 1.0f / static_cast<float>(p.vectors.size());
        for (const auto& v : p.vectors) {
            if (v.size() != p.dim) continue;
            for (uint32_t j = 0; j < p.dim; ++j) {
                avg[j] += v[j] * inv;
            }
        }
        return avg;
    };
    const std::vector<float> ma = mean_pool(a);
    const std::vector<float> mb = mean_pool(b);
    return latent_cosine_similarity(ma.data(), mb.data(), a.dim);
}

std::vector<std::vector<float>> latent_similarity_matrix(
    const std::vector<const float*>& vecs,
    uint32_t                         dim) {
    const size_t n = vecs.size();
    std::vector<std::vector<float>> mat(n, std::vector<float>(n, 0.0f));
    for (size_t i = 0; i < n; ++i) {
        mat[i][i] = latent_cosine_similarity(vecs[i], vecs[i], dim);
        for (size_t j = i + 1; j < n; ++j) {
            const float s = latent_cosine_similarity(vecs[i], vecs[j], dim);
            mat[i][j] = s;
            mat[j][i] = s;
        }
    }
    return mat;
}

// ============================================================================
// Standard RFC 4648 Base64 Codec
// ============================================================================

std::string base64_encode(const uint8_t* data, size_t len) {
    static constexpr char kAlphabet[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    if (!data || len == 0) return "";

    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    size_t i = 0;
    while (i + 3 <= len) {
        const uint32_t triple =
            (static_cast<uint32_t>(data[i]) << 16) |
            (static_cast<uint32_t>(data[i + 1]) << 8) |
            static_cast<uint32_t>(data[i + 2]);
        out.push_back(kAlphabet[(triple >> 18) & 0x3Fu]);
        out.push_back(kAlphabet[(triple >> 12) & 0x3Fu]);
        out.push_back(kAlphabet[(triple >> 6) & 0x3Fu]);
        out.push_back(kAlphabet[triple & 0x3Fu]);
        i += 3;
    }
    const size_t rem = len - i;
    if (rem == 1) {
        const uint32_t v = static_cast<uint32_t>(data[i]) << 16;
        out.push_back(kAlphabet[(v >> 18) & 0x3Fu]);
        out.push_back(kAlphabet[(v >> 12) & 0x3Fu]);
        out.push_back('=');
        out.push_back('=');
    } else if (rem == 2) {
        const uint32_t v = (static_cast<uint32_t>(data[i]) << 16) |
                           (static_cast<uint32_t>(data[i + 1]) << 8);
        out.push_back(kAlphabet[(v >> 18) & 0x3Fu]);
        out.push_back(kAlphabet[(v >> 12) & 0x3Fu]);
        out.push_back(kAlphabet[(v >> 6) & 0x3Fu]);
        out.push_back('=');
    }
    return out;
}

std::string base64_encode(const std::vector<uint8_t>& data) {
    return base64_encode(data.data(), data.size());
}

bool base64_decode(const std::string&    b64,
                   std::vector<uint8_t>& out,
                   std::string*          err) {
    auto fail = [&](const std::string& msg) {
        if (err) *err = msg;
        return false;
    };

    static const std::array<int8_t, 256> kDecode = []() {
        std::array<int8_t, 256> t{};
        t.fill(-1);
        for (int c = 'A'; c <= 'Z'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(c - 'A');
        for (int c = 'a'; c <= 'z'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(c - 'a' + 26);
        for (int c = '0'; c <= '9'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(c - '0' + 52);
        t[static_cast<size_t>('+')] = 62;
        t[static_cast<size_t>('/')] = 63;
        return t;
    }();

    std::string clean;
    clean.reserve(b64.size());
    for (char c : b64) {
        if (!std::isspace(static_cast<unsigned char>(c))) {
            clean.push_back(c);
        }
    }
    if (clean.empty()) {
        out.clear();
        return true;
    }
    if (clean.size() % 4 != 0) {
        return fail("invalid base64 length (must be multiple of 4)");
    }

    std::vector<uint8_t> decoded;
    decoded.reserve((clean.size() / 4) * 3);

    for (size_t i = 0; i < clean.size(); i += 4) {
        const char c0 = clean[i];
        const char c1 = clean[i + 1];
        const char c2 = clean[i + 2];
        const char c3 = clean[i + 3];

        const int8_t v0 = kDecode[static_cast<unsigned char>(c0)];
        const int8_t v1 = kDecode[static_cast<unsigned char>(c1)];
        if (v0 < 0 || v1 < 0) {
            return fail("invalid base64 character");
        }

        const bool pad2 = (c2 == '=');
        const bool pad3 = (c3 == '=');
        if ((pad2 || pad3) && (i + 4 != clean.size())) {
            return fail("unexpected base64 padding before end");
        }
        if (pad2 && !pad3) {
            return fail("invalid base64 padding sequence");
        }

        if (pad2 && pad3) {
            const uint32_t triple = (static_cast<uint32_t>(v0) << 18) |
                                    (static_cast<uint32_t>(v1) << 12);
            decoded.push_back(static_cast<uint8_t>((triple >> 16) & 0xFFu));
        } else if (pad3) {
            const int8_t v2 = kDecode[static_cast<unsigned char>(c2)];
            if (v2 < 0) return fail("invalid base64 character");
            const uint32_t triple = (static_cast<uint32_t>(v0) << 18) |
                                    (static_cast<uint32_t>(v1) << 12) |
                                    (static_cast<uint32_t>(v2) << 6);
            decoded.push_back(static_cast<uint8_t>((triple >> 16) & 0xFFu));
            decoded.push_back(static_cast<uint8_t>((triple >> 8) & 0xFFu));
        } else {
            const int8_t v2 = kDecode[static_cast<unsigned char>(c2)];
            const int8_t v3 = kDecode[static_cast<unsigned char>(c3)];
            if (v2 < 0 || v3 < 0) return fail("invalid base64 character");
            const uint32_t triple = (static_cast<uint32_t>(v0) << 18) |
                                    (static_cast<uint32_t>(v1) << 12) |
                                    (static_cast<uint32_t>(v2) << 6) |
                                    static_cast<uint32_t>(v3);
            decoded.push_back(static_cast<uint8_t>((triple >> 16) & 0xFFu));
            decoded.push_back(static_cast<uint8_t>((triple >> 8) & 0xFFu));
            decoded.push_back(static_cast<uint8_t>(triple & 0xFFu));
        }
    }

    out = std::move(decoded);
    return true;
}

} // namespace strix::neuralese
