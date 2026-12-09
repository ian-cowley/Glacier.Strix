#include "engine_internal.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

std::atomic<bool> g_running{true};
std::atomic<uint64_t> g_req_seq{0};
void on_sigint(int) { g_running = false; }

const char* kCorsHeaders =
    "Access-Control-Allow-Origin: *\r\n"
    "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
    "Access-Control-Allow-Headers: Content-Type, Authorization, X-Requested-With\r\n";

std::string trim_ws(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    const size_t n = s.size();
    for (size_t i = 0; i < n; ) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80u) {
            switch (c) {
                case '\"': out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b";  break;
                case '\f': out += "\\f";  break;
                case '\n': out += "\\n";  break;
                case '\r': out += "\\r";  break;
                case '\t': out += "\\t";  break;
                default:
                    if (c < 0x20u) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                        out += buf;
                    } else {
                        out.push_back(static_cast<char>(c));
                    }
            }
            ++i;
        } else if (c >= 0xC2u && c <= 0xDFu && i + 1 < n) {
            const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
            if ((c1 & 0xC0u) == 0x80u) {
                out.push_back(static_cast<char>(c));
                out.push_back(static_cast<char>(c1));
                i += 2;
            } else {
                out += "\xEF\xBF\xBD";
                ++i;
            }
        } else if (c >= 0xE0u && c <= 0xEFu && i + 2 < n) {
            const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
            const unsigned char c2 = static_cast<unsigned char>(s[i + 2]);
            const bool ok1 = (c1 & 0xC0u) == 0x80u &&
                             !(c == 0xE0u && c1 < 0xA0u) &&
                             !(c == 0xEDu && c1 >= 0xA0u);
            const bool ok2 = (c2 & 0xC0u) == 0x80u;
            if (ok1 && ok2) {
                out.push_back(static_cast<char>(c));
                out.push_back(static_cast<char>(c1));
                out.push_back(static_cast<char>(c2));
                i += 3;
            } else {
                out += "\xEF\xBF\xBD";
                ++i;
            }
        } else if (c >= 0xF0u && c <= 0xF4u && i + 3 < n) {
            const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
            const unsigned char c2 = static_cast<unsigned char>(s[i + 2]);
            const unsigned char c3 = static_cast<unsigned char>(s[i + 3]);
            const bool ok1 = (c1 & 0xC0u) == 0x80u &&
                             !(c == 0xF0u && c1 < 0x90u) &&
                             !(c == 0xF4u && c1 > 0x8Fu);
            const bool ok2 = (c2 & 0xC0u) == 0x80u;
            const bool ok3 = (c3 & 0xC0u) == 0x80u;
            if (ok1 && ok2 && ok3) {
                out.push_back(static_cast<char>(c));
                out.push_back(static_cast<char>(c1));
                out.push_back(static_cast<char>(c2));
                out.push_back(static_cast<char>(c3));
                i += 4;
            } else {
                out += "\xEF\xBF\xBD";
                ++i;
            }
        } else {
            out += "\xEF\xBF\xBD";
            ++i;
        }
    }
    return out;
}

// Parse a JSON string starting at opening quote `pos`, returning decoded text and advancing `pos` past closing quote.
std::string parse_json_string(const std::string& s, size_t& pos) {
    std::string out;
    if (pos >= s.size() || s[pos] != '\"') return out;
    ++pos;
    while (pos < s.size()) {
        char c = s[pos++];
        if (c == '\"') break;
        if (c == '\\' && pos < s.size()) {
            char e = s[pos++];
            switch (e) {
                case '\"': out.push_back('\"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/');  break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u':
                    if (pos + 4 <= s.size()) {
                        uint32_t code = static_cast<uint32_t>(std::strtoul(s.substr(pos, 4).c_str(), nullptr, 16));
                        pos += 4;
                        // Combine UTF-16 surrogate pair (\uD800..\uDBFF + \uDC00..\uDFFF) into 4-byte UTF-8!
                        if (code >= 0xD800u && code <= 0xDBFFu && pos + 6 <= s.size() &&
                            s[pos] == '\\' && s[pos + 1] == 'u') {
                            uint32_t low = static_cast<uint32_t>(std::strtoul(s.substr(pos + 2, 4).c_str(), nullptr, 16));
                            if (low >= 0xDC00u && low <= 0xDFFFu) {
                                code = 0x10000u + (((code - 0xD800u) << 10) | (low - 0xDC00u));
                                pos += 6;
                            }
                        }
                        if (code < 0x80u) {
                            out.push_back(static_cast<char>(code));
                        } else if (code < 0x800u) {
                            out.push_back(static_cast<char>(0xC0u | (code >> 6)));
                            out.push_back(static_cast<char>(0x80u | (code & 0x3Fu)));
                        } else if (code < 0x10000u) {
                            out.push_back(static_cast<char>(0xE0u | (code >> 12)));
                            out.push_back(static_cast<char>(0x80u | ((code >> 6) & 0x3Fu)));
                            out.push_back(static_cast<char>(0x80u | (code & 0x3Fu)));
                        } else if (code <= 0x10FFFFu) {
                            out.push_back(static_cast<char>(0xF0u | (code >> 18)));
                            out.push_back(static_cast<char>(0x80u | ((code >> 12) & 0x3Fu)));
                            out.push_back(static_cast<char>(0x80u | ((code >> 6) & 0x3Fu)));
                            out.push_back(static_cast<char>(0x80u | (code & 0x3Fu)));
                        }
                    }
                    break;
                default: out.push_back(e); break;
            }
        } else {
            out.push_back(c);
        }
    }
    return out;
}

// Find matching closing bracket/brace from `open_pos` respecting strings.
size_t find_matching_delim(const std::string& s, size_t open_pos, char open_ch, char close_ch) {
    int depth = 0;
    bool in_str = false;
    for (size_t i = open_pos; i < s.size(); ++i) {
        char c = s[i];
        if (in_str) {
            if (c == '\\') { ++i; continue; }
            if (c == '\"') in_str = false;
        } else {
            if (c == '\"') in_str = true;
            else if (c == open_ch) ++depth;
            else if (c == close_ch) {
                --depth;
                if (depth == 0) return i;
            }
        }
    }
    return std::string::npos;
}

// Skip one complete JSON value starting at `pos`, returning index immediately after the value.
size_t skip_json_value(const std::string& s, size_t pos) {
    while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
    if (pos >= s.size()) return pos;
    char c = s[pos];
    if (c == '\"') {
        size_t p = pos;
        (void)parse_json_string(s, p);
        return p;
    }
    if (c == '{') {
        size_t e = find_matching_delim(s, pos, '{', '}');
        return (e != std::string::npos) ? (e + 1) : s.size();
    }
    if (c == '[') {
        size_t e = find_matching_delim(s, pos, '[', ']');
        return (e != std::string::npos) ? (e + 1) : s.size();
    }
    while (pos < s.size() && s[pos] != ',' && s[pos] != '}' && s[pos] != ']' &&
           !std::isspace(static_cast<unsigned char>(s[pos]))) {
        ++pos;
    }
    return pos;
}

// Extract raw JSON value substring for top-level key in a JSON object `{ ... }` (never matches keys inside strings or nested objects!).
bool find_top_level_value(const std::string& obj, const std::string& target_key, std::string& out_raw) {
    size_t i = 0;
    while (i < obj.size() && std::isspace(static_cast<unsigned char>(obj[i]))) ++i;
    if (i >= obj.size() || obj[i] != '{') return false;
    ++i;
    while (i < obj.size()) {
        while (i < obj.size() && (std::isspace(static_cast<unsigned char>(obj[i])) || obj[i] == ',')) ++i;
        if (i >= obj.size() || obj[i] == '}') break;
        if (obj[i] != '\"') break;
        std::string key = parse_json_string(obj, i);
        while (i < obj.size() && std::isspace(static_cast<unsigned char>(obj[i]))) ++i;
        if (i >= obj.size() || obj[i] != ':') break;
        ++i;
        while (i < obj.size() && std::isspace(static_cast<unsigned char>(obj[i]))) ++i;
        size_t v_start = i;
        size_t v_end   = skip_json_value(obj, v_start);
        if (key == target_key) {
            out_raw = obj.substr(v_start, v_end - v_start);
            return true;
        }
        i = v_end;
    }
    return false;
}

// Parse all top-level key -> raw JSON value pairs of a JSON object `{ ... }` preserving order.
std::vector<std::pair<std::string, std::string>> parse_top_level_kv(const std::string& obj) {
    std::vector<std::pair<std::string, std::string>> out;
    size_t i = 0;
    while (i < obj.size() && std::isspace(static_cast<unsigned char>(obj[i]))) ++i;
    if (i >= obj.size() || obj[i] != '{') return out;
    ++i;
    while (i < obj.size()) {
        while (i < obj.size() && (std::isspace(static_cast<unsigned char>(obj[i])) || obj[i] == ',')) ++i;
        if (i >= obj.size() || obj[i] == '}') break;
        if (obj[i] != '\"') break;
        std::string key = parse_json_string(obj, i);
        while (i < obj.size() && std::isspace(static_cast<unsigned char>(obj[i]))) ++i;
        if (i >= obj.size() || obj[i] != ':') break;
        ++i;
        while (i < obj.size() && std::isspace(static_cast<unsigned char>(obj[i]))) ++i;
        size_t v_start = i;
        size_t v_end   = skip_json_value(obj, v_start);
        out.emplace_back(std::move(key), obj.substr(v_start, v_end - v_start));
        i = v_end;
    }
    return out;
}

// Compact a JSON snippet to single-line (removes whitespace outside strings).
std::string compact_json(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    bool in_str = false;
    for (size_t i = 0; i < s.size(); ++i) {
        char c = s[i];
        if (in_str) {
            out.push_back(c);
            if (c == '\\' && i + 1 < s.size()) {
                out.push_back(s[++i]);
            } else if (c == '\"') {
                in_str = false;
            }
        } else {
            if (c == '\"') {
                in_str = true;
                out.push_back(c);
            } else if (!std::isspace(static_cast<unsigned char>(c))) {
                out.push_back(c);
            }
        }
    }
    return out;
}

std::string get_json_str(const std::string& obj, const std::string& key, const std::string& def = "") {
    std::string raw;
    if (!find_top_level_value(obj, key, raw) || raw.empty()) return def;
    if (raw[0] == '\"') {
        size_t p = 0;
        return parse_json_string(raw, p);
    }
    return def;
}

double get_json_num(const std::string& obj, const std::string& key, double def) {
    std::string raw;
    if (!find_top_level_value(obj, key, raw) || raw.empty()) return def;
    char* endp = nullptr;
    double v = std::strtod(raw.c_str(), &endp);
    return (endp != raw.c_str()) ? v : def;
}

bool get_json_bool(const std::string& obj, const std::string& key, bool def, bool* found = nullptr) {
    std::string raw;
    if (!find_top_level_value(obj, key, raw)) {
        if (found) *found = false;
        return def;
    }
    if (found) *found = true;
    if (raw == "true")  return true;
    if (raw == "false") return false;
    return def;
}

// Parse OpenAI content field (handles string, null, or [{"type":"text","text":"..."}]).
std::string parse_message_content(const std::string& msg_obj) {
    std::string raw;
    if (!find_top_level_value(msg_obj, "content", raw) || raw.empty() || raw == "null") return "";
    if (raw[0] == '\"') {
        size_t p = 0;
        return parse_json_string(raw, p);
    }
    if (raw[0] == '[') {
        std::string out;
        size_t i = 1;
        while (i < raw.size()) {
            while (i < raw.size() && (std::isspace(static_cast<unsigned char>(raw[i])) || raw[i] == ',')) ++i;
            if (i >= raw.size() || raw[i] == ']') break;
            if (raw[i] == '\"') {
                out += parse_json_string(raw, i);
            } else if (raw[i] == '{') {
                size_t e = find_matching_delim(raw, i, '{', '}');
                if (e == std::string::npos) break;
                std::string part = raw.substr(i, e - i + 1);
                if (get_json_str(part, "type") == "text") {
                    out += get_json_str(part, "text");
                }
                i = e + 1;
            } else {
                i = skip_json_value(raw, i);
            }
        }
        return out;
    }
    return raw;
}

struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments; // JSON object string, e.g. {"service":"billing-api"}
};

struct RichMessage {
    std::string role;
    std::string content;
    std::string reasoning;
    std::string tool_call_id;
    std::vector<ParsedToolCall> tool_calls;
};

std::vector<RichMessage> parse_messages_rich(const std::string& body) {
    std::vector<RichMessage> msgs;
    std::string arr;
    if (!find_top_level_value(body, "messages", arr) || arr.empty() || arr[0] != '[') return msgs;

    size_t cur = 1;
    while (cur < arr.size()) {
        while (cur < arr.size() && (std::isspace(static_cast<unsigned char>(arr[cur])) || arr[cur] == ',')) ++cur;
        if (cur >= arr.size() || arr[cur] == ']') break;
        if (arr[cur] != '{') { cur = skip_json_value(arr, cur); continue; }
        size_t o1 = find_matching_delim(arr, cur, '{', '}');
        if (o1 == std::string::npos) break;
        std::string item = arr.substr(cur, o1 - cur + 1);
        cur = o1 + 1;

        RichMessage m;
        m.role         = get_json_str(item, "role");
        m.content      = parse_message_content(item);
        m.reasoning    = get_json_str(item, "reasoning_content");
        if (m.reasoning.empty()) m.reasoning = get_json_str(item, "reasoning");
        m.tool_call_id = get_json_str(item, "tool_call_id");

        std::string tc_arr;
        if (m.role == "assistant" && find_top_level_value(item, "tool_calls", tc_arr) && !tc_arr.empty() && tc_arr[0] == '[') {
            size_t tc_cur = 1;
            while (tc_cur < tc_arr.size()) {
                while (tc_cur < tc_arr.size() && (std::isspace(static_cast<unsigned char>(tc_arr[tc_cur])) || tc_arr[tc_cur] == ',')) ++tc_cur;
                if (tc_cur >= tc_arr.size() || tc_arr[tc_cur] == ']') break;
                if (tc_arr[tc_cur] != '{') { tc_cur = skip_json_value(tc_arr, tc_cur); continue; }
                size_t f1 = find_matching_delim(tc_arr, tc_cur, '{', '}');
                if (f1 == std::string::npos) break;
                std::string tc_obj = tc_arr.substr(tc_cur, f1 - tc_cur + 1);
                tc_cur = f1 + 1;

                ParsedToolCall tc;
                tc.id = get_json_str(tc_obj, "id");
                std::string fn_raw;
                std::string fn_obj = tc_obj;
                if (find_top_level_value(tc_obj, "function", fn_raw) && !fn_raw.empty() && fn_raw[0] == '{') {
                    fn_obj = fn_raw;
                }
                tc.name = get_json_str(fn_obj, "name");
                std::string args_raw;
                if (find_top_level_value(fn_obj, "arguments", args_raw) && !args_raw.empty()) {
                    if (args_raw[0] == '\"') {
                        size_t p = 0;
                        tc.arguments = parse_json_string(args_raw, p);
                    } else if (args_raw[0] == '{') {
                        tc.arguments = args_raw;
                    }
                }
                if (tc.arguments.empty()) tc.arguments = "{}";
                if (!tc.name.empty()) m.tool_calls.push_back(std::move(tc));
            }
        }
        if (!m.role.empty()) msgs.push_back(std::move(m));
    }
    return msgs;
}

using ToolSchemaMap = std::unordered_map<std::string, std::unordered_map<std::string, std::string>>;

struct ParsedTools {
    std::vector<std::string> compact_defs; // one single-line JSON object per tool
    ToolSchemaMap            param_types;  // func_name -> param_name -> JSON schema type
};

ParsedTools parse_tools(const std::string& body) {
    ParsedTools pt;
    std::string arr;
    if (!find_top_level_value(body, "tools", arr) || arr.empty() || arr[0] != '[') return pt;

    size_t cur = 1;
    while (cur < arr.size()) {
        while (cur < arr.size() && (std::isspace(static_cast<unsigned char>(arr[cur])) || arr[cur] == ',')) ++cur;
        if (cur >= arr.size() || arr[cur] == ']') break;
        if (arr[cur] != '{') { cur = skip_json_value(arr, cur); continue; }
        size_t o1 = find_matching_delim(arr, cur, '{', '}');
        if (o1 == std::string::npos) break;
        std::string tool_obj = arr.substr(cur, o1 - cur + 1);
        cur = o1 + 1;

        std::string fn_raw;
        std::string fn_obj = tool_obj;
        if (find_top_level_value(tool_obj, "function", fn_raw) && !fn_raw.empty() && fn_raw[0] == '{') {
            fn_obj = fn_raw;
            if (get_json_str(tool_obj, "type") == "function") {
                pt.compact_defs.push_back(compact_json(tool_obj));
            } else {
                pt.compact_defs.push_back("{\"type\":\"function\",\"function\":" + compact_json(fn_raw) + "}");
            }
        } else {
            pt.compact_defs.push_back("{\"type\":\"function\",\"function\":" + compact_json(tool_obj) + "}");
        }

        // Extract parameter types for accurate XML -> JSON argument reconstruction
        std::string fn_name = get_json_str(fn_obj, "name");
        std::string params_raw, props_raw;
        if (!fn_name.empty() &&
            find_top_level_value(fn_obj, "parameters", params_raw) &&
            find_top_level_value(params_raw, "properties", props_raw)) {
            for (const auto& [pname, pdef] : parse_top_level_kv(props_raw)) {
                std::string ptype = get_json_str(pdef, "type");
                if (!ptype.empty()) {
                    pt.param_types[fn_name][pname] = ptype;
                }
            }
        }
    }
    return pt;
}

// Render historical assistant tool_calls using Qwen4's exact native XML format:
//   <tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n</tool_call>
std::string render_qwen4_tool_calls_xml(const std::vector<ParsedToolCall>& calls) {
    std::ostringstream oss;
    for (const auto& tc : calls) {
        oss << "<tool_call>\n<function=" << tc.name << ">\n";
        for (const auto& [k, v_raw] : parse_top_level_kv(tc.arguments)) {
            oss << "<parameter=" << k << ">\n";
            if (!v_raw.empty() && v_raw[0] == '\"') {
                size_t p = 0;
                oss << parse_json_string(v_raw, p);
            } else {
                oss << v_raw;
            }
            oss << "\n</parameter>\n";
        }
        oss << "</function>\n</tool_call>";
    }
    return oss.str();
}

// Exact reproduction of Qwen4-35B-A3B's embedded GGUF Jinja chat template!
std::string format_qwen4_chat_prompt(const std::vector<RichMessage>& raw_msgs,
                                     const ParsedTools& tools,
                                     const std::string& effort,
                                     bool add_generation_prompt = true) {
    std::ostringstream oss;
    // 1. System header with Reasoning effort + optional Tools schema
    oss << "<|im_start|>system\nReasoning effort is set to " << effort << ".";
    if (!tools.compact_defs.empty()) {
        oss << "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            << "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
        for (const auto& td : tools.compact_defs) {
            oss << td << "\n";
        }
        oss << "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
            << "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
            << "{parameter-value}\n</parameter>\n</function>\n</tool_call>";
    }
    oss << "<|im_end|>\n";

    // 2. Sort consecutive tool-result runs to match preceding assistant tool_calls[].id (exact Qwen4 Jinja semantics)
    std::vector<RichMessage> ordered;
    ordered.reserve(raw_msgs.size());
    std::vector<std::string> last_call_ids;
    std::vector<std::pair<int, RichMessage>> pending_tools;
    bool unresolved = false;

    auto flush_pending = [&]() {
        if (pending_tools.empty()) return;
        if (!unresolved) {
            std::stable_sort(pending_tools.begin(), pending_tools.end(),
                             [](const auto& a, const auto& b) { return a.first < b.first; });
        }
        for (auto& item : pending_tools) {
            ordered.push_back(std::move(item.second));
        }
        pending_tools.clear();
        unresolved = false;
    };

    for (const auto& m : raw_msgs) {
        if (m.role != "tool") {
            flush_pending();
            if (m.role == "assistant") {
                last_call_ids.clear();
                for (const auto& tc : m.tool_calls) {
                    if (!tc.id.empty()) last_call_ids.push_back(tc.id);
                }
            }
            ordered.push_back(m);
        } else {
            int pos_idx = -1;
            if (!m.tool_call_id.empty()) {
                for (size_t k = 0; k < last_call_ids.size(); ++k) {
                    if (last_call_ids[k] == m.tool_call_id) {
                        pos_idx = static_cast<int>(k);
                        break;
                    }
                }
            }
            if (pos_idx < 0) unresolved = true;
            pending_tools.emplace_back(pos_idx, m);
        }
    }
    flush_pending();

    // 3. Render ordered messages
    for (const auto& m : ordered) {
        std::string role = (m.role == "developer") ? "system" : m.role;
        if (role == "system" || role == "user") {
            oss << "<|im_start|>" << role << "\n" << m.content << "<|im_end|>\n";
        } else if (role == "assistant") {
            std::string body_txt = trim_ws(m.content);
            std::string reas_txt = trim_ws(m.reasoning);
            oss << "<|im_start|>assistant\n<think>" << reas_txt << "</think>" << body_txt;
            if (!m.tool_calls.empty()) {
                oss << render_qwen4_tool_calls_xml(m.tool_calls);
            }
            oss << "<|im_end|>\n";
        } else if (role == "tool") {
            oss << "<|im_start|>tool\n" << m.content << "\n<|im_end|>\n";
        }
    }

    // 4. Generation prompt
    if (add_generation_prompt) {
        oss << "<|im_start|>assistant\n<think>";
        if (effort == "off") {
            oss << "</think>";
        }
    }
    return oss.str();
}

bool is_valid_json_number(const std::string& s) {
    if (s.empty()) return false;
    char* endp = nullptr;
    (void)std::strtod(s.c_str(), &endp);
    if (endp != s.c_str() + s.size()) return false;
    // Reject leading-zero integers like "007" (strings, not JSON numbers!)
    size_t i = (s[0] == '-') ? 1 : 0;
    if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) return false;
    if (s[i] == '0' && i + 1 < s.size() && std::isdigit(static_cast<unsigned char>(s[i + 1]))) return false;
    return true;
}

std::string serialize_param_value_json(const std::string& raw_val, const std::string& schema_type) {
    if (schema_type == "string") {
        return "\"" + json_escape(raw_val) + "\"";
    }
    const std::string trimmed = trim_ws(raw_val);
    if (trimmed == "true" || trimmed == "false" || trimmed == "null") {
        return trimmed;
    }
    if (is_valid_json_number(trimmed)) {
        return trimmed;
    }
    if (trimmed.size() >= 2 &&
        ((trimmed.front() == '{' && trimmed.back() == '}') ||
         (trimmed.front() == '[' && trimmed.back() == ']'))) {
        return trimmed;
    }
    return "\"" + json_escape(raw_val) + "\"";
}

struct ParsedQwen4Response {
    std::string                 content;
    std::string                 reasoning_content;
    std::vector<ParsedToolCall> tool_calls;
};

// Parse Qwen4 output: extracts `<think>...</think>`, native XML `<tool_call><function=NAME><parameter=K>V</parameter></function></tool_call>`,
// AND fallback Qwen3 JSON `<tool_call>{"name":..., "arguments":...}</tool_call>`.
ParsedQwen4Response parse_qwen4_response(const std::string& raw_text, const ToolSchemaMap& param_types, uint64_t req_seq = 1) {
    ParsedQwen4Response res;
    std::string body = raw_text;

    // 1. Extract <think>...</think> block if present
    size_t close_th = body.find("</think>");
    if (close_th != std::string::npos) {
        size_t open_th = body.find("<think>");
        if (open_th != std::string::npos && open_th < close_th) {
            res.reasoning_content = trim_ws(body.substr(open_th + 7, close_th - (open_th + 7)));
        } else {
            res.reasoning_content = trim_ws(body.substr(0, close_th));
        }
        body = body.substr(close_th + 8);
    }

    // 2. Parse <tool_call>...</tool_call> blocks
    std::string clean;
    size_t pos = 0;
    int idx = 0;
    const std::string id_prefix = "call_" + std::to_string(req_seq) + "_";
    while (pos < body.size()) {
        size_t t0 = body.find("<tool_call>", pos);
        if (t0 == std::string::npos) {
            clean.append(body, pos, std::string::npos);
            break;
        }
        clean.append(body, pos, t0 - pos);
        size_t t1 = body.find("</tool_call>", t0 + 11);
        if (t1 == std::string::npos) {
            // Tolerate truncated closing tag if </function> exists
            size_t fn_end = body.find("</function>", t0 + 11);
            if (fn_end == std::string::npos) {
                clean.append(body, t0, std::string::npos);
                break;
            }
            t1 = fn_end + 11;
        }
        std::string inner = body.substr(t0 + 11, t1 - (t0 + 11));
        pos = (t1 + 12 <= body.size() && body.compare(t1, 12, "</tool_call>") == 0) ? (t1 + 12) : t1;

        // Format A: Qwen4 Native XML (<function=NAME><parameter=KEY>VAL</parameter></function>)
        size_t fpos = 0;
        bool parsed_xml = false;
        while (true) {
            size_t f0 = inner.find("<function=", fpos);
            if (f0 == std::string::npos) break;
            size_t fn_start = f0 + 10;
            size_t fgt = inner.find_first_of(">\r\n<", fn_start);
            if (fgt == std::string::npos) break;
            std::string fn_name = trim_ws(inner.substr(fn_start, fgt - fn_start));
            size_t body_start = (inner[fgt] == '>') ? (fgt + 1) : fgt;
            if (body_start > inner.size()) body_start = inner.size();
            size_t fend = inner.find("</function>", body_start);
            std::string fn_body = (fend != std::string::npos)
                ? inner.substr(body_start, fend - body_start)
                : inner.substr(body_start);
            fpos = (fend != std::string::npos) ? (fend + 11) : inner.size();

            std::ostringstream args_js;
            args_js << "{";
            bool first_param = true;
            size_t pcur = 0;
            const auto fn_schema_it = param_types.find(fn_name);
            while (true) {
                size_t p0 = fn_body.find("<parameter=", pcur);
                if (p0 == std::string::npos) break;
                size_t pname_start = p0 + 11;
                size_t pgt = fn_body.find_first_of(">\r\n<", pname_start);
                if (pgt == std::string::npos) break;
                std::string pname = trim_ws(fn_body.substr(pname_start, pgt - pname_start));
                size_t val_start = (fn_body[pgt] == '>') ? (pgt + 1) : pgt;
                if (val_start > fn_body.size()) val_start = fn_body.size();
                size_t pend = fn_body.find("</parameter>", val_start);
                if (pend == std::string::npos) break;
                std::string pval = fn_body.substr(val_start, pend - val_start);
                pcur = pend + 12;

                if (pname.empty()) continue;

                // Strip exact template wrapper newlines: <parameter=k>\n{v}\n</parameter>
                if (!pval.empty() && pval.front() == '\r') pval.erase(pval.begin());
                if (!pval.empty() && pval.front() == '\n') pval.erase(pval.begin());
                if (!pval.empty() && pval.back() == '\n')  pval.pop_back();
                if (!pval.empty() && pval.back() == '\r')  pval.pop_back();

                std::string stype;
                if (fn_schema_it != param_types.end()) {
                    auto pit = fn_schema_it->second.find(pname);
                    if (pit != fn_schema_it->second.end()) stype = pit->second;
                }
                if (!first_param) args_js << ",";
                first_param = false;
                args_js << "\"" << json_escape(pname) << "\":" << serialize_param_value_json(pval, stype);
            }
            args_js << "}";
            if (!fn_name.empty()) {
                res.tool_calls.push_back({id_prefix + std::to_string(++idx), fn_name, args_js.str()});
                parsed_xml = true;
            }
        }

        // Format B: Qwen3 JSON fallback ({"name": "...", "arguments": {...}})
        if (!parsed_xml) {
            std::string trimmed_in = trim_ws(inner);
            if (!trimmed_in.empty() && trimmed_in.front() == '{') {
                std::string fn_name = get_json_str(trimmed_in, "name");
                std::string args_raw;
                std::string args_js = "{}";
                if (find_top_level_value(trimmed_in, "arguments", args_raw) && !args_raw.empty()) {
                    if (args_raw[0] == '{') {
                        args_js = compact_json(args_raw);
                    } else if (args_raw[0] == '\"') {
                        size_t p = 0;
                        args_js = parse_json_string(args_raw, p);
                    }
                }
                if (!fn_name.empty()) {
                    res.tool_calls.push_back({id_prefix + std::to_string(++idx), fn_name, args_js});
                }
            }
        }
    }

    res.content = trim_ws(clean);
    return res;
}

void send_all(int fd, const std::string& data) {
    size_t sent = 0;
    while (sent < data.size()) {
        ssize_t n = ::send(fd, data.data() + sent, data.size() - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (n == 0) break;
        sent += static_cast<size_t>(n);
    }
}

// Decode HTTP Transfer-Encoding: chunked body from `raw_chunked` (reading more bytes from `fd` as needed).
bool decode_chunked_body(int fd, std::string& raw_buf, std::string& out_body) {
    constexpr size_t kMaxBody = 32ULL * 1024ULL * 1024ULL;
    std::vector<char> tmp(65536);
    out_body.clear();
    size_t pos = 0;

    auto ensure_bytes = [&](size_t need) -> bool {
        while (raw_buf.size() < need) {
            if (raw_buf.size() > kMaxBody + 65536) return false;
            ssize_t n = ::recv(fd, tmp.data(), tmp.size(), 0);
            if (n < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (n == 0) return false;
            raw_buf.append(tmp.data(), static_cast<size_t>(n));
        }
        return true;
    };

    while (true) {
        size_t crlf = raw_buf.find("\r\n", pos);
        while (crlf == std::string::npos) {
            if (!ensure_bytes(raw_buf.size() + 1)) return false;
            crlf = raw_buf.find("\r\n", pos);
        }
        std::string sz_line = raw_buf.substr(pos, crlf - pos);
        size_t semi = sz_line.find(';');
        if (semi != std::string::npos) sz_line.resize(semi);
        size_t chunk_sz = static_cast<size_t>(std::strtoull(sz_line.c_str(), nullptr, 16));
        pos = crlf + 2;
        if (chunk_sz == 0) {
            return true;
        }
        if (out_body.size() + chunk_sz > kMaxBody) return false;
        if (!ensure_bytes(pos + chunk_sz + 2)) return false;
        out_body.append(raw_buf, pos, chunk_sz);
        pos += chunk_sz + 2; // skip trailing \r\n
    }
}

bool read_http_request(int fd, std::string& method, std::string& path, std::string& body) {
    constexpr size_t kMaxBody = 32ULL * 1024ULL * 1024ULL;
    std::string raw;
    raw.reserve(16384);
    std::vector<char> buf(65536);
    size_t header_end = std::string::npos;

    while (header_end == std::string::npos) {
        ssize_t n = ::recv(fd, buf.data(), buf.size(), 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        raw.append(buf.data(), static_cast<size_t>(n));
        header_end = raw.find("\r\n\r\n");
        if (raw.size() > 1024ULL * 1024ULL && header_end == std::string::npos) return false;
    }

    std::string hdr = raw.substr(0, header_end);
    size_t line_end = hdr.find("\r\n");
    std::string req_line = (line_end != std::string::npos) ? hdr.substr(0, line_end) : hdr;
    {
        std::istringstream iss(req_line);
        iss >> method >> path;
    }
    // Strip optional query string from path
    size_t qpos = path.find('?');
    if (qpos != std::string::npos) path.resize(qpos);

    std::string hdr_low = hdr;
    std::transform(hdr_low.begin(), hdr_low.end(), hdr_low.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });

    // Honor HTTP/1.1 Expect: 100-continue (sent by curl / Node / Bun on large POST bodies!)
    if (hdr_low.find("expect: 100-continue") != std::string::npos) {
        send_all(fd, "HTTP/1.1 100 Continue\r\n\r\n");
    }

    std::string remainder = raw.substr(header_end + 4);
    if (hdr_low.find("transfer-encoding:") != std::string::npos &&
        hdr_low.find("chunked") != std::string::npos) {
        return decode_chunked_body(fd, remainder, body);
    }

    size_t content_len = 0;
    size_t cl_pos = hdr_low.find("content-length:");
    if (cl_pos != std::string::npos) {
        content_len = static_cast<size_t>(std::strtoull(hdr.c_str() + cl_pos + 15, nullptr, 10));
        if (content_len > kMaxBody) return false;
    }

    body = std::move(remainder);
    if (content_len > body.size()) body.reserve(content_len);
    while (body.size() < content_len) {
        ssize_t n = ::recv(fd, buf.data(), buf.size(), 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (n == 0) break;
        body.append(buf.data(), static_cast<size_t>(n));
    }
    if (content_len > 0 && body.size() > content_len) {
        body.resize(content_len);
    }
    return true;
}

// Return length of longest suffix of `s` that is a proper prefix of `tag` (e.g. "<tool_call>").
size_t partial_tag_suffix_len(const std::string& s, const char* tag, size_t tag_len) {
    const size_t max_k = std::min(s.size(), tag_len - 1);
    for (size_t k = max_k; k >= 1; --k) {
        if (s.compare(s.size() - k, k, tag, k) == 0) return k;
    }
    return 0;
}

// Return byte length (0..3) of any trailing incomplete UTF-8 multi-byte sequence at the end of `s`.
// Complete UTF-8 codepoints and invalid orphan bytes return 0 so streaming never stalls.
size_t trailing_incomplete_utf8_len(const std::string& s) {
    const size_t n = s.size();
    if (n == 0) return 0;
    const size_t max_back = std::min<size_t>(n, 3);
    for (size_t back = 1; back <= max_back; ++back) {
        const unsigned char b = static_cast<unsigned char>(s[n - back]);
        if ((b & 0xC0u) == 0x80u) continue; // continuation byte: scan left for lead byte
        size_t need = 1;
        if (b >= 0xC2u && b <= 0xDFu)      need = 2;
        else if (b >= 0xE0u && b <= 0xEFu) need = 3;
        else if (b >= 0xF0u && b <= 0xF4u) need = 4;
        else return 0;
        return (back < need) ? back : 0;
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    struct sigaction sa{};
    sa.sa_handler = on_sigint;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0; // NO SA_RESTART -> SIGTERM/SIGINT interrupts accept/poll immediately!
    sigaction(SIGINT, &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);

    std::string model_path;
    std::string mtp_override_path;
    std::string host = "0.0.0.0";
    int port = 8080;
    bool prefix_cache = true;
    bool mtp_adaptive = false;
    int  prompt_lookup_flag = -1; // -1 = auto (ON by default when use_mtp=true), 0 = OFF, 1 = ON
    int  hybrid_router_flag = -1; // -1 = auto (ON when both DFlash2 and MTP loaded), 0 = OFF, 1 = ON
    int32_t lookup_max = 6;

    strix::RuntimeOptions opts{};
    opts.max_seq_len = 16384;
    opts.max_batch   = 512;
    opts.use_mtp     = true;
    opts.mtp_depth   = 2;
    if (const char* e = std::getenv("STRIX_HYBRID_ROUTER")) {
        hybrid_router_flag = (std::atoi(e) != 0) ? 1 : 0;
        if (hybrid_router_flag == 1) opts.use_mtp = true;
    }
    if (const char* e = std::getenv("STRIX_DRAFTER_LONG_CTX")) {
        const int32_t v = std::atoi(e);
        if (v > 0) opts.drafter_long_ctx = v;
    }

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next_val = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "-m" || a == "--model")          model_path = next_val();
        else if (a == "--engram" || a == "--ple") opts.engram_gguf_path = next_val();
        else if (a == "--mtp-gguf")               opts.mtp_gguf_path = next_val();
        else if (a == "--mtp-override")           mtp_override_path = next_val();
        else if (a == "--dflash2")                opts.dflash2_gguf_path = next_val();
        else if (a == "--dflash2-bf16")           opts.dflash2_quant_mode = 0;
        else if (a == "--dflash2-q8")             opts.dflash2_quant_mode = 1;
        else if (a == "--dflash2-q4k")            opts.dflash2_quant_mode = 2;
        else if (a == "--dflash2-full-lmhead")    opts.dflash2_full_lmhead = true;
        else if (a == "--dflash2-depth")          opts.dflash2_depth = std::clamp(std::atoi(next_val().c_str()), 1, 7);
        else if (a == "--hybrid-router")          { hybrid_router_flag = 1; opts.use_mtp = true; }
        else if (a == "--no-hybrid-router")       hybrid_router_flag = 0;
        else if (a == "--drafter-long-ctx")       opts.drafter_long_ctx = std::max(0, std::atoi(next_val().c_str()));
        else if (a == "--shortlist")              opts.shortlist_path = next_val();
        else if (a == "--csv-svd")                opts.csv_svd_path = next_val();
        else if (a == "--shader-dir")             opts.shader_dir = next_val();
        else if (a == "--host")                   host = next_val();
        else if (a == "--port")                   port = std::atoi(next_val().c_str());
        else if (a == "--ctx" || a == "-c")       opts.max_seq_len = std::atoi(next_val().c_str());
        else if (a == "--batch" || a == "-b")     opts.max_batch = std::atoi(next_val().c_str());
        else if (a == "--mtp")                    opts.use_mtp = (std::atoi(next_val().c_str()) != 0);
        else if (a == "--mtp-depth")              opts.mtp_depth = std::atoi(next_val().c_str());
        else if (a == "--mtp-adaptive")           { opts.use_mtp = true; mtp_adaptive = true; }
        else if (a == "--prompt-lookup")          prompt_lookup_flag = 1;
        else if (a == "--no-prompt-lookup")       prompt_lookup_flag = 0;
        else if (a == "--lookup-max")             lookup_max = std::atoi(next_val().c_str());
        else if (a == "--tree")                   { opts.use_mtp = true; opts.use_tree_mtp = true; }
        else if (a == "--cpu-shortlist")          opts.use_cpu_shortlist = true;
        else if (a == "--use-csv-svd")            opts.use_csv_svd = true;
        else if (a == "--adaptive-k")             opts.adaptive_k_threshold = std::strtof(next_val().c_str(), nullptr);
        else if (a == "--adaptive-k-min")         opts.adaptive_k_min = std::atoi(next_val().c_str());
        else if (a == "--moe-spec")               opts.moe_spec_budget = std::atoi(next_val().c_str());
        else if (a == "--bf16-gdn")               opts.use_bf16_deltanet_state = true;
        else if (a == "--hadamard")               opts.use_hadamard_tier2 = true;
        else if (a == "--kv") {
            std::string kv = next_val();
            if (kv == "int8" || kv == "q8" || kv == "q8_0") opts.use_int8_kv = true;
            else if (kv == "fp16" || kv == "f16") opts.use_int8_kv = false;
            else { std::fprintf(stderr, "Invalid --kv value '%s' (expected fp16|int8)\n", kv.c_str()); return 2; }
        }
        else if (a == "--no-prefix-cache")        prefix_cache = false;
    }

    if (model_path.empty()) {
        std::fprintf(stderr, "Usage: %s -m <trunk.gguf> [--engram <ple.gguf>] [--shortlist <bin>] [--port 8080]\n", argv[0]);
        return 2;
    }

    strix::StrixEngineImpl engine;
    const bool enable_prompt_lookup = (prompt_lookup_flag >= 0) ? (prompt_lookup_flag != 0) : opts.use_mtp;
    engine.enable_prefix_cache = prefix_cache;
    engine.speculator.set_adaptive_depth(mtp_adaptive, 4);
    engine.speculator.set_prompt_lookup(enable_prompt_lookup, lookup_max, 3);
    if (!mtp_override_path.empty()) {
        engine.runner.set_mtp_override_path(mtp_override_path);
    }
    std::string err;
    if (!engine.runner.init(opts, model_path, &err)) {
        std::fprintf(stderr, "[strix-serve] INIT FAILED: %s\n", err.c_str());
        return 1;
    }
    const bool both_drafters = engine.runner.dflash2().valid() && opts.use_mtp && engine.runner.weights().has_mtp_layer;
    opts.hybrid_router = (hybrid_router_flag >= 0) ? (hybrid_router_flag != 0) : both_drafters;
    engine.speculator.set_hybrid_router(opts.hybrid_router, opts.drafter_long_ctx);

    int srv = ::socket(AF_INET, SOCK_STREAM, 0);
    int optval = 1;
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &optval, sizeof(optval));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(static_cast<uint16_t>(port));
    ::inet_pton(AF_INET, host.c_str(), &addr.sin_addr);
    if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || ::listen(srv, 16) != 0) {
        std::fprintf(stderr, "[strix-serve] Failed to bind/listen on %s:%d\n", host.c_str(), port);
        ::close(srv);
        return 1;
    }

    std::printf("[strix-serve] Listening on http://%s:%d (Qwen4-35B-A3B, Vulkan 1.4 RADV, KV=%s, Batch=%d, MTP=%s%s, DFlash2=%s, Lookup=%s(max=%d), HybridRouter=%s(long_ctx=%d), PrefixCache=%s, Hadamard=%s)\n",
                host.c_str(), port,
                opts.use_int8_kv ? "INT8" : "FP16",
                engine.runner.config().max_batch,
                opts.use_mtp ? "ON" : "OFF",
                mtp_adaptive ? "(adaptive)" : "",
                engine.runner.dflash2().valid() ? (engine.runner.dflash2().quant_mode() == 2 ? "ON(Q4_K)" : (engine.runner.dflash2().quant_mode() == 1 ? "ON(Q8_0)" : "ON(BF16)")) : "OFF",
                engine.speculator.prompt_lookup_enabled() ? "ON" : "OFF",
                engine.speculator.lookup_max(),
                engine.speculator.hybrid_router_enabled() ? "ON" : "OFF",
                engine.speculator.drafter_long_ctx(),
                prefix_cache ? "ON" : "OFF",
                engine.runner.options().use_hadamard_tier2 ? "ON" : "OFF");
    std::fflush(stdout);

    while (g_running) {
        struct pollfd pfd{};
        pfd.fd     = srv;
        pfd.events = POLLIN;
        int pr = ::poll(&pfd, 1, 250);
        if (pr <= 0) continue;
        int cfd = ::accept(srv, nullptr, nullptr);
        if (cfd < 0) continue;
        int nodelay = 1;
        ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));

        std::string method, path, body;
        if (!read_http_request(cfd, method, path, body)) {
            ::close(cfd);
            continue;
        }

        if (method == "OPTIONS") {
            std::string resp = std::string("HTTP/1.1 204 No Content\r\n")
                             + kCorsHeaders
                             + "Content-Length: 0\r\nConnection: close\r\n\r\n";
            send_all(cfd, resp);
            ::close(cfd);
            continue;
        }

        if (path == "/health" || path == "/v1/models" || path == "/models") {
            std::string json = (path == "/health")
                ? "{\"status\":\"ok\"}"
                : "{\"object\":\"list\",\"data\":[{\"id\":\"qwen4-35b-a3b\",\"object\":\"model\",\"created\":1733356800,\"owned_by\":\"glacier-strix\"}]}";
            std::string resp = std::string("HTTP/1.1 200 OK\r\n")
                             + kCorsHeaders
                             + "Content-Type: application/json\r\nContent-Length: "
                             + std::to_string(json.size()) + "\r\nConnection: close\r\n\r\n" + json;
            send_all(cfd, resp);
            ::close(cfd);
            continue;
        }

        if (method == "POST" && (path == "/v1/chat/completions" || path == "/chat/completions")) {
            const uint64_t req_seq  = ++g_req_seq;
            const std::string req_id = "chatcmpl-strix-" + std::to_string(req_seq);
            const int64_t created_ts = static_cast<int64_t>(std::time(nullptr));

            const auto msgs   = parse_messages_rich(body);
            const auto tools  = parse_tools(body);
            const bool stream = get_json_bool(body, "stream", false);

            // Support both max_tokens and OpenAI max_completion_tokens; dynamically default to min(32768, remaining_ctx)
            double raw_max_tok = get_json_num(body, "max_tokens", -1.0);
            if (raw_max_tok <= 0.0) {
                raw_max_tok = get_json_num(body, "max_completion_tokens", -1.0);
            }

            const float temp    = static_cast<float>(get_json_num(body, "temperature", 0.0));
            const float top_p   = static_cast<float>(get_json_num(body, "top_p", 0.95));
            const int32_t top_k = static_cast<int32_t>(get_json_num(body, "top_k", 20));

            // Resolve thinking / reasoning_effort from top-level AND chat_template_kwargs
            bool has_en = false;
            bool thinking = get_json_bool(body, "enable_thinking", false, &has_en);
            std::string effort = get_json_str(body, "reasoning_effort", "");
            std::string ctk_raw;
            if (find_top_level_value(body, "chat_template_kwargs", ctk_raw) && !ctk_raw.empty() && ctk_raw[0] == '{') {
                bool ctk_has_en = false;
                bool ctk_en = get_json_bool(ctk_raw, "enable_thinking", thinking, &ctk_has_en);
                if (ctk_has_en) { thinking = ctk_en; has_en = true; }
                std::string ctk_eff = get_json_str(ctk_raw, "reasoning_effort", "");
                if (!ctk_eff.empty()) effort = ctk_eff;
            }
            if (effort.empty()) {
                effort = (has_en && thinking) ? "high" : "off";
            } else if (has_en && !thinking) {
                effort = "off";
            }
            const bool enable_thinking_eff = (effort != "off");

            const std::string prompt = format_qwen4_chat_prompt(msgs, tools, effort, /*add_generation_prompt=*/true);
            const auto prompt_ids    = engine.runner.tokenizer().encode(prompt, true);

            const int32_t max_ctx = engine.runner.config().max_seq_len;
            if (static_cast<int32_t>(prompt_ids.size()) >= max_ctx - 8) {
                std::string err_js = "{\"error\":{\"message\":\"Prompt exceeds server context length ("
                                   + std::to_string(prompt_ids.size()) + " >= " + std::to_string(max_ctx)
                                   + ")\",\"type\":\"invalid_request_error\"}}";
                std::string resp = std::string("HTTP/1.1 400 Bad Request\r\n")
                                 + kCorsHeaders
                                 + "Content-Type: application/json\r\nContent-Length: "
                                 + std::to_string(err_js.size()) + "\r\nConnection: close\r\n\r\n" + err_js;
                send_all(cfd, resp);
                ::close(cfd);
                continue;
            }
            const int32_t remaining_ctx = std::max<int32_t>(1, max_ctx - static_cast<int32_t>(prompt_ids.size()) - 8);
            const int32_t max_tok = (raw_max_tok <= 0.0)
                ? std::min<int32_t>(32768, remaining_ctx)
                : std::min<int32_t>(std::max<int32_t>(1, static_cast<int32_t>(raw_max_tok)), remaining_ctx);

            strix_gen_params_t gp{};
            gp.max_tokens      = max_tok;
            gp.temperature     = temp;
            gp.top_k           = top_k;
            gp.top_p           = top_p;
            gp.enable_thinking = enable_thinking_eff ? 1 : 0;

            strix_metrics_t metrics{};

            if (stream) {
                std::string hdr = std::string("HTTP/1.1 200 OK\r\n")
                                + kCorsHeaders
                                + "Content-Type: text/event-stream\r\n"
                                  "Cache-Control: no-cache\r\n"
                                  "X-Accel-Buffering: no\r\n"
                                  "Connection: close\r\n\r\n";
                send_all(cfd, hdr);

                const std::string chunk_pfx = "data: {\"id\":\"" + req_id
                                            + "\",\"object\":\"chat.completion.chunk\",\"created\":"
                                            + std::to_string(created_ts)
                                            + ",\"model\":\"qwen4-35b-a3b\",\"choices\":[{\"index\":0,\"delta\":";

                // Initial OpenAI role chunk (expected by Vercel AI SDK / OpenCode!)
                send_all(cfd, chunk_pfx + "{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n");

                struct StreamCtx {
                    int         fd;
                    bool        filter_tool_xml;
                    bool        in_tool_call;
                    std::string chunk_pfx;
                    std::string full_text;
                    std::string hold_buf;
                    std::string utf8_pending;
                    std::string pending_sse;

                    void emit_raw_chunk(const std::string& text) {
                        if (text.empty()) return;
                        pending_sse += chunk_pfx;
                        pending_sse += "{\"content\":\"";
                        pending_sse += json_escape(text);
                        pending_sse += "\"},\"finish_reason\":null}]}\n\n";
                    }

                    // Buffer trailing incomplete UTF-8 lead bytes (1..3 B) until the next BPE token completes them!
                    void emit_content(const std::string& text) {
                        if (text.empty()) return;
                        utf8_pending.append(text);
                        const size_t rem = trailing_incomplete_utf8_len(utf8_pending);
                        const size_t ready = utf8_pending.size() - rem;
                        if (ready > 0) {
                            emit_raw_chunk(utf8_pending.substr(0, ready));
                            utf8_pending.erase(0, ready);
                        }
                    }

                    void flush_utf8_tail() {
                        if (!utf8_pending.empty()) {
                            const size_t rem = trailing_incomplete_utf8_len(utf8_pending);
                            if (rem < utf8_pending.size()) {
                                emit_raw_chunk(utf8_pending.substr(0, utf8_pending.size() - rem));
                            }
                            utf8_pending.clear();
                        }
                    }
                };
                StreamCtx sctx{cfd, !tools.compact_defs.empty(), false, chunk_pfx, "", "", "", ""};
                sctx.full_text.reserve(static_cast<size_t>(std::max<int32_t>(64, max_tok)) * 6);
                sctx.pending_sse.reserve(4096);

                auto cb = [](int32_t /*tok*/, const char* piece, void* ud) -> int {
                    auto* ctx = static_cast<StreamCtx*>(ud);
                    ctx->full_text.append(piece);
                    if (!ctx->filter_tool_xml) {
                        ctx->emit_content(piece);
                        return 0;
                    }
                    // Stream prose immediately while suppressing raw <tool_call>...</tool_call> XML
                    // (which is emitted as structured OpenAI delta.tool_calls at end of stream!)
                    ctx->hold_buf.append(piece);
                    while (!ctx->hold_buf.empty()) {
                        if (ctx->in_tool_call) {
                            size_t end_p = ctx->hold_buf.find("</tool_call>");
                            if (end_p == std::string::npos) {
                                // Keep only tail up to 11 chars in case "</tool_call>" spans boundary
                                if (ctx->hold_buf.size() > 11) {
                                    ctx->hold_buf.erase(0, ctx->hold_buf.size() - 11);
                                }
                                break;
                            }
                            ctx->hold_buf.erase(0, end_p + 12);
                            ctx->in_tool_call = false;
                        } else {
                            size_t start_p = ctx->hold_buf.find("<tool_call>");
                            if (start_p != std::string::npos) {
                                if (start_p > 0) {
                                    ctx->emit_content(ctx->hold_buf.substr(0, start_p));
                                }
                                ctx->hold_buf.erase(0, start_p + 11);
                                ctx->in_tool_call = true;
                            } else {
                                size_t keep = partial_tag_suffix_len(ctx->hold_buf, "<tool_call>", 11);
                                size_t emit_len = ctx->hold_buf.size() - keep;
                                if (emit_len > 0) {
                                    ctx->emit_content(ctx->hold_buf.substr(0, emit_len));
                                    ctx->hold_buf.erase(0, emit_len);
                                }
                                break;
                            }
                        }
                    }
                    return 0;
                };
                auto flush_cb = [](void* ud) {
                    auto* ctx = static_cast<StreamCtx*>(ud);
                    if (!ctx->pending_sse.empty()) {
                        send_all(ctx->fd, ctx->pending_sse);
                        ctx->pending_sse.clear();
                    }
                };

                engine.round_flush_cb = flush_cb;
                engine.round_flush_ud = &sctx;
                engine.generate(prompt_ids.data(), static_cast<int32_t>(prompt_ids.size()), gp, cb, &sctx, &metrics);
                engine.round_flush_cb = nullptr;
                engine.round_flush_ud = nullptr;
                if (!sctx.in_tool_call && !sctx.hold_buf.empty()) {
                    sctx.emit_content(sctx.hold_buf);
                    sctx.hold_buf.clear();
                }
                sctx.flush_utf8_tail();
                flush_cb(&sctx);

                const int32_t cache_n  = engine.last_cache_n;
                const int32_t prompt_n = std::max<int32_t>(0, metrics.prompt_tokens - cache_n);

                const bool hit_limit = (metrics.generated_tokens >= gp.max_tokens)
                                    || (static_cast<int32_t>(prompt_ids.size()) + metrics.generated_tokens >= max_ctx - 8);
                std::string finish_reason = hit_limit ? "length" : "stop";
                if (!tools.compact_defs.empty()) {
                    auto parsed = parse_qwen4_response(sctx.full_text, tools.param_types, req_seq);
                    if (!parsed.tool_calls.empty()) {
                        finish_reason = "tool_calls";
                        std::ostringstream tcs;
                        tcs << chunk_pfx << "{\"tool_calls\":[";
                        for (size_t i = 0; i < parsed.tool_calls.size(); ++i) {
                            if (i > 0) tcs << ",";
                            tcs << "{\"index\":" << i << ",\"id\":\"" << json_escape(parsed.tool_calls[i].id)
                                << "\",\"type\":\"function\",\"function\":{\"name\":\""
                                << json_escape(parsed.tool_calls[i].name) << "\",\"arguments\":\""
                                << json_escape(parsed.tool_calls[i].arguments) << "\"}}";
                        }
                        tcs << "]},\"finish_reason\":null}]}\n\n";
                        send_all(cfd, tcs.str());
                    } else if (sctx.in_tool_call && hit_limit) {
                        sctx.emit_content("\n\n[Truncated at max_tokens=" + std::to_string(gp.max_tokens)
                            + " before </tool_call> closed — split large writes or raise output limit.]");
                        sctx.flush_utf8_tail();
                        flush_cb(&sctx);
                    }
                }

                // Chunk N-1: finish_reason chunk; Chunk N: final usage chunk (exact OpenAI stream_options spec!)
                std::ostringstream tail;
                tail << chunk_pfx << "{},\"finish_reason\":\"" << finish_reason << "\"}]}\n\n"
                     << "data: {\"id\":\"" << req_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                     << created_ts << ",\"model\":\"qwen4-35b-a3b\",\"choices\":[],"
                     << "\"usage\":{\"prompt_tokens\":" << metrics.prompt_tokens
                     << ",\"completion_tokens\":" << metrics.generated_tokens
                     << ",\"total_tokens\":" << (metrics.prompt_tokens + metrics.generated_tokens)
                     << ",\"prompt_tokens_details\":{\"cached_tokens\":" << cache_n << "}},"
                     << "\"timings\":{\"prompt_n\":" << prompt_n
                     << ",\"predicted_n\":" << metrics.generated_tokens
                     << ",\"prompt_ms\":" << metrics.prefill_ms
                     << ",\"predicted_ms\":" << metrics.decode_ms
                     << ",\"prompt_per_second\":" << metrics.prefill_tok_per_sec
                     << ",\"predicted_per_second\":" << metrics.decode_tok_per_sec
                     << ",\"cache_n\":" << cache_n << "}}\n\n"
                     << "data: [DONE]\n\n";
                send_all(cfd, tail.str());

                const auto& st = engine.speculator.stats();
                const double cache_pct = (metrics.prompt_tokens > 0)
                    ? (100.0 * static_cast<double>(cache_n) / static_cast<double>(metrics.prompt_tokens))
                    : 0.0;
                std::printf("[strix-serve] req#%llu prompt=%d cache=%d (%.1f%%) pp=%.1f t/s gen=%d tg=%.1f t/s ttft=%.0fms lookup=%lld(%lld/%lld) mtp=%lld(%lld/%lld) df=%lld(%lld/%lld) blk40=%lld(%lld/%lld) router=%s finish=%s\n",
                            static_cast<unsigned long long>(req_seq),
                            metrics.prompt_tokens, cache_n, cache_pct,
                            metrics.prefill_tok_per_sec,
                            metrics.generated_tokens, metrics.decode_tok_per_sec,
                            metrics.prefill_ms,
                            static_cast<long long>(st.lookup_rounds), static_cast<long long>(st.lookup_accepted), static_cast<long long>(st.lookup_drafted),
                            static_cast<long long>(st.mtp_rounds), static_cast<long long>(st.mtp_accepted), static_cast<long long>(st.mtp_drafted),
                            static_cast<long long>(st.dflash_rounds), static_cast<long long>(st.dflash_accepted), static_cast<long long>(st.dflash_drafted),
                            static_cast<long long>(st.blk40_rounds), static_cast<long long>(st.blk40_accepted), static_cast<long long>(st.blk40_drafted),
                            engine.speculator.hybrid_router().state_name(),
                            finish_reason.c_str());
                std::fflush(stdout);
            } else {
                std::string full_text;
                full_text.reserve(static_cast<size_t>(std::max<int32_t>(64, max_tok)) * 6 + 256);
                auto cb = [](int32_t /*tok*/, const char* piece, void* ud) -> int {
                    static_cast<std::string*>(ud)->append(piece);
                    return 0;
                };
                engine.generate(prompt_ids.data(), static_cast<int32_t>(prompt_ids.size()), gp, cb, &full_text, &metrics);
                const size_t rem_utf8 = trailing_incomplete_utf8_len(full_text);
                if (rem_utf8 > 0 && rem_utf8 <= full_text.size()) {
                    full_text.resize(full_text.size() - rem_utf8);
                }
                const int32_t cache_n  = engine.last_cache_n;
                const int32_t prompt_n = std::max<int32_t>(0, metrics.prompt_tokens - cache_n);

                auto parsed = parse_qwen4_response(full_text, tools.param_types, req_seq);
                if (const size_t rem_c = trailing_incomplete_utf8_len(parsed.content); rem_c > 0 && rem_c <= parsed.content.size()) {
                    parsed.content.resize(parsed.content.size() - rem_c);
                }
                if (const size_t rem_r = trailing_incomplete_utf8_len(parsed.reasoning_content); rem_r > 0 && rem_r <= parsed.reasoning_content.size()) {
                    parsed.reasoning_content.resize(parsed.reasoning_content.size() - rem_r);
                }

                std::ostringstream js;
                js << "{\"id\":\"" << req_id << "\",\"object\":\"chat.completion\",\"created\":" << created_ts
                   << ",\"model\":\"qwen4-35b-a3b\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
                   << json_escape(parsed.content) << "\"";
                if (!parsed.reasoning_content.empty()) {
                    js << ",\"reasoning_content\":\"" << json_escape(parsed.reasoning_content) << "\"";
                }
                if (!parsed.tool_calls.empty()) {
                    js << ",\"tool_calls\":[";
                    for (size_t i = 0; i < parsed.tool_calls.size(); ++i) {
                        if (i > 0) js << ",";
                        js << "{\"id\":\"" << json_escape(parsed.tool_calls[i].id)
                           << "\",\"type\":\"function\",\"function\":{\"name\":\""
                           << json_escape(parsed.tool_calls[i].name) << "\",\"arguments\":\""
                           << json_escape(parsed.tool_calls[i].arguments) << "\"}}";
                    }
                    js << "]";
                }
                const bool hit_limit = (metrics.generated_tokens >= gp.max_tokens)
                                    || (static_cast<int32_t>(prompt_ids.size()) + metrics.generated_tokens >= max_ctx - 8);
                const std::string finish_reason = !parsed.tool_calls.empty()
                    ? "tool_calls"
                    : (hit_limit ? "length" : "stop");
                js << "},\"finish_reason\":\"" << finish_reason << "\"}],"
                   << "\"usage\":{\"prompt_tokens\":" << metrics.prompt_tokens
                   << ",\"completion_tokens\":" << metrics.generated_tokens
                   << ",\"total_tokens\":" << (metrics.prompt_tokens + metrics.generated_tokens)
                   << ",\"prompt_tokens_details\":{\"cached_tokens\":" << cache_n << "}},"
                   << "\"timings\":{\"prompt_n\":" << prompt_n
                   << ",\"predicted_n\":" << metrics.generated_tokens
                   << ",\"prompt_ms\":" << metrics.prefill_ms
                   << ",\"predicted_ms\":" << metrics.decode_ms
                   << ",\"prompt_per_second\":" << metrics.prefill_tok_per_sec
                   << ",\"predicted_per_second\":" << metrics.decode_tok_per_sec
                   << ",\"cache_n\":" << cache_n << "}}";
                const std::string payload = js.str();
                std::string resp = std::string("HTTP/1.1 200 OK\r\n")
                                 + kCorsHeaders
                                 + "Content-Type: application/json\r\nContent-Length: "
                                 + std::to_string(payload.size()) + "\r\nConnection: close\r\n\r\n" + payload;
                send_all(cfd, resp);

                const auto& st = engine.speculator.stats();
                const double cache_pct = (metrics.prompt_tokens > 0)
                    ? (100.0 * static_cast<double>(cache_n) / static_cast<double>(metrics.prompt_tokens))
                    : 0.0;
                std::printf("[strix-serve] req#%llu prompt=%d cache=%d (%.1f%%) pp=%.1f t/s gen=%d tg=%.1f t/s ttft=%.0fms lookup=%lld(%lld/%lld) mtp=%lld(%lld/%lld) df=%lld(%lld/%lld) blk40=%lld(%lld/%lld) router=%s finish=%s\n",
                            static_cast<unsigned long long>(req_seq),
                            metrics.prompt_tokens, cache_n, cache_pct,
                            metrics.prefill_tok_per_sec,
                            metrics.generated_tokens, metrics.decode_tok_per_sec,
                            metrics.prefill_ms,
                            static_cast<long long>(st.lookup_rounds), static_cast<long long>(st.lookup_accepted), static_cast<long long>(st.lookup_drafted),
                            static_cast<long long>(st.mtp_rounds), static_cast<long long>(st.mtp_accepted), static_cast<long long>(st.mtp_drafted),
                            static_cast<long long>(st.dflash_rounds), static_cast<long long>(st.dflash_accepted), static_cast<long long>(st.dflash_drafted),
                            static_cast<long long>(st.blk40_rounds), static_cast<long long>(st.blk40_accepted), static_cast<long long>(st.blk40_drafted),
                            engine.speculator.hybrid_router().state_name(),
                            finish_reason.c_str());
                std::fflush(stdout);
            }
            ::close(cfd);
            continue;
        }

        const std::string not_found = std::string("HTTP/1.1 404 Not Found\r\n")
                                    + kCorsHeaders
                                    + "Content-Length: 0\r\nConnection: close\r\n\r\n";
        send_all(cfd, not_found);
        ::close(cfd);
    }

    ::close(srv);
    return 0;
}
