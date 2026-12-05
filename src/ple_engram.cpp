#include "strix/ple_engram.h"

#include <sys/mman.h>

#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(__AVX512F__) && defined(__F16C__)
#include <immintrin.h>
#endif

namespace strix {

namespace {

inline float fp16_to_fp32(uint16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    uint32_t sign = (h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
#endif
}

inline void dequant_q8_0_row(const uint8_t* src, float* dst, int32_t head_dim, float extra_scale) {
    const int32_t nb = head_dim / 32;
    for (int32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + static_cast<size_t>(b) * 34;
        uint16_t dh = 0;
        std::memcpy(&dh, blk, 2);
        const float d = fp16_to_fp32(dh) * extra_scale;
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
        float* out = dst + static_cast<size_t>(b) * 32;
#if defined(__AVX512F__)
        __m512 vd = _mm512_set1_ps(d);
        __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
        __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs + 16));
        __m512 f0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q0));
        __m512 f1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q1));
        _mm512_storeu_ps(out,      _mm512_mul_ps(f0, vd));
        _mm512_storeu_ps(out + 16, _mm512_mul_ps(f1, vd));
#else
        for (int i = 0; i < 32; ++i) {
            out[i] = static_cast<float>(qs[i]) * d;
        }
#endif
    }
}

} // namespace

void ple_compute_ngram_rows(const PleConfig& cfg,
                            int32_t token,
                            const int32_t* prev_oldest_first,
                            int32_t n_prev,
                            int64_t* out_rows_16) {
    // Matches llama.cpp/src/models/qwen4exp.cpp:1344-1369 bit-for-bit:
    // - ctx[0] = current token (even if token == eos_token_id, it does NOT cut its own predecessors!)
    // - for s = 1..ngram_size-1: look back s positions; missing (<0) or == eos triggers cut,
    //   setting ctx[s..ngram_size-1] = eos_token_id.
    int64_t ctx[8]{};
    const int32_t n_gram = cfg.ngram_size;
    const int64_t eos    = static_cast<int64_t>(cfg.eos_token_id);

    ctx[0] = static_cast<int64_t>(token);
    bool cut = false;
    for (int32_t s = 1; s < n_gram; ++s) {
        const int32_t idx = n_prev - s;
        const int32_t t   = (!cut && prev_oldest_first && idx >= 0) ? prev_oldest_first[idx] : -1;
        if (t < 0 || t == cfg.eos_token_id) {
            cut = true;
        }
        ctx[s] = cut ? eos : static_cast<int64_t>(t);
    }

    for (int32_t n = 2; n <= n_gram; ++n) {
        uint64_t mixed = static_cast<uint64_t>(ctx[0]) * cfg.multipliers[0];
        for (int32_t j = 1; j < n; ++j) {
            mixed ^= static_cast<uint64_t>(ctx[j]) * cfg.multipliers[j];
        }
        const int32_t base = (n - 2) * cfg.heads_per_ngram;
        for (int32_t g = 0; g < cfg.heads_per_ngram; ++g) {
            const int32_t h = base + g;
            out_rows_16[h] = static_cast<int64_t>(
                (mixed % cfg.head_vocab_sizes[h]) + cfg.head_offsets[h]);
        }
    }
}

bool PleEngramEngine::init(const GgufArchive& archive, const PleConfig& cfg, std::string* err) {
    cfg_ = cfg;
    prev_ = {-1, -1};
    table_ptr_ = nullptr;
    table_scale_ = 1.0f;

    const GgufTensorInfo* ti = archive.find_tensor("per_layer_token_embd.weight");
    if (!ti) {
        // Optional: engine still functions cleanly if engram shard wasn't supplied
        return true;
    }

    if (static_cast<int32_t>(ti->ne[0]) != cfg_.head_dim) {
        if (err) {
            *err = "PLE table head_dim mismatch: tensor ne[0]=" + std::to_string(ti->ne[0]) +
                   " vs config=" + std::to_string(cfg_.head_dim);
        }
        return false;
    }

    table_ptr_  = ti->host_ptr;
    table_type_ = ti->type;
    total_rows_ = static_cast<int64_t>(ti->ne[1]);

    if (const GgufTensorInfo* sc = archive.find_tensor("per_layer_token_embd.scale")) {
        if (sc->type == GgmlType::F32 && sc->host_ptr) {
            std::memcpy(&table_scale_, sc->host_ptr, sizeof(float));
        }
    }
    return true;
}

void PleEngramEngine::reset() {
    prev_ = {-1, -1};
}

void PleEngramEngine::hash_token(int32_t token, int64_t out_rows[16]) const {
    ple_compute_ngram_rows(cfg_, token, prev_.data(), 2, out_rows);
}

void PleEngramEngine::hash_token_with_prev(int32_t token, const int32_t prev[2], int64_t out_rows[16]) const {
    ple_compute_ngram_rows(cfg_, token, prev, 2, out_rows);
}

void PleEngramEngine::push_token(int32_t token) {
    prev_[0] = prev_[1];
    prev_[1] = token;
}

void PleEngramEngine::prefetch_rows(const int64_t rows[16]) const {
    if (!table_ptr_) return;
    const size_t row_bytes = ggml_row_bytes(table_type_, cfg_.head_dim);
    const int32_t n_heads  = cfg_.total_heads();
    constexpr uintptr_t kPageMask = ~static_cast<uintptr_t>(4095);
    for (int32_t h = 0; h < n_heads; ++h) {
        if (rows[h] < 0 || rows[h] >= total_rows_) continue;
        uintptr_t addr = reinterpret_cast<uintptr_t>(table_ptr_ + static_cast<size_t>(rows[h]) * row_bytes);
        uintptr_t page = addr & kPageMask;
        size_t len = (addr - page) + row_bytes;
        madvise(reinterpret_cast<void*>(page), len, MADV_WILLNEED);
    }
}

void PleEngramEngine::gather_to_host(const int64_t rows[16], float* dst_2048, bool /*parallel_cold*/) const {
    const int32_t emb_dim = cfg_.emb_dim();
    if (!table_ptr_) {
        std::memset(dst_2048, 0, static_cast<size_t>(emb_dim) * sizeof(float));
        return;
    }

    const int32_t n_heads  = cfg_.total_heads();
    const int32_t hdim     = cfg_.head_dim;
    const size_t row_bytes = ggml_row_bytes(table_type_, hdim);

    for (int32_t h = 0; h < n_heads; ++h) {
        float* out = dst_2048 + static_cast<size_t>(h) * hdim;
        if (rows[h] < 0 || rows[h] >= total_rows_) {
            std::memset(out, 0, static_cast<size_t>(hdim) * sizeof(float));
            continue;
        }
        const uint8_t* src = table_ptr_ + static_cast<size_t>(rows[h]) * row_bytes;
        if (table_type_ == GgmlType::Q8_0) {
            dequant_q8_0_row(src, out, hdim, table_scale_);
        } else if (table_type_ == GgmlType::F16) {
            const uint16_t* s16 = reinterpret_cast<const uint16_t*>(src);
            for (int32_t d = 0; d < hdim; ++d) out[d] = fp16_to_fp32(s16[d]) * table_scale_;
        } else if (table_type_ == GgmlType::F32) {
            const float* sf = reinterpret_cast<const float*>(src);
            for (int32_t d = 0; d < hdim; ++d) out[d] = sf[d] * table_scale_;
        } else {
            std::memset(out, 0, static_cast<size_t>(hdim) * sizeof(float));
        }
    }
}

void PleEngramEngine::gather_batch(const int32_t* tokens, int32_t n_tokens, float* dst_batch, bool advance_state) {
    const int32_t emb_dim = cfg_.emb_dim();
    std::array<int32_t, 2> cur_prev = prev_;
    std::vector<int64_t> all_rows(static_cast<size_t>(n_tokens) * 16);

    // Hash all tokens first and batch MADV_WILLNEED prefetch
    for (int32_t t = 0; t < n_tokens; ++t) {
        int64_t* r = all_rows.data() + static_cast<size_t>(t) * 16;
        ple_compute_ngram_rows(cfg_, tokens[t], cur_prev.data(), 2, r);
        prefetch_rows(r);
        cur_prev[0] = cur_prev[1];
        cur_prev[1] = tokens[t];
    }
    for (int32_t t = 0; t < n_tokens; ++t) {
        gather_to_host(all_rows.data() + static_cast<size_t>(t) * 16,
                       dst_batch + static_cast<size_t>(t) * emb_dim,
                       /*parallel_cold=*/false);
    }
    if (advance_state) {
        prev_ = cur_prev;
    }
}

void PleEngramEngine::gather_tree(const int32_t* tokens, const int32_t* parent_idx, int32_t n_nodes, float* dst_batch) const {
    const int32_t emb_dim = cfg_.emb_dim();
    for (int32_t i = 0; i < n_nodes; ++i) {
        int32_t p[2] = {prev_[0], prev_[1]};
        const int32_t par = parent_idx[i];
        if (par >= 0) {
            const int32_t gpar = parent_idx[par];
            if (gpar >= 0) {
                p[0] = tokens[gpar];
                p[1] = tokens[par];
            } else {
                p[0] = prev_[1];
                p[1] = tokens[par];
            }
        }
        int64_t rows[16];
        ple_compute_ngram_rows(cfg_, tokens[i], p, 2, rows);
        gather_to_host(rows, dst_batch + static_cast<size_t>(i) * emb_dim, /*parallel_cold=*/false);
    }
}

} // namespace strix
