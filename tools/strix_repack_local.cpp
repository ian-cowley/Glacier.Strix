// Glacier.Strix Local Zen 5 AVX-512 Tier 2 Repacker
//
// Reads a Qwen4-35B-A3B GGUF v3 file (e.g. UD-Q4_K_XL) via zero-copy mmap and emits
// a re-quantized / optionally Hadamard-rotated GGUF v3 file with 100% preserved
// original metadata + appended strix.* Tier 2 metadata keys.
//
// Build (on Ryzen AI 9 HX 370 / Zen 5):
//   g++ -O3 -std=c++20 -march=znver5 -fopenmp -Wall -Wextra tools/strix_repack_local.cpp -o build/strix_repack_local
//
// Examples:
//   ./build/strix_repack_local --selftest
//   ./build/strix_repack_local --input in.gguf --output t2safe.gguf --mode t2safe
//   ./build/strix_repack_local --input in.gguf --output t2a.gguf    --mode t2a --hadamard

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

// ============================================================================
// GGML / GGUF Constants & Geometry
// ============================================================================
enum GgmlType : uint32_t {
    GGML_TYPE_F32     = 0,
    GGML_TYPE_F16     = 1,
    GGML_TYPE_Q4_0    = 2,
    GGML_TYPE_Q4_1    = 3,
    GGML_TYPE_Q5_0    = 6,
    GGML_TYPE_Q5_1    = 7,
    GGML_TYPE_Q8_0    = 8,
    GGML_TYPE_Q8_1    = 9,
    GGML_TYPE_Q2_K    = 10,
    GGML_TYPE_Q3_K    = 11,
    GGML_TYPE_Q4_K    = 12,
    GGML_TYPE_Q5_K    = 13,
    GGML_TYPE_Q6_K    = 14,
    GGML_TYPE_Q8_K    = 15,
    GGML_TYPE_IQ2_XXS = 16,
    GGML_TYPE_IQ2_XS  = 17,
    GGML_TYPE_IQ3_XXS = 18,
    GGML_TYPE_IQ1_S   = 19,
    GGML_TYPE_IQ4_NL  = 20,
    GGML_TYPE_IQ3_S   = 21,
    GGML_TYPE_IQ2_S   = 22,
    GGML_TYPE_IQ4_XS  = 23,
    GGML_TYPE_I8      = 24,
    GGML_TYPE_I16     = 25,
    GGML_TYPE_I32     = 26,
    GGML_TYPE_I64     = 27,
    GGML_TYPE_F64     = 28,
    GGML_TYPE_IQ1_M   = 29,
    GGML_TYPE_BF16    = 30,
    GGML_TYPE_MXFP4   = 39,
};

constexpr int QK8_0 = 32;
constexpr int QK_K  = 256;
constexpr int K_SCALE_SIZE = 12;

uint32_t ggml_block_size(uint32_t t) {
    switch (t) {
        case GGML_TYPE_F32: case GGML_TYPE_F16: case GGML_TYPE_BF16:
        case GGML_TYPE_I8: case GGML_TYPE_I16: case GGML_TYPE_I32:
        case GGML_TYPE_I64: case GGML_TYPE_F64: return 1;
        case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1: case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1: case GGML_TYPE_Q8_0: case GGML_TYPE_Q8_1:
        case GGML_TYPE_IQ4_NL: case GGML_TYPE_MXFP4: return 32;
        case GGML_TYPE_Q2_K: case GGML_TYPE_Q3_K: case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K: case GGML_TYPE_Q8_K:
        case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M: case GGML_TYPE_IQ4_XS: return 256;
        default: return 1;
    }
}

uint32_t ggml_type_bytes(uint32_t t) {
    switch (t) {
        case GGML_TYPE_F32: return 4;
        case GGML_TYPE_F16: return 2;
        case GGML_TYPE_BF16: return 2;
        case GGML_TYPE_I8: return 1;
        case GGML_TYPE_I16: return 2;
        case GGML_TYPE_I32: return 4;
        case GGML_TYPE_I64: return 8;
        case GGML_TYPE_F64: return 8;
        case GGML_TYPE_Q4_0: return 18;
        case GGML_TYPE_Q4_1: return 20;
        case GGML_TYPE_Q5_0: return 22;
        case GGML_TYPE_Q5_1: return 24;
        case GGML_TYPE_Q8_0: return 34;
        case GGML_TYPE_Q8_1: return 36;
        case GGML_TYPE_Q2_K: return 84;
        case GGML_TYPE_Q3_K: return 110;
        case GGML_TYPE_Q4_K: return 144;
        case GGML_TYPE_Q5_K: return 176;
        case GGML_TYPE_Q6_K: return 210;
        case GGML_TYPE_Q8_K: return 292;
        case GGML_TYPE_IQ2_XXS: return 66;
        case GGML_TYPE_IQ2_XS: return 74;
        case GGML_TYPE_IQ2_S: return 82;
        case GGML_TYPE_IQ3_XXS: return 98;
        case GGML_TYPE_IQ3_S: return 110;
        case GGML_TYPE_IQ1_S: return 50;
        case GGML_TYPE_IQ1_M: return 56;
        case GGML_TYPE_IQ4_NL: return 18;
        case GGML_TYPE_IQ4_XS: return 136;
        case GGML_TYPE_MXFP4: return 17;
        default: return 0;
    }
}

const char* ggml_type_str(uint32_t t) {
    switch (t) {
        case GGML_TYPE_F32: return "F32";
        case GGML_TYPE_F16: return "F16";
        case GGML_TYPE_BF16: return "BF16";
        case GGML_TYPE_I8: return "I8(FP8)";
        case GGML_TYPE_Q4_0: return "Q4_0";
        case GGML_TYPE_Q4_1: return "Q4_1";
        case GGML_TYPE_Q5_0: return "Q5_0";
        case GGML_TYPE_Q5_1: return "Q5_1";
        case GGML_TYPE_Q8_0: return "Q8_0";
        case GGML_TYPE_Q2_K: return "Q2_K";
        case GGML_TYPE_Q3_K: return "Q3_K";
        case GGML_TYPE_Q4_K: return "Q4_K";
        case GGML_TYPE_Q5_K: return "Q5_K";
        case GGML_TYPE_Q6_K: return "Q6_K";
        case GGML_TYPE_IQ4_NL: return "IQ4_NL";
        case GGML_TYPE_IQ4_XS: return "IQ4_XS";
        default: return "OTHER";
    }
}

size_t ggml_row_bytes(uint32_t t, uint64_t ne0) {
    uint64_t bs = ggml_block_size(t);
    uint64_t ts = ggml_type_bytes(t);
    return static_cast<size_t>(((ne0 + bs - 1) / bs) * ts);
}

// ============================================================================
// Exact IEEE-754 FP16 <-> FP32 & BF16 <-> FP32 Helpers (Round-to-Nearest-Even)
// ============================================================================
static inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;

    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // Subnormal FP16 -> normalized FP32
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }

    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline uint16_t fp32_to_fp16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t absx = x & 0x7FFFFFFFu;

    if (absx >= 0x7F800000u) {
        // Inf or NaN
        uint16_t nan_payload = (absx > 0x7F800000u) ? static_cast<uint16_t>(0x0200u | ((absx >> 13) & 0x03FFu)) : 0u;
        return static_cast<uint16_t>(sign | 0x7C00u | nan_payload);
    }
    if (absx > 0x477FE000u) {
        // Overflow -> +/- Inf
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (absx < 0x38800000u) {
        // Subnormal or underflow
        if (absx < 0x33000000u) return static_cast<uint16_t>(sign);
        uint32_t exp = absx >> 23;
        uint32_t mant = (absx & 0x007FFFFFu) | 0x00800000u;
        uint32_t shift = 126u - exp; // 14..24
        uint32_t half_lsb = (mant >> shift) & 1u;
        uint32_t round_bias = (1u << (shift - 1)) - 1u + half_lsb;
        uint32_t res = (mant + round_bias) >> shift;
        return static_cast<uint16_t>(sign | res);
    }

    // Normal FP16 with RNE
    uint32_t biased = absx - 0x38000000u;
    uint32_t lsb = (biased >> 13) & 1u;
    uint32_t rounded = biased + 0x00000FFFu + lsb;
    return static_cast<uint16_t>(sign | (rounded >> 13));
}

static inline float bf16_to_fp32(uint16_t b) {
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline uint16_t fp32_to_bf16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    if ((x & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((x >> 16) | 0x0040u); // quiet NaN
    }
    uint32_t lsb = (x >> 16) & 1u;
    uint32_t rounding_bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((x + rounding_bias) >> 16);
}

static inline int nearest_int(float fval) {
    return static_cast<int>(std::lrintf(fval));
}

// ============================================================================
// Exact OCP FP8 E4M3FN <-> FP32 Helpers (bias=7, max=448.0, RNE + saturation)
// Qwen4-35B-A3B official fixed BF16 PLE scalar: 0x3C0F = 143 / 16384 = 8.72802734375e-3f
// ============================================================================
constexpr float kQwen4PleFp8Scale = 8.72802734375e-3f;

static inline float fp8_e4m3fn_to_fp32(uint8_t b) {
    const uint32_t sign = static_cast<uint32_t>(b & 0x80u) << 24;
    const uint32_t u    = static_cast<uint32_t>(b & 0x7Fu);
    if (u == 0x7Fu) return 0.0f; // NaN -> safe 0.0f
    if (u < 8u) {
        const float mag = static_cast<float>(u) * (1.0f / 512.0f);
        return sign ? -mag : mag;
    }
    const uint32_t bits = sign | ((u << 20) + (120u << 23));
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

static inline uint8_t fp32_to_fp8_e4m3fn(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint8_t  sign     = static_cast<uint8_t>((bits >> 24) & 0x80u);
    const uint32_t abs_bits = bits & 0x7FFFFFFFu;

    if (abs_bits >= 0x7F800000u) {
        // NaN -> 0x00 (safe for weights), Inf -> saturate to +/-448.0 (0x7E)
        return (abs_bits > 0x7F800000u) ? 0x00u : static_cast<uint8_t>(sign | 0x7Eu);
    }
    if (abs_bits >= 0x43E00000u) {
        // >= 448.0f -> saturate to +/-448.0 (never emit 0x7F NaN)
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    if (abs_bits < 0x3C800000u) {
        // Subnormal range (< 2^-6): exact scaling by 512 = 2^9, RNE
        const float scaled = std::fabs(f) * 512.0f;
        const int   q      = static_cast<int>(std::rint(scaled));
        if (q >= 8) return static_cast<uint8_t>(sign | 0x08u); // rounds up to min normal 2^-6
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(q));
    }
    // Normal range: 2^-6 <= |f| < 448.0
    const uint32_t exp_unb    = (abs_bits >> 23) - 120u; // 1..15
    const uint32_t mant23     = abs_bits & 0x007FFFFFu;
    const uint32_t lsb        = (mant23 >> 20) & 1u;
    const uint32_t round_bias = 0x0007FFFFu + lsb;
    const uint32_t combined   = ((exp_unb << 23) | mant23) + round_bias;
    uint32_t res              = combined >> 20;
    if (res > 0x7Eu) res = 0x7Eu;
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(res));
}

void dequantize_row_fp8_e4m3(const void* src, float* y, int64_t k, float scale) {
    const auto* p = reinterpret_cast<const uint8_t*>(src);
    for (int64_t i = 0; i < k; ++i) {
        y[i] = fp8_e4m3fn_to_fp32(p[i]) * scale;
    }
}

void quantize_row_fp8_e4m3(const float* x, void* dst, int64_t k, float scale, uint64_t* out_saturated = nullptr) {
    auto* p = reinterpret_cast<uint8_t*>(dst);
    const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    uint64_t sat = 0;
    for (int64_t i = 0; i < k; ++i) {
        const float v = x[i] * inv_scale;
        if (std::fabs(v) > 448.0f) ++sat;
        p[i] = fp32_to_fp8_e4m3fn(v);
    }
    if (out_saturated) *out_saturated += sat;
}

// ============================================================================
// Exact GGML Block Layouts (Verified Bit-Exact Against llama.cpp ggml-common.h)
// ============================================================================
#pragma pack(push, 1)
struct block_q8_0 {
    uint16_t d;
    int8_t   qs[QK8_0];
};
static_assert(sizeof(block_q8_0) == 34, "block_q8_0 size mismatch");

struct block_iq4_nl {
    uint16_t d;
    uint8_t  qs[16];
};
static_assert(sizeof(block_iq4_nl) == 18, "block_iq4_nl size mismatch");

struct block_q3_K {
    uint8_t  hmask[QK_K / 8]; // 32
    uint8_t  qs[QK_K / 4];    // 64
    uint8_t  scales[12];      // 12
    uint16_t d;               // 2
};
static_assert(sizeof(block_q3_K) == 110, "block_q3_K size mismatch");

struct block_q4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[K_SCALE_SIZE];
    uint8_t  qs[QK_K / 2];
};
static_assert(sizeof(block_q4_K) == 144, "block_q4_K size mismatch");

struct block_q5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[K_SCALE_SIZE];
    uint8_t  qh[QK_K / 8];
    uint8_t  qs[QK_K / 2];
};
static_assert(sizeof(block_q5_K) == 176, "block_q5_K size mismatch");

struct block_q6_K {
    uint8_t  ql[QK_K / 2];
    uint8_t  qh[QK_K / 4];
    int8_t   scales[QK_K / 16];
    uint16_t d;
};
static_assert(sizeof(block_q6_K) == 210, "block_q6_K size mismatch");
#pragma pack(pop)

// ============================================================================
// Exact GGML Dequantizers
// ============================================================================
static inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4)  | ((q[j - 0] >> 6) << 4);
    }
}

void dequantize_row_q8_0(const void* src, float* y, int64_t k) {
    const auto* x = reinterpret_cast<const block_q8_0*>(src);
    const int64_t nb = k / QK8_0;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(x[i].d);
        for (int j = 0; j < QK8_0; ++j) {
            y[i * QK8_0 + j] = x[i].qs[j] * d;
        }
    }
}

void dequantize_row_iq4_nl(const void* src, float* y, int64_t k) {
    static constexpr int8_t kvalues_iq4nl[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    };
    const auto* x = reinterpret_cast<const block_iq4_nl*>(src);
    const int64_t nb = k / 32;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(x[i].d);
        for (int j = 0; j < 16; ++j) {
            y[i * 32 + j]      = d * kvalues_iq4nl[x[i].qs[j] & 0xF];
            y[i * 32 + j + 16] = d * kvalues_iq4nl[x[i].qs[j] >> 4];
        }
    }
}

void dequantize_row_q3_K(const void* src, float* y, int64_t k) {
    const auto* x = reinterpret_cast<const block_q3_K*>(src);
    const int64_t nb = k / QK_K;
    constexpr uint32_t kmask1 = 0x03030303u;
    constexpr uint32_t kmask2 = 0x0f0f0f0fu;

    uint32_t aux[4];
    const int8_t* scales = reinterpret_cast<const int8_t*>(aux);

    for (int64_t i = 0; i < nb; ++i) {
        const float d_all = fp16_to_fp32(x[i].d);
        const uint8_t* q  = x[i].qs;
        const uint8_t* hm = x[i].hmask;
        uint8_t m = 1;

        std::memcpy(aux, x[i].scales, 12);
        uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2)        | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2)        | (((tmp >> 2) & kmask1) << 4);

        int is = 0;
        for (int n = 0; n < QK_K; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                float dl = d_all * (scales[is++] - 32);
                for (int l = 0; l < 16; ++l) {
                    *y++ = dl * (static_cast<int8_t>((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4));
                }
                dl = d_all * (scales[is++] - 32);
                for (int l = 0; l < 16; ++l) {
                    *y++ = dl * (static_cast<int8_t>((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));
                }
                shift += 2;
                m <<= 1;
            }
            q += 32;
        }
    }
}

void dequantize_row_q4_K(const void* src, float* y, int64_t k) {
    const auto* x = reinterpret_cast<const block_q4_K*>(src);
    const int64_t nb = k / QK_K;
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* q = x[i].qs;
        const float d    = fp16_to_fp32(x[i].d);
        const float min  = fp16_to_fp32(x[i].dmin);
        int is = 0;
        uint8_t sc, m;
        for (int j = 0; j < QK_K; j += 64) {
            get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
            const float d1 = d * sc;
            const float m1 = min * m;
            get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
            const float d2 = d * sc;
            const float m2 = min * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4)  - m2;
            q += 32;
            is += 2;
        }
    }
}

void dequantize_row_q5_K(const void* src, float* y, int64_t k) {
    const auto* x = reinterpret_cast<const block_q5_K*>(src);
    const int64_t nb = k / QK_K;
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* ql = x[i].qs;
        const uint8_t* qh = x[i].qh;
        const float d   = fp16_to_fp32(x[i].d);
        const float min = fp16_to_fp32(x[i].dmin);
        int is = 0;
        uint8_t sc, m;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < QK_K; j += 64) {
            get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
            const float d1 = d * sc;
            const float m1 = min * m;
            get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
            const float d2 = d * sc;
            const float m2 = min * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * ((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * ((ql[l] >> 4)  + ((qh[l] & u2) ? 16 : 0)) - m2;
            ql += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

void dequantize_row_q6_K(const void* src, float* y, int64_t k) {
    const auto* x = reinterpret_cast<const block_q6_K*>(src);
    const int64_t nb = k / QK_K;
    for (int64_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(x[i].d);
        const uint8_t* ql = x[i].ql;
        const uint8_t* qh = x[i].qh;
        const int8_t*  sc = x[i].scales;
        for (int n = 0; n < QK_K; n += 128) {
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                const int8_t q1 = static_cast<int8_t>((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int8_t q3 = static_cast<int8_t>((ql[l +  0] >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int8_t q4 = static_cast<int8_t>((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l +  0] = d * sc[is + 0] * q1;
                y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3;
                y[l + 96] = d * sc[is + 6] * q4;
            }
            y  += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

bool dequantize_row(uint32_t type, const void* src, float* dst, int64_t k) {
    switch (type) {
        case GGML_TYPE_F32:
            std::memcpy(dst, src, static_cast<size_t>(k) * sizeof(float));
            return true;
        case GGML_TYPE_F16: {
            const auto* p = reinterpret_cast<const uint16_t*>(src);
            for (int64_t i = 0; i < k; ++i) dst[i] = fp16_to_fp32(p[i]);
            return true;
        }
        case GGML_TYPE_BF16: {
            const auto* p = reinterpret_cast<const uint16_t*>(src);
            for (int64_t i = 0; i < k; ++i) dst[i] = bf16_to_fp32(p[i]);
            return true;
        }
        case GGML_TYPE_Q8_0:   dequantize_row_q8_0(src, dst, k);   return true;
        case GGML_TYPE_IQ4_NL: dequantize_row_iq4_nl(src, dst, k); return true;
        case GGML_TYPE_Q3_K:   dequantize_row_q3_K(src, dst, k);   return true;
        case GGML_TYPE_Q4_K:   dequantize_row_q4_K(src, dst, k);   return true;
        case GGML_TYPE_Q5_K:   dequantize_row_q5_K(src, dst, k);   return true;
        case GGML_TYPE_Q6_K:   dequantize_row_q6_K(src, dst, k);   return true;
        default: return false;
    }
}

// ============================================================================
// Exact GGML Quantizers (Matching llama.cpp ggml-quants.c Optimal MSE Fitting)
// ============================================================================
static float make_q3_quants(int n, int nmax, const float* x, int8_t* L, bool do_rmse) {
    constexpr float GROUP_MAX_EPS = 1e-15f;
    float maxv = 0.0f;
    float amax = 0.0f;
    for (int i = 0; i < n; ++i) {
        float ax = std::fabs(x[i]);
        if (ax > amax) { amax = ax; maxv = x[i]; }
    }
    if (amax < GROUP_MAX_EPS) {
        for (int i = 0; i < n; ++i) L[i] = 0;
        return 0.0f;
    }
    float iscale = -static_cast<float>(nmax) / maxv;
    if (do_rmse) {
        float sumlx = 0.0f;
        float suml2 = 0.0f;
        for (int i = 0; i < n; ++i) {
            int l = nearest_int(iscale * x[i]);
            l = std::max(-nmax, std::min(nmax - 1, l));
            L[i] = static_cast<int8_t>(l);
            float w = x[i] * x[i];
            sumlx += w * x[i] * l;
            suml2 += w * l * l;
        }
        for (int itry = 0; itry < 5; ++itry) {
            int n_changed = 0;
            for (int i = 0; i < n; ++i) {
                float w = x[i] * x[i];
                float slx = sumlx - w * x[i] * L[i];
                if (slx > 0.0f) {
                    float sl2 = suml2 - w * L[i] * L[i];
                    int new_l = nearest_int(x[i] * sl2 / slx);
                    new_l = std::max(-nmax, std::min(nmax - 1, new_l));
                    if (new_l != L[i]) {
                        slx += w * x[i] * new_l;
                        sl2 += w * new_l * new_l;
                        if (sl2 > 0.0f && slx * slx * suml2 > sumlx * sumlx * sl2) {
                            L[i] = static_cast<int8_t>(new_l);
                            sumlx = slx;
                            suml2 = sl2;
                            ++n_changed;
                        }
                    }
                }
            }
            if (!n_changed) break;
        }
        for (int i = 0; i < n; ++i) L[i] = static_cast<int8_t>(L[i] + nmax);
        return suml2 > 0.0f ? (sumlx / suml2) : 0.0f;
    }
    for (int i = 0; i < n; ++i) {
        int l = nearest_int(iscale * x[i]);
        l = std::max(-nmax, std::min(nmax - 1, l));
        L[i] = static_cast<int8_t>(l + nmax);
    }
    return 1.0f / iscale;
}

static float make_qkx2_quants(int n, int nmax, const float* x, const float* weights,
                              uint8_t* L, float* the_min, uint8_t* Laux,
                              float rmin, float rdelta, int nstep, bool use_mad) {
    float minv = x[0];
    float maxv = x[0];
    float sum_w = weights[0];
    float sum_x = sum_w * x[0];
    for (int i = 1; i < n; ++i) {
        if (x[i] < minv) minv = x[i];
        if (x[i] > maxv) maxv = x[i];
        float w = weights[i];
        sum_w += w;
        sum_x += w * x[i];
    }
    if (minv > 0.0f) minv = 0.0f;
    if (maxv == minv) {
        for (int i = 0; i < n; ++i) L[i] = 0;
        *the_min = -minv;
        return 0.0f;
    }
    float iscale = static_cast<float>(nmax) / (maxv - minv);
    float scale  = 1.0f / iscale;
    float best_error = 0.0f;
    for (int i = 0; i < n; ++i) {
        int l = nearest_int(iscale * (x[i] - minv));
        L[i] = static_cast<uint8_t>(std::max(0, std::min(nmax, l)));
        float diff = scale * L[i] + minv - x[i];
        diff = use_mad ? std::fabs(diff) : diff * diff;
        best_error += weights[i] * diff;
    }
    if (nstep < 1) {
        *the_min = -minv;
        return scale;
    }
    for (int is = 0; is <= nstep; ++is) {
        iscale = (rmin + rdelta * is + static_cast<float>(nmax)) / (maxv - minv);
        float sum_l = 0.0f, sum_l2 = 0.0f, sum_xl = 0.0f;
        for (int i = 0; i < n; ++i) {
            int l = nearest_int(iscale * (x[i] - minv));
            l = std::max(0, std::min(nmax, l));
            Laux[i] = static_cast<uint8_t>(l);
            float w = weights[i];
            sum_l  += w * l;
            sum_l2 += w * l * l;
            sum_xl += w * l * x[i];
        }
        float D = sum_w * sum_l2 - sum_l * sum_l;
        if (D > 0.0f) {
            float this_scale = (sum_w * sum_xl - sum_x * sum_l) / D;
            float this_min   = (sum_l2 * sum_x - sum_l * sum_xl) / D;
            if (this_min > 0.0f) {
                this_min   = 0.0f;
                this_scale = sum_xl / sum_l2;
            }
            float cur_error = 0.0f;
            for (int i = 0; i < n; ++i) {
                float diff = this_scale * Laux[i] + this_min - x[i];
                diff = use_mad ? std::fabs(diff) : diff * diff;
                cur_error += weights[i] * diff;
            }
            if (cur_error < best_error) {
                std::memcpy(L, Laux, static_cast<size_t>(n));
                best_error = cur_error;
                scale = this_scale;
                minv  = this_min;
            }
        }
    }
    *the_min = -minv;
    return scale;
}

void quantize_row_q8_0(const float* x, void* dst, int64_t k) {
    auto* y = reinterpret_cast<block_q8_0*>(dst);
    const int64_t nb = k / QK8_0;
    for (int64_t i = 0; i < nb; ++i) {
        float amax = 0.0f;
        for (int j = 0; j < QK8_0; ++j) {
            float v = std::fabs(x[i * QK8_0 + j]);
            if (v > amax) amax = v;
        }
        const float d  = amax / 127.0f;
        const float id = d > 0.0f ? (1.0f / d) : 0.0f;
        y[i].d = fp32_to_fp16(d);
        for (int j = 0; j < QK8_0; ++j) {
            int q = nearest_int(x[i * QK8_0 + j] * id);
            y[i].qs[j] = static_cast<int8_t>(std::max(-127, std::min(127, q)));
        }
    }
}

void quantize_row_q3_K(const float* x, void* dst, int64_t k) {
    auto* y = reinterpret_cast<block_q3_K*>(dst);
    const int64_t nb = k / QK_K;

    int8_t L[QK_K];
    float  scales[QK_K / 16];

    for (int64_t i = 0; i < nb; ++i) {
        float max_scale = 0.0f;
        float amax = 0.0f;
        for (int j = 0; j < QK_K / 16; ++j) {
            scales[j] = make_q3_quants(16, 4, x + 16 * j, L + 16 * j, true);
            float scale = std::fabs(scales[j]);
            if (scale > amax) { amax = scale; max_scale = scales[j]; }
        }

        std::memset(y[i].scales, 0, 12);
        if (max_scale != 0.0f) {
            float iscale = -32.0f / max_scale;
            for (int j = 0; j < QK_K / 16; ++j) {
                int l = nearest_int(iscale * scales[j]);
                l = std::max(-32, std::min(31, l)) + 32;
                if (j < 8) {
                    y[i].scales[j] = static_cast<uint8_t>(l & 0xF);
                } else {
                    y[i].scales[j - 8] |= static_cast<uint8_t>((l & 0xF) << 4);
                }
                l >>= 4;
                y[i].scales[j % 4 + 8] |= static_cast<uint8_t>(l << (2 * (j / 4)));
            }
            y[i].d = fp32_to_fp16(1.0f / iscale);
        } else {
            y[i].d = fp32_to_fp16(0.0f);
        }

        const float d_all = fp16_to_fp32(y[i].d);
        for (int j = 0; j < QK_K / 16; ++j) {
            int sc = (j < 8) ? (y[i].scales[j] & 0xF) : (y[i].scales[j - 8] >> 4);
            sc = (sc | (((y[i].scales[8 + j % 4] >> (2 * (j / 4))) & 3) << 4)) - 32;
            float d = d_all * sc;
            if (d == 0.0f) {
                for (int ii = 0; ii < 16; ++ii) L[16 * j + ii] = 4;
                continue;
            }
            for (int ii = 0; ii < 16; ++ii) {
                int l = nearest_int(x[16 * j + ii] / d);
                l = std::max(-4, std::min(3, l));
                L[16 * j + ii] = static_cast<int8_t>(l + 4);
            }
        }

        std::memset(y[i].hmask, 0, QK_K / 8);
        int m = 0;
        uint8_t hm = 1;
        for (int j = 0; j < QK_K; ++j) {
            if (L[j] > 3) {
                y[i].hmask[m] |= hm;
                L[j] = static_cast<int8_t>(L[j] - 4);
            }
            if (++m == QK_K / 8) {
                m = 0;
                hm <<= 1;
            }
        }
        for (int j = 0; j < QK_K; j += 128) {
            for (int l = 0; l < 32; ++l) {
                y[i].qs[j / 4 + l] = static_cast<uint8_t>(
                    L[j + l] | (L[j + l + 32] << 2) | (L[j + l + 64] << 4) | (L[j + l + 96] << 6));
            }
        }

        x += QK_K;
    }
}

void quantize_row_q4_K(const float* x, void* dst, int64_t k) {
    auto* y = reinterpret_cast<block_q4_K*>(dst);
    const int64_t nb = k / QK_K;

    uint8_t L[QK_K];
    uint8_t Laux[32];
    float   weights[32];
    float   mins[QK_K / 32];
    float   scales[QK_K / 32];

    for (int64_t i = 0; i < nb; ++i) {
        float max_scale = 0.0f;
        float max_min   = 0.0f;
        for (int j = 0; j < QK_K / 32; ++j) {
            float sum_x2 = 0.0f;
            for (int l = 0; l < 32; ++l) sum_x2 += x[32 * j + l] * x[32 * j + l];
            float av_x = std::sqrt(sum_x2 / 32.0f);
            for (int l = 0; l < 32; ++l) weights[l] = av_x + std::fabs(x[32 * j + l]);
            scales[j] = make_qkx2_quants(32, 15, x + 32 * j, weights, L + 32 * j, &mins[j], Laux, -1.0f, 0.1f, 20, false);
            if (scales[j] > max_scale) max_scale = scales[j];
            if (mins[j]   > max_min)   max_min   = mins[j];
        }

        std::memset(y[i].scales, 0, K_SCALE_SIZE);
        float inv_scale = max_scale > 0.0f ? (63.0f / max_scale) : 0.0f;
        float inv_min   = max_min   > 0.0f ? (63.0f / max_min)   : 0.0f;
        for (int j = 0; j < QK_K / 32; ++j) {
            uint8_t ls = static_cast<uint8_t>(std::max(0, std::min(63, nearest_int(inv_scale * scales[j]))));
            uint8_t lm = static_cast<uint8_t>(std::max(0, std::min(63, nearest_int(inv_min   * mins[j]))));
            if (j < 4) {
                y[i].scales[j]     = ls;
                y[i].scales[j + 4] = lm;
            } else {
                y[i].scales[j + 4]  = static_cast<uint8_t>((ls & 0xF) | ((lm & 0xF) << 4));
                y[i].scales[j - 4] |= static_cast<uint8_t>((ls >> 4) << 6);
                y[i].scales[j - 0] |= static_cast<uint8_t>((lm >> 4) << 6);
            }
        }
        y[i].d    = fp32_to_fp16(max_scale / 63.0f);
        y[i].dmin = fp32_to_fp16(max_min   / 63.0f);

        const float d_all    = fp16_to_fp32(y[i].d);
        const float dmin_all = fp16_to_fp32(y[i].dmin);
        uint8_t sc, m;
        for (int j = 0; j < QK_K / 32; ++j) {
            get_scale_min_k4(j, y[i].scales, &sc, &m);
            const float d = d_all * sc;
            if (d == 0.0f) {
                std::memset(L + 32 * j, 0, 32);
                continue;
            }
            const float dm = dmin_all * m;
            for (int ii = 0; ii < 32; ++ii) {
                int l = nearest_int((x[32 * j + ii] + dm) / d);
                L[32 * j + ii] = static_cast<uint8_t>(std::max(0, std::min(15, l)));
            }
        }

        uint8_t* q = y[i].qs;
        for (int j = 0; j < QK_K; j += 64) {
            for (int l = 0; l < 32; ++l) {
                q[l] = static_cast<uint8_t>(L[j + l] | (L[j + l + 32] << 4));
            }
            q += 32;
        }

        x += QK_K;
    }
}

void quantize_row_q5_K(const float* x, void* dst, int64_t k) {
    auto* y = reinterpret_cast<block_q5_K*>(dst);
    const int64_t nb = k / QK_K;

    uint8_t L[QK_K];
    uint8_t Laux[32];
    float   weights[32];
    float   mins[QK_K / 32];
    float   scales[QK_K / 32];

    for (int64_t i = 0; i < nb; ++i) {
        float max_scale = 0.0f;
        float max_min   = 0.0f;
        for (int j = 0; j < QK_K / 32; ++j) {
            float sum_x2 = 0.0f;
            for (int l = 0; l < 32; ++l) sum_x2 += x[32 * j + l] * x[32 * j + l];
            float av_x = std::sqrt(sum_x2 / 32.0f);
            for (int l = 0; l < 32; ++l) weights[l] = av_x + std::fabs(x[32 * j + l]);
            scales[j] = make_qkx2_quants(32, 31, x + 32 * j, weights, L + 32 * j, &mins[j], Laux, -0.5f, 0.1f, 15, false);
            if (scales[j] > max_scale) max_scale = scales[j];
            if (mins[j]   > max_min)   max_min   = mins[j];
        }

        std::memset(y[i].scales, 0, K_SCALE_SIZE);
        float inv_scale = max_scale > 0.0f ? (63.0f / max_scale) : 0.0f;
        float inv_min   = max_min   > 0.0f ? (63.0f / max_min)   : 0.0f;
        for (int j = 0; j < QK_K / 32; ++j) {
            uint8_t ls = static_cast<uint8_t>(std::max(0, std::min(63, nearest_int(inv_scale * scales[j]))));
            uint8_t lm = static_cast<uint8_t>(std::max(0, std::min(63, nearest_int(inv_min   * mins[j]))));
            if (j < 4) {
                y[i].scales[j]     = ls;
                y[i].scales[j + 4] = lm;
            } else {
                y[i].scales[j + 4]  = static_cast<uint8_t>((ls & 0xF) | ((lm & 0xF) << 4));
                y[i].scales[j - 4] |= static_cast<uint8_t>((ls >> 4) << 6);
                y[i].scales[j - 0] |= static_cast<uint8_t>((lm >> 4) << 6);
            }
        }
        y[i].d    = fp32_to_fp16(max_scale / 63.0f);
        y[i].dmin = fp32_to_fp16(max_min   / 63.0f);

        const float d_all    = fp16_to_fp32(y[i].d);
        const float dmin_all = fp16_to_fp32(y[i].dmin);
        uint8_t sc, m;
        for (int j = 0; j < QK_K / 32; ++j) {
            get_scale_min_k4(j, y[i].scales, &sc, &m);
            const float d = d_all * sc;
            if (d == 0.0f) {
                std::memset(L + 32 * j, 0, 32);
                continue;
            }
            const float dm = dmin_all * m;
            for (int ii = 0; ii < 32; ++ii) {
                int l = nearest_int((x[32 * j + ii] + dm) / d);
                L[32 * j + ii] = static_cast<uint8_t>(std::max(0, std::min(31, l)));
            }
        }

        uint8_t* qh = y[i].qh;
        uint8_t* ql = y[i].qs;
        std::memset(qh, 0, QK_K / 8);

        uint8_t m1 = 1, m2 = 2;
        for (int n = 0; n < QK_K; n += 64) {
            for (int j = 0; j < 32; ++j) {
                int l1 = L[n + j];
                if (l1 > 15) { l1 -= 16; qh[j] |= m1; }
                int l2 = L[n + j + 32];
                if (l2 > 15) { l2 -= 16; qh[j] |= m2; }
                ql[j] = static_cast<uint8_t>(l1 | (l2 << 4));
            }
            m1 <<= 2;
            m2 <<= 2;
            ql += 32;
        }

        x += QK_K;
    }
}

void quantize_row_q6_K(const float* x, void* dst, int64_t k) {
    auto* y = reinterpret_cast<block_q6_K*>(dst);
    const int64_t nb = k / QK_K;

    int8_t L[QK_K];
    float  scales[QK_K / 16];

    for (int64_t i = 0; i < nb; ++i) {
        float max_scale = 0.0f;
        float max_abs_scale = 0.0f;
        for (int ib = 0; ib < QK_K / 16; ++ib) {
            scales[ib] = make_q3_quants(16, 32, x + 16 * ib, L + 16 * ib, true);
            const float asc = std::fabs(scales[ib]);
            if (asc > max_abs_scale) {
                max_abs_scale = asc;
                max_scale = scales[ib];
            }
        }
        if (max_abs_scale == 0.0f) {
            std::memset(&y[i], 0, sizeof(block_q6_K));
            x += QK_K;
            continue;
        }

        const float iscale = -128.0f / max_scale;
        y[i].d = fp32_to_fp16(1.0f / iscale);
        for (int ib = 0; ib < QK_K / 16; ++ib) {
            int l = nearest_int(iscale * scales[ib]);
            y[i].scales[ib] = static_cast<int8_t>(std::max(-128, std::min(127, l)));
        }

        const float d_all = fp16_to_fp32(y[i].d);
        for (int ib = 0; ib < QK_K / 16; ++ib) {
            const float d = d_all * static_cast<float>(y[i].scales[ib]);
            if (d == 0.0f) {
                for (int ii = 0; ii < 16; ++ii) L[16 * ib + ii] = 32;
                continue;
            }
            for (int ii = 0; ii < 16; ++ii) {
                int l = nearest_int(x[16 * ib + ii] / d);
                l = std::max(-32, std::min(31, l));
                L[16 * ib + ii] = static_cast<int8_t>(l + 32);
            }
        }

        uint8_t* ql = y[i].ql;
        uint8_t* qh = y[i].qh;
        for (int n = 0; n < QK_K; n += 128) {
            for (int l = 0; l < 32; ++l) {
                const int q1 = L[n + l +  0];
                const int q2 = L[n + l + 32];
                const int q3 = L[n + l + 64];
                const int q4 = L[n + l + 96];
                ql[l +  0] = static_cast<uint8_t>((q1 & 0xF) | ((q3 & 0xF) << 4));
                ql[l + 32] = static_cast<uint8_t>((q2 & 0xF) | ((q4 & 0xF) << 4));
                qh[l]      = static_cast<uint8_t>((q1 >> 4) | ((q2 >> 4) << 2) | ((q3 >> 4) << 4) | ((q4 >> 4) << 6));
            }
            ql += 64;
            qh += 32;
        }

        x += QK_K;
    }
}

void quantize_row_iq4_nl(const float* x, void* dst, int64_t k) {
    static constexpr int8_t kvalues_iq4nl[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    };
    auto* y = reinterpret_cast<block_iq4_nl*>(dst);
    const int64_t nb = k / 32;
    for (int64_t i = 0; i < nb; ++i) {
        const float* xb = x + i * 32;
        float amax = 0.0f, maxv = 0.0f;
        for (int j = 0; j < 32; ++j) {
            float ax = std::fabs(xb[j]);
            if (ax > amax) { amax = ax; maxv = xb[j]; }
        }
        if (amax == 0.0f) {
            y[i].d = fp32_to_fp16(0.0f);
            std::memset(y[i].qs, 0, 16);
            continue;
        }
        float d = maxv / -127.0f;
        uint8_t L[32];
        // 2-pass Lloyd-Max scale refinement on the 16-entry non-linear codebook
        for (int pass = 0; pass < 2; ++pass) {
            const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
            float sum_xv = 0.0f, sum_v2 = 0.0f;
            for (int j = 0; j < 32; ++j) {
                const float v = xb[j] * id;
                int best_idx = 0;
                float best_err = std::fabs(v - static_cast<float>(kvalues_iq4nl[0]));
                for (int c = 1; c < 16; ++c) {
                    const float err = std::fabs(v - static_cast<float>(kvalues_iq4nl[c]));
                    if (err < best_err) { best_err = err; best_idx = c; }
                }
                L[j] = static_cast<uint8_t>(best_idx);
                const float kv = static_cast<float>(kvalues_iq4nl[best_idx]);
                sum_xv += xb[j] * kv;
                sum_v2 += kv * kv;
            }
            if (sum_v2 > 0.0f) d = sum_xv / sum_v2;
        }
        y[i].d = fp32_to_fp16(d);
        for (int j = 0; j < 16; ++j) {
            y[i].qs[j] = static_cast<uint8_t>(L[j] | (L[j + 16] << 4));
        }
    }
}

bool quantize_row(uint32_t type, const float* src, void* dst, int64_t k) {
    switch (type) {
        case GGML_TYPE_F32:
            std::memcpy(dst, src, static_cast<size_t>(k) * sizeof(float));
            return true;
        case GGML_TYPE_F16: {
            auto* p = reinterpret_cast<uint16_t*>(dst);
            for (int64_t i = 0; i < k; ++i) p[i] = fp32_to_fp16(src[i]);
            return true;
        }
        case GGML_TYPE_BF16: {
            auto* p = reinterpret_cast<uint16_t*>(dst);
            for (int64_t i = 0; i < k; ++i) p[i] = fp32_to_bf16(src[i]);
            return true;
        }
        case GGML_TYPE_Q8_0:   quantize_row_q8_0(src, dst, k);   return true;
        case GGML_TYPE_IQ4_NL: quantize_row_iq4_nl(src, dst, k); return true;
        case GGML_TYPE_Q3_K:   quantize_row_q3_K(src, dst, k);   return true;
        case GGML_TYPE_Q4_K:   quantize_row_q4_K(src, dst, k);   return true;
        case GGML_TYPE_Q5_K:   quantize_row_q5_K(src, dst, k);   return true;
        case GGML_TYPE_Q6_K:   quantize_row_q6_K(src, dst, k);   return true;
        default: return false;
    }
}

// ============================================================================
// Exact Normalized Sylvester Walsh-Hadamard Transform (Matches shaders/fwht.comp)
// H_B = H_B^T = H_B^{-1}, scale = 1 / sqrt(B)
// ============================================================================
static inline void fwht_block_inplace(float* x, int B) {
    for (int stride = 1; stride < B; stride <<= 1) {
        const int step = stride << 1;
        for (int base = 0; base < B; base += step) {
            float* p0 = x + base;
            float* p1 = p0 + stride;
            for (int i = 0; i < stride; ++i) {
                float a = p0[i];
                float b = p1[i];
                p0[i] = a + b;
                p1[i] = a - b;
            }
        }
    }
    const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(B));
    for (int i = 0; i < B; ++i) x[i] *= inv_sqrt;
}

static inline void fwht_row_inplace(float* row, int64_t ne0, int block_size) {
    for (int64_t off = 0; off < ne0; off += block_size) {
        fwht_block_inplace(row + off, block_size);
    }
}

// ============================================================================
// GGUF v3 Reader (Zero-Loss Raw KV Preservation)
// ============================================================================
class ByteReader {
public:
    ByteReader(const uint8_t* base, size_t len) : base_(base), len_(len) {}
    size_t pos() const { return pos_; }
    bool   ok()  const { return ok_; }

    template <typename T>
    T read() {
        T v{};
        if (!ok_ || pos_ + sizeof(T) > len_) { ok_ = false; return v; }
        std::memcpy(&v, base_ + pos_, sizeof(T));
        pos_ += sizeof(T);
        return v;
    }

    std::string read_string() {
        uint64_t n = read<uint64_t>();
        if (!ok_ || n > (64ULL << 20) || pos_ + n > len_) { ok_ = false; return {}; }
        std::string s(reinterpret_cast<const char*>(base_ + pos_), static_cast<size_t>(n));
        pos_ += static_cast<size_t>(n);
        return s;
    }

    void skip(size_t n) {
        if (!ok_ || pos_ + n > len_) { ok_ = false; return; }
        pos_ += n;
    }

private:
    const uint8_t* base_;
    size_t         len_;
    size_t         pos_ = 0;
    bool           ok_  = true;
};

void skip_gguf_value(ByteReader& r, uint32_t vtype) {
    switch (vtype) {
        case 0: case 1: case 7: r.skip(1); break;
        case 2: case 3:         r.skip(2); break;
        case 4: case 5: case 6: r.skip(4); break;
        case 10: case 11: case 12: r.skip(8); break;
        case 8: (void)r.read_string(); break;
        case 9: {
            uint32_t et = r.read<uint32_t>();
            uint64_t cnt = r.read<uint64_t>();
            if (et == 8 || et == 9) {
                for (uint64_t i = 0; i < cnt && r.ok(); ++i) skip_gguf_value(r, et);
            } else {
                size_t esz = (et == 0 || et == 1 || et == 7) ? 1 :
                             (et == 2 || et == 3) ? 2 :
                             (et == 4 || et == 5 || et == 6) ? 4 : 8;
                r.skip(static_cast<size_t>(cnt) * esz);
            }
            break;
        }
        default: break;
    }
}

struct RawKvSpan {
    std::string key;
    size_t      start = 0;
    size_t      end   = 0;
};

struct TensorEntry {
    std::string name;
    uint32_t    n_dims = 0;
    uint64_t    ne[4]  = {1, 1, 1, 1};
    uint32_t    in_type   = 0;
    uint64_t    in_offset = 0;
    size_t      in_bytes  = 0;

    uint32_t    out_type       = 0;
    uint64_t    out_offset     = 0;
    size_t      out_bytes      = 0;
    int         hadamard_block = 0; // 0, 128, 512, or 2048
    bool        synthetic_scale = false; // emitted 1-element F32 per_layer_token_embd.scale
    std::string family;
};

// ============================================================================
// CLI & Tier 2 Repack Policy
// ============================================================================
struct RepackConfig {
    std::string input_path;
    std::string output_path;
    std::string mode = "t2safe"; // "t2safe" or "t2a"

    bool        hadamard_set          = false;
    bool        hadamard              = false; // Site 1 (Attn/GDN H_2048) + Site 2 (MoE-in H_2048)
    bool        hadamard_moe_down_set = false;
    bool        hadamard_moe_down     = false; // Site 3 (ffn_down H_512)

    std::string moe_quant    = ""; // override: "q4k", "q3k", "q4k_q3k", "q5k", "q6k", "iq4_nl"
    std::string dense_quant  = ""; // override: "q5k", "q4k" (for blk.4..38 DeltaNet)
    std::string router_quant = "q8_0"; // "q8_0" or "f32"
    std::string lmhead_quant = "keep"; // "keep", "q6k", "q5k", "q4k"

    // Radiance-inspired FP8 E4M3FN PLE Engram converter (1.00 B/weight, 128 B/row)
    bool        ple_fp8       = false;
    float       ple_fp8_scale = kQwen4PleFp8Scale;

    // Radiance-inspired Outlier-Expert Kurtosis Detection & Promotion
    int         protect_outlier_experts = 0;  // top-N outlier experts per layer to analyze/report
    int         protect_outlier_layers  = 0;  // top-L highest-kurtosis MoE tensors to promote (0 = auto if experts > 0)
    std::string protect_quant           = ""; // "q4k", "q5k", "q6k" (auto: Q4_K if base Q3_K, else Q5_K)
    bool        audit_outliers          = false; // read-only kurtosis + FWHT-128 vs H_2048 + IQ4_NL audit

    int         threads      = 0;
    bool        selftest     = false;
};

static bool parse_blk_layer(const std::string& name, int& il, std::string& suffix) {
    if (name.rfind("blk.", 0) != 0) return false;
    size_t dot = name.find('.', 4);
    if (dot == std::string::npos) return false;
    il = std::atoi(name.substr(4, dot - 4).c_str());
    suffix = name.substr(dot + 1);
    return true;
}

static uint32_t parse_qtype_name(const std::string& s, uint32_t fallback) {
    if (s == "q3k" || s == "Q3_K") return GGML_TYPE_Q3_K;
    if (s == "q4k" || s == "Q4_K") return GGML_TYPE_Q4_K;
    if (s == "q5k" || s == "Q5_K") return GGML_TYPE_Q5_K;
    if (s == "q6k" || s == "Q6_K") return GGML_TYPE_Q6_K;
    if (s == "iq4_nl" || s == "IQ4_NL") return GGML_TYPE_IQ4_NL;
    if (s == "q8_0" || s == "Q8_0") return GGML_TYPE_Q8_0;
    if (s == "f32" || s == "F32") return GGML_TYPE_F32;
    if (s == "f16" || s == "F16") return GGML_TYPE_F16;
    if (s == "bf16" || s == "BF16") return GGML_TYPE_BF16;
    if (s == "fp8" || s == "FP8" || s == "i8" || s == "I8") return GGML_TYPE_I8;
    return fallback;
}

static void classify_tensor(TensorEntry& te, const RepackConfig& cfg) {
    te.out_type       = te.in_type;
    te.hadamard_block = 0;

    // Default mode targets
    const bool is_t2a = (cfg.mode == "t2a");
    uint32_t q_moe_gu = is_t2a ? GGML_TYPE_Q3_K : GGML_TYPE_Q4_K;
    uint32_t q_moe_dn = is_t2a ? GGML_TYPE_Q3_K : GGML_TYPE_Q4_K;
    if (!cfg.moe_quant.empty()) {
        if (cfg.moe_quant == "q4k_q3k") {
            q_moe_gu = GGML_TYPE_Q4_K;
            q_moe_dn = GGML_TYPE_Q3_K;
        } else {
            uint32_t q = parse_qtype_name(cfg.moe_quant, q_moe_gu);
            q_moe_gu = q;
            q_moe_dn = q;
        }
    }
    uint32_t q_deltanet_deep = is_t2a ? GGML_TYPE_Q4_K : GGML_TYPE_Q5_K;
    if (!cfg.dense_quant.empty()) {
        q_deltanet_deep = parse_qtype_name(cfg.dense_quant, q_deltanet_deep);
    }
    uint32_t q_router = parse_qtype_name(cfg.router_quant, GGML_TYPE_Q8_0);

    // Non-layer tensors
    if (te.name == "output.weight") {
        te.family = "lm_head";
        if (cfg.lmhead_quant != "keep") {
            te.out_type = parse_qtype_name(cfg.lmhead_quant, te.in_type);
        }
        return;
    }
    if (te.name == "token_embd.weight") {
        te.family = "token_embd";
        return;
    }
    if (te.name == "per_layer_token_embd.weight") {
        te.family = "ple_engram";
        if (cfg.ple_fp8) {
            te.out_type = GGML_TYPE_I8; // OCP FP8 E4M3FN (1.00 B/weight, 128 B/row)
        }
        return;
    }
    if (te.name == "per_layer_token_embd.scale") {
        te.family = "ple_engram";
        if (cfg.ple_fp8) {
            te.out_type = GGML_TYPE_F32;
        }
        return;
    }
    if (te.name == "output_hc_down.weight" || te.name == "output_hc_up.weight") {
        te.family = "hyper_conn";
        te.out_type = GGML_TYPE_Q5_K;
        return;
    }
    if (te.name == "output_hc_norm.weight") {
        te.family = "norms_misc";
        return;
    }

    int il = -1;
    std::string suf;
    if (!parse_blk_layer(te.name, il, suf)) {
        te.family = "norms_misc";
        return;
    }

    // Embedded MTP blk.40: NEVER rotate, keep verbatim (already Q5_K / Q8_0 / BF16)
    if (il >= 40) {
        te.family = "mtp_blk40";
        return;
    }

    // PLE Engram projections (blk.1): NEVER rotate, keep verbatim
    if (suf.rfind("ple_", 0) == 0) {
        te.family = "ple_engram";
        return;
    }

    // Hyper-Connections (40L): never rotated; repack down_inject & up to Q5_K
    if (suf == "hc_attn_down_inject.weight" || suf == "hc_attn_down.weight" ||
        suf == "hc_attn_inject.weight" || suf == "hc_attn_up.weight" ||
        suf == "hc_ffn_down_inject.weight" || suf == "hc_ffn_down.weight" ||
        suf == "hc_ffn_inject.weight" || suf == "hc_ffn_up.weight") {
        te.family = "hyper_conn";
        if (te.ne[0] >= 256 && (te.ne[0] % 256 == 0)) {
            te.out_type = GGML_TYPE_Q5_K;
        }
        return;
    }

    // DeltaNet (30L: il % 4 != 3)
    if (suf == "attn_qkv_gate.weight" || suf == "attn_qkv.weight" || suf == "attn_gate.weight") {
        te.family = "deltanet_in";
        te.out_type = (il < 4) ? GGML_TYPE_Q5_K : q_deltanet_deep;
        if (cfg.hadamard) te.hadamard_block = 2048;
        return;
    }
    if (suf == "ssm_beta_alpha.weight" || suf == "ssm_beta.weight" || suf == "ssm_alpha.weight") {
        te.family = "deltanet_ba";
        // Tiny (4.2 MB total): keep Q8_0, rotate input if Hadamard enabled
        if (cfg.hadamard) te.hadamard_block = 2048;
        return;
    }
    if (suf == "ssm_out.weight") {
        te.family = "deltanet_out";
        te.out_type = (il < 4) ? GGML_TYPE_Q5_K : q_deltanet_deep;
        // Input is gdn_y (post-recurrence), NOT sc.mixed -> DO NOT rotate!
        return;
    }

    // QSA Attention + Lightning Indexer (10L: il % 4 == 3)
    if (suf == "attn_q.weight" || suf == "attn_k.weight" || suf == "attn_v.weight") {
        te.family = "qsa_qkv";
        te.out_type = GGML_TYPE_Q5_K;
        if (cfg.hadamard) te.hadamard_block = 2048;
        return;
    }
    if (suf == "attn_output.weight") {
        te.family = "qsa_out";
        te.out_type = GGML_TYPE_Q5_K;
        // Input is attn_out, NOT sc.mixed -> DO NOT rotate!
        return;
    }
    if (suf == "indexer.q_proj.weight" || suf == "indexer.k_proj.weight") {
        te.family = "qsa_indexer";
        // Keep BF16; rotate along ne[0]=2048 when Hadamard enabled
        if (cfg.hadamard) te.hadamard_block = 2048;
        return;
    }

    // MoE Router & Shared Expert Gate
    if (suf == "ffn_gate_inp.weight") {
        te.family = "moe_router";
        te.out_type = q_router;
        if (cfg.hadamard) te.hadamard_block = 2048;
        return;
    }
    if (suf == "ffn_gate_inp_shexp.weight") {
        te.family = "moe_router_sh";
        te.out_type = GGML_TYPE_F32; // moe_router.comp reads directly as F32!
        if (cfg.hadamard) te.hadamard_block = 2048;
        return;
    }

    // Shared Expert FFN (40L)
    if (suf == "ffn_gate_shexp.weight" || suf == "ffn_up_shexp.weight") {
        te.family = "shared_exp";
        te.out_type = GGML_TYPE_Q5_K;
        if (cfg.hadamard) te.hadamard_block = 2048;
        return;
    }
    if (suf == "ffn_down_shexp.weight") {
        te.family = "shared_exp";
        te.out_type = GGML_TYPE_Q5_K;
        if (cfg.hadamard_moe_down) te.hadamard_block = 512;
        return;
    }

    // Routed MoE Experts (40L x 256E)
    if (suf == "ffn_gate_exps.weight" || suf == "ffn_up_exps.weight") {
        te.family = "moe_exps_gu";
        te.out_type = q_moe_gu;
        if (cfg.hadamard) te.hadamard_block = 2048;
        return;
    }
    if (suf == "ffn_down_exps.weight") {
        te.family = "moe_exps_dn";
        te.out_type = q_moe_dn;
        if (cfg.hadamard_moe_down) te.hadamard_block = 512;
        return;
    }

    // Everything else (1D norms, ssm_conv1d, ssm_a, ssm_dt.bias, etc.): keep verbatim
    te.family = "norms_misc";
}

static bool is_active_per_token(const TensorEntry& te, double& active_fraction) {
    if (te.family == "token_embd" || te.family == "mtp_blk40" || te.family == "ple_engram") {
        active_fraction = 0.0;
        return false;
    }
    if (te.family == "moe_exps_gu" || te.family == "moe_exps_dn") {
        // 8 of 256 experts active per token
        active_fraction = 8.0 / 256.0;
        return true;
    }
    active_fraction = 1.0;
    return true;
}

// ============================================================================
// Self-Test Suite (--selftest)
// ============================================================================
static int run_selftest() {
    std::cout << "=== Glacier.Strix Repacker Self-Test ===\n";

    // 1. FP16 & BF16 round-trip checks
    const float test_vals[] = {0.0f, -0.0f, 1.0f, -1.0f, 0.5f, 0.0001f, 3.14159265f, -65504.0f, 1e-6f};
    for (float v : test_vals) {
        float h = fp16_to_fp32(fp32_to_fp16(v));
        float b = bf16_to_fp32(fp32_to_bf16(v));
        if (std::fabs(v) >= 1e-4f) {
            if (std::fabs(h - v) / std::fabs(v) > 2e-3f) {
                std::cerr << "FAIL FP16 round-trip for " << v << " got " << h << "\n";
                return 1;
            }
        }
        if (std::fabs(v) > 0.0f && std::fabs(b - v) / std::fabs(v) > 1e-2f) {
            std::cerr << "FAIL BF16 round-trip for " << v << " got " << b << "\n";
            return 1;
        }
    }
    std::cout << "[PASS] FP16 / BF16 RNE conversion\n";

    // Deterministic PRNG (Box-Muller Gaussian + outlier spikes)
    auto gen_vec = [](int n, uint64_t seed, bool with_outliers) {
        std::vector<float> v(static_cast<size_t>(n));
        uint64_t s = seed;
        auto next_u = [&]() -> double {
            s = s * 6364136223846793005ULL + 1442695040888963407ULL;
            return ((s >> 11) + 0.5) * (1.0 / 9007199254740992.0);
        };
        for (int i = 0; i < n; i += 2) {
            double u1 = std::max(1e-12, next_u());
            double u2 = next_u();
            double r  = std::sqrt(-2.0 * std::log(u1));
            v[i] = static_cast<float>(r * std::cos(6.283185307179586 * u2) * 0.03);
            if (i + 1 < n) v[i + 1] = static_cast<float>(r * std::sin(6.283185307179586 * u2) * 0.03);
        }
        if (with_outliers) {
            v[17]   =  1.85f;
            v[193]  = -1.42f;
            v[411]  =  1.15f;
        }
        return v;
    };

    // 2. FWHT orthogonality & dot-product invariance for B=512 and B=2048
    for (int B : {512, 2048}) {
        auto w = gen_vec(B, 100 + B, true);
        auto x = gen_vec(B, 200 + B, true);
        double dot_ref = 0.0;
        for (int i = 0; i < B; ++i) dot_ref += static_cast<double>(w[i]) * x[i];

        auto w_rot = w;
        auto x_rot = x;
        fwht_block_inplace(w_rot.data(), B);
        fwht_block_inplace(x_rot.data(), B);

        double dot_rot = 0.0;
        float max_orig = 0.0f, max_rot = 0.0f;
        for (int i = 0; i < B; ++i) {
            dot_rot += static_cast<double>(w_rot[i]) * x_rot[i];
            max_orig = std::max(max_orig, std::fabs(w[i]));
            max_rot  = std::max(max_rot,  std::fabs(w_rot[i]));
        }
        double dot_err = std::fabs(dot_rot - dot_ref) / std::max(1e-9, std::fabs(dot_ref));

        auto w_inv = w_rot;
        fwht_block_inplace(w_inv.data(), B);
        double inv_err = 0.0;
        for (int i = 0; i < B; ++i) inv_err = std::max(inv_err, std::fabs(static_cast<double>(w_inv[i]) - w[i]));

        if (dot_err > 1e-5 || inv_err > 1e-5) {
            std::cerr << "FAIL FWHT B=" << B << " dot_err=" << dot_err << " inv_err=" << inv_err << "\n";
            return 1;
        }
        std::cout << "[PASS] FWHT B=" << B << " dot_rel_err=" << std::scientific << std::setprecision(2)
                  << dot_err << " inv_max_err=" << inv_err
                  << " peak_crush=" << std::fixed << std::setprecision(2) << (max_orig / max_rot) << "x\n";
    }

    // 3. Quantize -> Dequantize round-trip RMSE for Q8_0, Q5_K, Q4_K, Q3_K (plain vs Hadamard on outlier vector!)
    const int K = 2048;
    auto w_out = gen_vec(K, 42, true);
    auto w_rot = w_out;
    fwht_block_inplace(w_rot.data(), K);

    for (uint32_t qt : {GGML_TYPE_Q8_0, GGML_TYPE_Q6_K, GGML_TYPE_Q5_K, GGML_TYPE_Q4_K, GGML_TYPE_IQ4_NL, GGML_TYPE_Q3_K}) {
        auto test_qt = [&](const std::vector<float>& src) -> double {
            std::vector<uint8_t> buf(ggml_row_bytes(qt, K));
            std::vector<float> rec(K);
            quantize_row(qt, src.data(), buf.data(), K);
            dequantize_row(qt, buf.data(), rec.data(), K);
            double mse = 0.0, norm2 = 0.0;
            for (int i = 0; i < K; ++i) {
                double d = static_cast<double>(rec[i]) - src[i];
                mse   += d * d;
                norm2 += static_cast<double>(src[i]) * src[i];
            }
            return std::sqrt(mse / std::max(1e-12, norm2));
        };
        auto w_rot128 = w_out;
        fwht_row_inplace(w_rot128.data(), K, 128);
        double rel_plain  = test_qt(w_out);
        double rel_rot128 = test_qt(w_rot128);
        double rel_rot    = test_qt(w_rot);
        if (std::isnan(rel_plain) || std::isnan(rel_rot128) || std::isnan(rel_rot) || rel_rot > 0.25) {
            std::cerr << "FAIL quant round-trip " << ggml_type_str(qt) << "\n";
            return 1;
        }
        std::cout << "[PASS] " << std::setw(6) << ggml_type_str(qt)
                  << " rel_RMSE (outlier vec): plain=" << std::fixed << std::setprecision(5) << rel_plain
                  << "  FWHT-128=" << rel_rot128
                  << "  H_2048=" << rel_rot << " (" << std::setprecision(2)
                  << (rel_plain / std::max(1e-9, rel_rot)) << "x vs plain, "
                  << (rel_rot128 / std::max(1e-9, rel_rot)) << "x vs FWHT-128)\n";
    }

    // 4. OCP FP8 E4M3FN exhaustive 256-code round-trip + PLE Q8_0 vs FP8 dynamic-range check
    {
        // Verify Qwen4 fixed BF16 scalar exactness: 0x3C0F == 143/16384 == 8.72802734375e-3f
        if (bf16_to_fp32(0x3C0Fu) != kQwen4PleFp8Scale) {
            std::cerr << "FAIL Qwen4 PLE FP8 BF16 scalar mismatch\n";
            return 1;
        }
        for (int b = 0; b < 256; ++b) {
            uint8_t u = static_cast<uint8_t>(b);
            if ((u & 0x7Fu) == 0x7Fu) {
                if (fp8_e4m3fn_to_fp32(u) != 0.0f) {
                    std::cerr << "FAIL FP8 NaN decode != 0\n";
                    return 1;
                }
                continue;
            }
            float v = fp8_e4m3fn_to_fp32(u);
            uint8_t re = fp32_to_fp8_e4m3fn(v);
            // +0 and -0 may share sign; all non-zero finite codes must round-trip bit-exactly
            if ((u & 0x7Fu) != 0 && re != u) {
                std::cerr << "FAIL FP8 round-trip code=0x" << std::hex << int(u)
                          << " v=" << v << " re=0x" << int(re) << std::dec << "\n";
                return 1;
            }
        }
        if (fp32_to_fp8_e4m3fn(1000.0f) != 0x7Eu || fp32_to_fp8_e4m3fn(-1000.0f) != 0xFEu) {
            std::cerr << "FAIL FP8 saturation\n";
            return 1;
        }

        // Compare Q8_0 (136 B/row) vs FP8 E4M3FN (128 B/row) on a 128-dim PLE n-gram vector with small weights + spike
        auto ple_vec = gen_vec(128, 777, false);
        for (float& v : ple_vec) v *= 0.25f; // typical small n-gram embedding magnitude (~0.0075 std)
        ple_vec[7] = 0.85f;                  // single large channel spike in block 0
        std::vector<uint8_t> buf_q8(ggml_row_bytes(GGML_TYPE_Q8_0, 128));
        std::vector<uint8_t> buf_fp8(128);
        std::vector<float> rec_q8(128), rec_fp8(128);
        quantize_row_q8_0(ple_vec.data(), buf_q8.data(), 128);
        dequantize_row_q8_0(buf_q8.data(), rec_q8.data(), 128);
        quantize_row_fp8_e4m3(ple_vec.data(), buf_fp8.data(), 128, kQwen4PleFp8Scale);
        dequantize_row_fp8_e4m3(buf_fp8.data(), rec_fp8.data(), 128, kQwen4PleFp8Scale);

        // Compute small-weight RMSE (excluding the spike) to expose Q8_0 block-scale crushing vs FP8 dynamic range
        double mse_q8_small = 0.0, mse_fp8_small = 0.0, ref_small = 0.0;
        for (int i = 0; i < 32; ++i) {
            if (i == 7) continue;
            double dq = rec_q8[i] - ple_vec[i];
            double df = rec_fp8[i] - ple_vec[i];
            mse_q8_small  += dq * dq;
            mse_fp8_small += df * df;
            ref_small     += static_cast<double>(ple_vec[i]) * ple_vec[i];
        }
        std::cout << "[PASS] FP8 E4M3FN 256-code bit-exact + saturation (128B/row vs Q8_0 136B/row, -5.9%)\n"
                  << "       Small-weight rel_RMSE in spiked 32-blk: Q8_0=" << std::fixed << std::setprecision(5)
                  << std::sqrt(mse_q8_small / std::max(1e-12, ref_small))
                  << "  FP8_E4M3=" << std::sqrt(mse_fp8_small / std::max(1e-12, ref_small)) << "\n";
    }

    std::cout << "=== All self-tests PASSED ===\n";
    return 0;
}

// ============================================================================
// Binary Writer Helpers
// ============================================================================
static void append_u32(std::vector<uint8_t>& buf, uint32_t v) {
    const auto* p = reinterpret_cast<const uint8_t*>(&v);
    buf.insert(buf.end(), p, p + 4);
}
static void append_u64(std::vector<uint8_t>& buf, uint64_t v) {
    const auto* p = reinterpret_cast<const uint8_t*>(&v);
    buf.insert(buf.end(), p, p + 8);
}
static void append_str(std::vector<uint8_t>& buf, const std::string& s) {
    append_u64(buf, static_cast<uint64_t>(s.size()));
    buf.insert(buf.end(), s.begin(), s.end());
}
static void append_kv_u32(std::vector<uint8_t>& buf, const std::string& key, uint32_t val) {
    append_str(buf, key);
    append_u32(buf, 4u); // GGUF_TYPE_UINT32
    append_u32(buf, val);
}
static void append_kv_f32(std::vector<uint8_t>& buf, const std::string& key, float val) {
    append_str(buf, key);
    append_u32(buf, 6u); // GGUF_TYPE_FLOAT32
    uint32_t bits = 0;
    std::memcpy(&bits, &val, sizeof(bits));
    append_u32(buf, bits);
}
static void append_kv_bool(std::vector<uint8_t>& buf, const std::string& key, bool val) {
    append_str(buf, key);
    append_u32(buf, 7u); // GGUF_TYPE_BOOL
    buf.push_back(val ? 1u : 0u);
}
static void append_kv_str(std::vector<uint8_t>& buf, const std::string& key, const std::string& val) {
    append_str(buf, key);
    append_u32(buf, 8u); // GGUF_TYPE_STRING
    append_str(buf, val);
}

// ============================================================================
// Outlier-Expert Excess Kurtosis & Crest-Factor Scanner + FWHT/W4NL Audit
// ============================================================================
struct ExpertOutlierMetric {
    int32_t expert_id   = 0;
    double  kurtosis    = 0.0; // excess kurtosis (Gaussian = 0.0)
    double  crest       = 0.0; // max(|w|) / rms(w)
    double  rms         = 0.0;
    double  max_abs     = 0.0;
};

struct TensorOutlierSummary {
    size_t  tensor_idx        = 0;
    int32_t n_experts         = 0;
    double  max_kurtosis      = 0.0;
    double  topn_mean_kurt    = 0.0;
    double  median_kurtosis   = 0.0;
    double  max_crest         = 0.0;
    std::vector<ExpertOutlierMetric> top_experts;
};

static TensorOutlierSummary scan_moe_tensor_outliers(const TensorEntry& te,
                                                     size_t tensor_idx,
                                                     const uint8_t* src_ptr,
                                                     int top_n) {
    TensorOutlierSummary sum{};
    sum.tensor_idx = tensor_idx;
    if (te.n_dims < 3 || te.ne[2] <= 1) return sum;

    const int64_t ne0 = static_cast<int64_t>(te.ne[0]);
    const int64_t rows_per_exp = static_cast<int64_t>(te.ne[1]);
    const int32_t n_exp = static_cast<int32_t>(te.ne[2]);
    const size_t  in_row_sz = ggml_row_bytes(te.in_type, te.ne[0]);
    const size_t  exp_bytes = static_cast<size_t>(rows_per_exp) * in_row_sz;
    const int64_t row_stride = (rows_per_exp > 512) ? 2 : 1; // fast exact/half-strided scan

    sum.n_experts = n_exp;
    std::vector<ExpertOutlierMetric> metrics(static_cast<size_t>(n_exp));

#pragma omp parallel
    {
        std::vector<float> row_f32(static_cast<size_t>(ne0));
#pragma omp for schedule(static)
        for (int32_t e = 0; e < n_exp; ++e) {
            const uint8_t* e_base = src_ptr + static_cast<size_t>(e) * exp_bytes;
            double s1 = 0.0, s2 = 0.0, s3 = 0.0, s4 = 0.0;
            double max_a = 0.0;
            uint64_t cnt = 0;
            for (int64_t r = 0; r < rows_per_exp; r += row_stride) {
                if (!dequantize_row(te.in_type, e_base + static_cast<size_t>(r) * in_row_sz, row_f32.data(), ne0)) {
                    break;
                }
                for (int64_t j = 0; j < ne0; ++j) {
                    const double v = static_cast<double>(row_f32[static_cast<size_t>(j)]);
                    const double av = std::fabs(v);
                    if (av > max_a) max_a = av;
                    const double v2 = v * v;
                    s1 += v;
                    s2 += v2;
                    s3 += v2 * v;
                    s4 += v2 * v2;
                }
                cnt += static_cast<uint64_t>(ne0);
            }
            ExpertOutlierMetric m{};
            m.expert_id = e;
            m.max_abs   = max_a;
            if (cnt > 0) {
                const double inv_n = 1.0 / static_cast<double>(cnt);
                const double mu  = s1 * inv_n;
                const double mu2 = mu * mu;
                const double m2  = std::max(0.0, s2 * inv_n - mu2);
                const double m4  = std::max(0.0, s4 * inv_n - 4.0 * mu * (s3 * inv_n) +
                                            6.0 * mu2 * (s2 * inv_n) - 3.0 * mu2 * mu2);
                m.rms      = std::sqrt(s2 * inv_n);
                m.kurtosis = (m2 > 1e-24) ? (m4 / (m2 * m2) - 3.0) : 0.0;
                m.crest    = (m.rms > 1e-12) ? (max_a / m.rms) : 0.0;
            }
            metrics[static_cast<size_t>(e)] = m;
        }
    }

    std::sort(metrics.begin(), metrics.end(), [](const ExpertOutlierMetric& a, const ExpertOutlierMetric& b) {
        return a.kurtosis > b.kurtosis;
    });

    if (!metrics.empty()) {
        sum.max_kurtosis    = metrics.front().kurtosis;
        sum.median_kurtosis = metrics[metrics.size() / 2].kurtosis;
        for (const auto& m : metrics) sum.max_crest = std::max(sum.max_crest, m.crest);
        const int keep = std::max(1, std::min<int>(top_n, static_cast<int>(metrics.size())));
        double acc = 0.0;
        for (int i = 0; i < keep; ++i) acc += metrics[static_cast<size_t>(i)].kurtosis;
        sum.topn_mean_kurt = acc / static_cast<double>(keep);
        sum.top_experts.assign(metrics.begin(), metrics.begin() + keep);
    }
    return sum;
}

static void run_outlier_fwht_w4nl_benchmark(const TensorEntry& te,
                                            const uint8_t* src_ptr,
                                            int32_t expert_id) {
    const int64_t ne0 = static_cast<int64_t>(te.ne[0]);
    const int64_t rows_per_exp = static_cast<int64_t>(te.ne[1]);
    const size_t  in_row_sz = ggml_row_bytes(te.in_type, te.ne[0]);
    const uint8_t* e_base = src_ptr + static_cast<size_t>(expert_id) * static_cast<size_t>(rows_per_exp) * in_row_sz;

    const int64_t sample_rows = std::min<int64_t>(rows_per_exp, 128);
    const int64_t stride = std::max<int64_t>(1, rows_per_exp / sample_rows);

    std::vector<int> blocks = {0, 128};
    if ((ne0 % 512) == 0)  blocks.push_back(512);
    if ((ne0 % 2048) == 0) blocks.push_back(2048);

    std::cout << "\n=== Real-Weight FWHT & W4NL (IQ4_NL) R&D Benchmark on Top Outlier Expert ===\n"
              << "Tensor: " << te.name << "  expert=" << expert_id
              << "  ne0=" << ne0 << "  sampled_rows=" << sample_rows << "\n"
              << std::left << std::setw(12) << "Transform"
              << std::right << std::setw(10) << "Kurtosis"
              << std::setw(9) << "Crest"
              << std::setw(10) << "Q3_K"
              << std::setw(10) << "Q4_K"
              << std::setw(10) << "IQ4_NL"
              << std::setw(10) << "Q5_K"
              << std::setw(10) << "Q6_K" << "\n"
              << std::string(81, '-') << "\n";

    std::vector<float> row(static_cast<size_t>(ne0)), rec(static_cast<size_t>(ne0));
    for (int blk : blocks) {
        double s2 = 0.0, s4 = 0.0, max_a = 0.0;
        uint64_t cnt = 0;
        const uint32_t qts[5] = {GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_IQ4_NL, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K};
        double mse[5] = {0, 0, 0, 0, 0};
        double ref2 = 0.0;

        for (int64_t r = 0; r < rows_per_exp; r += stride) {
            if (!dequantize_row(te.in_type, e_base + static_cast<size_t>(r) * in_row_sz, row.data(), ne0)) break;
            if (blk > 0) fwht_row_inplace(row.data(), ne0, blk);

            for (int64_t j = 0; j < ne0; ++j) {
                const double v = row[static_cast<size_t>(j)];
                const double av = std::fabs(v);
                if (av > max_a) max_a = av;
                const double v2 = v * v;
                s2 += v2;
                s4 += v2 * v2;
                ref2 += v2;
            }
            cnt += static_cast<uint64_t>(ne0);

            for (int q = 0; q < 5; ++q) {
                std::vector<uint8_t> buf(ggml_row_bytes(qts[q], static_cast<uint64_t>(ne0)));
                quantize_row(qts[q], row.data(), buf.data(), ne0);
                dequantize_row(qts[q], buf.data(), rec.data(), ne0);
                for (int64_t j = 0; j < ne0; ++j) {
                    const double d = static_cast<double>(rec[static_cast<size_t>(j)]) - row[static_cast<size_t>(j)];
                    mse[q] += d * d;
                }
            }
        }
        const double m2 = s2 / std::max<double>(1.0, static_cast<double>(cnt));
        const double m4 = s4 / std::max<double>(1.0, static_cast<double>(cnt));
        const double kurt = (m2 > 1e-24) ? (m4 / (m2 * m2) - 3.0) : 0.0;
        const double crest = (m2 > 1e-24) ? (max_a / std::sqrt(m2)) : 0.0;
        const std::string label = (blk == 0) ? "Plain" : ("FWHT-" + std::to_string(blk));
        std::cout << std::left << std::setw(12) << label
                  << std::right << std::fixed << std::setprecision(2)
                  << std::setw(10) << kurt
                  << std::setw(9) << crest
                  << std::setprecision(5);
        for (int q = 0; q < 5; ++q) {
            std::cout << std::setw(10) << std::sqrt(mse[q] / std::max(1e-12, ref2));
        }
        std::cout << "\n";
    }
    std::cout << std::string(81, '-') << "\n";
}

static bool write_all_fd(int fd, const void* data, size_t n) {
    const auto* p = reinterpret_cast<const uint8_t*>(data);
    while (n > 0) {
        ssize_t w = ::write(fd, p, n);
        if (w <= 0) return false;
        p += w;
        n -= static_cast<size_t>(w);
    }
    return true;
}

static void print_usage(const char* argv0) {
    std::cout << "Usage: " << argv0 << " [options]\n"
              << "  --selftest                    Run bit-exact FP16/BF16/FP8/FWHT/Q3_K..Q6_K/IQ4_NL/Q8_0 tests\n"
              << "  --input <path>                Input GGUF v3 file\n"
              << "  --output <path>               Output GGUF v3 file (not required with --audit-outliers)\n"
              << "  --mode t2safe|t2a             Preset quantization profile (default: t2safe)\n"
              << "  --hadamard / --no-hadamard    Toggle H_2048 rotation on Attn/GDN + MoE inputs\n"
              << "  --hadamard-moe-down           Also apply H_512 on ffn_down_exps & ffn_down_shexp\n"
              << "  --no-hadamard-moe-down        Do not apply H_512 on ffn_down (default)\n"
              << "  --moe-quant q4k|q3k|q4k_q3k|q5k|q6k  Override routed MoE expert quant\n"
              << "  --dense-quant q5k|q4k         Override DeltaNet blk.4..38 dense quant\n"
              << "  --router-quant q8_0|f32       Override ffn_gate_inp router quant (default: q8_0)\n"
              << "  --lmhead keep|q6k|q5k|q4k     Override output.weight quant (default: keep)\n"
              << "  --ple-fp8                     Convert per_layer_token_embd.weight to FP8 E4M3FN (I8, 128B/row)\n"
              << "  --ple-fp8-scale <float>       Fixed FP8 PLE scalar (default: 8.72802734375e-3, Qwen4 BF16 0x3C0F)\n"
              << "  --protect-outlier-experts <N> Scan top-N highest-kurtosis experts/layer & promote outlier MoE layers\n"
              << "  --protect-outlier-layers <L>  Explicit count of highest-kurtosis MoE tensors to promote\n"
              << "  --protect-quant q4k|q5k|q6k   Target quant for promoted outlier MoE tensors (auto if omitted)\n"
              << "  --audit-outliers              Read-only kurtosis + FWHT-128 vs H_512/H_2048 + IQ4_NL audit\n"
              << "  --threads <N>                 OpenMP thread count (default: all physical)\n";
}

} // namespace

int main(int argc, char** argv) {
    RepackConfig cfg;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--selftest") {
            cfg.selftest = true;
        } else if (a == "--input" && i + 1 < argc) {
            cfg.input_path = argv[++i];
        } else if (a == "--output" && i + 1 < argc) {
            cfg.output_path = argv[++i];
        } else if (a == "--mode" && i + 1 < argc) {
            cfg.mode = argv[++i];
        } else if (a == "--hadamard") {
            cfg.hadamard_set = true;
            cfg.hadamard = true;
        } else if (a == "--no-hadamard") {
            cfg.hadamard_set = true;
            cfg.hadamard = false;
        } else if (a == "--hadamard-moe-down") {
            cfg.hadamard_moe_down_set = true;
            cfg.hadamard_moe_down = true;
        } else if (a == "--no-hadamard-moe-down") {
            cfg.hadamard_moe_down_set = true;
            cfg.hadamard_moe_down = false;
        } else if (a == "--moe-quant" && i + 1 < argc) {
            cfg.moe_quant = argv[++i];
        } else if (a == "--dense-quant" && i + 1 < argc) {
            cfg.dense_quant = argv[++i];
        } else if (a == "--router-quant" && i + 1 < argc) {
            cfg.router_quant = argv[++i];
        } else if (a == "--lmhead" && i + 1 < argc) {
            cfg.lmhead_quant = argv[++i];
        } else if (a == "--ple-fp8") {
            cfg.ple_fp8 = true;
        } else if (a == "--ple-fp8-scale" && i + 1 < argc) {
            cfg.ple_fp8_scale = std::strtof(argv[++i], nullptr);
        } else if (a == "--protect-outlier-experts" && i + 1 < argc) {
            cfg.protect_outlier_experts = std::atoi(argv[++i]);
        } else if (a == "--protect-outlier-layers" && i + 1 < argc) {
            cfg.protect_outlier_layers = std::atoi(argv[++i]);
        } else if (a == "--protect-quant" && i + 1 < argc) {
            cfg.protect_quant = argv[++i];
        } else if (a == "--audit-outliers") {
            cfg.audit_outliers = true;
        } else if (a == "--threads" && i + 1 < argc) {
            cfg.threads = std::atoi(argv[++i]);
        } else if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::cerr << "Unknown argument: " << a << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    if (cfg.selftest) {
        return run_selftest();
    }

    if (cfg.input_path.empty() || (!cfg.audit_outliers && cfg.output_path.empty())) {
        print_usage(argv[0]);
        return 1;
    }

    if (cfg.mode != "t2safe" && cfg.mode != "t2a") {
        std::cerr << "Invalid --mode (expected t2safe or t2a): " << cfg.mode << "\n";
        return 1;
    }

    // Mode defaults for Hadamard flags when not explicitly overridden
    if (!cfg.hadamard_set) {
        cfg.hadamard = (cfg.mode == "t2a");
    }
    if (!cfg.hadamard_moe_down_set) {
        // Default false so T2A matches current qwen4_runner.cpp (which runs H_2048 only);
        // pass --hadamard-moe-down once cmd_fwht(512) is wired in cmd_moe_ffn!
        cfg.hadamard_moe_down = false;
    }

#ifdef _OPENMP
    if (cfg.threads > 0) omp_set_num_threads(cfg.threads);
    const int n_threads = omp_get_max_threads();
#else
    const int n_threads = 1;
#endif

    // Always run quick self-test before touching multi-GB files
    if (run_selftest() != 0) return 1;

    auto t0 = std::chrono::steady_clock::now();

    // Open & mmap input GGUF
    int in_fd = ::open(cfg.input_path.c_str(), O_RDONLY);
    if (in_fd < 0) {
        std::cerr << "Failed to open input GGUF: " << cfg.input_path << "\n";
        return 1;
    }
    struct stat st{};
    if (fstat(in_fd, &st) != 0 || st.st_size < 24) {
        ::close(in_fd);
        std::cerr << "Invalid input file size\n";
        return 1;
    }
    const size_t in_size = static_cast<size_t>(st.st_size);
    uint8_t* in_base = static_cast<uint8_t*>(mmap(nullptr, in_size, PROT_READ, MAP_PRIVATE, in_fd, 0));
    if (in_base == MAP_FAILED) {
        ::close(in_fd);
        std::cerr << "mmap failed for input GGUF\n";
        return 1;
    }
    madvise(in_base, in_size, MADV_SEQUENTIAL);

    ByteReader r(in_base, in_size);
    uint32_t magic     = r.read<uint32_t>();
    uint32_t version   = r.read<uint32_t>();
    uint64_t n_tensors = r.read<uint64_t>();
    uint64_t n_kv      = r.read<uint64_t>();
    if (!r.ok() || magic != 0x46554747u || version < 2) {
        std::cerr << "Invalid GGUF header\n";
        munmap(in_base, in_size);
        ::close(in_fd);
        return 1;
    }

    uint32_t alignment = 32;
    std::vector<RawKvSpan> kv_spans;
    kv_spans.reserve(static_cast<size_t>(n_kv));

    for (uint64_t i = 0; i < n_kv && r.ok(); ++i) {
        size_t start = r.pos();
        std::string key = r.read_string();
        uint32_t vtype  = r.read<uint32_t>();
        if (key == "general.alignment" && (vtype == 4 || vtype == 10)) {
            alignment = (vtype == 4) ? r.read<uint32_t>() : static_cast<uint32_t>(r.read<uint64_t>());
        } else {
            skip_gguf_value(r, vtype);
        }
        size_t end = r.pos();
        // Strip any prior strix.* Tier 2 keys so we never emit duplicates
        if (key == "strix.hadamard" || key == "strix.hadamard_attn" ||
            key == "strix.hadamard_moe_in" || key == "strix.hadamard_moe_down" ||
            key == "strix.tier2" || key == "strix.ple_fp8" ||
            key == "strix.ple_fp8_scale" || key == "strix.outlier_experts_per_layer" ||
            key == "strix.outlier_layers_promoted") {
            continue;
        }
        kv_spans.push_back(RawKvSpan{std::move(key), start, end});
    }

    std::vector<TensorEntry> tensors;
    tensors.reserve(static_cast<size_t>(n_tensors));
    for (uint64_t i = 0; i < n_tensors && r.ok(); ++i) {
        TensorEntry te{};
        te.name   = r.read_string();
        te.n_dims = r.read<uint32_t>();
        for (uint32_t d = 0; d < te.n_dims && d < 4; ++d) te.ne[d] = r.read<uint64_t>();
        for (uint32_t d = 4; d < te.n_dims; ++d) (void)r.read<uint64_t>();
        te.in_type   = r.read<uint32_t>();
        te.in_offset = r.read<uint64_t>();
        te.in_bytes  = ggml_row_bytes(te.in_type, te.ne[0]) *
                       static_cast<size_t>(te.ne[1] * te.ne[2] * te.ne[3]);
        classify_tensor(te, cfg);
        te.out_bytes = ggml_row_bytes(te.out_type, te.ne[0]) *
                       static_cast<size_t>(te.ne[1] * te.ne[2] * te.ne[3]);
        tensors.push_back(std::move(te));
    }

    if (!r.ok()) {
        std::cerr << "Truncated GGUF header\n";
        munmap(in_base, in_size);
        ::close(in_fd);
        return 1;
    }

    const uint64_t align = std::max<uint32_t>(alignment, 1u);
    const uint64_t in_data_offset = (r.pos() + align - 1) & ~(align - 1);

    // ------------------------------------------------------------------------
    // Optional Outlier-Expert Excess Kurtosis Scan / Promotion / Audit
    // ------------------------------------------------------------------------
    int n_promoted_outlier_layers = 0;
    if (cfg.audit_outliers || cfg.protect_outlier_experts > 0 || cfg.protect_outlier_layers > 0) {
        const int top_n = std::max(1, cfg.protect_outlier_experts > 0 ? cfg.protect_outlier_experts : 4);
        std::cout << "\n=== Scanning Routed MoE Experts for Excess Kurtosis & Crest Factor (top-"
                  << top_n << "/layer) ===\n" << std::flush;
        auto ts0 = std::chrono::steady_clock::now();

        std::vector<TensorOutlierSummary> summaries;
        for (size_t idx = 0; idx < tensors.size(); ++idx) {
            const auto& te = tensors[idx];
            if ((te.family == "moe_exps_gu" || te.family == "moe_exps_dn") && te.n_dims >= 3 && te.ne[2] > 1) {
                const uint8_t* src_ptr = in_base + in_data_offset + te.in_offset;
                if (in_data_offset + te.in_offset + te.in_bytes <= in_size) {
                    summaries.push_back(scan_moe_tensor_outliers(te, idx, src_ptr, top_n));
                }
            }
        }
        std::sort(summaries.begin(), summaries.end(),
                  [](const TensorOutlierSummary& a, const TensorOutlierSummary& b) {
                      return a.topn_mean_kurt > b.topn_mean_kurt;
                  });

        double scan_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts0).count();
        std::cout << "Scanned " << summaries.size() << " 3D MoE tensors in "
                  << std::fixed << std::setprecision(1) << scan_sec << "s.\n"
                  << std::left << std::setw(32) << "Tensor"
                  << std::right << std::setw(9) << "MaxKurt"
                  << std::setw(10) << "TopNKurt"
                  << std::setw(9) << "MedKurt"
                  << std::setw(8) << "Crest"
                  << "  Top Outlier Experts (id:kurt)\n"
                  << std::string(96, '-') << "\n";

        const size_t show_k = std::min<size_t>(summaries.size(), 12);
        for (size_t i = 0; i < show_k; ++i) {
            const auto& s = summaries[i];
            std::cout << std::left << std::setw(32) << tensors[s.tensor_idx].name
                      << std::right << std::fixed << std::setprecision(2)
                      << std::setw(9) << s.max_kurtosis
                      << std::setw(10) << s.topn_mean_kurt
                      << std::setw(9) << s.median_kurtosis
                      << std::setw(8) << s.max_crest << "  ";
            for (size_t e = 0; e < std::min<size_t>(s.top_experts.size(), 4); ++e) {
                if (e > 0) std::cout << ", ";
                std::cout << "E" << s.top_experts[e].expert_id << ":"
                          << std::setprecision(1) << s.top_experts[e].kurtosis;
            }
            std::cout << "\n";
        }

        if (cfg.audit_outliers) {
            // Run real-weight FWHT-128 vs H_512 vs H_2048 & IQ4_NL vs Q4_K benchmark on top gate/up and top down outliers
            bool ran_gu = false, ran_dn = false;
            for (const auto& s : summaries) {
                const auto& te = tensors[s.tensor_idx];
                if (s.top_experts.empty()) continue;
                const uint8_t* src_ptr = in_base + in_data_offset + te.in_offset;
                if (!ran_dn && te.family == "moe_exps_dn") {
                    run_outlier_fwht_w4nl_benchmark(te, src_ptr, s.top_experts[0].expert_id);
                    ran_dn = true;
                } else if (!ran_gu && te.family == "moe_exps_gu") {
                    run_outlier_fwht_w4nl_benchmark(te, src_ptr, s.top_experts[0].expert_id);
                    ran_gu = true;
                }
                if (ran_gu && ran_dn) break;
            }
            munmap(in_base, in_size);
            ::close(in_fd);
            return 0;
        }

        // Promote top-L highest-kurtosis MoE tensors (100% GGUF-native, zero Vulkan runtime changes!)
        const int promote_count = (cfg.protect_outlier_layers > 0)
                                      ? cfg.protect_outlier_layers
                                      : std::min<int>(static_cast<int>(summaries.size()), std::max(4, cfg.protect_outlier_experts));
        for (int i = 0; i < promote_count && i < static_cast<int>(summaries.size()); ++i) {
            auto& te = tensors[summaries[static_cast<size_t>(i)].tensor_idx];
            uint32_t target_qt = te.out_type;
            if (!cfg.protect_quant.empty()) {
                target_qt = parse_qtype_name(cfg.protect_quant, te.out_type);
            } else {
                // Default 1-tier promotion: Q3_K -> Q4_K, Q4_K -> Q5_K, Q5_K -> Q6_K
                if (te.out_type == GGML_TYPE_Q3_K)      target_qt = GGML_TYPE_Q4_K;
                else if (te.out_type == GGML_TYPE_Q4_K) target_qt = GGML_TYPE_Q5_K;
                else if (te.out_type == GGML_TYPE_Q5_K) target_qt = GGML_TYPE_Q6_K;
            }
            if (target_qt != te.out_type) {
                std::cout << "  [PROMOTE] " << te.name << ": " << ggml_type_str(te.out_type)
                          << " -> " << ggml_type_str(target_qt)
                          << " (topN_kurt=" << std::fixed << std::setprecision(2)
                          << summaries[static_cast<size_t>(i)].topn_mean_kurt << ")\n";
                te.out_type  = target_qt;
                te.out_bytes = ggml_row_bytes(te.out_type, te.ne[0]) *
                               static_cast<size_t>(te.ne[1] * te.ne[2] * te.ne[3]);
                ++n_promoted_outlier_layers;
            }
        }
    }

    // ------------------------------------------------------------------------
    // Optional FP8 E4M3FN PLE Scale Tensor Detection / Injection
    // ------------------------------------------------------------------------
    bool has_ple_weight = false;
    bool has_ple_scale  = false;
    float ple_in_scale  = 1.0f;
    for (const auto& te : tensors) {
        if (te.name == "per_layer_token_embd.weight") has_ple_weight = true;
        if (te.name == "per_layer_token_embd.scale") {
            has_ple_scale = true;
            const uint8_t* sp = in_base + in_data_offset + te.in_offset;
            if (in_data_offset + te.in_offset + te.in_bytes <= in_size) {
                if (te.in_type == GGML_TYPE_F32 && te.in_bytes >= 4) {
                    std::memcpy(&ple_in_scale, sp, sizeof(float));
                } else if (te.in_type == GGML_TYPE_BF16 && te.in_bytes >= 2) {
                    uint16_t raw = 0; std::memcpy(&raw, sp, 2);
                    ple_in_scale = bf16_to_fp32(raw);
                } else if (te.in_type == GGML_TYPE_F16 && te.in_bytes >= 2) {
                    uint16_t raw = 0; std::memcpy(&raw, sp, 2);
                    ple_in_scale = fp16_to_fp32(raw);
                }
            }
        }
    }
    if (cfg.ple_fp8 && has_ple_weight && !has_ple_scale) {
        TensorEntry sc{};
        sc.name            = "per_layer_token_embd.scale";
        sc.n_dims          = 1;
        sc.ne[0]           = 1;
        sc.in_type         = GGML_TYPE_F32;
        sc.out_type        = GGML_TYPE_F32;
        sc.in_bytes        = 0;
        sc.out_bytes       = sizeof(float);
        sc.synthetic_scale = true;
        sc.family          = "ple_engram";
        tensors.push_back(std::move(sc));
    }

    // Compute aligned output tensor offsets & plan summary
    uint64_t cur_out_off = 0;
    uint64_t total_in_bytes = 0, total_out_bytes = 0;
    double   active_in_bytes = 0.0, active_out_bytes = 0.0;
    int      n_repacked = 0, n_rotated = 0, n_copied = 0;

    struct FamilyStats {
        uint64_t in_bytes  = 0;
        uint64_t out_bytes = 0;
        double   act_in    = 0.0;
        double   act_out   = 0.0;
        int      count     = 0;
        int      rotated   = 0;
        double   sum_mse   = 0.0;
        double   sum_ref2  = 0.0;
        uint64_t checked_rows = 0;
    };
    std::unordered_map<std::string, FamilyStats> fam_stats;

    for (auto& te : tensors) {
        te.out_offset = cur_out_off;
        cur_out_off = (cur_out_off + te.out_bytes + align - 1) & ~(align - 1);
        total_in_bytes  += te.in_bytes;
        total_out_bytes += te.out_bytes;

        double af = 0.0;
        is_active_per_token(te, af);
        active_in_bytes  += te.in_bytes  * af;
        active_out_bytes += te.out_bytes * af;

        auto& fs = fam_stats[te.family];
        fs.in_bytes  += te.in_bytes;
        fs.out_bytes += te.out_bytes;
        fs.act_in    += te.in_bytes  * af;
        fs.act_out   += te.out_bytes * af;
        fs.count++;
        if (te.hadamard_block > 0) { fs.rotated++; n_rotated++; }
        if (te.hadamard_block == 0 && te.in_type == te.out_type) n_copied++;
        else n_repacked++;
    }

    const std::string tier2_tag = cfg.mode + (cfg.hadamard ? "-had2048" : "-nohad") +
                                  (cfg.hadamard_moe_down ? "-haddn512" : "");

    std::cout << "\n=== Glacier.Strix Local Repack Plan ===\n"
              << "Input:          " << cfg.input_path << " (" << std::fixed << std::setprecision(3)
              << (in_size / 1e9) << " GB, " << n_tensors << " tensors)\n"
              << "Output:         " << cfg.output_path << "\n"
              << "Mode / Tag:     " << cfg.mode << " (" << tier2_tag << ")\n"
              << "Hadamard:       attn+moe_in(H_2048)=" << (cfg.hadamard ? "ON" : "OFF")
              << "  moe_down(H_512)=" << (cfg.hadamard_moe_down ? "ON" : "OFF") << "\n"
              << "Threads:        " << n_threads << "\n"
              << "Tensors:        " << n_repacked << " repacked (" << n_rotated << " rotated), "
              << n_copied << " verbatim-copied\n"
              << "Total Weights:  " << (total_in_bytes / 1e9) << " GB -> " << (total_out_bytes / 1e9)
              << " GB (" << (total_out_bytes / (1024.0 * 1024.0 * 1024.0)) << " GiB)\n"
              << "Active B/tok:   " << (active_in_bytes / 1e9) << " GB -> " << (active_out_bytes / 1e9)
              << " GB (" << std::setprecision(1)
              << (active_in_bytes > 0.0 ? (100.0 * (1.0 - active_out_bytes / active_in_bytes)) : 0.0)
              << "% traffic reduction!)\n\n";

    // Build output GGUF v3 header buffer
    const bool any_hadamard = cfg.hadamard || cfg.hadamard_moe_down;
    const bool emit_ple_fp8_kv = cfg.ple_fp8 && has_ple_weight;
    const bool emit_outlier_kv = (cfg.protect_outlier_experts > 0 || n_promoted_outlier_layers > 0);
    const uint64_t extra_kv = 5ULL + (emit_ple_fp8_kv ? 2ULL : 0ULL) + (emit_outlier_kv ? 2ULL : 0ULL);

    std::vector<uint8_t> hdr;
    hdr.reserve(in_data_offset + 4096);
    append_u32(hdr, 0x46554747u);
    append_u32(hdr, version);
    append_u64(hdr, static_cast<uint64_t>(tensors.size()));
    append_u64(hdr, static_cast<uint64_t>(kv_spans.size()) + extra_kv);

    for (const auto& sp : kv_spans) {
        hdr.insert(hdr.end(), in_base + sp.start, in_base + sp.end);
    }
    append_kv_bool(hdr, "strix.hadamard",          any_hadamard);
    append_kv_bool(hdr, "strix.hadamard_attn",     cfg.hadamard);
    append_kv_bool(hdr, "strix.hadamard_moe_in",   cfg.hadamard);
    append_kv_bool(hdr, "strix.hadamard_moe_down", cfg.hadamard_moe_down);
    append_kv_str(hdr,  "strix.tier2",             tier2_tag);
    if (emit_ple_fp8_kv) {
        append_kv_bool(hdr, "strix.ple_fp8",       true);
        append_kv_f32(hdr,  "strix.ple_fp8_scale", cfg.ple_fp8_scale);
    }
    if (emit_outlier_kv) {
        append_kv_u32(hdr, "strix.outlier_experts_per_layer", static_cast<uint32_t>(std::max(0, cfg.protect_outlier_experts)));
        append_kv_u32(hdr, "strix.outlier_layers_promoted",   static_cast<uint32_t>(n_promoted_outlier_layers));
    }

    for (const auto& te : tensors) {
        append_str(hdr, te.name);
        append_u32(hdr, te.n_dims);
        for (uint32_t d = 0; d < te.n_dims; ++d) append_u64(hdr, te.ne[d]);
        append_u32(hdr, te.out_type);
        append_u64(hdr, te.out_offset);
    }
    while ((hdr.size() % align) != 0) hdr.push_back(0);

    // Open output file
    int out_fd = ::open(cfg.output_path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (out_fd < 0) {
        std::cerr << "Failed to create output GGUF: " << cfg.output_path << "\n";
        munmap(in_base, in_size);
        ::close(in_fd);
        return 1;
    }

    if (!write_all_fd(out_fd, hdr.data(), hdr.size())) {
        std::cerr << "Failed writing GGUF header\n";
        ::close(out_fd);
        munmap(in_base, in_size);
        ::close(in_fd);
        return 1;
    }

    // Stream & process each tensor
    std::vector<uint8_t> out_buf;
    std::vector<uint8_t> zero_pad(align, 0);
    uint64_t bytes_written = 0;
    size_t   next_log_idx = 0;

    for (size_t idx = 0; idx < tensors.size(); ++idx) {
        const auto& te = tensors[idx];
        const bool is_ple_scale_out = (cfg.ple_fp8 && te.name == "per_layer_token_embd.scale");
        if (te.synthetic_scale || is_ple_scale_out) {
            const float sc_val = cfg.ple_fp8_scale;
            if (!write_all_fd(out_fd, &sc_val, sizeof(float))) {
                std::cerr << "Write failed on PLE scale tensor: " << te.name << "\n";
                ::close(out_fd);
                munmap(in_base, in_size);
                ::close(in_fd);
                return 1;
            }
            size_t pad = static_cast<size_t>(((te.out_bytes + align - 1) & ~(align - 1)) - te.out_bytes);
            if (pad > 0 && !write_all_fd(out_fd, zero_pad.data(), pad)) {
                ::close(out_fd);
                munmap(in_base, in_size);
                ::close(in_fd);
                return 1;
            }
            bytes_written += te.out_bytes + pad;
            continue;
        }

        const uint8_t* src_ptr = in_base + in_data_offset + te.in_offset;
        if (in_data_offset + te.in_offset + te.in_bytes > in_size) {
            std::cerr << "Input tensor out of bounds: " << te.name << "\n";
            ::close(out_fd);
            munmap(in_base, in_size);
            ::close(in_fd);
            return 1;
        }

        const bool is_ple_fp8_tensor = (cfg.ple_fp8 && te.name == "per_layer_token_embd.weight" && te.out_type == GGML_TYPE_I8);
        const bool verbatim = (!is_ple_fp8_tensor && te.hadamard_block == 0 && te.in_type == te.out_type);
        if (verbatim) {
            if (!write_all_fd(out_fd, src_ptr, te.out_bytes)) {
                std::cerr << "Write failed on verbatim tensor: " << te.name << "\n";
                ::close(out_fd);
                munmap(in_base, in_size);
                ::close(in_fd);
                return 1;
            }
        } else {
            const int64_t ne0         = static_cast<int64_t>(te.ne[0]);
            const int64_t n_rows      = static_cast<int64_t>(te.ne[1] * te.ne[2] * te.ne[3]);
            const size_t  in_row_sz   = ggml_row_bytes(te.in_type, te.ne[0]);
            const size_t  out_row_sz  = ggml_row_bytes(te.out_type, te.ne[0]);
            const int     h_blk       = te.hadamard_block;

            if (h_blk > 0 && (ne0 % h_blk) != 0) {
                std::cerr << "Hadamard block " << h_blk << " does not divide ne0=" << ne0
                          << " on tensor " << te.name << "\n";
                ::close(out_fd);
                munmap(in_base, in_size);
                ::close(in_fd);
                return 1;
            }

            // Stream in <=64 MiB chunks so multi-GB tensors (e.g. 20.48 GB PLE Engram) use minimal RAM
            const int64_t max_chunk_rows = std::max<int64_t>(1, static_cast<int64_t>((64ULL << 20) / std::max<size_t>(1, out_row_sz)));
            const int64_t rmse_stride = std::max<int64_t>(1, n_rows / 256);
            double tensor_mse = 0.0, tensor_ref2 = 0.0;
            uint64_t tensor_checked = 0;
            uint64_t ple_saturated  = 0;
            int error_flag = 0;

            for (int64_t row_start = 0; row_start < n_rows; row_start += max_chunk_rows) {
                const int64_t chunk_rows = std::min<int64_t>(max_chunk_rows, n_rows - row_start);
                const size_t  chunk_bytes = static_cast<size_t>(chunk_rows) * out_row_sz;
                out_buf.resize(chunk_bytes);

#pragma omp parallel reduction(+:tensor_mse, tensor_ref2, tensor_checked, ple_saturated)
                {
                    std::vector<float> row_f32(static_cast<size_t>(ne0));
                    std::vector<float> row_rec(static_cast<size_t>(ne0));

#pragma omp for schedule(static)
                    for (int64_t r_off = 0; r_off < chunk_rows; ++r_off) {
                        const int64_t  row  = row_start + r_off;
                        const uint8_t* srow = src_ptr + static_cast<size_t>(row) * in_row_sz;
                        uint8_t*       drow = out_buf.data() + static_cast<size_t>(r_off) * out_row_sz;

                        if (te.in_type == GGML_TYPE_I8 && te.name == "per_layer_token_embd.weight") {
                            dequantize_row_fp8_e4m3(srow, row_f32.data(), ne0, ple_in_scale);
                        } else {
                            if (!dequantize_row(te.in_type, srow, row_f32.data(), ne0)) {
#pragma omp atomic write
                                error_flag = 1;
                                continue;
                            }
                            if (te.name == "per_layer_token_embd.weight" && ple_in_scale != 1.0f) {
                                for (int64_t j = 0; j < ne0; ++j) row_f32[static_cast<size_t>(j)] *= ple_in_scale;
                            }
                        }

                        if (h_blk > 0) {
                            fwht_row_inplace(row_f32.data(), ne0, h_blk);
                        }

                        if (is_ple_fp8_tensor) {
                            quantize_row_fp8_e4m3(row_f32.data(), drow, ne0, cfg.ple_fp8_scale, &ple_saturated);
                        } else if (!quantize_row(te.out_type, row_f32.data(), drow, ne0)) {
#pragma omp atomic write
                            error_flag = 2;
                            continue;
                        }

                        if ((row % rmse_stride) == 0) {
                            if (is_ple_fp8_tensor) {
                                dequantize_row_fp8_e4m3(drow, row_rec.data(), ne0, cfg.ple_fp8_scale);
                            } else {
                                dequantize_row(te.out_type, drow, row_rec.data(), ne0);
                            }
                            double r_mse = 0.0, r_ref2 = 0.0;
                            for (int64_t j = 0; j < ne0; ++j) {
                                double diff = static_cast<double>(row_rec[static_cast<size_t>(j)]) - row_f32[static_cast<size_t>(j)];
                                r_mse  += diff * diff;
                                r_ref2 += static_cast<double>(row_f32[static_cast<size_t>(j)]) * row_f32[static_cast<size_t>(j)];
                            }
                            tensor_mse  += r_mse;
                            tensor_ref2 += r_ref2;
                            tensor_checked++;
                        }
                    }
                }

                if (error_flag != 0) break;
                if (!write_all_fd(out_fd, out_buf.data(), chunk_bytes)) {
                    std::cerr << "Write failed on repacked tensor: " << te.name << "\n";
                    ::close(out_fd);
                    munmap(in_base, in_size);
                    ::close(in_fd);
                    return 1;
                }
            }

            if (error_flag != 0) {
                std::cerr << "Unsupported quant/dequant type on tensor " << te.name
                          << " (" << ggml_type_str(te.in_type) << " -> " << ggml_type_str(te.out_type) << ")\n";
                ::close(out_fd);
                munmap(in_base, in_size);
                ::close(in_fd);
                return 1;
            }

            if (is_ple_fp8_tensor) {
                const double total_elems = static_cast<double>(n_rows) * static_cast<double>(ne0);
                std::cout << "  [PLE FP8] scale=" << std::scientific << std::setprecision(6) << cfg.ple_fp8_scale
                          << "  saturated=" << ple_saturated << " (" << std::fixed << std::setprecision(4)
                          << (100.0 * static_cast<double>(ple_saturated) / std::max(1.0, total_elems)) << "%)\n";
            }

            auto& fs = fam_stats[te.family];
            fs.sum_mse      += tensor_mse;
            fs.sum_ref2     += tensor_ref2;
            fs.checked_rows += tensor_checked;
        }

        // Write alignment padding after tensor
        size_t pad = static_cast<size_t>(((te.out_bytes + align - 1) & ~(align - 1)) - te.out_bytes);
        if (pad > 0 && !write_all_fd(out_fd, zero_pad.data(), pad)) {
            std::cerr << "Write failed on tensor padding\n";
            ::close(out_fd);
            munmap(in_base, in_size);
            ::close(in_fd);
            return 1;
        }
        bytes_written += te.out_bytes + pad;

        if (idx >= next_log_idx || idx + 1 == tensors.size()) {
            auto now = std::chrono::steady_clock::now();
            double sec = std::chrono::duration<double>(now - t0).count();
            double pct = 100.0 * static_cast<double>(idx + 1) / static_cast<double>(tensors.size());
            std::cout << "  [" << std::setw(3) << static_cast<int>(pct) << "%] "
                      << (idx + 1) << "/" << tensors.size() << " tensors  "
                      << std::fixed << std::setprecision(2) << (bytes_written / 1e9) << " GB written  ("
                      << std::setprecision(1) << sec << "s)\n" << std::flush;
            next_log_idx = idx + std::max<size_t>(1, tensors.size() / 10);
        }
    }

    ::fsync(out_fd);
    ::close(out_fd);
    munmap(in_base, in_size);
    ::close(in_fd);

    auto t1 = std::chrono::steady_clock::now();
    double elapsed = std::chrono::duration<double>(t1 - t0).count();

    std::cout << "\n=== Per-Family Repack Summary ===\n";
    std::cout << std::left << std::setw(16) << "Family"
              << std::right << std::setw(6) << "Cnt"
              << std::setw(6) << "Rot"
              << std::setw(11) << "In(MB)"
              << std::setw(11) << "Out(MB)"
              << std::setw(11) << "ActIn(MB)"
              << std::setw(12) << "ActOut(MB)"
              << std::setw(12) << "RelRMSE\n";
    std::cout << std::string(85, '-') << "\n";

    const char* order[] = {
        "deltanet_in", "deltanet_out", "deltanet_ba", "qsa_qkv", "qsa_out", "qsa_indexer",
        "hyper_conn", "shared_exp", "moe_router", "moe_router_sh", "moe_exps_gu", "moe_exps_dn",
        "lm_head", "token_embd", "ple_engram", "mtp_blk40", "norms_misc"
    };
    for (const char* name : order) {
        auto it = fam_stats.find(name);
        if (it == fam_stats.end()) continue;
        const auto& fs = it->second;
        double rel_rmse = (fs.checked_rows > 0 && fs.sum_ref2 > 0.0)
                          ? std::sqrt(fs.sum_mse / fs.sum_ref2) : 0.0;
        std::cout << std::left  << std::setw(16) << name
                  << std::right << std::setw(6)  << fs.count
                  << std::setw(6)  << fs.rotated
                  << std::fixed << std::setprecision(1)
                  << std::setw(11) << (fs.in_bytes / 1e6)
                  << std::setw(11) << (fs.out_bytes / 1e6)
                  << std::setw(11) << (fs.act_in / 1e6)
                  << std::setw(12) << (fs.act_out / 1e6)
                  << std::setprecision(5) << std::setw(12) << rel_rmse << "\n";
    }
    std::cout << std::string(85, '-') << "\n";
    std::cout << std::left << std::setw(28) << "TOTAL"
              << std::right << std::fixed << std::setprecision(1)
              << std::setw(11) << (total_in_bytes / 1e6)
              << std::setw(11) << (total_out_bytes / 1e6)
              << std::setw(11) << (active_in_bytes / 1e6)
              << std::setw(12) << (active_out_bytes / 1e6) << "\n";

    std::cout << "\nDONE in " << std::fixed << std::setprecision(1) << elapsed << "s! Output: "
              << cfg.output_path << " (" << std::setprecision(3) << ((hdr.size() + bytes_written) / 1e9)
              << " GB)\n";
    return 0;
}
