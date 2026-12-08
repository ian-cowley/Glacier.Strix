#include "strix/avx512_kernels.h"

#include <immintrin.h>
#include <linux/futex.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <thread>
#include <vector>

namespace strix::avx512 {

namespace {

// Persistent spin-then-futex worker pool (up to 12 threads) avoiding libgomp team-resize stalls across 4T/8T/12T calls.
struct alignas(64) PoolWorkerSlot {
    std::atomic<uint64_t> done_gen{0};
    std::atomic<uint32_t> wake_seq{0};
    std::atomic<uint32_t> sleeping{0};
};

class StrixSpinPool {
public:
    static constexpr int kMaxThreads = 12;

    static StrixSpinPool& instance() {
        static StrixSpinPool pool;
        return pool;
    }

    int capacity() const noexcept { return pool_threads_; }

    template <typename Fn>
    void parallel_for(int requested_threads, Fn&& fn) noexcept {
        int n_threads = std::min(requested_threads, pool_threads_);
        if (n_threads <= 1) {
            fn(0, 1);
            return;
        }

        while (in_use_.exchange(true, std::memory_order_acquire)) {
            _mm_pause();
        }

        auto thunk = +[](int tid, int nt, void* p) {
            (*static_cast<Fn*>(p))(tid, nt);
        };
        ctx_ = &fn;
        fn_ = thunk;
        const uint64_t g = ++next_gen_;
        dispatch_word_.store((g << 8) | static_cast<uint64_t>(n_threads), std::memory_order_seq_cst);

        for (int w = 1; w < n_threads; ++w) {
            if (slots_[w].sleeping.load(std::memory_order_seq_cst) != 0) {
                slots_[w].wake_seq.fetch_add(1, std::memory_order_acq_rel);
                syscall(SYS_futex, reinterpret_cast<uint32_t*>(&slots_[w].wake_seq), FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0);
            }
        }

        fn(0, n_threads);

        for (int w = 1; w < n_threads; ++w) {
            while (slots_[w].done_gen.load(std::memory_order_acquire) < g) {
                _mm_pause();
            }
        }

        in_use_.store(false, std::memory_order_release);
    }

private:
    StrixSpinPool() {
        const unsigned hw = std::thread::hardware_concurrency();
        pool_threads_ = hw > 0 ? std::min<int>(static_cast<int>(hw), kMaxThreads) : kMaxThreads;
        for (int w = 1; w < pool_threads_; ++w) {
            workers_[w] = std::thread([this, w]() { worker_loop(w); });
        }
    }

    ~StrixSpinPool() {
        stop_.store(true, std::memory_order_seq_cst);
        const uint64_t g = ++next_gen_;
        dispatch_word_.store((g << 8) | static_cast<uint64_t>(pool_threads_), std::memory_order_seq_cst);
        for (int w = 1; w < pool_threads_; ++w) {
            slots_[w].wake_seq.fetch_add(1, std::memory_order_acq_rel);
            syscall(SYS_futex, reinterpret_cast<uint32_t*>(&slots_[w].wake_seq), FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0);
            if (workers_[w].joinable()) workers_[w].join();
        }
    }

    void worker_loop(int tid) noexcept {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(tid, &set);
        sched_setaffinity(0, sizeof(set), &set);

        uint64_t seen = 0;
        while (!stop_.load(std::memory_order_relaxed)) {
            uint64_t dw = 0;
            uint64_t g = seen;
            int nt = 0;

            for (int s = 0; s < 16384; ++s) {
                dw = dispatch_word_.load(std::memory_order_acquire);
                g = dw >> 8;
                nt = static_cast<int>(dw & 0xFFu);
                if (g != seen && tid < nt)
                    break;
                if (g != seen && tid >= nt)
                    seen = g;
                _mm_pause();
            }

            if (g == seen || tid >= nt) {
                const uint32_t seq = slots_[tid].wake_seq.load(std::memory_order_acquire);
                slots_[tid].sleeping.store(1, std::memory_order_seq_cst);
                dw = dispatch_word_.load(std::memory_order_seq_cst);
                g = dw >> 8;
                nt = static_cast<int>(dw & 0xFFu);
                const bool stopping = stop_.load(std::memory_order_seq_cst);
                if (!stopping && (g == seen || tid >= nt)) {
                    seen = g;
                    syscall(SYS_futex, reinterpret_cast<uint32_t*>(&slots_[tid].wake_seq), FUTEX_WAIT_PRIVATE, seq, nullptr, nullptr, 0);
                }
                slots_[tid].sleeping.store(0, std::memory_order_release);
                if (stop_.load(std::memory_order_acquire)) break;
                dw = dispatch_word_.load(std::memory_order_acquire);
                g = dw >> 8;
                nt = static_cast<int>(dw & 0xFFu);
                if (g == seen || tid >= nt) {
                    seen = g;
                    continue;
                }
            }

            seen = g;
            auto f = fn_;
            void* c = ctx_;
            if (f) f(tid, nt, c);
            slots_[tid].done_gen.store(seen, std::memory_order_release);
        }
    }

    int pool_threads_ = kMaxThreads;
    uint64_t next_gen_ = 0;
    alignas(64) std::atomic<bool> in_use_{false};
    alignas(64) std::atomic<bool> stop_{false};
    alignas(64) std::atomic<uint64_t> dispatch_word_{0};
    void (*fn_)(int, int, void*) = nullptr;
    void* ctx_ = nullptr;
    PoolWorkerSlot slots_[kMaxThreads]{};
    std::thread workers_[kMaxThreads]{};
};

static inline float fp16_to_fp32(uint16_t h) noexcept {
    return _cvtsh_ss(h);
}

static inline float bf16_to_fp32(uint16_t b) noexcept {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline void pin_current_thread_cpu(int cpu_id) noexcept {
    thread_local int tl_last_cpu = -1;
    if (tl_last_cpu == cpu_id) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu_id, &set);
    if (sched_setaffinity(0, sizeof(set), &set) == 0) {
        tl_last_cpu = cpu_id;
    }
}

// ============================================================================
// Exact GGML packed block definitions
// ============================================================================
struct __attribute__((packed)) BlockQ8_0 {
    uint16_t d;
    int8_t   qs[32];
};
static_assert(sizeof(BlockQ8_0) == 34);

struct __attribute__((packed)) BlockQ4_0 {
    uint16_t d;
    uint8_t  qs[16];
};
static_assert(sizeof(BlockQ4_0) == 18);

struct __attribute__((packed)) BlockIQ4_NL {
    uint16_t d;
    uint8_t  qs[16];
};
static_assert(sizeof(BlockIQ4_NL) == 18);

struct __attribute__((packed)) BlockQ3_K {
    uint8_t  hmask[32];
    uint8_t  qs[64];
    uint8_t  scales[12];
    uint16_t d;
};
static_assert(sizeof(BlockQ3_K) == 110);

struct __attribute__((packed)) BlockQ4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qs[128];
};
static_assert(sizeof(BlockQ4_K) == 144);

struct __attribute__((packed)) BlockQ5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qh[32];
    uint8_t  qs[128];
};
static_assert(sizeof(BlockQ5_K) == 176);

struct __attribute__((packed)) BlockQ6_K {
    uint8_t  ql[128];
    uint8_t  qh[64];
    int8_t   scales[16];
    uint16_t d;
};
static_assert(sizeof(BlockQ6_K) == 210);

struct alignas(64) BlockQ8_K_Act {
    int8_t  qs[256];     // 64-byte aligned for _mm512_load_si512!
    float   d;
    int16_t bsums[16];
};

static constexpr int8_t KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

static inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) noexcept {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4)   | ((q[j] >> 6) << 4));
    }
}

static inline void dequant_q8_0_row_avx512(const uint8_t* row_ptr, int32_t dim, float* dst, float scale) noexcept {
    const int32_t nb = dim / 32;
    for (int32_t b = 0; b < nb; ++b) {
        const auto* blk = reinterpret_cast<const BlockQ8_0*>(row_ptr + static_cast<size_t>(b) * 34);
        const __m512 vs = _mm512_set1_ps(fp16_to_fp32(blk->d) * scale);
        const __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk->qs + 0));
        const __m128i hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk->qs + 16));
        const __m512 f0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo)), vs);
        const __m512 f1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi)), vs);
        _mm512_storeu_ps(dst + b * 32 + 0,  f0);
        _mm512_storeu_ps(dst + b * 32 + 16, f1);
    }
}

static inline float fp8_e4m3fn_to_fp32_scalar(uint8_t b) noexcept {
    const uint32_t sign = static_cast<uint32_t>(b & 0x80u) << 24;
    const uint32_t u    = static_cast<uint32_t>(b & 0x7Fu);
    if (u == 0x7Fu) return 0.0f;
    if (u < 8u) {
        const float mag = static_cast<float>(u) * (1.0f / 512.0f);
        return sign ? -mag : mag;
    }
    const uint32_t bits = sign | ((u << 20) + (120u << 23));
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

static inline void dequant_fp8_e4m3_row_avx512(const uint8_t* row_ptr, int32_t dim, float* dst, float scale) noexcept {
    const __m512i v_mask7f   = _mm512_set1_epi32(0x7F);
    const __m512i v_mask80   = _mm512_set1_epi32(0x80);
    const __m512i v_8        = _mm512_set1_epi32(8);
    const __m512i v_nan      = _mm512_set1_epi32(0x7F);
    const __m512i v_exp_bias = _mm512_set1_epi32(120 << 23);
    const __m512  v_scale    = _mm512_set1_ps(scale);
    const __m512  v_subscale = _mm512_set1_ps(scale * (1.0f / 512.0f));

    int32_t i = 0;
    for (; i + 16 <= dim; i += 16) {
        const __m128i raw8  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row_ptr + i));
        const __m512i b     = _mm512_cvtepu8_epi32(raw8);
        const __m512i u     = _mm512_and_si512(b, v_mask7f);
        const __m512i sign  = _mm512_slli_epi32(_mm512_and_si512(b, v_mask80), 24);

        const __mmask16 k_sub = _mm512_cmplt_epu32_mask(u, v_8);
        const __mmask16 k_ok  = _mm512_cmpneq_epi32_mask(u, v_nan);

        const __m512i norm_bits = _mm512_add_epi32(_mm512_slli_epi32(u, 20), v_exp_bias);
        const __m512  norm_mag  = _mm512_mul_ps(_mm512_castsi512_ps(norm_bits), v_scale);
        const __m512  sub_mag   = _mm512_mul_ps(_mm512_cvtepi32_ps(u), v_subscale);

        const __m512  mag      = _mm512_mask_blend_ps(k_sub, norm_mag, sub_mag);
        const __m512i signed_i = _mm512_xor_si512(_mm512_castps_si512(mag), sign);
        const __m512  out_v    = _mm512_maskz_mov_ps(k_ok, _mm512_castsi512_ps(signed_i));
        _mm512_storeu_ps(dst + i, out_v);
    }
    for (; i < dim; ++i) {
        dst[i] = fp8_e4m3fn_to_fp32_scalar(row_ptr[i]) * scale;
    }
}

static inline void quantize_f32_to_q8_k_avx512(const float* x, BlockQ8_K_Act* out, int32_t K) noexcept {
    const int32_t nb = K / 256;
    const __m512 sign_mask = _mm512_set1_ps(-0.0f);
    const __m512i v_min = _mm512_set1_epi32(-127);
    const __m512i v_max = _mm512_set1_epi32(127);

    for (int32_t b = 0; b < nb; ++b) {
        const float* xb = x + b * 256;
        __m512 amax_v = _mm512_setzero_ps();
        for (int i = 0; i < 256; i += 16) {
            __m512 v = _mm512_andnot_ps(sign_mask, _mm512_loadu_ps(xb + i));
            amax_v = _mm512_max_ps(amax_v, v);
        }
        const float amax = _mm512_reduce_max_ps(amax_v);
        const float d = amax / 127.0f;
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        out[b].d = d;
        const __m512 vid = _mm512_set1_ps(id);

        for (int g = 0; g < 16; ++g) {
            __m512 vf = _mm512_mul_ps(_mm512_loadu_ps(xb + g * 16), vid);
            __m512i vi = _mm512_cvtps_epi32(vf); // round to nearest even
            vi = _mm512_max_epi32(v_min, _mm512_min_epi32(v_max, vi));
            out[b].bsums[g] = static_cast<int16_t>(_mm512_reduce_add_epi32(vi));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out[b].qs + g * 16), _mm512_cvtepi32_epi8(vi));
        }
    }
}

// True 512-bit AVX-512 VNNI (_mm512_dpbusd_epi32) Q4_K 4-row unrolled GEMV kernel
static inline void gemv_q4_k_vnni_4rows(
    const BlockQ4_K* __restrict__ w0,
    const BlockQ4_K* __restrict__ w1,
    const BlockQ4_K* __restrict__ w2,
    const BlockQ4_K* __restrict__ w3,
    const BlockQ8_K_Act* __restrict__ x,
    int32_t nb,
    float* __restrict__ y0,
    float* __restrict__ y1,
    float* __restrict__ y2,
    float* __restrict__ y3) noexcept
{
    __m512 accf0 = _mm512_setzero_ps();
    __m512 accf1 = _mm512_setzero_ps();
    __m512 accf2 = _mm512_setzero_ps();
    __m512 accf3 = _mm512_setzero_ps();
    float msum0 = 0.0f, msum1 = 0.0f, msum2 = 0.0f, msum3 = 0.0f;
    const __m256i m0f = _mm256_set1_epi8(0x0F);

    for (int32_t b = 0; b < nb; ++b) {
        const __m512i xv0 = _mm512_load_si512(x[b].qs + 0);
        const __m512i xv1 = _mm512_load_si512(x[b].qs + 64);
        const __m512i xv2 = _mm512_load_si512(x[b].qs + 128);
        const __m512i xv3 = _mm512_load_si512(x[b].qs + 192);
        const __m512i xvs[4] = {xv0, xv1, xv2, xv3};
        const float xd = x[b].d;

        int32_t bs[8];
        for (int s = 0; s < 8; ++s) {
            bs[s] = static_cast<int32_t>(x[b].bsums[2 * s]) + static_cast<int32_t>(x[b].bsums[2 * s + 1]);
        }

        auto proc = [&](const BlockQ4_K& blk, __m512& accf, float& msum) {
            uint8_t sc[8], mn[8];
            for (int j = 0; j < 4; ++j) {
                sc[j] = blk.scales[j] & 63;
                mn[j] = blk.scales[j + 4] & 63;
            }
            for (int j = 4; j < 8; ++j) {
                sc[j] = static_cast<uint8_t>((blk.scales[j + 4] & 0x0F) | ((blk.scales[j - 4] >> 6) << 4));
                mn[j] = static_cast<uint8_t>((blk.scales[j + 4] >> 4)   | ((blk.scales[j] >> 6) << 4));
            }
            int32_t m_dot = 0;
            for (int s = 0; s < 8; ++s) m_dot += static_cast<int32_t>(mn[s]) * bs[s];

            __m512i sumi = _mm512_setzero_si512();
            for (int j = 0; j < 4; ++j) {
                __m256i q256 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qs + j * 32));
                __m256i lo = _mm256_and_si256(q256, m0f);
                __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q256, 4), m0f);
                __m512i q512 = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
                __m512i dp = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q512, xvs[j]);
                __m512i sc512 = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_set1_epi32(static_cast<int32_t>(sc[2 * j]))),
                    _mm256_set1_epi32(static_cast<int32_t>(sc[2 * j + 1])), 1);
                sumi = _mm512_add_epi32(sumi, _mm512_mullo_epi32(dp, sc512));
            }
            const float dd = fp16_to_fp32(blk.d) * xd;
            const float dm = fp16_to_fp32(blk.dmin) * xd;
            accf = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sumi), _mm512_set1_ps(dd), accf);
            msum -= dm * static_cast<float>(m_dot);
        };

        proc(w0[b], accf0, msum0);
        proc(w1[b], accf1, msum1);
        proc(w2[b], accf2, msum2);
        proc(w3[b], accf3, msum3);
    }

    *y0 = _mm512_reduce_add_ps(accf0) + msum0;
    *y1 = _mm512_reduce_add_ps(accf1) + msum1;
    *y2 = _mm512_reduce_add_ps(accf2) + msum2;
    *y3 = _mm512_reduce_add_ps(accf3) + msum3;
}

static inline float dot_q4_k_vnni_1row(
    const BlockQ4_K* __restrict__ w,
    const BlockQ8_K_Act* __restrict__ x,
    int32_t nb) noexcept
{
    __m512 accf = _mm512_setzero_ps();
    float msum = 0.0f;
    const __m256i m0f = _mm256_set1_epi8(0x0F);

    for (int32_t b = 0; b < nb; ++b) {
        const BlockQ4_K& blk = w[b];
        uint8_t sc[8], mn[8];
        for (int j = 0; j < 4; ++j) { sc[j] = blk.scales[j] & 63; mn[j] = blk.scales[j + 4] & 63; }
        for (int j = 4; j < 8; ++j) {
            sc[j] = static_cast<uint8_t>((blk.scales[j + 4] & 0x0F) | ((blk.scales[j - 4] >> 6) << 4));
            mn[j] = static_cast<uint8_t>((blk.scales[j + 4] >> 4)   | ((blk.scales[j] >> 6) << 4));
        }
        int32_t m_dot = 0;
        for (int s = 0; s < 8; ++s) {
            m_dot += static_cast<int32_t>(mn[s]) *
                     (static_cast<int32_t>(x[b].bsums[2 * s]) + static_cast<int32_t>(x[b].bsums[2 * s + 1]));
        }
        __m512i sumi = _mm512_setzero_si512();
        for (int j = 0; j < 4; ++j) {
            __m512i xv = _mm512_load_si512(x[b].qs + j * 64);
            __m256i q256 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qs + j * 32));
            __m256i lo = _mm256_and_si256(q256, m0f);
            __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q256, 4), m0f);
            __m512i q512 = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
            __m512i dp = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q512, xv);
            __m512i sc512 = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_set1_epi32(static_cast<int32_t>(sc[2 * j]))),
                _mm256_set1_epi32(static_cast<int32_t>(sc[2 * j + 1])), 1);
            sumi = _mm512_add_epi32(sumi, _mm512_mullo_epi32(dp, sc512));
        }
        const float dd = fp16_to_fp32(blk.d) * x[b].d;
        const float dm = fp16_to_fp32(blk.dmin) * x[b].d;
        accf = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sumi), _mm512_set1_ps(dd), accf);
        msum -= dm * static_cast<float>(m_dot);
    }
    return _mm512_reduce_add_ps(accf) + msum;
}

static inline float dot_f32_avx512(const float* __restrict__ a, const float* __restrict__ b, int32_t n) noexcept {
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    int32_t i = 0;
    for (; i + 32 <= n; i += 32) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i),      _mm512_loadu_ps(b + i),      acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), acc1);
    }
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), acc0);
    }
    float sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

static inline float dot_f16_f32_avx512(const uint16_t* __restrict__ a_f16, const float* __restrict__ b, int32_t n) noexcept {
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    int32_t i = 0;
    for (; i + 32 <= n; i += 32) {
        __m512 va0 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a_f16 + i)));
        __m512 va1 = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a_f16 + i + 16)));
        acc0 = _mm512_fmadd_ps(va0, _mm512_loadu_ps(b + i),      acc0);
        acc1 = _mm512_fmadd_ps(va1, _mm512_loadu_ps(b + i + 16), acc1);
    }
    for (; i + 16 <= n; i += 16) {
        __m512 va = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a_f16 + i)));
        acc0 = _mm512_fmadd_ps(va, _mm512_loadu_ps(b + i), acc0);
    }
    float sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    for (; i < n; ++i) sum += fp16_to_fp32(a_f16[i]) * b[i];
    return sum;
}

static inline uint64_t xorshift64star(uint64_t* state) noexcept {
    uint64_t x = *state;
    if (x == 0) x = 0x9E3779B97F4A7C15ULL;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static constexpr int8_t TMAC_LEVELS_2B[4] = {-3, -1, 1, 3};

static inline void build_lut3_i8_avx512(float a0, float a1, float a2, float inv_scale, int8_t lut[64]) noexcept {
    const float s0 = a0 * inv_scale, s1 = a1 * inv_scale, s2 = a2 * inv_scale;
    alignas(64) float p01[16];
    for (int q1 = 0; q1 < 4; ++q1) {
        for (int q0 = 0; q0 < 4; ++q0) {
            p01[q1 * 4 + q0] = TMAC_LEVELS_2B[q0] * s0 + TMAC_LEVELS_2B[q1] * s1;
        }
    }
    const __m512 v01 = _mm512_load_ps(p01);
    const __m512i mn = _mm512_set1_epi32(-31);
    const __m512i mx = _mm512_set1_epi32(31);
    auto pack16 = [&](float c2, int8_t* dst) {
        __m512i vi = _mm512_cvtps_epi32(_mm512_add_ps(v01, _mm512_set1_ps(c2 * s2)));
        vi = _mm512_max_epi32(mn, _mm512_min_epi32(mx, vi));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), _mm512_cvtepi32_epi8(vi));
    };
    pack16(-3.0f, lut + 0);
    pack16(-1.0f, lut + 16);
    pack16( 1.0f, lut + 32);
    pack16( 3.0f, lut + 48);
}

struct alignas(64) TMacActGroup96 {
    int8_t lut[32][64];
    float  scale[8];
};

} // anonymous namespace

// ============================================================================
// 1. PLE 3-gram Engram Q8_0 Prefetch & AVX-512 Gather-Dequant
// ============================================================================
void ple_prefetch_q8_0(const uint8_t* table_base,
                       const int64_t* row_ids,
                       int32_t n_heads,
                       int32_t head_dim)
{
    if (!table_base || !row_ids || n_heads <= 0 || head_dim <= 0) return;
    const size_t row_bytes = static_cast<size_t>(head_dim / 32) * 34;
    for (int32_t h = 0; h < n_heads; ++h) {
        if (row_ids[h] < 0) continue;
        const uintptr_t raw = reinterpret_cast<uintptr_t>(table_base + static_cast<size_t>(row_ids[h]) * row_bytes);
        const uintptr_t aligned = raw & ~static_cast<uintptr_t>(4095);
        const size_t len = ((raw + row_bytes - aligned) + 4095) & ~static_cast<size_t>(4095);
        madvise(reinterpret_cast<void*>(aligned), len, MADV_WILLNEED);
    }
}

void ple_gather_dequant_q8_0(const uint8_t* table_base,
                             const int64_t* row_ids,
                             int32_t n_heads,
                             int32_t head_dim,
                             float* dst_out,
                             float scale,
                             bool parallel_cold)
{
    if (!table_base || !row_ids || !dst_out || n_heads <= 0 || head_dim <= 0) return;
    const size_t row_bytes = static_cast<size_t>(head_dim / 32) * 34;

    if (!parallel_cold || n_heads < 4) {
        for (int32_t h = 0; h < n_heads; ++h) {
            float* dst = dst_out + static_cast<size_t>(h) * head_dim;
            if (row_ids[h] < 0) {
                std::memset(dst, 0, static_cast<size_t>(head_dim) * sizeof(float));
                continue;
            }
            const uint8_t* row_ptr = table_base + static_cast<size_t>(row_ids[h]) * row_bytes;
            dequant_q8_0_row_avx512(row_ptr, head_dim, dst, scale);
        }
        return;
    }

    // Parallel cold NVMe QD4 fault path on Zen 5 cores (CPUs 0-3 -> 54.6 us p50!)
    StrixSpinPool::instance().parallel_for(4, [&](int tid, int nt) {
        pin_current_thread_cpu(tid);
        const int32_t chunk = (n_heads + nt - 1) / nt;
        const int32_t h0 = tid * chunk;
        const int32_t h1 = std::min(h0 + chunk, n_heads);
        for (int32_t h = h0; h < h1; ++h) {
            float* dst = dst_out + static_cast<size_t>(h) * head_dim;
            if (row_ids[h] < 0) {
                std::memset(dst, 0, static_cast<size_t>(head_dim) * sizeof(float));
                continue;
            }
            const uint8_t* row_ptr = table_base + static_cast<size_t>(row_ids[h]) * row_bytes;
            dequant_q8_0_row_avx512(row_ptr, head_dim, dst, scale);
        }
    });
}

void ple_prefetch_fp8_e4m3(const uint8_t* table_base,
                           const int64_t* row_ids,
                           int32_t n_heads,
                           int32_t head_dim)
{
    if (!table_base || !row_ids || n_heads <= 0 || head_dim <= 0) return;
    const size_t row_bytes = static_cast<size_t>(head_dim);
    for (int32_t h = 0; h < n_heads; ++h) {
        if (row_ids[h] < 0) continue;
        const uintptr_t raw = reinterpret_cast<uintptr_t>(table_base + static_cast<size_t>(row_ids[h]) * row_bytes);
        const uintptr_t aligned = raw & ~static_cast<uintptr_t>(4095);
        const size_t len = ((raw + row_bytes - aligned) + 4095) & ~static_cast<size_t>(4095);
        madvise(reinterpret_cast<void*>(aligned), len, MADV_WILLNEED);
    }
}

void ple_gather_dequant_fp8_e4m3(const uint8_t* table_base,
                                 const int64_t* row_ids,
                                 int32_t n_heads,
                                 int32_t head_dim,
                                 float* dst_out,
                                 float scale,
                                 bool parallel_cold)
{
    if (!table_base || !row_ids || !dst_out || n_heads <= 0 || head_dim <= 0) return;
    const size_t row_bytes = static_cast<size_t>(head_dim);

    if (!parallel_cold || n_heads < 4) {
        for (int32_t h = 0; h < n_heads; ++h) {
            float* dst = dst_out + static_cast<size_t>(h) * head_dim;
            if (row_ids[h] < 0) {
                std::memset(dst, 0, static_cast<size_t>(head_dim) * sizeof(float));
                continue;
            }
            const uint8_t* row_ptr = table_base + static_cast<size_t>(row_ids[h]) * row_bytes;
            dequant_fp8_e4m3_row_avx512(row_ptr, head_dim, dst, scale);
        }
        return;
    }

    // Parallel cold NVMe QD4 fault path on Zen 5 cores (CPUs 0-3)
    StrixSpinPool::instance().parallel_for(4, [&](int tid, int nt) {
        pin_current_thread_cpu(tid);
        const int32_t chunk = (n_heads + nt - 1) / nt;
        const int32_t h0 = tid * chunk;
        const int32_t h1 = std::min(h0 + chunk, n_heads);
        for (int32_t h = h0; h < h1; ++h) {
            float* dst = dst_out + static_cast<size_t>(h) * head_dim;
            if (row_ids[h] < 0) {
                std::memset(dst, 0, static_cast<size_t>(head_dim) * sizeof(float));
                continue;
            }
            const uint8_t* row_ptr = table_base + static_cast<size_t>(row_ids[h]) * row_bytes;
            dequant_fp8_e4m3_row_avx512(row_ptr, head_dim, dst, scale);
        }
    });
}

// ============================================================================
// 2. O(1) CPU Embedding Row Extraction (IQ4_NL, Q8_0, Q4_0, Q4_K, Q5_K, Q6_K, BF16, F16, F32)
// ============================================================================
void extract_embedding_row(GgmlType type,
                           const uint8_t* embd_base,
                           int32_t token_id,
                           int32_t dim,
                           float* dst_out)
{
    if (!embd_base || !dst_out || token_id < 0 || dim <= 0) return;

    switch (type) {
    case GgmlType::F32: {
        const float* src = reinterpret_cast<const float*>(embd_base) + static_cast<size_t>(token_id) * dim;
        std::memcpy(dst_out, src, static_cast<size_t>(dim) * sizeof(float));
        break;
    }
    case GgmlType::F16: {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(embd_base) + static_cast<size_t>(token_id) * dim;
        int32_t i = 0;
        for (; i + 16 <= dim; i += 16) {
            __m512 f = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)));
            _mm512_storeu_ps(dst_out + i, f);
        }
        for (; i < dim; ++i) dst_out[i] = fp16_to_fp32(src[i]);
        break;
    }
    case GgmlType::BF16: {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(embd_base) + static_cast<size_t>(token_id) * dim;
        int32_t i = 0;
        for (; i + 16 <= dim; i += 16) {
            __m512i u16 = _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)));
            __m512i u32 = _mm512_slli_epi32(u16, 16);
            _mm512_storeu_ps(dst_out + i, _mm512_castsi512_ps(u32));
        }
        for (; i < dim; ++i) dst_out[i] = bf16_to_fp32(src[i]);
        break;
    }
    case GgmlType::Q8_0: {
        const size_t row_bytes = static_cast<size_t>(dim / 32) * sizeof(BlockQ8_0);
        dequant_q8_0_row_avx512(embd_base + static_cast<size_t>(token_id) * row_bytes, dim, dst_out, 1.0f);
        break;
    }
    case GgmlType::Q4_0: {
        const int32_t nb = dim / 32;
        const size_t row_bytes = static_cast<size_t>(nb) * sizeof(BlockQ4_0);
        const auto* row = reinterpret_cast<const BlockQ4_0*>(embd_base + static_cast<size_t>(token_id) * row_bytes);
        const __m128i m0f = _mm_set1_epi8(0x0F);
        const __m512i v8  = _mm512_set1_epi32(8);
        for (int32_t b = 0; b < nb; ++b) {
            const __m512 vd = _mm512_set1_ps(fp16_to_fp32(row[b].d));
            const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b].qs));
            const __m128i lo = _mm_and_si128(q, m0f);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(q, 4), m0f);
            const __m512 f0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(lo), v8)), vd);
            const __m512 f1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(hi), v8)), vd);
            _mm512_storeu_ps(dst_out + b * 32 + 0,  f0);
            _mm512_storeu_ps(dst_out + b * 32 + 16, f1);
        }
        break;
    }
    case GgmlType::IQ4_NL: {
        // Exact GGML dequantize_row_iq4_nl (18B / 32 weights, split-half nibble order 0..15 / 16..31)
        const int32_t nb = dim / 32;
        const size_t row_bytes = static_cast<size_t>(nb) * sizeof(BlockIQ4_NL);
        const auto* row = reinterpret_cast<const BlockIQ4_NL*>(embd_base + static_cast<size_t>(token_id) * row_bytes);
        const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(KVALUES_IQ4NL));
        const __m128i m0f = _mm_set1_epi8(0x0F);
        for (int32_t b = 0; b < nb; ++b) {
            const __m512 vd = _mm512_set1_ps(fp16_to_fp32(row[b].d));
            const __m128i q  = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row[b].qs));
            const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(q, m0f));
            const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q, 4), m0f));
            const __m512 f0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo)), vd);
            const __m512 f1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi)), vd);
            _mm512_storeu_ps(dst_out + b * 32 + 0,  f0);
            _mm512_storeu_ps(dst_out + b * 32 + 16, f1);
        }
        break;
    }
    case GgmlType::Q3_K: {
        // Exact GGML dequantize_row_q3_K (110 bytes / 256 elements)
        constexpr uint32_t kmask1 = 0x03030303u;
        constexpr uint32_t kmask2 = 0x0f0f0f0fu;
        const int32_t nb = dim / 256;
        const size_t row_bytes = static_cast<size_t>(nb) * sizeof(BlockQ3_K);
        const auto* row = reinterpret_cast<const BlockQ3_K*>(embd_base + static_cast<size_t>(token_id) * row_bytes);
        float* y = dst_out;
        for (int32_t b = 0; b < nb; ++b) {
            const float d_all = fp16_to_fp32(row[b].d);
            const uint8_t* q  = row[b].qs;
            const uint8_t* hm = row[b].hmask;
            uint8_t m = 1;
            uint32_t aux[4];
            std::memcpy(aux, row[b].scales, 12);
            const uint32_t tmp = aux[2];
            aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
            aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
            aux[0] = (aux[0] & kmask2)        | (((tmp >> 0) & kmask1) << 4);
            aux[1] = (aux[1] & kmask2)        | (((tmp >> 2) & kmask1) << 4);
            const auto* scales = reinterpret_cast<const int8_t*>(aux);
            int is = 0;
            for (int n = 0; n < 256; n += 128) {
                int shift = 0;
                for (int j = 0; j < 4; ++j) {
                    float dl = d_all * static_cast<float>(scales[is++] - 32);
                    for (int l = 0; l < 16; ++l) {
                        *y++ = dl * static_cast<float>(static_cast<int8_t>((q[l + 0] >> shift) & 3) - ((hm[l + 0] & m) ? 0 : 4));
                    }
                    dl = d_all * static_cast<float>(scales[is++] - 32);
                    for (int l = 0; l < 16; ++l) {
                        *y++ = dl * static_cast<float>(static_cast<int8_t>((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));
                    }
                    shift += 2;
                    m <<= 1;
                }
                q += 32;
            }
        }
        break;
    }
    case GgmlType::Q4_K: {
        const int32_t nb = dim / 256;
        const size_t row_bytes = static_cast<size_t>(nb) * sizeof(BlockQ4_K);
        const auto* row = reinterpret_cast<const BlockQ4_K*>(embd_base + static_cast<size_t>(token_id) * row_bytes);
        for (int32_t b = 0; b < nb; ++b) {
            const float d = fp16_to_fp32(row[b].d);
            const float dmin = fp16_to_fp32(row[b].dmin);
            float* y = dst_out + b * 256;
            const uint8_t* q = row[b].qs;
            for (int j = 0; j < 4; ++j) {
                uint8_t sc0, m0, sc1, m1;
                get_scale_min_k4(2 * j,     row[b].scales, sc0, m0);
                get_scale_min_k4(2 * j + 1, row[b].scales, sc1, m1);
                const float d1 = d * sc0, min1 = dmin * m0;
                const float d2 = d * sc1, min2 = dmin * m1;
                for (int l = 0; l < 32; ++l) {
                    y[j * 64 + l]      = d1 * static_cast<float>(q[j * 32 + l] & 0x0F) - min1;
                    y[j * 64 + l + 32] = d2 * static_cast<float>(q[j * 32 + l] >> 4)   - min2;
                }
            }
        }
        break;
    }
    case GgmlType::Q5_K: {
        const int32_t nb = dim / 256;
        const size_t row_bytes = static_cast<size_t>(nb) * sizeof(BlockQ5_K);
        const auto* row = reinterpret_cast<const BlockQ5_K*>(embd_base + static_cast<size_t>(token_id) * row_bytes);
        for (int32_t b = 0; b < nb; ++b) {
            const float d = fp16_to_fp32(row[b].d);
            const float dmin = fp16_to_fp32(row[b].dmin);
            float* y = dst_out + b * 256;
            const uint8_t* ql = row[b].qs;
            const uint8_t* qh = row[b].qh;
            uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j < 4; ++j) {
                uint8_t sc0, m0, sc1, m1;
                get_scale_min_k4(2 * j,     row[b].scales, sc0, m0);
                get_scale_min_k4(2 * j + 1, row[b].scales, sc1, m1);
                const float d1 = d * sc0, min1 = dmin * m0;
                const float d2 = d * sc1, min2 = dmin * m1;
                for (int l = 0; l < 32; ++l) {
                    const uint8_t lo = (ql[j * 32 + l] & 0x0F) + ((qh[l] & u1) ? 16 : 0);
                    const uint8_t hi = (ql[j * 32 + l] >> 4)   + ((qh[l] & u2) ? 16 : 0);
                    y[j * 64 + l]      = d1 * static_cast<float>(lo) - min1;
                    y[j * 64 + l + 32] = d2 * static_cast<float>(hi) - min2;
                }
                u1 <<= 2;
                u2 <<= 2;
            }
        }
        break;
    }
    case GgmlType::Q6_K: {
        const int32_t nb = dim / 256;
        const size_t row_bytes = static_cast<size_t>(nb) * sizeof(BlockQ6_K);
        const auto* row = reinterpret_cast<const BlockQ6_K*>(embd_base + static_cast<size_t>(token_id) * row_bytes);
        for (int32_t b = 0; b < nb; ++b) {
            const float d = fp16_to_fp32(row[b].d);
            float* y = dst_out + b * 256;
            for (int half = 0; half < 2; ++half) {
                const uint8_t* ql = row[b].ql + half * 64;
                const uint8_t* qh = row[b].qh + half * 32;
                const int8_t*  sc = row[b].scales + half * 8;
                float* yh = y + half * 128;
                for (int l = 0; l < 32; ++l) {
                    const int is = l / 16;
                    const int8_t q1 = static_cast<int8_t>(((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32);
                    const int8_t q2 = static_cast<int8_t>(((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
                    const int8_t q3 = static_cast<int8_t>(((ql[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32);
                    const int8_t q4 = static_cast<int8_t>(((ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32);
                    yh[l +  0] = d * sc[is + 0] * q1;
                    yh[l + 32] = d * sc[is + 2] * q2;
                    yh[l + 64] = d * sc[is + 4] * q3;
                    yh[l + 96] = d * sc[is + 6] * q4;
                }
            }
        }
        break;
    }
    default:
        std::memset(dst_out, 0, static_cast<size_t>(dim) * sizeof(float));
        break;
    }
}

// ============================================================================
// 3. L3-Resident 16K x 2048 Q4_K AVX-512 VNNI Shortlisted MTP lm_head
// ============================================================================
size_t shortlist_q4_k_packed_bytes(int32_t n_rows, int32_t dim) {
    return static_cast<size_t>(n_rows) * static_cast<size_t>(dim / 256) * sizeof(BlockQ4_K);
}

void shortlist_q4_k_pack(const uint8_t* src_q4k, uint8_t* dst_packed, int32_t n_rows, int32_t dim) {
    if (!src_q4k || !dst_packed || src_q4k == dst_packed) return;
    std::memcpy(dst_packed, src_q4k, shortlist_q4_k_packed_bytes(n_rows, dim));
}

void shortlist_lmhead_q4_k(const uint8_t* q4k_weights,
                           int32_t n_rows,
                           int32_t dim,
                           const float* h_in,
                           float* logits_out,
                           int32_t* out_argmax_idx,
                           float* out_argmax_val)
{
    if (!q4k_weights || !h_in || !logits_out || n_rows <= 0 || dim <= 0 || (dim % 256) != 0) return;
    const int32_t nb = dim / 256;

    // Zero-alloc stack activation quantization (supports up to dim=16384 -> 64 blocks)
    alignas(64) BlockQ8_K_Act stack_x[64];
    std::vector<BlockQ8_K_Act> heap_x;
    BlockQ8_K_Act* x_q8 = stack_x;
    if (nb > 64) {
        heap_x.resize(static_cast<size_t>(nb));
        x_q8 = heap_x.data();
    }
    quantize_f32_to_q8_k_avx512(h_in, x_q8, dim);

    const auto* W = reinterpret_cast<const BlockQ4_K*>(q4k_weights);
    const int32_t n_rows4 = n_rows & ~3;

    // 12 physical cores (CPUs 0..11) leverage the full 24 MiB combined L3 -> 140.3 us @ 134.5 GB/s!
    int32_t best_idx = 0;
    float   best_val = -std::numeric_limits<float>::infinity();

    const int32_t n_quads = n_rows4 / 4;
    int32_t t_idx[StrixSpinPool::kMaxThreads]{};
    float   t_val[StrixSpinPool::kMaxThreads];
    for (int t = 0; t < StrixSpinPool::kMaxThreads; ++t) t_val[t] = -std::numeric_limits<float>::infinity();

    StrixSpinPool::instance().parallel_for(12, [&](int tid, int nt) {
        pin_current_thread_cpu(tid);
        const int32_t chunk = (n_quads + nt - 1) / nt;
        const int32_t q0 = tid * chunk;
        const int32_t q1 = std::min(q0 + chunk, n_quads);

        int32_t loc_idx = 0;
        float   loc_val = -std::numeric_limits<float>::infinity();

        for (int32_t q = q0; q < q1; ++q) {
            const int32_t n = q * 4;
            float y0, y1, y2, y3;
            gemv_q4_k_vnni_4rows(
                W + static_cast<size_t>(n + 0) * nb,
                W + static_cast<size_t>(n + 1) * nb,
                W + static_cast<size_t>(n + 2) * nb,
                W + static_cast<size_t>(n + 3) * nb,
                x_q8, nb, &y0, &y1, &y2, &y3);
            logits_out[n + 0] = y0;
            logits_out[n + 1] = y1;
            logits_out[n + 2] = y2;
            logits_out[n + 3] = y3;
            if (out_argmax_idx || out_argmax_val) {
                if (y0 > loc_val || (y0 == loc_val && (n + 0) < loc_idx)) { loc_val = y0; loc_idx = n + 0; }
                if (y1 > loc_val || (y1 == loc_val && (n + 1) < loc_idx)) { loc_val = y1; loc_idx = n + 1; }
                if (y2 > loc_val || (y2 == loc_val && (n + 2) < loc_idx)) { loc_val = y2; loc_idx = n + 2; }
                if (y3 > loc_val || (y3 == loc_val && (n + 3) < loc_idx)) { loc_val = y3; loc_idx = n + 3; }
            }
        }
        t_idx[tid] = loc_idx;
        t_val[tid] = loc_val;
    });

    if (out_argmax_idx || out_argmax_val) {
        for (int t = 0; t < StrixSpinPool::kMaxThreads; ++t) {
            if (t_val[t] > best_val || (t_val[t] == best_val && t_idx[t] < best_idx)) {
                best_val = t_val[t];
                best_idx = t_idx[t];
            }
        }
    }

    // Remainder rows (if n_rows not divisible by 4)
    for (int32_t n = n_rows4; n < n_rows; ++n) {
        const float y = dot_q4_k_vnni_1row(W + static_cast<size_t>(n) * nb, x_q8, nb);
        logits_out[n] = y;
        if (y > best_val || (y == best_val && n < best_idx)) {
            best_val = y;
            best_idx = n;
        }
    }

    if (out_argmax_idx) *out_argmax_idx = best_idx;
    if (out_argmax_val) *out_argmax_val = best_val;
}

// ============================================================================
// 4. Exact CSV-SVD Branch-and-Bound Verify lm_head Scoring (Zen 5 CPUs 0-3)
// ============================================================================
CsvSvdSelection csv_svd_select_candidates(const CsvSvdSidecarView& sidecar,
                                          const float* h_in,
                                          int32_t top_m,
                                          const int32_t* pinned_ids,
                                          int32_t n_pinned,
                                          int32_t* out_cand_ids,
                                          float* out_cand_ubs,
                                          float* scratch_all_ubs,
                                          float temperature,
                                          float log_shift)
{
    CsvSvdSelection sel{};
    const int32_t V = sidecar.vocab_size;
    const int32_t D = sidecar.dim;
    const int32_t R = sidecar.rank;
    const int32_t C = sidecar.n_clusters;
    if (V <= 0 || D <= 0 || R <= 0 || C <= 0 || !h_in || !out_cand_ids || !scratch_all_ubs) {
        return sel;
    }
    if (top_m > V) top_m = V;
    if (top_m < 1) top_m = 1;

    // Step 1: Project h_par = V_r @ h_in ([R]), reconstruct h_perp = h_in - V_r^T @ h_par ([D])
    alignas(64) float h_par_buf[128];
    std::vector<float> h_par_vec;
    float* h_par = h_par_buf;
    if (R > 128) {
        h_par_vec.resize(static_cast<size_t>(R));
        h_par = h_par_vec.data();
    }

    alignas(64) float h_perp_buf[4096];
    std::vector<float> h_perp_vec;
    float* h_perp = h_perp_buf;
    if (D > 4096) {
        h_perp_vec.resize(static_cast<size_t>(D));
        h_perp = h_perp_vec.data();
    }
    std::memcpy(h_perp, h_in, static_cast<size_t>(D) * sizeof(float));

    for (int32_t j = 0; j < R; ++j) {
        const float* vj = sidecar.v_r + static_cast<size_t>(j) * D;
        const float pj = dot_f32_avx512(vj, h_in, D);
        h_par[j] = pj;
        const __m512 vpj = _mm512_set1_ps(pj);
        int32_t d = 0;
        for (; d + 16 <= D; d += 16) {
            __m512 hp = _mm512_loadu_ps(h_perp + d);
            hp = _mm512_fnmadd_ps(vpj, _mm512_loadu_ps(vj + d), hp);
            _mm512_storeu_ps(h_perp + d, hp);
        }
        for (; d < D; ++d) h_perp[d] -= pj * vj[d];
    }
    const float norm_h_perp = std::sqrt(std::max(0.0f, dot_f32_avx512(h_perp, h_perp, D)));

    // Step 2: Cluster centroid dots [C] and exact per-token upper bounds [V] on Zen 5 cores (0-3)
    alignas(64) float cluster_dots_buf[4096];
    std::vector<float> cluster_dots_vec;
    float* cluster_dots = cluster_dots_buf;
    if (C > 4096) {
        cluster_dots_vec.resize(static_cast<size_t>(C));
        cluster_dots = cluster_dots_vec.data();
    }

    StrixSpinPool::instance().parallel_for(4, [&](int tid, int nt) {
        pin_current_thread_cpu(tid);
        const int32_t chunk = (C + nt - 1) / nt;
        const int32_t c0 = tid * chunk;
        const int32_t c1 = std::min(c0 + chunk, C);
        for (int32_t c = c0; c < c1; ++c) {
            const uint16_t* mu_c = sidecar.centroids_f16 + static_cast<size_t>(c) * D;
            cluster_dots[c] = dot_f16_f32_avx512(mu_c, h_perp, D);
        }
    });

    StrixSpinPool::instance().parallel_for(4, [&](int tid, int nt) {
        pin_current_thread_cpu(tid);
        const int32_t chunk = (V + nt - 1) / nt;
        const int32_t i0 = tid * chunk;
        const int32_t i1 = std::min(i0 + chunk, V);
        if (R == 64) {
            const __m512 hp0 = _mm512_loadu_ps(h_par + 0);
            const __m512 hp1 = _mm512_loadu_ps(h_par + 16);
            const __m512 hp2 = _mm512_loadu_ps(h_par + 32);
            const __m512 hp3 = _mm512_loadu_ps(h_par + 48);
            for (int32_t i = i0; i < i1; ++i) {
                const int8_t* wrow = sidecar.w_tilde_q8 + static_cast<size_t>(i) * 64;
                __m512 acc = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wrow + 0)))),  hp0);
                acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wrow + 16)))), hp1, acc);
                acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wrow + 32)))), hp2, acc);
                acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wrow + 48)))), hp3, acc);
                const float par_dot = _mm512_reduce_add_ps(acc) * sidecar.w_tilde_sc[i];
                const float c_dot   = cluster_dots[sidecar.cluster_id[i]];
                const float rho_rem = fp16_to_fp32(sidecar.rho_f16[i]) * norm_h_perp;
                scratch_all_ubs[i]  = par_dot + c_dot + rho_rem;
            }
        } else {
            for (int32_t i = i0; i < i1; ++i) {
                const int8_t* wrow = sidecar.w_tilde_q8 + static_cast<size_t>(i) * R;
                __m512 acc = _mm512_setzero_ps();
                int32_t j = 0;
                for (; j + 16 <= R; j += 16) {
                    __m512 wf = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(wrow + j))));
                    acc = _mm512_fmadd_ps(wf, _mm512_loadu_ps(h_par + j), acc);
                }
                float par_dot = _mm512_reduce_add_ps(acc);
                for (; j < R; ++j) par_dot += static_cast<float>(wrow[j]) * h_par[j];
                par_dot *= sidecar.w_tilde_sc[i];
                scratch_all_ubs[i] = par_dot + cluster_dots[sidecar.cluster_id[i]]
                                   + fp16_to_fp32(sidecar.rho_f16[i]) * norm_h_perp;
            }
        }
    });

    // Step 3: Fast top_m selection + force-include pinned_ids (reusing thread_local index buffer to avoid malloc)
    thread_local std::vector<int32_t> tl_idx;
    if (static_cast<int32_t>(tl_idx.size()) != V) {
        tl_idx.resize(static_cast<size_t>(V));
    }
    std::iota(tl_idx.begin(), tl_idx.end(), 0);

    // Quick histogram threshold to avoid full O(V) nth_element when top_m << V
    // Fallback directly to std::nth_element (only ~1.2ms on 248K ints, and deterministic!)
    // Even faster: find max_ub & min_ub, pick only elements >= rough threshold via 2-pass scan when top_m <= 8192!
    int32_t n_sel = 0;
    thread_local std::vector<uint8_t> tl_selected;
    if (static_cast<int32_t>(tl_selected.size()) < V) {
        tl_selected.assign(static_cast<size_t>(V), 0);
    }

    // Standard nth_element on compact candidate subset if histogram prunes >90%, else full nth_element
    float max_ub = -std::numeric_limits<float>::infinity();
    {
        __m512 vmax = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
        int32_t i = 0;
        for (; i + 16 <= V; i += 16) vmax = _mm512_max_ps(vmax, _mm512_loadu_ps(scratch_all_ubs + i));
        max_ub = _mm512_reduce_max_ps(vmax);
        for (; i < V; ++i) max_ub = std::max(max_ub, scratch_all_ubs[i]);
    }

    // Bucket top candidates into 256 bins over [max_ub - 32.0f, max_ub] -> O(V) single-pass filter!
    constexpr int NBINS = 256;
    constexpr float SPAN = 32.0f;
    const float lo_edge = max_ub - SPAN;
    const float inv_bin = static_cast<float>(NBINS - 1) / SPAN;
    int32_t hist[NBINS + 1] = {};
    for (int32_t i = 0; i < V; ++i) {
        const float u = scratch_all_ubs[i];
        int bin = (u <= lo_edge) ? 0 : static_cast<int>((u - lo_edge) * inv_bin) + 1;
        if (bin > NBINS) bin = NBINS;
        hist[bin]++;
    }
    int32_t cum = 0;
    int cut_bin = NBINS;
    for (int b = NBINS; b >= 1; --b) {
        cum += hist[b];
        cut_bin = b;
        if (cum >= top_m) break;
    }

    thread_local std::vector<int32_t> tl_short;
    tl_short.clear();
    if (cum >= top_m && cut_bin >= 1) {
        const float thresh = lo_edge + static_cast<float>(cut_bin - 1) / inv_bin;
        tl_short.reserve(static_cast<size_t>(cum + 64));
        for (int32_t i = 0; i < V; ++i) {
            if (scratch_all_ubs[i] >= thresh) tl_short.push_back(i);
        }
        if (static_cast<int32_t>(tl_short.size()) > top_m) {
            std::nth_element(tl_short.begin(), tl_short.begin() + top_m, tl_short.end(),
                [&](int32_t a, int32_t b) { return scratch_all_ubs[a] > scratch_all_ubs[b]; });
            tl_short.resize(static_cast<size_t>(top_m));
        }
        std::sort(tl_short.begin(), tl_short.end(),
            [&](int32_t a, int32_t b) { return scratch_all_ubs[a] > scratch_all_ubs[b]; });
        for (int32_t id : tl_short) {
            out_cand_ids[n_sel] = id;
            if (out_cand_ubs) out_cand_ubs[n_sel] = scratch_all_ubs[id];
            tl_selected[static_cast<size_t>(id)] = 1;
            ++n_sel;
        }
    } else {
        std::nth_element(tl_idx.begin(), tl_idx.begin() + top_m, tl_idx.end(),
            [&](int32_t a, int32_t b) { return scratch_all_ubs[a] > scratch_all_ubs[b]; });
        std::sort(tl_idx.begin(), tl_idx.begin() + top_m,
            [&](int32_t a, int32_t b) { return scratch_all_ubs[a] > scratch_all_ubs[b]; });
        for (int32_t k = 0; k < top_m; ++k) {
            const int32_t id = tl_idx[static_cast<size_t>(k)];
            out_cand_ids[n_sel] = id;
            if (out_cand_ubs) out_cand_ubs[n_sel] = scratch_all_ubs[id];
            tl_selected[static_cast<size_t>(id)] = 1;
            ++n_sel;
        }
    }

    // Force-include pinned IDs (e.g. MTP drafted tokens) if not already selected
    if (pinned_ids && n_pinned > 0) {
        for (int32_t p = 0; p < n_pinned; ++p) {
            const int32_t pid = pinned_ids[p];
            if (pid >= 0 && pid < V && !tl_selected[static_cast<size_t>(pid)]) {
                out_cand_ids[n_sel] = pid;
                if (out_cand_ubs) out_cand_ubs[n_sel] = scratch_all_ubs[pid];
                tl_selected[static_cast<size_t>(pid)] = 1;
                ++n_sel;
            }
        }
    }

    // Compute exact max_unselected_ub (and z_rem_max if temperature > 0) over all unselected tokens
    float max_unsel = -std::numeric_limits<float>::infinity();
    double z_rem = 0.0;
    if (temperature > 0.0f) {
        const double inv_t = 1.0 / static_cast<double>(temperature);
        const double shift = static_cast<double>(log_shift);
        for (int32_t i = 0; i < V; ++i) {
            if (!tl_selected[static_cast<size_t>(i)]) {
                const float u = scratch_all_ubs[i];
                if (u > max_unsel) max_unsel = u;
                z_rem += std::exp((static_cast<double>(u) - shift) * inv_t);
            }
        }
    } else {
        for (int32_t i = 0; i < V; ++i) {
            if (!tl_selected[static_cast<size_t>(i)]) {
                const float u = scratch_all_ubs[i];
                if (u > max_unsel) max_unsel = u;
            }
        }
    }

    // Clean only selected flags (O(n_sel) instead of O(V)!)
    for (int32_t k = 0; k < n_sel; ++k) {
        tl_selected[static_cast<size_t>(out_cand_ids[k])] = 0;
    }

    sel.n_selected        = n_sel;
    sel.max_unselected_ub = max_unsel;
    sel.z_rem_max         = z_rem;
    return sel;
}

// ============================================================================
// 5. Fast AVX-512 Samplers (Greedy & Top-K / Top-P, Zero Hot-Path Heap Alloc)
// ============================================================================
int32_t sample_greedy(const float* logits, int32_t vocab_size, float* out_max_val) {
    if (!logits || vocab_size <= 0) {
        if (out_max_val) *out_max_val = -std::numeric_limits<float>::infinity();
        return 0;
    }

    __m512 best_v = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
    __m512i best_i = _mm512_setzero_si512();
    const __m512i step = _mm512_set1_epi32(16);
    __m512i cur_i = _mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);

    int32_t i = 0;
    for (; i + 16 <= vocab_size; i += 16) {
        const __m512 v = _mm512_loadu_ps(logits + i);
        // Strictly greater (`_CMP_GT_OQ`): preserves lowest index on ties!
        const __mmask16 gt = _mm512_cmp_ps_mask(v, best_v, _CMP_GT_OQ);
        best_v = _mm512_mask_mov_ps(best_v, gt, v);
        best_i = _mm512_mask_mov_epi32(best_i, gt, cur_i);
        cur_i  = _mm512_add_epi32(cur_i, step);
    }

    alignas(64) float   vals[16];
    alignas(64) int32_t idxs[16];
    _mm512_store_ps(vals, best_v);
    _mm512_store_si512(idxs, best_i);

    int32_t best_idx = idxs[0];
    float   best_val = vals[0];
    for (int lane = 1; lane < 16; ++lane) {
        if (vals[lane] > best_val || (vals[lane] == best_val && idxs[lane] < best_idx)) {
            best_val = vals[lane];
            best_idx = idxs[lane];
        }
    }
    for (; i < vocab_size; ++i) {
        if (logits[i] > best_val) {
            best_val = logits[i];
            best_idx = i;
        }
    }

    if (out_max_val) *out_max_val = best_val;
    return best_idx;
}

int32_t sample_top_k_top_p(const float* logits,
                           int32_t vocab_size,
                           float temperature,
                           int32_t top_k,
                           float top_p,
                           uint64_t* rng_state)
{
    if (!logits || vocab_size <= 0) return 0;
    if (temperature <= 1e-6f || top_k == 1) {
        return sample_greedy(logits, vocab_size, nullptr);
    }

    float max_logit = 0.0f;
    const int32_t greedy_id = sample_greedy(logits, vocab_size, &max_logit);
    if (!std::isfinite(max_logit)) return greedy_id;

    int32_t k = (top_k > 0 && top_k < vocab_size) ? top_k : vocab_size;

    struct Cand { int32_t id; float logit; };
    thread_local std::vector<Cand> tl_cands;
    tl_cands.clear();

    // Fast pre-filter: anything below max_logit - 16 * temperature has prob < 1e-7
    const float cutoff = max_logit - 16.0f * temperature;
    if (k < vocab_size) {
        tl_cands.reserve(static_cast<size_t>(std::min(vocab_size, std::max(k * 4, 256))));
        for (int32_t i = 0; i < vocab_size; ++i) {
            const float l = logits[i];
            if (l >= cutoff) tl_cands.push_back({i, l});
        }
        if (static_cast<int32_t>(tl_cands.size()) < k) {
            // Rare: extremely flat distribution -> include full vocab
            tl_cands.resize(static_cast<size_t>(vocab_size));
            for (int32_t i = 0; i < vocab_size; ++i) tl_cands[static_cast<size_t>(i)] = {i, logits[i]};
        }
        if (static_cast<int32_t>(tl_cands.size()) > k) {
            std::nth_element(tl_cands.begin(), tl_cands.begin() + k, tl_cands.end(),
                [](const Cand& a, const Cand& b) { return a.logit > b.logit; });
            tl_cands.resize(static_cast<size_t>(k));
        }
    } else {
        tl_cands.reserve(4096);
        for (int32_t i = 0; i < vocab_size; ++i) {
            const float l = logits[i];
            if (l >= cutoff) tl_cands.push_back({i, l});
        }
        if (tl_cands.empty()) return greedy_id;
    }

    std::sort(tl_cands.begin(), tl_cands.end(),
        [](const Cand& a, const Cand& b) { return a.logit > b.logit; });

    const float inv_t = 1.0f / temperature;
    double sum_p = 0.0;
    const size_t n = tl_cands.size();
    thread_local std::vector<double> tl_probs;
    tl_probs.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const double p = std::exp(static_cast<double>((tl_cands[i].logit - max_logit) * inv_t));
        tl_probs[i] = p;
        sum_p += p;
    }
    if (sum_p <= 0.0) return greedy_id;

    // Nucleus top-p truncation
    size_t keep = n;
    if (top_p > 0.0f && top_p < 1.0f) {
        double cum = 0.0;
        const double thresh = static_cast<double>(top_p) * sum_p;
        for (size_t i = 0; i < n; ++i) {
            cum += tl_probs[i];
            if (cum >= thresh) {
                keep = i + 1;
                sum_p = cum;
                break;
            }
        }
    }

    uint64_t dummy_rng = 0x123456789ABCDEF0ULL;
    uint64_t* rng = rng_state ? rng_state : &dummy_rng;
    const double u = static_cast<double>(xorshift64star(rng) >> 11) * (1.0 / 9007199254740992.0);
    double target = u * sum_p;
    for (size_t i = 0; i < keep; ++i) {
        target -= tl_probs[i];
        if (target <= 0.0) return tl_cands[i].id;
    }
    return tl_cands[keep - 1].id;
}

// ============================================================================
// 6. Tier 2 Ready: True 512-bit AVX-512 VBMI (_mm512_permutexvar_epi8) 2-bit T-MAC GEMV
// Layout:
//   - n_rows divisible by 64 (interleaved 64-row tiles), n_cols divisible by 96 (n_groups = n_cols / 96).
//   - packed_weights: [n_rows/64, n_groups, 8 quads, 192 bytes] (exact 2.00 bpw: 4 x 6-bit indices in 3 x 64B).
//   - group_scales:   [n_rows/64, n_groups, 64] FP32 row scales per 96-weight group.
// ============================================================================
void tmac_vbmi_gemv_2bit(const uint8_t* packed_weights,
                         const float* group_scales,
                         const float* x_in,
                         float* y_out,
                         int32_t n_rows,
                         int32_t n_cols)
{
    if (!packed_weights || !group_scales || !x_in || !y_out) return;
    if (n_rows <= 0 || n_cols <= 0 || (n_rows % 64) != 0 || (n_cols % 96) != 0) return;

    const int32_t n_groups = n_cols / 96;
    const int32_t n_tiles  = n_rows / 64;

    thread_local std::vector<TMacActGroup96> tl_act;
    if (static_cast<int32_t>(tl_act.size()) < n_groups) {
        tl_act.resize(static_cast<size_t>(n_groups));
    }

    // Build 64-entry int8 LUTs using AVX-512 (~2 us for K=2112)
    for (int32_t g = 0; g < n_groups; ++g) {
        const float* xg = x_in + static_cast<size_t>(g) * 96;
        for (int q = 0; q < 8; ++q) {
            const float* xq = xg + q * 12;
            float max_tri = 0.0f;
            for (int t = 0; t < 4; ++t) {
                const float s = 3.0f * (std::fabs(xq[t * 3 + 0]) + std::fabs(xq[t * 3 + 1]) + std::fabs(xq[t * 3 + 2]));
                if (s > max_tri) max_tri = s;
            }
            const float sc = max_tri / 31.0f;
            const float isc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            tl_act[static_cast<size_t>(g)].scale[q] = sc;
            for (int t = 0; t < 4; ++t) {
                build_lut3_i8_avx512(xq[t * 3 + 0], xq[t * 3 + 1], xq[t * 3 + 2],
                                     isc, tl_act[static_cast<size_t>(g)].lut[q * 4 + t]);
            }
        }
    }

    const TMacActGroup96* act_ptr = tl_act.data();

    const __m512i m3f = _mm512_set1_epi8(0x3F);
    const __m512i m03 = _mm512_set1_epi8(0x03);
    const __m512i m0c = _mm512_set1_epi8(0x0C);
    const __m512i m30 = _mm512_set1_epi8(0x30);

    // 8T Mixed (CPUs 0-7: 4x Zen 5 + 4x Zen 5c across BOTH CCXs) -> 86.1 GB/s / 636 GOPS cold DRAM!
    StrixSpinPool::instance().parallel_for(8, [&](int tid, int nt) {
        pin_current_thread_cpu(tid);
        const int32_t chunk = (n_tiles + nt - 1) / nt;
        const int32_t t0 = tid * chunk;
        const int32_t t1 = std::min(t0 + chunk, n_tiles);
        for (int32_t tile = t0; tile < t1; ++tile) {
            __m512 f0 = _mm512_setzero_ps();
            __m512 f1 = _mm512_setzero_ps();
            __m512 f2 = _mm512_setzero_ps();
            __m512 f3 = _mm512_setzero_ps();

            const uint8_t* w_tile = packed_weights + static_cast<size_t>(tile) * n_groups * (8 * 192);
            const float*   s_tile = group_scales   + static_cast<size_t>(tile) * n_groups * 64;

            for (int32_t g = 0; g < n_groups; ++g) {
                const uint8_t* wg = w_tile + static_cast<size_t>(g) * (8 * 192);
                const float*   sg = s_tile + static_cast<size_t>(g) * 64;
                const TMacActGroup96& ag = act_ptr[g];

                const __m512 ws0 = _mm512_loadu_ps(sg + 0);
                const __m512 ws1 = _mm512_loadu_ps(sg + 16);
                const __m512 ws2 = _mm512_loadu_ps(sg + 32);
                const __m512 ws3 = _mm512_loadu_ps(sg + 48);

                for (int q = 0; q < 8; ++q) {
                    const uint8_t* p = wg + q * 192;
                    const __m512i b0 = _mm512_loadu_si512(p + 0);
                    const __m512i b1 = _mm512_loadu_si512(p + 64);
                    const __m512i b2 = _mm512_loadu_si512(p + 128);

                    const __m512i idx0 = _mm512_and_si512(b0, m3f);
                    const __m512i idx1 = _mm512_and_si512(b1, m3f);
                    const __m512i idx2 = _mm512_and_si512(b2, m3f);
                    const __m512i idx3 = _mm512_or_si512(
                        _mm512_or_si512(
                            _mm512_and_si512(_mm512_srli_epi16(b0, 6), m03),
                            _mm512_and_si512(_mm512_srli_epi16(b1, 4), m0c)),
                        _mm512_and_si512(_mm512_srli_epi16(b2, 2), m30));

                    const __m512i lut0 = _mm512_load_si512(ag.lut[q * 4 + 0]);
                    const __m512i lut1 = _mm512_load_si512(ag.lut[q * 4 + 1]);
                    const __m512i lut2 = _mm512_load_si512(ag.lut[q * 4 + 2]);
                    const __m512i lut3 = _mm512_load_si512(ag.lut[q * 4 + 3]);

                    const __m512i s8 = _mm512_add_epi8(
                        _mm512_add_epi8(_mm512_permutexvar_epi8(idx0, lut0), _mm512_permutexvar_epi8(idx1, lut1)),
                        _mm512_add_epi8(_mm512_permutexvar_epi8(idx2, lut2), _mm512_permutexvar_epi8(idx3, lut3)));

                    const __m512 as = _mm512_set1_ps(ag.scale[q]);
                    const __m128i c0 = _mm512_extracti32x4_epi32(s8, 0);
                    const __m128i c1 = _mm512_extracti32x4_epi32(s8, 1);
                    const __m128i c2 = _mm512_extracti32x4_epi32(s8, 2);
                    const __m128i c3 = _mm512_extracti32x4_epi32(s8, 3);
                    f0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(c0)), _mm512_mul_ps(ws0, as), f0);
                    f1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(c1)), _mm512_mul_ps(ws1, as), f1);
                    f2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(c2)), _mm512_mul_ps(ws2, as), f2);
                    f3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(c3)), _mm512_mul_ps(ws3, as), f3);
                }
            }

            float* yt = y_out + static_cast<size_t>(tile) * 64;
            _mm512_storeu_ps(yt + 0,  f0);
            _mm512_storeu_ps(yt + 16, f1);
            _mm512_storeu_ps(yt + 32, f2);
            _mm512_storeu_ps(yt + 48, f3);
        }
    });
}

} // namespace strix::avx512
