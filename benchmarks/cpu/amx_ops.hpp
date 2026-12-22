#pragma once
// Separate build modes. Never turn on emulation as a runtime fallback.
#if defined(MTD_AMX_SIMULATE) ||                                                                             \
    (defined(__linux__) && defined(__AMX_TILE__) && defined(__AMX_INT8__) && defined(__AMX_BF16__))
#define MTD_AMX_AVAILABLE 1
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#ifdef MTD_AMX_SIMULATE
#include "amx_sim.hpp"
#else
#include <cpuid.h>
#include <immintrin.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace mtd_cpu::tiles {
#ifdef MTD_AMX_SIMULATE
inline constexpr const char *engine = "simulation";
inline bool request_permission() { return true; }
#else
inline constexpr const char *engine = "hardware";
inline bool request_permission() {
    unsigned a, b, c, d;
    constexpr unsigned extensions = (1u << 22) | (1u << 24) | (1u << 25);
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d) || (d & extensions) != extensions)
        return false;
    // Linux XSTATE. TILECFG (17) and TILEDATA (18) are a single facility.
    constexpr unsigned get_supp = 0x1021, get_perm = 0x1022, req_perm = 0x1023;
    constexpr unsigned long mask = 3ul << 17;
    unsigned long bits = 0;
    if (syscall(SYS_arch_prctl, get_supp, &bits) || (bits & mask) != mask)
        return false;
    if (syscall(SYS_arch_prctl, req_perm, 18UL))
        return false;
    return !syscall(SYS_arch_prctl, get_perm, &bits) && (bits & mask) == mask;
}
#endif

// All eight registers are 16 rows of 64 bytes. Outputs in tmm4..7 remain
// live across the full K reduction (one group for grouped INT8).
struct alignas(64) Config {
    uint8_t palette = 1;
    uint8_t start_row = 0;
    uint8_t reserved[14]{};
    uint16_t colsb[16]{64, 64, 64, 64, 64, 64, 64, 64};
    uint8_t rows[16]{16, 16, 16, 16, 16, 16, 16, 16};
};
static_assert(sizeof(Config) == 64 && offsetof(Config, colsb) == 16 && offsetof(Config, rows) == 48);

class Session {
  public:
    Session() {
#ifndef MTD_AMX_SIMULATE
        static constexpr Config cfg{};
        _tile_loadconfig(&cfg);
#endif
    }
    Session(const Session &) = delete;
    Session &operator=(const Session &) = delete;
    ~Session() {
#ifndef MTD_AMX_SIMULATE
        _tile_release();
#endif
    }

    // One output tile group (32 rows, 32 channels). Both inputs are arrays
    // of 2048-byte panels. Each row of B consists of interleaved quartets of
    // signed bytes or pairs of BF16 values from sixteen output channels.
    template <bool bf>
    inline void multiply(const uint8_t *a, const uint8_t *b, int panels, void *dst, size_t stride) const {
#ifdef MTD_AMX_SIMULATE
        simulate<bf>(a, b, panels, dst, stride);
#else
        _tile_zero(4);
        _tile_zero(5);
        _tile_zero(6);
        _tile_zero(7);
        for (int p = 0; p < panels; ++p) {
            _tile_loadd(0, a, 64);
            _tile_loadd(2, b, 64);
            _tile_loadd(1, a + 1024, 64);
            _tile_loadd(3, b + 1024, 64);
            if constexpr (bf) {
                _tile_dpbf16ps(4, 0, 2);
                _tile_dpbf16ps(5, 0, 3);
                _tile_dpbf16ps(6, 1, 2);
                _tile_dpbf16ps(7, 1, 3);
            } else {
                _tile_dpbssd(4, 0, 2);
                _tile_dpbssd(5, 0, 3);
                _tile_dpbssd(6, 1, 2);
                _tile_dpbssd(7, 1, 3);
            }
            a += 2048;
            b += 2048;
        }
        auto *out = static_cast<uint8_t *>(dst);
        _tile_stored(4, out, stride);
        _tile_stored(5, out + 64, stride);
        _tile_stored(6, out + 16 * stride, stride);
        _tile_stored(7, out + 16 * stride + 64, stride);
#endif
    }
};

// RNE conversion, flushing FP32 subnormals as VCVTNEPS2BF16 does.
// MOSS inference here assumes finite inputs.
inline uint16_t bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7f800000u) == 0)
        return uint16_t((u >> 16) & 0x8000);
    return uint16_t((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}
inline void convert_bf16(const float *src, uint8_t *dst, int size) {
    int i = 0;
#if !defined(MTD_AMX_SIMULATE) && defined(__AVX512BF16__)
    for (; i + 32 <= size; i += 32) {
        const auto v = _mm512_cvtne2ps_pbh(_mm512_loadu_ps(src + i + 16), _mm512_loadu_ps(src + i));
        _mm512_storeu_si512(dst + 2 * i, (__m512i)v);
    }
#endif
    for (; i < size; ++i) {
        const uint16_t x = bf16(src[i]);
        std::memcpy(dst + 2 * i, &x, 2);
    }
}
inline float absmax(const float *src, int size) {
    float value = 0;
    int i = 0;
#if !defined(MTD_AMX_SIMULATE) && defined(__AVX512F__)
    __m512 v = _mm512_setzero_ps();
    for (; i + 16 <= size; i += 16)
        v = _mm512_max_ps(v, _mm512_abs_ps(_mm512_loadu_ps(src + i)));
    value = _mm512_reduce_max_ps(v);
#endif
    for (; i < size; ++i)
        value = std::max(value, std::abs(src[i]));
    return value;
}
inline void convert_s8(const float *src, uint8_t *dst, int size, float inverse) {
    int i = 0;
#if !defined(MTD_AMX_SIMULATE) && defined(__AVX512F__)
    auto s = _mm512_set1_ps(inverse);
    for (; i + 16 <= size; i += 16) {
        auto v = _mm512_mul_ps(s, _mm512_loadu_ps(src + i));
        auto q = _mm512_cvt_roundps_epi32(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm_storeu_si128((__m128i *)(dst + i), _mm512_cvtsepi32_epi8(q));
    }
#endif
    for (; i < size; ++i)
        dst[i] = static_cast<uint8_t>(static_cast<int>(std::nearbyint(src[i] * inverse)));
}
} // namespace mtd_cpu::tiles
#endif
