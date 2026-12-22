#pragma once
// Functional model of the fixed 16x64-byte tile configuration in amx_ops.hpp.
// No prediction of instruction latency, memory traffic or hardware throughput.
// BF16 follows the even/odd FP32 reductions of TDPBF16PS on finite,
// normal-range inference data. Host floating-point underflow can differ.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>
#if defined(__ARM_FEATURE_DOTPROD) && !defined(MTD_TILE_SCALAR)
#include <arm_neon.h>
#define MTD_TILE_NEON
#endif

namespace mtd_cpu::tiles {
inline float expand(const uint8_t *src) {
    uint16_t x;
    std::memcpy(&x, src, 2);
    uint32_t bits = uint32_t(x) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

template <bool bf>
inline void simulate(const uint8_t *a, const uint8_t *b, int count, void *dst, size_t stride) {
    using T = std::conditional_t<bf, float, int32_t>;
    auto *out = static_cast<uint8_t *>(dst);
#ifdef MTD_TILE_NEON
    // Equivalent independent four-channel reductions. Each lane is one C cell.
    for (int col = 0; col < 32; col += 4) {
        const int boff = (col / 16) * 1024 + (col % 16) * 4;
        if constexpr (!bf) {
            for (int row = 0; row < 32; row += 8) {
                int32x4_t acc[8]{};
                for (int p = 0; p < count; ++p) {
                    for (int i = 0; i < 16; ++i) {
                        const int8x16_t wt = vreinterpretq_s8_u8(vld1q_u8(b + p * 2048 + boff + i * 64));
                        for (int r = 0; r < 8; ++r) {
                            uint32_t block;
                            std::memcpy(&block, a + p * 2048 + (row + r) * 64 + i * 4, 4);
                            acc[r] = vdotq_s32(acc[r], wt, vreinterpretq_s8_u32(vdupq_n_u32(block)));
                        }
                    }
                }
                for (int r = 0; r < 8; ++r)
                    std::memcpy(out + (row + r) * stride + col * 4, &acc[r], 16);
            }
        } else {
            for (int row = 0; row < 32; row += 4) {
                float32x4_t acc[4]{};
                for (int p = 0; p < count; ++p) {
                    float32x4_t even[4]{}, odd[4]{};
                    for (int i = 0; i < 16; ++i) {
                        auto pair = vreinterpretq_u32_u8(vld1q_u8(b + p * 2048 + boff + i * 64));
                        auto lo = vreinterpretq_f32_u32(vshlq_n_u32(pair, 16));
                        auto hi = vreinterpretq_f32_u32(vandq_u32(pair, vdupq_n_u32(0xffff0000u)));
                        for (int r = 0; r < 4; ++r) {
                            auto *x = a + p * 2048 + (row + r) * 64 + i * 4;
                            even[r] = vfmaq_n_f32(even[r], lo, expand(x));
                            odd[r] = vfmaq_n_f32(odd[r], hi, expand(x + 2));
                        }
                    }
                    for (int r = 0; r < 4; ++r)
                        acc[r] = vaddq_f32(acc[r], vaddq_f32(even[r], odd[r]));
                }
                for (int r = 0; r < 4; ++r)
                    std::memcpy(out + (row + r) * stride + col * 4, &acc[r], 16);
            }
        }
    }
#else
    for (int r = 0; r < 32; ++r) {
        for (int c = 0; c < 32; ++c) {
            T acc = 0;
            for (int p = 0; p < count; ++p) {
                float even = 0.f, odd = 0.f;
                for (int i = 0; i < 16; ++i) {
                    auto *x = a + 2048 * p + r * 64 + i * 4;
                    auto *w = b + 2048 * p + (c / 16) * 1024 + i * 64 + (c % 16) * 4;
                    if constexpr (bf) {
                        even = std::fma(expand(x), expand(w), even);
                        odd = std::fma(expand(x + 2), expand(w + 2), odd);
                    } else {
                        for (int j = 0; j < 4; ++j)
                            acc += int8_t(x[j]) * int8_t(w[j]);
                    }
                }
                if constexpr (bf)
                    acc += even + odd;
            }
            std::memcpy(out + r * stride + c * 4, &acc, 4);
        }
    }
#endif
}
} // namespace mtd_cpu::tiles
