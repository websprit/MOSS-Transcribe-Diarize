#pragma once

#include "ggml.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>
#if (defined(__AVX2__) && defined(__FMA__)) || defined(__ARM_FEATURE_DOTPROD)
#define MTD_INT8_AVAILABLE
#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_FEATURE_DOTPROD)
#include <arm_neon.h>
#endif

namespace mtd_cpu {
// Requantize each Q8_0 row in groups of 128. Store weights as q + 64 in
// [1,127], activations as signed bytes in [-127,127]. For AVX2 the largest
// pair sum in maddubs is 2 * 127 * 127 = 32258, so no int16 saturation.
// The same arithmetic is used for VNNI and ARM dot-product comparisons.
// All accumulators are int32. Convert and scale each group separately.
class Int8Projection {
#if defined(__AVX512VNNI__)
    using IV = __m512i;
    using FV = __m512;
    static inline IV wi(const void* p) { return _mm512_loadu_si512(p); }
    static inline IV bc(int x) { return _mm512_set1_epi32(x); }
    static inline IV dot(IV a, IV b, IV c) { return _mm512_dpbusd_epi32(c, a, b); }
    static inline FV load(const float* p) { return _mm512_loadu_ps(p); }
    static inline void write(float* p, IV acc, FV s, float a) {
        _mm512_storeu_ps(
            p, _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), _mm512_mul_ps(s, _mm512_set1_ps(a)), load(p)));
    }
    static constexpr int MR = 8;
#elif defined(__AVX2__)
    using IV = __m256i;
    using FV = __m256;
    static inline IV wi(const void* p) { return _mm256_loadu_si256(static_cast<const IV*>(p)); }
    static inline IV bc(int x) { return _mm256_set1_epi32(x); }
    static inline IV dot(IV a, IV b, IV c) {
        auto pair = _mm256_maddubs_epi16(a, b);
        return _mm256_add_epi32(c, _mm256_madd_epi16(pair, _mm256_set1_epi16(1)));
    }
    static inline FV load(const float* p) { return _mm256_loadu_ps(p); }
    static inline void write(float* p, IV acc, FV s, float a) {
        _mm256_storeu_ps(
            p, _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc), _mm256_mul_ps(s, _mm256_set1_ps(a)), load(p)));
    }
    static constexpr int MR = 3;
#else
    using IV = int32x4_t;
    using FV = float32x4_t;
    static inline IV wi(const void* p) {
        return vreinterpretq_s32_u8(vld1q_u8(static_cast<const uint8_t*>(p)));
    }
    static inline IV bc(int x) { return vdupq_n_s32(x); }
    static inline IV dot(IV a, IV b, IV c) {
        return vdotq_s32(c, vreinterpretq_s8_s32(a), vreinterpretq_s8_s32(b));
    }
    static inline FV load(const float* p) { return vld1q_f32(p); }
    static inline void write(float* p, IV acc, FV s, float a) {
        vst1q_f32(p, vfmaq_f32(load(p), vcvtq_f32_s32(acc), vmulq_n_f32(s, a)));
    }
    static constexpr int MR = 8;
#endif
    static constexpr int V = sizeof(IV) / 4;
    static constexpr int NR = 2 * V;
    static constexpr int BR = (MR == 3 ? 24 : 32), group = 128, offset = 64;
    static_assert(BR % MR == 0 && group % 4 == 0);
    const int k, n, groups;
    std::vector<uint8_t> packed;
    std::vector<float> scales;
    static float maxabs(const float* p) {
        float m = 0;
        for (int i = 0; i < group; ++i)
            m = std::max(m, std::abs(p[i]));
        return m;
    }
    struct ARow {
        int32_t correction;
        float scale;
        int8_t bytes[group];
    };
    static void quantize(const float* p, ARow& a) {
        a.scale = maxabs(p) / 127.f;
        float mul = a.scale > 0 ? 1.f / a.scale : 0.f;
        if (!std::isfinite(mul))
            mul = 0;
        int sum = 0;
        for (int i = 0; i < group; ++i) {
            int q = int(std::nearbyint(std::max(-127.f, std::min(127.f, p[i] * mul))));
            a.bytes[i] = int8_t(q);
            sum += q;
        }
        a.correction = -offset * sum; // Remove the weight bias once per dot product.
    }
    static inline void compute_tile(const uint8_t* wt, const ARow* rows, const float* scale, float* out) {
        IV lo[MR], hi[MR];
        for (int r = 0; r < MR; ++r) {
            lo[r] = hi[r] = bc(rows[r].correction);
        }
        for (int i = 0; i < group; i += 4) {
            auto u = wi(wt + i * NR), v = wi(wt + i * NR + 4 * V);
            for (int r = 0; r < MR; ++r) {
                int32_t a;
                std::memcpy(&a, rows[r].bytes + i, 4);
                auto b = bc(a);
                lo[r] = dot(u, b, lo[r]);
                hi[r] = dot(v, b, hi[r]);
            }
        }
        auto l = load(scale), h = load(scale + V);
        for (int r = 0; r < MR; ++r) {
            write(out + r * NR, lo[r], l, rows[r].scale);
            write(out + r * NR + V, hi[r], h, rows[r].scale);
        }
    }
    static void run(ggml_tensor* dst, int ith, int nth, void* user) {
        auto impl = static_cast<const Int8Projection*>(user);
        impl->apply(static_cast<const float*>(dst->src[0]->data), static_cast<float*>(dst->data),
                    int(dst->ne[1]), ith, nth);
    }

  public:
    explicit Int8Projection(const ggml_tensor* w) : k(w->ne[0]), n(w->ne[1]), groups(k / group) {
        const auto* traits = ggml_get_type_traits(w->type);
        if (w->type != GGML_TYPE_Q8_0 || !traits->to_float || !ggml_is_matrix(w) || k % group || n % NR ||
            !ggml_is_contiguous(w) || w->extra)
            throw std::runtime_error("unsupported weight");
        // [output tile][input quartet][output channel in tile][4 bytes]
        packed.resize(size_t(k) * n);
        scales.resize(size_t(groups) * n);
        std::vector<float> row(k);
        for (int j = 0; j < n; ++j) {
            traits->to_float(static_cast<const uint8_t*>(w->data) + j * w->nb[1], row.data(), k);
            for (int g = 0; g < groups; ++g) {
                const float* p = row.data() + g * group;
                float s = maxabs(p) / (offset - 1);
                scales[g * n + j] = s;
                float mul = s > 0 ? 1.f / s : 0.f;
                uint8_t* dest = packed.data() + size_t(j / NR) * NR * k + g * group * NR + j % NR * 4;
                for (int i = 0; i < group; ++i) {
                    int q = int(std::nearbyint(std::max(-63.f, std::min(63.f, p[i] * mul)))) + offset;
                    dest[i / 4 * NR * 4 + i % 4] = uint8_t(q);
                }
            }
        }
    }
    void apply(const float* src, float* dst, int m, int ith, int nth) const {
        // Partition whole rows across ggml tasks. Each tile reuses quantized
        // inputs across all output channels and writes only the valid rows.
        std::vector<ARow> rows(BR * groups);
        for (int t = ith * BR; t < m; t += nth * BR) {
            const int count = std::min(m - t, BR);
            for (int g = 0; g < groups; ++g) {
                for (int r = 0; r < count; ++r)
                    quantize(src + size_t(t + r) * k + g * group, rows[g * BR + r]);
            }
            const int padded = (count + MR - 1) / MR * MR;
            for (int j = 0; j < n; j += NR) {
                alignas(64) float tmp[NR * BR]{};
                const auto* wt = packed.data() + size_t(j) * k;
                for (int g = 0; g < groups; ++g) {
                    for (int r = 0; r < padded; r += MR) {
                        compute_tile(wt + g * group * NR, &rows[g * BR + r], &scales[g * n + j],
                                     tmp + r * NR);
                    }
                }
                for (int r = 0; r < count; ++r)
                    std::memcpy(dst + size_t(t + r) * n + j, tmp + r * NR, NR * sizeof(float));
            }
        }
    }
    ggml_tensor* project(ggml_context* ctx, ggml_tensor* x) {
        if (!ggml_is_contiguous(x) || !ggml_is_matrix(x) || x->ne[0] != k || x->type != GGML_TYPE_F32)
            throw std::runtime_error("incompatible projection input");
        return ggml_custom_4d(ctx, GGML_TYPE_F32, n, x->ne[1], 1, 1, &x, 1, run, GGML_N_TASKS_MAX, this);
    }
};
} // namespace mtd_cpu
#endif // MTD_INT8_AVAILABLE
