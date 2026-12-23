#pragma once

#include "ggml.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <atomic>
#include <vector>

#if defined(__AVX512F__) || (defined(__AVX2__) && defined(__F16C__) && defined(__FMA__))
#include <immintrin.h>
#elif defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

extern "C" double ggml_vec_soft_max_f32(int n, float *y, const float *x, float m);

// This path only accepts one new token per active slot. It uses the current
// position to bound each slot independently, so a previous occupant's cache
// entries are never read. Prefill and Q8 KV continue to use ggml.
namespace moss_cpu::gqa {
using Counter = std::atomic<uint64_t>;
constexpr int dim = 128;
using Half = ggml_fp16_t;
using T = ggml_tensor;
#if defined(__AVX512F__)
using F = __m512;
inline F load(const float *x) {
    return _mm512_loadu_ps(x);
}
inline F unpack(const Half *x) {
    return _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(x)));
}
inline void store(float *p, F x) {
    _mm512_storeu_ps(p, x);
}
inline F splat(float x) {
    return _mm512_set1_ps(x);
}
inline F mac(F x, F y, F z) {
    return _mm512_fmadd_ps(x, y, z);
}
inline float sum(F x) {
    return _mm512_reduce_add_ps(x);
}
#elif defined(__AVX2__) && defined(__F16C__) && defined(__FMA__)
using F = __m256;
inline F load(const float *x) {
    return _mm256_loadu_ps(x);
}
inline F unpack(const Half *x) {
    return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(x)));
}
inline void store(float *p, F x) {
    _mm256_storeu_ps(p, x);
}
inline F splat(float x) {
    return _mm256_set1_ps(x);
}
inline F mac(F x, F y, F z) {
    return _mm256_fmadd_ps(x, y, z);
}
inline float sum(F x) {
    auto p = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    p = _mm_add_ps(p, _mm_movehl_ps(p, p));
    return _mm_cvtss_f32(_mm_add_ss(p, _mm_shuffle_ps(p, p, 1)));
}
#elif defined(__aarch64__) && defined(__ARM_NEON)
using F = float32x4_t;
inline F load(const float *x) {
    return vld1q_f32(x);
}
inline F unpack(const Half *x) {
    return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(x)));
}
inline void store(float *p, F x) {
    vst1q_f32(p, x);
}
inline F splat(float x) {
    return vdupq_n_f32(x);
}
inline F mac(F x, F y, F z) {
    return vfmaq_f32(z, x, y);
}
inline float sum(F x) {
    return vaddvq_f32(x);
}
#else
using F = float;
inline F load(const float *x) {
    return *x;
}
inline F unpack(const Half *x) {
    return ggml_fp16_to_fp32(*x);
}
inline void store(float *p, F x) {
    *p = x;
}
inline F splat(float x) {
    return x;
}
inline F mac(F x, F y, F z) {
    return std::fma(x, y, z);
}
inline float sum(F x) {
    return x;
}
#endif
constexpr int width = sizeof(F) / sizeof(float);
static_assert(dim % (4 * width) == 0);

// Two Qwen3 query heads share a single K/V head. Compute both dots while
// the key vector is in registers and do the same with the weighted values.
inline void dot_sums(const float *q, const Half *key, F &a, F &b) {
    F u[4]{}, v[4]{};
    for (int d = 0; d < dim; d += 4 * width) {
        for (int j = 0; j < 4; ++j) {
            int i = d + j * width;
            F x = unpack(key + i);
            u[j] = mac(x, load(q + i), u[j]);
            v[j] = mac(x, load(q + dim + i), v[j]);
        }
    }
    a = (u[0] + u[1]) + (u[2] + u[3]);
    b = (v[0] + v[1]) + (v[2] + v[3]);
}

inline void logits(const float *q, const Half *k, size_t step, int n, float *s0, float *s1) {
    const float scale = 1.0f / std::sqrt(float(dim));
    for (int t = 0; t < n; ++t) {
        F a, b;
        dot_sums(q, k + t * step, a, b);
        s0[t] = scale * sum(a);
        s1[t] = scale * sum(b);
    }
}

#if defined(__AVX512F__) && defined(__AVX512DQ__)
// Reduce both query heads across eight time steps. Each shuffle halves the
// remaining lanes per dot product (16, 8, 4, 2, 1), in the same addition
// order as sum(). No partial sums are extracted to scalar registers.
inline F fold_one(const float *q, const Half *k) {
    F a, b;
    dot_sums(q, k, a, b);
    return _mm512_shuffle_f32x4(a, b, 0x44) + _mm512_shuffle_f32x4(a, b, 0xee);
}
inline F fold_two(const float *q, const Half *k, size_t step) {
    F a = fold_one(q, k), b = fold_one(q, k + step);
    return _mm512_shuffle_f32x4(a, b, 0x88) + _mm512_shuffle_f32x4(a, b, 0xdd);
}
inline F fold_four(const float *q, const Half *k, size_t step) {
    F a = fold_two(q, k, step), b = fold_two(q, k + 2 * step, step);
    return _mm512_shuffle_ps(a, b, 0x44) + _mm512_shuffle_ps(a, b, 0xee);
}
// Each half tracks one query head's maximum while scores are in registers.
// Accumulate over all complete groups of eight, even across tile boundaries.
// The query is a separate tensor. Its two score ranges occupy disjoint
// sections of per-thread scratch. Keep the query in registers across keys.
inline F logits8(const float *GGML_RESTRICT q, const Half *k, size_t step, int n,
                 float *GGML_RESTRICT s0, float *GGML_RESTRICT s1, F peaks) {
    const auto order = _mm512_setr_epi32(0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15);
    const F scale = splat(1.0f / std::sqrt(float(dim)));
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        F a = fold_four(q, k + i * step, step);
        F b = fold_four(q, k + (i + 4) * step, step);
        F sums = _mm512_shuffle_ps(a, b, 0x88) + _mm512_shuffle_ps(a, b, 0xdd);
        // The low half has even time steps for both heads, the high half odd.
        F scores = _mm512_permutexvar_ps(order, sums) * scale;
        peaks = _mm512_max_ps(peaks, scores);
        _mm256_storeu_ps(s0 + i, _mm512_castps512_ps256(scores));
        _mm256_storeu_ps(s1 + i, _mm512_extractf32x8_ps(scores, 1));
    }
    if (i < n)
        logits(q, k + i * step, step, n - i, s0 + i, s1 + i);
    return peaks;
}

inline void softmax(float *scores, int n, float *inv, F peaks) {
    float largest[2] = {_mm512_mask_reduce_max_ps(0x00ff, peaks),
                        _mm512_mask_reduce_max_ps(0xff00, peaks)};
    for (int h = 0; h < 2; ++h) {
        auto *s = scores + h * n;
        for (int i = n - n % 8; i < n; ++i)
            largest[h] = std::max(largest[h], s[i]);
        inv[h] = 1.0f / float(ggml_vec_soft_max_f32(n, s, s, largest[h]));
    }
}

// AVX-512 has enough registers for the two complete 128-wide accumulators.
// Visit values in chronological order, then normalize as we store the result.
inline void weighted_values(const Half *v, size_t step, int n, const float *s0, const float *s1,
                            const float *inv, float *out, bool resume = false) {
    F a[dim / width]{}, b[dim / width]{};
    if (resume)
        for (int j = 0; j < dim / width; ++j) {
            a[j] = load(out + j * width);
            b[j] = load(out + dim + j * width);
        }
    for (int i = 0; i < n; ++i) {
        F p = splat(s0[i]), q = splat(s1[i]);
        for (int j = 0; j < dim / width; ++j) {
            F val = unpack(v + i * step + j * width);
            a[j] = mac(val, p, a[j]);
            b[j] = mac(val, q, b[j]);
        }
    }
    for (int j = 0; j < dim / width; ++j) {
        store(out + j * width, inv ? a[j] * splat(inv[0]) : a[j]);
        store(out + dim + j * width, inv ? b[j] * splat(inv[1]) : b[j]);
    }
}
#endif

// Accumulate four consecutive values together. This keeps two FP32
// accumulators per vector instead of repeatedly rounding through FP16.
template <int block>
inline void reduce(const Half *v, size_t step, const float *s0, const float *s1, float *out) {
    F p[block], q[block];
    for (int j = 0; j < block; ++j) {
        p[j] = splat(s0[j]);
        q[j] = splat(s1[j]);
    }
    for (int d = 0; d < dim; d += width) {
        F a = load(out + d);
        F b = load(out + dim + d);
        for (int j = 0; j < block; ++j) {
            F val = unpack(v + j * step + d);
            a = mac(val, p[j], a);
            b = mac(val, q[j], b);
        }
        store(out + d, a);
        store(out + dim + d, b);
    }
}

inline void softmax(float *scores, int n, float *inv) {
    for (int h = 0; h < 2; ++h) {
        auto *s = scores + h * n;
        float largest;
#if defined(__AVX512F__)
        int i = 0;
        __m512 maxima = _mm512_set1_ps(s[0]);
        for (; i + 16 <= n; i += 16)
            maxima = _mm512_max_ps(maxima, _mm512_loadu_ps(s + i));
        largest = _mm512_reduce_max_ps(maxima);
        for (; i < n; ++i)
            largest = std::max(largest, s[i]);
#else
        largest = *std::max_element(s, s + n);
#endif
        inv[h] = 1.0f / float(ggml_vec_soft_max_f32(n, s, s, largest));
    }
}

inline void pair(const float *q, const Half *k, const Half *v, size_t step, int n, float *out,
                 float *scores) {
    float *s0 = scores, *s1 = scores + n;
    float inv[2];
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    F peaks = logits8(q, k, step, n, s0, s1, splat(-INFINITY));
    softmax(scores, n, inv, peaks);
    weighted_values(v, step, n, s0, s1, inv, out);
#else
    logits(q, k, step, n, s0, s1);
    softmax(scores, n, inv);
    std::fill(out, out + 2 * dim, 0.0f);
    int t = 0;
    for (; t + 4 <= n; t += 4)
        reduce<4>(v + t * step, step, s0 + t, s1 + t, out);
    for (; t < n; ++t)
        reduce<1>(v + t * step, step, s0 + t, s1 + t, out);
    for (int h = 0; h < 2; ++h)
        for (int d = 0; d < dim; ++d)
            out[h * dim + d] *= inv[h];
#endif
}

inline void run(T *dst, int ith, int nth, void *user) {
    const auto *q = dst->src[0], *k = dst->src[1], *v = dst->src[2];
    const auto *pos = static_cast<const int32_t *>(dst->src[3]->data);
    // Two score rows per worker, recycled across layers and decode steps.
    thread_local std::vector<float> scores;
    scores.resize(2 * k->ne[1]);
    const int heads = int(k->ne[2]);
    if (ith == 0)
        static_cast<Counter *>(user)->fetch_add(heads * k->ne[3], std::memory_order_relaxed);
    for (int id = ith; id < heads * k->ne[3]; id += nth) {
        int slot = id / heads, head = id % heads;
        GGML_ASSERT(pos[slot] >= 0 && pos[slot] < k->ne[1]);
        const float *queries = static_cast<const float *>(q->data) + id * (2 * dim);
        const size_t offset = (slot * k->nb[3] + head * k->nb[2]) / sizeof(Half);
        auto *keys = static_cast<const Half *>(k->data) + offset;
        auto *values = static_cast<const Half *>(v->data) + offset;
        auto *out = static_cast<float *>(dst->data) + id * (2 * dim);
        pair(queries, keys, values, k->nb[1] / sizeof(Half), pos[slot] + 1, out, scores.data());
    }
}

inline T *attention(ggml_context *ctx, T *q, T *k, T *v, T *pos, Counter *pairs) {
    GGML_ASSERT(pairs != nullptr);
    GGML_ASSERT(q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16);
    GGML_ASSERT(q->ne[0] == dim && k->ne[0] == dim && q->ne[1] == 1 && q->ne[2] == 2 * k->ne[2]);
    GGML_ASSERT(q->ne[3] == k->ne[3] && ggml_is_contiguous(q) && ggml_are_same_shape(k, v));
    GGML_ASSERT(ggml_are_same_stride(k, v) && k->nb[0] == sizeof(Half));
    GGML_ASSERT(k->nb[1] % sizeof(Half) == 0 && k->nb[2] % sizeof(Half) == 0 && k->nb[3] % sizeof(Half) == 0);
    GGML_ASSERT(pos->type == GGML_TYPE_I32 && ggml_is_contiguous(pos) && pos->ne[0] == k->ne[3]);
    T *inputs[] = {q, k, v, pos};
    return ggml_custom_4d(ctx, GGML_TYPE_F32, dim, q->ne[2], 1, q->ne[3], inputs, 4, run, GGML_N_TASKS_MAX,
                          pairs);
}
} // namespace moss_cpu::gqa
