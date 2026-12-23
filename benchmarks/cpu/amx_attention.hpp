#pragma once
#include "amx_ops.hpp"
#ifdef MTD_AMX_AVAILABLE
#include "amx_softmax.hpp"
#include "ggml.h"
#include <atomic>
#include <limits>
#include <vector>

namespace mtd_cpu::tiles {
// Whisper self-attention and causal Qwen3 prompt attention. QK^T and
// probability x V use BF16 inputs, with FP32 scores and accumulation.
// Each thread packs one KV head for all its queries, 32 score rows at a time.
class Attention {
    std::atomic<uint64_t> heads{0};
    std::atomic<uint64_t> rows{0};

    static const uint8_t *row(const ggml_tensor *t, int time, int h, int b) {
        return static_cast<const uint8_t *>(t->data) + t->nb[1] * time + t->nb[2] * h + t->nb[3] * b;
    }

#if !defined(MTD_AMX_SIMULATE) && defined(__AVX512BF16__) && defined(__AVX512BW__)
    // Convert 32 consecutive channels. A pair of BF16 values forms one
    // 32-bit lane of the AMX right operand. Never load beyond the last row.
    template <bool causal> static __m512i load32(const uint8_t *src) {
        if constexpr (causal) {
            auto a = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(src)));
            auto b = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + 32)));
            return (__m512i)_mm512_cvtne2ps_pbh(b, a);
        } else {
            const float *p = reinterpret_cast<const float *>(src);
            return (__m512i)_mm512_cvtne2ps_pbh(_mm512_loadu_ps(p + 16), _mm512_loadu_ps(p));
        }
    }
    // Transpose sixteen time rows by sixteen BF16 channel pairs. First
    // transpose within 128-bit lanes, then assemble time-ordered columns.
    static inline void store_keys(__m512i *x, uint8_t *dst) {
        __m512i y[16];
        for (int i = 0; i < 16; i += 4) {
            auto a = _mm512_unpacklo_epi32(x[i], x[i + 1]);
            auto b = _mm512_unpackhi_epi32(x[i], x[i + 1]);
            auto c = _mm512_unpacklo_epi32(x[i + 2], x[i + 3]);
            auto d = _mm512_unpackhi_epi32(x[i + 2], x[i + 3]);
            y[i] = _mm512_unpacklo_epi64(a, c);
            y[i + 1] = _mm512_unpackhi_epi64(a, c);
            y[i + 2] = _mm512_unpacklo_epi64(b, d);
            y[i + 3] = _mm512_unpackhi_epi64(b, d);
        }
        for (int i = 0; i < 4; ++i) {
            auto a = _mm512_shuffle_i32x4(y[i], y[i + 4], 0x88);
            auto b = _mm512_shuffle_i32x4(y[i], y[i + 4], 0xdd);
            auto c = _mm512_shuffle_i32x4(y[i + 8], y[i + 12], 0x88);
            auto d = _mm512_shuffle_i32x4(y[i + 8], y[i + 12], 0xdd);
            _mm512_storeu_si512(dst + i * 64, _mm512_shuffle_i32x4(a, c, 0x88));
            _mm512_storeu_si512(dst + (i + 4) * 64, _mm512_shuffle_i32x4(b, d, 0x88));
            _mm512_storeu_si512(dst + (i + 8) * 64, _mm512_shuffle_i32x4(a, c, 0xdd));
            _mm512_storeu_si512(dst + (i + 12) * 64, _mm512_shuffle_i32x4(b, d, 0xdd));
        }
    }
    template <int width, bool causal>
    static void pack(const ggml_tensor *k, const ggml_tensor *v, uint8_t *keys, uint8_t *values, int head,
                     int b, int length, int padded) {
        constexpr int bytes = causal ? 2 : 4;
        // V interleaves adjacent times, with channels as the output axis.
        const uint16_t indices[] = {0, 32, 1, 33, 2,  34, 3,  35, 4,  36, 5,  37, 6,  38, 7,  39,
                                    8, 40, 9, 41, 10, 42, 11, 43, 12, 44, 13, 45, 14, 46, 15, 47};
        auto order = _mm512_loadu_si512(indices);
        auto high = _mm512_add_epi16(order, _mm512_set1_epi16(16));
        for (int r = 0; r < length; r += 16) {
            int live = std::min(16, length - r);
            for (int j = 0; j < width; j += 32) {
                __m512i x[16];
                for (int i = 0; i < live; ++i)
                    x[i] = load32<causal>(row(k, r + i, head, b) + j * bytes);
                for (int i = live; i < 16; ++i)
                    x[i] = _mm512_setzero_si512();
                store_keys(x, keys + (r / 32) * width * 64 + (r % 32) * 64 + j * 64);
                for (int i = r; i < r + live; i += 2) {
                    auto a = load32<causal>(row(v, i, head, b) + j * bytes);
                    auto z = i + 1 < length ? load32<causal>(row(v, i + 1, head, b) + j * bytes)
                                            : _mm512_setzero_si512();
                    auto *dst = values + j * padded * 2 + (i / 32) * 2048 + (i % 32) * 32;
                    _mm512_storeu_si512(dst, _mm512_permutex2var_epi16(a, order, z));
                    _mm512_storeu_si512(dst + 1024, _mm512_permutex2var_epi16(a, high, z));
                }
            }
        }
    }
#else
    template <int width, bool causal> static void pack_row(const uint8_t *data, uint16_t *bf) {
        if constexpr (causal) {
            alignas(64) float x[width];
            ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(data), x, width);
            convert_bf16(x, reinterpret_cast<uint8_t *>(bf), width);
        } else {
            convert_bf16(reinterpret_cast<const float *>(data), reinterpret_cast<uint8_t *>(bf), width);
        }
    }
    template <int width, bool causal>
    static void pack(const ggml_tensor *k, const ggml_tensor *v, uint8_t *keys, uint8_t *values, int head,
                     int b, int length, int padded) {
        alignas(64) uint16_t bf[width];
        for (int r = 0; r < length; ++r) {
            pack_row<width, causal>(row(k, r, head, b), bf);
            // K^T. Output columns are time points. Two consecutive
            // channels of each key share one 32-bit VNNI element.
            auto *key = keys + (r / 32) * width * 64 + (r % 32) / 16 * 1024 + (r % 16) * 4;
            for (int p = 0; p < width / 32; ++p)
                for (int z = 0; z < 16; ++z)
                    std::memcpy(key + p * 2048 + z * 64, bf + p * 32 + 2 * z, 4);
            pack_row<width, causal>(row(v, r, head, b), bf);
            // V. The reduction dimension is now time. Leave padded
            // rows zero and mask their scores before normalization.
            auto *val = values + (r / 32) * 2048 + (r % 32) / 2 * 64 + (r % 2) * 2;
            for (int p = 0; p < width / 32; ++p)
                for (int z = 0; z < 32; ++z)
                    std::memcpy(val + p * padded * 64 + z / 16 * 1024 + (z % 16) * 4, bf + p * 32 + z, 2);
        }
    }
#endif
    static void normalize(float *scores, int n, int padded, uint8_t *prob) {
        float largest = -std::numeric_limits<float>::infinity();
        std::fill(scores + n, scores + padded, largest);
#if defined(__AVX512F__) && !defined(MTD_AMX_SIMULATE)
        __m512 peak[4];
        for (auto &v : peak)
            v = _mm512_set1_ps(largest);
        int i = 0;
        for (; i + 64 <= padded; i += 64)
            for (int j = 0; j < 4; ++j)
                peak[j] = _mm512_max_ps(peak[j], _mm512_loadu_ps(scores + i + j * 16));
        for (; i < padded; i += 16)
            peak[0] = _mm512_max_ps(peak[0], _mm512_loadu_ps(scores + i));
        for (int j = 1; j < 4; ++j)
            peak[0] = _mm512_max_ps(peak[0], peak[j]);
        largest = _mm512_reduce_max_ps(peak[0]);
#else
        for (int j = 0; j < n; ++j)
            largest = std::max(largest, scores[j]);
#endif
        float inv = 1.f / float(exp_scores(scores, padded, largest));
        // Normalize as we pack, retaining ggml's original softmax reduction.
        for (int i = 0; i < padded; i += 32) {
#if !defined(MTD_AMX_SIMULATE) && defined(__AVX512BF16__)
            auto a = _mm512_mul_ps(_mm512_loadu_ps(scores + i), _mm512_set1_ps(inv));
            auto z = _mm512_mul_ps(_mm512_loadu_ps(scores + i + 16), _mm512_set1_ps(inv));
            _mm512_storeu_si512(prob + i * 64, (__m512i)_mm512_cvtne2ps_pbh(z, a));
#else
            for (int j = i; j < i + 32; ++j)
                scores[j] *= inv;
            convert_bf16(scores + i, prob + i * 64, 32);
#endif
        }
    }
    // AMX reads and writes 64 bytes per tile row. Avoid split cache lines
    // without changing the element type of the FP32 score buffer.
    template <class T> static T *aligned_space(std::vector<T> &storage, size_t count) {
        static_assert(64 % sizeof(T) == 0);
        storage.resize(count + 64 / sizeof(T));
        size_t bytes = -reinterpret_cast<uintptr_t>(storage.data()) & 63;
        return storage.data() + bytes / sizeof(T);
    }

    template <int width, bool causal> static void run(ggml_tensor *dst, int ith, int nth, void *ptr) {
        auto *self = static_cast<Attention *>(ptr);
        const auto *q = dst->src[0], *k = dst->src[1], *v = dst->src[2];
        const int t = int(q->ne[1]), nh = int(q->ne[2]), batches = int(q->ne[3]);
        const int kv = int(k->ne[2]), group = nh / kv;
        if (ith >= kv * batches)
            return;
        int past = 0;
        if constexpr (causal) {
            const auto *pos = static_cast<const int32_t *>(dst->src[3]->data);
            past = pos[0];
            GGML_ASSERT(past >= 0 && int64_t(past) + t <= k->ne[1]);
            for (int r = 1; r < t; ++r)
                GGML_ASSERT(pos[r] == past + r);
        }
        const int length = past + t, padded = (length + 31) / 32 * 32;
        const float scale = 1.f / std::sqrt(float(width));
        // Each panel is a multiple of 64 bytes. Value initialization also
        // zeroes the unused tail of the final K and V tiles.
        const size_t panel_bytes = size_t(padded) * width * 2;
        std::vector<uint8_t> panels;
        std::vector<float> logits;
        auto *keys = aligned_space(panels, panel_bytes * 2 + padded * 64);
        auto *values = keys + panel_bytes;
        auto *prob = values + panel_bytes;
        auto *scores = aligned_space(logits, 32 * padded);
        alignas(64) uint8_t queries[32 * width * 2]{};
        alignas(64) float scaled[width], result[32 * width];
        Session session;
        for (int i = ith; i < kv * batches; i += nth) {
            int head = i % kv, b = i / kv;
            pack<width, causal>(k, v, keys, values, head, b, length, padded);
            for (int h = head * group; h < (head + 1) * group; ++h) {
                for (int start = 0; start < t; start += 32) {
                    int valid = std::min(32, t - start);
                    // Only compute complete key tiles up to the last live query
                    // in this block. The diagonal tile still needs a per-row mask.
                    const int span = causal ? (past + start + valid + 31) / 32 * 32 : padded;
                    for (int r = 0; r < valid; ++r) {
                        auto *src = reinterpret_cast<const float *>(row(q, start + r, h, b));
                        for (int z = 0; z < width; ++z)
                            scaled[z] = src[z] * scale;
                        for (int p = 0; p < width / 32; ++p)
                            convert_bf16(scaled + p * 32, queries + p * 2048 + r * 64, 32);
                    }
                    for (int j = 0; j < span; j += 32)
                        session.multiply<true>(queries, keys + j * width * 2, width / 32,
                                               scores + j, 4 * span);
                    for (int r = 0; r < valid; ++r) {
                        auto *s = scores + r * span;
                        normalize(s, causal ? past + start + r + 1 : t, span, prob + r * 64);
                    }
                    for (int j = 0; j < width; j += 32)
                        session.multiply<true>(prob, values + j * padded * 2, span / 32, result + j, 4 * width);
                    for (int r = 0; r < valid; ++r) {
                        auto *dest = static_cast<uint8_t *>(dst->data) + b * dst->nb[3] +
                                     (start + r) * dst->nb[2] + h * dst->nb[1];
                        std::memcpy(dest, result + r * width, width * sizeof(float));
                    }
                }
            }
            self->heads.fetch_add(group, std::memory_order_relaxed);
            self->rows.fetch_add(group * t, std::memory_order_relaxed);
        }
    }

  public:
    uint64_t count() const { return heads.load(); }
    uint64_t query_rows() const { return rows.load(); }
    ggml_tensor *attention(ggml_context *ctx, ggml_tensor *q, ggml_tensor *k, ggml_tensor *v) {
        constexpr int width = 64;
        if (q->ne[0] != width || q->ne[1] < 1 || q->ne[1] > 1500)
            throw std::invalid_argument("unsupported Whisper attention dimensions");
        ggml_tensor *args[] = {q, k, v};
        for (auto *x : args)
            if (!ggml_are_same_shape(q, x) || x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float))
                throw std::invalid_argument("expected strided FP32 queries, keys and values");
        return ggml_custom_4d(ctx, GGML_TYPE_F32, width, q->ne[2], q->ne[1], q->ne[3], args, 3,
                              run<width, false>, GGML_N_TASKS_MAX, this);
    }
    ggml_tensor *prompt(ggml_context *ctx, ggml_tensor *q, ggml_tensor *k, ggml_tensor *v, ggml_tensor *pos) {
        constexpr int width = 128;
        if (q->type != GGML_TYPE_F32 || q->ne[0] != width || q->ne[3] != 1 || q->nb[0] != sizeof(float) ||
            k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16 || k->ne[0] != width || k->ne[3] != 1 ||
            k->nb[0] != sizeof(ggml_fp16_t) || k->ne[1] > 16384 || q->ne[2] != k->ne[2] * 2 ||
            !ggml_are_same_shape(k, v) || !ggml_are_same_stride(k, v) || pos->type != GGML_TYPE_I32 ||
            !ggml_is_vector(pos) || !ggml_is_contiguous(pos) || pos->ne[0] != q->ne[1])
            throw std::invalid_argument("expected grouped F32 queries, F16 KV cache and prompt positions");
        ggml_tensor *args[] = {q, k, v, pos};
        return ggml_custom_4d(ctx, GGML_TYPE_F32, width, q->ne[2], q->ne[1], 1, args, 4, run<width, true>,
                              GGML_N_TASKS_MAX, this);
    }
};
} // namespace mtd_cpu::tiles
#endif
