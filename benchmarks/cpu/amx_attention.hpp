#pragma once
#include "amx_ops.hpp"
#ifdef MTD_AMX_AVAILABLE
#include "ggml.h"
#include <atomic>
#include <limits>
#include <vector>

extern "C" double ggml_vec_soft_max_f32(int n, float *y, const float *x, float m);

namespace mtd_cpu::tiles {
// Non-causal Whisper attention. QK^T and probability x V use BF16 inputs,
// with FP32 scores, softmax and accumulation. Each thread works on whole
// heads and keeps just 32 rows of scores instead of a full T x T matrix.
class Attention {
    static constexpr int width = 64;
    std::atomic<uint64_t> heads{0};

    static const float *row(const ggml_tensor *t, int time, int h, int b) {
        const auto *ptr =
            static_cast<const uint8_t *>(t->data) + t->nb[1] * time + t->nb[2] * h + t->nb[3] * b;
        return reinterpret_cast<const float *>(ptr);
    }
    static void normalize(float *scores, int n, int padded) {
        float largest = -std::numeric_limits<float>::infinity();
        std::fill(scores + n, scores + padded, largest);
#if defined(__AVX512F__) && !defined(MTD_AMX_SIMULATE)
        __m512 peak = _mm512_set1_ps(largest);
        for (int i = 0; i < padded; i += 16)
            peak = _mm512_max_ps(peak, _mm512_loadu_ps(scores + i));
        largest = _mm512_reduce_max_ps(peak);
#else
        for (int j = 0; j < n; ++j)
            largest = std::max(largest, scores[j]);
#endif
        float inv = 1.f / float(ggml_vec_soft_max_f32(padded, scores, scores, largest));
        for (int i = 0; i < padded; ++i)
            scores[i] *= inv;
    }
    static void run(ggml_tensor *dst, int ith, int nth, void *ptr) {
        auto *self = static_cast<Attention *>(ptr);
        const auto *q = dst->src[0], *k = dst->src[1], *v = dst->src[2];
        const int t = int(q->ne[1]), nh = int(q->ne[2]), batches = int(q->ne[3]);
        if (ith >= nh * batches)
            return;
        const int padded = (t + 31) / 32 * 32;
        std::vector<uint8_t> keys(padded * width * 2), values(padded * width * 2), prob(padded * 32 * 2);
        std::vector<float> scores(32 * padded);
        alignas(64) uint8_t queries[32 * width * 2]{};
        alignas(64) float scaled[width], result[32 * width];
        alignas(64) uint16_t bf[width];
        Session session;
        for (int i = ith; i < nh * batches; i += nth) {
            int h = i % nh, b = i / nh;
            for (int r = 0; r < t; ++r) {
                convert_bf16(row(k, r, h, b), reinterpret_cast<uint8_t *>(bf), width);
                // K^T. Output columns are time points. Two consecutive
                // channels of each key share one 32-bit VNNI element.
                auto *key = keys.data() + (r / 32) * 4096 + (r % 32) / 16 * 1024 + (r % 16) * 4;
                for (int p = 0; p < 2; ++p)
                    for (int z = 0; z < 16; ++z)
                        std::memcpy(key + p * 2048 + z * 64, bf + p * 32 + 2 * z, 4);
                convert_bf16(row(v, r, h, b), reinterpret_cast<uint8_t *>(bf), width);
                // V. The reduction dimension is now time. Leave padded
                // rows zero and mask their scores before normalization.
                auto *val = values.data() + (r / 32) * 2048 + (r % 32) / 2 * 64 + (r % 2) * 2;
                for (int p = 0; p < 2; ++p)
                    for (int z = 0; z < 32; ++z)
                        std::memcpy(val + p * padded * 64 + z / 16 * 1024 + (z % 16) * 4, bf + p * 32 + z, 2);
            }
            for (int start = 0; start < t; start += 32) {
                int valid = std::min(32, t - start);
                for (int r = 0; r < valid; ++r) {
                    auto *src = row(q, start + r, h, b);
                    for (int z = 0; z < width; ++z)
                        scaled[z] = src[z] * 0.125f;
                    convert_bf16(scaled, queries + r * 64, 32);
                    convert_bf16(scaled + 32, queries + 2048 + r * 64, 32);
                }
                for (int j = 0; j < padded; j += 32)
                    session.multiply<true>(queries, keys.data() + j * width * 2, 2, scores.data() + j,
                                           4 * padded);
                for (int r = 0; r < valid; ++r) {
                    auto *s = scores.data() + r * padded;
                    normalize(s, t, padded);
                    for (int j = 0; j < padded; j += 32)
                        convert_bf16(s + j, prob.data() + j * 64 + r * 64, 32);
                }
                for (int j = 0; j < width; j += 32)
                    session.multiply<true>(prob.data(), values.data() + j * padded * 2, padded / 32,
                                           result + j, 4 * width);
                for (int r = 0; r < valid; ++r) {
                    auto *dest = static_cast<uint8_t *>(dst->data) + b * dst->nb[3] +
                                 (start + r) * dst->nb[2] + h * dst->nb[1];
                    std::memcpy(dest, result + r * width, width * sizeof(float));
                }
            }
            self->heads.fetch_add(1, std::memory_order_relaxed);
        }
    }

  public:
    uint64_t count() const { return heads.load(); }
    ggml_tensor *attention(ggml_context *ctx, ggml_tensor *q, ggml_tensor *k, ggml_tensor *v) {
        if (q->ne[0] != width || q->ne[1] < 1 || q->ne[1] > 1500)
            throw std::invalid_argument("unsupported Whisper attention dimensions");
        ggml_tensor *args[] = {q, k, v};
        for (auto *x : args)
            if (!ggml_are_same_shape(q, x) || x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float))
                throw std::invalid_argument("expected strided FP32 queries, keys and values");
        return ggml_custom_4d(ctx, GGML_TYPE_F32, width, q->ne[2], q->ne[1], q->ne[3], args, 3, run,
                              GGML_N_TASKS_MAX, this);
    }
};
} // namespace mtd_cpu::tiles
#endif
