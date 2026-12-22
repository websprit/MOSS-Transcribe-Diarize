#pragma once
#include "amx_ops.hpp"
#ifdef MTD_AMX_AVAILABLE
#include "ggml.h"
#include <atomic>
#include <limits>
#include <vector>

extern "C" double ggml_vec_soft_max_f32(int n, float *y, const float *x, float m);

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
    template <int width, bool causal> static void pack_row(const uint8_t *data, uint16_t *bf) {
        if constexpr (causal) {
            alignas(64) float x[width];
            ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(data), x, width);
            convert_bf16(x, reinterpret_cast<uint8_t *>(bf), width);
        } else {
            convert_bf16(reinterpret_cast<const float *>(data), reinterpret_cast<uint8_t *>(bf), width);
        }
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
        std::vector<uint8_t> keys(padded * width * 2), values(padded * width * 2), prob(padded * 32 * 2);
        std::vector<float> scores(32 * padded);
        alignas(64) uint8_t queries[32 * width * 2]{};
        alignas(64) float scaled[width], result[32 * width];
        alignas(64) uint16_t bf[width];
        Session session;
        for (int i = ith; i < kv * batches; i += nth) {
            int head = i % kv, b = i / kv;
            for (int r = 0; r < length; ++r) {
                pack_row<width, causal>(row(k, r, head, b), bf);
                // K^T. Output columns are time points. Two consecutive
                // channels of each key share one 32-bit VNNI element.
                auto *key = keys.data() + (r / 32) * width * 64 + (r % 32) / 16 * 1024 + (r % 16) * 4;
                for (int p = 0; p < width / 32; ++p)
                    for (int z = 0; z < 16; ++z)
                        std::memcpy(key + p * 2048 + z * 64, bf + p * 32 + 2 * z, 4);
                pack_row<width, causal>(row(v, r, head, b), bf);
                // V. The reduction dimension is now time. Leave padded
                // rows zero and mask their scores before normalization.
                auto *val = values.data() + (r / 32) * 2048 + (r % 32) / 2 * 64 + (r % 2) * 2;
                for (int p = 0; p < width / 32; ++p)
                    for (int z = 0; z < 32; ++z)
                        std::memcpy(val + p * padded * 64 + z / 16 * 1024 + (z % 16) * 4, bf + p * 32 + z, 2);
            }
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
                        session.multiply<true>(queries, keys.data() + j * width * 2, width / 32,
                                               scores.data() + j, 4 * span);
                    for (int r = 0; r < valid; ++r) {
                        auto *s = scores.data() + r * span;
                        normalize(s, causal ? past + start + r + 1 : t, span);
                        for (int j = 0; j < span; j += 32)
                            convert_bf16(s + j, prob.data() + j * 64 + r * 64, 32);
                    }
                    for (int j = 0; j < width; j += 32)
                        session.multiply<true>(prob.data(), values.data() + j * padded * 2, span / 32,
                                               result + j, 4 * width);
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
