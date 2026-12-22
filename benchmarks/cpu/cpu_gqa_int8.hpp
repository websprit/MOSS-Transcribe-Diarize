#pragma once
#include "cpu_gqa.hpp"
#include <cstring>
#include <stdexcept>

// Only decode uses the packed history. Start each prompt in a single F16
// scratch slot. Once all layers finish prefill, copy its live prefix into
// the destination slot, then append each new token directly in this layout.
namespace moss_cpu::gqa {
#if defined(__AVX512VNNI__) && defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512DQ__)
#define MTD_VNNI_GQA 1
namespace compact {
constexpr int group = 16;
static_assert(dim == 128);
struct alignas(64) Keys {
    int8_t stripe[dim / 4][group][4];
    int32_t bias[group];
    float scales[group];
};
struct alignas(64) Values {
    int8_t data[group][dim];
    float scales[group];
};
static_assert(sizeof(Keys) + sizeof(Values) == group * (2 * dim + 12));

// One symmetric scale per position and head. Clamp to the signed range
// through the saturating narrow, round to nearest even for finite inputs.
inline float quantize(const float *x, int8_t *dst) {
    F m = _mm512_setzero_ps();
    for (int i = 0; i < dim; i += 16)
        m = _mm512_max_ps(m, _mm512_abs_ps(load(x + i)));
    const float a = _mm512_reduce_max_ps(m);
    F scale = splat(a > 0 ? 127.f / a : 0);
    for (int i = 0; i < dim; i += 16) {
        auto v = _mm512_mul_ps(load(x + i), scale);
        auto z = _mm512_cvt_roundps_epi32(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + i), _mm512_cvtsepi32_epi8(z));
    }
    return a / 127.f;
}
inline __m512i broadcast(const int8_t *p) {
    int32_t x;
    std::memcpy(&x, p, 4);
    return _mm512_set1_epi32(x);
}
// Each lane computes one position. Signed keys share a precomputed
// correction for the unsigned query zero point. All dot products are
// exact on the quantized operands. Two accumulators hide VNNI latency.
inline void logits8(const float *q, const Keys *k, int n, float *s0, float *s1) {
    alignas(64) int8_t a[2 * dim];
    F s = splat(quantize(q, a) / std::sqrt(float(dim)));
    F t = splat(quantize(q + dim, a + dim) / std::sqrt(float(dim)));
    for (int i = 0; i < 2 * dim; i += 64) {
        auto u = _mm512_load_si512(a + i);
        _mm512_store_si512(a + i, _mm512_xor_si512(u, _mm512_set1_epi8(-128)));
    }
    for (int i = 0; i < n; i += group, k++) {
        __m512i u = _mm512_load_si512(k->bias), v = u;
        __m512i p{}, r{};
        for (int j = 0; j < dim / 4; j += 2) {
            auto lo = _mm512_load_si512(k->stripe[j]), hi = _mm512_load_si512(k->stripe[j + 1]);
            auto *x = a + 4 * j;
            u = _mm512_dpbusd_epi32(u, broadcast(x), lo);
            v = _mm512_dpbusd_epi32(v, broadcast(x + dim), lo);
            p = _mm512_dpbusd_epi32(p, broadcast(x + 4), hi);
            r = _mm512_dpbusd_epi32(r, broadcast(x + dim + 4), hi);
        }
        auto sc = load(k->scales);
        auto x = _mm512_cvtepi32_ps(_mm512_add_epi32(u, p)) * sc * s;
        auto y = _mm512_cvtepi32_ps(_mm512_add_epi32(v, r)) * sc * t;
        if (i + group <= n) {
            store(s0 + i, x);
            store(s1 + i, y);
        } else {
            __mmask16 mask = (1u << (n - i)) - 1;
            _mm512_mask_storeu_ps(s0 + i, mask, x);
            _mm512_mask_storeu_ps(s1 + i, mask, y);
        }
    }
}
inline void reduce8(const Values *v, int n, const float *s0, const float *s1, float *out) {
    F u[dim / 16]{}, w[dim / 16]{};
    for (int i = 0; i < n; i += group, ++v) {
        // Apply each token's scale before broadcasting. Preserve the
        // original FP32 product and the accumulation order for both heads.
        int count = std::min(group, n - i);
        __mmask16 live = (1u << count) - 1;
        auto scale = load(v->scales);
        alignas(64) float a[group], b[group];
        store(a, scale * _mm512_maskz_loadu_ps(live, s0 + i));
        store(b, scale * _mm512_maskz_loadu_ps(live, s1 + i));
        for (int t = 0; t < count; ++t) {
            F p = splat(a[t]), r = splat(b[t]);
            for (int j = 0; j < dim / 16; ++j) {
                auto bytes = _mm_load_si128(reinterpret_cast<const __m128i *>(v->data[t] + 16 * j));
                F val = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(bytes));
                u[j] = mac(val, p, u[j]);
                w[j] = mac(val, r, w[j]);
            }
        }
    }
    for (int i = 0; i < dim / 16; ++i) {
        store(out + 16 * i, u[i]);
        store(out + dim + 16 * i, w[i]);
    }
}
struct Head {
    std::vector<Keys> k;
    std::vector<Values> v;
    int length = 0;

    void reserve(int n) {
        const int count = (n + group - 1) / group;
        k.reserve(count);
        v.reserve(count);
    }
    void resize(int n) {
        const int count = (n + group - 1) / group;
        k.resize(count);
        v.resize(count);
    }
    void set(int i, const float *key, const float *value) {
        auto &keys = k[i / group];
        auto &values = v[i / group];
        const int lane = i % group;
        alignas(64) int8_t a[dim];
        keys.scales[lane] = quantize(key, a);
        values.scales[lane] = quantize(value, values.data[lane]);
        int sum = 0;
        for (int j = 0; j < dim; ++j)
            sum += a[j];
        keys.bias[lane] = -128 * sum;
        for (int j = 0; j < dim / 4; ++j)
            std::memcpy(keys.stripe[j][lane], a + 4 * j, 4);
    }
    void prefix(const Half *key, const Half *value, int n) {
        // Value-initialize partial tiles. Scores beyond n are never stored.
        k.clear();
        v.clear();
        resize(n);
        alignas(64) float x[dim], y[dim];
        for (int i = 0; i < n; ++i) {
            ggml_fp16_to_fp32_row(key + i * dim, x, dim);
            ggml_fp16_to_fp32_row(value + i * dim, y, dim);
            set(i, x, y);
        }
        length = n;
    }
    void advance(const float *q, const float *key, const float *value, int pos, float *out) {
        GGML_ASSERT(pos == length);
        if (pos % group == 0)
            resize(pos + 1);
        set(pos, key, value);
        ++length;
        thread_local std::vector<float> scores;
        scores.resize(2 * length);
        auto *s = scores.data();
        logits8(q, k.data(), length, s, s + length);
        float inv[2];
        softmax(s, length, inv);
        reduce8(v.data(), length, s, s + length, out);
        for (int h = 0; h < 2; ++h)
            for (int i = 0; i < dim; ++i)
                out[h * dim + i] *= inv[h];
    }
};
struct Layer {
    std::vector<Head> heads;
    Counter *pairs;
    static void run(T *dst, int ith, int nth, void *ptr) {
        auto &layer = *static_cast<Layer *>(ptr);
        const auto *q = static_cast<const float *>(dst->src[0]->data);
        const auto *k = static_cast<const float *>(dst->src[1]->data);
        const auto *v = static_cast<const float *>(dst->src[2]->data);
        const auto *pos = static_cast<const int32_t *>(dst->src[3]->data);
        auto *out = static_cast<float *>(dst->data);
        int count = int(dst->ne[3]) * 8;
        if (ith == 0)
            layer.pairs->fetch_add(count, std::memory_order_relaxed);
        for (int id = ith; id < count; id += nth)
            layer.heads[id].advance(q + id * 2 * dim, k + id * dim, v + id * dim, pos[id / 8],
                                    out + id * 2 * dim);
    }
};
} // namespace compact
class Compact {
    std::vector<compact::Layer> layers;
    Counter pairs{0};
    uint64_t prefixes = 0;

  public:
    Compact(int depth, int slots, int maximum) : layers(depth) {
        for (auto &layer : layers) {
            layer.pairs = &pairs;
            layer.heads.resize(8 * slots);
            // Reserve virtual space once. Only live tiles are initialized.
            for (auto &h : layer.heads)
                h.reserve(maximum);
        }
    }
    void prefix(int index, int slot, T *k, T *v, int stride, int n) {
        GGML_ASSERT(k->type == GGML_TYPE_F16 && v->type == k->type && k->ne[0] == dim && n <= stride);
        GGML_ASSERT(ggml_are_same_shape(k, v) && ggml_is_contiguous(k) && ggml_is_contiguous(v));
        auto &layer = layers.at(index);
        for (int i = 0; i < 8; ++i) {
            int start = i * stride * dim;
            layer.heads[slot * 8 + i].prefix(static_cast<const Half *>(k->data) + start,
                                             static_cast<const Half *>(v->data) + start, n);
        }
        prefixes += 8 * n;
    }
    void move(int into, int from) {
        if (into != from)
            for (auto &layer : layers)
                for (int h = 0; h < 8; ++h)
                    std::swap(layer.heads[into * 8 + h], layer.heads[from * 8 + h]);
    }
    uint64_t count() const { return pairs.load(); }
    uint64_t prefix_count() const { return prefixes; }
    T *attention(ggml_context *ctx, int layer, T *q, T *k, T *v, T *pos) {
        GGML_ASSERT(q->type == GGML_TYPE_F32 && k->type == q->type && v->type == q->type);
        GGML_ASSERT(ggml_is_contiguous(q) && ggml_is_contiguous(k) && ggml_is_contiguous(v));
        GGML_ASSERT(q->ne[0] == dim && q->ne[1] == 1 && q->ne[2] == 16);
        // RoPE produces [D, heads, slots]. Values are a contiguous slice
        // of the fused projection with heads flattened into the first axis.
        GGML_ASSERT(k->ne[0] == dim && k->ne[1] == 8 && k->ne[2] == q->ne[3] && k->ne[3] == 1);
        GGML_ASSERT(v->ne[0] == dim * 8 && v->ne[1] == q->ne[3] && ggml_is_matrix(v));
        GGML_ASSERT(pos->type == GGML_TYPE_I32 && pos->ne[0] == q->ne[3] && ggml_is_contiguous(pos));
        T *src[] = {q, k, v, pos};
        return ggml_custom_4d(ctx, GGML_TYPE_F32, dim, 16, 1, q->ne[3], src, 4, compact::Layer::run,
                              GGML_N_TASKS_MAX, &layers.at(layer));
    }
};
#else
class Compact {
  public:
    Compact(int, int, int) { throw std::runtime_error("VNNI GQA requires AVX-512 VNNI"); }
    void prefix(int, int, T *, T *, int, int) { GGML_ABORT("unreachable"); }
    void move(int, int) { GGML_ABORT("unreachable"); }
    uint64_t count() const { return 0; }
    uint64_t prefix_count() const { return 0; }
    T *attention(ggml_context *, int, T *, T *, T *, T *) { GGML_ABORT("unreachable"); }
};
#endif
} // namespace moss_cpu::gqa
