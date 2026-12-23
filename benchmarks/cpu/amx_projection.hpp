#pragma once
#include "amx_ops.hpp"
#ifdef MTD_AMX_AVAILABLE
#include "ggml.h"
#include <atomic>
#include <memory>
#include <string>
#include <vector>
namespace mtd_cpu::tiles {
enum class Format { bf16, int8, int8g };
inline Format format(const std::string &name) {
    if (name == "bf16")
        return Format::bf16;
    if (name == "int8")
        return Format::int8;
    if (name == "int8g")
        return Format::int8g;
    throw std::invalid_argument("unknown tile format");
}
inline float inverse_scale(float scale) { return scale >= 1.17549435e-38f ? 1.f / scale : 0.f; }

class Projection {
    struct alignas(64) Panel {
        uint8_t data[2048];
    };
    const Format type;
    const int k, n, groups, panels;
    std::vector<Panel> weights;
    std::vector<float> scales;
    mutable std::atomic<uint64_t> calls{0}, row_count{0};

    static void pack_op(ggml_tensor *dst, int ith, int nth, void *ptr) {
        const auto *p = static_cast<const Projection *>(ptr);
        auto *src = dst->src[0];
        p->pack(static_cast<const float *>(src->data), static_cast<float *>(dst->data), int(src->ne[1]), ith,
                nth);
    }
    static void project_op(ggml_tensor *dst, int ith, int nth, void *ptr) {
        const auto *p = static_cast<const Projection *>(ptr);
        p->apply(static_cast<const float *>(dst->src[0]->data), static_cast<float *>(dst->data),
                 int(dst->ne[1]), ith, nth);
    }

    // A and B each have 32 vectors per panel. A is row-major. Pack B in
    // VNNI order, once per weight matrix. The disk GGUF remains unchanged.
    void pack_weight(int j, const float *row, std::vector<uint8_t> &buf) {
        if (type == Format::bf16) {
            convert_bf16(row, buf.data(), k);
        } else {
            const int length = k / groups;
            for (int g = 0; g < groups; ++g) {
                auto *src = row + g * length;
                float scale = absmax(src, length) / 127.f;
                scales[g * n + j] = scale;
                convert_s8(src, buf.data() + g * length, length, inverse_scale(scale));
            }
        }
        const int offset = (j % 32) / 16 * 1024 + (j % 16) * 4;
        for (int p = 0; p < panels; ++p) {
            auto *d = weights[(j / 32) * panels + p].data + offset;
            for (int i = 0; i < 16; ++i)
                std::memcpy(d + i * 64, buf.data() + p * 64 + i * 4, 4);
        }
    }

    static inline void scale_add(const int32_t *acc, float *out, float a, const float *b, bool first) {
#if !defined(MTD_AMX_SIMULATE) && defined(__AVX512F__)
        for (int i = 0; i < 32; i += 16) {
            auto values = _mm512_cvtepi32_ps(_mm512_loadu_si512(acc + i));
            auto scale = _mm512_mul_ps(_mm512_set1_ps(a), _mm512_loadu_ps(b + i));
            auto old = first ? _mm512_setzero_ps() : _mm512_loadu_ps(out + i);
            _mm512_storeu_ps(out + i, _mm512_fmadd_ps(values, scale, old));
        }
#else
        for (int i = 0; i < 32; ++i)
            out[i] = std::fma(float(acc[i]), a * b[i], first ? 0.f : out[i]);
#endif
    }

  public:
    Projection(const ggml_tensor *w, Format f)
        : type(f), k(int(w->ne[0])), n(int(w->ne[1])),
          groups(type == Format::bf16 ? 0 : (type == Format::int8g ? k / 256 : 1)),
          panels(k / (type == Format::bf16 ? 32 : 64)) {
        const auto *traits = ggml_get_type_traits(w->type);
        if (!traits->to_float || !ggml_is_matrix(w) || !ggml_is_contiguous(w) || w->extra || !w->data ||
            k <= 0 || k > 16384 || n <= 0 || n % 32 || k % 64 || (type == Format::int8g && k % 256))
            throw std::invalid_argument("unsupported AMX projection");
        // Even at the checked K limit the signed INT8 sums cannot exceed int32.
        weights.resize(size_t(n / 32) * panels);
        scales.resize(size_t(n) * groups);
        std::vector<float> row(k);
        std::vector<uint8_t> buf(panels * 64);
        for (int j = 0; j < n; ++j) {
            traits->to_float(static_cast<const uint8_t *>(w->data) + size_t(j) * w->nb[1], row.data(), k);
            pack_weight(j, row.data(), buf);
        }
    }
    size_t bytes() const { return weights.size() * sizeof(Panel) + scales.size() * 4; }
    size_t stride() const { return size_t(panels) * 512 + groups * 32; } // in 32-bit words
    size_t scratch(int m) const { return stride() * ((m + 31) / 32); }
    uint64_t matrices() const { return calls.load(); }
    uint64_t rows() const { return row_count.load(); }
    void pack(const float *x, float *buf, int m, int ith, int nth) const {
        pack_rows([&](int r) { return x + size_t(r) * k; }, buf, m, ith, nth);
    }
    template <class Source> void pack_rows(Source source, float *buf, int m, int ith, int nth) const {
        // Partition whole rows. The ggml graph barrier makes each converted
        // activation available to all channel partitions exactly once.
        const int padded = (m + 31) / 32 * 32;
        const int begin = ith * padded / nth, end = (ith + 1) * padded / nth;
        for (int r = begin; r < end; ++r) {
            auto *block = buf + (r / 32) * stride();
            auto *samples = reinterpret_cast<uint8_t *>(block) + (r % 32) * 64;
            auto *scale = block + panels * 512 + (r % 32);
            if (r >= m) {
                for (int p = 0; p < panels; ++p)
                    std::memset(samples + p * 2048, 0, 64);
                for (int g = 0; g < groups; ++g)
                    scale[g * 32] = 0.f;
                continue;
            }
            auto *src = source(r);
            if (type == Format::bf16) {
                for (int p = 0; p < panels; ++p)
                    convert_bf16(src + p * 32, samples + p * 2048, 32);
            } else {
                int length = k / groups;
                for (int g = 0; g < groups; ++g) {
                    float s = absmax(src + g * length, length) / 127.f;
                    scale[g * 32] = s;
                    float inv = inverse_scale(s);
                    for (int l = 0; l < length; l += 64) {
                        int offset = g * length + l;
                        convert_s8(src + offset, samples + (offset / 64) * 2048, 64, inv);
                    }
                }
            }
        }
    }

    void apply(const float *buf, float *dst, int m, int ith, int nth) const {
        if (ith == 0) {
            calls.fetch_add(1, std::memory_order_relaxed);
            row_count.fetch_add(m, std::memory_order_relaxed);
        }
        const int first = (n / 32) * ith / nth, last = (n / 32) * (ith + 1) / nth;
        if (first == last)
            return;
        Session session;
        alignas(64) int32_t accum[32 * 32];
        alignas(64) float tail[32 * 32];
        // Bound the A working set to ~1 MiB per core for the pinned shapes.
        const int batch = std::clamp(int((1024 * 1024) / (stride() * 4)), 1, 8);
        const int blocks = (m + 31) / 32;
        // Reuse one activation panel across adjacent output tiles. Shorter
        // channel strips keep the wider down projections in the same cache.
        const int strip = k <= 1024 ? 8 : 4;
        for (int start = 0; start < blocks; start += batch) {
            for (int col = first; col < last; col += strip) {
                for (int rb = start; rb < std::min(start + batch, blocks); ++rb) {
                    const auto *block = buf + rb * stride();
                    const auto *a = reinterpret_cast<const uint8_t *>(block);
                    const int count = std::min(32, m - rb * 32);
                    for (int j = col; j < std::min(col + strip, last); ++j) {
                        const auto *b = reinterpret_cast<const uint8_t *>(weights.data() + j * panels);
                        auto *out = dst + size_t(rb) * 32 * n + j * 32;
                        if (type == Format::bf16) {
                            if (count == 32)
                                session.multiply<true>(a, b, panels, out, size_t(n) * 4);
                            else {
                                session.multiply<true>(a, b, panels, tail, 128);
                                for (int r = 0; r < count; ++r)
                                    std::memcpy(out + r * n, tail + r * 32, 128);
                            }
                        } else {
                            const auto *as = block + panels * 512;
                            const int span = panels / groups;
                            for (int g = 0; g < groups; ++g) {
                                session.multiply<false>(a + g * span * 2048, b + g * span * 2048, span, accum, 128);
                                for (int r = 0; r < count; ++r)
                                    scale_add(accum + r * 32, out + r * n, as[g * 32 + r],
                                              scales.data() + g * n + j * 32, g == 0);
                            }
                        }
                    }
                }
            }
        }
    }
    ggml_tensor *project(ggml_context *ctx, ggml_tensor *x) {
        if (!ggml_is_matrix(x) || x->type != GGML_TYPE_F32 || x->ne[0] != k)
            throw std::invalid_argument("unexpected AMX input shape");
        if (!ggml_is_contiguous(x))
            x = ggml_cont(ctx, x);
        auto *tmp = ggml_custom_4d(ctx, GGML_TYPE_F32, stride(), (x->ne[1] + 31) / 32, 1, 1, &x, 1, pack_op,
                                   GGML_N_TASKS_MAX, this);
        return project_packed(ctx, tmp, int(x->ne[1]));
    }
    int inputs() const { return k; }
    ggml_tensor *project_packed(ggml_context *ctx, ggml_tensor *tmp, int m) {
        GGML_ASSERT(ggml_is_contiguous(tmp) && tmp->type == GGML_TYPE_F32 && tmp->ne[0] == int64_t(stride()) &&
                    size_t(ggml_nelements(tmp)) == scratch(m));
        return ggml_custom_4d(ctx, GGML_TYPE_F32, n, m, 1, 1, &tmp, 1, project_op, GGML_N_TASKS_MAX, this);
    }
};
} // namespace mtd_cpu::tiles
#endif
