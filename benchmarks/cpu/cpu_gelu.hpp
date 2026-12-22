#pragma once
#include "ggml.h"
#if defined(__AVX512F__)
#include "amx_projection.hpp"
#include <atomic>
#include <cmath>
#include <immintrin.h>

namespace moss_cpu {
// Whisper's feed-forward expansion is followed by a bias and GELU_ERF.
// One AVX-512 register holds a coefficient for each of 16 half-unit bins.
// Evaluate g(-|x|) + max(x,0), where g(x) = x Phi(x). The correction
// outside [-8,8] is below 6e-15. No coefficient depends on the model.
class BiasGelu {
    std::atomic<uint64_t> rows{0};
    static constexpr int degree = 7;
    alignas(64) float coeff[degree + 1][16];

    static void run(ggml_tensor *dst, int ith, int nth, void *ptr) {
        auto *self = static_cast<BiasGelu *>(ptr);
        const int n = int(dst->ne[0]), m = int(dst->ne[1]);
        if (ith == 0)
            self->rows.fetch_add(m, std::memory_order_relaxed);
        const float *src = static_cast<const float *>(dst->src[0]->data);
        const float *bias = static_cast<const float *>(dst->src[1]->data);
        float *out = static_cast<float *>(dst->data);
        for (int r = m * ith / nth; r < m * (ith + 1) / nth; ++r)
            self->apply(src + r * n, bias, out + r * n, n);
    }

  public:
    BiasGelu() {
        for (int j = 0; j < 16; ++j) {
            const double a = .5 * j + .25;
            double tail = -.5 * std::erfc(a / std::sqrt(2.));
            double prev = std::exp(-.5 * a * a) / std::sqrt(2. * std::acos(-1.));
            double cur = -a * prev, factorial = 1;
            coeff[0][j] = float(a * tail);
            coeff[1][j] = float(tail + a * prev);
            for (int i = 2; i <= degree; ++i) {
                factorial *= i;
                coeff[i][j] = float((i * prev + a * cur) / factorial);
                // Successive derivatives of the standard normal density.
                double next = -a * cur - (i - 1) * prev;
                prev = cur;
                cur = next;
            }
        }
    }
    void apply(const float *x, const float *bias, float *out, int n) const {
        GGML_ASSERT(n % 16 == 0);
        __m512 table[degree + 1];
        for (int i = 0; i <= degree; ++i)
            table[i] = _mm512_load_ps(coeff[i]);
        for (int i = 0; i < n; i += 16) {
            auto a = _mm512_add_ps(_mm512_loadu_ps(x + i), _mm512_loadu_ps(bias + i));
            auto magnitude = _mm512_min_ps(_mm512_abs_ps(a), _mm512_set1_ps(8));
            auto index = _mm512_min_epi32(_mm512_cvttps_epi32(_mm512_add_ps(magnitude, magnitude)),
                                          _mm512_set1_epi32(15));
            auto center = _mm512_fmadd_ps(_mm512_cvtepi32_ps(index), _mm512_set1_ps(.5f), _mm512_set1_ps(.25f));
            auto offset = _mm512_sub_ps(magnitude, center);
            auto value = _mm512_permutexvar_ps(index, table[degree]);
            for (int j = degree - 1; j >= 0; --j)
                value = _mm512_fmadd_ps(value, offset, _mm512_permutexvar_ps(index, table[j]));
            auto y = _mm512_add_ps(value, _mm512_max_ps(a, _mm512_setzero_ps()));
            _mm512_storeu_ps(out + i, y);
        }
    }
    uint64_t count() const { return rows.load(); }
#ifdef MTD_AMX_AVAILABLE
    // Materialize one activated row per worker directly before packing.
    // The graph owns the packed buffer, the caller keeps this binding alive.
    struct Packed {
        BiasGelu *gelu;
        mtd_cpu::tiles::Projection *matrix;
        static void pack(ggml_tensor *dst, int ith, int nth, void *ptr) {
            auto &op = *static_cast<Packed *>(ptr);
            auto *src = static_cast<const float *>(dst->src[0]->data);
            auto *bias = static_cast<const float *>(dst->src[1]->data);
            const int n = op.matrix->inputs(), m = int(dst->src[0]->ne[1]);
            if (ith == 0)
                op.gelu->rows.fetch_add(m, std::memory_order_relaxed);
            alignas(64) float scratch[4096];
            op.matrix->pack_rows(
                [&](int r) {
                    op.gelu->apply(src + size_t(r) * n, bias, scratch, n);
                    return scratch;
                },
                static_cast<float *>(dst->data), m, ith, nth);
        }
        ggml_tensor *project(ggml_context *ctx, ggml_tensor *x, ggml_tensor *bias) {
            GGML_ASSERT(x->type == GGML_TYPE_F32 && ggml_is_matrix(x) && ggml_is_contiguous(x));
            GGML_ASSERT(bias->type == GGML_TYPE_F32 && ggml_is_vector(bias) && ggml_is_contiguous(bias));
            GGML_ASSERT(x->ne[0] == matrix->inputs() && x->ne[0] == bias->ne[0] && x->ne[0] <= 4096);
            int m = int(x->ne[1]);
            ggml_tensor *args[] = {x, bias};
            auto *packed = ggml_custom_4d(ctx, GGML_TYPE_F32, matrix->stride(), (m + 31) / 32, 1, 1, args, 2,
                                          pack, GGML_N_TASKS_MAX, this);
            return matrix->project_packed(ctx, packed, m);
        }
    };
#endif
    ggml_tensor *activate(ggml_context *ctx, ggml_tensor *x, ggml_tensor *bias) {
        GGML_ASSERT(x->type == GGML_TYPE_F32 && ggml_is_matrix(x) && ggml_is_contiguous(x));
        GGML_ASSERT(bias->type == GGML_TYPE_F32 && ggml_is_vector(bias) && ggml_is_contiguous(bias));
        GGML_ASSERT(bias->ne[0] == x->ne[0] && x->ne[0] % 16 == 0);
        ggml_tensor *args[] = {x, bias};
        return ggml_custom_4d(ctx, GGML_TYPE_F32, x->ne[0], x->ne[1], 1, 1, args, 2, run, GGML_N_TASKS_MAX,
                              this);
    }
};
} // namespace moss_cpu
#endif
