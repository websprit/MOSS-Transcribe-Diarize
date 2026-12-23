#pragma once
#if defined(MTD_GGML_AVX512) && defined(__AVX512DQ__) && !defined(MTD_AMX_SIMULATE)
#include "ggml-cpu/vec.h"
#else
extern "C" double ggml_vec_soft_max_f32(int n, float *y, const float *x, float m);
#endif

namespace mtd_cpu::tiles {
// AMX consumes full 32-column panels. Reduce 16 GGML exponential vectors
// together without reassociating any of their sums. GCC's AVX-512
// _mm512_reduce_add_ps halves the distance at each step (8, 4, 2, 1).
inline double exp_scores(float *scores, int padded, float largest) {
#if defined(MTD_GGML_AVX512) && defined(__AVX512DQ__) && !defined(MTD_AMX_SIMULATE)
    const auto peak = _mm512_set1_ps(largest);
    auto next = [&](float *p) {
        auto x = ggml_v_expf(_mm512_sub_ps(_mm512_loadu_ps(p), peak));
        _mm512_storeu_ps(p, x);
        return x;
    };
    double sum = 0;
    int i = 0;
    for (; i + 256 <= padded; i += 256) {
        __m512 a[16];
        for (int j = 0; j < 16; ++j)
            a[j] = next(scores + i + 16 * j);
        for (int j = 0; j < 8; ++j)
            a[j] = _mm512_shuffle_f32x4(a[2 * j], a[2 * j + 1], 0x44) +
                   _mm512_shuffle_f32x4(a[2 * j], a[2 * j + 1], 0xee);
        for (int j = 0; j < 4; ++j)
            a[j] = _mm512_shuffle_f32x4(a[2 * j], a[2 * j + 1], 0x88) +
                   _mm512_shuffle_f32x4(a[2 * j], a[2 * j + 1], 0xdd);
        for (int j = 0; j < 2; ++j)
            a[j] = _mm512_shuffle_ps(a[2 * j], a[2 * j + 1], 0x44) +
                   _mm512_shuffle_ps(a[2 * j], a[2 * j + 1], 0xee);
        const auto sums = _mm512_shuffle_ps(a[0], a[1], 0x88) + _mm512_shuffle_ps(a[0], a[1], 0xdd);
        // Restore chronological order before the sequential FP64 additions.
        const auto order = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
        alignas(64) float partial[16];
        _mm512_store_ps(partial, _mm512_permutexvar_ps(order, sums));
        for (float value : partial)
            sum += value;
    }
    for (; i < padded; i += 16)
        sum += _mm512_reduce_add_ps(next(scores + i));
    return sum;
#else
    return ggml_vec_soft_max_f32(padded, scores, scores, largest);
#endif
}
} // namespace mtd_cpu::tiles
