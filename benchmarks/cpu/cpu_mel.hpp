#pragma once
#if defined(__AVX512F__)
#include <cmath>
#include <cstdio>
#include <algorithm>
#include <immintrin.h>

// Vectorize independent Whisper frames, never the reduction dimension.
// Keep the original FP32 Hann products, FP64 dot products and log10.
// No zero padding is read. Any incomplete group uses the scalar path.
namespace moss_cpu {
inline int mel_frames(const float *audio, int hop, int frames, int mels, const float *win,
                      const float *cosine, const float *sine, const float *fb, float *out) {
    constexpr int fft = 400, bins = fft / 2 + 1, lanes = 3, block = 8 * lanes;
    // Products of two binary32 values are exact in binary64. Conversely,
    // the power and filter-bank multiplications must round before addition.
    constexpr int rounding = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
    alignas(64) float samples[fft][block];
    alignas(64) double powers[bins][block];
    int first = 0;
    for (; first + block <= frames; first += block) {
        for (int t = 0; t < block; ++t)
            for (int i = 0; i < fft; ++i)
                samples[i][t] = audio[(first + t) * hop + i] * win[i];
        for (int b = 0; b < bins; ++b) {
            __m512d re[lanes]{}, im[lanes]{};
            for (int i = 0; i < fft; ++i) {
                auto c = _mm512_set1_pd(cosine[b * fft + i]);
                auto s = _mm512_set1_pd(sine[b * fft + i]);
                for (int j = 0; j < lanes; ++j) {
                    auto f = _mm512_cvtps_pd(_mm256_load_ps(samples[i] + j * 8));
                    re[j] = _mm512_fmadd_pd(c, f, re[j]);
                    im[j] = _mm512_fnmadd_pd(s, f, im[j]);
                }
            }
            for (int j = 0; j < lanes; ++j) {
                auto a = _mm512_mul_round_pd(re[j], re[j], rounding);
                auto z = _mm512_mul_round_pd(im[j], im[j], rounding);
                _mm512_store_pd(powers[b] + j * 8, _mm512_add_pd(a, z));
            }
        }
        for (int m = 0; m < mels; ++m) {
            __m512d acc[lanes]{};
            for (int b = 0; b < bins; ++b) {
                float weight = fb[m * bins + b];
                if (weight == 0.f)
                    continue;
                auto w = _mm512_set1_pd(weight);
                for (int j = 0; j < lanes; ++j) {
                    auto a = _mm512_mul_round_pd(w, _mm512_load_pd(powers[b] + j * 8), rounding);
                    acc[j] = _mm512_add_pd(acc[j], a);
                }
            }
            alignas(64) double sums[block];
            for (int j = 0; j < lanes; ++j)
                _mm512_store_pd(sums + j * 8, acc[j]);
            for (int t = 0; t < block; ++t)
                out[m * frames + first + t] = float(std::log10(std::max(sums[t], 1e-10)));
        }
    }
    std::fprintf(stderr, "SIMD_MEL frames=%d\n", first);
    return first;
}
} // namespace moss_cpu
#endif
