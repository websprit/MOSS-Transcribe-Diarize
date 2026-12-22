#pragma once
#include "ggml.h"
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <vector>
#include <cstring>
#include <limits>

#if (defined(__AVX2__) && defined(__FMA__)) || defined(__ARM_NEON)
#define MTD_HEAD_ATTN_AVAILABLE
#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#endif

// ggml-cpu/vec.h in the pinned ggml tree. The symbol returns the
// normalization sum in double precision, with exp(logit - max) stored in y.
extern "C" double ggml_vec_soft_max_f32(int n, float* y, const float* x, float m);
namespace mt_fa {
// Non-causal self-attention for Whisper's 64-wide heads only. No masks,
// grouped queries, or autoregressive decoder KV cache on this path.
// Each ggml task handles whole heads, converting the keys and values just
// once per head. Reuse the packed panels for all query blocks.

constexpr int D = 64;
#if defined(__AVX512F__)
constexpr int MR = 8;
using F = __m512;
static inline F load(const float* p) {
    return _mm512_loadu_ps(p);
}
static inline void store(float* p, F f) {
    _mm512_storeu_ps(p, f);
}
static inline F bc(float f) {
    return _mm512_set1_ps(f);
}
static inline F mac(F v, F f, F acc) {
    return _mm512_fmadd_ps(v, f, acc);
}
#elif defined(__AVX2__)
constexpr int MR = 4;
using F = __m256;
static inline F load(const float* p) {
    return _mm256_loadu_ps(p);
}
static inline void store(float* p, F f) {
    _mm256_storeu_ps(p, f);
}
static inline F bc(float f) {
    return _mm256_set1_ps(f);
}
static inline F mac(F v, F f, F acc) {
    return _mm256_fmadd_ps(v, f, acc);
}
#else
constexpr int MR = 8;
using F = float32x4_t;
static inline F load(const float* p) {
    return vld1q_f32(p);
}
static inline void store(float* p, F f) {
    vst1q_f32(p, f);
}
static inline F bc(float f) {
    return vdupq_n_f32(f);
}
static inline F mac(F v, F f, F acc) {
    return vfmaq_f32(acc, v, f);
}
#endif

constexpr int L = sizeof(F) / sizeof(float), NR = L * 2;
static_assert(D % NR == 0);
// C[MR,NR] = A[MR,k] * B[k,NR]. The score matrix needs only MR rows.

template <int K>
static inline void block(const float* a, const float* b, float* c, int stride, int size) {
    const int k = K ? K : size;
    F u[MR], v[MR];
    for (int r = 0; r < MR; ++r)
        u[r] = v[r] = bc(0);
    for (int i = 0; i < k; ++i) {
        F b1 = load(b + i * NR), b2 = load(b + i * NR + L);
        for (int r = 0; r < MR; r++) {
            F s = bc(a[r * k + i]);
            u[r] = mac(b1, s, u[r]);
            v[r] = mac(b2, s, v[r]);
        }
    }
    for (int r = 0; r < MR; ++r) {
        store(c + r * stride, u[r]);
        store(c + r * stride + L, v[r]);
    }
}
static inline const char* row(const ggml_tensor* t, int i, int h, int b) {
    return (const char*)t->data + i * t->nb[1] + h * t->nb[2] + b * t->nb[3];
}
static void run(ggml_tensor* dst, int ith, int nth, void*) {
    auto q = dst->src[0], k = dst->src[1], v = dst->src[2];
    int T = q->ne[1], H = q->ne[2], B = q->ne[3];
    int P = ((T + NR - 1) / NR) * NR;
    std::vector<float> K(P * D), V(P * D), S(P * MR);
    alignas(64) float Q[MR * D]{}, O[MR * D]{}, tmp[D];
    for (int id = ith; id < B * H; id += nth) {
        int h = id % H, b = id / H;
        for (int i = 0; i < T; ++i) {
            ggml_fp16_to_fp32_row((const ggml_fp16_t*)row(k, i, h, b), tmp, D);
            // K is transposed within a panel. V is packed by output column.
            for (int j = 0; j < D; ++j)
                K[i / NR * NR * D + j * NR + i % NR] = tmp[j];
            ggml_fp16_to_fp32_row((const ggml_fp16_t*)row(v, i, h, b), tmp, D);
            for (int j = 0; j < D; j += NR)
                std::memcpy(&V[j * P + i * NR], tmp + j, NR * sizeof(float));
        }
        for (int t = 0; t < T; t += MR) {
            int valid = std::min(MR, T - t);
            for (int r = 0; r < valid; ++r) {
                const auto* ptr = (const float*)row(q, t + r, h, b);
                for (int d = 0; d < D; ++d)
                    Q[r * D + d] = ptr[d] * .125f;
            }
            for (int j = 0; j < P; j += NR)
                block<D>(Q, &K[j * D], &S[j], P, D);
            for (int r = 0; r < valid; ++r) {
                float* s = &S[r * P];
                float largest = -std::numeric_limits<float>::infinity();
                for (int i = 0; i < T; ++i)
                    largest = std::max(largest, s[i]);
                // Exclude padded keys from the softmax, including the last partial panel.
                std::fill(s + T, s + P, -std::numeric_limits<float>::infinity());
                auto inv = 1.0f / (float)ggml_vec_soft_max_f32(P, s, s, largest);
                for (int i = 0; i < P; ++i)
                    s[i] *= inv;
            }
            for (int j = 0; j < D; j += NR)
                block<0>(S.data(), &V[j * P], O + j, D, P);
            for (int r = 0; r < valid; ++r)
                std::memcpy((char*)dst->data + b * dst->nb[3] + (t + r) * dst->nb[2] + h * dst->nb[1],
                            O + r * D, D * sizeof(float));
        }
    }
}
inline ggml_tensor* attention(ggml_context* ctx, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v) {
    ggml_tensor* args[] = {q, k, v};
    if (q->ne[0] != D || q->ne[1] <= 0 || q->ne[1] > 1500 || q->type != GGML_TYPE_F32 ||
        k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16 || !ggml_are_same_shape(q, k) ||
        !ggml_are_same_shape(k, v) || q->nb[0] != 4 || v->nb[0] != 2 || k->nb[0] != 2)
        throw std::runtime_error("unsupported encoder attention shape");
    return ggml_custom_4d(ctx, GGML_TYPE_F32, D, q->ne[2], q->ne[1], q->ne[3], args, 3, run,
                          GGML_N_TASKS_MAX, nullptr);
}
} // namespace mt_fa
#endif // MTD_HEAD_ATTN_AVAILABLE
