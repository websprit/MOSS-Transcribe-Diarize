#include "encoder_i8.hpp"
#include "ggml-cpu.h"
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <cstdint>
#include <cstring>

#ifndef MTD_INT8_AVAILABLE
int main() {
    std::fprintf(stderr, "Requires AVX2 + FMA, AVX-512 VNNI or NEON dot product\n");
    return 3;
}
#else
int main() {
    ggml_cpu_init();
    std::mt19937 rng(71);
    std::normal_distribution<float> normal(0.f, 1.f);
    auto ctx = ggml_init({4 * 1024 * 1024, nullptr, false});
    int cases = 0;
    float worst = 0;
    for (int k : {1024, 4096}) {
        const int n = 32, G = 128;
        std::vector<float> values(k * n), weights(k * n);
        auto w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, k, n);
        for (auto& x : values)
            x = normal(rng);
        for (int j = 0; j < 5; ++j)
            for (int i = 0; i < k; ++i)
                values[j * k + i] = j == 0   ? 0.f
                                    : j == 1 ? 1.f
                                    : j == 2 ? -1.f
                                    : j == 3 ? (i % 2 == 0 ? 1.f : -1.f)
                                             : 0.0001f;
        ggml_quantize_chunk(w->type, values.data(), w->data, 0, n, k, nullptr);
        ggml_get_type_traits(w->type)->to_float(w->data, weights.data(), k * n);
        mtd_cpu::Int8Projection q(w);
        for (int m : {1, 7, 29, 32, 33, 70, 1500}) {
            std::vector<float> x(m * k), expected(m * n);
            for (auto& s : x)
                s = normal(rng);
            for (int r = 0; r < std::min(m, 5); ++r)
                for (int i = 0; i < k; ++i)
                    x[r * k + i] = values[r * k + i];
            // Iterate a random subset of the longest case, including the last row.
            for (int r = 0; r < m; ++r)
                if (r < 72 || r % 97 == 0 || r == m - 1) {
                    for (int j = 0; j < n; ++j) {
                        float s = 0;
                        for (int g = 0; g < k; g += G) {
                            float wa = 0, xa = 0;
                            for (int i = g; i < g + G; ++i) {
                                wa = std::max(wa, std::abs(weights[j * k + i]));
                                xa = std::max(xa, std::abs(x[r * k + i]));
                            }
                            float ws = wa / (63.f), xs = xa / 127.f;
                            int sum = 0;
                            if (ws != 0.f && xs != 0.f)
                                for (int i = g; i < g + G; ++i) {
                                    int wi = int(std::nearbyint(weights[j * k + i] * (1.f / ws)));
                                    int xi = int(std::nearbyint(x[r * k + i] * (1.f / xs)));
                                    sum += wi * xi;
                                }
                            s = std::fma(float(sum), ws * xs, s);
                        }
                        expected[r * n + j] = s;
                    }
                }
            for (int nth : {1, 8}) {
                const auto sentinel = 6543.21f;
                std::vector<float> got(m * n + 32, sentinel);
                for (int ith = nth - 1; ith >= 0; --ith)
                    q.apply(x.data(), got.data() + 16, m, ith, nth);
                for (int i = 0; i < 16; ++i)
                    if (got[i] != sentinel || got[m * n + 16 + i] != sentinel)
                        return 4;
                for (int r = 0; r < m; r++)
                    if (r < 72 || r % 97 == 0 || r == m - 1)
                        for (int j = 0; j < n; ++j) {
                            int i = r * n + j;
                            float delta = std::abs(got[i + 16] - expected[i]);
                            if (!(delta <= 1e-5f)) {
                                std::fprintf(stderr,
                                             "m=%d n=%d k=%d row=%d col=%d expected=%g actual=%g\n", m, n,
                                             k, r, j, expected[i], got[i + 16]);
                                return 3;
                            }
                            worst = std::max(worst, delta);
                        }
                cases++;
            }
        }
    }
    ggml_free(ctx);
    ggml_quantize_free();
    std::printf("scalar_audit cases=%d max_abs_error=%g\n", cases, worst);
}
#endif
