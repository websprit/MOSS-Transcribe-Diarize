// Numerical checks for the paired Qwen3 decoder kernel. The oracle works
// in double precision on the original per-slot inputs. Empty cache entries
// contain NaNs so reading past the causal boundary is visible.
#include "cpu_gqa.hpp"
#include "ggml-cpu.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>
#include <cmath>
using namespace moss_cpu::gqa;
struct Trial {
    ggml_cgraph *graph;
    ggml_cplan plan;
    std::vector<uint8_t> buf;
    Trial(ggml_context *ctx, T *result, ggml_threadpool_t pool, int threads) {
        graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, result);
        plan = ggml_graph_plan(graph, threads, pool);
        buf.resize(plan.work_size);
        plan.work_data = buf.size() ? buf.data() : nullptr;
    }
    double evaluate(int repeat) {
        using Clock = std::chrono::steady_clock;
        auto start = Clock::now();
        for (int i = 0; i < repeat; i++) {
            if (ggml_graph_compute(graph, &plan) != GGML_STATUS_SUCCESS)
                std::abort();
        }
        return std::chrono::duration<double, std::micro>(Clock::now() - start).count() / repeat;
    }
};
int main(int argc, char **argv) {
    const bool bench = argc == 4 && !std::strcmp(argv[1], "--bench");
    const bool full = bench || (argc == 2 && !std::strcmp(argv[1], "--full"));
    if (!full && argc != 1) {
        std::fprintf(stderr, "Usage: moss-check-gqa [--full | --bench THREADS REPEATS]\n");
        return 2;
    }
    int threads = 2, repeat = 1;
    if (bench) {
        char *end = nullptr;
        long n = std::strtol(argv[2], &end, 10);
        if (*end || n < 1 || n > GGML_MAX_N_THREADS)
            return 2;
        threads = int(n);
        n = std::strtol(argv[3], &end, 10);
        if (*end || n < 1 || n > 1000)
            return 2;
        repeat = int(n);
        std::puts(
            "threads,slots,max_length,ggml_us,paired_us,ratio,paired_max_abs,ggml_max_abs,mean_abs_diff");
    }
    ggml_cpu_init();
    auto param = ggml_threadpool_params_default(threads);
    auto pool = ggml_threadpool_new(&param);
    double worst = 0;
    int cases = 0;
    size_t total = 0;
    for (int slots : {1, 3, 4, 8}) {
        for (int length : {1, 31, 65, 859, 1137, 1500}) {
            if (!full && (slots > 3 || length > 65))
                continue;
            ++cases;
            constexpr int heads = 8;
            int span = ((length + 63) / 64) * 64;
            int cap = span + 128;
            auto *ctx = ggml_init(
                {size_t(8 * 1024 * 1024 + 4 * cap * slots * heads * dim * sizeof(Half)), nullptr, false});
            auto *qq = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, dim, 2 * heads, 1, slots);
            auto *q = ggml_permute(ctx, qq, 0, 2, 1, 3);
            auto *mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, span, 1, 1, slots);
            auto *pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, slots);
            std::mt19937 rng(slots * 1347 + length);
            auto fuzz = [&]() { return float(int(rng() % 513) - 256) / 128; };
            for (int i = 0; i < ggml_nelements(qq); i++)
                static_cast<float *>(q->data)[i] = fuzz();
            int32_t *p = static_cast<int32_t *>(pos->data);
            for (int s = 0; s < slots; s++) {
                p[s] = std::max(0, length - 1 - (s * 59) % 251);
                for (int t = 0; t < span; t++)
                    static_cast<Half *>(mask->data)[s * span + t] =
                        ggml_fp32_to_fp16(t <= p[s] ? 0.f : -INFINITY);
            }
            auto kv = [&]() {
                auto *data = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, heads * dim, slots * cap);
                auto *x = static_cast<Half *>(data->data);
                for (int b = 0; b < slots; b++)
                    for (int t = 0; t < cap; t++)
                        for (int j = 0; j < heads * dim; j++)
                            *x++ = ggml_fp32_to_fp16(t <= p[b] ? fuzz()
                                                               : std::numeric_limits<float>::quiet_NaN());
                return ggml_view_4d(ctx, data, dim, span, heads, slots, heads * dim * sizeof(Half),
                                    dim * sizeof(Half), cap * heads * dim * sizeof(Half), 0);
            };
            T *k = kv(), *v = kv();
            // Copy the independent token-major oracle into the decoder's head-major
            // layout. Leave NaNs after the live prefix, including capacity padding.
            auto head_major = [&](T *source) {
                auto *data = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, dim, slots * heads * cap);
                auto *to = static_cast<Half *>(data->data);
                const auto *from = static_cast<const Half *>(source->data);
                for (int b = 0; b < slots; ++b)
                    for (int h = 0; h < heads; ++h)
                        for (int t = 0; t < cap; ++t)
                            std::memcpy(to + ((b * heads + h) * cap + t) * dim,
                                        from + ((b * cap + t) * heads + h) * dim, dim * sizeof(Half));
                return ggml_view_4d(ctx, data, dim, cap, heads, slots, dim * sizeof(Half),
                                    cap * dim * sizeof(Half), cap * heads * dim * sizeof(Half), 0);
            };
            Counter pairs{0};
            auto *paired = attention(ctx, q, head_major(k), head_major(v), pos, &pairs);
            auto *flash = ggml_flash_attn_ext(ctx, q, k, v, mask, 1.f / std::sqrt(float(dim)), 0.f, 0.f);
            ggml_flash_attn_ext_set_prec(flash, GGML_PREC_F32);
            Trial a(ctx, paired, pool, threads), b(ctx, flash, pool, threads);
            a.evaluate(1);
            b.evaluate(1);
            if (pairs.load() != uint64_t(slots * heads))
                return 5;
            std::vector<double> probs(length);
            double e1 = 0, e2 = 0, diff = 0;
            for (int s = 0; s < slots; s++)
                for (int h = 0; h < 2 * heads; h++) {
                    size_t at = (s * 2 * heads + h) * dim;
                    auto *query = static_cast<float *>(q->data) + at;
                    auto get = [&](T *x, int t, int d) {
                        return ggml_fp16_to_fp32(
                            static_cast<Half *>(x->data)[((s * cap + t) * heads + h / 2) * dim + d]);
                    };
                    double max_score = -INFINITY;
                    for (int t = 0; t <= p[s]; t++) {
                        double dot = 0;
                        for (int d = 0; d < dim; d++)
                            dot += double(query[d]) * get(k, t, d);
                        probs[t] = dot / std::sqrt(double(dim));
                        max_score = std::max(probs[t], max_score);
                    }
                    double norm = 0;
                    for (int t = 0; t <= p[s]; t++)
                        norm += (probs[t] = std::exp(probs[t] - max_score));
                    for (int d = 0; d < dim; d++) {
                        double z = 0;
                        for (int t = 0; t <= p[s]; t++)
                            z += probs[t] * get(v, t, d);
                        z /= norm;
                        double x = static_cast<float *>(paired->data)[at + d],
                               y = static_cast<float *>(flash->data)[at + d];
                        if (!std::isfinite(x) || !std::isfinite(y) || std::abs(x - z) > 0.00001) {
                            std::fprintf(stderr, "GQA mismatch s=%d h=%d d=%d k=%d got=%g ref=%g old=%g\n", s,
                                         h, d, length, x, z, y);
                            return 4;
                        }
                        e1 = std::max(std::abs(x - z), e1);
                        e2 = std::max(std::abs(y - z), e2);
                        diff += std::abs(x - y);
                        ++total;
                    }
                }
            worst = std::max(worst, e1);
            if (bench && length >= 859) {
                std::vector<double> w1, w2;
                for (int r = 0; r < 5; r++) {
                    if (r % 2 == 0) {
                        w1.push_back(a.evaluate(repeat));
                        w2.push_back(b.evaluate(repeat));
                    } else {
                        w2.push_back(b.evaluate(repeat));
                        w1.push_back(a.evaluate(repeat));
                    }
                }
                std::sort(w1.begin(), w1.end());
                std::sort(w2.begin(), w2.end());
                std::printf("%d,%d,%d,%.3f,%.3f,%.4f,%.8g,%.8g,%.8g\n", threads, slots, length, w2[2], w1[2],
                            w2[2] / w1[2], e1, e2, diff / (slots * heads * 2 * dim));
                std::fflush(stdout);
            }
            ggml_free(ctx);
        }
    }
    ggml_threadpool_free(pool);
    std::fprintf(bench ? stderr : stdout, "GQA_OK cases=%d values=%zu max_abs=%.9g width=%d\n", cases, total,
                 worst, width);
}
