// Numerical checks for the paired Qwen3 decoder kernel. The oracle works
// in double precision on the original per-slot inputs. Empty cache entries
// contain NaNs so reading past the causal boundary is visible.
#include "cpu_gqa.hpp"
#include "cpu_gqa_int8.hpp"
#include "cpu_verify.hpp"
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

static bool check_stride() {
    Layout layout;
    layout.capacity = 4;
    layout.active = 3;
    layout.physical = {3, 2, 0, 1};
    constexpr int heads = 8, stride = 23, extent = 27;
    const int lengths[] = {19, 1, stride};
    const int rows = layout.capacity * heads;
    std::mt19937 rng(923);
    std::vector<Half> data(rows * extent * dim + 2);
    for (auto &x : data)
        x = Half(rng());
    auto expected = data;
    for (int lane = 0; lane < layout.active; ++lane) {
        for (int head = 0; head < heads; ++head) {
            int offset = (layout.physical[lane] * heads + head) * dim;
            std::copy_n(data.data() + 1 + offset * stride, lengths[lane] * dim,
                        expected.data() + 1 + offset * extent);
        }
    }
    layout.expand(data.data() + 1, heads, stride, extent, lengths);
    return data == expected;
}

// Use distinct token IDs for the two ways to spell adjacent brackets.
// In particular, the model can emit "]", "[S" instead of "][", "S".
static bool check_format() {
    struct Vocab {
        std::vector<std::string> names{"0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
                                       "[", ".", "]", "][", "[S", ".[", "word"};
        int32_t token_to_id(const std::string &s) const {
            const auto it = std::find(names.begin(), names.end(), s);
            return it == names.end() ? -1 : int32_t(it - names.begin());
        }
        int32_t eos_id() const { return 42; }
        const std::string &token(int32_t id) const { return names.at(id); }
    } tok;
    moss_cpu::FormatDraft off(tok, 0), tags(tok, 1), time(tok, 2);
    auto check = [&](const moss_cpu::FormatDraft &format, const std::vector<int32_t> &ids,
                     const std::vector<int32_t> &expected) {
        auto d = format.propose(tok, ids);
        if (d.count != int(expected.size()) || !std::equal(expected.begin(), expected.end(), d.ids.begin()))
            return false;
        auto predictions = expected;
        predictions.push_back(tok.eos_id());
        if (d.accepted(predictions.data()) != d.count)
            return false;
        for (int j = 0; j < d.count; ++j) {
            predictions[j] = tok.eos_id();
            if (d.accepted(predictions.data()) != j)
                return false;
            predictions[j] = expected[j];
        }
        return true;
    };
    const std::vector<int32_t> first{10, 0, 11, 0, 0};
    const std::vector<int32_t> end{16, 15, 1, 0, 4, 11, 2, 8}; // word.[104.28
    return check(off, first, {}) && check(tags, first, {12, 14, 0}) &&
           check(tags, end, {13}) && check(time, end, {13, 1, 0}) &&
           check(time, {12, 14, 1, 0}, {12}) && check(time, {16, 16}, {}) &&
           check(time, {13, 2, 11, 4, 0}, {12, 14, 0}) &&
           check(time, {15, 2, 1, 11, 1, 2, 13, 2, 1}, {11}) &&
           check(time, {13, 2, 1, 11, 1, 2, 12, 14, 0, 2, 12, 16, 10}, {2}) &&
           check(time, {16, 10, 16, 10, 13, 2, 1, 11, 1, 2, 12, 14, 0, 2, 12, 16}, {10, 2}) &&
           check(time, {16, 10, 16}, {}) && check(time, {16, 10, 16, 12, 16, 10, 16}, {}) &&
           check(tags, {16, 10, 16, 10, 16}, {}) &&
           check(time, {10}, {}) && check(time, {15}, {}) && check(time, {}, {});
}

#if defined(__AVX512F__) && defined(__AVX512DQ__)
// Compare the packed reduction and register accumulators with the original
// single-time-step score and four-time-step value kernels. Exercise every
// tail, unaligned inputs and a stride larger than the head dimension.
static bool check_f16_pair() {
    std::mt19937 rng(3721);
    auto sample = [&]() { return (int(rng() % 8191) - 4095) / 1847.f; };
    constexpr int cap = 2201;
    for (int stride : {dim, dim + 5}) {
        std::vector<Half> k(1 + stride * cap), v(k.size());
        std::vector<float> q(2 * dim), scores(2 * cap), baseline(2 * cap);
        for (auto &x : q)
            x = sample();
        for (auto *array : {&k, &v})
            for (auto &x : *array)
                x = ggml_fp32_to_fp16(sample());
        for (int i = 1; i <= 41; ++i) {
            int n = i <= 40 ? i : cap;
            float expected[2 * dim]{}, actual[2 * dim], inv[2];
            auto *s = baseline.data();
            logits(q.data(), k.data() + 1, stride, n, s, s + n);
            F peaks = logits8(q.data(), k.data() + 1, stride, n, scores.data(), scores.data() + n,
                              splat(-INFINITY));
            if (std::memcmp(s, scores.data(), 2 * n * sizeof(float)))
                return false;
            softmax(s, n, inv);
            float trial[2];
            softmax(scores.data(), n, trial, peaks);
            if (std::memcmp(trial, inv, sizeof(inv)) || std::memcmp(s, scores.data(), 2 * n * sizeof(float)))
                return false;
            int t = 0;
            for (; t + 4 <= n; t += 4)
                reduce<4>(v.data() + 1 + t * stride, stride, s + t, s + n + t, expected);
            for (; t < n; ++t)
                reduce<1>(v.data() + 1 + t * stride, stride, s + t, s + n + t, expected);
            for (int j = 0; j < 2 * dim; ++j)
                expected[j] *= inv[j / dim];
            pair(q.data(), k.data() + 1, v.data() + 1, stride, n, actual, scores.data());
            if (std::memcmp(expected, actual, sizeof(expected)))
                return false;
        }
    }
    return true;
}
#endif

#ifdef MTD_VNNI_GQA
static bool check_shared_history() {
    // Every query sees one more position than the previous query. Compare
    // against separate scans including tile boundaries and short tails.
    std::mt19937 rng(733);
    constexpr int cap = 4096, pitch = 2 * dim * 8;
    constexpr int rows = moss_cpu::Draft::max_extra + 1;
    auto sample = [&]() { return (int(rng() % 2047) - 1023) / 701.f; };
    std::vector<float> q(rows * pitch), out(q.size()), expected(2 * dim), scores(2 * cap * rows);
    std::vector<Half> k(cap * dim), v(k.size());
    for (auto &x : q)
        x = sample();
    for (auto *half : {&k, &v})
        for (auto &x : *half)
            x = ggml_fp32_to_fp16(sample());
    for (int n : {1, 2, 7, 8, 15, 16, 17, 31, 32, 33, 45, 47, 48, 49, 60, 63, 64, 65, 95, 96, 97,
                  126, 127, 128, 131, 427, 1639, 2913, 3584, cap - rows + 1}) {
        for (int size = 1; size <= rows; ++size) {
            std::fill(out.begin(), out.end(), -1234.f);
            many(q.data(), pitch, k.data(), v.data(), n, size, out.data(), scores.data());
            for (int i = 0; i < size; ++i) {
                pair(q.data() + pitch * i, k.data(), v.data(), dim, n + i, expected.data(), scores.data());
                if (std::memcmp(expected.data(), out.data() + pitch * i, sizeof(float) * 2 * dim))
                    return false;
                if (out[pitch * i + 2 * dim] != -1234.f)
                    return false;
            }
        }
    }
    return true;
}
#endif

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
#ifdef MTD_VNNI_GQA
// Reuse one 32-row graph with different lane sizes and physical slot
// assignments. Poison unused slots and positions beyond the proposed tail.
static bool check_packed_graph(ggml_threadpool_t pool, int threads) {
    constexpr int heads = 8, slots = 16, span = 96, pitch = 2 * heads * dim, rows = 32;
    const int sizes[] = {4, 1, 2, 3, 4, 4, 2, 1, 3, 2, 2, 4};
    auto *ctx = ggml_init({16 * 1024 * 1024, nullptr, false});
    auto *k = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, dim, span, heads, slots);
    auto *v = ggml_dup_tensor(ctx, k);
    auto *q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, dim, 1, heads * 2, rows);
    auto *pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, rows);
    auto *p = static_cast<int32_t *>(pos->data);
    auto *queries = static_cast<float *>(q->data);
    std::mt19937 rng(717);
    auto sample = [&]() { return float(int(rng() % 1025) - 512) / 301.f; };
    std::generate_n(queries, rows * pitch, sample);
    Verify verify(slots, true);
    auto &layout = verify.layout;
    auto *out = verify.attention(ctx, q, k, v, pos);
    Trial trial(ctx, out, pool, threads);
    std::vector<float> expected(rows * pitch), scores(span * 2);
    for (int pass = 0; pass < 2; ++pass) {
        for (auto *t : {k, v})
            std::fill_n(static_cast<Half *>(t->data), ggml_nelements(t), ggml_fp32_to_fp16(NAN));
        int at = 0;
        layout.active = int(sizeof(sizes) / sizeof(*sizes));
        for (int lane = 0; lane < layout.active; ++lane) {
            const int count = sizes[pass ? layout.active - 1 - lane : lane];
            const int slot = (lane * 7 + pass + 5) % slots;
            const int first = (lane * 31 + pass * 18) % (span - count + 1);
            layout.physical[lane] = slot;
            layout.begin[lane] = at;
            for (int r = 0; r < count; ++r) {
                layout.owner[at + r] = lane;
                p[at + r] = first + r;
            }
            for (int h = 0; h < heads; ++h) {
                const auto offset = (slot * heads + h) * span * dim;
                auto *keys = static_cast<Half *>(k->data) + offset;
                auto *values = static_cast<Half *>(v->data) + offset;
                for (auto *data : {keys, values})
                    std::generate_n(data, (first + count) * dim, [&]() { return ggml_fp32_to_fp16(sample()); });
                for (int r = 0; r < count; ++r) {
                    const int index = (at + r) * pitch + 2 * dim * h;
                    pair(queries + index, keys, values, dim, first + r + 1, expected.data() + index,
                         scores.data());
                }
            }
            at += count;
        }
        layout.begin[layout.active] = at;
        GGML_ASSERT(at == rows);
        for (bool share : {false, true}) {
            layout.share = share;
            layout.pairs.store(0);
            trial.evaluate(1);
            if (layout.pairs.load() != rows * heads ||
                std::memcmp(out->data, expected.data(), expected.size() * sizeof(float))) {
                ggml_free(ctx);
                return false;
            }
        }
    }
    ggml_free(ctx);
    return true;
}

// Each value block has 16 scales. Keep the multiplication and FMA order
// bit-exact for every possible tail, including a reused partial block.
static bool check_value_scales() {
    using namespace moss_cpu::gqa::compact;
    constexpr int count = 3 * group;
    Values data[3]{};
    std::mt19937 rng(71436);
    for (auto &block : data) {
        for (auto &s : block.scales)
            s = (rng() % 4096) / 3451.f;
        for (auto &row : block.data)
            for (auto &x : row)
                x = int(rng() % 255) - 127;
    }
    for (int n = 1; n <= count; ++n) {
        std::vector<float> weights(2 * n);
        for (auto &x : weights)
            x = (rng() % 1024) / 1031.f;
        float actual[2 * dim], expected[2 * dim]{};
        reduce8(data, n, weights.data(), weights.data() + n, actual);
        for (int i = 0; i < n; ++i) {
            const auto &block = data[i / group];
            for (int h = 0; h < 2; ++h) {
                float weight = weights[n * h + i] * block.scales[i % group];
                for (int j = 0; j < dim; ++j) {
                    auto &value = expected[dim * h + j];
                    value = std::fma(float(block.data[i % group][j]), weight, value);
                }
            }
        }
        if (std::memcmp(actual, expected, sizeof(actual)))
            return false;
    }
    return true;
}
#endif
// Independent scalar quantizer, FP64 softmax and accumulation. Exercise
// 16-position tails, mixed lengths, slot moves, shorter refills and zeros.
static int check_vnni_gqa() {
#ifndef MTD_VNNI_GQA
    std::fprintf(stderr, "VNNI GQA requires AVX-512 VNNI\n");
    return 3;
#else
    ggml_cpu_init();
    if (!check_value_scales()) {
        std::fprintf(stderr, "VNNI GQA value reduction differs from sequential FP32 FMA\n");
        return 6;
    }
    constexpr int heads = 8, stride = heads * dim;
    std::mt19937 rng(27516);
    auto fuzz = [&]() { return (int(rng() % 4095) - 2047) / 1024.f; };
    auto quant = [](float *x) {
        float a = 0;
        for (int i = 0; i < dim; ++i)
            a = std::max(a, std::abs(x[i]));
        if (a != 0)
            for (int i = 0; i < dim; ++i)
                x[i] = std::nearbyint(x[i] * (127.f / a)) * (a / 127.f);
    };
    struct Slot {
        std::vector<float> k, v;
        int length;
    };
    double worst = 0;
    int cases = 0;
    size_t values = 0;
    auto params = ggml_threadpool_params_default(3);
    auto *pool = ggml_threadpool_new(&params);
    for (int slots : {1, 3, 8})
        for (int n : {1, 15, 16, 31, 64, 513, 1137, 2200}) {
            int cap = n + 16;
            auto *ctx = ggml_init({size_t(16 * 1024 * 1024), nullptr, false});
            auto *key = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, dim, cap * heads);
            auto *val = ggml_dup_tensor(ctx, key);
            auto *queries = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, dim, heads * 2, 1, slots);
            auto *q = ggml_permute(ctx, queries, 0, 2, 1, 3);
            auto *k = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dim, heads, slots);
            auto *v = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, stride, slots);
            auto *pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, slots);
            Compact history(1, slots, cap);
            auto *result = history.attention(ctx, 0, q, k, v, pos);
            Trial graph(ctx, result, pool, 3);
            std::vector<Slot> truth(slots);
            uint64_t written = 0;
            auto refill = [&](int s, int size) {
                auto &t = truth[s];
                t.length = size;
                auto fill = [&](T *dst, std::vector<float> &data) {
                    data.resize(size * stride);
                    auto *out = static_cast<Half *>(dst->data);
                    std::fill(out, out + cap * stride, ggml_fp32_to_fp16(NAN));
                    for (int a = 0; a < size; ++a)
                        for (int h = 0; h < heads; ++h) {
                            float *row = data.data() + a * stride + h * dim;
                            for (int j = 0; j < dim; ++j) {
                                row[j] = h ? fuzz() : 0;
                                out[(h * cap + a) * dim + j] = ggml_fp32_to_fp16(row[j]);
                            }
                            quant(row);
                        }
                };
                fill(key, t.k);
                fill(val, t.v);
                history.prefix(0, s, key, val, cap, size);
                written += size * heads;
            };
            for (int s = 0; s < slots; ++s)
                refill(s, std::max(1, n - 37 * s));
            for (int iteration = 0; iteration < 3; ++iteration) {
                if (iteration == 1 && slots > 1) {
                    history.move(0, slots - 1);
                    std::swap(truth[0], truth.back());
                }
                if (iteration == 2)
                    refill(slots - 1, 1);
                for (auto *input : {q, k, v}) {
                    auto *x = static_cast<float *>(input->data);
                    for (int i = 0; i < ggml_nelements(input); ++i)
                        x[i] = i < dim ? 0 : fuzz();
                }
                for (int s = 0; s < slots; ++s)
                    static_cast<int32_t *>(pos->data)[s] = truth[s].length;
                graph.evaluate(1);
                for (int s = 0; s < slots; ++s) {
                    Slot &t = truth[s];
                    auto append = [&](T *src, std::vector<float> &data) {
                        auto *in = static_cast<const float *>(src->data) + s * stride;
                        data.insert(data.end(), in, in + stride);
                        for (int h = 0; h < heads; ++h)
                            quant(data.data() + t.length * stride + h * dim);
                    };
                    append(k, t.k);
                    append(v, t.v);
                    ++t.length;
                    for (int h = 0; h < 2 * heads; ++h) {
                        const int at = (s * heads * 2 + h) * dim;
                        auto *query = static_cast<float *>(q->data) + at;
                        quant(query);
                        std::vector<double> scores(t.length);
                        for (int i = 0; i < t.length; ++i) {
                            const auto *row = t.k.data() + i * stride + (h / 2) * dim;
                            double dot = 0;
                            for (int j = 0; j < dim; ++j)
                                dot += double(row[j]) * query[j];
                            scores[i] = dot / std::sqrt(double(dim));
                        }
                        double m = *std::max_element(scores.begin(), scores.end()), denom = 0;
                        double expected[dim]{};
                        for (int i = 0; i < t.length; ++i) {
                            double p = std::exp(scores[i] - m);
                            denom += p;
                            const auto *row = t.v.data() + i * stride + (h / 2) * dim;
                            for (int j = 0; j < dim; ++j)
                                expected[j] += p * row[j];
                        }
                        for (int j = 0; j < dim; ++j) {
                            double delta =
                                std::abs(expected[j] / denom - static_cast<float *>(result->data)[at + j]);
                            if (!std::isfinite(delta) || delta > 2.e-5)
                                return 4;
                            worst = std::max(worst, delta);
                            ++values;
                        }
                    }
                }
                if (history.prefix_count() != written ||
                    history.count() != uint64_t((iteration + 1) * slots * heads))
                    return 5;
                ++cases;
            }
            ggml_free(ctx);
        }
    ggml_threadpool_free(pool);
    std::printf("VNNI_GQA_OK cases=%d values=%zu max_abs=%.9g\n", cases, values, worst);
    return 0;
#endif
}

int main(int argc, char **argv) {
    if (!check_stride()) {
        std::fprintf(stderr, "KV stride expansion corrupted the cache\n");
        return 12;
    }
    if (!check_format()) {
        std::fprintf(stderr, "Greedy format proposal or rejection failed\n");
        return 10;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--check-vnni-gqa"))
        return check_vnni_gqa();
    const bool bench = argc == 4 && !std::strcmp(argv[1], "--bench");
    const bool full = bench || (argc == 2 && !std::strcmp(argv[1], "--full"));
    if (!full && argc != 1) {
        std::fprintf(stderr, "Usage: moss-check-gqa [--full | --check-vnni-gqa | --bench THREADS REPEATS]\n");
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
        std::puts("threads,slots,max_length,ggml_us,paired_us,ratio,paired_max_abs,ggml_max_abs,mean_abs_diff");
    }
    ggml_cpu_init();
#if defined(__AVX512F__) && defined(__AVX512DQ__)
#ifdef MTD_VNNI_GQA
    if (!check_shared_history()) {
        std::fprintf(stderr, "Shared history differs from independent causal queries\n");
        return 9;
    }
#endif
    if (!check_f16_pair()) {
        std::fprintf(stderr, "F16 GQA differs from the unblocked FP32 reduction\n");
        return 7;
    }
#endif
    auto param = ggml_threadpool_params_default(threads);
    auto pool = ggml_threadpool_new(&param);
#ifdef MTD_VNNI_GQA
    if (!check_packed_graph(pool, threads)) {
        ggml_threadpool_free(pool);
        std::fprintf(stderr, "Inconsistent packed verification layout\n");
        return 11;
    }
    if (!bench)
        std::puts("VERIFY_GQA_OK exact=1");
#endif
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
                            *x++ =
                                ggml_fp32_to_fp16(t <= p[b] ? fuzz() : std::numeric_limits<float>::quiet_NaN());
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
