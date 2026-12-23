// Exercise the actual production packing, tile operations, tails and scaling.
// The expected result is computed independently from dense, unpermuted rows.
#include "amx_projection.hpp"
#include "amx_attention.hpp"
#include "cpu_gelu.hpp"
#include "ggml-cpu.h"
#include <cstdio>
#include <random>
#include <limits>
#include <vector>

#ifndef MTD_AMX_AVAILABLE
int main() {
    std::fprintf(stderr, "AMX support is absent from this build.\n");
    return 3;
}
#else
using namespace mtd_cpu::tiles;
static bool test_softmax() {
    std::mt19937 rng(482);
    int cases = 0;
    for (int n : {1, 32, 33, 224, 255, 256, 257, 511, 1024, 1500, 1638, 2944, 8191}) {
        int padded = (n + 31) / 32 * 32;
        for (float scale : {0.f, 0.003f, 0.1f}) {
            std::vector<float> scores(padded, -std::numeric_limits<float>::infinity());
            for (int i = 0; i < n; ++i)
                scores[i] = scale * (int(rng() % 4097) - 2048);
            auto ref = scores;
            float largest = *std::max_element(ref.begin(), ref.end());
            double expected = ggml_vec_soft_max_f32(padded, ref.data(), ref.data(), largest);
            double got = exp_scores(scores.data(), padded, largest);
            if (expected != got || std::memcmp(scores.data(), ref.data(), padded * sizeof(float)))
                return false;
            ++cases;
        }
    }
    std::printf("AMX_SOFTMAX_OK cases=%d exact=1\n", cases);
    return true;
}

static float round_bf(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    const auto low = u & 65535;
    if (low > 32768 || (low == 32768 && (u & 65536)))
        u += 65536;
    u &= 0xffff0000u;
    std::memcpy(&x, &u, 4);
    return x;
}

static float reference(Format f, const float *a, const float *w, int k) {
    float sum = 0;
    if (f == Format::bf16) {
        for (int i = 0; i < k; i += 32) {
            float totals[2]{};
            for (int l = i; l < i + 32; ++l)
                totals[l % 2] = std::fma(round_bf(a[l]), round_bf(w[l]), totals[l % 2]);
            sum += totals[0] + totals[1];
        }
    } else {
        int length = f == Format::int8g ? 256 : k;
        for (int i = 0; i < k; i += length) {
            float am = 0, wm = 0;
            for (int l = i; l < i + length; ++l) {
                am = std::max(std::abs(a[l]), am);
                wm = std::max(std::abs(w[l]), wm);
            }
            if (am == 0 || wm == 0)
                continue;
            float as = am / 127.f, ws = wm / 127.f;
            int acc = 0;
            for (int l = i; l < i + length; ++l) {
                acc += int(std::nearbyint(a[l] * (1.f / as))) * int(std::nearbyint(w[l] * (1.f / ws)));
            }
            sum = std::fma(float(acc), as * ws, sum);
        }
    }
    return sum;
}
// Reference operates on dense, unpacked values. It shares neither tile
// packing nor ggml's vectorized softmax with the implementation under test.
static bool test_attention(bool full) {
    std::mt19937 rng(756);
    double max_abs = 0;
    size_t checked = 0;
    int cases = 0;
    for (int t : {1, 31, 32, 33, 65, 1500}) {
        if (!full && t > 33)
            break;
        const int heads = t == 1500 ? 1 : 2;
        const int batches = t == 33 ? 2 : 1;
        auto *ctx = ggml_init({8 * 1024 * 1024, nullptr, false});
        auto source = [&]() {
            auto *tensor = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 64, heads, t, batches);
            float *ptr = static_cast<float *>(tensor->data);
            for (int i = 0; i < ggml_nelements(tensor); ++i) {
                // Exact binary fractions keep reference scores reproducible.
                ptr[i] = float(int(rng() % 33) - 16) / 16.f;
            }
            return ggml_permute(ctx, tensor, 0, 2, 1, 3);
        };
        auto *q = source(), *k = source(), *v = source();
        auto *gf = ggml_new_graph(ctx);
        Attention a;
        auto *key = k;
        if (t == 33 || t == 1500) {
            // Middle third of a fused QKV allocation. Poison the unused
            // regions so a contiguous load across frames cannot pass.
            auto *fused = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3 * heads * 64, t * batches);
            auto *data = static_cast<float *>(fused->data);
            std::fill_n(data, ggml_nelements(fused), NAN);
            for (int i = 0; i < t * batches; ++i)
                std::memcpy(data + (3 * i + 1) * heads * 64, static_cast<float *>(k->data) + i * heads * 64,
                            heads * 64 * sizeof(float));
            key = ggml_view_4d(ctx, fused, 64, t, heads, batches, fused->nb[1], 64 * sizeof(float),
                               t * fused->nb[1], heads * 64 * sizeof(float));
        }
        auto *dst = a.attention(ctx, q, key, v);
        ggml_build_forward_expand(gf, dst);
        if (ggml_graph_compute_with_ctx(ctx, gf, t == 1500 ? 1 : 2) != GGML_STATUS_SUCCESS ||
            a.count() != uint64_t(heads * batches))
            return false;
        std::vector<double> logits(t);
        for (int b = 0; b < batches; b++)
            for (int h = 0; h < heads; h++) {
                auto at = [&](ggml_tensor *x, int time, int j) {
                    return static_cast<float *>(x->data)[((b * t + time) * heads + h) * 64 + j];
                };
                for (int r = 0; r < t; ++r) {
                    if (t > 65 && r > 1 && r < t - 2 && r % 137)
                        continue;
                    double peak = -std::numeric_limits<double>::infinity();
                    for (int i = 0; i < t; ++i) {
                        double sum = 0;
                        for (int d = 0; d < 64; ++d)
                            sum += at(q, r, d) * at(k, i, d);
                        logits[i] = sum / 8;
                        peak = std::max(peak, logits[i]);
                    }
                    double total = 0;
                    for (auto &score : logits) {
                        score = std::exp(score - peak);
                        total += score;
                    }
                    for (auto &score : logits)
                        score = round_bf(float(score / total));
                    for (int d = 0; d < 64; ++d) {
                        double ref = 0;
                        for (int i = 0; i < t; ++i)
                            ref += logits[i] * at(v, i, d);
                        double diff = std::abs(ref - at(dst, r, d));
                        if (!std::isfinite(diff) || diff > 5.e-4) {
                            std::fprintf(stderr, "attention mismatch t=%d r=%d d=%d expected=%.9g got=%.9g\n",
                                         t, r, d, ref, at(dst, r, d));
                            return false;
                        }
                        max_abs = std::max(max_abs, diff);
                        ++checked;
                    }
                }
            }
        ++cases;
        ggml_free(ctx);
    }
    std::printf("AMX_ATTN_OK engine=%s cases=%d values=%zu max_abs=%.9g\n", engine, cases, checked, max_abs);
    return true;
}
static bool test_causal(bool full) {
    std::mt19937 rng(909);
    constexpr int d = 128, kv = 2, nh = 2 * kv;
    const float scale = 1.f / std::sqrt(float(d));
    double worst = 0;
    int cases = 0, checked = 0;
    for (int t : {1, 31, 32, 33, 65, 347}) {
        if (!full && t > 33)
            break;
        for (bool by_head : {false, true}) {
            int past = t == 347 ? 512 : (t % 2 ? 0 : 17);
            int length = past + t, cap = length + 79;
            auto *ctx = ggml_init({8 * 1024 * 1024, nullptr, false});
            auto *pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, t);
            auto *queries = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d, nh, t);
            auto *q = ggml_permute(ctx, queries, 0, 2, 1, 3);
            auto *x = static_cast<float *>(queries->data);
            auto sample = [&]() { return float(int(rng() % 33) - 16) / 16.f; };
            for (int i = 0; i < t; ++i)
                static_cast<int32_t *>(pos->data)[i] = past + i;
            for (int i = 0; i < t * nh * d; ++i)
                x[i] = sample();
            std::vector<float> keys(length * kv * d), values(length * kv * d);
            auto cache = [&](std::vector<float> &ref) {
                auto *a = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, d, cap * kv);
                auto *p = static_cast<ggml_fp16_t *>(a->data);
                std::fill_n(p, cap * kv * d, ggml_fp32_to_fp16(NAN));
                for (int i = 0; i < length; ++i)
                    for (int h = 0; h < kv; ++h)
                        for (int j = 0; j < d; ++j) {
                            float s = sample();
                            ref[(i * kv + h) * d + j] = s;
                            p[(by_head ? h * cap + i : i * kv + h) * d + j] = ggml_fp32_to_fp16(s);
                        }
                size_t bytes = d * sizeof(ggml_fp16_t);
                return ggml_view_4d(ctx, a, d, cap, kv, 1, (by_head ? 1 : kv) * bytes,
                                    (by_head ? cap : 1) * bytes, cap * kv * bytes, 0);
            };
            auto *k = cache(keys), *v = cache(values);
            Attention a;
            auto *dst = a.prompt(ctx, q, k, v, pos);
            auto *g = ggml_new_graph(ctx);
            ggml_build_forward_expand(g, dst);
            if (ggml_graph_compute_with_ctx(ctx, g, by_head ? 3 : 1) != GGML_STATUS_SUCCESS ||
                a.count() != nh || a.query_rows() != uint64_t(nh * t))
                return false;
            auto *out = static_cast<const float *>(dst->data);
            for (int r = 0; r < t; ++r) {
                if (t > 65 && r >= 2 && r < t - 2 && r % 31)
                    continue;
                for (int h = 0; h < nh; ++h) {
                    std::vector<double> logits(past + r + 1);
                    for (int i = 0; i <= past + r; ++i)
                        for (int j = 0; j < d; ++j)
                            logits[i] += double(round_bf(x[(r * nh + h) * d + j] * scale)) *
                                         keys[(i * kv + h / 2) * d + j];
                    double sum = 0;
                    for (double &s : logits)
                        sum += (s = std::exp(s));
                    for (double &s : logits)
                        s = round_bf(float(s / sum));
                    for (int j = 0; j < d; ++j) {
                        double expected = 0;
                        for (int i = 0; i <= past + r; ++i)
                            expected += logits[i] * values[(i * kv + h / 2) * d + j];
                        double diff = std::abs(expected - out[(r * nh + h) * d + j]);
                        if (!std::isfinite(diff) || diff > 5.e-4)
                            return false;
                        worst = std::max(worst, diff);
                        ++checked;
                    }
                }
            }
            ggml_free(ctx);
            ++cases;
        }
    }
    std::printf("AMX_CAUSAL_OK engine=%s cases=%d values=%d max_abs=%.9g\n", engine, cases, checked, worst);
    return true;
}
#ifdef __AVX512F__
static bool test_fused_pack(Projection &matrix) {
    auto *ctx = ggml_init({8 * 1024 * 1024, nullptr, false});
    constexpr int rows = 33;
    const int width = matrix.inputs();
    auto *src = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, rows);
    auto *bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, width);
    for (int i = 0; i < width * rows; ++i)
        static_cast<float *>(src->data)[i] = ((i * 47) % 4093 - 2046) / 512.f;
    for (int i = 0; i < width; ++i)
        static_cast<float *>(bias->data)[i] = ((i * 3) % 251 - 125) / 128.f;
    moss_cpu::BiasGelu fn;
    moss_cpu::BiasGelu::Packed fused{&fn, &matrix};
    auto *plain = matrix.project(ctx, fn.activate(ctx, src, bias));
    auto *packed = fused.project(ctx, src, bias);
    auto *gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, plain);
    ggml_build_forward_expand(gf, packed);
    bool ok = ggml_graph_compute_with_ctx(ctx, gf, 3) == GGML_STATUS_SUCCESS && fn.count() == 2 * rows &&
              ggml_are_same_shape(plain, packed) &&
              std::memcmp(plain->data, packed->data, ggml_nbytes(plain)) == 0;
    ggml_free(ctx);
    return ok;
}
#endif
int main(int argc, char **argv) {
    if (argc > 2 || (argc == 2 && std::strcmp(argv[1], "--full")))
        return 2;
    if (!request_permission()) {
        std::fprintf(stderr, "Missing AMX features or Linux XSTATE permission for tile data\n");
        return 3;
    }
    std::printf("AMX_CHECK engine=%s permission=ok\n", engine);
    std::fflush(stdout);
    ggml_cpu_init();
    if (!test_softmax())
        return 9;
    auto *ctx = ggml_init({16 * 1024 * 1024, nullptr, false});
    std::mt19937 rng(1257);
    const bool full = argc > 1;
    const int n = 64;
    const int ks[] = {512, 1024, 2048, 3072, 4096};
    const int ms[] = {1, 31, 32, 33, 65, 347, 512, 859, 1500};
    int cases = 0;
    size_t checked = 0;
    float worst = 0.f;
    for (int k : ks) {
        if (!full && k > 512)
            break;
        ggml_type tt = k == 512 || k == 1024 || k == 4096 ? GGML_TYPE_Q8_0 : GGML_TYPE_Q4_0;
        auto *w = ggml_new_tensor_2d(ctx, tt, k, n);
        std::vector<float> src(k * n), dequant(k * n);
        for (auto &x : src)
            x = float(int(rng() % 20001) - 10000) * 0.0001f;
        for (int j = 0; j < k; ++j) {
            src[j] = 0.f;
            src[k + j] = 1.f;
            src[2 * k + j] = j % 2 ? 1.f : -1.f;
            src[3 * k + j] = j < k / 2 ? 0.f : 1.f;
        }
        ggml_quantize_chunk(tt, src.data(), w->data, 0, n, k, nullptr);
        ggml_get_type_traits(tt)->to_float(w->data, dequant.data(), n * k);
        for (auto type : {Format::int8, Format::int8g, Format::bf16}) {
            Projection projection(w, type);
#ifdef __AVX512F__
            if ((k == 512 || k == 4096) && !test_fused_pack(projection)) {
                std::fprintf(stderr, "AMX fused activation packing differs from separate execution\n");
                return 9;
            }
#endif
            for (int m : ms) {
                if (!full && m > 33)
                    break;
                std::vector<float> input(m * k);
                for (auto &x : input)
                    x = float(int(rng() % 8193) - 4096) / 4096.f;
                for (int i = 0; i < k; ++i) {
                    input[i] = (m == 1 ? 1.f : 0.f);
                    if (m > 1)
                        input[k + i] = -1.f;
                    if (m > 2)
                        input[2 * k + i] = i % 2 ? 1.f : -1.f;
                    if (m > 3)
                        input[3 * k + i] = i < 256 ? 0.f : 0.05f;
                }
                std::vector<float> scratch(projection.scratch(m) + 32, -987.f);
                std::vector<float> output(m * n + 32, std::numeric_limits<float>::quiet_NaN());
                int threads = (m == 32 || m == 1) ? 1 : 8;
                for (int t = threads - 1; t >= 0; --t)
                    projection.pack(input.data(), scratch.data(), m, t, threads);
                for (int t = 0; t < threads; ++t)
                    projection.apply(scratch.data(), output.data(), m, t, threads);
                for (int r = 0; r < m; ++r) {
                    for (int c = 0; c < n; ++c) {
                        const float value = output[r * n + c];
                        if (!std::isfinite(value))
                            return 4;
                        if (m > 65 && r > 3 && r + 3 < m && r % 127)
                            continue;
                        const float ref = reference(type, input.data() + r * k, dequant.data() + c * k, k);
                        float diff = std::abs(ref - value);
                        if (diff > 1.e-5f || !std::isfinite(ref)) {
                            std::fprintf(stderr,
                                         "disagreement type=%d m=%d k=%d r=%d c=%d ref=%.9g result=%.9g\n",
                                         int(type), m, k, r, c, ref, value);
                            return 5;
                        }
                        worst = std::max(worst, diff);
                        ++checked;
                    }
                }
                for (int i = 0; i < 32; ++i)
                    if (!std::isnan(output[m * n + i]) || scratch[projection.scratch(m) + i] != -987.f)
                        return 6;
                ++cases;
            }
        }
    }
    ggml_free(ctx);
    if (!test_attention(full))
        return 7;
    if (!test_causal(full))
        return 8;
    ggml_quantize_free();
    std::printf("AMX_OK engine=%s cases=%d values=%zu max_abs=%.9g\n", engine, cases, checked, worst);
    return 0;
}
#endif
