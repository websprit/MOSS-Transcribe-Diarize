// Measure a Qwen3 gate+up projection or a Whisper encoder block.
// Both use synthetic inputs. Neither measures end-to-end ASR.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "encoder_i8.hpp"
#include "encoder_attention.hpp"
#include "amx_projection.hpp"
#include "amx_attention.hpp"
#include "cpu_vnni.hpp"
#include "cpu_gelu.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

constexpr int k = 1024;
constexpr int gate_dim = 6144;
using Clock = std::chrono::steady_clock;

static const char *layout = "CPU_REPACK";

static ggml_backend_buffer_type_t repack_type(ggml_backend_t cpu) {
    auto device = ggml_backend_get_device(cpu);
    auto reg = ggml_backend_dev_backend_reg(device);
    auto get = reinterpret_cast<ggml_backend_dev_get_extra_bufts_t>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts"));
    for (auto p = get ? get(device) : nullptr; p && *p; ++p) {
        if (std::strcmp(ggml_backend_buft_name(*p), layout) == 0)
            return *p;
    }
    return nullptr;
}

static void bench(ggml_backend_t cpu, ggml_type type, const std::vector<unsigned char> &data,
                  const std::vector<float> &input, int batch, bool packed, int repeats,
                  std::vector<float> &ref, const char *tiles = nullptr, int n = gate_dim) {
    auto buft = packed && !tiles ? repack_type(cpu) : ggml_backend_get_default_buffer_type(cpu);
    if (!buft)
        return;
    auto weights = ggml_init({64 * 1024, nullptr, true});
    auto w = ggml_new_tensor_2d(weights, type, k, n);
    ggml_set_name(w, n == gate_dim ? "gate_up" : "token_embd");
    auto wb = ggml_backend_alloc_ctx_tensors_from_buft(weights, buft);
    if (!wb)
        throw std::runtime_error("alloc weight");
    if (packed && !tiles && !w->extra) {
        ggml_backend_buffer_free(wb);
        ggml_free(weights);
        return;
    }
    if (ggml_nbytes(w) % data.size() != 0)
        throw std::runtime_error("invalid projection size");
    if (packed && ggml_nbytes(w) > data.size()) {
        std::vector<unsigned char> full(ggml_nbytes(w));
        for (size_t j = 0; j < full.size(); j += data.size())
            std::memcpy(full.data() + j, data.data(), data.size());
        ggml_backend_tensor_set(w, full.data(), 0, full.size());
    } else {
        for (size_t j = 0; j < ggml_nbytes(w); j += data.size())
            ggml_backend_tensor_set(w, data.data(), j, data.size());
    }
    auto ctx = ggml_init({2 * 1024 * 1024, nullptr, true});
    auto x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, batch);
    ggml_tensor *y = nullptr;
#ifdef MTD_AMX_AVAILABLE
    std::unique_ptr<mtd_cpu::tiles::Projection> projection;
    if (tiles) {
        projection = std::make_unique<mtd_cpu::tiles::Projection>(w, mtd_cpu::tiles::format(tiles));
        y = projection->project(ctx, x);
    }
#endif
    if (!y)
        y = ggml_mul_mat(ctx, w, x);
    auto g = ggml_new_graph(ctx);
    ggml_build_forward_expand(g, y);
    auto mem = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    if (!mem || !ggml_backend_supports_op(cpu, y))
        throw std::runtime_error("unsupported graph");
    ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
    auto run = [&]() {
        if (ggml_backend_graph_compute(cpu, g) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("graph failed");
        }
    };
    run();
    std::vector<double> timings;
    // Keep each measurement long enough to expose scheduling noise.
    int loops = n == gate_dim ? std::max(1, 12 / batch) : 1;
    for (int r = 0; r < repeats; ++r) {
        auto t = Clock::now();
        for (int i = 0; i < loops; ++i)
            run();
        double ms = std::chrono::duration<double, std::milli>(Clock::now() - t).count();
        timings.push_back(ms / loops);
    }
    std::sort(timings.begin(), timings.end());
    std::vector<float> actual(n * batch);
    ggml_backend_tensor_get(y, actual.data(), 0, ggml_nbytes(y));
    if (!packed)
        ref = actual;
    double error = 0, magnitude = 0;
    for (size_t j = 0; j < actual.size(); ++j) {
        const double d = actual[j] - ref.at(j);
        error += d * d;
        magnitude += double(ref[j]) * ref[j];
    }
    if (!std::isfinite(error) || !(magnitude > 0))
        throw std::runtime_error("invalid result");
    double median = (timings[(repeats - 1) / 2] + timings[repeats / 2]) / 2;
    std::printf("%s,%d,%d,%.5f,%.5f,%.5f,%.5f,%.7f\n", tiles ? tiles : ggml_type_name(type), packed ? 1 : 0,
                batch, timings.front(), median, timings.back(), median / batch, std::sqrt(error / magnitude));
    std::fflush(stdout);
    ggml_backend_buffer_free(mem);
    ggml_free(ctx);
    ggml_backend_buffer_free(wb);
    ggml_free(weights);
}

// One representative Whisper encoder block at the actual 30 s shape.
// Only the graph computation is timed. No model assets, language decoding,
// convolutional stem, or audio are used. The optional W7A8 run requantizes
// the same Q8_0 weights and compares to the canonical Q8_0 output.
static void encoder_block(ggml_backend_t cpu, ggml_type type, bool packed, int repeats,
                          const std::vector<float> &samples, std::vector<float> &ref, bool integer = false,
                          bool by_head = false, const char *tiles = nullptr, bool amx_attn = false) {
    constexpr int d = 1024, frames = 1500, heads = 16, hd = d / heads;
    auto buft = packed && !integer && !tiles ? repack_type(cpu) : ggml_backend_get_default_buffer_type(cpu);
    if (!buft)
        return;
    auto wc = ggml_init({65536, nullptr, true});
    auto matrix = [&](const char *name, int cols, int rows) {
        auto w = ggml_new_tensor_2d(wc, type, cols, rows);
        ggml_set_name(w, name);
        return w;
    };
    auto qkv = matrix("qkv", d, 3 * d);
    auto proj = matrix("output", d, d);
    auto up = matrix("fc1", d, 4 * d);
    auto down = matrix("fc2", 4 * d, d);
    auto wb = ggml_backend_alloc_ctx_tensors_from_buft(wc, buft);
    if (!wb)
        throw std::runtime_error("weight allocation failed");
    std::mt19937 rng(123);
    std::normal_distribution<float> norm(0, 0.02f);
    for (auto w : {qkv, proj, up, down}) {
        if (packed && !integer && !tiles && !w->extra) {
            ggml_backend_buffer_free(wb);
            ggml_free(wc);
            return;
        }
        std::vector<float> fp(ggml_nelements(w));
        for (auto &x : fp)
            x = norm(rng);
        std::vector<unsigned char> bytes(ggml_nbytes(w));
        if (ggml_quantize_chunk(type, fp.data(), bytes.data(), 0, w->ne[1], w->ne[0], nullptr) !=
            bytes.size())
            throw std::runtime_error("weight quantization failed");
        ggml_backend_tensor_set(w, bytes.data(), 0, bytes.size());
    }
    auto ctx = ggml_init({2 * 1024 * 1024, nullptr, true});
    auto input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, frames);
    auto scale = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d);
    auto bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d);
    auto bias_up = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4 * d);
    for (auto t : {input, scale, bias, bias_up})
        ggml_set_input(t);
    auto ln = [&](ggml_tensor *x) {
        return ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, x, 1e-5f), scale), bias);
    };
#ifdef MTD_INT8_AVAILABLE
    std::unordered_map<ggml_tensor *, mtd_cpu::Int8Projection> dense;
    if (integer) {
        for (auto w : {qkv, proj, up, down})
            dense.try_emplace(w, w);
    }
#endif
#ifdef MTD_AMX_AVAILABLE
    std::unordered_map<ggml_tensor *, mtd_cpu::tiles::Projection> tile_map;
    if (tiles)
        for (auto w : {qkv, proj, up, down})
            tile_map.try_emplace(w, w, mtd_cpu::tiles::format(tiles));
#endif
    auto project = [&](ggml_tensor *w, ggml_tensor *x) {
#ifdef MTD_AMX_AVAILABLE
        if (tiles)
            return tile_map.at(w).project(ctx, x);
#endif
#ifdef MTD_INT8_AVAILABLE
        if (integer)
            return dense.at(w).project(ctx, x);
#endif
        auto op = ggml_mul_mat(ctx, w, x);
        if (!ggml_backend_supports_op(cpu, op))
            throw std::runtime_error("unsupported encoder matmul");
        return op;
    };
    auto fused = project(qkv, ln(input));
    auto view = [&](int idx) {
        return ggml_view_2d(ctx, fused, d, frames, fused->nb[1], idx * d * sizeof(float));
    };
    auto split = [&](ggml_tensor *x) {
        return ggml_permute(ctx, ggml_reshape_4d(ctx, x, hd, heads, frames, 1), 0, 2, 1, 3);
    };
    auto q = split(ggml_add(ctx, view(0), bias));
    auto key = split(amx_attn ? ggml_cont(ctx, view(1)) : ggml_cast(ctx, view(1), GGML_TYPE_F16));
    auto vb = ggml_add(ctx, view(2), bias);
    auto val = split(amx_attn ? vb : ggml_cast(ctx, vb, GGML_TYPE_F16));
    ggml_tensor *attn;
#ifdef MTD_AMX_AVAILABLE
    mtd_cpu::tiles::Attention tiled_attention;
    if (amx_attn)
        attn = tiled_attention.attention(ctx, q, key, val);
    else
#endif
#ifdef MTD_HEAD_ATTN_AVAILABLE
        if (by_head)
        attn = mt_fa::attention(ctx, q, key, val);
    else
#endif
        attn = ggml_flash_attn_ext(ctx, q, key, val, nullptr, 1.f / std::sqrt(float(hd)), 0.f, 0.f);
    if (!ggml_backend_supports_op(cpu, attn))
        throw std::runtime_error("unsupported flash attention");
    auto map = project(proj, ggml_reshape_2d(ctx, attn, d, frames));
    auto residual = ggml_add(ctx, input, ggml_add(ctx, map, bias));
    auto activated = ggml_gelu_erf(ctx, ggml_add(ctx, project(up, ln(residual)), bias_up));
    auto result = ggml_add(ctx, residual, ggml_add(ctx, project(down, activated), bias));
    ggml_set_output(result);
    auto graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, result);
    auto alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
    if (!alloc || !ggml_gallocr_alloc_graph(alloc, graph))
        throw std::runtime_error("graph allocation");
    std::vector<float> ones(d, 1.f), zeros(4 * d, 0.f);
    std::vector<double> elapsed, cpu_ms;
    std::vector<float> warmup(samples.size());
    for (int i = 0; i <= repeats; ++i) {
        // The graph allocator recycles even GGML_TENSOR_FLAG_INPUT storage
        // after its last use. Reload every input outside the timed region.
        ggml_backend_tensor_set(scale, ones.data(), 0, ggml_nbytes(scale));
        ggml_backend_tensor_set(bias, zeros.data(), 0, ggml_nbytes(bias));
        ggml_backend_tensor_set(bias_up, zeros.data(), 0, ggml_nbytes(bias_up));
        ggml_backend_tensor_set(input, samples.data(), 0, ggml_nbytes(input));
        auto ticks = std::clock();
        auto start = Clock::now();
        if (ggml_backend_graph_compute(cpu, graph) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("encoder failed");
        double wall = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        double used = double(std::clock() - ticks) * 1000.0 / CLOCKS_PER_SEC;
        if (i) {
            elapsed.push_back(wall);
            cpu_ms.push_back(used);
        } else {
            ggml_backend_tensor_get(result, warmup.data(), 0, ggml_nbytes(result));
        }
    }
    std::sort(elapsed.begin(), elapsed.end());
    std::sort(cpu_ms.begin(), cpu_ms.end());
    std::vector<float> actual(samples.size());
    ggml_backend_tensor_get(result, actual.data(), 0, ggml_nbytes(result));
    // Compare the same graph and inputs across passes, before comparing
    // kernels. A broken reference otherwise always reports zero error.
    double drift = 0, energy = 0;
    for (size_t j = 0; j < actual.size(); ++j) {
        const double delta = double(actual[j]) - warmup[j];
        drift += delta * delta;
        energy += double(warmup[j]) * warmup[j];
    }
    if (!std::isfinite(drift) || !(energy > 0) || drift > 1e-8 * energy)
        throw std::runtime_error("encoder output changed after warmup");
    if (!packed && !by_head && !amx_attn)
        ref = actual;
    double error = 0, magnitude = 0;
    for (size_t j = 0; j < actual.size(); ++j) {
        const double delta = actual[j] - ref.at(j);
        error += delta * delta;
        magnitude += double(ref[j]) * ref[j];
    }
    if (!std::isfinite(error) || !(magnitude > 0))
        throw std::runtime_error("invalid encoder result");
    auto median = [&](const std::vector<double> &v) { return (v[(repeats - 1) / 2] + v[repeats / 2]) / 2; };
    std::printf("%s%s,%d,%d,%.3f,%.3f,%.3f,%.3f,%.9g\n",
                tiles ? tiles : (integer ? "w7a8" : ggml_type_name(type)),
                by_head ? "-head" : (amx_attn ? "-tile-attn" : ""), int(packed), repeats, elapsed.front(),
                median(elapsed), elapsed.back(), median(cpu_ms), std::sqrt(error / magnitude));
    std::fflush(stdout);
    ggml_gallocr_free(alloc);
    ggml_free(ctx);
    ggml_backend_buffer_free(wb);
    ggml_free(wc);
}

static void encoder_suite(ggml_backend_t cpu, int repeats, bool integer, bool by_head, const char *tiles,
                          bool amx_attn) {
    std::mt19937 rng(42);
    std::normal_distribution<float> norm;
    std::vector<float> input(1500 * 1024), ref;
    for (auto &x : input)
        x = norm(rng);
    std::puts("type,packed,repeats,min_ms,median_ms,max_ms,median_process_cpu_ms,relative_l2");
    if (integer || by_head || tiles || amx_attn) {
        encoder_block(cpu, GGML_TYPE_Q8_0, false, repeats, input, ref);
        if (by_head)
            encoder_block(cpu, GGML_TYPE_Q8_0, false, repeats, input, ref, false, true);
        if (integer || tiles) {
            encoder_block(cpu, GGML_TYPE_Q8_0, true, repeats, input, ref, integer, false, tiles);
            if (by_head)
                encoder_block(cpu, GGML_TYPE_Q8_0, true, repeats, input, ref, integer, true, tiles);
        }
        if (amx_attn)
            encoder_block(cpu, GGML_TYPE_Q8_0, integer || tiles, repeats, input, ref, integer, false, tiles,
                          true);
        return;
    }
    for (auto type : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_K}) {
        encoder_block(cpu, type, false, repeats, input, ref);
        encoder_block(cpu, type, true, repeats, input, ref);
    }
    if (ggml_cpu_has_avx512_bf16()) {
        encoder_block(cpu, GGML_TYPE_BF16, false, repeats, input, ref);
    }
}

// Compare the decode projection to a scalar dot product of independently
// dequantized Q4_0 and Q8_0 rows, including partial blocks of eight slots.
static int check_vnni(ggml_backend_t cpu) {
#ifdef MTD_VNNI_AVAILABLE
    int cases = 0, values = 0;
    double max_abs = 0, error = 0, magnitude = 0;
    std::mt19937 rng(174);
    std::normal_distribution<float> normal(0.f, .125f);
    for (int width : {1024, 2048, 3072}) {
        // Five channel groups exercise uneven task partitioning.
        constexpr int n = 80;
        auto *weights = ggml_init({1024 * 1024, nullptr, false});
        auto *w = ggml_new_tensor_2d(weights, GGML_TYPE_Q4_0, width, n);
        std::vector<float> matrix(n * width);
        for (auto &v : matrix)
            v = normal(rng);
        std::fill_n(matrix.begin(), 32, 0.f);
        if (ggml_quantize_chunk(w->type, matrix.data(), w->data, 0, n, width, nullptr) != ggml_nbytes(w))
            return 4;
        ggml_get_type_traits(w->type)->to_float(w->data, matrix.data(), matrix.size());
        moss_cpu::VnniProjection projection(w);
        if (projection.bytes() != ggml_nbytes(w))
            return 4;
        constexpr int max_rows = 32; // Include extra rows from speculative verification.
        for (int rows = 1; rows <= max_rows; rows++) {
            // At full batch, a single worker crosses the cache strip
            // boundary for 3072 inputs, exercising the final short strip.
            ggml_backend_cpu_set_n_threads(cpu, rows == 1 || rows == max_rows ? 1 : (rows % 2 ? 4 : 8));
            auto *ctx = ggml_init({4 * 1024 * 1024, nullptr, false});
            auto *x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, rows);
            auto *input = static_cast<float *>(x->data);
            for (int i = 0; i < rows * width; i++)
                input[i] = normal(rng);
            if (rows > 1)
                std::fill_n(input + width, width, 0.f);
            // Force both signs and check the zero-point correction.
            std::fill_n(input, 32, rows % 2 ? -1.f : 1.f);
            auto *y = projection.project(ctx, x);
            auto *g = ggml_new_graph(ctx);
            ggml_build_forward_expand(g, y);
            if (ggml_backend_graph_compute(cpu, g) != GGML_STATUS_SUCCESS)
                return 4;
            auto *out = static_cast<const float *>(y->data);
            std::vector<uint16_t> q(ggml_row_size(GGML_TYPE_Q8_0, width) / 2);
            std::vector<float> decoded(width);
            for (int i = 0; i < rows; i++) {
                ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float(input + i * width, q.data(), width);
                ggml_get_type_traits(GGML_TYPE_Q8_0)->to_float(q.data(), decoded.data(), width);
                for (int j = 0; j < n; j++) {
                    double ref = 0;
                    for (int l = 0; l < width; l++)
                        ref += double(matrix[j * width + l]) * decoded[l];
                    double d = std::abs(ref - out[i * n + j]);
                    if (!std::isfinite(d) || d > 1e-5 * (1. + std::abs(ref)))
                        return 4;
                    error += d * d;
                    magnitude += ref * ref;
                    max_abs = std::max(max_abs, d);
                    ++values;
                }
            }
            ggml_free(ctx);
            ++cases;
        }
        if (projection.matrices() != max_rows || projection.inputs() != max_rows * (max_rows + 1) / 2)
            return 4;
        ggml_free(weights);
    }
    if (!(magnitude > 0) || error > magnitude * 1e-10)
        return 4;
    std::printf("VNNI_OK cases=%d values=%d max_abs=%.9g relative_l2=%.9g\n", cases, values, max_abs,
                std::sqrt(error / magnitude));
    return 0;
#else
    (void)cpu;
    std::fprintf(stderr, "VNNI decode requires an AVX-512 VNNI build\n");
    return 3;
#endif
}

static int check_gelu() {
#ifdef __AVX512F__
    moss_cpu::BiasGelu fn;
    double worst = 0;
    constexpr int width = 4096;
    alignas(64) float input[width], bias[width], output[width];
    // Include all interval boundaries, the origin, and both tails.
    for (int r = 0; r < 64; ++r) {
        for (int j = 0; j < width; ++j) {
            bias[j] = ((j % 137) - 68) / 256.f;
            input[j] = (r * width + j) / 8192.f - 16.f - bias[j];
        }
        fn.apply(input, bias, output, width);
        for (int j = 0; j < width; ++j) {
            double x = input[j] + bias[j];
            double delta = std::abs(.5 * x * std::erfc(-x / std::sqrt(2.)) - output[j]);
            if (!std::isfinite(delta) || delta > 5.e-7)
                return 4;
            worst = std::max(worst, delta);
        }
    }
    std::printf("GELU_OK values=%d max_abs=%.9g\n", width * 64, worst);
    return 0;
#else
    std::fprintf(stderr, "SIMD GELU requires an AVX-512 build\n");
    return 3;
#endif
}

int main(int argc, char **argv) {
    if (argc == 2 && std::strcmp(argv[1], "--check-gelu") == 0)
        return check_gelu();
    int threads = argc > 1 ? std::max(1, std::atoi(argv[1])) : 1;
    int repeats = argc > 2 ? std::max(1, std::atoi(argv[2])) : 5;
    auto cpu = ggml_backend_cpu_init();
    if (!cpu)
        return 2;
    if (argc == 2 && std::strcmp(argv[1], "--check-vnni") == 0) {
        int status = check_vnni(cpu);
        ggml_backend_free(cpu);
        ggml_quantize_free();
        return status;
    }
    bool encoder = false;
    bool vocab = false;
    bool integer = false;
    bool by_head = false;
    bool amx_attn = false;
    const char *tiles = nullptr;
    for (int i = 3; i < argc; ++i) {
        if (std::strcmp(argv[i], "encoder") == 0)
            encoder = true;
        else if (std::strcmp(argv[i], "vocab") == 0)
            vocab = true;
        else if (std::strcmp(argv[i], "w7a8") == 0)
            integer = true;
        else if (std::strcmp(argv[i], "head") == 0)
            by_head = true;
        else if (std::strcmp(argv[i], "tile-attn") == 0)
            amx_attn = true;
        else if (std::strcmp(argv[i], "amx") == 0)
            layout = "AMX";
        else if (!tiles && (std::strcmp(argv[i], "int8") == 0 || std::strcmp(argv[i], "int8g") == 0 ||
                            std::strcmp(argv[i], "bf16") == 0))
            tiles = argv[i];
        else
            return 2;
    }
    if (vocab && (encoder || tiles || amx_attn))
        return 2;
    if (tiles || amx_attn) {
        if ((integer && tiles) || (amx_attn && (by_head || !encoder)) || std::strcmp(layout, "AMX") == 0)
            return 2;
#ifdef MTD_AMX_AVAILABLE
        if (!mtd_cpu::tiles::request_permission()) {
            std::fprintf(stderr, "Cannot use AMX tiles on this host\n");
            return 3;
        }
        std::fprintf(stderr, "AMX engine=%s stage=%s format=%s attention=%d\n", mtd_cpu::tiles::engine,
                     encoder ? "encoder" : "prefill", tiles ? tiles : "off", int(amx_attn));
#else
        std::fprintf(stderr, "This build lacks tile support\n");
        return 3;
#endif
    }
    if ((integer || by_head) && (!encoder || std::strcmp(layout, "AMX") == 0)) {
        std::fprintf(stderr, "Use encoder [w7a8] [head] without amx\n");
        ggml_backend_free(cpu);
        return 2;
    }
#ifndef MTD_INT8_AVAILABLE
    if (integer) {
        std::fprintf(stderr, "W7A8 not supported by this build\n");
        ggml_backend_free(cpu);
        return 3;
    }
#endif
#ifndef MTD_HEAD_ATTN_AVAILABLE
    if (by_head) {
        std::fprintf(stderr, "Head attention not supported by this build\n");
        ggml_backend_free(cpu);
        return 3;
    }
#endif
    if (std::strcmp(layout, "AMX") == 0) {
        if (!repack_type(cpu)) {
            std::fprintf(stderr, "AMX unavailable in this build or on this machine\n");
            ggml_backend_free(cpu);
            return 3;
        }
    }
    std::fprintf(stderr, "layout=%s threads=%d repeats=%d\n", tiles ? tiles : (integer ? "W7A8" : layout),
                 threads, repeats);
    ggml_backend_cpu_set_n_threads(cpu, threads);
    if (encoder) {
        encoder_suite(cpu, repeats, integer, by_head, tiles, amx_attn);
        ggml_backend_free(cpu);
        ggml_quantize_free();
        return 0;
    }
    std::mt19937 rng(vocab ? 52 : 42);
    const int n = vocab ? 128 : gate_dim;
    std::normal_distribution<float> norm(0, 0.02f);
    std::vector<float> weights(k * n), inputs((tiles ? 512 : 128) * k), ref;
    for (auto &f : weights)
        f = norm(rng);
    for (auto &f : inputs)
        f = norm(rng);
    std::puts("type,packed,batch,min_ms,median_ms,max_ms,median_ms_per_row,relative_l2");
    for (auto type : {GGML_TYPE_Q4_K, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_F16, GGML_TYPE_BF16}) {
        if (tiles && type != GGML_TYPE_Q4_0)
            continue;
        if (vocab && (type == GGML_TYPE_F16 || type == GGML_TYPE_BF16))
            continue;
        std::vector<unsigned char> data(ggml_row_size(type, k) * n);
        if (ggml_quantize_chunk(type, weights.data(), data.data(), 0, n, k, nullptr) != data.size()) {
            throw std::runtime_error("quantization failed");
        }
        if (vocab) {
            for (int batch : {1, 4, 8}) {
                bench(cpu, type, data, inputs, batch, false, repeats, ref, nullptr, 151936);
                if (type != GGML_TYPE_Q8_0)
                    bench(cpu, type, data, inputs, batch, true, repeats, ref, nullptr, 151936);
            }
            continue;
        }
        if (tiles) {
            for (int batch : {64, 256, 512}) {
                bench(cpu, type, data, inputs, batch, false, repeats, ref);
                bench(cpu, type, data, inputs, batch, true, repeats, ref);
                bench(cpu, type, data, inputs, batch, true, repeats, ref, tiles);
            }
            continue;
        }
        for (int batch : {1, 2, 4, 8, 128}) {
            bench(cpu, type, data, inputs, batch, false, repeats, ref);
            if (type != GGML_TYPE_F16 && type != GGML_TYPE_BF16) {
                bench(cpu, type, data, inputs, batch, true, repeats, ref);
            }
        }
    }
    ggml_backend_free(cpu);
    ggml_quantize_free();
}
