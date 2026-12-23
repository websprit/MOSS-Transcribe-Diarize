#pragma once
#include "cpu_weights.hpp"
#include "cpu_gelu.hpp"
#include "encoder_attention.hpp"
#include "amx_attention.hpp"
#include "audio_adaptor.hpp"
#include "mel.hpp"
#include "audio_span.hpp"
#include "generate.hpp"
#include "tokenizer.hpp"
#include <cmath>
#include <vector>

namespace moss_cpu {
class Audio {
    Weights &weights;
    const mt::Config &c;
    mt::WhisperMel features;
    mt::AudioAdaptor adaptor;
    const mt::Tokenizer &tokenizer;
    bool heads = option("MTD_CPU_HEAD_ATTN");
    bool tiled = option("MTD_AMX_ATTN");
#ifdef __AVX512F__
    std::unique_ptr<BiasGelu> gelu;
#endif
#ifdef MTD_AMX_AVAILABLE
    mtd_cpu::tiles::Attention tiles;
#endif
    int batch = option("MTD_WHISPER_BWIN", 1);

    // Process the convolution stem for 1 or 2 independent 30-second windows.
    Tensor *conv(Context *ctx, Tensor *x, int index) {
        const std::string key = "enc.conv" + std::to_string(index);
        auto *filter = weights.get(key + ".w");
        auto *cols =
            ggml_im2col(ctx, filter, x, index, 0, int(filter->ne[0] / 2), 0, 1, 0, false, GGML_TYPE_F32);
        int width = int(cols->ne[0]);
        auto *y = ggml_mul_mat(ctx, ggml_reshape_2d(ctx, cols, width, cols->ne[1] * cols->ne[2]),
                               ggml_reshape_2d(ctx, filter, width, filter->ne[2]));
        y = ggml_reshape_3d(ctx, y, cols->ne[1], cols->ne[2], filter->ne[2]);
        y = ggml_cont(ctx, ggml_permute(ctx, y, 0, 2, 1, 3));
        y = ggml_add(ctx, y, ggml_reshape_2d(ctx, weights.get(key + ".b"), 1, filter->ne[2]));
        return ggml_gelu_erf(ctx, y);
    }

    std::vector<float> encode(const std::vector<float> &mel, int count, int bins, int frames) {
        constexpr int nodes = 6144;
        auto scope =
            mt::make_ctx(ggml_tensor_overhead() * nodes + ggml_graph_overhead_custom(nodes, false), true);
        auto *ctx = scope.get();
        auto *gf = ggml_new_graph_custom(ctx, nodes, false);
        auto *input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, frames, bins, count);
        ggml_set_input(input);
        auto *x = conv(ctx, conv(ctx, input, 1), 2);
        const int width = c.audio_d_model, h = c.audio_heads, d = width / h, t = int(x->ne[0]);
        require(t == 1500 && x->ne[2] == count, "unexpected Whisper window");
        x = ggml_add(ctx, ggml_cont(ctx, ggml_transpose(ctx, x)), weights.get("enc.pos_embd"));
        x = ggml_reshape_2d(ctx, x, width, t * count);
        auto ln = [&](Tensor *y, const std::string &prefix) {
            return mt::layer_norm(ctx, y, weights.get(prefix + ".w"), weights.get(prefix + ".b"), 1e-5f);
        };
#if defined(__AVX512F__) && defined(MTD_AMX_AVAILABLE)
        std::vector<BiasGelu::Packed> expansion(c.audio_layers);
#endif
        for (int layer = 0; layer < c.audio_layers; ++layer) {
            const auto p = encoder_name(layer);
            auto project = [&](Tensor *y, const std::string &which) {
                return ggml_add(ctx, weights.audio(ctx, p + which + ".w", y), weights.get(p + which + ".b"));
            };
            auto *packed = weights.audio(ctx, p + "attn_qkv.w", ln(x, p + "attn_ln"));
            auto part = [&](int i, const char *bias, ggml_type type) {
                // AMX packs keys from strided FP32 rows. Read K directly
                // from fused QKV instead of copying all 1,500 frames.
                if (tiled && !bias)
                    return ggml_view_4d(ctx, packed, d, t, h, count, packed->nb[1], d * sizeof(float),
                                        t * packed->nb[1], size_t(i) * width * sizeof(float));
                auto *y = ggml_view_2d(ctx, packed, width, t * count, packed->nb[1], size_t(i) * width * 4);
                if (bias)
                    y = ggml_add(ctx, y, weights.get(p + bias));
                if (type == GGML_TYPE_F16)
                    y = ggml_cast(ctx, y, type);
                if (!ggml_is_contiguous(y))
                    y = ggml_cont(ctx, y);
                return ggml_permute(ctx, ggml_reshape_4d(ctx, y, d, h, t, count), 0, 2, 1, 3);
            };
            auto *q = part(0, "attn_q.b", GGML_TYPE_F32);
            auto *k = part(1, nullptr, tiled ? GGML_TYPE_F32 : GGML_TYPE_F16);
            auto *v = part(2, "attn_v.b", tiled ? GGML_TYPE_F32 : GGML_TYPE_F16);
            Tensor *mix;
#ifdef MTD_AMX_AVAILABLE
            if (tiled)
                mix = tiles.attention(ctx, q, k, v);
            else
#endif
#ifdef MTD_HEAD_ATTN_AVAILABLE
                if (heads)
                mix = mt_fa::attention(ctx, q, k, v);
            else
#endif
            {
                mix = ggml_flash_attn_ext(ctx, q, k, v, nullptr, 1.f / std::sqrt(float(d)), 0.f, 0.f);
                ggml_flash_attn_ext_set_prec(mix, GGML_PREC_F32);
            }
            auto *attended = project(ggml_reshape_2d(ctx, mix, width, t * count), "attn_out");
            x = ggml_add(ctx, x, attended);
            auto *first = weights.audio(ctx, p + "ffn_1.w", ln(x, p + "ffn_ln"));
            auto *bias = weights.get(p + "ffn_1.b");
#if defined(__AVX512F__) && defined(MTD_AMX_AVAILABLE)
            if (auto *matrix = weights.audio_tile(p + "ffn_2.w"); gelu && matrix && matrix->inputs() <= 4096) {
                expansion[layer] = {gelu.get(), matrix};
                auto *down = expansion[layer].project(ctx, first, bias);
                x = ggml_add(ctx, x, ggml_add(ctx, down, weights.get(p + "ffn_2.b")));
                continue;
            }
#endif
            Tensor *mid;
#ifdef __AVX512F__
            if (gelu)
                mid = gelu->activate(ctx, first, bias);
            else
#endif
                mid = ggml_gelu_erf(ctx, ggml_add(ctx, first, bias));
            x = ggml_add(ctx, x, project(mid, "ffn_2"));
        }
        x = ln(x, "enc.ln_post");
        ggml_set_output(x);
        ggml_build_forward_expand(gf, x);
        require(mt::compute_graph_with_inputs(
                    gf, [&] { ggml_backend_tensor_set(input, mel.data(), 0, mel.size() * sizeof(float)); }),
                "Whisper evaluation failed");
        std::vector<float> out;
        require(mt::read_tensor_f32(x, &out), "Whisper output missing");
        return out;
    }

  public:
    Audio(Weights &w, const mt::Tokenizer &tok)
        : weights(w), c(w.cfg), features(w.model), adaptor(w.model), tokenizer(tok) {
        require(batch == 1 || batch == 2, "expected one or two Whisper windows per batch");
        require(!(heads && tiled), "choose one attention implementation");
        if (option("MTD_SIMD_GELU")) {
#ifdef __AVX512F__
            gelu = std::make_unique<BiasGelu>();
#else
            throw std::runtime_error("SIMD GELU requires an AVX-512 build");
#endif
        }
        if (heads) {
#ifdef MTD_HEAD_ATTN_AVAILABLE
            std::fprintf(stderr, "CPU_HEAD_ATTN heads=%d frames=1500\n", c.audio_heads);
#else
            throw std::runtime_error("head attention unavailable");
#endif
        }
    }
    ~Audio() {
#ifdef __AVX512F__
        if (gelu)
            std::fprintf(stderr, "SIMD_GELU rows=%llu\n", (unsigned long long)gelu->count());
#endif
#ifdef MTD_AMX_AVAILABLE
        if (tiled)
            std::fprintf(stderr, "AMX_ATTN engine=%s type=bf16 heads=%llu\n", mtd_cpu::tiles::engine,
                         (unsigned long long)tiles.count());
#endif
    }
    std::vector<float> prompt(const float *pcm, int samples, const std::string &instruction) {
        const int size = c.feat_n_samples;
        const int stride = 2 * c.feat_hop * c.audio_merge_size;
        require(size == 480000 && stride == 1280 && samples > 0, "invalid 16 kHz input or model");
        std::vector<float> encoded;
        int tokens = 0;
        for (int base = 0; base < samples; base += batch * size) {
            const int count = std::min(batch, (samples - base + size - 1) / size);
            std::vector<float> mel;
            int bins = 0, frames = 0, to_keep = 0;
            for (int i = 0; i < count; ++i) {
                const int start = base + i * size;
                int kept = std::min(size, samples - start);
                std::vector<float> part(pcm + start, pcm + start + kept), local;
                part.resize(size);
                features.compute(part, local, bins, frames);
                mel.insert(mel.end(), local.begin(), local.end());
                to_keep += (kept + stride - 1) / stride;
            }
            auto result = encode(mel, count, bins, frames);
            const size_t end = size_t(to_keep) * c.audio_merge_size * c.audio_d_model;
            require(result.size() >= end, "truncated audio features");
            encoded.insert(encoded.end(), result.begin(), result.begin() + end);
            tokens += to_keep;
        }
        int n = 0, hidden = 0;
        std::vector<float> embeddings;
        adaptor.apply(encoded, tokens * c.audio_merge_size, c.audio_d_model, embeddings, n, hidden);
        require(n == tokens && hidden == c.text_hidden, "audio adapter shape mismatch");
        auto ids = mt::build_input_ids(tokenizer, c, instruction, n);
        auto matrix = mt::fuse_embeds(weights.model, ids, embeddings, n, hidden, c.audio_token_id);
        require(!matrix.empty() && matrix.size() == ids.size() * hidden, "cannot build MOSS prompt");
        return matrix;
    }
};
} // namespace moss_cpu
