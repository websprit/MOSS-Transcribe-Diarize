#pragma once
#include "model_loader.hpp"
#include "backend.hpp"
#include "ggml_extend.hpp"
#include "ggml-cpu.h"
#include "amx_model.hpp"
#include "amx_attention.hpp"
#include "cpu_vnni.hpp"
#include "cpu_pack.hpp"
#include "encoder_i8.hpp"
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace moss_cpu {
using Tensor = ggml_tensor;
using Context = ggml_context;
struct FreeBuffer {
    void operator()(ggml_backend_buffer_t buffer) const { ggml_backend_buffer_free(buffer); }
};
using Buffer = std::unique_ptr<ggml_backend_buffer, FreeBuffer>;
inline int option(const char *name, int def = 0) {
    const char *v = std::getenv(name);
    return v ? std::stoi(v) : def;
}
inline void require(bool ok, const std::string &reason) {
    if (!ok)
        throw std::runtime_error(reason);
}
inline std::string encoder_name(int i) { return "enc.blk." + std::to_string(i) + "."; }
inline std::string text_name(int i) { return "qwen3.blk." + std::to_string(i) + "."; }

class Weights {
    using Table = std::unordered_map<std::string, Tensor *>;
    Table raw, linear;
    mt::GgmlCtxPtr joined{mt::make_ctx(1024 * 1024, true)}, reordered{mt::make_ctx(1024 * 1024, true)};
    Buffer joins, packed;
    std::vector<Tensor *> deferred;
#ifdef MTD_VNNI_AVAILABLE
    std::unordered_map<std::string, std::unique_ptr<VnniProjection>> decode;
#endif
#ifdef MTD_AMX_AVAILABLE
    std::unique_ptr<mtd_cpu::tiles::Stage> encoder, prefill;
    std::unique_ptr<mtd_cpu::tiles::Attention> causal;
#endif
#ifdef MTD_INT8_AVAILABLE
    std::unordered_map<Tensor *, std::unique_ptr<mtd_cpu::Int8Projection>> integers;
#endif
    struct Join {
        Tensor *target;
        std::vector<Tensor *> parts;
    };
    void concat(std::vector<Join> &plans, const std::string &target,
                const std::initializer_list<std::string> &sources) {
        std::vector<Tensor *> parts;
        int rows = 0;
        for (const auto &src : sources) {
            Tensor *w = get(src);
            require(ggml_is_matrix(w) && ggml_is_contiguous(w), "expected matrix " + src);
            parts.push_back(w);
            require(w->type == parts.front()->type && w->ne[0] == parts.front()->ne[0], "incompatible " + src);
            rows += int(w->ne[1]);
        }
        auto *dst = ggml_new_tensor_2d(joined.get(), parts.front()->type, parts.front()->ne[0], rows);
        ggml_set_name(dst, target.c_str());
        raw.emplace(target, dst);
        plans.push_back({dst, std::move(parts)});
    }
    void fuse() {
        std::vector<Join> plans;
        for (int i = 0; i < cfg.audio_layers; ++i) {
            auto p = encoder_name(i) + "attn_";
            concat(plans, p + "qkv.w", {p + "q.w", p + "k.w", p + "v.w"});
        }
        for (int i = 0; i < cfg.text_layers; ++i) {
            auto p = text_name(i);
            concat(plans, p + "attn_qkv.weight",
                   {p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"});
            concat(plans, p + "ffn_gate_up.weight", {p + "ffn_gate.weight", p + "ffn_up.weight"});
        }
        joins.reset(ggml_backend_alloc_ctx_tensors(joined.get(), mt::backend()));
        require(bool(joins), "cannot allocate fused matrices");
        for (auto &join : plans) {
            size_t pos = 0;
            for (auto *t : join.parts) {
                std::memcpy(static_cast<uint8_t *>(join.target->data) + pos, t->data, ggml_nbytes(t));
                pos += ggml_nbytes(t);
            }
            require(pos == ggml_nbytes(join.target), "invalid fused matrix size");
        }
    }
    void install(Tensor *dst) {
        auto &w = linear.at(dst->name);
        ggml_backend_tensor_set(dst, w->data, 0, ggml_nbytes(w));
        w = dst;
    }
    void pack(bool amx, bool defer_text) {
        const char *layout = amx ? "AMX" : "CPU_REPACK";
        auto dev = ggml_backend_get_device(mt::backend());
        auto reg = ggml_backend_dev_backend_reg(dev);
        auto extra = reinterpret_cast<ggml_backend_dev_get_extra_bufts_t>(
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts"));
        ggml_backend_buffer_type_t buft = nullptr;
        for (auto p = extra ? extra(dev) : nullptr; p && *p; ++p)
            if (std::strcmp(ggml_backend_buft_name(*p), layout) == 0)
                buft = *p;
        require(buft != nullptr, std::string("missing ggml buffer type ") + layout);
        std::vector<Tensor *> copies;
        for (auto &pair : linear) {
            auto *w = pair.second;
            if (w->type != GGML_TYPE_Q4_0 && w->type != GGML_TYPE_Q4_K && w->type != GGML_TYPE_Q8_0)
                continue;
            if (amx) {
                if (w->ne[0] % (w->type == GGML_TYPE_Q4_K ? 256 : 32) || w->ne[1] % 64)
                    continue;
            } else if (w->type == GGML_TYPE_Q8_0 && !ggml_cpu_has_neon())
                continue;
            auto *prepared = ggml_dup_tensor(reordered.get(), w);
            ggml_set_name(prepared, pair.first.c_str());
            copies.push_back(prepared);
        }
        require(!copies.empty(), "no packable weights for this layout");
        packed.reset(ggml_backend_alloc_ctx_tensors_from_buft(reordered.get(), buft));
        require(bool(packed), "cannot allocate packed weights");
        int count = 0;
        for (auto *dst : copies) {
            if (!dst->extra)
                continue;
            // Only short prefill blocks can need this extra copy of the
            // text layers. Keep the originals live until first use.
            if (defer_text && std::strncmp(dst->name, "qwen3.blk.", 10) == 0) {
                deferred.push_back(dst);
                continue;
            }
            install(dst);
            ++count;
        }
        if (!count) {
            for (auto *dst : deferred)
                install(dst);
            count = int(deferred.size());
            deferred.clear();
        }
        require(count > 0, "no compatible weight transformations");
        std::fprintf(stderr, "%s matrices=%d\n", layout, count);
    }

  public:
    mt::ModelLoader &model;
    const mt::Config &cfg;
    Tensor *get(const std::string &name) const {
        auto it = raw.find(name);
        if (it == raw.end())
            throw std::runtime_error("missing model tensor " + name);
        return it->second;
    }
    Tensor *mat(const std::string &name) const { return linear.at(name); }
#ifdef MTD_AMX_AVAILABLE
    mtd_cpu::tiles::Projection *audio_tile(const std::string &key) const {
        return encoder ? encoder->matrix(key) : nullptr;
    }
#endif

    explicit Weights(mt::ModelLoader &m) : model(m), cfg(m.config()) {
        require(ggml_backend_is_cpu(mt::backend()), "requires CPU backend");
        require(cfg.audio_layers == 24 && cfg.text_layers == 28 && cfg.text_hidden == 1024 &&
                    cfg.audio_d_model == 1024 && cfg.audio_heads == 16 && cfg.audio_merge_size == 4,
                "expected MOSS-Transcribe-Diarize 0.9B");
        for (auto &name : m.tensor_names())
            raw.emplace(name, m.tensor(name));
        fuse();
        const char *enc_mode = std::getenv("MTD_AMX_ENCODER");
        const char *pre_mode = std::getenv("MTD_AMX_PREFILL");
        const bool amx = option("MTD_CPU_AMX"), repack = option("MTD_CPU_REPACK"),
                   integer = option("MTD_CPU_INT8_ENCODER");
        const bool prompt_attn = option("MTD_AMX_PREFILL_ATTN");
        const bool attention = option("MTD_AMX_ATTN") || prompt_attn;
        require(!(amx && (enc_mode || pre_mode || integer || repack || attention)) && !(integer && enc_mode),
                "conflicting encoder or model formats");
        if (enc_mode || pre_mode || attention) {
#ifdef MTD_AMX_AVAILABLE
            using namespace mtd_cpu::tiles;
            require(request_permission(), "AMX not available or Linux denied XTILEDATA");
            if (prompt_attn)
                causal = std::make_unique<Attention>();
            auto find = [&](const std::string &key) { return get(key); };
            const int threads = option("MTD_THREADS", 1);
            if (enc_mode)
                encoder = std::make_unique<Stage>(
                    "encoder", enc_mode, cfg.audio_layers,
                    std::initializer_list<const char *>{"attn_qkv.w", "attn_out.w", "ffn_1.w", "ffn_2.w"},
                    find, threads);
            if (pre_mode)
                prefill = std::make_unique<Stage>(
                    "prefill", pre_mode, cfg.text_layers,
                    std::initializer_list<const char *>{"attn_qkv.weight", "attn_o.weight",
                                                        "ffn_gate_up.weight", "ffn_down.weight"},
                    find, threads);
#else
            throw std::runtime_error("AMX support absent from this binary");
#endif
        }
        for (int i = 0; i < cfg.audio_layers; ++i) {
            for (auto suffix : {"attn_qkv.w", "attn_out.w", "ffn_1.w", "ffn_2.w"}) {
                auto name = encoder_name(i) + suffix;
                auto *w = get(name);
                if (!integer && !enc_mode)
                    linear[name] = w;
                if (integer) {
#ifdef MTD_INT8_AVAILABLE
                    integers[w] = std::make_unique<mtd_cpu::Int8Projection>(w);
#else
                    throw std::runtime_error("W7A8 unavailable");
#endif
                }
            }
        }
        if (integer)
            std::fprintf(stderr, "INT8_ENCODER matrices=%d mode=W7A8\n", cfg.audio_layers * 4);
        for (int i = 0; i < cfg.text_layers; ++i) {
            for (auto suffix : {"attn_qkv.weight", "attn_o.weight", "ffn_gate_up.weight", "ffn_down.weight"}) {
                auto name = text_name(i) + suffix;
                linear[name] = get(name);
            }
        }
        linear["token_embd.weight"] = get("token_embd.weight");
        if (option("MTD_VNNI_DECODE")) {
#ifdef MTD_VNNI_AVAILABLE
            require(!amx, "choose VNNI decode or the whole-model AMX layout");
            // Queue the large vocabulary projection first.
            std::vector<const Tensor *> source{linear.at("token_embd.weight")};
            for (const auto &item : linear)
                if (item.first.compare(0, 10, "qwen3.blk.") == 0)
                    source.push_back(item.second);
            std::vector<std::unique_ptr<VnniProjection>> weights(source.size());
            pack_matrices(source.size(), option("MTD_THREADS", 1), [&](size_t i) {
                auto *w = source[i];
                require(w->type == GGML_TYPE_Q4_0 && w->ne[1] % 16 == 0,
                        "VNNI decode needs Q4_0 text and vocabulary projections");
                weights[i] = std::make_unique<VnniProjection>(w);
            });
            for (size_t i = 0; i < weights.size(); ++i)
                decode.emplace(source[i]->name, std::move(weights[i]));
            require(decode.size() == size_t(cfg.text_layers * 4 + 1), "incomplete VNNI decode weights");
#else
            throw std::runtime_error("VNNI decode requires an AVX-512 VNNI build");
#endif
        }
        if (amx || repack)
            pack(amx, repack && pre_mode && option("MTD_VNNI_DECODE") && option("MTD_FORMAT_DRAFT"));
    }
    Tensor *audio(Context *ctx, const std::string &name, Tensor *x) {
#ifdef MTD_AMX_AVAILABLE
        if (encoder)
            return encoder->run(ctx, get(name), x);
#endif
#ifdef MTD_INT8_AVAILABLE
        if (!integers.empty())
            return integers.at(get(name))->project(ctx, x);
#endif
        return ggml_mul_mat(ctx, mat(name), x);
    }
    Tensor *text(Context *ctx, Tensor *w, Tensor *x, bool prompt, bool vocabulary = false) {
#ifdef MTD_VNNI_AVAILABLE
        if (!prompt && !decode.empty())
            return decode.at(w->name)->project(ctx, x);
#endif
#ifdef MTD_AMX_AVAILABLE
        // Large decode batches must not be counted as prompt projections.
        if (prompt && !vocabulary && prefill && x->ne[1] >= 16)
            return prefill->run(ctx, w, x);
        if (prompt && !vocabulary && !deferred.empty()) {
            // Graph construction is single-threaded. Switch all layers
            // together before ggml consumes the first short projection.
            for (auto *dst : deferred)
                install(dst);
            std::fprintf(stderr, "REPACK_FALLBACK matrices=%zu\n", deferred.size());
            deferred.clear();
            w = mat(w->name);
        }
#endif
        return ggml_mul_mat(ctx, w, x);
    }
    bool tiled_prompt() const {
#ifdef MTD_AMX_AVAILABLE
        return bool(causal);
#else
        return false;
#endif
    }
#ifdef MTD_AMX_AVAILABLE
    Tensor *prompt_attention(Context *ctx, Tensor *q, Tensor *k, Tensor *v, Tensor *pos) {
        return causal->prompt(ctx, q, k, v, pos);
    }
#endif
    void report_decode() const {
#ifdef MTD_AMX_AVAILABLE
        if (causal)
            std::fprintf(stderr, "AMX_PREFILL_ATTN engine=%s type=bf16 heads=%llu rows=%llu\n",
                         mtd_cpu::tiles::engine, (unsigned long long)causal->count(),
                         (unsigned long long)causal->query_rows());
#endif
#ifdef MTD_VNNI_AVAILABLE
        if (decode.empty())
            return;
        uint64_t calls = 0, rows = 0;
        size_t bytes = 0;
        for (const auto &item : decode) {
            calls += item.second->matrices();
            rows += item.second->inputs();
            bytes += item.second->bytes();
        }
        std::fprintf(stderr, "VNNI_DECODE matrices=%zu calls=%llu rows=%llu bytes=%zu\n", decode.size(),
                     (unsigned long long)calls, (unsigned long long)rows, bytes);
#endif
    }
};
} // namespace moss_cpu
