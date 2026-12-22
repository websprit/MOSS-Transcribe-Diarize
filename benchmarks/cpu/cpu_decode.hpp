#pragma once
#include "cpu_weights.hpp"
#include "cpu_gqa.hpp"
#include "cpu_gqa_int8.hpp"
#include <algorithm>
#include <cmath>
#include <limits>

namespace moss_cpu {
inline int round_up(int n, int multiple) { return (n + multiple - 1) / multiple * multiple; }

// Token-major for ggml, head-major for paired queries. With one cache row
// per head, adjacent keys for a query are 256 bytes apart rather than 2048.
// A single scatter still updates all heads and slots, even during refills.
class Cache {
    mt::GgmlCtxPtr ctx;
    Buffer memory;
    std::vector<Tensor *> data;
    static void copy(Tensor *dst, int dst_row, Tensor *src, int src_row, int count) {
        auto *out = static_cast<uint8_t *>(dst->data) + dst_row * dst->nb[1];
        auto *in = static_cast<uint8_t *>(src->data) + src_row * src->nb[1];
        std::memcpy(out, in, count * src->nb[1]);
    }

  public:
    const ggml_type type;
    const int capacity, splits; // splits is the number of independent time series per slot
    Cache(const mt::Config &c, ggml_type type, int length, int slots, bool by_head,
          const Cache *previous, bool prefix_only)
        : ctx(mt::make_ctx(256 * 1024, true)), type(type), capacity(length),
          splits(by_head ? c.text_kv_heads : 1) {
        for (int i = 0; i < 2 * c.text_layers; i++)
            data.push_back(ggml_new_tensor_2d(ctx.get(), type, c.text_head_dim * c.text_kv_heads / splits,
                                              int64_t(capacity) * slots * splits));
        memory.reset(ggml_backend_alloc_ctx_tensors(ctx.get(), mt::backend()));
        require(bool(memory), "KV cache allocation failed");
        if (!prefix_only)
            ggml_backend_buffer_clear(memory.get(), 0);
        if (previous) {
            require(previous->splits == splits && previous->type == type, "cannot change live cache layout");
            require(previous->capacity < capacity, "cannot shrink live cache");
            for (size_t i = 0; i < data.size(); ++i)
                for (int j = 0; j < slots * splits; ++j)
                    copy(data[i], j * capacity, previous->data[i], j * previous->capacity, previous->capacity);
        }
    }
    Tensor *tensor(int i) const { return data.at(i); }
    void move(int into, int from, int count) {
        if (into != from)
            for (auto *t : data)
                for (int h = 0; h < splits; ++h)
                    copy(t, (into * splits + h) * capacity, t, (from * splits + h) * capacity, count);
    }
};

struct FreeAllocator {
    void operator()(ggml_gallocr_t a) const { ggml_gallocr_free(a); }
};
using Allocator = std::unique_ptr<ggml_gallocr, FreeAllocator>;
inline Allocator scratch() {
    return Allocator(ggml_gallocr_new(ggml_backend_get_default_buffer_type(mt::backend())));
}

// Prompt graphs process a block of consecutive positions for one slot.
// Incremental graphs process one position for each live slot. Only their
// input bytes change between iterations while the rounded lengths match.
class Graph {
    static constexpr int nodes = 6144;
    mt::GgmlCtxPtr arena{
        mt::make_ctx(ggml_tensor_overhead() * nodes + ggml_graph_overhead_custom(nodes, false), true)};
    Context *ctx = arena.get();
    ggml_cgraph *gf = ggml_new_graph_custom(ctx, nodes, false);
    Tensor *input;
    Tensor *pos;
    Tensor *indices;
    Tensor *mask;
    Tensor *prediction = nullptr;
    const int stride, splits;
    const int begin;

    // Match torch.argmax's first-index tie break. Independent lanes let the
    // compiler vectorize without enabling fast-math for the rest of MOSS.
    static void greedy(Tensor *dst, int ith, int nth, void *) {
        const auto *scores = dst->src[0];
        const int vocab = int(scores->ne[0]);
        auto *ids = static_cast<int32_t *>(dst->data);
        for (int row = ith; row < scores->ne[1]; row += nth) {
            const auto *data = static_cast<const float *>(scores->data) + size_t(row) * vocab;
            float best[16];
            int winners[16];
            for (int j = 0; j < 16; j++) {
                best[j] = data[j];
                winners[j] = j;
            }
            int p = 16;
            for (; p + 16 <= vocab; p += 16)
                for (int j = 0; j < 16; j++) {
                    bool newer = data[p + j] > best[j];
                    best[j] = newer ? data[p + j] : best[j];
                    winners[j] = newer ? p + j : winners[j];
                }
            int pick = winners[0];
            for (int j = 1; j < 16; j++)
                if (best[j] > data[pick] || (best[j] == data[pick] && winners[j] < pick))
                    pick = winners[j];
            for (; p < vocab; ++p)
                if (data[p] > data[pick])
                    pick = p;
            ids[row] = std::isfinite(data[pick]) ? pick : -1;
        }
    }

  public:
    const int rows, span;
    Graph(Weights &w, Cache &cache, ggml_gallocr_t alloc, int rows, int span, bool prompt, int first = 0,
          bool output = true, gqa::Counter *pairs = nullptr, gqa::Compact *compact = nullptr)
        : stride(cache.capacity), splits(cache.splits), begin(first), rows(rows), span(span) {
        const auto &c = w.cfg;
        const int d = c.text_head_dim, heads = c.text_heads, kv = c.text_kv_heads, hidden = c.text_hidden;
        const int batch = prompt ? 1 : rows, length = prompt ? rows : 1;
        input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, rows);
        pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, rows);
        indices = compact ? nullptr : ggml_new_tensor_1d(ctx, GGML_TYPE_I64, rows * splits);
        const bool tiled = prompt && w.tiled_prompt();
        mask = (pairs || tiled) ? nullptr : ggml_new_tensor_4d(ctx, GGML_TYPE_F16, span, length, 1, batch);
        for (auto *t : {input, pos, indices, mask})
            if (t)
                ggml_set_input(t);
        auto norm = [&](Tensor *x, const std::string &name) {
            return ggml_mul(ctx, ggml_rms_norm(ctx, x, c.text_rms_eps), w.get(name));
        };
        auto *x = input;
        for (int i = 0; i < c.text_layers; i++) {
            auto p = text_name(i);
            auto dense = [&](Tensor *h, const char *key) { return w.text(ctx, w.mat(p + key), h, prompt); };
            auto *fused = dense(norm(x, p + "attn_norm.weight"), "attn_qkv.weight");
            auto slice = [&](int start, int width) {
                return ggml_cont(
                    ctx, ggml_view_2d(ctx, fused, d * width, rows, fused->nb[1], sizeof(float) * d * start));
            };
            auto rotate = [&](Tensor *h, int nh, const char *key) {
                h = norm(ggml_reshape_3d(ctx, h, d, nh, rows), p + key);
                return ggml_rope_ext(ctx, h, pos, nullptr, d, GGML_ROPE_TYPE_NEOX, 0, c.text_rope_theta, 1.f,
                                     0.f, 1.f, 0.f, 0.f);
            };
            auto store = [&](Tensor *target, Tensor *values) {
                auto *vectors = ggml_reshape_2d(ctx, values, d * kv / splits, rows * splits);
                auto *write = ggml_set_rows(ctx, target, vectors, indices);
                ggml_build_forward_expand(gf, write);
                const size_t slot_bytes = stride * splits * target->nb[1];
                const size_t head_bytes = splits > 1 ? stride * target->nb[1] : ggml_row_size(cache.type, d);
                return ggml_view_4d(ctx, target, d, span, kv, batch, target->nb[1], head_bytes, slot_bytes,
                                    size_t(first) * slot_bytes);
            };
            auto *k = rotate(slice(heads, kv), kv, "attn_k_norm.weight");
            auto *v = slice(heads + kv, kv);
            if (!compact) {
                k = store(cache.tensor(i * 2), k);
                v = store(cache.tensor(i * 2 + 1), v);
            }
            auto *q = rotate(slice(0, heads), heads, "attn_q_norm.weight");
            q = ggml_permute(ctx, ggml_reshape_4d(ctx, q, d, heads, length, batch), 0, 2, 1, 3);
            Tensor *mix;
            if (compact) {
                mix = compact->attention(ctx, i, q, k, v, pos);
            } else if (pairs) {
                mix = gqa::attention(ctx, q, k, v, pos, pairs);
#ifdef MTD_AMX_AVAILABLE
            } else if (tiled) {
                mix = w.prompt_attention(ctx, q, k, v, pos);
#endif
            } else {
                mix = ggml_flash_attn_ext(ctx, q, k, v, mask, 1.f / std::sqrt(float(d)), 0.f, 0.f);
                ggml_flash_attn_ext_set_prec(mix, GGML_PREC_F32);
            }
            x = ggml_add(ctx, x, dense(ggml_reshape_2d(ctx, mix, heads * d, rows), "attn_o.weight"));
            auto *gate = dense(norm(x, p + "ffn_norm.weight"), "ffn_gate_up.weight");
            x = ggml_add(ctx, x, dense(ggml_swiglu(ctx, gate), "ffn_down.weight"));
        }
        if (output) {
            if (prompt)
                x = ggml_view_2d(ctx, x, hidden, 1, x->nb[1], (rows - 1) * x->nb[1]);
            auto *scores =
                w.text(ctx, w.mat("token_embd.weight"), norm(x, "qwen3.output_norm.weight"), prompt, true);
            prediction = ggml_custom_4d(ctx, GGML_TYPE_I32, scores->ne[1], 1, 1, 1, &scores, 1, greedy,
                                        GGML_N_TASKS_MAX, nullptr);
            ggml_set_output(prediction);
            ggml_build_forward_expand(gf, prediction);
        } else
            ggml_build_forward_expand(gf, x);
        require(ggml_gallocr_alloc_graph(alloc, gf), "cannot allocate Qwen3 graph");
    }
    float *embeddings() { return static_cast<float *>(input->data); }
    const int32_t *run(const int *offsets, bool prompt) {
        auto *positions = static_cast<int32_t *>(pos->data);
        auto *destinations = indices ? static_cast<int64_t *>(indices->data) : nullptr;
        auto *mask_data = mask ? static_cast<ggml_fp16_t *>(mask->data) : nullptr;
        auto blocked = ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
        for (int i = 0; i < rows; i++) {
            int slot = prompt ? begin : i;
            int at = offsets[slot] + (prompt ? i : 0);
            positions[i] = at;
            // A source row holds all heads for one token, in head order.
            if (destinations)
                for (int h = 0; h < splits; ++h)
                    destinations[i * splits + h] = int64_t(slot * splits + h) * stride + at;
            if (!mask_data)
                continue;
            auto *row = mask_data + size_t(i) * span;
            std::fill(row, row + at + 1, 0);
            std::fill(row + at + 1, row + span, blocked);
        }
        require(ggml_backend_graph_compute(mt::backend(), gf) == GGML_STATUS_SUCCESS, "Qwen3 graph failed");
        return prediction ? static_cast<int32_t *>(prediction->data) : nullptr;
    }
};

class Decoder {
    Weights &w;
    const mt::Config &c;
    const int slots, limit;
    int block = option("MTD_PREFILL_CHUNK", 512);
    const bool paired = option("MTD_PAIRED_GQA");
    gqa::Counter pairs{0};
    std::unique_ptr<gqa::Compact> compact;
    ggml_type type;
    std::vector<int> offsets;
    std::unique_ptr<Cache> cache;
    Allocator prefill_mem = scratch(), decode_mem = scratch();
    std::unique_ptr<Graph> step;
    Tensor *vocab;
    const ggml_type_traits *traits;

    int reserve(int length) {
        require(length > 0 && length <= limit, "KV limit exceeded");
        const int span = round_up(length, 64);
        if (!cache || span > cache->capacity) {
            step.reset();
            int wanted = cache ? cache->capacity * 2 : 1024;
            int growth = std::max(round_up(span, 256), wanted);
            int capacity = std::min(round_up(limit, 256), growth);
            // A fixed-size F16 cache never copies unused rows during growth.
            // AMX prompt attention and paired decode only read the prefix
            // written by set_rows. Slot moves also copy just that prefix.
            // Keep zero padding for ggml and for all growable caches.
            const bool prefix_only = !cache && length == limit && paired && !compact && w.tiled_prompt();
            cache = std::make_unique<Cache>(c, type, capacity, compact ? 1 : slots, paired, cache.get(),
                                            prefix_only);
        }
        return span;
    }

  public:
    Decoder(Weights &weights, int parallel, int maximum, ggml_type kv)
        : w(weights), c(w.cfg), slots(parallel), limit(maximum), type(kv), offsets(slots),
          vocab(w.get("token_embd.weight")), traits(ggml_get_type_traits(vocab->type)) {
        require(c.text_heads == 16 && c.text_kv_heads == 8 && c.text_head_dim == 128 &&
                    vocab->ne[0] == c.text_hidden && vocab->ne[1] == c.text_vocab && c.text_vocab >= 16 &&
                    ggml_is_contiguous(vocab),
                "unexpected Qwen3 dimensions");
        require(block > 0 && block <= 16384, "invalid prefill block size");
        require(!paired || type == GGML_TYPE_F16, "paired GQA requires F16 KV");
        if (option("MTD_VNNI_GQA")) {
            require(paired, "VNNI GQA requires paired GQA");
            compact = std::make_unique<gqa::Compact>(c.text_layers, slots, limit);
        }
        require(!w.tiled_prompt() || type == GGML_TYPE_F16, "AMX prefill attention requires F16 KV");
        require(vocab->type == GGML_TYPE_F32 || (traits && traits->to_float), "cannot unpack vocabulary");
        if (option("MTD_STATIC_KV"))
            reserve(limit);
    }
    int32_t prefill(int slot, const std::vector<float> &prompt) {
        int n = int(prompt.size() / c.text_hidden);
        require(n > 0 && n <= limit, "invalid prompt length");
        offsets[slot] = 0;
        reserve(n);
        for (int start = 0; start < n; start += block) {
            int count = std::min(n - start, block);
            int end = start + count;
            Graph part(w, *cache, prefill_mem.get(), count, round_up(end, 64), true, compact ? 0 : slot,
                       end == n);
            std::memcpy(part.embeddings(), prompt.data() + size_t(start) * c.text_hidden,
                        sizeof(float) * count * c.text_hidden);
            auto *predicted = part.run(compact ? &offsets[slot] : offsets.data(), true);
            offsets[slot] = end;
            if (predicted) {
                if (compact)
                    for (int i = 0; i < c.text_layers; ++i)
                        compact->prefix(i, slot, cache->tensor(i * 2), cache->tensor(i * 2 + 1),
                                        cache->capacity, n);
                return *predicted;
            }
        }
        throw std::runtime_error("missing prompt output");
    }
    void move(int into, int from) {
        if (compact)
            compact->move(into, from);
        else
            cache->move(into, from, offsets[from]);
        offsets[into] = offsets[from];
    }
    // Replace one token per active slot with its greedy successor.
    void advance(std::vector<int32_t> &tokens) {
        int active = int(tokens.size());
        require(active > 0 && active <= slots, "invalid batch");
        int length = *std::max_element(offsets.begin(), offsets.begin() + active) + 1;
        require(length <= limit, "KV limit exceeded");
        int span = compact ? limit : reserve(length);
        // Position-bounded paired queries do not need to rebuild a mask
        // or the graph each time the longest slot crosses a 64-token boundary.
        if (paired && !compact)
            span = cache->capacity;
        if (!step || step->rows != active || step->span != span)
            step = std::make_unique<Graph>(w, *cache, decode_mem.get(), active, span, false, 0, true,
                                           paired ? &pairs : nullptr, compact.get());
        for (int j = 0; j < active; ++j) {
            require(tokens[j] >= 0 && tokens[j] < c.text_vocab, "unexpected token id");
            const auto *raw = static_cast<const uint8_t *>(vocab->data) + tokens[j] * vocab->nb[1];
            auto *x = step->embeddings() + j * c.text_hidden;
            if (vocab->type == GGML_TYPE_F32)
                std::memcpy(x, raw, c.text_hidden * sizeof(float));
            else
                traits->to_float(raw, x, c.text_hidden);
        }
        auto *next = step->run(offsets.data(), false);
        for (int j = 0; j < active; ++j) {
            ++offsets[j];
            tokens[j] = next[j];
        }
    }
    void report_gqa() const {
        if (compact)
            std::fprintf(stderr, "VNNI_GQA pairs=%llu prompt_pairs=%llu\n",
                         static_cast<unsigned long long>(compact->count()),
                         static_cast<unsigned long long>(compact->prefix_count()));
        if (paired)
            std::fprintf(stderr, "PAIRED_GQA pairs=%llu\n",
                         static_cast<unsigned long long>(compact ? compact->count() : pairs.load()));
    }
};
} // namespace moss_cpu
