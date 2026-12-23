#pragma once

#include "cpu_draft.hpp"
#include "cpu_gqa.hpp"
#include <array>
#include <cstring>

namespace moss_cpu::gqa {

// Offsets into the ragged batch. All rows belonging to one slot are adjacent,
// but the slot's physical cache address stays fixed when another slot ends.
struct Layout {
    static constexpr int max_slots = 16, max_rows = 32;
    int capacity = 0, active = 0;
    std::array<int, max_slots + 1> begin{};
    std::array<int, max_slots> physical{};
    std::array<int, max_rows> owner{};
    bool share = true;
    Counter pairs{0};

    // The storage is already reserved. Move only live prefixes, in descending
    // physical order so a destination can overlap its source but cannot
    // overwrite a source that is still needed. Slots may have been swapped.
    void expand(Half *data, int heads, int stride, int extent, const int *lengths) const {
        GGML_ASSERT(stride > 0 && extent > stride);
        std::array<int, max_slots> used{};
        for (int lane = 0; lane < active; ++lane) {
            GGML_ASSERT(lengths[lane] >= 0 && lengths[lane] <= stride);
            used[physical[lane]] = lengths[lane];
        }
        for (int h = capacity * heads - 1; h > 0; --h) {
            const size_t at = size_t(h) * dim;
            const size_t count = used[h / heads];
            if (count)
                std::memmove(data + at * extent, data + at * stride, count * dim * sizeof(Half));
        }
    }
};

#if defined(__AVX512F__) && defined(__AVX512DQ__)
// Tile the time dimension rather than changing the reduction order. A tile
// fits in a core's data cache even with a sibling active. Later queries read
// extra positions only at the end. No row can see a future token.
inline void many(const float *q, int pitch, const Half *k, const Half *v, int n, int rows, float *out,
                 float *scores) {
    // A short K tile reuses both queries. Longer V tiles amortize saving
    // and restoring the two full FP32 accumulators between passes.
    constexpr int keys = 16, values = 48;
    static_assert(keys % 8 == 0, "only the final tile may have a scalar tail");
    constexpr int max_rows = 1 + Draft::max_extra;
    GGML_ASSERT(rows >= 1 && rows <= max_rows);
    const int end = n + rows - 1;
    const int stride = 2 * end;
    float inv[max_rows][2];
    F peaks[max_rows];
    for (int r = 0; r < rows; ++r)
        peaks[r] = splat(-INFINITY);
    for (int t = 0; t < end; t += keys) {
        for (int r = 0; r < rows; ++r) {
            const int size = n + r;
            if (t < size) {
                float *s = scores + r * stride;
                peaks[r] = logits8(q + r * pitch, k + t * dim, dim, std::min(keys, size - t), s + t,
                                   s + size + t, peaks[r]);
            }
        }
    }
    for (int r = 0; r < rows; ++r) {
        float *s = scores + r * stride;
        softmax(s, n + r, inv[r], peaks[r]);
    }
    // Intermediate stores are full FP32, with normalization only on the
    // final block of *each* query. This includes a partial final block.
    for (int t = 0; t < end; t += values) {
        for (int r = 0; r < rows; ++r) {
            const int size = n + r;
            if (t < size) {
                const float *s = scores + r * stride;
                weighted_values(v + t * dim, dim, std::min(values, size - t), s + t, s + size + t,
                                t + values >= size ? inv[r] : nullptr, out + r * pitch, t != 0);
            }
        }
    }
}
#endif

class Verify {
    static void run(T *dst, int ith, int nth, void *opaque) {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
        auto &layout = *static_cast<Layout *>(opaque);
        const auto *q = dst->src[0], *k = dst->src[1], *v = dst->src[2];
        const auto *pos = static_cast<const int32_t *>(dst->src[3]->data);
        thread_local std::vector<float> scores;
        const int heads = int(k->ne[2]), pitch = heads * 2 * dim, rows = int(q->ne[3]);
        if (!ith)
            layout.pairs.fetch_add(heads * rows, std::memory_order_relaxed);
        // Each thread handles the same KV head for all rows of a slot.
        // The independent path is an ablation with one full scan per row.
        const int jobs = (layout.share ? layout.active : rows) * heads;
        for (int id = ith; id < jobs; id += nth) {
            const int job = id / heads, head = id % heads;
            const int slot = layout.share ? job : layout.owner[job];
            const int first = layout.share ? layout.begin[slot] : job;
            const int count = layout.share ? layout.begin[slot + 1] - first : 1;
            GGML_ASSERT(count > 0 && first + count <= rows && pos[first] >= 0 &&
                        pos[first] + count <= k->ne[1]);
            const size_t index = layout.physical[slot] * heads + head;
            const size_t offset = index * k->ne[1] * dim;
            const auto *key = static_cast<const Half *>(k->data) + offset;
            const auto *value = static_cast<const Half *>(v->data) + offset;
            const float *query = static_cast<const float *>(q->data) + first * pitch + head * 2 * dim;
            float *out = static_cast<float *>(dst->data) + first * pitch + head * 2 * dim;
            const int n = pos[first] + 1;
            if (scores.size() < size_t(2 * (n + count - 1) * count))
                scores.resize(2 * k->ne[1] * count);
            if (count == 1) {
                pair(query, key, value, dim, n, out, scores.data());
            } else {
                many(query, pitch, key, value, n, count, out, scores.data());
            }
        }
#else
        GGML_ABORT("verification requires AVX-512");
#endif
    }

  public:
    Layout layout;
    Verify(int slots, bool share) {
#if !defined(__AVX512F__) || !defined(__AVX512DQ__)
        throw std::runtime_error("verification requires AVX-512");
#else
        GGML_ASSERT(slots >= 1 && slots <= Layout::max_slots);
        layout.capacity = slots;
        layout.share = share;
        for (int i = 0; i < slots; ++i)
            layout.physical[i] = i;
#endif
    }
    T *attention(ggml_context *ctx, T *q, T *k, T *v, T *pos) {
        GGML_ASSERT(q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_F16 && v->type == k->type &&
                    q->ne[0] == dim && q->ne[1] == 1 && q->ne[2] == 16 && k->ne[0] == dim &&
                    k->ne[2] == 8 && k->ne[3] == layout.capacity && ggml_are_same_shape(k, v) &&
                    ggml_is_contiguous(q) && ggml_is_contiguous(k) && ggml_is_contiguous(v) &&
                    pos->ne[0] == q->ne[3] && pos->type == GGML_TYPE_I32 && ggml_is_contiguous(pos));
        T *args[] = {q, k, v, pos};
        return ggml_custom_4d(ctx, GGML_TYPE_F32, dim, 16, 1, q->ne[3], args, 4, run, GGML_N_TASKS_MAX, &layout);
    }
};
} // namespace moss_cpu::gqa
