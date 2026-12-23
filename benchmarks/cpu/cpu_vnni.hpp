#pragma once
#include "ggml.h"
#include "ggml-cpu.h"
#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512F__)
#define MTD_VNNI_AVAILABLE 1
#include <immintrin.h>
#include <algorithm>
#include <atomic>
#include <type_traits>
#include <vector>
#include <cstring>
#include <cstdint>
namespace moss_cpu {
// A decode-only Q4_0 x Q8_0 projection. Each block and its scale vector
// cover 16 adjacent output channels. The GGUF file and token embedding
// lookup are unchanged. One VNNI instruction processes
// four adjacent coefficients for every channel.
class VnniProjection {
    // Interleaving each 256-byte weight block with 32 bytes of scales
    // makes every other AVX-512 weight load straddle two cache lines.
    struct alignas(64) Block {
        uint32_t lanes[4][16];
    };
    struct alignas(32) Scale {
        uint16_t scale[16];
    };
    struct Input {
        uint32_t x[8];
        float scale;
        int32_t fix;
    };
    static constexpr size_t block_bytes = sizeof(Block) + sizeof(Scale);
    static_assert(block_bytes == 288);
    static_assert(sizeof(Input) == 40 && std::is_trivially_copyable_v<Input>);
    std::vector<Block> packed;
    std::vector<Scale> scales;
    std::atomic<uint64_t> calls{0}, rows{0};
    int blocks, n;
    static void prepare(ggml_tensor *y, int ith, int nth, void *ptr) {
        auto *p = static_cast<VnniProjection *>(ptr);
        if (ith >= y->ne[1])
            return;
        int nb = p->blocks;
        auto *x = y->src[0];
        thread_local std::vector<uint16_t> temp;
        // Q8_0 has a half-precision scale and 32 signed bytes per block.
        temp.resize(17 * nb);
        auto quantize = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
        for (int r = ith; r < x->ne[1]; r += nth) {
            quantize(static_cast<const float *>(x->data) + r * nb * 32, temp.data(), nb * 32);
            auto *out = static_cast<Input *>(y->data) + r * nb;
            for (int b = 0; b < nb; b++) {
                auto *src = temp.data() + b * 17;
                out[b].scale = ggml_fp16_to_fp32(*src);
                std::memcpy(out[b].x, src + 1, 32);
                int sum = 0;
                for (int k = 0; k < 32; k++)
                    sum += reinterpret_cast<const int8_t *>(src + 1)[k];
                // VPDPBUSD accepts unsigned nibbles. Subtract the Q4_0 zero
                // point once per activation block for all output channels.
                out[b].fix = -8 * sum;
            }
        }
    }
    // GCC 12 emits a separate VPBROADCASTD for each word of each row with
    // the intrinsic alone. Use the instruction's m32bcst operand directly.
    static inline __m512i dot_word(__m512i sum, __m512i weights, const uint32_t &x) {
#if defined(__GNUC__) && !defined(__clang__)
        __asm__("vpdpbusd {%2%{1to16%}, %1, %0|%0, %1, %2%{1to16%}}"
                : "+v"(sum) : "v"(weights), "m"(x));
        return sum;
#else
        return _mm512_dpbusd_epi32(sum, weights, _mm512_set1_epi32(x));
#endif
    }
    // Up to twelve rows share a weight load. Each keeps its FP32 total
    // and its current block's INT32 dot product in separate registers.
    static constexpr int tile_rows = 12;
    template <int R> void kernel(const Input *a, float *out, int start, int stop) const {
        for (int j = start; j < stop; j++) {
            __m512 result[R];
            for (int r = 0; r < R; r++)
                result[r] = _mm512_setzero_ps();
            const auto *w = packed.data() + j * blocks;
            const auto *ws_block = scales.data() + j * blocks;
            for (int b = 0; b < blocks; b++) {
                const auto *x = a + b;
                __m512i dot[R];
                for (int r = 0; r < R; r++)
                    dot[r] = _mm512_set1_epi32(x[r * blocks].fix);
                for (int l = 0; l < 4; l++) {
                    auto u = _mm512_loadu_si512(w[b].lanes[l]);
                    auto mask = _mm512_set1_epi8(15);
                    auto lo = _mm512_and_si512(u, mask);
                    auto hi = _mm512_and_si512(_mm512_srli_epi16(u, 4), mask);
                    for (int r = 0; r < R; r++) {
                        auto &s = x[r * blocks];
                        dot[r] = dot_word(dot[r], lo, s.x[l]);
                        dot[r] = dot_word(dot[r], hi, s.x[l + 4]);
                    }
                }
                auto *sc = reinterpret_cast<const __m256i *>(ws_block[b].scale);
                auto ws = _mm512_cvtph_ps(_mm256_loadu_si256(sc));
                for (int r = 0; r < R; r++) {
                    auto scale = _mm512_mul_ps(ws, _mm512_set1_ps(x[blocks * r].scale));
                    result[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot[r]), scale, result[r]);
                }
            }
            for (int r = 0; r < R; r++)
                _mm512_storeu_ps(out + j * 16 + r * n, result[r]);
        }
    }
    static void compute(ggml_tensor *y, int ith, int nth, void *ptr) {
        auto *p = static_cast<VnniProjection *>(ptr);
        if (ith == 0) {
            p->calls.fetch_add(1, std::memory_order_relaxed);
            p->rows.fetch_add(y->ne[1], std::memory_order_relaxed);
        }
        int nb = p->blocks, n = p->n;
        int first = (n / 16) * ith / nth, last = (n / 16) * (ith + 1) / nth;
        const auto *x = static_cast<const Input *>(y->src[0]->data);
        float *out = static_cast<float *>(y->data);
        // With more than one tile the next group needs the same
        // weights. Reuse a small strip in L2 instead of streaming an entire
        // (potentially vocabulary-sized) matrix a second time.
        const int strip = y->ne[1] > tile_rows ? std::max(1, int(128 * 1024 / (nb * block_bytes)))
                                               : last - first;
        for (int j = first; j < last; j += strip) {
            const int stop = std::min(last, j + strip);
            for (int at = 0; at < y->ne[1]; at += tile_rows) {
                int count = std::min(tile_rows, int(y->ne[1]) - at);
                switch (count) {
#define MTD_ROWS(r)                                                                                            \
    case r:                                                                                                    \
        p->kernel<r>(x + at * nb, out + at * n, j, stop);                                                      \
        break
                    MTD_ROWS(1);
                    MTD_ROWS(2);
                    MTD_ROWS(3);
                    MTD_ROWS(4);
                    MTD_ROWS(5);
                    MTD_ROWS(6);
                    MTD_ROWS(7);
                    MTD_ROWS(8);
                    MTD_ROWS(9);
                    MTD_ROWS(10);
                    MTD_ROWS(11);
                    MTD_ROWS(12);
#undef MTD_ROWS
                }
            }
        }
    }

  public:
    size_t bytes() const { return packed.size() * block_bytes; }
    uint64_t matrices() const { return calls.load(std::memory_order_relaxed); }
    uint64_t inputs() const { return rows.load(std::memory_order_relaxed); }
    explicit VnniProjection(const ggml_tensor *w) : blocks(w->ne[0] / 32), n(w->ne[1]) {
        GGML_ASSERT(w->type == GGML_TYPE_Q4_0 && ggml_is_matrix(w) && ggml_is_contiguous(w) && w->data &&
                    !w->extra && w->ne[0] % 32 == 0 && n % 16 == 0);
        GGML_ASSERT(ggml_row_size(GGML_TYPE_Q4_0, 32) == 18 && ggml_row_size(GGML_TYPE_Q8_0, 32) == 34);
        packed.resize(n / 16 * blocks);
        scales.resize(packed.size());
        for (int j = 0; j < n; j++)
            for (int b = 0; b < blocks; b++) {
                auto *src = static_cast<const uint8_t *>(w->data) + size_t(j) * w->nb[1] + b * 18;
                const auto index = (j / 16) * blocks + b;
                auto &blk = packed[index];
                std::memcpy(&scales[index].scale[j % 16], src, 2);
                for (int l = 0; l < 4; l++)
                    std::memcpy(&blk.lanes[l][j % 16], src + 2 + 4 * l, 4);
            }
    }
    ggml_tensor *project(ggml_context *ctx, ggml_tensor *x) {
        GGML_ASSERT(x->type == GGML_TYPE_F32 && ggml_is_matrix(x) && x->ne[0] == blocks * 32);
        if (!ggml_is_contiguous(x))
            x = ggml_cont(ctx, x);
        auto *a = ggml_custom_4d(ctx, GGML_TYPE_I32, blocks * sizeof(Input) / sizeof(int32_t), x->ne[1], 1, 1,
                                 &x, 1, prepare, GGML_N_TASKS_MAX, this);
        return ggml_custom_4d(ctx, GGML_TYPE_F32, n, x->ne[1], 1, 1, &a, 1, compute, GGML_N_TASKS_MAX, this);
    }
};
} // namespace moss_cpu
#endif
