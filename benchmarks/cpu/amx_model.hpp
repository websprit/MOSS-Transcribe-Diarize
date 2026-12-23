#pragma once
#include "amx_projection.hpp"
#ifdef MTD_AMX_AVAILABLE
#include "cpu_pack.hpp"
#include <cstdio>
#include <unordered_map>
#include <vector>

namespace mtd_cpu::tiles {
// A second, expansion-friendly copy of the large projections. Decode continues
// to use ggml's compressed weights. The prefill graph uses fused QKV and gate/up.
class Stage {
    std::string name, precision;
    std::unordered_map<std::string, std::unique_ptr<Projection>> projections;
    size_t resident = 0;

  public:
    template <typename Lookup>
    Stage(const char *stage, const char *mode, int layers, std::initializer_list<const char *> suffixes,
          Lookup get, int threads)
        : name(stage), precision(mode) {
        auto f = format(mode);
        std::string prefix = name == "encoder" ? "enc.blk." : "qwen3.blk.";
        std::vector<const ggml_tensor *> source;
        for (int l = 0; l < layers; ++l) {
            for (auto *suffix : suffixes) {
                auto key = prefix + std::to_string(l) + "." + suffix;
                auto *w = get(key);
                if (!w || w->view_src || key != w->name)
                    throw std::invalid_argument("missing fused AMX matrix " + key);
                source.push_back(w);
            }
        }
        std::vector<std::unique_ptr<Projection>> packed(source.size());
        moss_cpu::pack_matrices(source.size(), threads, [&](size_t i) {
            packed[i] = std::make_unique<Projection>(source[i], f);
        });
        for (size_t i = 0; i < packed.size(); ++i) {
            resident += packed[i]->bytes();
            projections.emplace(source[i]->name, std::move(packed[i]));
        }
    }
    ggml_tensor *run(ggml_context *ctx, ggml_tensor *weight, ggml_tensor *value) const {
        return projections.at(weight->name)->project(ctx, value);
    }
    Projection *matrix(const std::string &key) const { return projections.at(key).get(); }
    ~Stage() {
        uint64_t calls = 0, rows = 0, used = 0;
        for (const auto &pair : projections) {
            const auto &w = pair.second;
            calls += w->matrices();
            used += w->matrices() > 0;
            rows += w->rows();
        }
        std::fprintf(
            stderr,
            "AMX_STAGE engine=%s stage=%s type=%s weights=%zu used=%llu calls=%llu rows=%llu bytes=%zu\n",
            engine, name.c_str(), precision.c_str(), projections.size(), (unsigned long long)used,
            (unsigned long long)calls, (unsigned long long)rows, resident);
    }
};
} // namespace mtd_cpu::tiles
#endif
