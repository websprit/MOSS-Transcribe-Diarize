#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <future>
#include <vector>

namespace moss_cpu {
// Loading only. The caller resolves all tensor pointers before scheduling
// work and inserts the results into its map after joining. Workers write to
// disjoint vector elements, including when a single matrix is much larger.
template <typename Pack> void pack_matrices(size_t count, int threads, Pack pack) {
    const int workers = std::clamp(threads, 1, 4);
    if (workers == 1 || count < 2) {
        for (size_t i = 0; i < count; ++i)
            pack(i);
        return;
    }
    std::atomic<size_t> next{0};
    auto run = [&] {
        for (;;) {
            size_t i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= count)
                return;
            pack(i);
        }
    };
    // The loading thread participates. The standard library can defer
    // work if the OS cannot create an extra thread.
    std::vector<std::future<void>> jobs;
    for (int i = 1; i < workers && size_t(i) < count; ++i)
        jobs.emplace_back(std::async(run));
    run();
    for (auto &job : jobs)
        job.get();
}
} // namespace moss_cpu
