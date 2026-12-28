// Timing on a real snapshot; hidden, so the default run skips it:
//   SGR_REAL_SNAP=work/snap/<design>.snap [SGR_BATCH_CAP=100] build/sgr_tests "[.real]"

#include <catch2/catch.hpp>

#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>

#include "batch_helpers.h"
#include "stages/batching.h"
#include "stages/ripup.h"

using namespace sgr;

TEST_CASE("rip-up and batching on a real snapshot", "[.real]") {
    const char* path = std::getenv("SGR_REAL_SNAP");
    REQUIRE(path != nullptr);
    const char* cap = std::getenv("SGR_BATCH_CAP");
    using Clock = std::chrono::steady_clock;
    const auto seconds = [](Clock::time_point from) {
        return std::chrono::duration<double>(Clock::now() - from).count();
    };
    const auto peakGb = [] {
        rusage u{};
        getrusage(RUSAGE_SELF, &u);
        return u.ru_maxrss / 1048576.0;  // ru_maxrss is in KiB
    };

    auto t = Clock::now();
    State st = loadState(path);
    std::printf("load    %.2f s, peak %.2f GB\n", seconds(t), peakGb());

    t = Clock::now();
    const RipupResult r = ripupNetLevel(st);
    std::printf("ripup   %.2f s, peak %.2f GB, %zu tasks, %lld wire edges, %lld vias\n",
                seconds(t), peakGb(), r.tasks.size(),
                static_cast<long long>(r.rippedWireEdges), static_cast<long long>(r.rippedVias));

    t = Clock::now();
    const auto batches = makeBatches(r.tasks, st.snap.grid, cap ? std::atoi(cap) : 0);
    const double batchSeconds = seconds(t);
    std::size_t largest = 0;
    for (const auto& b : batches) largest = std::max(largest, b.size());
    std::printf("batches %.2f s, peak %.2f GB, %zu batches, largest %zu\n", batchSeconds,
                peakGb(), batches.size(), largest);

    int64_t areaSum = 0;
    for (const RerouteTask& task : r.tasks)
        areaSum += int64_t(task.ebox.ux - task.ebox.lx + 1) * (task.ebox.uy - task.ebox.ly + 1);
    std::printf("mean ebox area %.1f\n", double(areaSum) / std::max<std::size_t>(r.tasks.size(), 1));

    REQUIRE(validBatches(r.tasks, batches));
    REQUIRE(batchSeconds < 60);
}
