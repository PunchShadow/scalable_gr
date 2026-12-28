#include <catch2/catch.hpp>

#include <algorithm>
#include <chrono>

#include "batch_helpers.h"
#include "stages/batching.h"

using namespace sgr;

namespace {

using Batches = std::vector<std::vector<int>>;

// The brief's rule as written: each batch scans the remaining tasks in sorted
// order and takes every one that overlaps nothing already in it.
Batches naiveBatches(const std::vector<RerouteTask>& tasks) {
    const auto area = [&](int i) {
        const Box& b = tasks[i].ebox;
        return int64_t(b.ux - b.lx + 1) * (b.uy - b.ly + 1);
    };
    std::vector<int> rest, alone;
    for (std::size_t i = 0; i < tasks.size(); ++i)
        (tasks[i].exclusive ? alone : rest).push_back(static_cast<int>(i));
    std::sort(rest.begin(), rest.end(), [&](int l, int r) {
        return area(l) != area(r) ? area(l) > area(r) : tasks[l].net > tasks[r].net;
    });
    std::sort(alone.begin(), alone.end(),
              [&](int l, int r) { return tasks[l].net < tasks[r].net; });
    Batches batches;
    while (!rest.empty()) {
        std::vector<int> batch, left;
        for (int i : rest) {
            const Box& a = tasks[i].ebox;
            const bool clash = std::any_of(batch.begin(), batch.end(), [&](int j) {
                const Box& b = tasks[j].ebox;
                return a.lx <= b.ux && b.lx <= a.ux && a.ly <= b.uy && b.ly <= a.uy;
            });
            (clash ? left : batch).push_back(i);
        }
        batches.push_back(batch);
        rest = left;
    }
    for (int i : alone) batches.push_back({i});
    return batches;
}

}  // namespace

TEST_CASE("batches are disjoint, ordered and deterministic") {
    // A, B, C, D, E with net ids 10..14; areas 36, 16, 16, 9, 10
    const std::vector<RerouteTask> tasks = boxTasks(
        {{0, 0, 5, 5}, {6, 0, 9, 3}, {5, 5, 8, 8}, {0, 7, 2, 9}, {10, 5, 11, 9}}, 10);
    const Batches batches = makeBatches(tasks);
    // sorted A, C, B, E, D; C shares cell (5, 5) with A, while B only touches it
    REQUIRE(batches == Batches{{0, 1, 4, 3}, {2}});
    REQUIRE(makeBatches(tasks) == batches);
    REQUIRE(validBatches(tasks, batches));
}

TEST_CASE("exclusive tasks come last, alone, by ascending net id") {
    std::vector<RerouteTask> tasks =
        boxTasks({{0, 0, 9, 9}, {0, 0, 1, 1}, {0, 0, 9, 9}, {5, 5, 6, 6}});
    tasks[0].exclusive = tasks[2].exclusive = true;
    std::swap(tasks[0].net, tasks[2].net);
    REQUIRE(makeBatches(tasks) == Batches{{3, 1}, {2}, {0}});
    REQUIRE(makeBatches({}).empty());
}

TEST_CASE("batching matches the naive rule on random boxes") {
    // the first set is sparse enough for large batches, the second needs
    // several hundred batches
    for (const auto& boxes : {randomBoxes(2000, 200, 30, 1), randomBoxes(2000, 40, 30, 2)}) {
        std::vector<RerouteTask> tasks = boxTasks(boxes);
        for (std::size_t i = 0; i < tasks.size(); i += 401) tasks[i].exclusive = true;
        const Batches batches = makeBatches(tasks);
        REQUIRE(batches == naiveBatches(tasks));
        REQUIRE(validBatches(tasks, batches));
    }
}

TEST_CASE("batching 200k boxes is fast") {
    const std::vector<RerouteTask> tasks = boxTasks(randomBoxes(200000, 1400, 30, 3));
    const auto start = std::chrono::steady_clock::now();
    const Batches batches = makeBatches(tasks);
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    REQUIRE(validBatches(tasks, batches));
#ifdef NDEBUG
    REQUIRE(seconds < 10);
#else
    (void)seconds;
#endif
}
