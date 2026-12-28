#pragma once

// Test-only helpers for batching.

#include <algorithm>
#include <cstddef>
#include <random>
#include <vector>

#include "stages/ripup.h"

namespace sgr {

// Task i gets net id i; only the fields batching reads are set.
inline std::vector<RerouteTask> boxTasks(const std::vector<Box>& boxes, int firstNet = 0) {
    std::vector<RerouteTask> tasks(boxes.size());
    for (std::size_t i = 0; i < boxes.size(); ++i) {
        tasks[i].net = firstNet + static_cast<int>(i);
        tasks[i].box = tasks[i].ebox = boxes[i];
    }
    return tasks;
}

// `count` boxes with sides 1..maxSide inside size x size.
inline std::vector<Box> randomBoxes(int count, int size, int maxSide, unsigned seed) {
    std::mt19937 rng(seed);
    const auto below = [&](int n) { return static_cast<int>(rng() % static_cast<unsigned>(n)); };
    std::vector<Box> boxes;
    for (int i = 0; i < count; ++i) {
        const int w = 1 + below(maxSide), h = 1 + below(maxSide);
        const int lx = below(size - w + 1), ly = below(size - h + 1);
        boxes.push_back({lx, ly, lx + w - 1, ly + h - 1});
    }
    return boxes;
}

// Every task in exactly one batch, and the boxes of a batch share no cell.
inline bool validBatches(const std::vector<RerouteTask>& tasks,
                         const std::vector<std::vector<int>>& batches) {
    int width = 0, height = 0;
    for (const RerouteTask& t : tasks) {
        width = std::max(width, t.ebox.ux + 1);
        height = std::max(height, t.ebox.uy + 1);
    }
    std::vector<int> owner(std::size_t(width) * height, -1);  // last batch at each cell
    std::vector<char> seen(tasks.size(), 0);
    std::size_t placed = 0;
    for (std::size_t b = 0; b < batches.size(); ++b)
        for (int i : batches[b]) {
            if (seen.at(i)++) return false;
            ++placed;
            const Box& box = tasks[i].ebox;
            for (int y = box.ly; y <= box.uy; ++y)
                for (int x = box.lx; x <= box.ux; ++x) {
                    int& o = owner[std::size_t(y) * width + x];
                    if (o == static_cast<int>(b)) return false;
                    o = static_cast<int>(b);
                }
        }
    return placed == tasks.size();
}

}  // namespace sgr
