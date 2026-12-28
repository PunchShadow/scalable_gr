#include "stages/batching.h"

#include <algorithm>
#include <cstdint>

namespace sgr {
namespace {

int64_t area(const Box& b) { return int64_t(b.ux - b.lx + 1) * (b.uy - b.ly + 1); }

// Which batches cover each cell, one bit per batch, stored as one plane of the
// whole grid per 64 batches. One word of the OR over a box then tells which of
// 64 batches are free for it.
class Occupancy {
public:
    Occupancy(int width, int height)
        : width_(width), fullWords_(std::size_t(width) * height, 0) {}

    // The lowest batch that covers no cell of the box.
    int firstFree(const Box& b) const {
        // no batch in a leading full word of any cell of the box can take it
        int word = 0;
        forRows(b, [&](std::size_t at, int n) {
            for (int i = 0; i < n; ++i) word = std::max(word, fullWords_[at + i]);
        });
        for (; word < static_cast<int>(planes_.size()); ++word) {
            const uint64_t* plane = planes_[word].data();
            uint64_t taken = 0;
            for (int y = b.ly; y <= b.uy && taken != ~uint64_t(0); ++y) {
                const uint64_t* row = plane + std::size_t(y) * width_;
                for (int x = b.lx; x <= b.ux; ++x) taken |= row[x];
            }
            if (taken != ~uint64_t(0)) return word * 64 + __builtin_ctzll(~taken);
        }
        return word * 64;
    }

    void take(const Box& b, int batch) {
        const int word = batch / 64;
        if (word == static_cast<int>(planes_.size()))
            planes_.emplace_back(fullWords_.size(), 0);
        const uint64_t bit = uint64_t(1) << (batch % 64);
        forRows(b, [&](std::size_t at, int n) {
            for (std::size_t c = at; c < at + n; ++c) {
                planes_[word][c] |= bit;
                int& full = fullWords_[c];
                while (full < static_cast<int>(planes_.size()) && planes_[full][c] == ~uint64_t(0))
                    ++full;
            }
        });
    }

private:
    template <class F>
    void forRows(const Box& b, F f) const {
        for (int y = b.ly; y <= b.uy; ++y)
            f(std::size_t(y) * width_ + b.lx, b.ux - b.lx + 1);
    }

    int width_;
    std::vector<int> fullWords_;  // per cell, the number of leading all-ones words
    std::vector<std::vector<uint64_t>> planes_;
};

}  // namespace

std::vector<std::vector<int>> makeBatches(const std::vector<RerouteTask>& tasks) {
    std::vector<int> order, alone;
    int width = 0, height = 0;
    for (std::size_t i = 0; i < tasks.size(); ++i) {
        const RerouteTask& t = tasks[i];
        (t.exclusive ? alone : order).push_back(static_cast<int>(i));
        width = std::max(width, t.ebox.ux + 1);
        height = std::max(height, t.ebox.uy + 1);
    }
    std::sort(order.begin(), order.end(), [&](int l, int r) {
        const int64_t a = area(tasks[l].ebox), b = area(tasks[r].ebox);
        return a != b ? a > b : tasks[l].net > tasks[r].net;
    });
    std::sort(alone.begin(), alone.end(),
              [&](int l, int r) { return tasks[l].net < tasks[r].net; });

    Occupancy occupancy(width, height);
    std::vector<std::vector<int>> batches;
    for (int i : order) {
        const int batch = occupancy.firstFree(tasks[i].ebox);
        if (batch == static_cast<int>(batches.size())) batches.emplace_back();
        batches[batch].push_back(i);
        occupancy.take(tasks[i].ebox, batch);
    }
    for (int i : alone) batches.push_back({i});
    return batches;
}

}  // namespace sgr
