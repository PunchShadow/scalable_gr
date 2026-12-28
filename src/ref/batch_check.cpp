#include "ref/batch_check.h"

#include <algorithm>
#include <utility>

#include "ref/cpu_maze.h"

namespace sgr::ref {
namespace {

// Calls f(cell) on the cells of the box, all layers, until it returns true.
template <class F>
bool anyCell(const Grid& g, const Box& b, F f) {
    for (int l = 0; l < g.L; ++l)
        for (int x = b.lx; x <= b.ux; ++x)
            for (int y = b.ly; y <= b.uy; ++y)
                if (f(g.idx(l, x, y))) return true;
    return false;
}

}  // namespace

BatchCheck::BatchCheck(const Grid& g, const std::vector<int32_t>& cost,
                       const std::vector<int32_t>& viaCost, const std::vector<RerouteTask>& tasks,
                       int rounds, int maxRounds)
    : g_(g), viaCost_(viaCost), tasks_(tasks), rounds_(rounds), maxRounds_(maxRounds),
      prefix_(g.cells(), 0), owner_(static_cast<std::size_t>(g.N) * g.N, -1) {
    buildPrefix(g, cost.data(), prefix_.data());
    for (std::size_t i = 0; i < tasks.size(); ++i) {
        const Box& b = tasks[i].ebox;
        for (int x = b.lx; x <= b.ux; ++x)
            for (int y = b.ly; y <= b.uy; ++y) owner_[x * g.N + y] = static_cast<int32_t>(i);
    }
}

void BatchCheck::route(const RerouteTask& task, int32_t* dist, int32_t* prev) const {
    if (!task.exclusive)
        return runSchedule(g_, prefix_.data(), viaCost_.data(), task.ebox, rounds_, dist, prev);
    runSchedule(g_, prefix_.data(), viaCost_.data(), task.ebox, 0, dist, prev);
    std::vector<int32_t> last;
    for (int round = 0; round < maxRounds_; ++round) {
        last.assign(dist, dist + g_.cells());
        sweepAlong(g_, prefix_.data(), task.ebox, false, dist, prev);
        sweepAlong(g_, prefix_.data(), task.ebox, true, dist, prev);
        viaRelax(g_, viaCost_.data(), task.ebox, dist, prev);
        if (std::equal(last.begin(), last.end(), dist)) return;
    }
}

std::string BatchCheck::at(int owner, cell_t c) const {
    int l, x, y;
    g_.xyz(c, l, x, y);
    return (owner < 0 ? "no net" : "net " + std::to_string(tasks_[owner].net)) + ", cell (" +
           std::to_string(l) + ", " + std::to_string(x) + ", " + std::to_string(y) + "): ";
}

std::optional<std::string> BatchCheck::mismatch(const std::vector<char>& finished,
                                                std::vector<int32_t> before,
                                                const std::vector<int32_t>& dist,
                                                const std::vector<int32_t>& prev) const {
    std::optional<std::string> found;
    const auto distIs = [&](int owner, cell_t c, int32_t expected) {
        if (dist[c] != expected)
            found = at(owner, c) + "dist is " + std::to_string(dist[c]) + ", expected " +
                    std::to_string(expected);
        return dist[c] == expected;
    };

    // The reference stays inside the box it is given, so the nets can use the same arrays.
    std::vector<int32_t> expected = std::move(before), unused(expected.size());
    for (std::size_t i = 0; i < tasks_.size(); ++i) {
        const Box& box = tasks_[i].ebox;
        const int owner = static_cast<int>(i);
        if (finished[i]) {
            anyCell(g_, box, [&](cell_t c) { return !distIs(owner, c, INF_DIST); });
        } else if (!anyCell(g_, box, [&](cell_t c) { return expected[c] == 0; })) {
            found = "net " + std::to_string(tasks_[i].net) + " has no source";
        } else {
            route(tasks_[i], expected.data(), unused.data());
            anyCell(g_, box, [&](cell_t c) { return !distIs(owner, c, expected[c]); });
        }
        if (found) return found;
    }

    const Box storage{0, 0, g_.N - 1, g_.N - 1};
    anyCell(g_, storage, [&](cell_t c) {
        int l, x, y;
        g_.xyz(c, l, x, y);
        const int own = owner(x, y);
        if (own < 0 && !distIs(own, c, INF_DIST)) return true;
        const cell_t p = prev[c];
        int other = -1;
        if (p == c) return false;
        if (p >= 0 && p < g_.cells()) {
            g_.xyz(p, l, x, y);
            other = owner(x, y);
        }
        if (own >= 0 && other == own) return false;
        found = at(own, c) + "prev is cell " + std::to_string(p) + " of " +
                (other < 0 ? "no net" : "net " + std::to_string(tasks_[other].net));
        return true;
    });
    return found;
}

}  // namespace sgr::ref
