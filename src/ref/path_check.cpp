#include "ref/path_check.h"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "core/error.h"
#include "ref/cpu_maze.h"

namespace sgr::ref {
namespace {

void requireBoxes(const Grid& g, const std::vector<RerouteTask>& tasks) {
    std::vector<char> owned(static_cast<std::size_t>(g.N) * g.N, 0);
    for (const RerouteTask& task : tasks) {
        const auto reject = [&](const char* why) {
            throw std::invalid_argument("the task of net " + std::to_string(task.net) + why);
        };
        const Box& b = task.ebox;
        if (b.lx < 0 || b.ly < 0 || b.lx > b.ux || b.ly > b.uy || b.ux >= g.X || b.uy >= g.Y)
            reject(" has an ebox outside the layout");
        for (int x = b.lx; x <= b.ux; ++x)
            for (int y = b.ly; y <= b.uy; ++y)
                if (std::exchange(owned[x * g.N + y], 1)) reject(" shares its ebox with another");
        if (task.terms.empty()) reject(" has no terminal");
        for (const Terminal& term : task.terms)
            for (cell_t c : term.cells) {
                int l = 0, x = -1, y = -1;
                if (c >= 0 && c < g.cells()) g.xyz(c, l, x, y);
                if (x < b.lx || x > b.ux || y < b.ly || y > b.uy)
                    reject(" has a terminal outside its ebox");
            }
    }
}

}  // namespace

PathCheck checkPaths(const Grid& g, const std::vector<int32_t>& cost,
                     const std::vector<int32_t>& viaCost, const std::vector<RerouteTask>& tasks,
                     std::optional<int> rounds, int maxRounds) {
    requireBoxes(g, tasks);
    std::vector<int64_t> prefix(g.cells(), 0);
    buildPrefix(g, cost.data(), prefix.data());
    // the tasks stay in their boxes, so they can share the arrays
    std::vector<int32_t> dist(g.cells(), INF_DIST), prev(g.cells()), least(g.cells());

    PathCheck check;
    for (const RerouteTask& task : tasks) {
        std::vector<char> done(task.terms.size(), 0);
        const auto attach = [&](int term) {
            done[term] = 1;
            for (cell_t c : task.terms[term].cells) dist[c] = 0;
        };
        attach(0);
        std::vector<std::vector<cell_t>>& paths = check.paths.emplace_back();
        while (std::count(done.begin(), done.end(), 0) > 0) {
            // before the schedule, which keeps of dist only the routed set
            leastCost(g, cost.data(), viaCost.data(), task.ebox, dist.data(), least.data());
            int32_t best = INF_DIST;
            for (std::size_t t = 0; t < task.terms.size(); ++t)
                if (!done[t])
                    for (cell_t c : task.terms[t].cells) best = std::min(best, least[c]);

            if (rounds && !task.exclusive)
                runSchedule(g, prefix.data(), viaCost.data(), task.ebox, *rounds, dist.data(),
                            prev.data());
            else
                check.mostRounds = std::max(
                    check.mostRounds, runUntilConverged(g, prefix.data(), viaCost.data(),
                                                        task.ebox, maxRounds, dist.data(),
                                                        prev.data()));
            const Pick pick = selectTarget(task, done, dist.data());
            if (pick.term < 0) {
                ++check.stalled;
                check.missed += best < INF_DIST;
                paths.emplace_back();
                break;
            }
            std::vector<cell_t> path = backtrace(g, pick.target, dist.data(), prev.data());
            const int64_t actual = pathCost(g, prefix.data(), viaCost.data(), path);
            if (actual < best) throw InternalError("a path costs less than the least cost");
            ++check.attached;
            check.aboveLeast += actual > best;
            check.cost += actual;
            check.least += best;
            if (best > 0) check.worst = std::max(check.worst, static_cast<double>(actual) / best);

            const NetRoute route = pathToRoute(g, path);
            for (std::size_t w = 0; w < route.wires.size(); w += 2)
                for (int k = 0; k <= route.wires[w + 1]; ++k) dist[route.wires[w] + k] = 0;
            for (cell_t c : route.vias) dist[c] = dist[g.up(c)] = 0;
            attach(pick.term);
            paths.push_back(std::move(path));
        }
    }
    return check;
}

}  // namespace sgr::ref
