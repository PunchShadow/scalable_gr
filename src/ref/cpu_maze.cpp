#include "ref/cpu_maze.h"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <limits>
#include <queue>
#include <utility>

#include "core/error.h"

namespace sgr::ref {
namespace {

constexpr int64_t NONE = std::numeric_limits<int64_t>::max();

// Scratch space for relaxLine, reused from line to line.
struct Line {
    std::vector<cell_t> cells;  // ascending
    std::vector<int64_t> pos;   // non-decreasing; |pos[j] - pos[i]| is the cost i <-> j
    std::vector<int64_t> cand;  // best candidate of each position
    std::vector<int> from;      // and the position it comes from

    void resize(int n) {
        cells.resize(n);
        pos.resize(n);
        cand.resize(n);
        from.resize(n);
    }
};

// The min-plus closure of one line in two scans. Both only read dist, so every
// candidate comes from a value from before the call.
void relaxLine(Line& line, const int64_t* pos, int32_t* dist, int32_t* prev) {
    const int n = static_cast<int>(line.cells.size());

    // Sources below j: minimise old - pos; the first of equals is kept.
    int64_t best = NONE;
    int arg = -1;
    for (int j = 0; j < n; ++j) {
        line.cand[j] = arg < 0 ? NONE : best + pos[j];
        line.from[j] = arg;
        const int32_t d = dist[line.cells[j]];
        if (d < INF_DIST && d - pos[j] < best) {
            best = d - pos[j];
            arg = j;
        }
    }

    // Sources above j: minimise old + pos; the last of equals wins (lower cell).
    // They replace a source below j only when strictly cheaper.
    best = NONE;
    arg = -1;
    for (int j = n - 1; j >= 0; --j) {
        if (arg >= 0 && best - pos[j] < line.cand[j]) {
            line.cand[j] = best - pos[j];
            line.from[j] = arg;
        }
        const int32_t d = dist[line.cells[j]];
        if (d < INF_DIST && d + pos[j] <= best) {
            best = d + pos[j];
            arg = j;
        }
    }

    for (int j = 0; j < n; ++j) {
        const cell_t c = line.cells[j];
        if (line.cand[j] < INF_DIST && line.cand[j] < dist[c]) {
            dist[c] = static_cast<int32_t>(line.cand[j]);
            prev[c] = line.cells[line.from[j]];
        }
    }
}

// Whether the hop a -> b runs along one row (a wire) rather than a via stack.
// Layer 0 has no wires.
bool isWireHop(const Grid& g, cell_t a, cell_t b) {
    if (a >= g.N * g.N && a / g.N == b / g.N) return true;  // same layer and row
    int al, ax, ay, bl, bx, by;
    g.xyz(a, al, ax, ay);
    g.xyz(b, bl, bx, by);
    if (ax == bx && ay == by) return false;
    throw InternalError("path hop is neither a wire nor a via");
}

}  // namespace

void buildPrefix(const Grid& g, const int32_t* cost, int64_t* prefix) {
    for (cell_t row = g.N * g.N; row < g.cells(); row += g.N) {
        int64_t sum = 0;
        for (int j = 0; j < g.N; ++j) {
            prefix[row + j] = sum;
            sum += cost[row + j];
        }
    }
}

void reset(const Grid& g, const Box& box, int32_t* dist, int32_t* prev) {
    for (int l = 0; l < g.L; ++l)
        for (int x = box.lx; x <= box.ux; ++x)
            for (int y = box.ly; y <= box.uy; ++y) {
                const cell_t c = g.idx(l, x, y);
                if (dist[c] > 0) dist[c] = INF_DIST;
                prev[c] = c;
            }
}

void sweepAlong(const Grid& g, const int64_t* prefix, const Box& box, bool verticalLayers,
                int32_t* dist, int32_t* prev) {
    // rows are x on vertical layers and y on horizontal ones
    const int rowLo = verticalLayers ? box.lx : box.ly, rowHi = verticalLayers ? box.ux : box.uy;
    const int lo = verticalLayers ? box.ly : box.lx, hi = verticalLayers ? box.uy : box.ux;
    Line line;
    line.resize(hi - lo + 1);
    for (int l = 1; l < g.L; ++l) {
        if (g.vertical(l) != verticalLayers) continue;
        for (int row = rowLo; row <= rowHi; ++row) {
            const cell_t first = l * g.N * g.N + row * g.N + lo;
            for (int j = 0; j <= hi - lo; ++j) line.cells[j] = first + j;
            relaxLine(line, prefix + first, dist, prev);
        }
    }
}

void viaRelax(const Grid& g, const int32_t* viaCost, const Box& box, int32_t* dist,
              int32_t* prev) {
    Line line;
    line.resize(g.L);
    for (int x = box.lx; x <= box.ux; ++x)
        for (int y = box.ly; y <= box.uy; ++y) {
            int64_t height = 0;
            for (int l = 0; l < g.L; ++l) {
                const cell_t c = g.idx(l, x, y);
                line.cells[l] = c;
                line.pos[l] = height;
                height += viaCost[c];
            }
            relaxLine(line, line.pos.data(), dist, prev);
        }
}

void runSchedule(const Grid& g, const int64_t* prefix, const int32_t* viaCost, const Box& box,
                 int rounds, int32_t* dist, int32_t* prev) {
    reset(g, box, dist, prev);
    viaRelax(g, viaCost, box, dist, prev);
    for (int round = 0; round < rounds; ++round) {
        sweepAlong(g, prefix, box, false, dist, prev);
        sweepAlong(g, prefix, box, true, dist, prev);
        viaRelax(g, viaCost, box, dist, prev);
    }
}

int runUntilConverged(const Grid& g, const int64_t* prefix, const int32_t* viaCost,
                      const Box& box, int maxRounds, int32_t* dist, int32_t* prev) {
    runSchedule(g, prefix, viaCost, box, 0, dist, prev);
    const auto forCells = [&](const auto& f) {
        for (int l = 0; l < g.L; ++l)
            for (int x = box.lx; x <= box.ux; ++x)
                for (int y = box.ly; y <= box.uy; ++y) f(dist[g.idx(l, x, y)]);
    };
    std::vector<int32_t> last;
    for (int round = 0; round < maxRounds; ++round) {
        last.clear();
        forCells([&](int32_t d) { last.push_back(d); });
        sweepAlong(g, prefix, box, false, dist, prev);
        sweepAlong(g, prefix, box, true, dist, prev);
        viaRelax(g, viaCost, box, dist, prev);
        std::size_t i = 0;
        bool changed = false;
        forCells([&](int32_t d) { changed |= d != last[i++]; });
        if (!changed) return round;
    }
    return maxRounds;
}

void leastCost(const Grid& g, const int32_t* cost, const int32_t* viaCost, const Box& box,
               const int32_t* dist, int32_t* least) {
    using Item = std::pair<int32_t, cell_t>;
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> queue;
    for (int l = 0; l < g.L; ++l)
        for (int x = box.lx; x <= box.ux; ++x)
            for (int y = box.ly; y <= box.uy; ++y) {
                const cell_t c = g.idx(l, x, y);
                least[c] = dist[c] == 0 ? 0 : INF_DIST;
                if (least[c] == 0) queue.emplace(0, c);
            }
    while (!queue.empty()) {
        const auto [d, c] = queue.top();
        queue.pop();
        if (d != least[c]) continue;
        int l, x, y;
        g.xyz(c, l, x, y);
        const auto relax = [&, d = d](cell_t to, int32_t hop) {
            const int64_t through = static_cast<int64_t>(d) + hop;
            if (through < least[to]) {  // so below INF_DIST
                least[to] = static_cast<int32_t>(through);
                queue.emplace(least[to], to);
            }
        };
        if (l > 0) relax(g.down(c), viaCost[g.down(c)]);
        if (l + 1 < g.L) relax(g.up(c), viaCost[c]);
        if (l == 0) continue;  // no wires there
        const bool vertical = g.vertical(l);
        if (vertical ? y > box.ly : x > box.lx) relax(c - 1, cost[c - 1]);
        if (vertical ? y < box.uy : x < box.ux) relax(c + 1, cost[c]);
    }
}

Pick selectTarget(const RerouteTask& task, const std::vector<char>& termDone,
                  const int32_t* dist) {
    Pick pick{-1, -1};
    int32_t best = INF_DIST;
    for (std::size_t t = 0; t < task.terms.size(); ++t) {
        if (termDone[t]) continue;
        // terminals and their cells come in ascending order: the first minimum wins
        for (cell_t c : task.terms[t].cells)
            if (dist[c] < best) {
                best = dist[c];
                pick = {static_cast<int>(t), c};
            }
    }
    return pick;
}

std::vector<cell_t> backtrace(const Grid& g, cell_t target, const int32_t* dist,
                              const int32_t* prev) {
    std::vector<cell_t> path{target};
    for (cell_t c = target; dist[c] != 0;) {
        const cell_t p = prev[c];
        if (p == c || p < 0 || p >= g.cells() ||
            path.size() >= static_cast<std::size_t>(g.cells()))
            throw InternalError("backtrace does not reach a source");
        isWireHop(g, c, p);  // throws for any other hop
        path.push_back(p);
        c = p;
    }
    return path;
}

int64_t pathCost(const Grid& g, const int64_t* prefix, const int32_t* viaCost,
                 const std::vector<cell_t>& path) {
    int64_t total = 0;
    for (std::size_t i = 1; i < path.size(); ++i) {
        const cell_t a = std::min(path[i - 1], path[i]), b = std::max(path[i - 1], path[i]);
        if (isWireHop(g, a, b))
            total += prefix[b] - prefix[a];
        else
            for (cell_t c = a; c != b; c = g.up(c)) total += viaCost[c];
    }
    return total;
}

NetRoute pathToRoute(const Grid& g, const std::vector<cell_t>& path) {
    NetRoute route;
    for (std::size_t i = 1; i < path.size(); ++i) {
        // the lower index is also the lower layer
        const cell_t a = std::min(path[i - 1], path[i]), b = std::max(path[i - 1], path[i]);
        if (isWireHop(g, a, b))
            route.wires.insert(route.wires.end(), {a, b - a});
        else
            for (cell_t c = a; c != b; c = g.up(c)) route.vias.push_back(c);
    }
    return route;
}

}  // namespace sgr::ref
