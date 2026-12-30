#include <catch2/catch.hpp>

#include <algorithm>
#include <cstdlib>
#include <random>
#include <vector>

#include "core/error.h"
#include "ref/cpu_maze.h"
#include "synth.h"

using namespace sgr;

namespace {

constexpr int32_t VIA = 400, WIRE = 100;

// Costs of S1's size: every valid edge 100, the others blocked, every via 400.
struct Maze {
    Grid g;
    std::vector<int32_t> cost, viaCost, dist, prev;
    std::vector<int64_t> prefix;

    explicit Maze(const Grid& grid)
        : g(grid), cost(g.cells(), GGR_INF_COST), viaCost(g.cells(), VIA),
          dist(g.cells(), INF_DIST), prev(g.cells()), prefix(g.cells(), 0) {
        for (cell_t c = 0; c < g.cells(); ++c) {
            if (g.validEdge(c)) cost[c] = WIRE;
            prev[c] = c;
        }
        build();
    }
    void build() { ref::buildPrefix(g, cost.data(), prefix.data()); }
    void run(const Box& box, int rounds) {
        ref::runSchedule(g, prefix.data(), viaCost.data(), box, rounds, dist.data(), prev.data());
    }
    std::vector<cell_t> trace(cell_t target) const {
        return ref::backtrace(g, target, dist.data(), prev.data());
    }
    int64_t costOf(const std::vector<cell_t>& path) const {
        return ref::pathCost(g, prefix.data(), viaCost.data(), path);
    }
};

Grid s1Grid() { return makeS1().grid; }

// The other layer orientation, and X == N: a horizontal row ends in storage slot N - 1.
Grid fullRowGrid() { return {5, 16, 11, 16, 1}; }

// The brief's definition, literally: for every j the best over every i != j,
// reading only pre-call values; the first (smallest) cell wins a tie. `between`
// is the cost of getting from position i to position j.
template <class Between>
void bruteLine(const std::vector<cell_t>& cells, Between between, const std::vector<int32_t>& old,
               std::vector<int32_t>& dist, std::vector<int32_t>& prev) {
    const int n = static_cast<int>(cells.size());
    for (int j = 0; j < n; ++j) {
        int64_t best = INF_DIST;
        cell_t from = -1;
        for (int i = 0; i < n; ++i) {
            if (i == j || old[cells[i]] >= INF_DIST) continue;
            const int64_t cand = old[cells[i]] + between(std::min(i, j), std::max(i, j));
            if (cand < best) {
                best = cand;
                from = cells[i];
            }
        }
        if (from >= 0 && best < old[cells[j]]) {
            dist[cells[j]] = static_cast<int32_t>(best);
            prev[cells[j]] = from;
        }
    }
}

int below(std::mt19937& rng, int n) { return static_cast<int>(rng() % static_cast<unsigned>(n)); }

// Random costs (some blocked, some zero) and random dist with several sources,
// unreached cells and values just short of INF_DIST.
void randomize(Maze& m, std::mt19937& rng, int blockedPercent) {
    const auto randomCost = [&]() -> int32_t {
        const int k = below(rng, 100);
        if (k < blockedPercent) return GGR_INF_COST;
        return k >= 95 ? 0 : 1 + below(rng, 500);
    };
    for (cell_t c = 0; c < m.g.cells(); ++c) {
        m.cost[c] = randomCost();
        m.viaCost[c] = randomCost();
        const int k = below(rng, 100);
        m.dist[c] = k < 50   ? INF_DIST
                    : k < 60 ? INF_DIST - 1 - below(rng, 2000)
                    : k < 65 ? 0
                             : below(rng, 5000);
        m.prev[c] = below(rng, m.g.cells());  // kept by cells that do not improve
    }
    m.build();
}

Box randomBox(const Grid& g, std::mt19937& rng) {
    const int lx = below(rng, g.X), ly = below(rng, g.Y);
    return {lx, ly, lx + below(rng, g.X - lx), ly + below(rng, g.Y - ly)};
}

}  // namespace

TEST_CASE("buildPrefix sums each row from zero") {
    Maze m(s1Grid());
    std::mt19937 rng(1);
    randomize(m, rng, 30);
    const int N = m.g.N;
    for (int l = 1; l < m.g.L; ++l)
        for (int r = 0; r < N; ++r) {
            int64_t sum = 0;
            for (int j = 0; j < N; ++j) {
                const cell_t c = l * N * N + r * N + j;
                REQUIRE(m.prefix[c] == sum);
                sum += m.cost[c];
            }
        }
}

TEST_CASE("reset clears everything but the sources inside the box") {
    Maze m(s1Grid());
    std::mt19937 rng(2);
    randomize(m, rng, 10);
    const std::vector<int32_t> dist = m.dist, prev = m.prev;
    const Box box{2, 3, 7, 8};
    ref::reset(m.g, box, m.dist.data(), m.prev.data());
    for (cell_t c = 0; c < m.g.cells(); ++c) {
        int l, x, y;
        m.g.xyz(c, l, x, y);
        const bool inside = x >= box.lx && x <= box.ux && y >= box.ly && y <= box.uy;
        REQUIRE(m.dist[c] == (!inside ? dist[c] : dist[c] > 0 ? INF_DIST : 0));
        REQUIRE(m.prev[c] == (inside ? c : prev[c]));
    }
}

TEST_CASE("sweepAlong equals the quadratic definition on random segments") {
    Maze m(GENERATE(s1Grid(), fullRowGrid()));
    const Grid& g = m.g;
    std::mt19937 rng(3);
    int segments = 0, atLastSlot = 0;
    for (int trial = 0; trial < 200; ++trial) {
        randomize(m, rng, trial % 2 ? 60 : 10);
        const Box box = randomBox(g, rng);
        const bool vertical = trial / 2 % 2 == 0;
        const std::vector<int32_t> old = m.dist;
        std::vector<int32_t> dist = m.dist, prev = m.prev;
        for (int l = 1; l < g.L; ++l) {
            if (g.vertical(l) != vertical) continue;
            for (int r = vertical ? box.lx : box.ly; r <= (vertical ? box.ux : box.uy); ++r) {
                std::vector<cell_t> cells;
                for (int a = vertical ? box.ly : box.lx; a <= (vertical ? box.uy : box.ux); ++a)
                    cells.push_back(vertical ? g.idx(l, r, a) : g.idx(l, a, r));
                const auto between = [&](int i, int j) {
                    int64_t sum = 0;
                    for (int k = i; k < j; ++k) sum += m.cost[cells[k]];
                    return sum;
                };
                bruteLine(cells, between, old, dist, prev);
                ++segments;
                atLastSlot += cells.back() % g.N == g.N - 1;
            }
        }
        ref::sweepAlong(g, m.prefix.data(), box, vertical, m.dist.data(), m.prev.data());
        REQUIRE(m.dist == dist);
        REQUIRE(m.prev == prev);
    }
    REQUIRE(segments >= 200);
    REQUIRE((atLastSlot > 0) == (g.X == g.N));
}

TEST_CASE("viaRelax equals the quadratic definition on random stacks") {
    Maze m(Grid{9, 6, 5, 8, 1});
    const Grid& g = m.g;
    std::mt19937 rng(4);
    int stacks = 0;
    for (int trial = 0; trial < 100; ++trial) {
        randomize(m, rng, trial % 2 ? 60 : 10);
        const Box box = randomBox(g, rng);
        const std::vector<int32_t> old = m.dist;
        std::vector<int32_t> dist = m.dist, prev = m.prev;
        for (int x = box.lx; x <= box.ux; ++x)
            for (int y = box.ly; y <= box.uy; ++y) {
                std::vector<cell_t> cells;
                for (int l = 0; l < g.L; ++l) cells.push_back(g.idx(l, x, y));
                const auto between = [&](int i, int j) {
                    int64_t sum = 0;
                    for (int k = i; k < j; ++k) sum += m.viaCost[cells[k]];
                    return sum;
                };
                bruteLine(cells, between, old, dist, prev);
                ++stacks;
            }
        ref::viaRelax(g, m.viaCost.data(), box, m.dist.data(), m.prev.data());
        REQUIRE(m.dist == dist);
        REQUIRE(m.prev == prev);
    }
    REQUIRE(stacks >= 200);
}

TEST_CASE("runSchedule is reset, via, then rounds of H, V, via") {
    Maze m(s1Grid());
    std::mt19937 rng(5);
    for (int trial = 0; trial < 20; ++trial) {
        randomize(m, rng, 20);
        const Box box = randomBox(m.g, rng);
        std::vector<int32_t> dist = m.dist, prev = m.prev;
        ref::reset(m.g, box, dist.data(), prev.data());
        ref::viaRelax(m.g, m.viaCost.data(), box, dist.data(), prev.data());
        for (int round = 0; round < 3; ++round) {
            ref::sweepAlong(m.g, m.prefix.data(), box, false, dist.data(), prev.data());
            ref::sweepAlong(m.g, m.prefix.data(), box, true, dist.data(), prev.data());
            ref::viaRelax(m.g, m.viaCost.data(), box, dist.data(), prev.data());
        }
        m.run(box, 3);
        REQUIRE(m.dist == dist);
        REQUIRE(m.prev == prev);
        // every reached cell traces back to a source at no more than its dist
        for (cell_t c = 0; c < m.g.cells(); ++c) {
            int l, x, y;
            m.g.xyz(c, l, x, y);
            if (x < box.lx || x > box.ux || y < box.ly || y > box.uy || m.dist[c] >= INF_DIST)
                continue;
            const std::vector<cell_t> path = m.trace(c);
            REQUIRE(m.dist[path.back()] == 0);
            REQUIRE(m.costOf(path) <= m.dist[c]);
        }
    }
}

TEST_CASE("straight connection costs 4 vias + 9 edges") {
    Maze m(s1Grid());
    const Grid& g = m.g;
    m.dist[g.idx(0, 1, 1)] = 0;
    m.run({1, 1, 10, 1}, 1);
    REQUIRE(m.dist[g.idx(0, 10, 1)] == 4 * VIA + 9 * WIRE);
    const std::vector<cell_t> path = m.trace(g.idx(0, 10, 1));
    REQUIRE(path.front() == g.idx(0, 10, 1));
    REQUIRE(path.back() == g.idx(0, 1, 1));
    REQUIRE(m.costOf(path) == 2500);
    const NetRoute r = ref::pathToRoute(g, path);
    std::vector<int32_t> vias = r.vias;
    std::sort(vias.begin(), vias.end());
    std::vector<int32_t> expected{g.idx(0, 1, 1), g.idx(1, 1, 1), g.idx(0, 10, 1), g.idx(1, 10, 1)};
    std::sort(expected.begin(), expected.end());
    REQUIRE(vias == expected);
    REQUIRE(r.wires == std::vector<int32_t>{g.idx(2, 1, 1), 9});
}

TEST_CASE("L-shaped connection needs two rounds") {
    Maze m(s1Grid());
    const Grid& g = m.g;
    const Box box{1, 1, 6, 5};
    const cell_t source = g.idx(0, 1, 1), target = g.idx(0, 6, 5);
    m.dist[source] = 0;
    m.run(box, 1);
    REQUIRE(m.dist[target] == INF_DIST);
    m.run(box, 2);
    REQUIRE(m.dist[target] == 4 * VIA + 9 * WIRE);
    const std::vector<cell_t> path = m.trace(target);
    REQUIRE(path.back() == source);
    REQUIRE(m.costOf(path) == 2500);
}

// Two walls that a path from (0, 5) to (11, 5) can only pass for nothing at opposite ends:
// the cheapest one has five straight pieces.
Maze serpentine() {
    Maze m(s1Grid());
    for (int l : {2, 4}) {
        for (int y = 0; y <= 7; ++y) m.cost[m.g.idx(l, 3, y)] = 5000;
        for (int y = 2; y <= 9; ++y) m.cost[m.g.idx(l, 7, y)] = 5000;
    }
    m.build();
    m.dist[m.g.idx(0, 0, 5)] = 0;
    return m;
}

TEST_CASE("a path of five pieces needs five rounds") {
    Maze m = serpentine();
    const Grid& g = m.g;
    const Box box{0, 0, g.X - 1, g.Y - 1};
    const cell_t target = g.idx(0, 11, 5);
    std::vector<int32_t> least(g.cells(), -1);
    ref::leastCost(g, m.cost.data(), m.viaCost.data(), box, m.dist.data(), least.data());
    // up 3, across the first wall, down 7, across the second, up 4, with a via at every turn
    REQUIRE(least[target] == 6 * VIA + 25 * WIRE);

    // three pieces: up 3, along y = 8 through the second wall, down 3
    m.run(box, 3);
    REQUIRE(m.dist[target] == 4 * VIA + 16 * WIRE + 5000);
    REQUIRE(m.costOf(m.trace(target)) == m.dist[target]);
    m.run(box, 4);
    REQUIRE(m.dist[target] > least[target]);
    m.run(box, 5);
    REQUIRE(m.dist[target] == least[target]);
    REQUIRE(m.costOf(m.trace(target)) == least[target]);

    const int rounds = ref::runUntilConverged(g, m.prefix.data(), m.viaCost.data(), box, 64,
                                              m.dist.data(), m.prev.data());
    REQUIRE(rounds >= 5);
    REQUIRE(rounds < 64);
    REQUIRE(m.dist[target] == least[target]);
    // the rounds that are given, and no more
    REQUIRE(ref::runUntilConverged(g, m.prefix.data(), m.viaCost.data(), box, 3, m.dist.data(),
                                   m.prev.data()) == 3);
    REQUIRE(m.dist[target] == 4 * VIA + 16 * WIRE + 5000);
}

TEST_CASE("sweeps until nothing changes give the least cost of Dijkstra's algorithm") {
    std::mt19937 rng(7);
    int most = 0, unreachable = 0;
    for (int trial = 0; trial < 200; ++trial) {
        Maze m(trial % 2 ? fullRowGrid() : s1Grid());
        const Grid& g = m.g;
        for (cell_t c = 0; c < g.cells(); ++c) {
            if (m.cost[c] == WIRE)
                m.cost[c] = below(rng, 12) == 0 ? GGR_INF_COST : 1 + below(rng, trial % 3 ? 900 : 3);
            m.viaCost[c] = 1 + below(rng, 700);
        }
        m.build();
        const Box box = randomBox(g, rng);
        // sources in and around the box, and other values that the reset has to clear
        for (int k = 1 + below(rng, 3); k > 0; --k)
            m.dist[g.idx(below(rng, g.L), below(rng, g.X), below(rng, g.Y))] = 0;
        for (int k = 0; k < 20; ++k) {
            int32_t& d = m.dist[g.idx(below(rng, g.L), below(rng, g.X), below(rng, g.Y))];
            if (d != 0) d = 1 + below(rng, 50);
        }
        const std::vector<int32_t> before = m.dist;
        std::vector<int32_t> least(g.cells(), -1);
        ref::leastCost(g, m.cost.data(), m.viaCost.data(), box, m.dist.data(), least.data());
        const int rounds = ref::runUntilConverged(g, m.prefix.data(), m.viaCost.data(), box, 64,
                                                  m.dist.data(), m.prev.data());
        REQUIRE(rounds < 64);
        most = std::max(most, rounds);
        INFO("trial " << trial);
        for (cell_t c = 0; c < g.cells(); ++c) {
            int l, x, y;
            g.xyz(c, l, x, y);
            if (x < box.lx || x > box.ux || y < box.ly || y > box.uy) {
                REQUIRE(m.dist[c] == before[c]);
                REQUIRE(least[c] == -1);
            } else {
                REQUIRE(m.dist[c] == least[c]);
                unreachable += least[c] == INF_DIST;
            }
        }
    }
    REQUIRE(most > 5);
    REQUIRE(unreachable > 100);
}

TEST_CASE("sweep never leaves the box and never crosses a blocked source") {
    Maze m(s1Grid());
    const Grid& g = m.g;
    const Box box{2, 2, 5, 5};
    for (cell_t c = 0; c < g.cells(); ++c) {
        int l, x, y;
        g.xyz(c, l, x, y);
        if (x < box.lx || x > box.ux || y < box.ly || y > box.uy) {
            m.dist[c] = 7;  // a tempting source just outside
            m.prev[c] = 3;
        }
    }
    m.dist[g.idx(0, 3, 3)] = 0;
    std::vector<int32_t> dist = m.dist, prev = m.prev;
    m.run(box, 2);
    int reached = 0;
    for (cell_t c = 0; c < g.cells(); ++c) {
        int l, x, y;
        g.xyz(c, l, x, y);
        if (x < box.lx || x > box.ux || y < box.ly || y > box.uy) {
            REQUIRE(m.dist[c] == dist[c]);
            REQUIRE(m.prev[c] == prev[c]);
        } else {
            // the cheapest way in is from the source, never from the 7s outside
            REQUIRE((m.dist[c] == 0 || m.dist[c] >= VIA));
            reached += m.dist[c] < INF_DIST;
        }
    }
    REQUIRE(reached == 4 * 4 * g.L);

    // without a source nothing changes
    Maze empty(g);
    dist = empty.dist;
    prev = empty.prev;
    empty.run(box, 2);
    REQUIRE(empty.dist == dist);
    REQUIRE(empty.prev == prev);
}

TEST_CASE("target already on the routed set") {
    Maze m(s1Grid());
    const Grid& g = m.g;
    const cell_t cell = g.idx(2, 4, 4);
    RerouteTask task;
    task.terms = {{{g.idx(2, 3, 4), cell}}, {{cell}}};
    for (cell_t c : task.terms[0].cells) m.dist[c] = 0;
    m.run({3, 4, 4, 4}, 1);
    const ref::Pick pick = ref::selectTarget(task, {1, 0}, m.dist.data());
    REQUIRE(pick.term == 1);
    REQUIRE(pick.target == cell);
    const std::vector<cell_t> path = m.trace(cell);
    REQUIRE(path == std::vector<cell_t>{cell});
    const NetRoute r = ref::pathToRoute(g, path);
    REQUIRE(r.wires.empty());
    REQUIRE(r.vias.empty());
    REQUIRE(m.costOf(path) == 0);
}

TEST_CASE("selectTarget breaks ties by terminal, then by cell") {
    std::vector<int32_t> dist(16, INF_DIST);
    RerouteTask task;
    task.terms = {{{0}}, {{1, 2}}, {{9, 12}}, {{3, 5}}};
    dist[0] = 0;  // done, so never picked
    dist[2] = 50;
    dist[9] = dist[12] = 20;
    dist[3] = dist[5] = 20;
    ref::Pick pick = ref::selectTarget(task, {1, 0, 0, 0}, dist.data());
    REQUIRE(pick.term == 2);
    REQUIRE(pick.target == 9);
    pick = ref::selectTarget(task, {1, 0, 1, 0}, dist.data());
    REQUIRE(pick.term == 3);
    REQUIRE(pick.target == 3);
}

TEST_CASE("unreachable target") {
    std::vector<int32_t> dist(8, INF_DIST);
    dist[0] = 0;
    RerouteTask task;
    task.terms = {{{0}}, {{3, 4}}, {{6}}};
    REQUIRE(ref::selectTarget(task, {1, 0, 0}, dist.data()).term == -1);
    REQUIRE(ref::selectTarget(task, {1, 1, 1}, dist.data()).term == -1);
}

TEST_CASE("saturation") {
    Maze m(Grid{3, 151, 1, 160, 0});
    const Grid& g = m.g;
    REQUIRE_FALSE(g.vertical(2));
    for (int x = 0; x < 150; ++x) m.cost[g.idx(2, x, 0)] = GGR_INF_COST;
    m.build();
    for (int source : {0, 150}) {  // both scan directions
        std::fill(m.dist.begin(), m.dist.end(), INF_DIST);
        m.dist[g.idx(2, source, 0)] = 0;
        ref::sweepAlong(g, m.prefix.data(), {0, 0, 150, 0}, false, m.dist.data(), m.prev.data());
        for (int x = 0; x <= 150; ++x) {
            const int edges = std::abs(x - source);
            REQUIRE(m.dist[g.idx(2, x, 0)] == (edges < 100 ? edges * GGR_INF_COST : INF_DIST));
        }
    }
}

TEST_CASE("backtrace rejects a broken prev chain") {
    Maze m(s1Grid());
    const Grid& g = m.g;
    const cell_t a = g.idx(2, 1, 1), b = g.idx(2, 4, 1);
    m.dist[a] = m.dist[b] = 5;
    REQUIRE_THROWS_AS(m.trace(a), InternalError);  // prev = self, not a source
    m.prev[a] = b;
    m.prev[b] = a;
    REQUIRE_THROWS_AS(m.trace(a), InternalError);  // cycle
    const cell_t diagonal = g.idx(2, 4, 2);
    m.prev[a] = diagonal;
    m.dist[diagonal] = 0;
    REQUIRE_THROWS_AS(m.trace(a), InternalError);  // neither a wire nor a via
    REQUIRE_THROWS_AS(ref::pathToRoute(g, {a, diagonal}), InternalError);
    REQUIRE_THROWS_AS(m.costOf({a, diagonal}), InternalError);
}

TEST_CASE("backtrace rejects a wire hop on layer 0") {
    Maze m(GENERATE(s1Grid(), fullRowGrid()));
    const Grid& g = m.g;
    const bool vertical = g.vertical(0);
    const cell_t a = g.idx(0, 1, 1), b = vertical ? g.idx(0, 1, 4) : g.idx(0, 4, 1);
    REQUIRE(a / g.N == b / g.N);  // one row, but layer 0 has no wires
    m.dist[a] = 5;
    m.prev[a] = b;
    m.dist[b] = 0;
    REQUIRE_THROWS_AS(m.trace(a), InternalError);
    REQUIRE_THROWS_AS(ref::pathToRoute(g, {a, b}), InternalError);
}
