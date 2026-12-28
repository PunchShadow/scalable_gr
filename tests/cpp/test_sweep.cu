// The sweep kernels against the CPU reference, which defines their semantics. The GPU
// treats all boxes at once, the reference one box at a time; dist and prev must agree
// on every cell of the storage.

#include <algorithm>
#include <catch2/catch.hpp>
#include <cstdint>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "gpu/engine.h"
#include "ref/cpu_maze.h"
#include "synth.h"

using namespace sgr;

namespace {

using Launches = std::map<std::string, uint64_t>;

struct Case {
    Grid g;
    std::vector<int32_t> cost, viaCost;
    std::vector<Box> boxes;
    std::vector<cell_t> sources;
    int rounds = 1;
};

struct Field {
    std::vector<int32_t> dist, prev;
};

int below(std::mt19937& rng, int n) { return static_cast<int>(rng() % static_cast<unsigned>(n)); }

bool disjoint(const Box& a, const Box& b) {
    return a.ux < b.lx || b.ux < a.lx || a.uy < b.ly || b.uy < a.ly;
}

// Owner of every cell of the storage, -1 for none.
std::vector<int> ownersOf(const Grid& g, const std::vector<Box>& boxes) {
    std::vector<int> owner(g.cells(), -1);
    for (int o = 0; o < static_cast<int>(boxes.size()); ++o)
        for (int l = 0; l < g.L; ++l)
            for (int x = boxes[o].lx; x <= boxes[o].ux; ++x)
                for (int y = boxes[o].ly; y <= boxes[o].uy; ++y) owner[g.idx(l, x, y)] = o;
    return owner;
}

Field initialField(const Case& c) {
    Field f{std::vector<int32_t>(c.g.cells(), INF_DIST), std::vector<int32_t>(c.g.cells())};
    for (cell_t i = 0; i < c.g.cells(); ++i) f.prev[i] = i;
    for (cell_t s : c.sources) f.dist[s] = 0;
    return f;
}

std::vector<int64_t> prefixOf(const Case& c) {
    std::vector<int64_t> prefix(c.g.cells(), 0);
    ref::buildPrefix(c.g, c.cost.data(), prefix.data());
    return prefix;
}

Field runCpu(const Case& c) {
    Field f = initialField(c);
    const std::vector<int64_t> prefix = prefixOf(c);
    for (const Box& box : c.boxes)
        ref::runSchedule(c.g, prefix.data(), c.viaCost.data(), box, c.rounds, f.dist.data(),
                         f.prev.data());
    return f;
}

EngineConfig configOf(const Case& c, bool trace) {
    EngineConfig config;
    config.rounds = c.rounds;
    config.trace = trace;
    return config;
}

void load(Engine& e, const Case& c) {
    e.loadCosts(c.cost, c.viaCost);
    e.setOwners(c.boxes);
    e.setSources(c.sources);
}

Field download(const Engine& e) {
    Field f;
    e.downloadDist(f.dist, f.prev);
    return f;
}

Field runGpu(const Case& c, bool trace, std::vector<StepStat>* stats = nullptr) {
    Engine e(c.g, configOf(c, trace));
    load(e, c);
    e.runSchedule(stats);
    return download(e);
}

void requireSame(const Field& gpu, const Field& cpu) {
    REQUIRE(gpu.dist.size() == cpu.dist.size());
    REQUIRE(gpu.prev.size() == cpu.prev.size());
    int64_t wrongDist = 0, wrongPrev = 0;
    for (std::size_t i = 0; i < cpu.dist.size(); ++i) {
        wrongDist += gpu.dist[i] != cpu.dist[i];
        wrongPrev += gpu.prev[i] != cpu.prev[i];
    }
    REQUIRE(wrongDist == 0);
    REQUIRE(wrongPrev == 0);
}

// What the brief asks of any result, without the reference.
void requireOwnersIsolated(const Case& c, const Field& f) {
    const std::vector<int> owner = ownersOf(c.g, c.boxes);
    int64_t wrong = 0;
    for (cell_t i = 0; i < c.g.cells(); ++i) {
        const cell_t p = f.prev[i];
        if (p < 0 || p >= c.g.cells())
            ++wrong;
        else if (owner[i] < 0)
            wrong += f.dist[i] != INF_DIST || p != i;
        else
            wrong += owner[p] != owner[i];
    }
    REQUIRE(wrong == 0);
}

int64_t reachedCells(const Field& f) {
    return std::count_if(f.dist.begin(), f.dist.end(), [](int32_t d) { return d < INF_DIST; });
}

// The S1 grid with every valid edge 100, the others blocked, every via 400.
Case s1Case() {
    Case c;
    c.g = makeS1().grid;
    c.cost.assign(c.g.cells(), GGR_INF_COST);
    c.viaCost.assign(c.g.cells(), 400);
    for (cell_t i = 0; i < c.g.cells(); ++i)
        if (c.g.validEdge(i)) c.cost[i] = 100;
    return c;
}

// Edges of least..maxWire and vias of least..maxVia. The router's costs are at least 1, but
// loadCosts takes zeros as well.
void randomCosts(Case& c, std::mt19937& rng, int maxWire, int maxVia, int least = 1) {
    c.cost.resize(c.g.cells());
    c.viaCost.resize(c.g.cells());
    for (int32_t& v : c.cost)
        v = below(rng, 20) == 0 ? GGR_INF_COST : least + below(rng, maxWire - least + 1);
    for (int32_t& v : c.viaCost) v = least + below(rng, maxVia - least + 1);
}

void randomSources(Case& c, std::mt19937& rng, int maxPerBox) {
    for (const Box& b : c.boxes)
        for (int k = 1 + below(rng, maxPerBox); k > 0; --k)
            c.sources.push_back(c.g.idx(below(rng, c.g.L), b.lx + below(rng, b.ux - b.lx + 1),
                                        b.ly + below(rng, b.uy - b.ly + 1)));
}

// Up to `count` disjoint boxes of at most maxSide cells a side.
void randomBoxes(Case& c, std::mt19937& rng, int count, int maxSide) {
    for (int attempt = 0; attempt < 50 * count && static_cast<int>(c.boxes.size()) < count;
         ++attempt) {
        const int lx = below(rng, c.g.X), ly = below(rng, c.g.Y);
        const Box b{lx, ly, lx + below(rng, std::min(maxSide, c.g.X - lx)),
                    ly + below(rng, std::min(maxSide, c.g.Y - ly))};
        if (std::all_of(c.boxes.begin(), c.boxes.end(),
                        [&](const Box& other) { return disjoint(b, other); }))
            c.boxes.push_back(b);
    }
}

// Boxes that tile the whole layout, so that every box border is shared.
void tilingBoxes(Case& c, int width, int height) {
    for (int x = 0; x < c.g.X; x += width)
        for (int y = 0; y < c.g.Y; y += height)
            c.boxes.push_back({x, y, std::min(x + width, c.g.X) - 1,
                               std::min(y + height, c.g.Y) - 1});
}

Case randomCase(std::mt19937& rng, const Grid& g, int rounds) {
    Case c;
    c.g = g;
    c.rounds = rounds;
    randomCosts(c, rng, 500, 2000);
    randomBoxes(c, rng, 1 + below(rng, 8), std::max(g.X, g.Y));
    randomSources(c, rng, 4);
    return c;
}

// The owned cells whose best candidate from another cell of the same line and owner is
// finite and equal to their dist, by the quadratic definition.
int64_t bruteTies(const Case& c, const std::vector<int>& owner, const std::vector<int32_t>& dist,
                  char axis) {
    const Grid& g = c.g;
    int64_t ties = 0;
    for (cell_t i = 0; i < g.cells(); ++i) {
        if (owner[i] < 0) continue;
        int l, x, y;
        g.xyz(i, l, x, y);
        int64_t best = INF_DIST;
        // walks away from i in one direction, adding up the edges on the way
        const auto walk = [&](int step) {
            int64_t length = 0;
            cell_t at = i;
            for (;;) {
                if (axis == 'Z') {
                    int al, ax, ay;
                    g.xyz(at, al, ax, ay);
                    if (al + step < 0 || al + step >= g.L) return;
                    const cell_t next = g.idx(al + step, x, y);
                    length += c.viaCost[step > 0 ? at : next];
                    at = next;
                } else {
                    const int slot = at % g.N + step;
                    if (slot < 0 || slot >= g.N || owner[at + step] != owner[i]) return;
                    length += c.cost[step > 0 ? at : at + step];
                    at += step;
                }
                if (dist[at] < INF_DIST) best = std::min(best, dist[at] + length);
            }
        };
        if (axis != 'Z' && (l == 0 || g.vertical(l) != (axis == 'V'))) continue;
        walk(1);
        walk(-1);
        ties += best < INF_DIST && best == dist[i];
    }
    return ties;
}

// Runs the reference step by step and compares every step's counts with the trace.
void requireStatsMatch(const Case& c, const std::vector<StepStat>& stats) {
    REQUIRE(stats.size() == 2u + 3u * c.rounds);
    const std::vector<int> owner = ownersOf(c.g, c.boxes);
    const std::vector<int64_t> prefix = prefixOf(c);
    Field f = initialField(c);
    for (std::size_t s = 0; s < stats.size(); ++s) {
        const char axis = s == 0 ? 'R' : "ZHV"[(s - 1) % 3];
        INFO("step " << s << " axis " << axis);
        const std::vector<int32_t> before = f.dist;
        for (const Box& box : c.boxes) {
            if (axis == 'R')
                ref::reset(c.g, box, f.dist.data(), f.prev.data());
            else if (axis == 'Z')
                ref::viaRelax(c.g, c.viaCost.data(), box, f.dist.data(), f.prev.data());
            else
                ref::sweepAlong(c.g, prefix.data(), box, axis == 'V', f.dist.data(), f.prev.data());
        }
        int64_t decreased = 0;
        for (cell_t i = 0; i < c.g.cells(); ++i) decreased += f.dist[i] < before[i];
        REQUIRE(stats[s].axis == axis);
        // the reset and the via step before the first round count as round 0
        REQUIRE(stats[s].round == (s < 2 ? 0 : 1 + static_cast<int>(s - 2) / 3));
        REQUIRE(stats[s].D == decreased);
        REQUIRE(stats[s].ties == (axis == 'R' ? 0 : bruteTies(c, owner, before, axis)));
        REQUIRE(stats[s].us > 0);
    }
}

}  // namespace

TEST_CASE("GPU schedule equals CPU reference on S1-sized cases") {
    Case straight = s1Case();
    const Grid g = straight.g;
    straight.boxes = {{1, 1, 10, 1}};
    straight.sources = {g.idx(0, 1, 1)};
    const Field line = runGpu(straight, false);
    REQUIRE(line.dist[g.idx(0, 10, 1)] == 4 * 400 + 9 * 100);
    requireSame(line, runCpu(straight));

    Case bend = s1Case();
    bend.boxes = {{1, 1, 6, 5}};
    bend.sources = {g.idx(0, 1, 1)};
    const Field oneRound = runGpu(bend, false);
    REQUIRE(oneRound.dist[g.idx(0, 6, 5)] == INF_DIST);
    requireSame(oneRound, runCpu(bend));
    bend.rounds = 2;
    const Field twoRounds = runGpu(bend, false);
    REQUIRE(twoRounds.dist[g.idx(0, 6, 5)] == 4 * 400 + 9 * 100);
    requireSame(twoRounds, runCpu(bend));
    REQUIRE(ref::backtrace(g, g.idx(0, 6, 5), twoRounds.dist.data(), twoRounds.prev.data()).back() ==
            g.idx(0, 1, 1));
}

TEST_CASE("random multi-box equivalence") {
    std::mt19937 rng(11);
    int64_t reached = 0, owned = 0;
    std::size_t boxes = 0;
    int kinds[2][2] = {};  // trials by m1dir and whether the rows are padded
    for (int trial = 0; trial < 20; ++trial) {
        const int X = 8 + below(rng, 53), Y = 8 + below(rng, 53);
        const int padding = below(rng, 2) ? 1 + below(rng, 8) : 0, N = std::max(X, Y) + padding;
        const Grid g{trial % 2 ? 9 : 5, X, Y, N, trial / 2 % 2};
        ++kinds[g.m1dir][padding > 0];
        const Case c = randomCase(rng, g, std::vector<int>{1, 3, 5}[trial % 3]);
        INFO("trial " << trial << " X " << X << " Y " << Y << " N " << N);
        const Field gpu = runGpu(c, false);
        requireSame(gpu, runCpu(c));
        requireOwnersIsolated(c, gpu);
        reached += reachedCells(gpu);
        for (const Box& b : c.boxes)
            owned += int64_t{g.L} * (b.ux - b.lx + 1) * (b.uy - b.ly + 1);
        boxes += c.boxes.size();
    }
    for (const auto& ofDirection : kinds)
        for (int trials : ofDirection) REQUIRE(trials > 0);
    REQUIRE(boxes > 40);
    CAPTURE(boxes, owned, reached);
    REQUIRE(owned > 30000);
    REQUIRE(reached > owned / 2);
}

TEST_CASE("touching boxes and boxes at the end of the storage row") {
    std::mt19937 rng(12);
    // X == N on the orientation with horizontal odd layers, then Y == N on the other
    for (const Grid& g : {Grid{5, 16, 11, 16, 1}, Grid{5, 11, 16, 16, 0}, Grid{6, 300, 290, 300, 1}})
        for (const auto& [width, height] :
             std::vector<std::pair<int, int>>{{1, 1}, {1, 7}, {5, 1}, {3, 4}, {1000, 1000}}) {
            Case c;
            c.g = g;
            c.rounds = 3;
            randomCosts(c, rng, 3, 4, 0);  // small costs: many ties
            tilingBoxes(c, width, height);
            randomSources(c, rng, 2);
            INFO("N " << g.N << " tiles " << width << " x " << height);
            const Field gpu = runGpu(c, false);
            requireSame(gpu, runCpu(c));
            requireOwnersIsolated(c, gpu);
            REQUIRE(reachedCells(gpu) > g.X * g.Y);
        }
}

TEST_CASE("large rows: N = 1440") {
    std::mt19937 rng(13);
    Case c;
    c.g = {5, 1337, 1433, 1440, 0};
    c.rounds = 2;
    randomCosts(c, rng, 500, 2000);
    c.boxes = {{0, 0, 1336, 1432}};
    c.sources = {c.g.idx(0, 0, 0), c.g.idx(2, 700, 600), c.g.idx(4, 1336, 1432)};
    const Field gpu = runGpu(c, false);
    requireSame(gpu, runCpu(c));
    REQUIRE(reachedCells(gpu) > c.g.X * c.g.Y);

    // the same grid cut into many boxes
    c.boxes.clear();
    c.sources.clear();
    tilingBoxes(c, 61, 83);
    randomSources(c, rng, 3);
    requireSame(runGpu(c, false), runCpu(c));
}

TEST_CASE("candidates saturate at INF_DIST") {
    Case c;
    c.g = {3, 151, 1, 160, 0};
    c.cost.assign(c.g.cells(), GGR_INF_COST);
    c.viaCost.assign(c.g.cells(), 1);
    c.boxes = {{0, 0, 150, 0}};
    for (int source : {0, 150}) {
        c.sources = {c.g.idx(2, source, 0)};
        const Field gpu = runGpu(c, false);
        requireSame(gpu, runCpu(c));
        const int sign = source ? -1 : 1;
        REQUIRE(gpu.dist[c.g.idx(2, source + sign * 99, 0)] == 99 * GGR_INF_COST);
        REQUIRE(gpu.dist[c.g.idx(2, source + sign * 100, 0)] == INF_DIST);
    }
}

TEST_CASE("trace and timed modes agree; D is exact") {
    std::mt19937 rng(14);
    int64_t totalD = 0, totalTies = 0;
    for (int trial = 0; trial < 8; ++trial) {
        const Grid g{trial % 2 ? 9 : 5, 24, 20 + trial, trial % 4 < 2 ? 32 : 27, trial / 2 % 2};
        Case c = randomCase(rng, g, 1 + trial % 3);
        if (trial >= 4) randomCosts(c, rng, 3, 3, 0);  // many ties
        INFO("trial " << trial);
        std::vector<StepStat> stats;
        const Field traced = runGpu(c, true, &stats);
        requireSame(traced, runGpu(c, false));
        requireSame(traced, runCpu(c));
        requireStatsMatch(c, stats);
        for (const StepStat& s : stats) {
            totalD += s.D;
            totalTies += s.ties;
        }
    }
    REQUIRE(totalD > 1000);
    REQUIRE(totalTies > 1000);
}

TEST_CASE("trace mode on rows longer than one cell per thread") {
    std::mt19937 rng(17);
    for (const auto& [width, height] : std::vector<std::pair<int, int>>{{1000, 1000}, {47, 61}}) {
        Case c;
        c.g = {5, 300, 290, 304, 0};
        c.rounds = 2;
        randomCosts(c, rng, 3, 3, 0);
        tilingBoxes(c, width, height);
        for (std::size_t i = 1; i < c.boxes.size(); i += 2)  // leaves cells without an owner
            c.boxes.erase(c.boxes.begin() + i);
        randomSources(c, rng, 40);
        INFO("tiles " << width << " x " << height);
        std::vector<StepStat> stats;
        const Field traced = runGpu(c, true, &stats);
        requireSame(traced, runCpu(c));
        requireStatsMatch(c, stats);
        for (char axis : {'H', 'V', 'Z'}) {
            int64_t D = 0, ties = 0;
            for (const StepStat& s : stats) {
                D += s.axis == axis ? s.D : 0;
                ties += s.axis == axis ? s.ties : 0;
            }
            INFO("axis " << axis);
            REQUIRE(D > 500);  // the counts are not trivially equal
            REQUIRE(ties > 500);
        }
    }
}

TEST_CASE("launch counters of the two modes and the round override") {
    Case c = s1Case();
    c.boxes = {{1, 1, 6, 5}};
    c.sources = {c.g.idx(0, 1, 1)};
    c.rounds = 5;
    const auto launchesOf = [](const Engine& e) {
        Launches n;
        for (const char* name : {"reset", "via", "sweep_h", "sweep_v", "sweep_hv"})
            if (e.counters().launches.count(name)) n[name] = e.counters().launches.at(name);
        return n;
    };
    Engine timed(c.g, configOf(c, false)), traced(c.g, configOf(c, true));
    load(timed, c);
    load(traced, c);
    timed.runSchedule();
    REQUIRE(launchesOf(timed) == Launches{{"reset", 1}, {"via", 6}, {"sweep_hv", 5}});
    traced.runSchedule();
    REQUIRE(launchesOf(traced) == Launches{{"reset", 1}, {"via", 6}, {"sweep_h", 5}, {"sweep_v", 5}});

    // a second run starts over from the sources
    timed.runSchedule(nullptr, 1);
    REQUIRE(launchesOf(timed) == Launches{{"reset", 2}, {"via", 8}, {"sweep_hv", 6}});
    std::vector<StepStat> stats;
    traced.runSchedule(&stats, 1);
    REQUIRE(stats.size() == 5);
    c.rounds = 1;
    requireSame(download(timed), runCpu(c));
    requireSame(download(traced), runCpu(c));
    c.rounds = 0;
    timed.runSchedule(nullptr, 0);
    requireSame(download(timed), runCpu(c));

    REQUIRE_THROWS_AS(timed.runSchedule(&stats), std::invalid_argument);
    REQUIRE_THROWS_AS(timed.runSchedule(nullptr, -1), std::invalid_argument);
}

TEST_CASE("finished owners stop propagating") {
    std::mt19937 rng(15);
    Case both;
    both.g = {5, 30, 20, 32, 1};
    both.rounds = 2;
    randomCosts(both, rng, 500, 2000);
    both.boxes = {{2, 3, 12, 15}, {13, 3, 25, 15}};  // touching
    both.sources = {both.g.idx(0, 12, 5), both.g.idx(0, 13, 5)};
    Case second = both;  // what is left when owner 0 is finished
    second.sources = {both.sources[1]};

    const bool trace = GENERATE(false, true);
    Engine e(both.g, configOf(both, trace));
    load(e, both);
    e.runSchedule();
    requireSame(download(e), runCpu(both));

    e.setFinished(0, true);
    std::vector<StepStat> stats;
    e.runSchedule(trace ? &stats : nullptr);
    const Field after = download(e);
    requireSame(after, runCpu(second));
    REQUIRE(after.dist[both.sources[0]] == INF_DIST);
    if (trace) requireStatsMatch(second, stats);

    // setOwners clears the marks
    load(e, both);
    e.runSchedule();
    requireSame(download(e), runCpu(both));
    // and so does setFinished(owner, false)
    e.setFinished(1, true);
    e.setFinished(1, false);
    e.runSchedule();
    requireSame(download(e), runCpu(both));

    REQUIRE_THROWS_AS(e.setFinished(2, true), std::invalid_argument);
    REQUIRE_THROWS_AS(e.setFinished(-1, true), std::invalid_argument);
}

TEST_CASE("a new batch leaves nothing of the previous one") {
    std::mt19937 rng(16);
    Case first = randomCase(rng, {5, 40, 35, 40, 0}, 2);
    Engine e(first.g, configOf(first, false));
    load(e, first);
    e.runSchedule();
    for (int batch = 0; batch < 3; ++batch) {
        const Case c = randomCase(rng, first.g, 2);
        load(e, c);
        e.runSchedule();
        requireSame(download(e), runCpu(c));
    }
    // no owners at all: nothing is read or written
    Case none = first;
    none.boxes.clear();
    load(e, none);
    e.runSchedule();
    requireSame(download(e), initialField(none));
}

TEST_CASE("timing kernels leaves the state after the first via step") {
    std::mt19937 rng(18);
    for (int m1dir : {0, 1}) {
        const Case c = randomCase(rng, {5, 300, 290, 304, m1dir}, 0);
        Engine e(c.g, configOf(c, false));
        load(e, c);
        const KernelTimes times = e.timeKernels(2, 3);
        for (const std::vector<double>* us : {&times.reset, &times.via, &times.sweepH, &times.sweepV,
                                              &times.refH, &times.refV}) {
            REQUIRE(us->size() == 3);
            for (double t : *us) REQUIRE(t > 0);
        }
        // the reference kernel ran last and stores into every cell
        requireSame(download(e), runCpu(c));
        const Launches& n = e.counters().launches;
        REQUIRE((n.at("sweep_h") == 5 && n.at("sweep_v") == 5 && n.at("ref") == 10));
        REQUIRE((n.at("reset") == 1 + 5 && n.at("via") == 1 + 5));
    }
}

TEST_CASE("sweep input errors") {
    const Grid g = makeS1().grid;
    Engine e(g, {});
    REQUIRE_THROWS_AS(e.setOwners({{0, 0, 12, 3}}), std::invalid_argument);   // X is 12
    REQUIRE_THROWS_AS(e.setOwners({{0, -1, 2, 3}}), std::invalid_argument);
    REQUIRE_THROWS_AS(e.setOwners({{3, 0, 2, 3}}), std::invalid_argument);
    REQUIRE_THROWS_AS(e.setOwners({{0, 0, 3, 3}, {3, 3, 5, 5}}), std::invalid_argument);
    REQUIRE_THROWS_AS(e.setSources({g.cells()}), std::invalid_argument);
    REQUIRE_THROWS_AS(e.setSources({-1}), std::invalid_argument);
    REQUIRE_THROWS_AS(Engine(Grid{5, 10, 10, 2049, 0}, {}), std::invalid_argument);
    REQUIRE_THROWS_AS(Engine(Grid{17, 10, 10, 16, 0}, {}), std::invalid_argument);
}
