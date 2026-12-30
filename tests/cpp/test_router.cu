// The attachment loop against the CPU reference, and the whole router on small cases.

#include <algorithm>
#include <catch2/catch.hpp>
#include <cstdint>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "app/router.h"
#include "core/error.h"
#include "gpu/engine.h"
#include "ref/cpu_maze.h"
#include "ref/path_check.h"
#include "stages/batching.h"
#include "stages/boundary.h"
#include "state_helpers.h"

using namespace sgr;

namespace {

int below(std::mt19937& rng, int n) { return static_cast<int>(rng() % static_cast<unsigned>(n)); }

// ---- one batch on the engine and on the reference

struct Batch {
    Grid g;
    std::vector<int32_t> cost, viaCost;
    std::vector<RerouteTask> tasks;
    int rounds = 5;
};

std::vector<const RerouteTask*> pointers(const std::vector<RerouteTask>& tasks) {
    std::vector<const RerouteTask*> result;
    for (const RerouteTask& t : tasks) result.push_back(&t);
    return result;
}

RerouteTask taskWith(int net, const Box& ebox, std::vector<std::vector<cell_t>> terms) {
    RerouteTask t;
    t.net = net;
    t.box = t.ebox = ebox;
    for (std::vector<cell_t>& cells : terms) {
        std::sort(cells.begin(), cells.end());
        cells.erase(std::unique(cells.begin(), cells.end()), cells.end());
        t.terms.push_back({cells});
    }
    return t;
}

// The S1 grid with every valid edge 100, the others blocked, every via 400.
Batch uniformBatch() {
    Batch b;
    b.g = makeS1().grid;
    b.cost.assign(b.g.cells(), GGR_INF_COST);
    b.viaCost.assign(b.g.cells(), 400);
    for (cell_t e = 0; e < b.g.cells(); ++e)
        if (b.g.validEdge(e)) b.cost[e] = 100;
    return b;
}

// Boxes that tile the layout, with 1 to 6 terminals of 1 to 4 cells each; of one
// cell for a single round, which then leaves many nets stalled.
Batch randomBatch(std::mt19937& rng, const Grid& g, int maxCost, int rounds) {
    Batch b;
    b.g = g;
    b.rounds = rounds;
    b.cost.resize(g.cells());
    b.viaCost.resize(g.cells());
    for (int32_t& v : b.cost) v = below(rng, 20) == 0 ? GGR_INF_COST : 1 + below(rng, maxCost);
    for (int32_t& v : b.viaCost) v = 1 + below(rng, maxCost);
    const int width = 1 + below(rng, 20), height = 1 + below(rng, 20);
    for (int lx = 0; lx < g.X; lx += width)
        for (int ly = 0; ly < g.Y; ly += height) {
            const Box box{lx, ly, std::min(lx + width, g.X) - 1, std::min(ly + height, g.Y) - 1};
            std::vector<std::vector<cell_t>> terms(1 + below(rng, 6));
            for (auto& cells : terms)
                for (int k = rounds == 1 ? 1 : 1 + below(rng, 4); k > 0; --k)
                    cells.push_back(g.idx(below(rng, g.L), lx + below(rng, box.ux - lx + 1),
                                          ly + below(rng, box.uy - ly + 1)));
            b.tasks.push_back(taskWith(static_cast<int>(b.tasks.size()), box, std::move(terms)));
        }
    return b;
}

// What Engine::beginBatch and attachStep have to do, one net at a time.
class CpuBatch {
public:
    explicit CpuBatch(const Batch& b) : b_(b), prefix_(b.g.cells(), 0) {
        ref::buildPrefix(b.g, b.cost.data(), prefix_.data());
        dist.assign(b.g.cells(), INF_DIST);
        for (cell_t c = 0; c < b.g.cells(); ++c) prev.push_back(c);
        for (const RerouteTask& t : b.tasks) {
            termDone_.emplace_back(t.terms.size(), 0);
            attach(static_cast<int>(termDone_.size()) - 1, 0);
        }
    }

    bool finished(int i) const {
        return stalled_.count(i) ||
               std::count(termDone_[i].begin(), termDone_[i].end(), 0) == 0;
    }

    std::vector<AttachOutcome> step(int rounds) {
        std::vector<AttachOutcome> outcomes;
        for (int i = 0; i < static_cast<int>(b_.tasks.size()); ++i) {
            const RerouteTask& t = b_.tasks[i];
            if (finished(i)) {  // its box is cleared by the reset
                forBox(t.ebox, [&](cell_t c) {
                    dist[c] = INF_DIST;
                    prev[c] = c;
                });
                continue;
            }
            ref::runSchedule(b_.g, prefix_.data(), b_.viaCost.data(), t.ebox, rounds, dist.data(),
                             prev.data());
            const ref::Pick pick = ref::selectTarget(t, termDone_[i], dist.data());
            if (pick.term < 0) {
                stalled_[i] = true;
                outcomes.push_back({i, -1, {}, false, true});
                continue;
            }
            const auto path = ref::backtrace(b_.g, pick.target, dist.data(), prev.data());
            targetDist.push_back(dist[pick.target]);
            pathCost.push_back(ref::pathCost(b_.g, prefix_.data(), b_.viaCost.data(), path));
            const NetRoute route = ref::pathToRoute(b_.g, path);
            for (std::size_t w = 0; w < route.wires.size(); w += 2)
                for (int k = 0; k <= route.wires[w + 1]; ++k) dist[route.wires[w] + k] = 0;
            for (cell_t c : route.vias) dist[c] = dist[b_.g.up(c)] = 0;
            attach(i, pick.term);
            outcomes.push_back({i, pick.term, path, finished(i), false});
        }
        return outcomes;
    }

    std::vector<int32_t> dist, prev;
    std::vector<int64_t> targetDist, pathCost;  // of every attachment so far

private:
    void attach(int i, int term) {
        termDone_[i][term] = 1;
        for (cell_t c : b_.tasks[i].terms[term].cells) dist[c] = 0;
    }
    template <class F>
    void forBox(const Box& box, F f) {
        for (int l = 0; l < b_.g.L; ++l)
            for (int x = box.lx; x <= box.ux; ++x)
                for (int y = box.ly; y <= box.uy; ++y) f(b_.g.idx(l, x, y));
    }

    const Batch& b_;
    std::vector<int64_t> prefix_;
    std::vector<std::vector<char>> termDone_;
    std::map<int, bool> stalled_;
};

void requireSame(const std::vector<AttachOutcome>& gpu, const std::vector<AttachOutcome>& cpu) {
    REQUIRE(gpu.size() == cpu.size());
    for (std::size_t i = 0; i < cpu.size(); ++i) {
        INFO("outcome " << i << " of task " << cpu[i].task);
        REQUIRE(gpu[i].task == cpu[i].task);
        REQUIRE(gpu[i].term == cpu[i].term);
        REQUIRE(gpu[i].path == cpu[i].path);
        REQUIRE(gpu[i].finished == cpu[i].finished);
        REQUIRE(gpu[i].stalled == cpu[i].stalled);
    }
}

EngineConfig configOf(const Batch& b, bool trace = false) {
    EngineConfig config;
    config.rounds = b.rounds;
    config.trace = trace;
    return config;
}

int64_t launches(const Engine& e, const std::string& name) {
    const auto it = e.counters().launches.find(name);
    return it == e.counters().launches.end() ? 0 : static_cast<int64_t>(it->second);
}

// ---- the whole router

RouterOptions opts(const std::string& ripup, const std::string& boundary) {
    RouterOptions o;
    o.ripup = ripup;
    o.boundary = boundary;
    return o;
}

struct Point {
    int x, y;
};

// The S1 design with the given nets instead of its own, none of them routed yet.
State unroutedState(const std::vector<std::vector<Point>>& nets) {
    Snapshot s = makeS1();
    s.wires.assign(s.grid.cells(), 0);
    s.vias.assign(s.grid.cells(), 0);
    s.netPinOff = s.pinApOff = {0};
    s.apCell.clear();
    s.wireSeg.clear();
    s.viaCell.clear();
    s.netBox.clear();
    for (const auto& pins : nets) {
        for (const Point& p : pins) {
            s.apCell.push_back(s.grid.idx(0, p.x, p.y));
            s.pinApOff.push_back(static_cast<int32_t>(s.apCell.size()));
        }
        s.netPinOff.push_back(static_cast<int32_t>(s.pinApOff.size()) - 1);
        s.netBox.insert(s.netBox.end(), {0, 0, s.grid.X - 1, s.grid.Y - 1});
    }
    s.netNoroute.assign(nets.size(), 0);
    s.ovflNet.assign(nets.size(), 1);
    s.netWireOff.assign(nets.size() + 1, 0);
    s.netViaOff.assign(nets.size() + 1, 0);
    return makeState(std::move(s));
}

int64_t total(const std::vector<int32_t>& v) {
    int64_t sum = 0;
    for (int32_t x : v) sum += x;
    return sum;
}

void requireSameRoutes(const State& a, const State& b) {
    const Solution x = toSolution(a, "r", "v"), y = toSolution(b, "r", "v");
    REQUIRE(x.netWireOff == y.netWireOff);
    REQUIRE(x.wireSeg == y.wireSeg);
    REQUIRE(x.netViaOff == y.netViaOff);
    REQUIRE(x.viaCell == y.viaCell);
}

void requireRouted(const State& st) {
    for (const Net& n : st.nets)
        if (!n.noroute) {
            INFO("net " << n.id);
            REQUIRE(connected(st.snap.grid, n));
        }
    const Demand d = rebuildDemand(st);
    REQUIRE((d.wires == st.demand.wires));
    REQUIRE((d.vias == st.demand.vias));
}

}  // namespace

TEST_CASE("attachment steps equal the CPU reference; paths stay in their ebox") {
    std::mt19937 rng(21);
    int attached = 0, stalled = 0, empty = 0, longest = 0;
    for (int trial = 0; trial < 24; ++trial) {
        const Grid g{trial % 2 ? 9 : 4, 10 + below(rng, 30), 10 + below(rng, 30),
                     40 + below(rng, 3), trial / 2 % 2};
        // every third with many ties
        const Batch b = randomBatch(rng, g, trial % 3 ? 500 : 3, 1 + trial % 5);
        const bool trace = trial % 4 == 3;
        INFO("trial " << trial);
        Engine e(g, configOf(b, trace));
        e.loadCosts(b.cost, b.viaCost);
        e.beginBatch(pointers(b.tasks));
        CpuBatch cpu(b);
        std::size_t mostTerms = 1;
        for (const RerouteTask& t : b.tasks) mostTerms = std::max(mostTerms, t.terms.size());

        std::size_t steps = 0;
        std::vector<StepStat> stats;
        while (!e.batchDone()) {
            REQUIRE(++steps < mostTerms);
            const auto outcomes = e.attachStep(trace ? &stats : nullptr);
            requireSame(outcomes, cpu.step(b.rounds));
            if (trace) {
                REQUIRE(stats.size() == 3u + 3u * b.rounds);
                REQUIRE(stats.back().axis == 'C');  // selection and backtrace
                REQUIRE(stats.back().us > 0);
            }
            for (const AttachOutcome& o : outcomes) {
                attached += o.term >= 0;
                stalled += o.stalled;
                empty += o.path.size() == 1;
                longest = std::max(longest, static_cast<int>(o.path.size()));
                for (cell_t c : o.path) {
                    int l, x, y;
                    g.xyz(c, l, x, y);
                    const Box& box = b.tasks[o.task].ebox;
                    REQUIRE((box.lx <= x && x <= box.ux && box.ly <= y && y <= box.uy));
                }
            }
            std::vector<int32_t> dist, prev;
            e.downloadDist(dist, prev);
            REQUIRE((dist == cpu.dist));
            REQUIRE((prev == cpu.prev));
        }
        for (std::size_t i = 0; i < b.tasks.size(); ++i) REQUIRE(cpu.finished(static_cast<int>(i)));
        for (std::size_t i = 0; i < cpu.pathCost.size(); ++i)
            REQUIRE(cpu.pathCost[i] <= cpu.targetDist[i]);
        REQUIRE(launches(e, "select") == static_cast<int64_t>(steps));
        REQUIRE(launches(e, "backtrace") == static_cast<int64_t>(steps));
    }
    CAPTURE(attached, stalled, empty, longest);
    REQUIRE(attached > 500);
    REQUIRE(stalled > 20);
    REQUIRE(empty > 20);
    REQUIRE(longest > 5);
}

TEST_CASE("targets at equal dist: lower terminal, then lower cell") {
    Batch b = uniformBatch();
    const Grid& g = b.g;
    const auto pin = [&](int x, int y) { return g.idx(0, x, y); };
    // task 0: terminal 1 has the higher cell; task 1: two cells of one terminal
    b.tasks = {taskWith(0, {1, 1, 9, 1}, {{pin(5, 1)}, {pin(9, 1)}, {pin(1, 1)}}),
               taskWith(1, {1, 3, 9, 3}, {{pin(5, 3)}, {pin(3, 3), pin(7, 3)}})};
    Engine e(g, configOf(b));
    e.loadCosts(b.cost, b.viaCost);
    e.beginBatch(pointers(b.tasks));
    CpuBatch cpu(b);
    const auto first = e.attachStep();
    requireSame(first, cpu.step(b.rounds));
    REQUIRE(cpu.targetDist == std::vector<int64_t>{2000, 1800});
    REQUIRE(first[0].term == 1);
    REQUIRE(first[0].path.front() == pin(9, 1));
    REQUIRE(first[1].term == 1);
    REQUIRE(first[1].path.front() == pin(3, 3));
    REQUIRE(first[1].finished);
    REQUIRE_FALSE(e.batchDone());
    const auto second = e.attachStep();
    REQUIRE(second.size() == 1);
    REQUIRE(second[0].term == 2);
    REQUIRE(e.batchDone());
    REQUIRE_THROWS_AS(e.attachStep(), std::logic_error);
}

TEST_CASE("a path of more cells than expected is downloaded in full") {
    // a staircase of cheap edges between expensive ones
    Batch b;
    b.g = {3, 60, 60, 64, 0};
    b.rounds = 120;  // a step of the staircase takes two
    b.cost.assign(b.g.cells(), 100000);
    b.viaCost.assign(b.g.cells(), 1);
    for (int i = 0; i < 59; ++i) {
        b.cost[b.g.idx(2, i, i)] = 1;      // (i, i) -> (i + 1, i)
        b.cost[b.g.idx(1, i + 1, i)] = 1;  // (i + 1, i) -> (i + 1, i + 1)
    }
    b.tasks = {taskWith(0, {0, 0, 59, 59}, {{b.g.idx(0, 0, 0)}, {b.g.idx(0, 59, 59)}})};
    Engine e(b.g, configOf(b));
    e.loadCosts(b.cost, b.viaCost);
    e.beginBatch(pointers(b.tasks));
    CpuBatch cpu(b);
    const auto outcomes = e.attachStep();
    requireSame(outcomes, cpu.step(b.rounds));
    REQUIRE(outcomes[0].path.size() > 200);
    REQUIRE(launches(e, "select") == 1);
    REQUIRE(launches(e, "backtrace") == 2);  // the second with room for the path
    std::vector<int32_t> dist, prev;
    e.downloadDist(dist, prev);
    REQUIRE((dist == cpu.dist));
}

TEST_CASE("exclusive batches sweep until nothing changes") {
    Batch b = uniformBatch();
    b.rounds = 1;
    const Box all{0, 0, b.g.X - 1, b.g.Y - 1};
    b.tasks = {taskWith(0, all, {{b.g.idx(0, 2, 7)}, {b.g.idx(0, 9, 3)}})};
    b.tasks[0].exclusive = true;
    const bool trace = GENERATE(false, true);
    Engine e(b.g, configOf(b, trace));
    e.loadCosts(b.cost, b.viaCost);
    e.beginBatch(pointers(b.tasks));
    std::vector<StepStat> stats;
    const auto outcomes = e.attachStep(trace ? &stats : nullptr);
    // as many rounds as it takes leave the same dist as far more than that
    CpuBatch cpu(b);
    requireSame(outcomes, cpu.step(20));
    REQUIRE_FALSE(outcomes[0].stalled);
    std::vector<int32_t> dist, prev;
    e.downloadDist(dist, prev);
    REQUIRE((dist == cpu.dist));
    if (trace) {
        REQUIRE(stats.back().axis == 'C');
        stats.pop_back();
        REQUIRE(stats.size() % 3 == 2);
        for (std::size_t i = 2; i < stats.size(); i += 3) {
            const bool last = i + 3 == stats.size();
            REQUIRE((stats[i].D + stats[i + 1].D + stats[i + 2].D == 0) == last);
        }
    } else {
        REQUIRE(launches(e, "converge") >= 4);  // two launches per round
        REQUIRE(launches(e, "converge") < 2 * 20);
        REQUIRE(launches(e, "via") == 1);
    }
}

TEST_CASE("with convergence every batch sweeps until nothing changes") {
    std::mt19937 rng(22);
    int64_t attached = 0, stalled = 0;
    int mostRounds = 0;
    for (int trial = 0; trial < 12; ++trial) {
        const Grid g{trial % 2 ? 9 : 4, 10 + below(rng, 30), 10 + below(rng, 30),
                     40 + below(rng, 3), trial / 2 % 2};
        const Batch b = randomBatch(rng, g, trial % 3 ? 500 : 3, 1 + trial % 2);
        const bool trace = trial % 4 == 3;
        INFO("trial " << trial);
        EngineConfig config = configOf(b, trace);
        config.converge = true;
        Engine e(g, config);
        e.loadCosts(b.cost, b.viaCost);
        e.beginBatch(pointers(b.tasks));
        CpuBatch cpu(b);
        std::vector<std::vector<std::vector<cell_t>>> paths(b.tasks.size());
        std::vector<StepStat> stats;
        while (!e.batchDone()) {
            const auto outcomes = e.attachStep(trace ? &stats : nullptr);
            // the rounds that change nothing leave what the reference has after all of them
            requireSame(outcomes, cpu.step(Engine::MAX_ROUNDS));
            for (const AttachOutcome& o : outcomes)
                paths[o.task].push_back(o.stalled ? std::vector<cell_t>{} : o.path);
            std::vector<int32_t> dist, prev;
            e.downloadDist(dist, prev);
            REQUIRE((dist == cpu.dist));
            REQUIRE((prev == cpu.prev));
            if (trace) {  // the last round is the one without a change
                REQUIRE(stats.back().axis == 'C');
                REQUIRE(stats.size() % 3 == 0);
                const std::size_t n = stats.size();
                REQUIRE(stats[n - 4].D + stats[n - 3].D + stats[n - 2].D == 0);
            }
        }
        REQUIRE((trace || launches(e, "converge") > 0));
        // and the paths are the cheapest ones
        const ref::PathCheck check =
            ref::checkPaths(g, b.cost, b.viaCost, b.tasks, std::nullopt, Engine::MAX_ROUNDS);
        REQUIRE(check.mostRounds < Engine::MAX_ROUNDS);
        REQUIRE(check.aboveLeast == 0);
        REQUIRE(check.missed == 0);
        REQUIRE((paths == check.paths));
        attached += check.attached;
        stalled += check.stalled;
        mostRounds = std::max(mostRounds, check.mostRounds);
    }
    CAPTURE(attached, stalled, mostRounds);
    REQUIRE(attached > 300);
    REQUIRE(mostRounds > 5);
}

TEST_CASE("a fixed number of rounds can miss the cheapest path, convergence does not") {
    // as in test_cpu_maze.cpp: two walls that leave a way of five straight pieces
    Batch b = uniformBatch();
    for (int l : {2, 4}) {
        for (int y = 0; y <= 7; ++y) b.cost[b.g.idx(l, 3, y)] = 5000;
        for (int y = 2; y <= 9; ++y) b.cost[b.g.idx(l, 7, y)] = 5000;
    }
    const Box all{0, 0, b.g.X - 1, b.g.Y - 1};
    b.tasks = {taskWith(0, all, {{b.g.idx(0, 0, 5)}, {b.g.idx(0, 11, 5)}})};
    b.rounds = 3;
    std::vector<int64_t> prefix(b.g.cells(), 0);
    ref::buildPrefix(b.g, b.cost.data(), prefix.data());
    const auto costWith = [&](bool converge) {
        EngineConfig config = configOf(b);
        config.converge = converge;
        Engine e(b.g, config);
        e.loadCosts(b.cost, b.viaCost);
        e.beginBatch(pointers(b.tasks));
        const auto outcomes = e.attachStep();
        REQUIRE(outcomes.size() == 1);
        REQUIRE_FALSE(outcomes[0].stalled);
        REQUIRE((launches(e, "converge") > 0) == converge);
        return ref::pathCost(b.g, prefix.data(), b.viaCost.data(), outcomes[0].path);
    };
    const int64_t least = 6 * 400 + 25 * 100;
    REQUIRE(ref::checkPaths(b.g, b.cost, b.viaCost, b.tasks, std::nullopt, 64).least == least);
    REQUIRE(costWith(false) == 4 * 400 + 16 * 100 + 5000);
    REQUIRE(costWith(true) == least);
}

TEST_CASE("beginBatch rejects tasks the kernels cannot handle") {
    const Batch b = uniformBatch();
    Engine e(b.g, {});
    REQUIRE(e.batchDone());
    const Box box{1, 1, 4, 4};
    const RerouteTask outside = taskWith(0, box, {{b.g.idx(0, 1, 1)}, {b.g.idx(0, 5, 1)}});
    REQUIRE_THROWS_AS(e.beginBatch({&outside}), std::invalid_argument);
    const RerouteTask offGrid = taskWith(0, box, {{b.g.idx(0, 1, 1)}, {b.g.cells()}});
    REQUIRE_THROWS_AS(e.beginBatch({&offGrid}), std::invalid_argument);
    const RerouteTask noTerms = taskWith(0, box, {});
    REQUIRE_THROWS_AS(e.beginBatch({&noTerms}), std::invalid_argument);
    const RerouteTask single = taskWith(0, box, {{b.g.idx(0, 1, 1)}});
    e.beginBatch({&single});
    REQUIRE(e.batchDone());
}

TEST_CASE("updateDemand uploads the given cells only") {
    const Snapshot s = makeS1();
    const Grid& g = s.grid;
    Engine e(g, {});
    Demand d{s.wires, s.vias};
    e.uploadDemand(d);
    const cell_t w = g.idx(2, 4, 5), v = g.idx(1, 4, 5);
    d.wires[w] += 3;
    d.vias[v] += 2;
    Demand expected = d;
    d.wires[w + 1] += 1;  // not in the list
    e.updateDemand(d, {w, w}, {v});
    Demand back;
    e.downloadDemand(back);
    REQUIRE((back.wires == expected.wires));
    REQUIRE((back.vias == expected.vias));
    e.updateDemand(d, {}, {});
    REQUIRE(launches(e, "demand") == 1);
    REQUIRE_THROWS_AS(e.updateDemand(d, {g.cells()}, {}), std::invalid_argument);
}

TEST_CASE("SS routes S1 to a connected, consistent solution") {
    State st = stateFromS1();
    const RouterSummary s = runRouter(st, opts("net", "pad=0"));
    REQUIRE(s.nets_rerouted == 4);
    REQUIRE(s.failed_nets == 0);
    REQUIRE(s.batch_cap == 0);
    REQUIRE(s.batch_order == "reverse");
    requireRouted(st);
    REQUIRE(st.nets[3].route.wires == stateFromS1().nets[3].route.wires);  // not ripped up
    REQUIRE(st.nets[3].route.vias == stateFromS1().nets[3].route.vias);
    REQUIRE((s.eligible == "any" && !s.sr_order));
    // net 5 has no route to lose
    REQUIRE((s.nets_candidate == 4 && s.nets_changed == 3));
    REQUIRE(s.wire_edges_ripped == 26);
    REQUIRE(s.vias_ripped == 14);
    REQUIRE(s.terminals == 9);    // three nets of two pins, one of three
    REQUIRE(s.attachments == 5);  // each net one less than it has terminals
    REQUIRE(s.requeued == 0);
    // nets 0, 1 and 2 share cells of the row y = 1; net 5 overlaps net 2 and joins net 0
    REQUIRE(s.batches == 3);
    REQUIRE(s.max_batch == 2);
    REQUIRE(s.ovfl_nets_before == 4);
    const std::vector<char> after = overflowNets(st);
    REQUIRE(s.ovfl_nets_after == std::count(after.begin(), after.end(), 1));
    REQUIRE(s.snapshot_hash == st.snap.stateHash());
    REQUIRE(s.peak_gpu_bytes > 0);
    REQUIRE(s.peak_alloc_bytes > 0);

    REQUIRE(s.launches_total > 0);
    uint64_t sum = 0;
    for (const auto& [name, count] : s.launches) sum += count;
    REQUIRE(s.launches_total == sum);
    REQUIRE(s.launches.at("cost_wire") == static_cast<uint64_t>(s.batches));  // one cost version each

    REQUIRE(s.rr_s > 0);
    REQUIRE(s.ripup_s + s.boundary_s + s.batching_s + s.maze_s <= s.rr_s);
}

TEST_CASE("edge-level rip-up routes S1 to a connected, consistent solution") {
    State st = stateFromS1();
    const RouterSummary s = runRouter(st, opts("edge", "pad=0"));
    REQUIRE(s.ripup == "edge");
    REQUIRE((s.eligible == "wire" && s.sr_order == std::string("lazy")));
    REQUIRE((s.nets_candidate == 4 && s.nets_changed == 2));
    REQUIRE(s.nets_rerouted == 3);  // those and net 5, which has no route
    REQUIRE(s.failed_nets == 0);
    REQUIRE(s.wire_edges_ripped < 26);
    REQUIRE(s.attachments == s.terminals - s.nets_rerouted);
    requireRouted(st);
    REQUIRE(st.nets[1].route.wires == stateFromS1().nets[1].route.wires);  // spared
}

TEST_CASE("the other orders of the selective pass route S1 as well") {
    State st = stateFromS1();
    RouterOptions o = opts("edge", "pad=0");
    o.srOrder = GENERATE("exact", "rescan");
    const RouterSummary s = runRouter(st, o);
    REQUIRE(s.sr_order == o.srOrder);
    REQUIRE((s.nets_candidate == 4 && s.failed_nets == 0));
    REQUIRE((s.nets_changed == 2 && s.nets_rerouted == 3));
    requireRouted(st);
}

TEST_CASE("edge-level rip-up without selection routes S1 and spares no candidate") {
    State st = stateFromS1();
    RouterOptions o = opts("edge-all", "pad=0");
    o.eligible = GENERATE("", "wire", "any");
    const RouterSummary s = runRouter(st, o);
    REQUIRE(s.ripup == "edge-all");
    REQUIRE(s.eligible == (o.eligible.empty() ? "wire" : o.eligible));
    REQUIRE_FALSE(s.sr_order);
    REQUIRE((s.nets_candidate == 4 && s.nets_changed == 3 && s.nets_rerouted == 4));
    REQUIRE(s.failed_nets == 0);
    // S1's routes are single wires, which have no part free of overflow to keep (for one
    // that has, see test_ripup_modes.cpp): as much as by net, more than the selection
    REQUIRE((s.wire_edges_ripped == 26 && s.vias_ripped == 14 && s.terminals == 9));
    State selective = stateFromS1();
    REQUIRE(s.wire_edges_ripped > runRouter(selective, opts("edge", "pad=0")).wire_edges_ripped);
    REQUIRE(s.attachments == s.terminals - s.nets_rerouted);
    requireRouted(st);
}

TEST_CASE("net-level rip-up of the nets with a wire in overflow routes S1") {
    State st = stateFromS1();
    RouterOptions o = opts("net", "pad=0");
    o.eligible = "wire";
    const RouterSummary s = runRouter(st, o);
    REQUIRE(s.eligible == "wire");
    REQUIRE((s.nets_candidate == 4 && s.nets_rerouted == 4 && s.terminals == 9));  // as with any
    requireRouted(st);
}

TEST_CASE("the router sweeps until nothing changes when asked") {
    State st = stateFromS1();
    RouterOptions o = opts("net", "pad=0");
    o.converge = true;
    o.rounds = 1;  // not used
    const RouterSummary s = runRouter(st, o);
    REQUIRE(s.converge);
    REQUIRE(toJson(s).find("\"rounds\": \"converge\"") != std::string::npos);
    REQUIRE((s.failed_nets == 0 && s.requeued == 0));
    // every step of every batch takes a round or more, of two launches
    REQUIRE(s.launches.at("converge") >= 2 * static_cast<uint64_t>(s.batches));
    requireRouted(st);

    State fixed = stateFromS1();
    const RouterSummary five = runRouter(fixed, opts("net", "pad=0"));
    REQUIRE_FALSE(five.converge);
    REQUIRE(toJson(five).find("\"rounds\": 5") != std::string::npos);
    REQUIRE(five.launches.count("converge") == 0);
}

TEST_CASE("adaptive boundaries route S1 in batches of disjoint boxes") {
    RouterOptions o = opts(GENERATE("net", "edge"), "anbe");
    INFO(o.ripup);
    int64_t box = 0, ebox = 0;
    const auto area = [](const Box& b) { return (b.ux - b.lx + 1) * (b.uy - b.ly + 1); };
    o.onBatch = [&](const std::vector<const RerouteTask*>& batch) {
        for (std::size_t i = 0; i < batch.size(); ++i) {
            const Box &a = batch[i]->ebox, &inner = batch[i]->box;
            REQUIRE((a.lx <= inner.lx && a.ly <= inner.ly && a.ux >= inner.ux && a.uy >= inner.uy));
            box += area(inner);
            ebox += area(a);
            for (std::size_t j = 0; j < i; ++j) {
                const Box& b = batch[j]->ebox;
                REQUIRE((a.ux < b.lx || b.ux < a.lx || a.uy < b.ly || b.uy < a.ly));
            }
        }
    };
    State st = stateFromS1();
    for (int x = 0; x < 11; ++x)  // so that no net alone causes the overflow
        st.snap.capacity[st.snap.grid.idx(2, x, 1)] = 1;
    const RouterSummary s = runRouter(st, o);
    REQUIRE(s.failed_nets == 0);
    REQUIRE(s.requeued == 0);
    requireRouted(st);
    REQUIRE(ebox > box);  // the highest severity is above the 90th percentile
    REQUIRE(s.ebox_growth == Approx(double(ebox) / box));
    REQUIRE(s.anbe_params.has_value());
    REQUIRE(s.anbe_params->layerWeight == std::vector<float>{0, 0.5f, 0.5f, 0.5f, 0.5f});
    REQUIRE(s.boundary_s > 0);
}

TEST_CASE("edge-level rip-up that leaves nothing to reroute") {
    // a net with a loop, one side of which overflows
    State st = unroutedState({{{1, 4}, {9, 4}}});
    const Grid& g = st.snap.grid;
    st.nets[0].route.wires = {g.idx(2, 1, 4), 8, g.idx(1, 3, 4), 2,
                              g.idx(1, 7, 4), 2, g.idx(2, 3, 6), 4};
    st.nets[0].route.vias = {g.idx(0, 1, 4), g.idx(1, 1, 4), g.idx(0, 9, 4), g.idx(1, 9, 4),
                             g.idx(1, 3, 4), g.idx(1, 7, 4), g.idx(1, 3, 6), g.idx(1, 7, 6)};
    st.demand = rebuildDemand(st);
    st.snap.capacity[g.idx(2, 5, 4)] = 0.5f;
    const RouterSummary s = runRouter(st, opts("edge", "pad=0"));  // the self-check passes
    REQUIRE(s.wire_edges_ripped == 4);
    REQUIRE(s.nets_rerouted == 0);
    REQUIRE(s.batches == 0);
    requireRouted(st);
}

TEST_CASE("deterministic, and the same in trace mode") {
    State first = stateFromS1(), second = stateFromS1(), traced = stateFromS1();
    RouterOptions o = opts(GENERATE("net", "edge"), GENERATE("pad=1", "anbe"));
    o.rrrIters = 3;
    runRouter(first, o);
    runRouter(second, o);
    requireSameRoutes(first, second);
    o.mode = "trace";
    const RouterSummary s = runRouter(traced, o);
    requireSameRoutes(first, traced);
    REQUIRE(s.launches.count("sweep_h") == 1);
    REQUIRE(s.launches.count("sweep_hv") == 0);
    requireRouted(first);
}

TEST_CASE("no overflow means nothing to do") {
    Snapshot snap = makeS1();
    for (float& c : snap.capacity)
        if (c > 0) c = 100;
    snap.netNoroute[5] = 1;
    State st = makeState(snap);
    const RouterSummary s = runRouter(st, opts("net", "pad=0"));
    REQUIRE(s.nets_rerouted == 0);
    REQUIRE(s.batches == 0);
    REQUIRE(s.launches_total == 0);
    requireSameRoutes(st, makeState(snap));
}

TEST_CASE("coincident pins attach with an empty path") {
    State st = unroutedState({{{2, 2}, {2, 2}, {8, 2}}});
    const RouterSummary s = runRouter(st, opts("net", "pad=0"));
    REQUIRE(s.attachments == 2);
    REQUIRE(s.failed_nets == 0);
    requireRouted(st);
    // only the path from (2, 2) to (8, 2)
    const Grid& g = st.snap.grid;
    REQUIRE(st.demand.vias[g.idx(0, 2, 2)] == 1);
    REQUIRE(total(st.demand.vias) == 4);
    REQUIRE(total(st.demand.wires) == 6);
}

TEST_CASE("stalled net is requeued and still ends connected") {
    // One round cannot turn a corner: the horizontal sweep of a round does not reach the
    // vertical one before a via step. Three larger boxes do not change that; the fourth
    // retry is exclusive and sweeps until nothing changes.
    State st = unroutedState({{{2, 7}, {9, 3}}, {{1, 1}, {10, 1}}});
    RouterOptions o = opts("net", "pad=0");
    o.rounds = 1;
    o.mode = GENERATE("timed", "trace");
    const RouterSummary s = runRouter(st, o);
    REQUIRE(s.requeued == 4);
    REQUIRE(s.batches == 5);  // both nets in the first
    REQUIRE(s.max_batch == 2);
    REQUIRE(s.attachments == 2);
    REQUIRE(s.failed_nets == 0);
    requireRouted(st);
}

TEST_CASE("later batches see the demand of earlier ones") {
    // Six equal nets in a row of capacity 4: with the demand of the others in the costs
    // they cannot all stay on one layer.
    const std::vector<Point> net{{1, 4}, {10, 4}};
    State st = unroutedState({net, net, net, net, net, net});
    const RouterSummary s = runRouter(st, opts("net", "pad=2"));
    REQUIRE(s.batches == 6);
    requireRouted(st);
    int32_t most = 0;
    for (int32_t w : st.demand.wires) most = std::max(most, w);
    REQUIRE(most < 6);
    REQUIRE(s.launches.at("demand") == 6);
}

TEST_CASE("batches run in creation order or its reverse, requeued ones too") {
    // rows of different lengths, some overlapping; the last net stalls (see above) and is
    // requeued as one of several stalled nets
    const std::vector<std::vector<Point>> nets{
        {{1, 1}, {10, 1}}, {{2, 1}, {8, 1}}, {{3, 1}, {6, 1}}, {{1, 4}, {5, 4}},
        {{2, 4}, {4, 4}},  {{2, 7}, {9, 3}}, {{1, 6}, {4, 9}}, {{3, 5}, {5, 8}}};
    RouterOptions o = opts("net", "pad=0");
    o.rounds = 1;
    o.batchCap = GENERATE(0, 2);
    o.batchOrder = GENERATE("reverse", "forward");
    INFO("cap " << o.batchCap << ", " << o.batchOrder);

    std::vector<std::vector<int>> ran;  // nets of each batch
    std::vector<int> retries;           // of its first task
    std::vector<RerouteTask> seen;
    o.onBatch = [&](const std::vector<const RerouteTask*>& tasks) {
        ran.emplace_back();
        for (const RerouteTask* t : tasks) {
            ran.back().push_back(t->net);
            seen.push_back(*t);
            REQUIRE(t->retries == tasks.front()->retries);
        }
        retries.push_back(tasks.front()->retries);
    };
    State st = unroutedState(nets);
    const Grid g = st.snap.grid;
    const RouterSummary s = runRouter(st, o);
    REQUIRE(s.failed_nets == 0);
    requireRouted(st);
    REQUIRE(s.batches == static_cast<int64_t>(ran.size()));
    REQUIRE(std::is_sorted(retries.begin(), retries.end()));
    REQUIRE(retries.back() == 4);

    // each pass over the queue: the batches of its tasks, in the asked order
    for (int pass = 0; pass <= 4; ++pass) {
        INFO("pass " << pass);
        std::vector<RerouteTask> queue;
        for (const RerouteTask& t : seen)
            if (t.retries == pass) queue.push_back(t);
        std::sort(queue.begin(), queue.end(),
                  [](const RerouteTask& a, const RerouteTask& b) { return a.net < b.net; });
        std::vector<std::vector<int>> expected;
        for (const auto& batch : makeBatches(queue, g, o.batchCap)) {
            expected.emplace_back();
            for (int i : batch) expected.back().push_back(queue[i].net);
        }
        REQUIRE(expected.size() > 1);
        if (o.batchOrder == "reverse") std::reverse(expected.begin(), expected.end());
        std::vector<std::vector<int>> actual;
        for (std::size_t b = 0; b < ran.size(); ++b)
            if (retries[b] == pass) actual.push_back(ran[b]);
        REQUIRE(actual == expected);
    }
}

TEST_CASE("inconsistent demand fails the self-check") {
    State st = stateFromS1();
    ++st.demand.wires[st.snap.grid.idx(3, 5, 5)];
    REQUIRE_THROWS_AS(runRouter(st, opts("net", "pad=0")), InternalError);
}

TEST_CASE("the self-check runs after every iteration") {
    State st = stateFromS1();
    RouterOptions o = opts("net", "pad=0");
    o.rrrIters = 3;
    int batches = 0;
    // breaks the demand during the first iteration
    o.onBatch = [&](const std::vector<const RerouteTask*>&) {
        if (++batches == 1) ++st.demand.wires[st.snap.grid.idx(3, 5, 5)];
    };
    REQUIRE_THROWS_WITH(runRouter(st, o), Catch::Contains("self-check after iteration 1"));

    // during the second, which begins when a net comes back that is not a retry
    State full = stateFromS1();
    for (float& c : full.snap.capacity) c = std::min(c, 0.5f);  // every net overflows
    std::set<int> seen;
    bool second = false;
    o.onBatch = [&](const std::vector<const RerouteTask*>& tasks) {
        for (const RerouteTask* t : tasks) {
            if (t->retries > 0 || seen.insert(t->net).second || second) continue;
            second = true;
            ++full.demand.wires[full.snap.grid.idx(3, 5, 5)];
        }
    };
    REQUIRE_THROWS_WITH(runRouter(full, o), Catch::Contains("self-check after iteration 2"));

    State good = stateFromS1();
    batches = 0;
    o.onBatch = [&](const std::vector<const RerouteTask*>&) { ++batches; };
    const RouterSummary s = runRouter(good, o);
    REQUIRE(batches == s.batches);
}

TEST_CASE("the self-check finds nets that are neither connected nor failed") {
    // Nets 0 and 1 are routed in batches of their own. Swapping their routes afterwards
    // leaves the demand as it is, but neither reaches its pins any more.
    State st = stateFromS1();
    RouterOptions o = opts("net", "pad=0");
    o.batchCap = 1;
    // small boxes come first: others follow nets 0 and 1
    std::set<int> before;  // nets of the earlier batches
    bool swapped = false;
    o.onBatch = [&](const std::vector<const RerouteTask*>& tasks) {
        if (!swapped && before.count(0) && before.count(1)) {
            std::swap(st.nets[0].route, st.nets[1].route);
            swapped = true;
        }
        for (const RerouteTask* t : tasks) before.insert(t->net);
    };
    std::string message;
    try {
        runRouter(st, o);
    } catch (const InternalError& error) {
        message = error.what();
    }
    REQUIRE_THAT(message, Catch::Contains("neither connected nor failed"));
    REQUIRE(swapped);
}

TEST_CASE("a batch the engine rejects is an internal error") {
    // the tasks are the router's own, which are not const
    const auto breakTask = [](void (*change)(RerouteTask&)) {
        State st = stateFromS1();
        RouterOptions o = opts("net", "pad=0");
        o.onBatch = [&](const std::vector<const RerouteTask*>& tasks) {
            change(const_cast<RerouteTask&>(*tasks.front()));
        };
        REQUIRE_THROWS_AS(runRouter(st, o), InternalError);
    };
    breakTask([](RerouteTask& t) { t.ebox.ux = 1000; });     // out of the layout
    breakTask([](RerouteTask& t) { t.ebox.ux = t.ebox.lx; });  // a terminal outside
    breakTask([](RerouteTask& t) { t.terms.clear(); });
}

TEST_CASE("router options are checked") {
    const auto fails = [](const RouterOptions& o, const std::string& message) {
        State st = stateFromS1();
        REQUIRE_THROWS_WITH(runRouter(st, o), Catch::Contains(message));
        requireSameRoutes(st, stateFromS1());
    };
    fails(opts("all", "pad=0"), "--ripup must be");
    RouterOptions rip = opts("net", "pad=0");
    rip.eligible = "via";
    fails(rip, "--eligible must be");
    rip = opts("edge", "pad=0");
    rip.eligible = "any";
    fails(rip, "--eligible any needs");
    rip = opts("edge", "pad=0");
    rip.srOrder = "eager";
    fails(rip, "--sr-order must be");
    for (const char* other : {"net", "edge-all"}) {
        rip = opts(other, "pad=0");
        rip.srOrder = "exact";
        fails(rip, "--sr-order needs --ripup edge");
    }
    for (const char* boundary : {"pad", "pad=", "pad=-1", "pad=1x", "", "box"})
        fails(opts("net", boundary), "--boundary must be");
    RouterOptions o;
    o.boundary = "anbe";
    o.anbeParams = "/none/anbe.kv";
    fails(o, "/none/anbe.kv");
    o.boundary = "pad=0";
    fails(o, "--anbe-params needs --boundary anbe");
    o = {};
    o.dumpBatches = {{1, 0}};
    fails(o, "--dump-batch needs");  // a directory to write to
    o = {};
    o.mode = "fast";
    fails(o, "--mode must be");
    o = {};
    o.batchCap = -1;
    fails(o, "--batch-cap must be");
    o = {};
    o.batchOrder = "sideways";
    fails(o, "--batch-order must be");
}
