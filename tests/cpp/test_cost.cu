// Cost schedule, cost kernels and the device layer of the Engine. The kernels are
// compared with GGR itself on a real design in tests/py/test_cost_vs_xplace.py.

#include <algorithm>
#include <catch2/catch.hpp>
#include <cstdint>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/cost.h"
#include "gpu/engine.h"
#include "ref/cpu_maze.h"
#include "synth.h"

using namespace sgr;

namespace {

Demand emptyDemand(const Grid& g) {
    return {std::vector<int32_t>(g.cells(), 0), std::vector<int32_t>(g.cells(), 0)};
}

struct Costs {
    std::vector<int32_t> wire, via;
    std::vector<int64_t> prefix;
};

Costs download(const Engine& e) {
    Costs c;
    e.downloadCosts(c.wire, c.via);
    e.downloadPrefix(c.prefix);
    return c;
}

Costs costsOf(const Snapshot& s, const Demand& d, const CostParams& p) {
    Engine e(s.grid, {});
    e.uploadStatic(s);
    e.uploadDemand(d);
    e.computeCosts(p);
    return download(e);
}

// Rows of layers >= 1; layer 0 has no wires and no prefix.
void requirePrefixMatchesReference(const Grid& g, const Costs& c) {
    std::vector<int64_t> expected(g.cells(), 0);
    ref::buildPrefix(g, c.wire.data(), expected.data());
    REQUIRE(c.prefix.size() == expected.size());
    int64_t wrong = 0;
    for (cell_t i = g.N * g.N; i < g.cells(); ++i) wrong += c.prefix[i] != expected[i];
    REQUIRE(wrong == 0);
}

}  // namespace

TEST_CASE("schedule for one R&R iteration") {
    const Snapshot s = makeS1();
    const CostParams p = scheduleFor(s, 1, 1);
    REQUIRE(p.logisticSlope == 2.0f);
    REQUIRE(p.viaMultiplier == 100.0f);
    REQUIRE(p.unitViaCost == 400.0f);
    REQUIRE(p.unitShortDiscounted.size() == 5);
    REQUIRE(p.unitShortDiscounted[0] == 0.0f);
    REQUIRE(p.unitShortDiscounted[2] == 50.0f);

    const CostParams q = scheduleFor(s, 2, 3);
    REQUIRE(q.logisticSlope == 4.0f);
    REQUIRE(q.viaMultiplier == 20.0f);
    REQUIRE(q.unitShortDiscounted[2] == Approx(50 * 0.7));

    REQUIRE(scheduleFor(s, 3, 3).viaMultiplier == 4.0f);
    REQUIRE(scheduleFor(s, 5, 5).viaMultiplier == 4.0f);  // the floor, not 100 / 5^4

    REQUIRE_THROWS_AS(scheduleFor(s, 0, 1), std::invalid_argument);
    REQUIRE_THROWS_AS(scheduleFor(s, 2, 1), std::invalid_argument);
}

TEST_CASE("cost kernels on S1 with empty demand") {
    const Snapshot s = makeS1();
    const Grid& g = s.grid;
    Engine e(g, {});
    e.uploadStatic(s);
    e.uploadDemand(emptyDemand(g));
    e.computeCosts(scheduleFor(s, 1, 1));
    const Costs c = download(e);

    REQUIRE(c.wire[g.idx(2, 4, 1)] == 100);           // no usage: expectedLen = 0, only wireDist
    REQUIRE(c.wire[g.idx(0, 4, 1)] == GGR_INF_COST);  // no capacity
    REQUIRE(c.via[g.idx(1, 4, 4)] == 40003);          // 400 * (100 + 2/257): myExp(2 * 4) = 256
    REQUIRE(c.via[g.idx(0, 4, 4)] == 40201);          // 400 * (100 + 1/2 + 1/257): no capacity below
    REQUIRE(c.prefix[g.idx(2, 5, 1)] - c.prefix[g.idx(2, 1, 1)] == 400);
    requirePrefixMatchesReference(g, c);
    REQUIRE(e.counters().launches ==
            std::map<std::string, uint64_t>{{"cost_wire", 1}, {"cost_via", 1}, {"cost_prefix", 1}});
}

TEST_CASE("cost rises with usage") {
    const Snapshot s = makeS1();
    const Grid& g = s.grid;
    const Costs c = costsOf(s, {s.wires, s.vias}, scheduleFor(s, 1, 1));
    REQUIRE(c.wire[g.idx(2, 4, 1)] > c.wire[g.idx(2, 4, 8)]);  // three wires, overflowed; one wire
    REQUIRE(c.wire[g.idx(2, 4, 8)] == 122);  // 100 + int(1 * 100 / 4) / (1 + exp(2 * 2)) * 50
    REQUIRE(c.wire[g.idx(2, 4, 5)] == 100);
    REQUIRE(c.via[g.idx(1, 4, 1)] > c.via[g.idx(1, 4, 8)]);
    requirePrefixMatchesReference(g, c);
}

TEST_CASE("costs of a later iteration") {
    const Snapshot s = makeS1();
    const Grid& g = s.grid;
    const Costs c = costsOf(s, {s.wires, s.vias}, scheduleFor(s, 2, 3));  // slope 4, short 35
    // int(3 * 100 / 4) = 75; remain = 4 - (3 + 1 + 1.5 * sqrt(0.5)) = -1.06066;
    // 100 + 75 / (1 + exp(4 * -1.06066)) * 35 = 100 + 2625 / 1.01437 = 2687.8
    REQUIRE(c.wire[g.idx(2, 4, 1)] == 2687);
    REQUIRE(c.via[g.idx(1, 4, 5)] == 8000);  // 400 * (20 + 2/65537): myExp(4 * 4) = 65536
}

TEST_CASE("computeCosts uses the per-layer costs of each call") {
    const Snapshot s = makeS1();
    const cell_t overflowed = s.grid.idx(2, 4, 1);
    CostParams p = scheduleFor(s, 1, 1);
    const int32_t expected = costsOf(s, {s.wires, s.vias}, p).wire[overflowed];

    Engine e(s.grid, {});
    e.uploadStatic(s);
    e.uploadDemand({s.wires, s.vias});
    e.computeCosts(p);
    p.unitShortDiscounted[2] = 0;
    e.computeCosts(p);
    REQUIRE(download(e).wire[overflowed] == 100);  // wireDist alone
    p.unitShortDiscounted[2] = 50;
    e.computeCosts(p);
    REQUIRE(download(e).wire[overflowed] == expected);

    p.unitShortDiscounted.pop_back();
    REQUIRE_THROWS_AS(e.computeCosts(p), std::invalid_argument);
}

TEST_CASE("cells without a GGR cost are GGR_INF_COST and costs are at least 1") {
    Snapshot s = makeS1();
    const Grid& g = s.grid;
    const int layerSize = g.N * g.N;
    // usable everywhere, also on layer 0 and in the last slot of each row; everything is free
    s.capacity.assign(g.cells(), 4.0f);
    s.wireDist.assign(g.cells(), 0.0f);
    CostParams p = scheduleFor(s, 1, 1);
    p.unitViaCost = 0;
    const Costs c = costsOf(s, emptyDemand(g), p);
    int64_t wrong = 0;
    for (cell_t i = 0; i < g.cells(); ++i) {
        const bool wireUndefined = i < layerSize || i % g.N + 1 == g.N;
        const bool viaUndefined = i >= (g.L - 1) * layerSize;
        wrong += c.wire[i] != (wireUndefined ? GGR_INF_COST : 1);
        wrong += c.via[i] != (viaUndefined ? GGR_INF_COST : 1);
    }
    REQUIRE(wrong == 0);

    // GGR's upper limit
    s.wireDist.assign(g.cells(), 3e7f);
    p.unitViaCost = 1e6f;
    const Costs capped = costsOf(s, emptyDemand(g), p);
    REQUIRE(capped.wire[g.idx(2, 4, 1)] == GGR_INF_COST);
    REQUIRE(capped.via[g.idx(1, 4, 4)] == GGR_INF_COST);
}

TEST_CASE("loadCosts rebuilds the prefix, on rows longer than a block") {
    const Grid g{3, 1337, 1433, 1440, 1};
    std::mt19937 rng(10);
    std::uniform_int_distribution<int32_t> value(1, GGR_INF_COST);  // row sums exceed 32 bits
    std::vector<int32_t> wire(g.cells()), via(g.cells());
    for (int32_t& v : wire) v = value(rng);
    for (int32_t& v : via) v = value(rng);

    Engine e(g, {});
    e.loadCosts(wire, via);
    const Costs c = download(e);
    REQUIRE((c.wire == wire));
    REQUIRE((c.via == via));
    REQUIRE(*std::max_element(c.prefix.begin(), c.prefix.end()) > INT32_MAX);
    requirePrefixMatchesReference(g, c);
    REQUIRE(e.counters().launches == std::map<std::string, uint64_t>{{"cost_prefix", 1}});

    // the device-wide figure covers the buffers, all of which are live
    e.sampleMemory();
    REQUIRE(e.counters().bytesAllocated == e.counters().peakBytes);
    // on every cell 10 arrays of 4 bytes and one of 8; on every (x, y) two owners of 4 bytes and
    // a flag; two counters
    REQUIRE(e.counters().peakBytes == 48u * g.cells() + 9u * g.N * g.N + 16);
    // The figure is device-wide: another process that frees or allocates memory on this
    // GPU during the test disturbs it, hence the generous margin.
    REQUIRE(e.peakGpuBytes() >= e.counters().peakBytes / 2);
}

TEST_CASE("trace mode counts the wire costs that differ from the previous ones") {
    const Snapshot s = makeS1();
    const Grid& g = s.grid;
    EngineConfig config;
    config.trace = true;
    Engine e(g, config);
    e.uploadStatic(s);
    Demand d{s.wires, s.vias};
    e.uploadDemand(d);
    const CostParams params = scheduleFor(s, 1, 1);
    CostTrace trace;
    e.computeCosts(params, &trace);
    REQUIRE(trace.us > 0);
    REQUIRE_FALSE(trace.changedEdges.has_value());  // nothing to compare with
    e.computeCosts(params, &trace);
    REQUIRE(trace.changedEdges == 0);

    std::vector<int32_t> before, after, via;
    e.downloadCosts(before, via);
    for (int x = 0; x < 6; ++x) d.wires[g.idx(2, x, 5)] = 9;
    e.uploadDemand(d);
    e.computeCosts(params, &trace);
    e.downloadCosts(after, via);
    int64_t expected = 0;
    for (cell_t c = 0; c < g.cells(); ++c) expected += before[c] != after[c];
    REQUIRE(expected > 0);
    REQUIRE(trace.changedEdges == expected);

    Engine timed(g, {});
    timed.uploadStatic(s);
    timed.uploadDemand(d);
    REQUIRE_THROWS_AS(timed.computeCosts(params, &trace), std::invalid_argument);
}

TEST_CASE("DevBuf accounting") {
    Counters counters;
    {
        DevBuf<int32_t> a(counters, 100);
        REQUIRE(counters.bytesAllocated == 400);
        {
            DevBuf<int64_t> b(counters, 50);
            REQUIRE(counters.bytesAllocated == 800);
        }
        REQUIRE(counters.bytesAllocated == 400);
        REQUIRE(counters.peakBytes == 800);

        DevBuf<int32_t> moved = std::move(a);
        REQUIRE(a.size() == 0);
        REQUIRE(counters.bytesAllocated == 400);
        std::vector<int32_t> in(100, 7), out;
        moved.upload(in);
        moved.download(out);
        REQUIRE(out == in);
        moved.zero();
        moved.download(out);
        REQUIRE(out == std::vector<int32_t>(100, 0));
        REQUIRE_THROWS_AS(moved.upload(std::vector<int32_t>(99)), std::invalid_argument);
        moved = DevBuf<int32_t>(counters, 10);
        REQUIRE(counters.bytesAllocated == 40);
    }
    REQUIRE(counters.bytesAllocated == 0);
    REQUIRE(counters.peakBytes == 800);
}

TEST_CASE("engine demand round trip and errors") {
    const Snapshot s = makeS1();
    Engine e(s.grid, {});
    e.uploadDemand({s.wires, s.vias});
    Demand back;
    e.downloadDemand(back);
    REQUIRE(back.wires == s.wires);
    REQUIRE(back.vias == s.vias);

    Snapshot other = s;
    other.grid.m1dir = 1;
    REQUIRE_THROWS_AS(e.uploadStatic(other), std::invalid_argument);
    EngineConfig noSuchDevice;
    noSuchDevice.device = 1000;
    REQUIRE_THROWS_WITH(Engine(s.grid, noSuchDevice), Catch::Contains("cudaSetDevice"));
    // the failed call is not blamed on the next launch
    e.uploadStatic(s);
    REQUIRE_NOTHROW(e.computeCosts(scheduleFor(s, 1, 1)));
}
