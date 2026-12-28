#include <catch2/catch.hpp>

#include <cmath>
#include <stdexcept>
#include <vector>

#include "state_helpers.h"

using namespace sgr;

TEST_CASE("S1 demand and overflow") {
    State st = stateFromS1();
    const Grid& g = st.snap.grid;
    REQUIRE(st.demand.wires[g.idx(2, 4, 1)] == 3);
    REQUIRE(st.demand.wires[g.idx(2, 1, 1)] == 1);
    REQUIRE(inCellViaUsage(g, st.demand, g.idx(1, 1, 1)) == 2);  // one from below, one upwards
    REQUIRE(wireDemand(st.snap, st.demand, g.idx(2, 3, 1)) == Approx(3 + 1.5 * std::sqrt(0.5)));
    for (int x = 1; x <= 9; ++x)
        REQUIRE(wireOverflow(st.snap, st.demand, g.idx(2, x, 1)) ==
                (x == 3 || x == 4 || x == 5 || x == 7));
    auto ov = overflowNets(st);
    REQUIRE(std::vector<int>(ov.begin(), ov.end()) == std::vector<int>{1, 1, 1, 0, 0, 1});

    // makeState rebuilds the demand from the routes; it matches the snapshot's
    REQUIRE(st.demand.wires == st.snap.wires);
    REQUIRE(st.demand.vias == st.snap.vias);
}

TEST_CASE("used area and via overflow") {
    const Grid g{3, 4, 4, 4, 0};  // layer 1 vertical, layer 2 horizontal
    Demand d{std::vector<int32_t>(g.cells()), std::vector<int32_t>(g.cells())};
    std::vector<float> fixed(g.cells(), 0.0f);
    const cell_t c = g.idx(1, 2, 1);  // wires run along y here
    d.wires[c - 1] = 3;
    d.wires[c] = 2;
    fixed[c] = 1.0f;
    REQUIRE(inCellUsedArea(g, d, fixed.data(), c) == Approx(3.0));
    // the first cell of a row has no edge before it
    d.wires[g.idx(1, 2, 3)] = 100;  // last slot of the row before (3, 0)
    d.wires[g.idx(1, 3, 0)] = 4;
    REQUIRE(inCellUsedArea(g, d, fixed.data(), g.idx(1, 3, 0)) == Approx(2.0));

    Snapshot s;
    s.grid = g;
    s.fixedUsage = fixed;
    s.capacity.assign(g.cells(), 100.0f);
    const cell_t lower = c, upper = g.up(c);
    REQUIRE_FALSE(viaOverflow(s, d, lower));
    s.capacity[lower] = 2.9f;
    REQUIRE(viaOverflow(s, d, lower));
    s.capacity[lower] = 3.0f;  // equal is not over
    REQUIRE_FALSE(viaOverflow(s, d, lower));
    d.wires[upper] = 2;
    s.capacity[upper] = 0.5f;
    REQUIRE(viaOverflow(s, d, lower));
    REQUIRE_FALSE(viaOverflow(s, d, g.idx(2, 2, 1)));  // no via above the top layer
}

TEST_CASE("applyRoute adds and removes every unit edge and via") {
    State st = stateFromS1();
    Demand d = rebuildDemand(st);
    REQUIRE(d.wires == st.demand.wires);
    for (const Net& net : st.nets) applyRoute(d, net.route, -1);
    REQUIRE(d.wires == std::vector<int32_t>(st.snap.grid.cells()));
    REQUIRE(d.vias == std::vector<int32_t>(st.snap.grid.cells()));
}

TEST_CASE("solution round trip and setRoutes") {
    State st = stateFromS1();
    const Solution sol = toSolution(st, "r", "v");
    REQUIRE(sol.design == "S1");
    REQUIRE(sol.router == "r");
    REQUIRE(sol.variant == "v");
    REQUIRE(sol.netWireOff == st.snap.netWireOff);
    REQUIRE(sol.wireSeg == st.snap.wireSeg);
    REQUIRE(sol.netViaOff == st.snap.netViaOff);
    REQUIRE(sol.viaCell == st.snap.viaCell);

    Solution none = sol;
    none.netWireOff.assign(sol.netWireOff.size(), 0);
    none.netViaOff = none.netWireOff;
    none.wireSeg.clear();
    none.viaCell.clear();
    setRoutes(st, none);
    REQUIRE(st.demand.wires == std::vector<int32_t>(st.snap.grid.cells()));
    auto ov = overflowNets(st);  // every net that needs a route is now disconnected
    REQUIRE(std::vector<int>(ov.begin(), ov.end()) == std::vector<int>{1, 1, 1, 1, 0, 1});
}

TEST_CASE("inconsistent input is rejected") {
    const Snapshot good = makeS1();
    const Grid& g = good.grid;
    const auto rejects = [&](auto&& damage) {
        Snapshot s = good;
        damage(s);
        REQUIRE_THROWS_AS(makeState(s), std::runtime_error);
    };
    rejects([](Snapshot& s) { s.capacity.pop_back(); });
    rejects([](Snapshot& s) { s.netBox.pop_back(); });
    rejects([](Snapshot& s) { s.ovflNet.pop_back(); });
    rejects([](Snapshot& s) { s.netPinOff.back() += 1; });
    rejects([](Snapshot& s) { s.pinApOff[1] = -1; });
    rejects([](Snapshot& s) { s.pinApOff[1] = 0; });  // a pin with no access point
    rejects([&](Snapshot& s) { s.apCell[0] = g.cells(); });
    rejects([](Snapshot& s) { s.netWireOff.pop_back(); });
    rejects([](Snapshot& s) { s.netViaOff.back() -= 1; });
    rejects([](Snapshot& s) { s.wireSeg[1] = 0; });
    rejects([](Snapshot& s) { s.wireSeg[1] = 11; });  // past the end of the row
    rejects([&](Snapshot& s) { s.wireSeg[0] = g.idx(0, 1, 1); });
    rejects([&](Snapshot& s) { s.viaCell[0] = g.idx(4, 1, 1); });  // nothing above the top
    rejects([](Snapshot& s) { s.viaCell[0] = -1; });
}
