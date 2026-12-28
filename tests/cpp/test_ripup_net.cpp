#include <catch2/catch.hpp>

#include <algorithm>

#include "stages/boundary.h"
#include "stages/ripup.h"
#include "state_helpers.h"

using namespace sgr;

TEST_CASE("net-level rip-up on S1") {
    State st = stateFromS1();
    const Grid& g = st.snap.grid;
    RipupResult r = ripupNetLevel(st);

    REQUIRE(netIds(r.tasks) == std::vector<int>{0, 1, 2, 5});
    REQUIRE(r.rippedWireEdges == 26);
    REQUIRE(r.rippedVias == 14);
    REQUIRE(st.demand.wires[g.idx(2, 4, 1)] == 0);
    REQUIRE(st.demand.wires[g.idx(2, 4, 8)] == 1);  // net 3 stays
    const Demand rebuilt = rebuildDemand(st);
    REQUIRE(st.demand.wires == rebuilt.wires);
    REQUIRE(st.demand.vias == rebuilt.vias);
    for (int n : {0, 1, 2, 5}) {
        REQUIRE(st.nets[n].route.wires.empty());
        REQUIRE(st.nets[n].route.vias.empty());
    }
    REQUIRE_FALSE(st.nets[3].route.wires.empty());

    // pins in their original order
    REQUIRE(taskOf(r, 2).terms.size() == 3);
    REQUIRE(taskOf(r, 2).terms[0].cells == std::vector<cell_t>{g.idx(0, 3, 1)});
    REQUIRE(taskOf(r, 2).terms[1].cells == std::vector<cell_t>{g.idx(0, 8, 1)});
    REQUIRE(taskOf(r, 2).terms[2].cells == std::vector<cell_t>{g.idx(0, 5, 6)});
    REQUIRE(sameBox(taskOf(r, 2).box, Box{3, 1, 8, 6}));
    REQUIRE(sameBox(taskOf(r, 5).box, Box{2, 3, 9, 7}));
    for (const RerouteTask& t : r.tasks) {
        REQUIRE(sameBox(t.ebox, t.box));
        REQUIRE(t.retries == 0);
        REQUIRE_FALSE(t.exclusive);
        REQUIRE(t.ovflAfter == 0);
    }
    REQUIRE(taskOf(r, 0).ovflBefore > 0);
    REQUIRE(taskOf(r, 5).ovflBefore == 0);  // it had no route
    // net 0 crosses the four overflowed edges x = 3, 4, 5, 7: demand 3 + 1.5 sqrt(0.5)
    REQUIRE(taskOf(r, 0).ovflBefore == Approx(4 * (3 + 1.5 * std::sqrt(0.5) - 4)));
}

TEST_CASE("terminalsOf an unrouted and a routed S1 net") {
    State st = stateFromS1();
    const Grid& g = st.snap.grid;

    // fully routed: one terminal holding every cell of the route
    const std::vector<Terminal> whole = terminalsOf(g, st.nets[2]);
    REQUIRE(whole.size() == 1);
    const std::vector<cell_t>& cells = whole[0].cells;
    REQUIRE(std::is_sorted(cells.begin(), cells.end()));
    REQUIRE(std::adjacent_find(cells.begin(), cells.end()) == cells.end());
    for (cell_t c : {g.idx(0, 3, 1), g.idx(2, 5, 1), g.idx(1, 5, 6), g.idx(0, 5, 6)})
        REQUIRE(std::binary_search(cells.begin(), cells.end(), c));

    // no route: one terminal per pin, equal sizes so lowest cell first
    const std::vector<Terminal> pins = terminalsOf(g, st.nets[5]);
    REQUIRE(pins.size() == 2);
    cell_t a = g.idx(0, 2, 7), b = g.idx(0, 9, 3);
    if (a > b) std::swap(a, b);
    REQUIRE(pins[0].cells == std::vector<cell_t>{a});
    REQUIRE(pins[1].cells == std::vector<cell_t>{b});
}

TEST_CASE("terminalsOf puts the largest piece first") {
    State st = stateFromS1();
    const Grid& g = st.snap.grid;
    Net net = st.nets[5];
    net.pins = {{g.idx(0, 0, 0)}, {g.idx(0, 5, 5)}, {g.idx(0, 9, 9)}};
    // a piece on layer 2 that reaches down to the last pin, and nothing else
    net.route.wires = {g.idx(2, 6, 9), 3};
    net.route.vias = {g.idx(0, 9, 9), g.idx(1, 9, 9)};

    const std::vector<Terminal> t = terminalsOf(g, net);
    REQUIRE(t.size() == 3);
    std::vector<cell_t> piece{g.idx(0, 9, 9), g.idx(1, 9, 9), g.idx(2, 6, 9),
                              g.idx(2, 7, 9), g.idx(2, 8, 9), g.idx(2, 9, 9)};
    std::sort(piece.begin(), piece.end());
    REQUIRE(t[0].cells == piece);
    REQUIRE(t[1].cells == std::vector<cell_t>{g.idx(0, 0, 0)});
    REQUIRE(t[2].cells == std::vector<cell_t>{g.idx(0, 5, 5)});
}

TEST_CASE("a pin with two access points is one terminal") {
    State st = stateFromS1();
    const Grid& g = st.snap.grid;
    Net net = st.nets[5];
    // pin 0 has one access point on the piece of route and one away from it
    net.pins = {{g.idx(0, 6, 9), g.idx(0, 1, 2)}, {g.idx(0, 9, 3)}};
    net.route.wires = {g.idx(2, 6, 9), 2};
    net.route.vias = {g.idx(0, 6, 9), g.idx(1, 6, 9)};
    const std::vector<Terminal> t = terminalsOf(g, net);
    REQUIRE(t.size() == 2);
    REQUIRE(t[0].cells.size() == 6);  // layers 0 and 1, three cells of wire, the other point
    for (cell_t c : {g.idx(0, 6, 9), g.idx(0, 1, 2), g.idx(2, 8, 9)})
        REQUIRE(std::binary_search(t[0].cells.begin(), t[0].cells.end(), c));
    REQUIRE(t[1].cells == std::vector<cell_t>{g.idx(0, 9, 3)});
}

TEST_CASE("resetTerminals takes the pieces of the route and their box") {
    State st = stateFromS1();
    const Grid& g = st.snap.grid;
    RerouteTask task;
    task.net = 5;
    task.box = task.ebox = {2, 3, 9, 7};  // of the pins (2, 7) and (9, 3)
    resetTerminals(task, g, st.nets[5]);
    REQUIRE(sameBox(task.box, Box{2, 3, 9, 7}));  // no route, nothing new

    // a route from (2, 7) that leaves the box of the pins
    Net net = st.nets[5];
    net.route.wires = {g.idx(1, 2, 7), 2};
    net.route.vias = {g.idx(0, 2, 7)};
    task.ebox = {0, 0, 11, 9};
    resetTerminals(task, g, net);
    REQUIRE(task.terms.size() == 2);
    REQUIRE(task.terms[0].cells.size() == 4);  // layer 0, then (2, 7) to (2, 9) on layer 1
    REQUIRE(sameBox(task.box, Box{2, 3, 9, 9}));
    REQUIRE(sameBox(task.ebox, Box{0, 0, 11, 9}));  // not touched
}

TEST_CASE("pad and retry expansion clamp to layout") {
    const Grid g = makeS1().grid;  // 12 x 10
    std::vector<RerouteTask> tasks(1);
    tasks[0].box = tasks[0].ebox = {0, 0, 3, 3};
    applyFixedPad(tasks, g, 2);
    REQUIRE(sameBox(tasks[0].ebox, Box{0, 0, 5, 5}));
    REQUIRE(sameBox(tasks[0].box, Box{0, 0, 3, 3}));

    RerouteTask& t = tasks[0];
    for (int i = 1; i <= 3; ++i) {
        expandForRetry(t, g);
        REQUIRE(t.retries == i);
        REQUIRE_FALSE(t.exclusive);
        REQUIRE(sameBox(t.ebox, Box{0, 0, 11, 9}));
    }
    expandForRetry(t, g);
    REQUIRE(t.retries == 4);
    REQUIRE(t.exclusive);
    REQUIRE(sameBox(t.ebox, Box{0, 0, 11, 9}));
}

TEST_CASE("retry expansion grows the current ebox by KAPPA per side") {
    const Grid g{5, 100, 90, 128, 0};
    RerouteTask t;
    t.box = {40, 40, 43, 43};
    t.ebox = {38, 38, 45, 45};  // already padded
    expandForRetry(t, g);
    REQUIRE(sameBox(t.ebox, Box{30, 30, 53, 53}));
    expandForRetry(t, g);
    REQUIRE(sameBox(t.ebox, Box{22, 22, 61, 61}));
    expandForRetry(t, g);
    REQUIRE(sameBox(t.ebox, Box{14, 14, 69, 69}));
    REQUIRE_FALSE(t.exclusive);
    expandForRetry(t, g);
    REQUIRE(sameBox(t.ebox, Box{0, 0, 99, 89}));
    REQUIRE(t.exclusive);
}
