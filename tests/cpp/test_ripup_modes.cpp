#include <catch2/catch.hpp>

#include <algorithm>
#include <random>

#include "stages/sr.h"
#include "state_helpers.h"

// The candidates of the three rip-up passes and the edge-level pass without selection.

using namespace sgr;

namespace {

const Grid G = makeS1().grid;
cell_t pin(int x, int y) { return G.idx(0, x, y); }

State stateWith(std::vector<Net> nets, float capacity = 100) {
    State st = stateFromS1();
    for (float& c : st.snap.capacity)
        if (c > 0) c = capacity;
    for (std::size_t n = 0; n < nets.size(); ++n) nets[n].id = static_cast<int>(n);
    st.nets = std::move(nets);
    st.demand = rebuildDemand(st);
    return st;
}

// A straight net along y between two pins, on layer 2.
Net straight(int x0, int x1, int y) {
    Net n{};
    n.pins = {{pin(x0, y)}, {pin(x1, y)}};
    n.route.wires = {G.idx(2, x0, y), x1 - x0};
    n.route.vias = {pin(x0, y), G.idx(1, x0, y), pin(x1, y), G.idx(1, x1, y)};
    return n;
}

// Four pins: A (1, 4), B (3, 4) and C (9, 4) on a trunk on layer 2, D (5, 8) at the end of
// a branch on layer 1 that leaves the trunk at the Steiner point (5, 4).
Net tee() {
    Net n = straight(1, 9, 4);
    n.pins = {{pin(1, 4)}, {pin(3, 4)}, {pin(9, 4)}, {pin(5, 8)}};
    n.route.vias.insert(n.route.vias.end(),
                        {pin(3, 4), G.idx(1, 3, 4), G.idx(1, 5, 4), pin(5, 8)});
    n.route.wires.insert(n.route.wires.end(), {G.idx(1, 5, 4), 4});
    return n;
}

// Makes the vias at the lower end of straight(x, ., y) overflow without a wire of the net
// doing so: the cell on layer 1 is full of fixed wires that no net of the test uses.
void fillBelow(State& st, int x, int y) {
    const cell_t c = G.idx(1, x, y);
    st.snap.fixedUsage[c] = 1;
    st.snap.capacity[c] = 0.25f;
}

void requireConsistent(const State& st, const RipupResult& r) {
    const Demand rebuilt = rebuildDemand(st);
    REQUIRE((st.demand.wires == rebuilt.wires));
    REQUIRE((st.demand.vias == rebuilt.vias));
    const std::vector<int> ids = netIds(r.tasks);
    REQUIRE(std::is_sorted(ids.begin(), ids.end()));
    for (const RerouteTask& t : r.tasks) {
        REQUIRE(sameBox(t.ebox, t.box));
        REQUIRE(t.terms.size() > 1);
    }
    REQUIRE(r.changed <= r.candidates);
}

// An unrouted net between two pins.
Net open(int x0, int y0, int x1, int y1) {
    Net n{};
    n.pins = {{pin(x0, y0)}, {pin(x1, y1)}};
    return n;
}

}  // namespace

TEST_CASE("the candidates of a pass") {
    // net 0 has a wire in overflow, net 1 only vias, net 2 none, net 3 no route, net 4 is fixed
    Net fixed = straight(1, 9, 1);
    fixed.noroute = true;
    State st = stateWith({straight(1, 9, 1), straight(1, 9, 7), straight(1, 9, 5),
                          open(2, 8, 9, 9), fixed});
    st.snap.capacity[G.idx(2, 5, 1)] = 0.5f;
    fillBelow(st, 1, 7);
    REQUIRE(viaOverflow(st.snap, st.demand, G.idx(1, 1, 7)));
    REQUIRE((overflowNets(st) == std::vector<char>{1, 1, 0, 1, 1}));

    REQUIRE((candidateNets(st, Eligible::Any) == std::vector<char>{1, 1, 0, 1, 0}));
    REQUIRE((candidateNets(st, Eligible::Wire) == std::vector<char>{1, 0, 0, 1, 0}));
}

TEST_CASE("net-level rip-up leaves a net alone that only has vias in overflow, if asked") {
    const Net viaOnly = straight(1, 9, 7);
    State st = stateWith({straight(1, 9, 1), viaOnly, open(2, 8, 9, 9)});
    st.snap.capacity[G.idx(2, 5, 1)] = 0.5f;
    fillBelow(st, 1, 7);

    SECTION("any overflow, the default") {
        const RipupResult r = ripupNetLevel(st);
        REQUIRE(netIds(r.tasks) == std::vector<int>{0, 1, 2});
        REQUIRE(st.nets[1].route.wires.empty());
        REQUIRE((r.candidates == 3 && r.changed == 2));  // net 2 had nothing to lose
        REQUIRE((r.rippedWireEdges == 16 && r.rippedVias == 8));
        requireConsistent(st, r);
    }
    SECTION("wire overflow") {
        const RipupResult r = ripupNetLevel(st, Eligible::Wire);
        REQUIRE(netIds(r.tasks) == std::vector<int>{0, 2});
        REQUIRE(st.nets[1].route.wires == viaOnly.route.wires);
        REQUIRE(st.nets[1].route.vias == viaOnly.route.vias);
        REQUIRE((r.candidates == 2 && r.changed == 1));
        REQUIRE((r.rippedWireEdges == 8 && r.rippedVias == 4));
        requireConsistent(st, r);
    }
}

TEST_CASE("edge-level rip-up without selection spares no net") {
    // five uses of one edge with room for four: the selective pass stops at the target and
    // keeps net 4, this one takes the edge from all of them
    const Net n = straight(1, 9, 4);
    State st = stateWith({n, n, n, n, n});
    st.snap.capacity[G.idx(2, 5, 4)] = 4;
    State selective = st;
    REQUIRE(netIds(ripupEdgeLevel(selective, {}).tasks) == std::vector<int>{0, 1, 2, 3});

    const RipupResult r = ripupEdgeAll(st);
    REQUIRE(netIds(r.tasks) == std::vector<int>{0, 1, 2, 3, 4});
    REQUIRE((r.candidates == 5 && r.changed == 5));
    REQUIRE((r.rippedWireEdges == 40 && r.rippedVias == 20));
    REQUIRE(st.demand.wires[G.idx(2, 5, 4)] == 0);
    requireConsistent(st, r);
}

TEST_CASE("edge-level rip-up without selection keeps what is free of overflow") {
    State st = stateWith({tee(), straight(1, 9, 7)});
    st.snap.capacity[G.idx(1, 5, 6)] = 0.5f;  // on the branch of the tee
    const RipupResult r = ripupEdgeAll(st);
    REQUIRE(netIds(r.tasks) == std::vector<int>{0});
    REQUIRE((r.candidates == 1 && r.changed == 1));
    REQUIRE(r.rippedWireEdges == 4);  // (5, 4) to (5, 8)
    REQUIRE(r.rippedVias == 2);       // at both of its ends
    REQUIRE(st.nets[0].route.wires == straight(1, 9, 4).route.wires);
    REQUIRE(r.tasks[0].terms.size() == 2);
    REQUIRE(r.tasks[0].ovflBefore == Approx(0.5));
    REQUIRE(r.tasks[0].ovflAfter == 0);
    requireConsistent(st, r);
}

TEST_CASE("edge-level rip-up without selection takes every overflowed edge of a net") {
    // two edges of the trunk overflow, on either side of pin B: both pieces go, the branch
    // to D stays on the rest of the trunk
    State st = stateWith({tee()});
    st.snap.capacity[G.idx(2, 2, 4)] = st.snap.capacity[G.idx(2, 7, 4)] = 0.5f;
    const RipupResult r = ripupEdgeAll(st);
    // A to B, and the Steiner point to C; B to the Steiner point is clean and holds the branch
    REQUIRE(r.rippedWireEdges == 2 + 4);
    REQUIRE(st.nets[0].route.wires ==
            std::vector<int32_t>({G.idx(1, 5, 4), 4, G.idx(2, 3, 4), 2}));
    REQUIRE(taskOf(r, 0).terms.size() == 3);
    requireConsistent(st, r);
}

TEST_CASE("a net that is not connected has a task in every pass") {
    const auto pass = GENERATE(0, 1, 2);
    State st = stateWith({open(2, 8, 9, 9), straight(1, 9, 4)});
    const RipupResult r =
        pass == 0 ? ripupNetLevel(st, Eligible::Wire) : pass == 1 ? ripupEdgeLevel(st, {})
                                                                  : ripupEdgeAll(st);
    REQUIRE(netIds(r.tasks) == std::vector<int>{0});
    REQUIRE((r.candidates == 1 && r.changed == 0));
    REQUIRE((r.rippedWireEdges == 0 && r.rippedVias == 0));
    requireConsistent(st, r);
}

TEST_CASE("vias in overflow start a removal only when the pass counts them") {
    // the via below pin D of the tee is in a full cell of layer 1; no wire overflows
    State st = stateWith({tee(), straight(1, 9, 7)});
    st.snap.capacity[G.idx(1, 5, 8)] = 0.25f;  // of the edge (5, 8) - (5, 9), which is not used
    REQUIRE(viaOverflow(st.snap, st.demand, pin(5, 8)));
    REQUIRE((overflowNets(st) == std::vector<char>{1, 0}));
    const State before = st;

    SECTION("wire overflow, the default: nothing to do") {
        const RipupResult r = ripupEdgeAll(st);
        REQUIRE(r.tasks.empty());
        REQUIRE((r.candidates == 0 && r.changed == 0 && r.rippedVias == 0));
        REQUIRE(st.nets[0].route.wires == before.nets[0].route.wires);
        REQUIRE(st.nets[0].route.vias == before.nets[0].route.vias);
    }
    SECTION("any overflow: the via goes with its branch") {
        const RipupResult r = ripupEdgeAll(st, Eligible::Any);
        REQUIRE(netIds(r.tasks) == std::vector<int>{0});
        REQUIRE((r.candidates == 1 && r.changed == 1));
        REQUIRE((r.rippedWireEdges == 4 && r.rippedVias == 2));
        REQUIRE(st.nets[0].route.wires == straight(1, 9, 4).route.wires);
        REQUIRE(taskOf(r, 0).terms.size() == 2);
        requireConsistent(st, r);
    }
    SECTION("the selective pass scores wire edges only") {
        REQUIRE(ripupEdgeLevel(st, {}).tasks.empty());
        REQUIRE(st.nets[0].route.vias == before.nets[0].route.vias);
    }
}

TEST_CASE("edge-level rip-up without selection judges overflow by the start of the pass") {
    // Trunk A (1, 4) - Steiner point (5, 4) - Steiner point (7, 4) - B (9, 4) with pin C
    // below (7, 4), and from (5, 4) a branch on layer 1 down to pin D (5, 1). The trunk
    // overflows between A and (5, 4). The via that holds the branch is in overflow only
    // because of the other net, which starts in its cell on layer 1 and is removed as well.
    // By the demand of the moment the via would be clean once that net is gone, and the
    // Steiner point would stay; by that of the start it has one clean edge left and is
    // dissolved, whichever net comes first.
    Net trunk = straight(1, 9, 4);
    trunk.pins = {{pin(1, 4)}, {pin(9, 4)}, {pin(7, 4)}, {pin(5, 1)}};
    trunk.route.wires.insert(trunk.route.wires.end(), {G.idx(1, 5, 1), 3});
    trunk.route.vias.insert(trunk.route.vias.end(),
                            {pin(7, 4), G.idx(1, 7, 4), G.idx(1, 5, 4), pin(5, 1)});
    Net other{};
    other.pins = {{pin(5, 4)}, {pin(5, 6)}};
    other.route.wires = {G.idx(1, 5, 4), 2};
    other.route.vias = {pin(5, 4), pin(5, 6)};
    const cell_t via = G.idx(1, 5, 4);
    for (const bool otherFirst : {true, false}) {
        State st = otherFirst ? stateWith({other, trunk}) : stateWith({trunk, other});
        const int t = otherFirst ? 1 : 0, o = 1 - t;
        st.snap.capacity[G.idx(2, 2, 4)] = 0.5f;
        st.snap.capacity[via] = 0.75f;  // half of two wires at the cell is too much, of one not
        REQUIRE(viaOverflow(st.snap, st.demand, via));
        REQUIRE(wireOverflow(st.snap, st.demand, via));  // the first edge of the other net
        State later = st;  // without the other net
        applyRoute(later.demand, later.nets[o].route, -1);
        REQUIRE_FALSE(viaOverflow(later.snap, later.demand, via));

        const RipupResult r = ripupEdgeAll(st);
        REQUIRE(netIds(r.tasks) == std::vector<int>{0, 1});
        REQUIRE(st.nets[o].route.wires.empty());
        // A to (5, 4), on to (7, 4), and the branch to D
        REQUIRE(st.nets[t].route.wires == std::vector<int32_t>({G.idx(2, 7, 4), 2}));
        REQUIRE(taskOf(r, t).terms.size() == 3);
        REQUIRE(r.rippedWireEdges == 2 + 4 + 2 + 3);
        requireConsistent(st, r);
    }
}
