#include <catch2/catch.hpp>

#include <algorithm>
#include <cmath>

#include "stages/sr.h"
#include "state_helpers.h"

using namespace sgr;

namespace {

bool hasTask(const RipupResult& r, int net) {
    const std::vector<int> ids = netIds(r.tasks);
    return std::find(ids.begin(), ids.end(), net) != ids.end();
}

// The S1 layout with these nets only, whose ids are their positions. A wide capacity keeps
// every edge free of overflow until a test lowers it.
State stateWith(std::vector<Net> nets, float capacity = 100) {
    State st = stateFromS1();
    for (float& c : st.snap.capacity)
        if (c > 0) c = capacity;
    for (std::size_t n = 0; n < nets.size(); ++n) nets[n].id = static_cast<int>(n);
    st.nets = std::move(nets);
    st.demand = rebuildDemand(st);
    return st;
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
        for (std::size_t i = 1; i < t.terms.size(); ++i)
            REQUIRE(t.terms[i - 1].cells.size() >= t.terms[i].cells.size());
    }
}

bool holds(const Terminal& t, cell_t c) {
    return std::binary_search(t.cells.begin(), t.cells.end(), c);
}

int64_t uses(const std::vector<int32_t>& demand) {
    int64_t sum = 0;
    for (int32_t d : demand) sum += d;
    return sum;
}

const Grid G = makeS1().grid;
cell_t pin(int x, int y) { return G.idx(0, x, y); }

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

}  // namespace

TEST_CASE("SR on S1 rips the multi-pin net and exactly one of the straight nets") {
    State st = stateFromS1();
    const Grid& g = st.snap.grid;
    const State orig = stateFromS1();
    const RipupResult r = ripupEdgeLevel(st, SrParams{});
    REQUIRE(hasTask(r, 2));
    REQUIRE(taskOf(r, 2).terms.size() == 3);
    REQUIRE(st.nets[2].route.wires.empty());
    REQUIRE(hasTask(r, 0) != hasTask(r, 1));
    const int kept = hasTask(r, 0) ? 1 : 0;
    REQUIRE(st.nets[kept].route.wires == orig.nets[kept].route.wires);
    REQUIRE(hasTask(r, 5));
    REQUIRE_FALSE(hasTask(r, 3));
    REQUIRE_FALSE(hasTask(r, 4));
    REQUIRE(r.rippedWireEdges < 26);
    for (int x : {3, 4, 5, 7}) {  // the edges that overflowed
        const cell_t e = g.idx(2, x, 1);
        REQUIRE((wireDemand(st.snap, st.demand, e) <= 0.3f * st.snap.capacity[e] ||
                 st.demand.wires[e] == 0));
    }
    requireConsistent(st, r);
    REQUIRE(uses(orig.demand.wires) - uses(st.demand.wires) == r.rippedWireEdges);
    REQUIRE(uses(orig.demand.vias) - uses(st.demand.vias) == r.rippedVias);

    // net 0 scores higher than net 1 because the detour is smaller for its size
    REQUIRE(kept == 1);
    // the overflow of the nets' original edges
    REQUIRE(taskOf(r, 0).ovflBefore == Approx(4 * (3 + 1.5 * std::sqrt(0.5) - 4)));
    REQUIRE(taskOf(r, 0).ovflAfter == 0);
    REQUIRE(taskOf(r, 5).ovflBefore == 0);
}

TEST_CASE("the score of an edge") {
    const State st = stateFromS1();
    const Grid& g = st.snap.grid;
    const double one = 1.5 * std::sqrt(0.5);  // via pressure of one via at either end

    // straight net 0 in the overflowed row y = 1: five of the seven tracks are inside the
    // layout and four of them are empty; more than a tenth of the box's nine edges are full;
    // layer 3 is empty
    SrScore s = srScore(st, 0, g.idx(2, 4, 1), {});
    REQUIRE(s.relief == Approx(3 + one - 1.2));
    REQUIRE(s.tau == Approx(0.2));
    REQUIRE(s.parallel == Approx(0.5 * 0.8));
    REQUIRE(s.perpendicular == Approx(1));
    REQUIRE(s.feasibility == Approx(0.3 * 0.2 + 0.4 * 0.4 + 0.3));
    REQUIRE(s.penalty == Approx(std::exp(-2 / 0.9)));
    REQUIRE(s.total == Approx(s.relief * s.feasibility * s.penalty));

    // the vertical wire of net 2, demand 1 + one. On tracks x = 2, 3 and 8 only two stacked
    // vias at one end press (1.5 of 4). Of the 30 edges in the box 7 have demand, at rank 27
    // that of such a track. Layer 2 has a wire of the net, which leaves layer 4.
    s = srScore(st, 2, g.idx(1, 5, 1), {});
    const double own = (3 - one) / 4;
    REQUIRE(s.relief == Approx(1 + one - 1.2));
    REQUIRE(s.tau == 1);
    REQUIRE(s.parallel == Approx(0.5 * (3 + 3 * 0.625 + own) / 7 + 0.5 * (1 - 0.375)));
    REQUIRE(s.perpendicular == Approx(1));
    REQUIRE(s.penalty == Approx(std::exp(-2.0)));

    // a net without a wire: both pins off one line; layers 1 and 3 count, best one first
    State bent = stateFromS1();
    bent.demand.wires[g.idx(2, 5, 5)] = 4;
    REQUIRE(srScore(bent, 5, g.idx(2, 5, 5), {}).tau == 0.5);
    for (int x = 4; x <= 6; ++x)
        for (int y = 4; y <= 6; ++y) bent.snap.capacity[g.idx(3, x, y)] = 0;
    bent.demand.wires[g.idx(1, 4, 4)] += 2;  // one of the nine edges of layer 1 half full
    bent.demand.wires[g.idx(1, 5, 4)] = bent.demand.wires[g.idx(1, 5, 5)] = 0;
    bent.demand.vias.assign(bent.demand.vias.size(), 0);
    REQUIRE(srScore(bent, 5, g.idx(2, 5, 5), {}).perpendicular == Approx(8.5 / 9));
    // no layer of the other direction is left: the net has wires on 1, and 3 is blocked
    bent.nets[5].route.wires = {g.idx(1, 0, 0), 1};
    REQUIRE(srScore(bent, 5, g.idx(2, 5, 5), {}).perpendicular == 0);
}

TEST_CASE("only the overflowed branch of a tree is removed") {
    State st = stateWith({tee()});
    st.snap.capacity[G.idx(1, 5, 6)] = 0.5f;
    const RipupResult r = ripupEdgeLevel(st, {});
    REQUIRE(netIds(r.tasks) == std::vector<int>{0});
    REQUIRE(r.rippedWireEdges == 4);  // (5, 4) to (5, 8)
    REQUIRE(r.rippedVias == 2);       // at both of its ends
    REQUIRE(st.nets[0].route.wires == straight(1, 9, 4).route.wires);
    REQUIRE(st.demand.vias[G.idx(1, 5, 4)] == 0);
    const std::vector<Terminal>& terms = r.tasks[0].terms;
    REQUIRE(terms.size() == 2);
    for (cell_t c : {pin(1, 4), pin(3, 4), pin(9, 4)}) REQUIRE(holds(terms[0], c));
    REQUIRE(terms[1].cells == std::vector<cell_t>{pin(5, 8)});
    REQUIRE(r.tasks[0].ovflBefore == Approx(0.5));
    REQUIRE(r.tasks[0].ovflAfter == 0);
    requireConsistent(st, r);
}

TEST_CASE("Steiner point with one clean neighbour is dissolved") {
    // Trunk A (1, 4) - Steiner point (5, 4) - Steiner point (7, 4) - B (9, 4) with pin C
    // below (7, 4), and from (5, 4) a branch on layer 1 towards y = 1, where pin D is.
    Net n = straight(1, 9, 4);
    n.pins = {{pin(1, 4)}, {pin(9, 4)}, {pin(7, 4)}, {pin(5, 1)}};
    n.route.wires.insert(n.route.wires.end(), {G.idx(1, 5, 1), 3});
    n.route.vias.insert(n.route.vias.end(),
                        {pin(7, 4), G.idx(1, 7, 4), G.idx(1, 5, 4), pin(5, 1)});
    State st = stateWith({n});
    st.snap.capacity[G.idx(2, 2, 4)] = 0.5f;
    const cell_t via = G.idx(1, 5, 4);

    SECTION("two clean neighbours: it stays") {
        const RipupResult r = ripupEdgeLevel(st, {});
        REQUIRE(r.rippedWireEdges == 4);
        REQUIRE(taskOf(r, 0).terms.size() == 2);
        requireConsistent(st, r);
    }
    SECTION("the via overflows: one clean neighbour") {
        // the capacity slot of the via's lower cell; its edge (5, 4) - (5, 5) is not used
        st.snap.capacity[via] = 0;
        REQUIRE(viaOverflow(st.snap, st.demand, via));
        const RipupResult r = ripupEdgeLevel(st, {});
        // A to (5, 4), on to (7, 4), and the branch to D; there is no other overflowed wire
        REQUIRE(r.rippedWireEdges == 4 + 2 + 3);
        REQUIRE(r.rippedVias == 2 + 1 + 1);
        REQUIRE(st.nets[0].route.wires == std::vector<int32_t>{G.idx(2, 7, 4), 2});
        const std::vector<Terminal>& terms = taskOf(r, 0).terms;
        REQUIRE(terms.size() == 3);
        REQUIRE(holds(terms[0], pin(7, 4)));
        REQUIRE(holds(terms[0], pin(9, 4)));
        requireConsistent(st, r);
    }
}

TEST_CASE("the removal stops at an access point on the way") {
    Net n = straight(1, 9, 4);
    n.pins.push_back({G.idx(2, 5, 4)});  // on the trunk itself, two edges at it
    State st = stateWith({n});
    st.snap.capacity[G.idx(2, 2, 4)] = 0.5f;
    const RipupResult r = ripupEdgeLevel(st, {});
    REQUIRE(st.nets[0].route.wires == std::vector<int32_t>{G.idx(2, 5, 4), 4});
    REQUIRE(taskOf(r, 0).terms.size() == 2);
    requireConsistent(st, r);
}

TEST_CASE("multiplicity is respected") {
    // The whole route twice. Both passes count and remove both copies. The edge-level pass
    // takes all copies of an edge at once: a copy left behind would keep the net on the
    // overflowed edge and connect what the removal is to separate.
    Net n = straight(1, 9, 4);
    n.route.wires.insert(n.route.wires.end(), n.route.wires.begin(), n.route.wires.begin() + 2);
    for (int i = 0; i < 4; ++i) n.route.vias.push_back(n.route.vias[i]);
    State st = stateWith({n});
    st.snap.capacity[G.idx(2, 5, 4)] = 1;
    REQUIRE(st.demand.wires[G.idx(2, 5, 4)] == 2);
    REQUIRE(st.demand.vias[pin(1, 4)] == 2);

    const bool edgeLevel = GENERATE(true, false);
    const RipupResult r = edgeLevel ? ripupEdgeLevel(st, {}) : ripupNetLevel(st);
    REQUIRE(r.rippedWireEdges == 16);
    REQUIRE(r.rippedVias == 8);
    REQUIRE(st.demand.wires[G.idx(2, 5, 4)] == 0);
    REQUIRE(st.demand.vias[pin(1, 4)] == 0);
    REQUIRE(taskOf(r, 0).terms.size() == 2);
    requireConsistent(st, r);
}

TEST_CASE("a branch used once and one used twice") {
    Net n = tee();
    n.route.wires.insert(n.route.wires.end(), {G.idx(1, 5, 5), 1});  // one edge of the branch
    n.route.vias.push_back(pin(5, 8));
    State st = stateWith({n});
    st.snap.capacity[G.idx(1, 5, 6)] = 0.5f;
    const RipupResult r = ripupEdgeLevel(st, {});
    REQUIRE(r.rippedWireEdges == 5);
    REQUIRE(r.rippedVias == 3);
    requireConsistent(st, r);
}

TEST_CASE("a changed net loses the vias inside its pins") {
    // Pin A has access points on layers 0 to 2 at (1, 4), joined by two vias, the lower one
    // used twice. At (9, 4) pin B is on layer 0 and pin C on layer 1: the via between them
    // joins two pins.
    Net n = straight(1, 9, 4);
    n.pins = {{pin(1, 4), G.idx(1, 1, 4), G.idx(2, 1, 4)}, {pin(9, 4)}, {G.idx(1, 9, 4)}};
    n.route.vias.push_back(pin(1, 4));
    State st = stateWith({n});

    SECTION("changed") {
        st.snap.capacity[G.idx(2, 5, 4)] = 0.5f;
        const RipupResult r = ripupEdgeLevel(st, {});
        REQUIRE(r.rippedWireEdges == 8);
        REQUIRE(r.rippedVias == 3 + 1);  // in pin A, and from the wire down to pin C
        REQUIRE(st.nets[0].route.vias == std::vector<int32_t>{pin(9, 4)});
        REQUIRE(st.demand.vias[pin(1, 4)] == 0);
        const std::vector<Terminal>& terms = taskOf(r, 0).terms;
        REQUIRE(terms.size() == 2);
        REQUIRE(terms[0].cells == n.pins[0]);
        REQUIRE(terms[1].cells == std::vector<cell_t>{pin(9, 4), G.idx(1, 9, 4)});
        requireConsistent(st, r);
    }
    SECTION("not changed") {
        const RipupResult r = ripupEdgeLevel(st, {});
        REQUIRE(r.tasks.empty());
        REQUIRE(r.rippedVias == 0);
        REQUIRE(st.nets[0].route.wires == n.route.wires);
        REQUIRE(st.nets[0].route.vias == n.route.vias);
        requireConsistent(st, r);
    }
}

TEST_CASE("net that stays connected yields no task") {
    // a loop: y = 4 from x = 3 to 7 on layer 2, and around by y = 6
    Net n = straight(1, 9, 4);
    n.route.wires.insert(n.route.wires.end(),
                         {G.idx(1, 3, 4), 2, G.idx(1, 7, 4), 2, G.idx(2, 3, 6), 4});
    n.route.vias.insert(n.route.vias.end(),
                        {G.idx(1, 3, 4), G.idx(1, 7, 4), G.idx(1, 3, 6), G.idx(1, 7, 6)});
    State st = stateWith({n});
    st.snap.capacity[G.idx(2, 5, 4)] = 0.5f;
    const RipupResult r = ripupEdgeLevel(st, {});
    REQUIRE(r.tasks.empty());
    REQUIRE(r.rippedWireEdges == 4);
    REQUIRE(r.rippedVias == 0);
    REQUIRE(connected(G, st.nets[0]));
    REQUIRE(st.demand.wires[G.idx(2, 5, 4)] == 0);
    requireConsistent(st, r);
}

TEST_CASE("equal scores: the lowest net goes first") {
    const Net n = straight(1, 9, 4);
    State st = stateWith({n, n, n, n, n});
    st.snap.capacity[G.idx(2, 5, 4)] = 4;  // five uses, the target is 1.2
    const RipupResult r = ripupEdgeLevel(st, {});
    REQUIRE(netIds(r.tasks) == std::vector<int>{0, 1, 2, 3});
    REQUIRE(st.nets[4].route.wires == n.route.wires);
    requireConsistent(st, r);
}

TEST_CASE("a score that has fallen goes back into the queue") {
    // Three nets in one row, all of the same size, so that only the relief tells the
    // scores apart. Nets 0 and 2 share the edge at x = 2, nets 1 and 2 that at x = 8.
    State st = stateWith({straight(0, 8, 4), straight(3, 11, 4), straight(1, 9, 4)});
    const cell_t left = G.idx(2, 2, 4), right = G.idx(2, 8, 4);
    st.snap.capacity[left] = 0.5f;   // relief 2.91 for nets 0 and 2, 1.91 once net 0 is gone
    st.snap.capacity[right] = 3.4f;  // relief 2.48 for nets 1 and 2, 2.04 once net 0 is gone
    const SrScore score = srScore(st, 2, left, {});
    REQUIRE(score.total == srScore(st, 0, left, {}).total);
    REQUIRE(score.total > srScore(st, 1, right, {}).total);
    // So net 1 is next, then net 2. By its first score net 2 would be next, which would
    // relieve the right edge as well and spare net 1.
    const RipupResult r = ripupEdgeLevel(st, {});
    REQUIRE(netIds(r.tasks) == std::vector<int>{0, 1, 2});
    requireConsistent(st, r);
}

TEST_CASE("nets the pass does not touch keep their route as written") {
    // connected, in pieces and out of order, once away from the overflow and once on it but
    // spared; a noroute net on the overflowed edge
    Net away = straight(1, 9, 7);
    away.route.wires = {G.idx(2, 4, 7), 5, G.idx(2, 1, 7), 3};
    std::reverse(away.route.vias.begin(), away.route.vias.end());
    Net spared = straight(1, 9, 4);
    spared.route.wires = {G.idx(2, 4, 4), 5, G.idx(2, 1, 4), 3};
    const Net full = straight(1, 9, 4);
    Net fixed = straight(1, 9, 4);
    fixed.noroute = true;
    State st = stateWith({away, full, full, full, spared, fixed});
    st.snap.capacity[G.idx(2, 5, 4)] = 4.5f;  // five uses
    const SrParams half{0.5f};                // two may stay
    const RipupResult r = ripupEdgeLevel(st, half);
    REQUIRE(netIds(r.tasks) == std::vector<int>{1, 2, 3});
    for (const auto& [i, net] : {std::pair{0, &away}, {4, &spared}, {5, &fixed}}) {
        REQUIRE(st.nets[i].route.wires == net->route.wires);
        REQUIRE(st.nets[i].route.vias == net->route.vias);
    }
    requireConsistent(st, r);
}

TEST_CASE("equal scores within a net: the lowest edge goes first") {
    // Pin M in the middle of a straight net has access points on layers 2 and 3, joined by
    // eight vias. They press alike on the edges to its left and right and go with the first
    // branch, after which the other edge is below the target.
    Net n = straight(1, 9, 4);
    n.pins.push_back({G.idx(2, 5, 4), G.idx(3, 5, 4)});
    n.route.vias.insert(n.route.vias.end(), 8, G.idx(2, 5, 4));
    State st = stateWith({n});
    const cell_t left = G.idx(2, 4, 4), right = G.idx(2, 5, 4);
    st.snap.capacity[left] = st.snap.capacity[right] = 3.4f;  // demand 1 + 3, target 1.02
    REQUIRE(wireOverflow(st.snap, st.demand, right));
    REQUIRE(srScore(st, 0, left, {}).total > 0);
    REQUIRE(srScore(st, 0, left, {}).total == srScore(st, 0, right, {}).total);
    const RipupResult r = ripupEdgeLevel(st, {});
    REQUIRE(st.nets[0].route.wires == std::vector<int32_t>{right, 4});
    requireConsistent(st, r);
}

TEST_CASE("the 90th percentile is that of the start of the pass") {
    // Net 0 comes first, because of its own edge on layer 1. That relieves the edge `both`,
    // so that all scores there fall and are looked at again, and the edge `busy`,
    // which made the second highest utilisation in the box of net 1, the one the percentile
    // takes. Nets 1 and 2 share the edge `both`; whichever goes first spares the other. With
    // the percentile of the start net 2 is first, with that of the moment it would be net 1.
    const cell_t both = G.idx(2, 5, 4), busy = G.idx(2, 9, 4), own = G.idx(1, 11, 6);
    const auto times = [](Net& n, cell_t e, int count) {
        for (int i = 1; i < count; ++i) n.route.wires.insert(n.route.wires.end(), {e, 1});
    };
    Net bent = straight(2, 11, 4);
    bent.pins[1] = {pin(11, 9)};
    bent.route.wires.insert(bent.route.wires.end(), {G.idx(1, 11, 4), 5});
    bent.route.vias = {pin(2, 4), G.idx(1, 2, 4), G.idx(1, 11, 4), pin(11, 9)};
    times(bent, busy, 10);
    times(bent, both, 10);
    const Net line = straight(0, 11, 4);
    Net tree = straight(0, 8, 4);
    tree.pins.push_back({pin(4, 5)});
    tree.route.wires.insert(tree.route.wires.end(), {G.idx(1, 4, 4), 1});
    tree.route.vias.insert(tree.route.vias.end(), {G.idx(1, 4, 4), pin(4, 5)});
    times(tree, both, 5);
    State st = stateWith({bent, line, tree});
    st.snap.capacity[both] = 3.5f;  // sixteen uses; the target is 1.05
    st.snap.capacity[busy] = 11;    // eleven uses: full, without overflow
    st.snap.fixedUsage[own] = 200;
    REQUIRE_FALSE(wireOverflow(st.snap, st.demand, busy));
    REQUIRE(srScore(st, 0, own, {}).total > srScore(st, 1, both, {}).total);
    REQUIRE(srScore(st, 2, both, {}).total > srScore(st, 1, both, {}).total);

    State later = st;  // without net 0
    applyRoute(later.demand, later.nets[0].route, -1);
    REQUIRE(srScore(later, 1, both, {}).total > srScore(later, 2, both, {}).total);

    const RipupResult r = ripupEdgeLevel(st, {});
    REQUIRE(netIds(r.tasks) == std::vector<int>{0, 2});
    REQUIRE(st.nets[1].route.wires == line.route.wires);
    requireConsistent(st, r);
}

TEST_CASE("a kept piece without a pin becomes a terminal") {
    // a loop in the middle of a straight net, both of whose connections overflow
    Net n = straight(1, 9, 4);
    n.route.wires.insert(n.route.wires.end(),
                         {G.idx(1, 4, 4), 2, G.idx(1, 6, 4), 2, G.idx(2, 4, 6), 2});
    n.route.vias.insert(n.route.vias.end(),
                        {G.idx(1, 4, 4), G.idx(1, 6, 4), G.idx(1, 4, 6), G.idx(1, 6, 6)});
    State st = stateWith({n});
    st.snap.capacity[G.idx(2, 2, 4)] = st.snap.capacity[G.idx(2, 7, 4)] = 0.5f;
    const RipupResult r = ripupEdgeLevel(st, {});
    REQUIRE(r.rippedWireEdges == 3 + 3);
    const std::vector<Terminal>& terms = taskOf(r, 0).terms;
    REQUIRE(terms.size() == 3);
    REQUIRE(terms[0].cells.size() == 12);  // three cells on each side of the loop
    for (cell_t c : {pin(1, 4), pin(9, 4)}) REQUIRE_FALSE(holds(terms[0], c));
    requireConsistent(st, r);
}
