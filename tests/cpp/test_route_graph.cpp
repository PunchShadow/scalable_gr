#include <catch2/catch.hpp>

#include <vector>

#include "state_helpers.h"

using namespace sgr;

TEST_CASE("route graph, components, multiplicity") {
    State st = stateFromS1();
    const Grid& g = st.snap.grid;
    RouteGraph rg = RouteGraph::build(g, st.nets[2]);
    REQUIRE(rg.edges.size() == 16);  // 10 wire edges + 6 vias
    std::vector<char> alive(rg.edges.size(), 1);
    REQUIRE(components(rg, alive).count == 1);
    alive[edgeIndex(rg, g.idx(2, 3, 1))] = 0;  // cut (3,1)-(4,1)
    Components c = components(rg, alive);
    REQUIRE(c.count == 2);
    REQUIRE(c.compOfPin[0] != c.compOfPin[1]);
    REQUIRE(c.compOfPin[1] == c.compOfPin[2]);
    REQUIRE(connected(g, st.nets[4]));  // two pins in one cell
    REQUIRE_FALSE(connected(g, st.nets[5]));
    Net dup = st.nets[3];
    dup.route.wires.insert(dup.route.wires.end(), st.nets[3].route.wires.begin(),
                           st.nets[3].route.wires.end());
    RouteGraph d = RouteGraph::build(g, dup);
    REQUIRE(d.edges[edgeIndex(d, g.idx(2, 5, 8))].mult == 2);
    Demand dm{std::vector<int32_t>(g.cells()), std::vector<int32_t>(g.cells())};
    applyRoute(dm, d.toRoute(std::vector<char>(d.edges.size(), 1)), +1);
    REQUIRE(dm.wires[g.idx(2, 5, 8)] == 2);  // re-encoding keeps the multiplicity
}

TEST_CASE("route graph nodes and adjacency") {
    State st = stateFromS1();
    const Grid& g = st.snap.grid;
    const RouteGraph rg = RouteGraph::build(g, st.nets[0]);
    REQUIRE(rg.cells.size() == 14);  // 10 cells on layer 2, two below each end
    REQUIRE(rg.edges.size() == 13);
    REQUIRE(rg.adj.size() == rg.cells.size());
    REQUIRE(rg.pinOfNode.size() == rg.cells.size());
    int pinNodes = 0;
    for (std::size_t n = 0; n < rg.cells.size(); ++n) {
        if (rg.pinOfNode[n] >= 0) ++pinNodes;
        for (int e : rg.adj[n])
            REQUIRE((rg.edges[e].u == static_cast<int>(n) || rg.edges[e].v == static_cast<int>(n)));
    }
    REQUIRE(pinNodes == 2);
    for (const RouteGraph::Edge& e : rg.edges) {
        REQUIRE(rg.cells[e.u] == e.key);
        REQUIRE(rg.cells[e.v] == (e.via ? g.up(e.key) : e.key + 1));
        REQUIRE(e.mult == 1);
    }
}

TEST_CASE("toRoute emits maximal segments in ascending order") {
    const Grid g{3, 12, 10, 32, 0};
    Net net{};
    const cell_t a = g.idx(2, 1, 4), via = g.idx(1, 3, 4);
    // edges 0..3 of the row once, edges 1..2 twice more, written in scrambled pieces
    net.route.wires = {a + 2, 2, a + 1, 2, a, 2, a + 1, 2};
    net.route.vias = {via, g.idx(0, 3, 4), via};
    const RouteGraph rg = RouteGraph::build(g, net);
    const NetRoute all = rg.toRoute(std::vector<char>(rg.edges.size(), 1));
    // multiplicities of the four edges: 1, 3, 3, 1
    REQUIRE(all.wires == std::vector<int32_t>{a, 4, a + 1, 2, a + 1, 2});
    REQUIRE(all.vias == std::vector<int32_t>{g.idx(0, 3, 4), via, via});

    std::vector<char> alive(rg.edges.size(), 1);
    alive[edgeIndex(rg, a + 2)] = 0;  // splits the run; every copy of the edge goes
    const NetRoute cut = rg.toRoute(alive);
    REQUIRE(cut.wires == std::vector<int32_t>{a, 2, a + 1, 1, a + 1, 1, a + 3, 1});
}

TEST_CASE("access points of one pin are connected, also when pins share a cell") {
    const Grid g{3, 12, 10, 32, 0};
    Net net{};
    const cell_t a = g.idx(0, 1, 1), b = g.idx(0, 5, 5), c = g.idx(0, 8, 8);
    net.pins = {{a, b}, {a}, {b}};
    REQUIRE(connected(g, net));  // through the two access points of pin 0
    net.pins = {{a}, {b}};
    REQUIRE_FALSE(connected(g, net));
    // pins 1 and 2 meet in cell b, which pin 2 shares with pin 1
    net.pins = {{a}, {b, c}, {b}};
    net.route.wires = {};
    const RouteGraph rg = RouteGraph::build(g, net);
    const Components comp = components(rg, {});
    REQUIRE(comp.count == 2);
    REQUIRE(comp.compOfPin[1] == comp.compOfPin[2]);
    REQUIRE(comp.compOfPin[0] != comp.compOfPin[1]);
}
