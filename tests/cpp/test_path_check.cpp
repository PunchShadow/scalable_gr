// The comparison of the paths of a batch with the cheapest ones.

#include <catch2/catch.hpp>
#include <optional>
#include <stdexcept>
#include <vector>

#include "ref/cpu_maze.h"
#include "ref/path_check.h"
#include "synth.h"

using namespace sgr;

namespace {

constexpr int32_t VIA = 400, WIRE = 100;

struct Case {
    Grid g = makeS1().grid;
    std::vector<int32_t> cost, viaCost;
    std::vector<RerouteTask> tasks;

    Case() : cost(g.cells(), GGR_INF_COST), viaCost(g.cells(), VIA) {
        for (cell_t c = 0; c < g.cells(); ++c)
            if (g.validEdge(c)) cost[c] = WIRE;
    }
    void task(int net, Box box, std::vector<cell_t> pins, bool exclusive = false) {
        RerouteTask t{};
        t.net = net;
        t.box = t.ebox = box;
        t.exclusive = exclusive;
        for (cell_t pin : pins) t.terms.push_back({{pin}});
        tasks.push_back(t);
    }
    ref::PathCheck check(std::optional<int> rounds) const {
        return ref::checkPaths(g, cost, viaCost, tasks, rounds, 64);
    }
};

// As in test_cpu_maze.cpp: the cheapest path from (0, 5) to (11, 5) has five pieces.
Case serpentine(bool exclusive = false) {
    Case c;
    for (int l : {2, 4}) {
        for (int y = 0; y <= 7; ++y) c.cost[c.g.idx(l, 3, y)] = 5000;
        for (int y = 2; y <= 9; ++y) c.cost[c.g.idx(l, 7, y)] = 5000;
    }
    c.task(7, {0, 0, c.g.X - 1, c.g.Y - 1}, {c.g.idx(0, 0, 5), c.g.idx(0, 11, 5)}, exclusive);
    return c;
}

}  // namespace

TEST_CASE("the path check finds a path that more rounds make cheaper") {
    const Case c = serpentine();
    const int64_t least = 6 * VIA + 25 * WIRE, found = 4 * VIA + 16 * WIRE + 5000;
    for (int rounds : {3, 4}) {
        const ref::PathCheck check = c.check(rounds);
        REQUIRE((check.attached == 1 && check.aboveLeast == 1 && check.stalled == 0));
        REQUIRE(check.least == least);
        REQUIRE(check.cost > least);
        REQUIRE(check.worst == Approx(static_cast<double>(check.cost) / least));
        REQUIRE(check.mostRounds == 0);
        if (rounds == 3) REQUIRE(check.cost == found);
    }
    for (std::optional<int> rounds : {std::optional<int>(5), std::optional<int>()}) {
        const ref::PathCheck check = c.check(rounds);
        REQUIRE((check.attached == 1 && check.aboveLeast == 0));
        REQUIRE((check.cost == least && check.least == least));
        REQUIRE(check.worst == 1);
        REQUIRE(check.paths.size() == 1);
        REQUIRE(check.paths[0].size() == 1);
        REQUIRE(check.paths[0][0].front() == c.g.idx(0, 11, 5));
        REQUIRE(check.paths[0][0].back() == c.g.idx(0, 0, 5));
        REQUIRE((check.mostRounds >= 5) == !rounds);
    }
    // an exclusive task takes the rounds it needs whatever the number
    REQUIRE(serpentine(true).check(3).aboveLeast == 0);
    REQUIRE(serpentine(true).check(3).mostRounds >= 5);
}

TEST_CASE("the path check follows every net to its last terminal") {
    Case c;
    const Grid& g = c.g;
    // three pins in a row: the second attachment starts from the path of the first
    c.task(1, {0, 0, 5, 3}, {g.idx(0, 0, 1), g.idx(0, 5, 1), g.idx(0, 3, 3)});
    // an L, which one round does not reach
    c.task(2, {6, 0, 11, 9}, {g.idx(0, 6, 0), g.idx(0, 11, 9)});
    const ref::PathCheck one = c.check(1);
    REQUIRE((one.stalled == 1 && one.missed == 1));
    // of net 1: (5, 1) along the row on layer 2, then (3, 3) from that wire at (3, 1), one
    // layer down, two edges and down to the pin
    REQUIRE(one.attached == 2);
    REQUIRE(one.aboveLeast == 0);
    REQUIRE(one.least == (4 * VIA + 5 * WIRE) + (2 * VIA + 2 * WIRE));
    REQUIRE(one.cost == one.least);
    REQUIRE(one.paths.size() == 2);
    REQUIRE(one.paths[0].size() == 2);
    REQUIRE(one.paths[1] == std::vector<std::vector<cell_t>>{{}});

    const ref::PathCheck two = c.check(2);
    REQUIRE((two.stalled == 0 && two.missed == 0 && two.attached == 3 && two.aboveLeast == 0));
    REQUIRE(two.paths[1].size() == 1);
}

TEST_CASE("the path check does not count what no path reaches") {
    Case c;
    const Grid& g = c.g;
    c.task(1, {0, 0, 5, 0}, {g.idx(0, 0, 0), g.idx(0, 5, 0)});
    for (int l = 0; l < g.L; ++l) c.viaCost[g.idx(l, 5, 0)] = INF_DIST;  // the pin is cut off
    const ref::PathCheck check = c.check(std::nullopt);
    REQUIRE((check.stalled == 1 && check.missed == 0 && check.attached == 0));
}

TEST_CASE("the path check rejects boxes that the tasks cannot share") {
    const auto fails = [](const Case& c, const char* message) {
        REQUIRE_THROWS_WITH(c.check(3), Catch::Contains(message));
    };
    Case overlap;
    overlap.task(1, {0, 0, 5, 3}, {overlap.g.idx(0, 0, 0), overlap.g.idx(0, 5, 3)});
    overlap.task(2, {5, 3, 8, 8}, {overlap.g.idx(0, 5, 3), overlap.g.idx(0, 8, 8)});
    fails(overlap, "net 2 shares its ebox");
    Case outside;
    outside.task(3, {0, 0, outside.g.X, 3}, {outside.g.idx(0, 0, 0), outside.g.idx(0, 5, 3)});
    fails(outside, "net 3 has an ebox outside the layout");
    Case pin;
    pin.task(4, {0, 0, 5, 3}, {pin.g.idx(0, 0, 0), pin.g.idx(0, 6, 3)});
    fails(pin, "net 4 has a terminal outside its ebox");
    Case none;
    none.task(5, {0, 0, 5, 3}, {});
    fails(none, "net 5 has no terminal");
}
