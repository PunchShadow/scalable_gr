// The checker must find what it claims to find: correct results pass, and each kind of
// damage to them is reported with its place.

#include <catch2/catch.hpp>
#include <cstdint>
#include <string>
#include <vector>

#include "ref/batch_check.h"
#include "ref/cpu_maze.h"
#include "synth.h"

using namespace sgr;

namespace {

// Two unfinished nets and a finished one between them, on S1's grid.
struct Case {
    Grid g = makeS1().grid;
    std::vector<int32_t> cost, viaCost;
    std::vector<RerouteTask> tasks;
    std::vector<char> finished{0, 1, 0};
    std::vector<int32_t> before, dist, prev;

    explicit Case(bool exclusive = false) : cost(g.cells(), 100), viaCost(g.cells(), 400) {
        const auto task = [&](int net, Box box) {
            RerouteTask t{};
            t.net = net;
            t.box = t.ebox = box;
            t.terms = {{{g.idx(0, box.lx, box.ly)}}, {{g.idx(0, box.ux, box.uy)}}};
            tasks.push_back(t);
        };
        if (exclusive) {
            task(70, {0, 0, g.X - 1, g.Y - 1});
            tasks[0].exclusive = true;
            finished = {0};
        } else {
            task(70, {0, 0, 3, 5});
            task(80, {4, 0, 6, 5});
            task(90, {7, 0, 11, 5});
        }
        before.assign(g.cells(), INF_DIST);
        for (const RerouteTask& t : tasks) before[t.terms[0].cells[0]] = 0;
        std::vector<int64_t> prefix(g.cells(), 0);
        ref::buildPrefix(g, cost.data(), prefix.data());
        dist = before;
        for (cell_t c = 0; c < g.cells(); ++c) prev.push_back(c);
        for (std::size_t i = 0; i < tasks.size(); ++i) {
            if (finished[i])
                dist[tasks[i].terms[0].cells[0]] = INF_DIST;
            else
                ref::runSchedule(g, prefix.data(), viaCost.data(), tasks[i].ebox,
                                 exclusive ? 20 : 5, dist.data(), prev.data());
        }
    }

    std::string mismatch(int rounds = 5) const {
        const ref::BatchCheck check(g, cost, viaCost, tasks, rounds, 64);
        return check.mismatch(finished, before, dist, prev).value_or("");
    }
};

}  // namespace

TEST_CASE("the batch check accepts the reference's own result") {
    REQUIRE(Case().mismatch() == "");
    // exclusive: the configured number of rounds does not matter
    REQUIRE(Case(true).mismatch(1) == "");
    REQUIRE(Case().mismatch(0) != "");
}

TEST_CASE("the batch check finds a wrong dist in the ebox of a net") {
    Case c;
    const cell_t cell = c.g.idx(3, 9, 4);
    const std::string right = std::to_string(c.dist[cell]);
    c.dist[cell] -= 1;
    REQUIRE(c.mismatch() == "net 90, cell (3, 9, 4): dist is " + std::to_string(c.dist[cell]) +
                                ", expected " + right);
}

TEST_CASE("the batch check finds sources that leak between nets") {
    // net 90 routed as if a cell of its box were in the routed set of another net
    Case c;
    Case leaky;
    leaky.before[leaky.g.idx(2, 7, 3)] = 0;
    std::vector<int64_t> prefix(c.g.cells(), 0);
    ref::buildPrefix(c.g, c.cost.data(), prefix.data());
    c.dist = leaky.before;
    for (int i : {0, 2})
        ref::runSchedule(c.g, prefix.data(), c.viaCost.data(), c.tasks[i].ebox, 5, c.dist.data(),
                         c.prev.data());
    c.dist[c.tasks[1].terms[0].cells[0]] = INF_DIST;
    REQUIRE(c.mismatch().rfind("net 90, cell (", 0) == 0);

    Case none;
    none.before[none.tasks[2].terms[0].cells[0]] = INF_DIST;
    REQUIRE(none.mismatch() == "net 90 has no source");
}

TEST_CASE("the batch check finds finite cells of finished nets and of no net") {
    Case c;
    c.dist[c.g.idx(1, 5, 2)] = 700;
    REQUIRE(c.mismatch() == "net 80, cell (1, 5, 2): dist is 700, expected 1000000000");
    Case d;
    d.dist[d.g.idx(4, 2, 8)] = 0;
    REQUIRE(d.mismatch() == "no net, cell (4, 2, 8): dist is 0, expected 1000000000");
    Case outside;  // of the layout, but in the storage
    outside.dist[outside.g.idx(2, 20, 1)] = 5;
    REQUIRE(outside.mismatch() == "no net, cell (2, 20, 1): dist is 5, expected 1000000000");
}

TEST_CASE("the batch check finds prev across owners") {
    Case c;
    const cell_t cell = c.g.idx(2, 3, 1);
    c.prev[cell] = c.g.idx(2, 4, 1);
    REQUIRE(c.mismatch() == "net 70, cell (2, 3, 1): prev is cell " +
                                std::to_string(c.prev[cell]) + " of net 80");
    c.prev[cell] = -1;
    REQUIRE(c.mismatch() == "net 70, cell (2, 3, 1): prev is cell -1 of no net");
    c.prev[cell] = cell;
    const cell_t unowned = c.g.idx(2, 3, 8);
    c.prev[unowned] = c.g.idx(2, 4, 8);
    REQUIRE(c.mismatch().rfind("no net, cell (2, 3, 8): prev is cell", 0) == 0);
}
