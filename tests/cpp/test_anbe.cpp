#include <catch2/catch.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>

#include "batch_helpers.h"
#include "stages/anbe.h"
#include "stages/percentile.h"
#include "stages/rudy.h"
#include "state_helpers.h"

using namespace sgr;

namespace {

enum Side { L, R, B, T };

// The S1 layout, capacity 4 on every edge, without nets and demand.
State emptyState() {
    State st = stateFromS1();
    st.nets.clear();
    st.demand = rebuildDemand(st);
    return st;
}

bool inside(const Box& box, int x, int y) {
    return box.lx <= x && x <= box.ux && box.ly <= y && y <= box.uy;
}

// One net with the box (3, 3) - (7, 6), centre (5, 4.5), whose route has a wire along each
// direction through the box. Its edges at the four ends overflow by 1 each before the
// rip-up; after it there is no demand but the expected one.
struct Case {
    State pre, post = emptyState();
    std::vector<RerouteTask> tasks = boxTasks({{3, 3, 7, 6}});

    Case() {
        const Grid& g = post.snap.grid;
        post.nets.resize(1);
        tasks[0].terms.resize(3);
        tasks[0].ovflBefore = 4;
        tasks[0].ovflAfter = 2;
        pre.demand = post.demand;
        pre.nets.resize(1);
        pre.nets[0].route.wires = {g.idx(2, 3, 4), 4, g.idx(1, 5, 3), 3};
        for (cell_t e : {left(), right(), bottom(), top()}) pre.demand.wires[e] = 5;
    }
    const Grid& grid() const { return post.snap.grid; }
    cell_t left() const { return grid().idx(2, 3, 4); }
    cell_t right() const { return grid().idx(2, 6, 4); }
    cell_t bottom() const { return grid().idx(1, 5, 3); }
    cell_t top() const { return grid().idx(1, 5, 5); }
    Severity severity(const AnbeParams& params = {}) const {
        return sideSeverity(pre, post, tasks, params).at(0);
    }
};

// Of the base case: the expected demand is 0.5 / 5 on vertical and 0.5 / 4 on horizontal
// layers, 0 beside the box. The net has no wire on layer 3, one of two vertical layers.
constexpr double CONGESTION = 0.125 / 4, ESCAPE = (1 - 0.1 / 4) / 2;

struct ParamFile {
    std::string path =
        (std::filesystem::temp_directory_path() / ("sgr_anbe_" + std::to_string(std::random_device{}())))
            .string();
    explicit ParamFile(const std::string& text) { std::ofstream(path) << text; }
    ~ParamFile() { std::filesystem::remove(path); }
};

}  // namespace

TEST_CASE("percentile takes the nearest rank") {
    std::vector<float> v;
    for (int i = 400; i >= 1; --i) v.push_back(i);
    REQUIRE(percentile(v, 0.90f) == 360);
    REQUIRE(percentile(v, 0.95f) == 380);
    REQUIRE(percentile(v, 0.99f) == 396);  // 0.99f * 400 > 396
    REQUIRE(percentile(v, 1.0f) == 400);
    v = {3, 1, 2};
    REQUIRE(percentile(v, 0.90f) == 3);
    REQUIRE(percentile(v, 0.34f) == 2);
    REQUIRE(percentile(v, 0.0001f) == 1);
}

TEST_CASE("directional RUDY spreads one crossing per direction") {
    const State st = emptyState();
    const Grid& g = st.snap.grid;
    const Box box{2, 2, 5, 4};
    const std::vector<float> d = expectedDemand(st, boxTasks({box}), {});
    REQUIRE(d.size() == static_cast<std::size_t>(g.cells()));
    for (int at : {2, 3}) {  // the cut between `at` and `at` + 1
        double up = 0, right = 0;
        for (int l = 1; l < g.L; ++l) {
            if (g.vertical(l))
                for (int x = 2; x <= 5; ++x) up += d[g.idx(l, x, at)];
            else
                for (int y = 2; y <= 4; ++y) right += d[g.idx(l, at, y)];
        }
        REQUIRE(up == Approx(1));
        REQUIRE(right == Approx(1));
    }
    for (cell_t e = 0; e < g.cells(); ++e) {
        int l, x, y;
        g.xyz(e, l, x, y);
        const int dx = g.vertical(l) ? 0 : 1;
        if (l == 0 || !inside(box, x, y) || !inside(box, x + dx, y + 1 - dx)) REQUIRE(d[e] == 0);
    }
}

TEST_CASE("expected demand equals the sum over the tasks") {
    const State st = stateFromS1();
    const Grid& g = st.snap.grid;
    const std::vector<RerouteTask> tasks = boxTasks(randomBoxes(60, 10, 6, 3));
    AnbeParams params;
    params.layerWeight = {9, 0.5f, 1, 0.25f, 2};
    const std::vector<float> d = expectedDemand(st, tasks, params);
    for (cell_t e = 0; e < g.cells(); ++e) {
        if (!g.validEdge(e)) {
            REQUIRE(d[e] == 0);
            continue;
        }
        int l, x, y;
        g.xyz(e, l, x, y);
        const int dx = g.vertical(l) ? 0 : 1;
        double sum = wireDemand(st.snap, st.demand, e);
        for (const RerouteTask& t : tasks)
            if (inside(t.box, x, y) && inside(t.box, x + dx, y + 1 - dx))
                sum += params.layerWeight[l] /
                       (g.vertical(l) ? t.box.ux - t.box.lx + 1 : t.box.uy - t.box.ly + 1);
        REQUIRE(d[e] == Approx(sum).margin(1e-6));
    }
    params.layerWeight.pop_back();
    REQUIRE_THROWS_WITH(expectedDemand(st, tasks, params), Catch::Contains("layerWeight"));
}

TEST_CASE("percentile thresholds map to 0/1/2/3 kappa") {
    std::vector<Severity> severity;
    for (int i = 1; i <= 100; ++i) severity.push_back({{float(i), 0, 0, 0}});
    const std::vector<Margins> margins = marginsOf(severity, {});
    REQUIRE(margins.size() == 100);
    for (int i = 1; i <= 100; ++i) {
        INFO("severity " << i);
        const int steps = (i > 60) + (i > 80) + (i > 96);
        REQUIRE(margins[i - 1] == Margins{8 * steps, 0, 0, 0});
    }
}

TEST_CASE("all-equal severities expand nothing") {
    for (float value : {0.0f, 0.7f})
        for (const Margins& m :
             marginsOf(std::vector<Severity>(50, {{value, value, value, value}}), {}))
            REQUIRE(m == Margins{0, 0, 0, 0});
    REQUIRE(marginsOf({}, {}).empty());
}

TEST_CASE("severity reacts to each factor in the right direction") {
    Case c;
    const Grid g = c.grid();
    const double base = CONGESTION / 2 * ESCAPE / 4;
    const Severity before = c.severity();
    for (float s : before.side) REQUIRE(s == Approx(base));

    SECTION("congestion beside one side") {
        for (int y = 3; y <= 6; ++y) c.post.demand.wires[g.idx(2, 8, y)] = 2;
        const Severity s = c.severity();
        REQUIRE(s.side[R] == Approx((CONGESTION + 0.5) / 2 * ESCAPE / 4));
        for (Side other : {L, B, T}) REQUIRE(s.side[other] == before.side[other]);
    }
    SECTION("each strip lies on its own side") {
        // layer 4, both edges that a strip two wide has at one place along the side
        const auto fill = [&](int x, int y) { c.post.demand.wires[g.idx(4, x, y)] = 40; };
        AnbeParams most;
        most.pctl = 1;
        const Side side = GENERATE(L, R, B, T);
        if (side == L) fill(1, 5);
        if (side == R) fill(8, 5);
        if (side == B) fill(5, 1);
        if (side == T) fill(5, 8);
        const Severity s = c.severity(most);
        for (Side i : {L, R, B, T}) REQUIRE((s.side[i] > 10 * before.side[i]) == (i == side));
        most.sideStrip = 1;  // no longer reaches it
        for (float value : c.severity(most).side) REQUIRE(value == Approx(base));
    }
    SECTION("overflow in the left half only") {
        c.pre.demand.wires[c.right()] = c.pre.demand.wires[c.bottom()] =
            c.pre.demand.wires[c.top()] = 4;
        const Severity s = c.severity();
        REQUIRE(s.side[L] == Approx(4 * base));
        for (Side other : {R, B, T}) REQUIRE(s.side[other] == 0);
    }
    SECTION("overflow in unequal parts, one edge used twice by the route") {
        c.pre.demand.wires[c.top()] = 9;
        auto& wires = c.pre.nets[0].route.wires;
        wires.insert(wires.end(), {c.top(), 1});
        const Severity s = c.severity();
        REQUIRE(s.side[T] == Approx(4 * base * 5 / 8));
        REQUIRE(s.side[B] == Approx(4 * base * 1 / 8));
    }
    SECTION("directions are relative to the shape of the box") {
        // the edge (6, 6) - (7, 6) is 1.5 off the centre both ways, but the box is wider
        const cell_t corner = g.idx(2, 6, 6);
        c.pre.demand.wires.assign(c.pre.demand.wires.size(), 0);
        c.pre.demand.wires[corner] = 5;
        c.pre.nets[0].route.wires = {g.idx(1, 5, 3), 3, corner, 1};
        REQUIRE(c.severity().side[T] == Approx(4 * base));
    }
    SECTION("no overflow on wires: all sides alike") {
        c.pre.demand.wires.assign(c.pre.demand.wires.size(), 0);
        for (float s : c.severity().side) REQUIRE(s == Approx(base));
    }
    SECTION("the net's own removal relieves the overflow") {
        c.tasks[0].ovflAfter = 0;
        for (float s : c.severity().side) {
            REQUIRE(s > 0);
            REQUIRE(s == Approx(base * 3 / 4e6));
        }
        c.tasks[0].ovflAfter = 1;  // 4 times less against the reference of 3
        for (float s : c.severity().side) REQUIRE(s == Approx(base * 3 / 4));
        c.tasks[0].ovflBefore = 0;
        for (float s : c.severity().side) REQUIRE(s == Approx(base));
    }
    SECTION("the net has wires on all layers of the other direction") {
        auto& wires = c.pre.nets[0].route.wires;
        wires.insert(wires.end(), {g.idx(3, 0, 0), 1});
        for (float s : c.severity().side) REQUIRE(s == 0);
    }
    SECTION("a layer that is nearly full is not usable") {
        c.pre.nets[0].route.wires = {g.idx(2, 3, 4), 4};  // layer 1 is a candidate, too
        c.pre.demand.wires.assign(c.pre.demand.wires.size(), 0);
        REQUIRE(c.severity().side[L] == Approx(2 * base));
        for (int x = 3; x <= 7; ++x)
            for (int y = 3; y <= 5; ++y) c.post.demand.wires[g.idx(3, x, y)] = 40;
        AnbeParams median;
        median.pctl = 0.5f;  // the filled layer has 15 of the 62 edges of the box
        REQUIRE(c.severity(median).side[L] == Approx(base));
    }
    SECTION("topology") {
        c.tasks[0].terms.resize(2);
        REQUIRE(c.severity().side[L] == Approx(base * 0.5));
    }
    SECTION("edges without capacity do not count") {
        for (int y = 3; y <= 6; ++y) {
            c.post.demand.wires[g.idx(2, 8, y)] = 2;
            c.post.snap.capacity[g.idx(2, 8, y)] = 0;
        }
        REQUIRE(c.severity().side[R] == Approx(base));
    }
}

TEST_CASE("a straight net escapes through the edges that touch its line") {
    // box (3, 4) - (7, 4): no edge of a vertical layer has both of its ends in it
    Case c;
    const Grid g = c.grid();
    c.tasks[0].box = {3, 4, 7, 4};
    c.tasks[0].terms.resize(2);
    c.pre.nets[0].route.wires = {g.idx(2, 3, 4), 4};
    // expected 0.5 on layers 2 and 4; layers 1 and 3 are free
    for (Side s : {L, R}) REQUIRE(c.severity().side[s] == Approx(0.2 * 0.125 / 2 / 2));
    for (Side s : {B, T}) REQUIRE(c.severity().side[s] == 0);
    for (int l : {1, 3})
        for (int x = 3; x <= 7; ++x)
            for (int y : {3, 4}) c.post.demand.wires[g.idx(l, x, y)] = 4;
    for (float s : c.severity().side) REQUIRE(s == 0);
}

TEST_CASE("ebox is clamped and contains box") {
    State post = emptyState();
    const Grid& g = post.snap.grid;
    State pre;
    pre.demand = post.demand;
    std::vector<RerouteTask> tasks =
        boxTasks({{0, 0, 3, 3}, {8, 6, 11, 9}, {4, 3, 7, 6}, {0, 5, 2, 9}, {5, 0, 11, 2}});
    pre.nets.resize(tasks.size());
    post.nets.resize(tasks.size());
    for (RerouteTask& t : tasks) t.terms.resize(3);
    for (int l = 1; l < g.L; ++l)  // more congested to the right
        for (int x = 0; x < g.X; ++x)
            for (int y = 0; y < g.Y; ++y)
                if (g.validEdge(g.idx(l, x, y))) post.demand.wires[g.idx(l, x, y)] = x / 4;
    AnbeParams params;
    params.kappa = GENERATE(1, 8, 1000);
    params.theta[0] = 0.2f;
    params.theta[1] = 0.4f;
    params.theta[2] = 0.7f;
    const std::vector<Margins> margins = marginsOf(sideSeverity(pre, post, tasks, params), params);
    applyAnbe(tasks, pre, post, params);
    int moved = 0;
    for (std::size_t i = 0; i < tasks.size(); ++i) {
        const Box &b = tasks[i].box, &e = tasks[i].ebox;
        const Margins& m = margins[i];
        REQUIRE(sameBox(e, {std::max(b.lx - m[L], 0), std::max(b.ly - m[B], 0),
                            std::min(b.ux + m[R], g.X - 1), std::min(b.uy + m[T], g.Y - 1)}));
        REQUIRE((inside(e, b.lx, b.ly) && inside(e, b.ux, b.uy)));
        moved += !sameBox(e, b);
    }
    REQUIRE(moved > 1);
}

TEST_CASE("the state before the rip-up is kept as demand and routes") {
    State st = stateFromS1();
    const State pre = demandAndRoutes(st), whole = st;
    std::vector<RerouteTask> a = ripupNetLevel(st).tasks, b = a;
    REQUIRE(pre.demand.wires == whole.demand.wires);
    REQUIRE(pre.snap.capacity.empty());
    AnbeParams params;
    params.theta[0] = 0.5f;
    applyAnbe(a, pre, st, params);
    applyAnbe(b, whole, st, params);
    int moved = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        REQUIRE(sameBox(a[i].ebox, b[i].ebox));
        moved += !sameBox(a[i].ebox, a[i].box);
    }
    REQUIRE(moved > 0);
}

TEST_CASE("ANBE parameters are read from a file") {
    const ParamFile file(
        "# tuned\nfTopo = 0.1,0.2, 0.3\n\ntheta=0.8,0.9,1  # percentiles\nkappa=4\n"
        "sideStrip=3\npctl=0.75\nrhoStar=2.5\nlayerWeight=0,1,2\nusableMin=0\n");
    const AnbeParams p = loadAnbeParams(file.path);
    REQUIRE(std::vector<float>(p.fTopo, p.fTopo + 3) == std::vector<float>{0.1f, 0.2f, 0.3f});
    REQUIRE(std::vector<float>(p.theta, p.theta + 3) == std::vector<float>{0.8f, 0.9f, 1.0f});
    REQUIRE(p.kappa == 4);
    REQUIRE(p.sideStrip == 3);
    REQUIRE(p.pctl == 0.75f);
    REQUIRE(p.rhoStar == 2.5f);
    REQUIRE(p.layerWeight == std::vector<float>{0, 1, 2});
    REQUIRE(p.usableMin == 0);

    const AnbeParams rest = loadAnbeParams(ParamFile("kappa=2").path);
    REQUIRE(rest.kappa == 2);
    REQUIRE(rest.pctl == 0.9f);
    REQUIRE(rest.layerWeight.empty());
}

TEST_CASE("bad ANBE parameters are errors that name the file and the key") {
    for (const auto& [text, key] : std::vector<std::pair<std::string, std::string>>{
             {"kapa=8", "kapa"},          {"kappa=8.5", "kappa"},     {"kappa=", "kappa"},
             {"kappa=-1", "kappa"},       {"pctl=high", "pctl"},      {"pctl=0", "pctl"},
             {"pctl=1.01", "pctl"},       {"theta=0.9,0.95", "theta"}, {"theta=0.9,0.95,2", "theta"},
             {"fTopo=1,1,1,1", "fTopo"},  {"rhoStar=0", "rhoStar"},   {"rhoStar=nan", "rhoStar"},
             {"layerWeight=1,,1", "layerWeight"}, {"sideStrip", "sideStrip"}, {"usableMin=inf", "usableMin"}}) {
        INFO(text);
        const ParamFile file(text);
        REQUIRE_THROWS_WITH(loadAnbeParams(file.path),
                            Catch::Contains(file.path) && Catch::Contains(key));
    }
    REQUIRE_THROWS_WITH(loadAnbeParams("/none/anbe.kv"), Catch::Contains("/none/anbe.kv"));
}
