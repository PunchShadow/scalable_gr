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

// The S1 layout, capacity 4 on every edge, without nets and demand. With m1dir = 1 layers 1
// and 3 are the horizontal ones.
State emptyState(int m1dir = 0) {
    State st = stateFromS1();
    st.nets.clear();
    st.demand = rebuildDemand(st);
    st.snap.grid.m1dir = m1dir;
    for (cell_t e = 0; e < st.snap.grid.cells(); ++e)
        st.snap.capacity[e] = st.snap.grid.validEdge(e) ? 4 : 0;
    return st;
}

bool inside(const Box& box, int x, int y) {
    return box.lx <= x && x <= box.ux && box.ly <= y && y <= box.uy;
}

// The overflow that the rip-up stage finds on the net's route before it starts.
float overflowBefore(const State& pre, const State& post, int net) {
    State whole = post;
    whole.demand = pre.demand;
    return wireExcess(whole, pre.nets[net].route);
}

// One net with the box (3, 3) - (7, 6), centre (5, 4.5), whose route has a wire along each
// direction through the box, on the lower layer h or v of it. Its edges at the four ends
// overflow by 10 each before the rip-up, 9 of them without the net; after it there is no
// demand but the expected one.
struct Case {
    int h, v;
    State pre, post;
    std::vector<RerouteTask> tasks = boxTasks({{3, 3, 7, 6}});

    explicit Case(int m1dir = 0) : h(m1dir ? 1 : 2), v(m1dir ? 2 : 1), post(emptyState(m1dir)) {
        const Grid& g = post.snap.grid;
        post.nets.resize(1);
        tasks[0].terms.resize(3);
        pre.demand = post.demand;
        pre.nets.resize(1);
        pre.nets[0].route.wires = {g.idx(h, 3, 4), 4, g.idx(v, 5, 3), 3};
        for (cell_t e : {left(), right(), bottom(), top()}) pre.demand.wires[e] = 14;
    }
    const Grid& grid() const { return post.snap.grid; }
    cell_t left() const { return grid().idx(h, 3, 4); }
    cell_t right() const { return grid().idx(h, 6, 4); }
    cell_t bottom() const { return grid().idx(v, 5, 3); }
    cell_t top() const { return grid().idx(v, 5, 5); }
    Severity severity(const AnbeParams& params = {}) {
        tasks[0].ovflBefore = overflowBefore(pre, post, 0);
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
    State st = emptyState(GENERATE(0, 1));
    const Grid& g = st.snap.grid;
    std::mt19937 rng(5);
    for (cell_t e = 0; e < g.cells(); ++e)
        if (g.validEdge(e)) {
            st.demand.wires[e] = static_cast<int>(rng() % 4);
            st.demand.vias[e] = e < (g.L - 1) * g.N * g.N ? static_cast<int>(rng() % 3) : 0;
        }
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
    SECTION("overflow in the left half only") {
        c.pre.demand.wires[c.right()] = c.pre.demand.wires[c.bottom()] =
            c.pre.demand.wires[c.top()] = 4;
        const Severity s = c.severity();
        REQUIRE(s.side[L] == Approx(4 * base));
        for (Side other : {R, B, T}) REQUIRE(s.side[other] == 0);
    }
    SECTION("overflow in unequal parts, one edge used twice by the route") {
        c.pre.demand.wires[c.top()] = 24;
        auto& wires = c.pre.nets[0].route.wires;
        wires.insert(wires.end(), {c.top(), 1});
        const Severity s = c.severity();
        REQUIRE(s.side[T] == Approx(4 * base * 2 / 5));
        REQUIRE(s.side[B] == Approx(4 * base * 1 / 5));
    }
    SECTION("directions are relative to the shape of the box") {
        // the edge (6, 6) - (7, 6) is 1.5 off the centre both ways, but the box is wider
        const cell_t corner = g.idx(2, 6, 6);
        c.pre.demand.wires.assign(c.pre.demand.wires.size(), 0);
        c.pre.demand.wires[corner] = 14;
        c.pre.nets[0].route.wires = {g.idx(1, 5, 3), 3, corner, 1};
        REQUIRE(c.severity().side[T] == Approx(4 * base));
    }
    SECTION("no overflow on wires: no side needs room") {
        c.pre.demand.wires.assign(c.pre.demand.wires.size(), 0);
        for (float s : c.severity().side) REQUIRE(s == 0);
    }
    SECTION("the net has wires on all layers of the other direction") {
        auto& wires = c.pre.nets[0].route.wires;
        wires.insert(wires.end(), {g.idx(3, 0, 0), 1});
        for (float s : c.severity().side) REQUIRE(s == 0);
    }
    SECTION("a layer that is nearly full is not usable") {
        c.pre.nets[0].route.wires = {g.idx(2, 3, 4), 4};  // layer 1 is a candidate, too
        // half of the overflow is on the left
        REQUIRE(c.severity().side[L] == Approx(2 * 2 * base));
        for (int x = 3; x <= 7; ++x)
            for (int y = 3; y <= 5; ++y) c.post.demand.wires[g.idx(3, x, y)] = 40;
        AnbeParams median;
        median.pctl = 0.5f;  // the filled layer has 15 of the 62 edges of the box
        REQUIRE(c.severity(median).side[L] == Approx(2 * base));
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

TEST_CASE("each strip lies on its own side") {
    Case c(GENERATE(0, 1));
    const Grid g = c.grid();
    const double base = CONGESTION / 2 * ESCAPE / 4;
    const Severity before = c.severity();
    // on the upper horizontal layer, the edge that a strip two wide has at one place
    const auto fill = [&](int x, int y) { c.post.demand.wires[g.idx(c.h + 2, x, y)] = 40; };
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

TEST_CASE("severity falls with the overflow that the net causes itself") {
    Case c;
    const double base = CONGESTION / 2 * ESCAPE / 4;
    NetRoute& route = c.pre.nets[0].route;
    std::vector<int32_t>& wires = c.pre.demand.wires;
    // only the edge on the left overflows; all severity is on that side
    for (cell_t e : {c.right(), c.bottom(), c.top()}) wires[e] = 4;

    SECTION("its removal clears the overflow") {
        wires[c.left()] = 5;
        for (float s : c.severity().side) REQUIRE(s == 0);
    }
    SECTION("others cause nearly all of a large overflow") {
        wires[c.left()] = 1004;  // 1000 with the net, 999 without
        REQUIRE(c.severity().side[L] == Approx(4 * base));
    }
    SECTION("between them: every copy of a wire counts") {
        route.wires.insert(route.wires.end(), {c.left(), 1, c.left(), 1});
        wires[c.left()] = 14;  // 10 with the net, 7 without: ratio below 3
        REQUIRE(c.severity().side[L] == Approx(4 * base));
        for (int i = 0; i < 5; ++i) route.wires.insert(route.wires.end(), {c.left(), 1});
        REQUIRE(c.severity().side[L] == Approx(4 * base * 3 / 5));  // 10 and 2
        AnbeParams params;
        params.rhoStar = 1;
        REQUIRE(c.severity(params).side[L] == Approx(4 * base / 5));
    }
    SECTION("the net's vias go as well") {
        wires[c.left()] = 5;  // eight vias at one end press by 3 more
        route.vias.assign(8, c.left());
        c.pre.demand.vias[c.left()] = 8;
        REQUIRE(c.severity().side[L] == 0);
        c.pre.demand.vias[c.left()] = 16;  // eight of other nets stay
        REQUIRE(c.severity().side[L] > 0);
    }
    SECTION("the overflow after the rip-up of all nets is not used") {
        c.tasks[0].ovflAfter = 0;
        const Severity s = c.severity();
        c.tasks[0].ovflAfter = 1000;
        REQUIRE(c.severity().side[L] == s.side[L]);
    }
}

TEST_CASE("the relief of each net is measured with all other nets in place") {
    Case c;
    c.pre.nets[0].route.wires = {c.left(), 1, c.left(), 1, c.left(), 1, c.left(), 1};
    c.pre.nets.push_back(c.pre.nets[0]);
    c.pre.demand.wires.assign(c.pre.demand.wires.size(), 0);
    c.pre.demand.wires[c.left()] = 10;  // 6 too many; 2 without either net, 0 without both
    c.tasks.push_back(c.tasks[0]);
    c.tasks[1].net = 1;
    for (RerouteTask& t : c.tasks) t.ovflBefore = overflowBefore(c.pre, c.post, t.net);
    AnbeParams params;
    params.rhoStar = 1.5f;
    const std::vector<double> factors = reliefFactors(c.pre, c.post.snap, c.tasks, params);
    REQUIRE(factors == std::vector<double>{0.5, 0.5});
}

TEST_CASE("a net without wire overflow never outranks one with heavy overflow") {
    // equal nets with equal boxes; both see the same congestion
    Case c;
    c.tasks.push_back(c.tasks[0]);
    c.tasks[1].net = 1;
    c.pre.nets.push_back(c.pre.nets[0]);
    c.post.nets.resize(2);
    // net 0 runs beside the overflow
    c.pre.nets[0].route.wires = {c.grid().idx(2, 3, 5), 4, c.grid().idx(1, 4, 3), 3};
    for (cell_t e : {c.left(), c.right(), c.bottom(), c.top()}) c.pre.demand.wires[e] = 104;
    for (RerouteTask& t : c.tasks) t.ovflBefore = overflowBefore(c.pre, c.post, t.net);
    REQUIRE(c.tasks[0].ovflBefore == 0);
    REQUIRE(c.tasks[1].ovflBefore == 400);
    const std::vector<Severity> s = sideSeverity(c.pre, c.post, c.tasks, {});
    for (float none : s[0].side) REQUIRE(none == 0);
    for (float heavy : s[1].side) REQUIRE(heavy > 0);
    AnbeParams params;
    params.theta[0] = params.theta[1] = params.theta[2] = 0.5f;
    const std::vector<Margins> margins = marginsOf(s, params);
    REQUIRE(margins[0] == Margins{0, 0, 0, 0});
    REQUIRE(margins[1] == Margins{24, 24, 24, 24});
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
    for (RerouteTask& t : tasks) {  // a ring along the border of the box, overflowed everywhere
        const Box& b = t.box;
        const int w = b.ux - b.lx, h = b.uy - b.ly;
        NetRoute& route = pre.nets[t.net].route;
        route.wires = {g.idx(2, b.lx, b.ly), w, g.idx(2, b.lx, b.uy), w,
                       g.idx(1, b.lx, b.ly), h, g.idx(1, b.ux, b.ly), h};
        for (cell_t e : wireEdges(route)) pre.demand.wires[e] = 14;
        t.terms.resize(3);
    }
    for (RerouteTask& t : tasks) t.ovflBefore = overflowBefore(pre, post, t.net);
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
    for (int x = 0; x < 11; ++x)  // so that no net alone causes the overflow
        st.snap.capacity[st.snap.grid.idx(2, x, 1)] = 1;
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
    REQUIRE(loadAnbeParams(ParamFile("kappa=1024").path).kappa == 1024);
    REQUIRE(rest.pctl == 0.9f);
    REQUIRE(rest.layerWeight.empty());
}

TEST_CASE("bad ANBE parameters are errors that name the file and the key") {
    for (const auto& [text, key] : std::vector<std::pair<std::string, std::string>>{
             {"kapa=8", "kapa"},         {"kappa=8.5", "kappa"},
             {"kappa=", "kappa"},        {"kappa=-1", "kappa"},
             {"kappa=1025", "kappa"},    {"pctl=high", "pctl"},
             {"pctl=0", "pctl"},         {"pctl=1.01", "pctl"},
             {"theta=0.9,0.95", "theta"}, {"theta=0.9,0.95,2", "theta"},
             {"fTopo=1,1,1,1", "fTopo"}, {"rhoStar=0", "rhoStar"},
             {"rhoStar=nan", "rhoStar"}, {"layerWeight=1,,1", "layerWeight"},
             {"sideStrip", "sideStrip"}, {"usableMin=inf", "usableMin"}}) {
        INFO(text);
        const ParamFile file(text);
        REQUIRE_THROWS_WITH(loadAnbeParams(file.path),
                            Catch::Contains(file.path) && Catch::Contains(key));
    }
    REQUIRE_THROWS_WITH(loadAnbeParams("/none/anbe.kv"), Catch::Contains("/none/anbe.kv"));
}
