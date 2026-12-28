// The trace files: active volumes from boxes, rows, the traffic model and write failures.

#include <sys/resource.h>

#include <catch2/catch.hpp>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "trace/trace.h"
#include "trace/traffic.h"

using namespace sgr;

namespace {

// An empty directory that is removed again.
struct TempDir {
    std::filesystem::path path;
    TempDir() {
        std::string name = (std::filesystem::temp_directory_path() / "sgr_trace_XXXXXX").string();
        if (!mkdtemp(name.data())) throw std::runtime_error("mkdtemp failed");
        path = name;
    }
    ~TempDir() { std::filesystem::remove_all(path); }
};

std::vector<std::string> linesOf(const std::filesystem::path& path) {
    std::ifstream file(path);
    std::vector<std::string> lines;
    for (std::string line; std::getline(file, line);) lines.push_back(line);
    return lines;
}

// Files of this process may not grow beyond `bytes`; writes past that fail with EFBIG.
class FileSizeLimit {
public:
    explicit FileSizeLimit(rlim_t bytes) : handler_(std::signal(SIGXFSZ, SIG_IGN)) {
        getrlimit(RLIMIT_FSIZE, &old_);
        const rlimit limit{bytes, old_.rlim_max};
        setrlimit(RLIMIT_FSIZE, &limit);
    }
    ~FileSizeLimit() {
        setrlimit(RLIMIT_FSIZE, &old_);
        std::signal(SIGXFSZ, handler_);
    }

private:
    void (*handler_)(int);
    rlimit old_{};
};

const Grid GRID{5, 12, 10, 32, 0};
const RunInfo INFO_{"run", "d.weak.full", "d", "full", "RTX4090"};

RerouteTask taskOf(int net, const Box& ebox) {
    RerouteTask t;
    t.net = net;
    t.box = t.ebox = ebox;
    t.terms.resize(3);
    return t;
}

}  // namespace

TEST_CASE("A, V and owner runs come from boxes only") {
    const Grid& g = GRID;
    RerouteTask a, b;
    a.ebox = {0, 0, 3, 2};
    b.ebox = {5, 5, 6, 9};
    REQUIRE(axisDims(g, 'H').V == 2 * 12 * 10);
    REQUIRE(axisDims(g, 'Z').V == 5 * 12 * 10);
    REQUIRE(axisDims(g, 'Z').layers == 5);
    REQUIRE(activeArea(g, {&a, &b}, 'V') == 2 * (12 + 10));
    REQUIRE(activeArea(g, {&b}, 'Z') == 5 * 10);
    REQUIRE(ownerRuns(g, {&a}, 'H') == 2 * 3);  // two layers of three rows
    REQUIRE(ownerRuns(g, {&a}, 'V') == 2 * 4);
    REQUIRE(ownerRuns(g, {&a, &b}, 'Z') == 12 + 10);
    REQUIRE(activeArea(g, {}, 'H') == 0);
    REQUIRE_THROWS_AS(axisDims(g, 'R'), std::invalid_argument);

    // layer 0 is no wiring layer; the direction of the others follows m1dir
    const Grid four{4, 12, 10, 32, 0}, turned{4, 12, 10, 32, 1};
    REQUIRE(axisDims(four, 'V').layers == 2);
    REQUIRE(axisDims(four, 'H').layers == 1);
    REQUIRE(axisDims(turned, 'V').layers == 1);
    REQUIRE(axisDims(turned, 'H').layers == 2);
}

TEST_CASE("trace rows") {
    const TempDir dir;
    const RerouteTask a = taskOf(7, {0, 0, 3, 2}), b = taskOf(9, {5, 5, 6, 9});
    {
        TraceWriter trace(dir.path.string(), INFO_, true);
        const BatchId id{1, 4, 11};
        trace.step(id, 0, {'R', 0, 0, 0, 1.5}, GRID, {&a, &b});
        trace.step(id, 0, {'Z', 0, 6, 1, 2}, GRID, {&a, &b});
        trace.step(id, 0, {'H', 2, 5, 3, 4}, GRID, {&a, &b});
        trace.step(id, 1, {'V', 2, 0, 0, 8}, GRID, {&b});
        trace.step(id, 1, {'C', 0, 0, 0, 16}, GRID, {&b});
        trace.net(id, a, 2, 1, false);
        trace.net(id, b, 0, 0, true);
        BatchStats stats;
        stats.listUs = 3;
        stats.wallUs = 100;
        stats.touched = Traffic{1000, 200};
        stats.dense = {3000, 400};
        stats.peakAllocBytes = 77;
        stats.attachments = 2;
        stats.nets = 2;
        stats.requeued = 1;
        trace.batch(id, stats);
        // the sums start again with the next batch
        trace.step({1, 5, 12}, 0, {'H', 1, 0, 0, 0.25}, GRID, {&b});
        stats.requeued = 0;
        trace.batch({1, 5, 12}, stats);
        stats.failed = 1;
        trace.batch({1, 6, 13}, stats);

        // on disk after each batch, not only at the end
        REQUIRE(linesOf(dir.path / "steps.csv").size() == 7);
    }
    const std::string id = "run,d.weak.full,d,1,4,";
    const std::vector<std::string> steps = linesOf(dir.path / "steps.csv");
    REQUIRE(steps.size() == 7);
    REQUIRE(steps[1] == id + "0,0,reset,both,11,NA,NA,NA,NA,NA,NA,NA,NA,2,2,NA,NA,1.500,NA,NA,NA,NA,NA,NA,2");
    REQUIRE(steps[2] == id + "0,0,via,both,11,NA,NA,NA,600,110,600,120,6,2,2,22,NA,2.000,NA,NA,NA,NA,1,480,2");
    REQUIRE(steps[3] == id + "0,2,H,both,11,NA,NA,NA,240,44,240,240,5,2,2,16,NA,4.000,NA,NA,NA,NA,3,NA,2");
    REQUIRE(steps[4] == id + "1,2,V,both,11,NA,NA,NA,240,20,240,240,0,1,1,4,NA,8.000,NA,NA,NA,NA,0,NA,1");
    REQUIRE(steps[5] == id + "1,NA,commit,both,11,NA,NA,NA,NA,NA,NA,NA,NA,1,1,NA,NA,16.000,NA,NA,NA,NA,NA,NA,1");
    const std::vector<std::string> batches = linesOf(dir.path / "batches.csv");
    REQUIRE(batches.size() == 4);
    REQUIRE(batches[1] == id + "RTX4090,full,0,3.000,NA,14.000,NA,16.000,100.000,1000,200,77,NA,NA,NA,2,2,0,requeued:1,3000,400");
    REQUIRE_THAT(batches[2], Catch::Contains(",3.000,NA,0.250,NA,0.000,") && Catch::EndsWith(",1,ok,3000,400"));
    REQUIRE_THAT(batches[3], Catch::EndsWith(",0,failed:1,3000,400"));
    const std::vector<std::string> nets = linesOf(dir.path / "nets.csv");
    REQUIRE(nets.size() == 3);
    REQUIRE(nets[0] == "run_id,design,rr,batch,net,lx,ly,ux,uy,elx,ely,eux,euy,terms,attachments,finish_attach,retries,stalled");
    REQUIRE(nets[1] == "run,d,1,4,7,0,0,3,2,0,0,3,2,3,2,1,0,0");
    REQUIRE(nets[2] == "run,d,1,4,9,5,5,6,9,5,5,6,9,3,0,0,0,1");
}

TEST_CASE("without steps there is no steps.csv and the sums of steps are NA") {
    const TempDir dir;
    RunInfo info = INFO_;
    info.runId = "a,\"b\"";
    TraceWriter trace(dir.path.string(), info, false);
    trace.batch({1, 0, 0}, {});
    REQUIRE_FALSE(std::filesystem::exists(dir.path / "steps.csv"));
    REQUIRE(linesOf(dir.path / "nets.csv").size() == 1);
    REQUIRE(linesOf(dir.path / "batches.csv")[1] ==
            "\"a,\"\"b\"\"\",d.weak.full,d,1,0,RTX4090,full,0,0.000,NA,NA,NA,NA,0.000,NA,NA,0,NA,NA,NA,0,0,1,ok,0,0");
}

TEST_CASE("a trace that cannot be written is an error at the next batch") {
    const TempDir dir;
    REQUIRE_THROWS_WITH(TraceWriter((dir.path / "none").string(), INFO_, true),
                        Catch::Contains("steps.csv") || Catch::Contains("batches.csv"));

    const RerouteTask a = taskOf(7, {0, 0, 3, 2});
    TraceWriter trace(dir.path.string(), INFO_, true);
    std::string error;
    int batches = 0;
    {
        const FileSizeLimit limit(1 << 16);
        try {
            for (; batches < 100; ++batches) {
                for (int i = 0; i < 100; ++i)
                    trace.step({1, batches, batches}, i, {'H', 1, 0, 0, 1}, GRID, {&a});
                trace.batch({1, batches, batches}, {});
            }
        } catch (const std::runtime_error& e) {
            error = e.what();
        }
    }
    REQUIRE(batches > 0);
    REQUIRE(batches < 20);  // 100 rows are more than 5 kB
    REQUIRE_THAT(error, Catch::Contains("steps.csv: write failed"));
}

TEST_CASE("touched traffic of one step, by hand") {
    // layer 1 is vertical, layer 2 horizontal: 12 cells each, and 12 via stacks of 3 cells
    const Grid g{3, 4, 3, 5, 0};
    const TrafficModel model(g, 7);
    const RerouteTask a = taskOf(0, {0, 0, 1, 1}), b = taskOf(1, {3, 0, 3, 2});  // 4 and 3 cells
    const auto step = [&](char axis, int64_t D, const std::vector<const RerouteTask*>& batch,
                          const std::vector<const RerouteTask*>& unfinished) {
        TrafficByKind traffic;
        model.addStep(traffic, {axis, 1, D, 5, 1.0}, batch, unfinished);  // 5 ties, never stored
        return totalOf(traffic);
    };
    const auto is = [](const Traffic& t, int64_t reads, int64_t writes) {
        CHECK(t.readBytes == reads);
        CHECK(t.writeBytes == writes);
    };
    // owner and prefix on all 12 cells, dist on the 7 with an owner, finished (b) or not
    is(step('H', 3, {&a, &b}, {&a}), 12 * 4 + 12 * 8 + 7 * 4, 3 * 8);
    is(step('V', 0, {&a, &b}, {&a}), 12 * 4 + 12 * 8 + 7 * 4, 0);  // nothing improved
    // one owner check per stack, dist and via_cost on the 21 cells of owned stacks
    is(step('Z', 2, {&a, &b}, {&a}), 12 * 4 + 21 * (4 + 4), 2 * 8);
    is(step('Z', 0, {}, {}), 12 * 4, 0);  // stacks without an owner cost the check only
    // the reset checks the 75 cells of the storage; dist is read for unfinished owners only
    is(step('R', 0, {&a, &b}, {&a}), 75 * 4 + 21 * 1 + 12 * 4, 21 * (4 + 4));
    is(step('C', 0, {&a, &b}, {&a}), 0, 0);

    TrafficByKind launches;
    model.addLaunches(launches, {{"cost_wire", 2}, {"init_dist", 1}, {"via", 9}, {"select", 3}});
    // capacity on the 2*5*4 slots of wire layers, five more arrays on the 7 usable edges; the
    // via steps are counted by addStep
    is(totalOf(launches), 2 * (40 * 4 + 7 * 5 * 4), 2 * 75 * 4 + 75 * 8);
    REQUIRE_THROWS_WITH(model.addLaunches(launches, {{"mystery", 1}}), Catch::Contains("mystery"));
}

TEST_CASE("the dense bound counts every array in full") {
    const Grid& g = GRID;
    const TrafficModel model(g, 7);
    const int64_t storage = 5 * 32 * 32, plane = 12 * 10;
    const auto of = [&](const std::map<std::string, uint64_t>& launches) {
        return totalOf(model.dense(launches));
    };
    const auto same = [](const Traffic& a, const Traffic& b) {
        return a.readBytes == b.readBytes && a.writeBytes == b.writeBytes;
    };
    REQUIRE(same(of({{"via", 1}}), {4 * plane + 8 * 5 * plane, 8 * 5 * plane}));
    // the owner map once per layer
    REQUIRE(same(of({{"sweep_h", 3}}), {3 * 2 * plane * (4 + 4 + 8), 3 * 2 * plane * 8}));
    REQUIRE(same(of({{"reset", 1}}), {storage * (4 + 1 + 4), storage * 8}));
    REQUIRE(same(of({{"cost_wire", 1}}), {6 * 4 * storage, 4 * storage}));
    REQUIRE(same(of({{"select", 5}}), {0, 0}));  // works on single cells
    // the modes launch the same work in different pieces
    REQUIRE(same(of({{"sweep_hv", 2}}), of({{"sweep_h", 2}, {"sweep_v", 2}})));
    REQUIRE(same(of({{"converge", 4}}), of({{"sweep_h", 2}, {"sweep_v", 2}, {"via", 2}})));
    REQUIRE_THROWS_WITH(of({{"mystery", 1}}), Catch::Contains("mystery"));

    // a box over the whole layout that improves everywhere reaches the bound
    const RerouteTask all = taskOf(0, {0, 0, 11, 9});
    for (const auto& [axis, kind, cells] : std::vector<std::tuple<char, std::string, int64_t>>{
             {'H', "sweep_h", 2 * plane}, {'V', "sweep_v", 2 * plane}, {'Z', "via", 5 * plane}}) {
        TrafficByKind touched;
        model.addStep(touched, {axis, 1, cells, 0, 1.0}, {&all}, {&all});
        REQUIRE(same(totalOf(touched), of({{kind, 1}})));
    }
}

TEST_CASE("usable edges are those the cost kernel prices") {
    Snapshot s;
    s.grid = {3, 4, 3, 5, 0};
    s.capacity.assign(s.grid.cells(), 0);
    s.capacity[3] = 1;            // layer 0
    s.capacity[25 + 4] = 1;       // the last slot of a row
    s.capacity[25 + 3] = 1;
    s.capacity[50] = 0.01f;       // as a float below 0.01, as the kernel compares it
    s.capacity[51] = 0.02f;
    REQUIRE(usableEdges(s) == 2);
}
