// The trace files: active volumes from boxes, rows, the traffic model and write failures.

#include <sys/resource.h>

#include <catch2/catch.hpp>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "trace/trace.h"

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
        stats.traffic = {1000, 200};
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
    REQUIRE(steps[2] == id + "0,0,via,both,11,NA,NA,NA,600,110,600,600,6,2,2,22,NA,2.000,NA,NA,NA,NA,1,480,2");
    REQUIRE(steps[3] == id + "0,2,H,both,11,NA,NA,NA,240,44,240,240,5,2,2,16,NA,4.000,NA,NA,NA,NA,3,NA,2");
    REQUIRE(steps[4] == id + "1,2,V,both,11,NA,NA,NA,240,20,240,240,0,1,1,4,NA,8.000,NA,NA,NA,NA,0,NA,1");
    REQUIRE(steps[5] == id + "1,NA,commit,both,11,NA,NA,NA,NA,NA,NA,NA,NA,1,1,NA,NA,16.000,NA,NA,NA,NA,NA,NA,1");
    const std::vector<std::string> batches = linesOf(dir.path / "batches.csv");
    REQUIRE(batches.size() == 4);
    REQUIRE(batches[1] == id + "RTX4090,full,0,3.000,NA,14.000,NA,16.000,100.000,1000,200,77,NA,NA,NA,2,2,0,requeued:1");
    REQUIRE_THAT(batches[2], Catch::Contains(",3.000,NA,0.250,NA,0.000,") && Catch::EndsWith(",1,ok"));
    REQUIRE_THAT(batches[3], Catch::EndsWith(",0,failed:1"));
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
            "\"a,\"\"b\"\"\",d.weak.full,d,1,0,RTX4090,full,0,0.000,NA,NA,NA,NA,0.000,0,0,0,NA,NA,NA,0,0,1,ok");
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

TEST_CASE("the traffic model counts whole arrays per launch") {
    const int64_t storage = 5 * 32 * 32, wire = 4 * 32 * 32, plane = 12 * 10;
    const auto of = [](const char* kind, uint64_t count) { return trafficOf(GRID, {{kind, count}}); };
    REQUIRE(of("via", 1).readBytes == 4 * plane + 2 * 4 * 5 * plane);  // owner; dist, viaCost
    REQUIRE(of("via", 1).writeBytes == 2 * 4 * 5 * plane);             // dist, prev
    REQUIRE(of("sweep_h", 3).readBytes == 3 * (4 * plane + 12 * 2 * plane));  // owner; dist, prefix
    REQUIRE(of("sweep_h", 3).writeBytes == 3 * 8 * 2 * plane);
    REQUIRE(of("init_dist", 1).readBytes == 0);
    REQUIRE(of("init_dist", 1).writeBytes == 8 * storage);
    REQUIRE(of("cost_wire", 1).readBytes == 6 * 4 * storage);
    REQUIRE(of("cost_prefix", 1).writeBytes == 8 * wire);
    REQUIRE(of("select", 5).readBytes == 0);  // works on single cells

    // the modes launch the same work in different pieces
    const Traffic merged = trafficOf(GRID, {{"sweep_hv", 2}}),
                  split = trafficOf(GRID, {{"sweep_h", 2}, {"sweep_v", 2}}),
                  counted = trafficOf(GRID, {{"converge", 4}}),
                  traced = trafficOf(GRID, {{"sweep_h", 2}, {"sweep_v", 2}, {"via", 2}});
    REQUIRE(merged.readBytes == split.readBytes);
    REQUIRE(merged.writeBytes == split.writeBytes);
    REQUIRE(counted.readBytes == traced.readBytes);
    REQUIRE(counted.writeBytes == traced.writeBytes);

    REQUIRE_THROWS_WITH(of("mystery", 1), Catch::Contains("mystery"));
}
