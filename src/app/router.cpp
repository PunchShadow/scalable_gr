#include "app/router.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <system_error>

#include "core/cost.h"
#include "core/route_graph.h"
#include "gpu/engine.h"
#include "ref/cpu_maze.h"
#include "stages/batching.h"
#include "stages/boundary.h"
#include "stages/ripup.h"

namespace sgr {
namespace {

// Adds the time of its scope to `total`.
class Timer {
public:
    explicit Timer(double& total) : total_(total) {}
    Timer(const Timer&) = delete;
    Timer& operator=(const Timer&) = delete;
    ~Timer() { total_ += std::chrono::duration<double>(Clock::now() - start_).count(); }

private:
    using Clock = std::chrono::steady_clock;
    double& total_;
    Clock::time_point start_ = Clock::now();
};

[[noreturn]] void notAvailable(const std::string& option) {
    throw std::invalid_argument(option + " is not available in this build yet");
}

// K of "pad=K".
int paddingOf(const std::string& boundary) {
    const std::string prefix = "pad=";
    int k = -1;
    const char *begin = boundary.data() + std::min(prefix.size(), boundary.size()),
               *end = boundary.data() + boundary.size();
    const auto [stop, error] = std::from_chars(begin, end, k);
    if (boundary.compare(0, prefix.size(), prefix) != 0 || error != std::errc() || stop != end || k < 0)
        throw std::invalid_argument("--boundary must be pad=K with an integer K of at least 0, or anbe");
    return k;
}

int64_t overflowCount(const State& state) {
    const std::vector<char> overflow = overflowNets(state);
    return std::count(overflow.begin(), overflow.end(), 1);
}

// One iteration of rip-up and reroute after another on one engine.
class Router {
public:
    Router(State& state, const RouterOptions& options, Engine& engine, RouterSummary& summary)
        : state_(state), options_(options), engine_(engine), sum_(summary) {}

    void iterate(int iter) {
        const Grid& g = state_.snap.grid;
        const CostParams params = scheduleFor(state_.snap, iter, options_.rrrIters);
        RipupResult rip;
        {
            const Timer timer(sum_.ripup_s);
            rip = ripupNetLevel(state_);
        }
        sum_.nets_rerouted += static_cast<int64_t>(rip.tasks.size());
        sum_.wire_edges_ripped += rip.rippedWireEdges;
        sum_.vias_ripped += rip.rippedVias;
        sum_.failed_nets = connected_ = 0;
        if (rip.tasks.empty()) return;
        {
            const Timer timer(sum_.boundary_s);
            applyFixedPad(rip.tasks, g, paddingOf(options_.boundary));
        }
        engine_.uploadDemand(state_.demand);

        const int64_t nets = static_cast<int64_t>(rip.tasks.size());
        std::vector<RerouteTask> queue = std::move(rip.tasks);
        while (!queue.empty()) {
            std::vector<std::vector<int>> batches;
            {
                const Timer timer(sum_.batching_s);
                batches = makeBatches(queue);
            }
            const Timer timer(sum_.maze_s);
            std::vector<RerouteTask> retries;
            // as in GGR the last batch, which has the smallest boxes, goes first
            for (auto batch = batches.rbegin(); batch != batches.rend(); ++batch) {
                std::vector<RerouteTask*> tasks;
                for (int i : *batch) tasks.push_back(&queue[i]);
                routeBatch(params, tasks);
                collectRetries(tasks, retries);
            }
            std::sort(retries.begin(), retries.end(),
                      [](const RerouteTask& a, const RerouteTask& b) { return a.net < b.net; });
            queue = std::move(retries);
        }
        if (connected_ + sum_.failed_nets != nets)
            throw std::logic_error("an iteration ends with nets that are neither connected nor failed");
    }

private:
    // All costs of a batch come from the demand at its start.
    void routeBatch(const CostParams& params, const std::vector<RerouteTask*>& tasks) {
        engine_.computeCosts(params);
        engine_.beginBatch({tasks.begin(), tasks.end()});
        engine_.sampleMemory();
        ++sum_.batches;
        sum_.max_batch = std::max(sum_.max_batch, static_cast<int64_t>(tasks.size()));

        std::vector<cell_t> wireCells, viaCells;  // whose demand changes
        std::vector<StepStat> stats;              // trace mode collects them, nothing reads them yet
        while (!engine_.batchDone())
            for (const AttachOutcome& outcome :
                 engine_.attachStep(options_.mode == "trace" ? &stats : nullptr)) {
                if (outcome.stalled) continue;
                ++sum_.attachments;
                const NetRoute added = ref::pathToRoute(state_.snap.grid, outcome.path);
                applyRoute(state_.demand, added, +1);
                for (std::size_t i = 0; i < added.wires.size(); i += 2)
                    for (int k = 0; k < added.wires[i + 1]; ++k)
                        wireCells.push_back(added.wires[i] + k);
                viaCells.insert(viaCells.end(), added.vias.begin(), added.vias.end());
                NetRoute& route = state_.nets[tasks[outcome.task]->net].route;
                route.wires.insert(route.wires.end(), added.wires.begin(), added.wires.end());
                route.vias.insert(route.vias.end(), added.vias.begin(), added.vias.end());
            }
        engine_.updateDemand(state_.demand, wireCells, viaCells);
    }

    // Unconnected nets try again from what they have, in a larger box. A net that fails
    // with the whole layout to itself has failed for good.
    void collectRetries(const std::vector<RerouteTask*>& tasks, std::vector<RerouteTask>& retries) {
        const Grid& g = state_.snap.grid;
        for (RerouteTask* task : tasks) {
            const Net& net = state_.nets[task->net];
            if (connected(g, net)) {
                ++connected_;
            } else if (task->exclusive) {
                ++sum_.failed_nets;
            } else {
                ++sum_.requeued;
                task->terms = terminalsOf(g, net);
                expandForRetry(*task, g);
                retries.push_back(std::move(*task));
            }
        }
    }

    State& state_;
    const RouterOptions& options_;
    Engine& engine_;
    RouterSummary& sum_;
    int64_t connected_ = 0;  // nets of this iteration
};

void selfCheck(const State& state, const Engine& engine) {
    Demand other;
    engine.downloadDemand(other);
    if (other.wires != state.demand.wires || other.vias != state.demand.vias)
        throw SelfCheckError("self-check: the demand on the GPU is not that of the router's state");
    other.wires.assign(other.wires.size(), 0);
    other.vias.assign(other.vias.size(), 0);
    for (const Net& net : state.nets) applyRoute(other, net.route, +1);
    if (other.wires != state.demand.wires || other.vias != state.demand.vias)
        throw SelfCheckError("self-check: the final routes do not add up to the router's demand");
}

std::string quoted(const std::string& text) {
    std::string out = "\"";
    for (const char c : text) {
        char code[8];
        if (c == '"' || c == '\\') {
            (out += '\\') += c;
        } else if (static_cast<unsigned char>(c) < 0x20) {
            std::snprintf(code, sizeof code, "\\u%04x", c);
            out += code;
        } else {
            out += c;
        }
    }
    return out + '"';
}

}  // namespace

void checkOptions(const RouterOptions& options) {
    if (options.ripup == "edge") notAvailable("--ripup edge");
    if (options.ripup != "net") throw std::invalid_argument("--ripup must be net or edge");
    if (options.boundary == "anbe") notAvailable("--boundary anbe");
    paddingOf(options.boundary);
    if (options.mode != "timed" && options.mode != "trace")
        throw std::invalid_argument("--mode must be timed or trace");
    if (options.rrrIters < 1) throw std::invalid_argument("--rrr-iters must be at least 1");
    if (options.rounds < 1) throw std::invalid_argument("--rounds must be at least 1");
    if (!options.anbeParams.empty()) notAvailable("--anbe-params");
    if (!options.dumpBatches.empty()) notAvailable("--dump-batch");
}

RouterSummary runRouter(State& state, const RouterOptions& options) {
    checkOptions(options);
    const Snapshot& snap = state.snap;
    RouterSummary sum;
    sum.design = snap.design;
    sum.init = snap.init;
    sum.variant = options.variant;
    sum.run_id = options.runId;
    sum.ripup = options.ripup;
    sum.boundary = options.boundary;
    sum.mode = options.mode;
    sum.gpu = options.gpu;
    sum.rrr_iters = options.rrrIters;
    sum.rounds = options.rounds;
    sum.snapshot_hash = snap.stateHash();
    sum.ovfl_nets_before = overflowCount(state);

    EngineConfig config;
    config.device = options.gpu;
    config.rounds = options.rounds;
    config.trace = options.mode == "trace";
    Engine engine(snap.grid, config);
    engine.uploadStatic(snap);
    engine.uploadDemand(state.demand);  // for the self-check, should there be nothing to do

    {
        const Timer timer(sum.rr_s);
        Router router(state, options, engine, sum);
        for (int iter = 1; iter <= options.rrrIters; ++iter) router.iterate(iter);
    }

    selfCheck(state, engine);
    sum.ovfl_nets_after = overflowCount(state);
    sum.launches = engine.counters().launches;
    for (const auto& [name, count] : sum.launches) sum.launches_total += count;
    sum.peak_gpu_bytes = engine.peakGpuBytes();
    sum.peak_alloc_bytes = engine.counters().peakBytes;
    return sum;
}

std::string toJson(const RouterSummary& s) {
    std::string json;
    const auto add = [&](const char* key, const std::string& value) {
        json += (json.empty() ? "{\n  " : ",\n  ") + quoted(key) + ": " + value;
    };
    const auto text = [&](const char* key, const std::string& value) { add(key, quoted(value)); };
    const auto number = [&](const char* key, auto value) { add(key, std::to_string(value)); };

    text("design", s.design);
    text("init", s.init);
    text("variant", s.variant);
    text("run_id", s.run_id);
    text("ripup", s.ripup);
    text("boundary", s.boundary);
    text("mode", s.mode);
    number("gpu", s.gpu);
    number("rrr_iters", s.rrr_iters);
    number("rounds", s.rounds);
    number("nets_rerouted", s.nets_rerouted);
    number("wire_edges_ripped", s.wire_edges_ripped);
    number("vias_ripped", s.vias_ripped);
    number("batches", s.batches);
    number("max_batch", s.max_batch);
    number("attachments", s.attachments);
    number("requeued", s.requeued);
    number("failed_nets", s.failed_nets);
    number("ovfl_nets_before", s.ovfl_nets_before);
    number("ovfl_nets_after", s.ovfl_nets_after);
    number("ripup_s", s.ripup_s);
    number("boundary_s", s.boundary_s);
    number("batching_s", s.batching_s);
    number("maze_s", s.maze_s);
    number("rr_s", s.rr_s);
    std::string launches;
    for (const auto& [name, count] : s.launches)
        launches += (launches.empty() ? "" : ", ") + quoted(name) + ": " + std::to_string(count);
    add("launches", "{" + launches + "}");
    number("launches_total", s.launches_total);
    number("peak_gpu_bytes", s.peak_gpu_bytes);
    number("peak_alloc_bytes", s.peak_alloc_bytes);
    char hash[17];
    std::snprintf(hash, sizeof hash, "%016llx", static_cast<unsigned long long>(s.snapshot_hash));
    text("snapshot_hash", hash);
    return json + "\n}\n";
}

}  // namespace sgr
