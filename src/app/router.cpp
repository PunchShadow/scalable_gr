#include "app/router.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <system_error>

#include "core/cost.h"
#include "core/error.h"
#include "core/route_graph.h"
#include "gpu/engine.h"
#include "ref/cpu_maze.h"
#include "stages/anbe.h"
#include "stages/batching.h"
#include "stages/boundary.h"
#include "stages/ripup.h"
#include "stages/rudy.h"
#include "stages/sr.h"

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

// The engine rejects a batch only if this program has built it wrongly, so its logic
// errors (std::invalid_argument is one) are internal here. Errors of CUDA pass through.
template <class Call>
auto engineCall(Call call) {
    try {
        return call();
    } catch (const InternalError&) {
        throw;
    } catch (const std::logic_error& error) {
        throw InternalError(error.what());
    }
}

int64_t area(const Box& b) { return int64_t(b.ux - b.lx + 1) * (b.uy - b.ly + 1); }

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
        State before;  // of the rip-up; only for ANBE
        if (sum_.anbe_params) {
            const Timer timer(sum_.boundary_s);
            before = demandAndRoutes(state_);
        }
        RipupResult rip;
        {
            const Timer timer(sum_.ripup_s);
            rip = options_.ripup == "edge" ? ripupEdgeLevel(state_, SrParams{})
                                            : ripupNetLevel(state_);
        }
        sum_.nets_rerouted += static_cast<int64_t>(rip.tasks.size());
        sum_.wire_edges_ripped += rip.rippedWireEdges;
        sum_.vias_ripped += rip.rippedVias;
        rerouted_.clear();
        failed_.clear();
        for (const RerouteTask& task : rip.tasks) rerouted_.push_back(task.net);
        // also without tasks: the edge-level pass may cut a loop and leave the net connected
        engine_.uploadDemand(state_.demand);
        if (rip.tasks.empty()) return;
        {
            const Timer timer(sum_.boundary_s);
            if (sum_.anbe_params)
                applyAnbe(rip.tasks, before, state_, *sum_.anbe_params);
            else
                applyFixedPad(rip.tasks, g, paddingOf(options_.boundary));
        }
        for (const RerouteTask& task : rip.tasks) {
            boxArea_ += area(task.box);
            eboxArea_ += area(task.ebox);
        }
        sum_.ebox_growth = double(eboxArea_) / boxArea_;

        std::vector<RerouteTask> queue = std::move(rip.tasks);
        while (!queue.empty()) {
            std::vector<std::vector<int>> batches;
            {
                const Timer timer(sum_.batching_s);
                batches = makeBatches(queue, g, options_.batchCap);
                // the last batch, which has the smallest boxes, goes first, as in GGR
                if (options_.batchOrder == "reverse") std::reverse(batches.begin(), batches.end());
            }
            const Timer timer(sum_.maze_s);
            std::vector<RerouteTask> retries;
            for (const std::vector<int>& batch : batches) {
                std::vector<RerouteTask*> tasks;
                for (int i : batch) tasks.push_back(&queue[i]);
                routeBatch(params, tasks);
                collectRetries(tasks, retries);
            }
            std::sort(retries.begin(), retries.end(),
                      [](const RerouteTask& a, const RerouteTask& b) { return a.net < b.net; });
            queue = std::move(retries);
        }
    }

    // To be called after an iteration.
    void selfCheck(int iter) const {
        const auto require = [&](bool ok, const char* what) {
            if (!ok)
                throw InternalError("self-check after iteration " + std::to_string(iter) + ": " + what);
        };
        const Demand& demand = state_.demand;
        Demand other;
        engine_.downloadDemand(other);
        require(other.wires == demand.wires && other.vias == demand.vias,
                "the demand on the GPU is not that of the router's state");
        other = demandOf(state_.snap.grid, state_.nets);
        require(other.wires == demand.wires && other.vias == demand.vias,
                "the routes do not add up to the router's demand");
        std::vector<int> unconnected;
        for (int net : rerouted_)
            if (!connected(state_.snap.grid, state_.nets[net])) unconnected.push_back(net);
        std::vector<int> failed = failed_;
        std::sort(failed.begin(), failed.end());
        require(unconnected == failed, "nets are neither connected nor failed, or both");
    }

    int64_t failedNets() const { return static_cast<int64_t>(failed_.size()); }

private:
    // All costs of a batch come from the demand at its start.
    void routeBatch(const CostParams& params, const std::vector<RerouteTask*>& tasks) {
        const std::vector<const RerouteTask*> batch(tasks.begin(), tasks.end());
        if (options_.onBatch) options_.onBatch(batch);
        engine_.computeCosts(params);
        engineCall([&] { engine_.beginBatch(batch); });
        engine_.sampleMemory();
        ++sum_.batches;
        sum_.max_batch = std::max(sum_.max_batch, static_cast<int64_t>(tasks.size()));

        std::vector<cell_t> wireCells, viaCells;  // whose demand changes
        std::vector<StepStat> stats;              // trace mode collects them, nothing reads them yet
        const bool trace = options_.mode == "trace";
        while (!engine_.batchDone())
            for (const AttachOutcome& outcome :
                 engineCall([&] { return engine_.attachStep(trace ? &stats : nullptr); })) {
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
            if (connected(g, net)) continue;
            if (task->exclusive) {
                failed_.push_back(task->net);
            } else {
                ++sum_.requeued;
                resetTerminals(*task, g, net);
                expandForRetry(*task, g);
                retries.push_back(std::move(*task));
            }
        }
    }

    State& state_;
    const RouterOptions& options_;
    Engine& engine_;
    RouterSummary& sum_;
    int64_t boxArea_ = 0, eboxArea_ = 0;  // over all tasks so far
    std::vector<int> rerouted_, failed_;  // nets of the last iteration, the former ascending
};

// The shortest text that reads back as the same float.
std::string shortest(float value) {
    char text[32];
    return {text, std::to_chars(text, text + sizeof text, value).ptr};
}

std::string toJson(const AnbeParams& p) {
    const auto list = [](const float* begin, const float* end) {
        std::string text;
        for (const float* v = begin; v != end; ++v) text += (v == begin ? "" : ", ") + shortest(*v);
        return "[" + text + "]";
    };
    return "{\"fTopo\": " + list(p.fTopo, p.fTopo + 3) + ", \"pctl\": " + shortest(p.pctl) +
           ", \"sideStrip\": " + std::to_string(p.sideStrip) +
           ", \"theta\": " + list(p.theta, p.theta + 3) +
           ", \"kappa\": " + std::to_string(p.kappa) + ", \"rhoStar\": " + shortest(p.rhoStar) +
           ", \"layerWeight\": " +
           list(p.layerWeight.data(), p.layerWeight.data() + p.layerWeight.size()) +
           ", \"usableMin\": " + shortest(p.usableMin) + "}";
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
    if (options.ripup != "net" && options.ripup != "edge")
        throw std::invalid_argument("--ripup must be net or edge");
    if (options.boundary != "anbe") paddingOf(options.boundary);
    if (options.mode != "timed" && options.mode != "trace")
        throw std::invalid_argument("--mode must be timed or trace");
    if (options.rrrIters < 1) throw std::invalid_argument("--rrr-iters must be at least 1");
    if (options.rounds < 1) throw std::invalid_argument("--rounds must be at least 1");
    if (options.batchCap < 0) throw std::invalid_argument("--batch-cap must be at least 0");
    if (options.batchOrder != "reverse" && options.batchOrder != "forward")
        throw std::invalid_argument("--batch-order must be forward or reverse");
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
    sum.batch_cap = options.batchCap;
    sum.batch_order = options.batchOrder;
    if (options.boundary == "anbe") {
        sum.anbe_params =
            options.anbeParams.empty() ? AnbeParams{} : loadAnbeParams(options.anbeParams);
        sum.anbe_params->layerWeight = layerWeights(snap.grid, *sum.anbe_params);
    }
    sum.snapshot_hash = snap.stateHash();
    sum.ovfl_nets_before = overflowCount(state);

    EngineConfig config;
    config.device = options.gpu;
    config.rounds = options.rounds;
    config.trace = options.mode == "trace";
    Engine engine(snap.grid, config);
    engine.uploadStatic(snap);
    engine.uploadDemand(state.demand);  // for the self-check, should there be nothing to do

    Router router(state, options, engine, sum);
    for (int iter = 1; iter <= options.rrrIters; ++iter) {
        {
            const Timer timer(sum.rr_s);
            router.iterate(iter);
        }
        router.selfCheck(iter);
    }

    sum.failed_nets = router.failedNets();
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
    number("batch_cap", s.batch_cap);
    text("batch_order", s.batch_order);
    add("anbe_params", s.anbe_params ? toJson(*s.anbe_params) : "null");
    number("nets_rerouted", s.nets_rerouted);
    number("wire_edges_ripped", s.wire_edges_ripped);
    number("vias_ripped", s.vias_ripped);
    number("batches", s.batches);
    number("max_batch", s.max_batch);
    number("attachments", s.attachments);
    number("requeued", s.requeued);
    number("failed_nets", s.failed_nets);
    number("ebox_growth", s.ebox_growth);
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
