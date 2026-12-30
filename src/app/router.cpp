#include "app/router.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <set>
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
#include "trace/batch_dump.h"
#include "trace/trace.h"

namespace sgr {
namespace {

// Adds the time of its scope to `total`.
class Timer {
public:
    explicit Timer(double& total) : total_(total) {}
    Timer(const Timer&) = delete;
    Timer& operator=(const Timer&) = delete;
    ~Timer() { total_ += seconds(); }
    double seconds() const { return std::chrono::duration<double>(Clock::now() - start_).count(); }

private:
    using Clock = std::chrono::steady_clock;
    double& total_;
    Clock::time_point start_ = Clock::now();
};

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

// The wire edges of the layout, with or without capacity.
int64_t wireEdgeCount(const Grid& g) {
    int64_t count = 0;
    for (int l = 1; l < g.L; ++l) count += int64_t(g.acrossLen(l)) * (g.alongLen(l) - 1);
    return count;
}

// One iteration of rip-up and reroute after another on one engine.
class Router {
public:
    // `trace` may be null.
    Router(State& state, const RouterOptions& options, Engine& engine, TraceWriter* trace,
           RouterSummary& summary)
        : state_(state), options_(options), engine_(engine), trace_(trace), sum_(summary),
          traffic_(state.snap.grid, usableEdges(state.snap)) {
        sum_.traffic_model = traffic_.json();
    }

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
            rip = ripUp(state_, {options_.ripup, options_.eligible, options_.srOrder});
        }
        sum_.nets_candidate += rip.candidates;
        sum_.nets_changed += rip.changed;
        for (const RerouteTask& task : rip.tasks)
            sum_.terminals += static_cast<int64_t>(task.terms.size());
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
        BatchId id{iter, 0, 0};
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
            const auto largest = std::max_element(  // the first of them
                batches.begin(), batches.end(),
                [](const auto& a, const auto& b) { return a.size() < b.size(); });
            for (const std::vector<int>& batch : batches) {
                std::vector<RerouteTask*> tasks;
                for (int i : batch) tasks.push_back(&queue[i]);
                id.costVersion = sum_.batches;
                // a batch of retries may still be larger than all before it
                const bool largestSoFar = options_.dumpLargest && iter == 1 && &batch == &*largest &&
                                          batch.size() > largest_.tasks.size();
                const bool chosen = isChosen(id);
                BatchDump dump;
                BatchStats stats =
                    routeBatch(params, id, tasks, chosen || largestSoFar ? &dump : nullptr);
                if (chosen) save(dump);
                if (largestSoFar) largest_ = std::move(dump);
                const std::size_t failedBefore = failed_.size(), retriesBefore = retries.size();
                collectRetries(tasks, retries);
                stats.failed = static_cast<int64_t>(failed_.size() - failedBefore);
                stats.requeued = static_cast<int64_t>(retries.size() - retriesBefore);
                if (trace_) trace_->batch(id, stats);
                ++id.batch;
            }
            std::sort(retries.begin(), retries.end(),
                      [](const RerouteTask& a, const RerouteTask& b) { return a.net < b.net; });
            queue = std::move(retries);
        }
        if (options_.dumpLargest && iter == 1) save(largest_);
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

    // To be called after the last iteration.
    void reportMissingDumps() const {
        for (const auto& [rr, batch] : options_.dumpBatches)
            if (!dumped_.count({rr, batch}))
                std::fprintf(stderr, "scalable-gr: there is no batch %d:%d to dump\n", rr, batch);
        if (options_.dumpLargest && largest_.tasks.empty())
            std::fprintf(stderr, "scalable-gr: there is no largest batch to dump\n");
    }

    int64_t failedNets() const { return static_cast<int64_t>(failed_.size()); }

private:
    // What nets.csv tells about the course of a net in a batch.
    struct Progress {
        int attachments = 0;
        int lastStep = -1;  // the last attachment step the net took part in
        bool stalled = false;
    };

    bool isChosen(const BatchId& id) const {
        const auto& chosen = options_.dumpBatches;
        return std::find(chosen.begin(), chosen.end(), std::pair(id.rr, id.batch)) != chosen.end();
    }

    void save(const BatchDump& dump) {
        const std::string name =
            "batch_rr" + std::to_string(dump.rr) + "_b" + std::to_string(dump.batch) + ".dump";
        writeBatchDump(options_.outDir + "/" + name, dump);
        dumped_.insert({dump.rr, dump.batch});
    }

    // The batch as it is before its first step.
    BatchDump dumpOf(const BatchId& id, const std::vector<const RerouteTask*>& batch) const {
        BatchDump dump;
        dump.grid = state_.snap.grid;
        dump.rr = id.rr;
        dump.batch = id.batch;
        dump.rounds = options_.rounds;
        dump.converge = options_.converge;
        dump.design = state_.snap.design;
        dump.variant = options_.variant;
        engine_.downloadCosts(dump.cost, dump.viaCost);
        for (const RerouteTask* task : batch) dump.tasks.push_back(*task);
        return dump;
    }

    // All costs of a batch come from the demand at its start. Returns the statistics but for
    // the unconnected nets. wallUs covers the function; in trace mode that includes the
    // tracing. listUs is that of beginBatch, which in timed mode also waits for the cost
    // kernels, since only trace mode synchronises before and after it. Fills `dump` unless null,
    // which takes downloads and so more time.
    BatchStats routeBatch(const CostParams& params, const BatchId& id,
                          const std::vector<RerouteTask*>& tasks, BatchDump* dump) {
        const std::vector<const RerouteTask*> batch(tasks.begin(), tasks.end());
        if (options_.onBatch) options_.onBatch(batch);
        const Grid& g = state_.snap.grid;
        const bool tracing = options_.mode == "trace";
        BatchStats result;
        double wall = 0, list = 0;
        const Timer wallTimer(wall);
        const std::map<std::string, uint64_t> launchesBefore = engine_.counters().launches;
        computeCosts(params);
        {
            const Timer timer(list);
            engineCall([&] { engine_.beginBatch(batch); });
            if (tracing) engine_.synchronize();
        }
        engine_.sampleMemory();
        std::function<void()> hashDist;
        if (dump) {
            *dump = dumpOf(id, batch);
            hashDist = [&engine = engine_, dump, dist = std::vector<int32_t>()]() mutable {
                engine.downloadDist(dist);
                dump->distHash.push_back(hashOf(dist));
            };
        }
        ++sum_.batches;
        sum_.max_batch = std::max(sum_.max_batch, static_cast<int64_t>(tasks.size()));

        std::vector<cell_t> wireCells, viaCells;  // whose demand changes
        std::vector<StepStat> stats;
        TrafficByKind touched;
        std::vector<Progress> progress(tasks.size());
        for (int step = 0; !engine_.batchDone(); ++step) {
            const std::vector<AttachOutcome> outcomes =
                engineCall([&] {
                    return engine_.attachStep(tracing ? &stats : nullptr, hashDist);
                });
            if (dump)
                for (const AttachOutcome& outcome : outcomes) dump->paths.push_back(outcome.path);
            if (tracing) {
                // those that no earlier step has finished
                std::vector<const RerouteTask*> unfinished;
                for (std::size_t i = 0; i < batch.size(); ++i)
                    if (!progress[i].stalled &&
                        progress[i].attachments + 1 < static_cast<int>(batch[i]->terms.size()))
                        unfinished.push_back(batch[i]);
                for (const StepStat& stat : stats) {
                    traffic_.addStep(touched, stat, batch, unfinished);
                    if (trace_) trace_->step(id, step, stat, g, unfinished);
                }
            }
            for (const AttachOutcome& outcome : outcomes) {
                Progress& net = progress[outcome.task];
                net.lastStep = step;
                net.stalled = outcome.stalled;
                if (outcome.stalled) continue;
                ++net.attachments;
                ++result.attachments;
                const NetRoute added = ref::pathToRoute(g, outcome.path);
                applyRoute(state_.demand, added, +1);
                for (std::size_t i = 0; i < added.wires.size(); i += 2)
                    for (int k = 0; k < added.wires[i + 1]; ++k)
                        wireCells.push_back(added.wires[i] + k);
                viaCells.insert(viaCells.end(), added.vias.begin(), added.vias.end());
                NetRoute& route = state_.nets[tasks[outcome.task]->net].route;
                route.wires.insert(route.wires.end(), added.wires.begin(), added.wires.end());
                route.vias.insert(route.vias.end(), added.vias.begin(), added.vias.end());
            }
        }
        engine_.updateDemand(state_.demand, wireCells, viaCells);

        sum_.attachments += result.attachments;
        result.wallUs = wallTimer.seconds() * 1e6;
        result.listUs = list * 1e6;
        result.nets = static_cast<int64_t>(tasks.size());
        result.peakAllocBytes = engine_.peakGpuBytes();
        std::map<std::string, uint64_t> launches = engine_.counters().launches;
        for (const auto& [kind, count] : launchesBefore) launches[kind] -= count;
        result.dense = totalOf(traffic_.dense(launches));
        sum_.dram_dense.readBytes += result.dense.readBytes;
        sum_.dram_dense.writeBytes += result.dense.writeBytes;
        if (tracing) {
            traffic_.addLaunches(touched, launches);
            result.touched = totalOf(touched);
            add(*sum_.dram_by_kind, touched);
        }
        if (trace_)
            for (std::size_t i = 0; i < batch.size(); ++i)
                trace_->net(id, *batch[i], progress[i].attachments, progress[i].lastStep,
                            progress[i].stalled);
        return result;
    }

    void computeCosts(const CostParams& params) {
        if (options_.mode != "trace") return engine_.computeCosts(params);
        CostTrace trace;
        engine_.computeCosts(params, &trace);
        *sum_.cost_us += trace.us;
        if (!trace.changedEdges) return;
        changedShares_ += double(*trace.changedEdges) / wireEdgeCount(state_.snap.grid);
        ++costPairs_;
        sum_.cost_changed_frac = changedShares_ / costPairs_;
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
    TraceWriter* trace_;
    RouterSummary& sum_;
    TrafficModel traffic_;
    int64_t boxArea_ = 0, eboxArea_ = 0;  // over all tasks so far
    double changedShares_ = 0;  // over the pairs of consecutive batches
    int64_t costPairs_ = 0;
    BatchDump largest_;  // of iteration 1 so far, without tasks if none
    std::set<std::pair<int, int>> dumped_;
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
    checkRipupOptions({options.ripup, options.eligible, options.srOrder});
    if (options.boundary != "anbe") paddingOf(options.boundary);
    if (options.boundary != "anbe" && !options.anbeParams.empty())
        throw std::invalid_argument("--anbe-params needs --boundary anbe");
    if (options.mode != "timed" && options.mode != "trace")
        throw std::invalid_argument("--mode must be timed or trace");
    if (options.rrrIters < 1) throw std::invalid_argument("--rrr-iters must be at least 1");
    if (options.rounds < 1) throw std::invalid_argument("--rounds must be at least 1");
    if (options.batchCap < 0) throw std::invalid_argument("--batch-cap must be at least 0");
    if (options.batchOrder != "reverse" && options.batchOrder != "forward")
        throw std::invalid_argument("--batch-order must be reverse or forward");
    if ((options.dumpLargest || !options.dumpBatches.empty()) && options.outDir.empty())
        throw std::invalid_argument("--dump-batch needs a directory for the files");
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
    sum.eligible = eligibleOf({options.ripup, options.eligible, options.srOrder});
    if (options.ripup == "edge") sum.sr_order = options.srOrder;
    sum.boundary = options.boundary;
    sum.mode = options.mode;
    sum.gpu = options.gpu;
    sum.rrr_iters = options.rrrIters;
    sum.rounds = options.rounds;
    sum.converge = options.converge;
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
    config.converge = options.converge;
    config.trace = options.mode == "trace";
    Engine engine(snap.grid, config);
    engine.uploadStatic(snap);
    engine.uploadDemand(state.demand);  // for the self-check, should there be nothing to do

    std::optional<TraceWriter> trace;
    if (!options.outDir.empty()) {
        const RunInfo info{options.runId, snap.design + "." + snap.init + "." + options.variant,
                           snap.design, options.variant, "RTX4090"};
        trace.emplace(options.outDir, info, config.trace);
    }
    if (config.trace) {
        sum.cost_us = 0;
        sum.dram_by_kind.emplace();
    }

    Router router(state, options, engine, trace ? &*trace : nullptr, sum);
    for (int iter = 1; iter <= options.rrrIters; ++iter) {
        {
            const Timer timer(sum.rr_s);
            router.iterate(iter);
        }
        router.selfCheck(iter);
    }

    router.reportMissingDumps();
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
    text("eligible", s.eligible);
    add("sr_order", s.sr_order ? quoted(*s.sr_order) : "null");
    text("boundary", s.boundary);
    text("mode", s.mode);
    number("gpu", s.gpu);
    number("rrr_iters", s.rrr_iters);
    if (s.converge)
        text("rounds", "converge");
    else
        number("rounds", s.rounds);
    number("batch_cap", s.batch_cap);
    text("batch_order", s.batch_order);
    add("anbe_params", s.anbe_params ? toJson(*s.anbe_params) : "null");
    number("nets_candidate", s.nets_candidate);
    number("nets_changed", s.nets_changed);
    number("nets_rerouted", s.nets_rerouted);
    number("terminals", s.terminals);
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
    const auto optional = [&](const char* key, const std::optional<double>& value) {
        char digits[32];
        std::snprintf(digits, sizeof digits, "%.9g", value.value_or(0));
        add(key, value ? digits : "null");
    };
    optional("cost_us", s.cost_us);
    optional("cost_changed_frac", s.cost_changed_frac);
    std::string launches;
    for (const auto& [name, count] : s.launches)
        launches += (launches.empty() ? "" : ", ") + quoted(name) + ": " + std::to_string(count);
    add("launches", "{" + launches + "}");
    number("launches_total", s.launches_total);
    const Traffic touched = totalOf(s.dram_by_kind.value_or(TrafficByKind{}));
    add("dram_read_B", s.dram_by_kind ? std::to_string(touched.readBytes) : "null");
    add("dram_write_B", s.dram_by_kind ? std::to_string(touched.writeBytes) : "null");
    number("dram_read_dense_B", s.dram_dense.readBytes);
    number("dram_write_dense_B", s.dram_dense.writeBytes);
    add("dram_by_kind", s.dram_by_kind ? trafficJson(*s.dram_by_kind) : "null");
    add("traffic_model", s.traffic_model);
    number("peak_gpu_bytes", s.peak_gpu_bytes);
    number("peak_alloc_bytes", s.peak_alloc_bytes);
    char hash[17];
    std::snprintf(hash, sizeof hash, "%016llx", static_cast<unsigned long long>(s.snapshot_hash));
    text("snapshot_hash", hash);
    return json + "\n}\n";
}

}  // namespace sgr
