// scalable-gr replay: routes the batch of a dump again, without the snapshot, with the
// kernels of timed mode. --verify compares with the stored result, --check-cpu with the
// reference, --repeat measures the time. Exits with 1 for a mismatch.

#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "app/commands.h"
#include "core/error.h"
#include "gpu/engine.h"
#include "ref/batch_check.h"
#include "trace/batch_dump.h"

namespace sgr {
namespace {

using Clock = std::chrono::steady_clock;

double millisSince(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// The replay does not give what it should.
struct Mismatch : std::runtime_error {
    using std::runtime_error::runtime_error;
    Mismatch(std::size_t step, const std::string& what)
        : std::runtime_error("attachment " + std::to_string(step) + ": " + what) {}
};

// A replay that ends early or late has not done the stored work, and one without steps has
// compared nothing.
void requireAllSteps(std::size_t ran, const BatchDump& dump) {
    const std::size_t stored = dump.distHash.size();
    if (ran == 0 || ran != stored)
        throw Mismatch("the batch took " + std::to_string(ran) + " attachment steps instead of " +
                       std::to_string(stored));
}

std::vector<const RerouteTask*> pointersTo(const std::vector<RerouteTask>& tasks) {
    std::vector<const RerouteTask*> pointers;
    for (const RerouteTask& task : tasks) pointers.push_back(&task);
    return pointers;
}

std::string hex(uint64_t value) {
    char text[17];
    std::snprintf(text, sizeof text, "%016llx", static_cast<unsigned long long>(value));
    return text;
}

void requireSamePath(std::size_t step, int net, const std::vector<cell_t>& stored,
                     const std::vector<cell_t>& path) {
    if (path == stored) return;
    std::size_t i = 0;
    while (i < path.size() && i < stored.size() && path[i] == stored[i]) ++i;
    const auto describe = [&](const std::vector<cell_t>& p) {
        return std::to_string(p.size()) + " cells, " +
               (i < p.size() ? "there " + std::to_string(p[i]) : "ending before it");
    };
    throw Mismatch(step, "the path of net " + std::to_string(net) + " differs from position " +
                             std::to_string(i) + " on: stored " + describe(stored) + "; replayed " +
                             describe(path));
}

void verify(Engine& engine, const BatchDump& dump) {
    std::vector<int32_t> dist;
    std::size_t step = 0, next = 0;
    engine.beginBatch(pointersTo(dump.tasks));
    for (; !engine.batchDone(); ++step) {
        // the paths up to here are the stored ones, so there are as many steps
        const std::vector<AttachOutcome> outcomes = engine.attachStep(nullptr, [&] {
            engine.downloadDist(dist);
            const uint64_t hash = hashOf(dist), stored = dump.distHash.at(step);
            if (hash != stored)
                throw Mismatch(step,
                               "the hash of dist is " + hex(hash) + ", stored " + hex(stored));
        });
        for (const AttachOutcome& outcome : outcomes)
            requireSamePath(step, dump.tasks[outcome.task].net, dump.paths.at(next++),
                            outcome.path);
    }
    requireAllSteps(step, dump);
    std::fprintf(stderr, "verify: %zu attachment steps and %zu paths are as stored\n", step, next);
}

void checkCpu(Engine& engine, const BatchDump& dump) {
    const Clock::time_point start = Clock::now();
    const ref::BatchCheck check(dump.grid, dump.cost, dump.viaCost, dump.tasks, dump.rounds,
                                Engine::MAX_ROUNDS);
    std::vector<char> finished;
    for (const RerouteTask& task : dump.tasks) finished.push_back(task.terms.size() == 1);
    std::size_t step = 0, netSteps = 0;
    engine.beginBatch(pointersTo(dump.tasks));
    for (; !engine.batchDone(); ++step) {
        std::vector<int32_t> before, dist, prev;
        engine.downloadDist(before);
        const std::vector<AttachOutcome> outcomes = engine.attachStep(nullptr, [&] {
            engine.downloadDist(dist, prev);
            const std::optional<std::string> found =
                check.mismatch(finished, std::move(before), dist, prev);
            if (found) throw Mismatch(step, *found);
        });
        netSteps += outcomes.size();
        for (const AttachOutcome& outcome : outcomes)
            finished[outcome.task] = outcome.finished || outcome.stalled;
    }
    requireAllSteps(step, dump);
    std::fprintf(stderr,
                 "check-cpu: %zu net-steps in %zu attachment steps equal the reference (%.1f s)\n",
                 netSteps, step, millisSince(start) / 1e3);
}

// The JSON of the times. Each covers beginBatch to the end of the last attachment step.
std::string repeat(Engine& engine, const BatchDump& dump, int count) {
    const std::vector<const RerouteTask*> tasks = pointersTo(dump.tasks);
    std::vector<double> wall;
    std::size_t steps = 0;  // of each repetition
    engine.synchronize();
    for (int i = 0; i < count; ++i) {
        const Clock::time_point start = Clock::now();
        engine.beginBatch(tasks);
        for (steps = 0; !engine.batchDone(); ++steps) engine.attachStep();
        engine.synchronize();
        wall.push_back(millisSince(start));
        requireAllSteps(steps, dump);
    }
    double mean = 0, squares = 0;
    for (double t : wall) mean += t / count;
    for (double t : wall) squares += (t - mean) * (t - mean);
    std::string list;
    for (double t : wall) list += (list.empty() ? "" : ", ") + std::to_string(t);
    return "{\"wall_ms\": [" + list + "], \"mean_ms\": " + std::to_string(mean) +
           ", \"std_ms\": " + std::to_string(count > 1 ? std::sqrt(squares / (count - 1)) : 0) +
           ", \"attachments\": " + std::to_string(steps) +
           ", \"nets\": " + std::to_string(dump.tasks.size()) + "}\n";
}

void print(const std::string& json, const Options& given) {
    if (!given.count("--out")) {
        std::fputs(json.c_str(), stdout);
        if (std::fflush(stdout) != 0) throw std::runtime_error("stdout: write failed");
        return;
    }
    const std::string& path = given.at("--out");
    std::ofstream file(path, std::ios::trunc);
    file << json;
    file.close();
    if (!file) throw std::runtime_error(path + ": write failed");
}

}  // namespace

int runReplay(const Args& args) {
    const Options given = parseOptions(args, {"--dump"}, {"--repeat", "--gpu", "--out"},
                                       {"--verify", "--check-cpu"});
    const int count = intOption(given, "--repeat", 0, 1);
    if (!given.count("--verify") && !given.count("--check-cpu") && count == 0)
        throw UsageError("replay needs --verify, --check-cpu or --repeat");
    if (given.count("--out") && count == 0) throw UsageError("--out needs --repeat");
    const std::string& path = given.at("--dump");
    EngineConfig config;
    config.device = intOption(given, "--gpu", 0, 0);
    const BatchDump dump = readBatchDump(path);
    config.rounds = dump.rounds;
    try {
        Engine engine(dump.grid, config);
        const std::vector<int32_t> none(dump.grid.cells(), 0);
        engine.uploadDemand({none, none});
        engine.loadCosts(dump.cost, dump.viaCost);
        if (given.count("--verify")) verify(engine, dump);
        if (given.count("--check-cpu")) checkCpu(engine, dump);
        if (count > 0) print(repeat(engine, dump, count), given);
    } catch (const Mismatch& error) {
        std::fprintf(stderr, "scalable-gr: %s: %s\n", path.c_str(), error.what());
        return 1;
    } catch (const InternalError& error) {  // such as a prev chain that does not end
        std::fprintf(stderr, "scalable-gr: %s: %s\n", path.c_str(), error.what());
        return 1;
    } catch (const std::invalid_argument& error) {  // the engine rejects the grid or the batch
        throw std::runtime_error(path + ": " + error.what());
    }
    return 0;
}

}  // namespace sgr
