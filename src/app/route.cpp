// scalable-gr route: rip-up and reroute from a snapshot; writes DIR/solution.sol,
// DIR/summary.json and the trace files and batch dumps of runRouter.

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <system_error>
#include <utility>
#include <vector>

#include "app/commands.h"
#include "app/router.h"
#include "core/error.h"

namespace sgr {
namespace {

// A list of RR:B, both integers of at least 0, "first" and "largest".
void setDumpBatches(RouterOptions& o, const std::string& text) {
    const char *at = text.data(), *end = at + text.size();
    const auto number = [&](int& value) {
        const auto [stop, error] = std::from_chars(at, end, value);
        at = stop;
        return error == std::errc() && value >= 0;
    };
    const auto skip = [&](char c) {
        const bool found = at != end && *at == c;
        at += found;
        return found;
    };
    const auto word = [&](const std::string& name) {
        const bool found = std::string(at, std::find(at, end, ',')) == name;
        if (found) at += name.size();
        return found;
    };
    const UsageError error("--dump-batch must be a list of RR:B, first or largest: X,X,...");
    do {
        if (word("first")) {
            o.dumpBatches.emplace_back(1, 0);
            continue;
        }
        if (word("largest")) {
            o.dumpLargest = true;
            continue;
        }
        std::pair<int, int> batch;
        if (!number(batch.first) || !skip(':') || !number(batch.second)) throw error;
        o.dumpBatches.push_back(batch);
    } while (skip(','));
    if (at != end) throw error;
}

RouterOptions routerOptions(const Options& given) {
    RouterOptions o;
    const auto text = [&](const char* name, std::string& value) {
        if (given.count(name)) value = given.at(name);
    };
    text("--ripup", o.ripup);
    text("--eligible", o.eligible);
    text("--sr-order", o.srOrder);
    text("--boundary", o.boundary);
    text("--mode", o.mode);
    text("--batch-order", o.batchOrder);
    text("--out", o.outDir);
    text("--run-id", o.runId);
    text("--variant", o.variant);
    text("--anbe-params", o.anbeParams);
    o.rrrIters = intOption(given, "--rrr-iters", o.rrrIters, 1);
    o.converge = given.count("--rounds") && given.at("--rounds") == "converge";
    if (!o.converge) {
        try {
            o.rounds = intOption(given, "--rounds", o.rounds, 1);
        } catch (const UsageError&) {
            throw UsageError("--rounds must be an integer of at least 1, or converge");
        }
    }
    o.batchCap = intOption(given, "--batch-cap", o.batchCap, 0);
    o.gpu = intOption(given, "--gpu", o.gpu, 0);
    if (given.count("--dump-batch")) setDumpBatches(o, given.at("--dump-batch"));
    try {
        checkRipupOptions({o.ripup, o.eligible, o.srOrder}, given.count("--eligible") > 0);
        checkOptions(o);
    } catch (const std::invalid_argument& error) {
        throw UsageError(error.what());
    }
    return o;
}

}  // namespace

int runRoute(const Args& args) {
    const Options given =
        parseOptions(args, {"--snapshot", "--out"},
                     {"--ripup", "--eligible", "--sr-order", "--boundary", "--rrr-iters",
                      "--rounds", "--mode", "--gpu", "--run-id", "--variant", "--anbe-params",
                      "--dump-batch", "--batch-cap", "--batch-order"});
    const RouterOptions options = routerOptions(given);
    State state = loadState(given.at("--snapshot"));
    // before the long part, to fail early
    const std::filesystem::path dir = options.outDir;
    std::filesystem::create_directories(dir);

    RouterSummary summary;
    try {
        summary = runRouter(state, options);
    } catch (const InternalError& error) {
        std::fprintf(stderr, "scalable-gr: %s\n", error.what());
        return 4;
    }
    writeSolution((dir / "solution.sol").string(), toSolution(state, "scalable-gr", options.variant));
    const std::string path = (dir / "summary.json").string();
    std::ofstream file(path, std::ios::trunc);
    file << toJson(summary);
    file.close();
    if (!file) throw std::runtime_error(path + ": write failed");

    if (summary.failed_nets == 0) return 0;
    std::fprintf(stderr, "scalable-gr: %lld nets are left unconnected\n",
                 static_cast<long long>(summary.failed_nets));
    return 3;
}

}  // namespace sgr
