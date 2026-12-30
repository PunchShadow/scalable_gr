// scalable-gr ripup-check: one rip-up pass on a snapshot's initial routes, without
// rerouting. Prints its size and time, and whether the demand it leaves is that of the
// remaining routes; exits with 1 if not. The options are those of `route`, but the pass is
// edge unless --ripup says otherwise.

#include <chrono>
#include <cstdio>
#include <stdexcept>

#include "app/commands.h"
#include "core/state.h"
#include "stages/ripup_stage.h"

namespace sgr {

int runRipupCheck(const Args& args) {
    const Options given =
        parseOptions(args, {"--snapshot"}, {"--ripup", "--eligible", "--sr-order"});
    RipupOptions options;
    options.ripup = "edge";
    for (const auto& [name, value] : {std::pair{"--ripup", &options.ripup},
                                      {"--eligible", &options.eligible},
                                      {"--sr-order", &options.srOrder}})
        if (given.count(name)) *value = given.at(name);
    try {
        checkRipupOptions(options, given.count("--eligible") > 0);
    } catch (const std::invalid_argument& error) {
        throw UsageError(error.what());
    }
    State state = loadState(given.at("--snapshot"));

    const auto start = std::chrono::steady_clock::now();
    const RipupResult result = ripUp(state, options);
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

    const Demand rebuilt = demandOf(state.snap.grid, state.nets);
    const bool matches =
        rebuilt.wires == state.demand.wires && rebuilt.vias == state.demand.vias;
    std::size_t terminals = 0;
    for (const RerouteTask& task : result.tasks) terminals += task.terms.size();

    const std::string order =
        options.ripup == "edge" ? "\"" + options.srOrder + "\"" : std::string("null");
    std::printf("{\"ripup\": \"%s\", \"eligible\": \"%s\", \"sr_order\": %s, "
                "\"candidates\": %lld, \"changed\": %lld, \"tasks\": %zu, \"terminals\": %zu, "
                "\"wire_edges_ripped\": %lld, \"vias_ripped\": %lld, \"ripup_s\": %f, "
                "\"demand_matches_routes\": %s}\n",
                options.ripup.c_str(), eligibleOf(options).c_str(), order.c_str(),
                static_cast<long long>(result.candidates),
                static_cast<long long>(result.changed), result.tasks.size(), terminals,
                static_cast<long long>(result.rippedWireEdges),
                static_cast<long long>(result.rippedVias), seconds, matches ? "true" : "false");
    if (std::fflush(stdout) != 0) throw std::runtime_error("stdout: write failed");
    return matches ? 0 : 1;
}

}  // namespace sgr
