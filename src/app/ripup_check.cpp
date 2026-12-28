// scalable-gr ripup-check: one rip-up pass on a snapshot's initial routes, without
// rerouting. Prints its size and time, and whether the demand it leaves is that of the
// remaining routes.

#include <chrono>
#include <cstdio>
#include <stdexcept>

#include "app/commands.h"
#include "core/state.h"
#include "stages/ripup.h"
#include "stages/sr.h"

namespace sgr {

int runRipupCheck(const Args& args) {
    const Options given = parseOptions(args, {"--snapshot"}, {"--ripup"});
    const std::string level = given.count("--ripup") ? given.at("--ripup") : "edge";
    if (level != "net" && level != "edge") throw UsageError("--ripup must be net or edge");
    State state = loadState(given.at("--snapshot"));

    const auto start = std::chrono::steady_clock::now();
    const RipupResult result =
        level == "edge" ? ripupEdgeLevel(state, SrParams{}) : ripupNetLevel(state);
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

    const std::size_t cells = state.snap.grid.cells();
    Demand rebuilt{std::vector<int32_t>(cells), std::vector<int32_t>(cells)};
    for (const Net& net : state.nets) applyRoute(rebuilt, net.route, +1);
    const bool matches =
        rebuilt.wires == state.demand.wires && rebuilt.vias == state.demand.vias;
    std::size_t terminals = 0;
    for (const RerouteTask& task : result.tasks) terminals += task.terms.size();

    std::printf("{\"ripup\": \"%s\", \"tasks\": %zu, \"terminals\": %zu, "
                "\"wire_edges_ripped\": %lld, \"vias_ripped\": %lld, \"ripup_s\": %f, "
                "\"demand_matches_routes\": %s}\n",
                level.c_str(), result.tasks.size(), terminals,
                static_cast<long long>(result.rippedWireEdges),
                static_cast<long long>(result.rippedVias), seconds, matches ? "true" : "false");
    if (std::fflush(stdout) != 0) throw std::runtime_error("stdout: write failed");
    return 0;
}

}  // namespace sgr
