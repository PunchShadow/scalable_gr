// scalable-gr check: connectivity and demand consistency of a snapshot's initial
// routes, or of a solution for it.

#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "app/commands.h"
#include "core/route_graph.h"
#include "core/state.h"

namespace sgr {
namespace {

std::string idList(const std::vector<int>& ids) {
    std::string out = "[";
    for (std::size_t i = 0; i < ids.size(); ++i) out += (i ? ", " : "") + std::to_string(ids[i]);
    return out + "]";
}

}  // namespace

int runCheck(const Args& args) {
    const Options options = parseOptions(args, {"--snapshot"}, {"--solution", "--out"});
    State state = loadState(options.at("--snapshot"));
    const bool initial = !options.count("--solution");
    if (!initial) {
        const std::string& path = options.at("--solution");
        const Solution solution = readSolution(path);
        try {
            setRoutes(state, solution);
        } catch (const std::runtime_error& error) {
            throw std::runtime_error(path + ": " + error.what());
        }
    }

    const std::vector<char> overflow = overflowNets(state);
    std::vector<int> disconnected, overflowIds;
    int prFailed = 0;
    bool overflowMatches = true;
    for (const Net& net : state.nets) {
        if (overflow[net.id]) overflowIds.push_back(net.id);
        overflowMatches &= (overflow[net.id] != 0) == (state.snap.ovflNet[net.id] != 0);
        if (net.noroute) continue;
        prFailed += net.route.wires.empty() && net.route.vias.empty();
        // only nets marked as overflowing can be disconnected
        if (overflow[net.id] && !connected(state.snap.grid, net)) disconnected.push_back(net.id);
    }

    std::ostringstream json;
    json << "{\"disconnected\": " << idList(disconnected) << ", \"pr_failed_nets\": " << prFailed;
    if (initial) {
        const bool demandMatches =
            state.demand.wires == state.snap.wires && state.demand.vias == state.snap.vias;
        json << ", \"demand_matches_snapshot\": " << (demandMatches ? "true" : "false");
    }
    json << ", \"ovfl_nets\": " << idList(overflowIds);
    if (initial)
        json << ", \"ovfl_matches_snapshot\": " << (overflowMatches ? "true" : "false");
    json << "}\n";

    if (!options.count("--out")) {
        std::fputs(json.str().c_str(), stdout);
        if (std::fflush(stdout) != 0) throw std::runtime_error("stdout: write failed");
        return 0;
    }
    const std::string& path = options.at("--out");
    std::ofstream file(path, std::ios::trunc);
    file << json.str();
    file.close();
    if (!file) throw std::runtime_error(path + ": write failed");
    return 0;
}

}  // namespace sgr
