#pragma once

#include <string>
#include <vector>

#include "core/net.h"
#include "core/snapshot.h"

namespace sgr {

// A snapshot's design with the current routes and their demand.
struct State {
    Snapshot snap;  // as read; its routes and demand stay the initial ones
    Demand demand;  // of nets[].route
    std::vector<Net> nets;
};

// Nets and demand from the snapshot's initial routes. Throws std::runtime_error
// when the snapshot is inconsistent.
State makeState(Snapshot snapshot);
// makeState(readSnapshot(path)); errors name the file.
State loadState(const std::string& snapshotPath);
// Replaces every route by the solution's and rebuilds the demand. Throws
// std::runtime_error, leaving `state` unchanged, when the solution does not fit.
void setRoutes(State& state, const Solution& solution);

// The demand of the nets' routes, from scratch.
Demand demandOf(const Grid& g, const std::vector<Net>& nets);

// Per net: the route uses an overflowed wire edge or via, or the net needs a
// route and its pins are not all connected.
std::vector<char> overflowNets(const State& state);
Solution toSolution(const State& state, const std::string& router, const std::string& variant);

}  // namespace sgr
