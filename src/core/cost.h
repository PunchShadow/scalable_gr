#pragma once

#include <vector>

#include "core/snapshot.h"

namespace sgr {

// GGR's cost weights of one rip-up and reroute iteration.
struct CostParams {
    float logisticSlope, viaMultiplier, unitViaCost;
    std::vector<float> unitShortDiscounted;  // per layer
};

// The schedule of RouteForce.cpp:44-53 for iteration `iter` of `rrrIters`, counted
// from 1. Throws std::invalid_argument outside 1 <= iter <= rrrIters.
CostParams scheduleFor(const Snapshot& snapshot, int iter, int rrrIters);

}  // namespace sgr
