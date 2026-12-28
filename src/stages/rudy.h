#pragma once

// Directional RUDY: the demand to expect once the ripped-up nets are routed again.

#include <vector>

#include "core/state.h"
#include "stages/ripup.h"

namespace sgr {

struct AnbeParams;  // stages/anbe.h

// The weight w_l of each layer: params.layerWeight, or by default 1 / the number of wiring
// layers of the same direction (0 for layer 0). Throws std::runtime_error if layerWeight
// has another length than the grid has layers.
std::vector<float> layerWeights(const Grid& g, const AnbeParams& params);

// L*N*N: the wire demand of the state, plus w_l / (width of the box across the layer's
// direction) for each task on every edge of a wiring layer with both ends in its box.
// 0 where there is no valid edge.
std::vector<float> expectedDemand(const State& postRipup, const std::vector<RerouteTask>& tasks,
                                  const AnbeParams& params);

}  // namespace sgr
