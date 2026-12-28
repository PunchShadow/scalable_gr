#pragma once

// Net boundaries: fixed padding and the expansion of a retry.

#include <vector>

#include "stages/ripup.h"

namespace sgr {

// ebox = box grown by k on all four sides, clipped to the layout.
void applyFixedPad(std::vector<RerouteTask>& tasks, const Grid& g, int k);

// Counts a retry and grows ebox by KAPPA on all four sides, clipped. After the
// third retry the task takes the whole layout and is routed alone.
void expandForRetry(RerouteTask& task, const Grid& g);

}  // namespace sgr
