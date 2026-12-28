#pragma once

// Batches of tasks whose boundaries do not share a cell.

#include <vector>

#include "stages/ripup.h"

namespace sgr {

// Task indices per batch, batches in creation order. Tasks are taken by
// descending ebox area (ties: larger net id first), each into the first batch
// whose boxes it does not overlap. Exclusive tasks follow, one batch each, by
// ascending net id. eboxes must have non-negative coordinates.
std::vector<std::vector<int>> makeBatches(const std::vector<RerouteTask>& tasks);

}  // namespace sgr
