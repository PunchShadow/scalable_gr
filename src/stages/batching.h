#pragma once

// Batches of tasks whose boundaries do not share a cell.

#include <vector>

#include "stages/ripup.h"

namespace sgr {

// Task indices per batch, batches in creation order. Tasks are taken by
// descending ebox area (ties: larger net id first), each into the first batch
// whose boxes it does not overlap. Exclusive tasks follow, one batch each, by
// ascending net id. With cap > 0 a batch that has `cap` tasks takes no more; 0 means no
// limit. eboxes must lie inside the grid's X x Y.
std::vector<std::vector<int>> makeBatches(const std::vector<RerouteTask>& tasks, const Grid& grid,
                                          int cap = 0);

}  // namespace sgr
