#pragma once

// Demand of a set of routes and GGR's usage and overflow definitions
// (InCellUsage.cuh and the markOverflow* kernels of GPURouter.cu).

#include <cstdint>
#include <vector>

#include "core/snapshot.h"

namespace sgr {

// wires[e] counts the uses of the edge e -> e + 1, vias[c] those of the via from
// cell c one layer up. L*N*N each.
struct Demand {
    std::vector<int32_t> wires, vias;
};

// Vias at cell c: to the layer above and from the one below.
int inCellViaUsage(const Grid& g, const Demand& d, cell_t c);
// Via pressure on the edge e -> e + 1; requires e % N + 1 < N.
float twoCellsViaUsage(const Grid& g, const Demand& d, cell_t e);
// Half of the wire usage on the two edges at cell c.
float inCellUsedArea(const Grid& g, const Demand& d, const float* fixed, cell_t c);

// 0 for the last slot of a row (e % N + 1 == N), which is not an edge.
float wireDemand(const Snapshot& s, const Demand& d, cell_t e);
bool wireOverflow(const Snapshot& s, const Demand& d, cell_t e);
// Of the via whose lower cell is `lower`; false on the top layer, which has none.
bool viaOverflow(const Snapshot& s, const Demand& d, cell_t lower);

}  // namespace sgr
