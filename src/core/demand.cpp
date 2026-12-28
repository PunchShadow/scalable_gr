#include "core/demand.h"

#include <cmath>

namespace sgr {

int inCellViaUsage(const Grid& g, const Demand& d, cell_t c) {
    const int l = c / (g.N * g.N), across = c / g.N % g.N, along = c % g.N;
    int usage = 0;
    if (l + 1 < g.L) usage += d.vias[c];
    // the layer below has its two in-layer coordinates swapped
    if (l > 0) usage += d.vias[(l - 1) * g.N * g.N + along * g.N + across];
    return usage;
}

float twoCellsViaUsage(const Grid& g, const Demand& d, cell_t e) {
    // evaluated in double and then rounded, as in GGR
    return std::sqrt(0.5 * (inCellViaUsage(g, d, e) + inCellViaUsage(g, d, e + 1))) * 1.5;
}

float inCellUsedArea(const Grid& g, const Demand& d, const float* fixed, cell_t c) {
    float area = 0;
    if (c % g.N > 0) area += fixed[c - 1] + d.wires[c - 1];
    if (c % g.N + 1 < g.N) area += fixed[c] + d.wires[c];
    return area / 2;
}

float wireDemand(const Snapshot& s, const Demand& d, cell_t e) {
    if (e % s.grid.N + 1 >= s.grid.N) return 0;
    return d.wires[e] + s.fixedUsage[e] + twoCellsViaUsage(s.grid, d, e);
}

bool wireOverflow(const Snapshot& s, const Demand& d, cell_t e) {
    return e % s.grid.N + 1 < s.grid.N && wireDemand(s, d, e) > s.capacity[e];
}

bool viaOverflow(const Snapshot& s, const Demand& d, cell_t lower) {
    const Grid& g = s.grid;
    if (lower / (g.N * g.N) + 1 >= g.L) return false;
    const auto full = [&](cell_t c) {
        return inCellUsedArea(g, d, s.fixedUsage.data(), c) > s.capacity[c];
    };
    return full(lower) || full(g.up(lower));
}

}  // namespace sgr
