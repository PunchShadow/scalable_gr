#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/demand.h"

namespace sgr {

// A multiset of unit edges and vias.
struct NetRoute {
    std::vector<int32_t> wires;  // (start cell, length in unit edges) pairs
    std::vector<int32_t> vias;   // lower cell of each via
};

struct Net {
    int id;
    bool noroute;
    Box box;
    std::vector<std::vector<cell_t>> pins;  // access points of each pin
    NetRoute route;
};

// Adds `sign` to the demand of every unit edge and via of the route.
inline void applyRoute(Demand& d, const NetRoute& route, int sign) {
    for (std::size_t i = 0; i < route.wires.size(); i += 2)
        for (int k = 0; k < route.wires[i + 1]; ++k) d.wires[route.wires[i] + k] += sign;
    for (cell_t c : route.vias) d.vias[c] += sign;
}

}  // namespace sgr
