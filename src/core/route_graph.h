#pragma once

// One net's route as a graph, for connectivity and for re-encoding a part of it.
// Building one costs O(k log k) in the net's route size k.

#include <vector>

#include "core/net.h"

namespace sgr {

struct RouteGraph {
    struct Edge {
        int u, v;    // node indices; u is the cell `key`
        cell_t key;  // start cell of a wire edge, lower cell of a via
        bool via;
        int mult;    // times the route uses it
    };
    std::vector<cell_t> cells;              // cell of each node, ascending
    std::vector<Edge> edges;                // wire edges, then vias, each by ascending key
    std::vector<std::vector<int>> adj;      // edge indices at each node
    std::vector<int> pinOfNode;             // first pin with this access point, -1 for none
    std::vector<std::vector<int>> pinNodes; // access point nodes of each pin (pins may share)

    // Nodes are the cells the route touches and all access points.
    static RouteGraph build(const Grid& g, const Net& net);
    // The edges with alive[i] != 0 as maximal straight segments, repeated by
    // multiplicity, by ascending start (then length); vias ascending.
    NetRoute toRoute(const std::vector<char>& alive) const;
};

struct Components {
    std::vector<int> compOfNode;
    std::vector<int> compOfPin;  // -1 for a pin without access points
    int count;
};

// `alive` has one flag per edge. Access points of one pin count as connected.
Components components(const RouteGraph& graph, const std::vector<char>& alive);
// All pins of the net are in one component.
bool connected(const Grid& g, const Net& net);

}  // namespace sgr
