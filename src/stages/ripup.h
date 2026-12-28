#pragma once

// Net-level rip-up and the terminals a rerouting task has to connect.

#include <cstdint>
#include <vector>

#include "core/state.h"

namespace sgr {

// The access points of a pin, or all cells of a kept piece of route; ascending
// and unique.
struct Terminal {
    std::vector<cell_t> cells;
};

struct RerouteTask {
    int net;
    std::vector<Terminal> terms;  // terms[0] is the initially routed set
    Box box;                      // of all terminal cells, in GCell x/y
    Box ebox;                     // box expanded, clipped to the layout
    int retries = 0;
    bool exclusive = false;  // the whole layout, in a batch of its own
    // Overflow on the net's wire edges before and after the rip-up stage.
    float ovflBefore = 0, ovflAfter = 0;
};

// Grows the box to cover the cells.
void cover(Box& box, const Grid& g, const std::vector<cell_t>& cells);
// Covers nothing yet.
inline Box emptyBox(const Grid& g) { return {g.X, g.Y, -1, -1}; }

struct RipupResult {
    std::vector<RerouteTask> tasks;  // ascending net id
    int64_t rippedWireEdges = 0, rippedVias = 0;
};

// The distinct wire edges of the route, ascending.
std::vector<cell_t> wireEdges(const NetRoute& route);

// The sum of max(0, demand - capacity) over the wire edges.
float wireExcess(const Snapshot& snap, const Demand& demand, const std::vector<cell_t>& edges);
// The overflow on the distinct wire edges of the route, under the state's demand.
float wireExcess(const State& state, const NetRoute& route);

// Removes the whole route of every overflowNets() net that is not noroute. The
// terminals are the pins in their original order and ebox is box.
RipupResult ripupNetLevel(State& state);

// Connected pieces of the net's current route and the pins on them; a pin no
// route touches is its own terminal. Most cells first, then lowest cell. A
// single terminal means the net is connected.
std::vector<Terminal> terminalsOf(const Grid& g, const Net& net);

// Makes terminalsOf(g, net) the terminals of the net's task, and box their box, which
// grows when the net was routed outside it. ebox stays.
void resetTerminals(RerouteTask& task, const Grid& g, const Net& net);

}  // namespace sgr
