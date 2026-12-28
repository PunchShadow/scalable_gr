#pragma once

// Test-only helpers around State, RouteGraph and rerouting tasks.

#include <stdexcept>
#include <vector>

#include "core/route_graph.h"
#include "core/state.h"
#include "stages/ripup.h"
#include "synth.h"

namespace sgr {

inline State stateFromS1() { return makeState(makeS1()); }

// Index of the wire edge (not the via) with this key.
inline int edgeIndex(const RouteGraph& rg, cell_t key) {
    for (std::size_t i = 0; i < rg.edges.size(); ++i)
        if (!rg.edges[i].via && rg.edges[i].key == key) return static_cast<int>(i);
    throw std::out_of_range("no wire edge with this key");
}

// The demand of the nets' current routes, from scratch.
inline Demand rebuildDemand(const State& st) {
    Demand d{std::vector<int32_t>(st.snap.grid.cells()), std::vector<int32_t>(st.snap.grid.cells())};
    for (const Net& net : st.nets) applyRoute(d, net.route, +1);
    return d;
}

inline std::vector<int> netIds(const std::vector<RerouteTask>& tasks) {
    std::vector<int> ids;
    for (const RerouteTask& t : tasks) ids.push_back(t.net);
    return ids;
}

inline const RerouteTask& taskOf(const RipupResult& r, int net) {
    for (const RerouteTask& t : r.tasks)
        if (t.net == net) return t;
    throw std::out_of_range("no task for this net");
}

inline bool sameBox(const Box& a, const Box& b) {
    return a.lx == b.lx && a.ly == b.ly && a.ux == b.ux && a.uy == b.uy;
}

}  // namespace sgr
