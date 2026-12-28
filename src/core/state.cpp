#include "core/state.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

#include "core/route_graph.h"

namespace sgr {
namespace {

void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string("inconsistent input: ") + what);
}

// CSR offsets: `rows` + 1 ascending values from 0 to `items`.
void checkOffsets(const std::vector<int32_t>& off, std::size_t rows, std::size_t items,
                  const char* what) {
    require(off.size() == rows + 1 && off.front() == 0 && std::is_sorted(off.begin(), off.end()) &&
                static_cast<std::size_t>(off.back()) == items,
            what);
}

std::vector<NetRoute> readRoutes(const Grid& g, std::size_t nets,
                                 const std::vector<int32_t>& wireOff,
                                 const std::vector<int32_t>& wireSeg,
                                 const std::vector<int32_t>& viaOff,
                                 const std::vector<int32_t>& viaCell) {
    require(wireSeg.size() % 2 == 0, "wire_seg holds pairs");
    checkOffsets(wireOff, nets, wireSeg.size() / 2, "net_wire_off");
    checkOffsets(viaOff, nets, viaCell.size(), "net_via_off");
    for (std::size_t i = 0; i < wireSeg.size(); i += 2) {
        const cell_t start = wireSeg[i];
        const int length = wireSeg[i + 1];
        require(g.validEdge(start) && length > 0 &&
                    length < g.alongLen(start / (g.N * g.N)) - start % g.N,
                "a wire segment leaves the grid");
    }
    for (cell_t c : viaCell) require(c >= 0 && c < (g.L - 1) * g.N * g.N, "a via leaves the grid");

    std::vector<NetRoute> routes(nets);
    for (std::size_t n = 0; n < nets; ++n) {
        routes[n].wires.assign(wireSeg.begin() + 2 * std::size_t(wireOff[n]),
                               wireSeg.begin() + 2 * std::size_t(wireOff[n + 1]));
        routes[n].vias.assign(viaCell.begin() + viaOff[n], viaCell.begin() + viaOff[n + 1]);
    }
    return routes;
}

void installRoutes(State& st, std::vector<NetRoute> routes) {
    for (std::size_t n = 0; n < routes.size(); ++n) st.nets[n].route = std::move(routes[n]);
    st.demand = demandOf(st.snap.grid, st.nets);
}

}  // namespace

Demand demandOf(const Grid& g, const std::vector<Net>& nets) {
    const std::size_t cells = g.cells();
    Demand demand{std::vector<int32_t>(cells), std::vector<int32_t>(cells)};
    for (const Net& net : nets) applyRoute(demand, net.route, +1);
    return demand;
}

State makeState(Snapshot snapshot) {
    State st;
    st.snap = std::move(snapshot);
    const Snapshot& s = st.snap;
    const Grid& g = s.grid;

    require(g.L > 0 && g.N > 0 && g.X > 0 && g.X <= g.N && g.Y > 0 && g.Y <= g.N &&
                int64_t(g.L) * g.N * g.N <= INT32_MAX,
            "grid dimensions");
    const std::size_t cells = g.cells();
    for (const auto* v : {&s.capacity, &s.wireDist, &s.fixedLength, &s.fixedUsage})
        require(v->size() == cells, "an array of the grid does not have L*N*N entries");
    require(s.wires.size() == cells && s.vias.size() == cells, "wires and vias need L*N*N entries");

    const std::size_t nets = s.netNoroute.size();
    require(s.netBox.size() == 4 * nets && s.ovflNet.size() == nets,
            "per-net arrays differ in length");
    require(!s.pinApOff.empty(), "pin_ap_off");
    const std::size_t pins = s.pinApOff.size() - 1;
    checkOffsets(s.netPinOff, nets, pins, "net_pin_off");
    checkOffsets(s.pinApOff, pins, s.apCell.size(), "pin_ap_off");
    require(std::adjacent_find(s.pinApOff.begin(), s.pinApOff.end()) == s.pinApOff.end(),
            "a pin has no access point");
    for (cell_t c : s.apCell) require(c >= 0 && std::size_t(c) < cells, "an access point is off the grid");

    st.nets.resize(nets);
    for (std::size_t n = 0; n < nets; ++n) {
        Net& net = st.nets[n];
        net.id = static_cast<int>(n);
        net.noroute = s.netNoroute[n] != 0;
        net.box = {s.netBox[4 * n], s.netBox[4 * n + 1], s.netBox[4 * n + 2], s.netBox[4 * n + 3]};
        for (int p = s.netPinOff[n]; p < s.netPinOff[n + 1]; ++p)
            net.pins.emplace_back(s.apCell.begin() + s.pinApOff[p],
                                  s.apCell.begin() + s.pinApOff[p + 1]);
    }
    installRoutes(st, readRoutes(g, nets, s.netWireOff, s.wireSeg, s.netViaOff, s.viaCell));
    return st;
}

State loadState(const std::string& snapshotPath) {
    Snapshot snapshot = readSnapshot(snapshotPath);  // its errors name the file already
    try {
        return makeState(std::move(snapshot));
    } catch (const std::runtime_error& error) {
        throw std::runtime_error(snapshotPath + ": " + error.what());
    }
}

void setRoutes(State& state, const Solution& solution) {
    installRoutes(state, readRoutes(state.snap.grid, state.nets.size(), solution.netWireOff,
                                    solution.wireSeg, solution.netViaOff, solution.viaCell));
}

std::vector<char> overflowNets(const State& state) {
    const Snapshot& s = state.snap;
    const auto usesOverflow = [&](const NetRoute& route) {
        for (std::size_t i = 0; i < route.wires.size(); i += 2)
            for (int k = 0; k < route.wires[i + 1]; ++k)
                if (wireOverflow(s, state.demand, route.wires[i] + k)) return true;
        for (cell_t c : route.vias)
            if (viaOverflow(s, state.demand, c)) return true;
        return false;
    };
    std::vector<char> result(state.nets.size());
    for (std::size_t n = 0; n < state.nets.size(); ++n) {
        const Net& net = state.nets[n];
        result[n] = usesOverflow(net.route) || (!net.noroute && !connected(s.grid, net));
    }
    return result;
}

Solution toSolution(const State& state, const std::string& router, const std::string& variant) {
    Solution sol;
    sol.design = state.snap.design;
    sol.router = router;
    sol.variant = variant;
    sol.netWireOff = {0};
    sol.netViaOff = {0};
    for (const Net& net : state.nets) {
        sol.wireSeg.insert(sol.wireSeg.end(), net.route.wires.begin(), net.route.wires.end());
        sol.viaCell.insert(sol.viaCell.end(), net.route.vias.begin(), net.route.vias.end());
        sol.netWireOff.push_back(static_cast<int32_t>(sol.wireSeg.size() / 2));
        sol.netViaOff.push_back(static_cast<int32_t>(sol.viaCell.size()));
    }
    return sol;
}

}  // namespace sgr
