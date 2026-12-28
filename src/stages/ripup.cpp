#include "stages/ripup.h"

#include <algorithm>
#include <utility>

#include "core/route_graph.h"

namespace sgr {
namespace {

void sortUnique(std::vector<cell_t>& cells) {
    std::sort(cells.begin(), cells.end());
    cells.erase(std::unique(cells.begin(), cells.end()), cells.end());
}

// The overflow on the distinct wire edges of the route.
float wireExcess(const State& state, const NetRoute& route) {
    std::vector<cell_t> edges;
    for (std::size_t i = 0; i < route.wires.size(); i += 2)
        for (int k = 0; k < route.wires[i + 1]; ++k) edges.push_back(route.wires[i] + k);
    sortUnique(edges);
    float excess = 0;
    for (cell_t e : edges)
        excess += std::max(0.0f, wireDemand(state.snap, state.demand, e) - state.snap.capacity[e]);
    return excess;
}

Box boundingBox(const Grid& g, const std::vector<Terminal>& terms) {
    Box box{g.X, g.Y, -1, -1};
    for (const Terminal& term : terms)
        for (cell_t c : term.cells) {
            int l, x, y;
            g.xyz(c, l, x, y);
            box = {std::min(box.lx, x), std::min(box.ly, y), std::max(box.ux, x),
                   std::max(box.uy, y)};
        }
    return box;
}

}  // namespace

RipupResult ripupNetLevel(State& state) {
    const std::vector<char> overflow = overflowNets(state);
    RipupResult result;
    for (std::size_t n = 0; n < state.nets.size(); ++n) {
        const Net& net = state.nets[n];
        if (!overflow[n] || net.noroute) continue;
        RerouteTask task;
        task.net = static_cast<int>(n);
        for (const auto& pin : net.pins) {
            task.terms.push_back({pin});
            sortUnique(task.terms.back().cells);
        }
        task.box = task.ebox = boundingBox(state.snap.grid, task.terms);
        // every ovflBefore is taken before the first route is removed
        task.ovflBefore = wireExcess(state, net.route);
        result.tasks.push_back(std::move(task));
    }

    std::vector<NetRoute> ripped;
    ripped.reserve(result.tasks.size());
    for (const RerouteTask& task : result.tasks) {
        NetRoute& route = state.nets[task.net].route;
        applyRoute(state.demand, route, -1);
        for (std::size_t i = 0; i < route.wires.size(); i += 2)
            result.rippedWireEdges += route.wires[i + 1];
        result.rippedVias += static_cast<int64_t>(route.vias.size());
        ripped.push_back(std::move(route));
        route = {};
    }
    for (std::size_t i = 0; i < ripped.size(); ++i)
        result.tasks[i].ovflAfter = wireExcess(state, ripped[i]);
    return result;
}

std::vector<Terminal> terminalsOf(const Grid& g, const Net& net) {
    const RouteGraph graph = RouteGraph::build(g, net);
    const Components c = components(graph, std::vector<char>(graph.edges.size(), 1));
    // the graph's nodes are the route's cells and the access points, ascending
    std::vector<Terminal> terms(c.count);
    for (std::size_t n = 0; n < graph.cells.size(); ++n)
        terms[c.compOfNode[n]].cells.push_back(graph.cells[n]);
    std::sort(terms.begin(), terms.end(), [](const Terminal& a, const Terminal& b) {
        return a.cells.size() != b.cells.size() ? a.cells.size() > b.cells.size()
                                                : a.cells.front() < b.cells.front();
    });
    return terms;
}

void resetTerminals(RerouteTask& task, const Grid& g, const Net& net) {
    task.terms = terminalsOf(g, net);
    task.box = boundingBox(g, task.terms);
}

}  // namespace sgr
