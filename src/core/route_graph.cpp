#include "core/route_graph.h"

#include <algorithm>
#include <numeric>
#include <utility>

namespace sgr {

RouteGraph RouteGraph::build(const Grid& g, const Net& net) {
    std::vector<cell_t> wireKeys, viaKeys = net.route.vias;
    for (std::size_t i = 0; i < net.route.wires.size(); i += 2)
        for (int k = 0; k < net.route.wires[i + 1]; ++k)
            wireKeys.push_back(net.route.wires[i] + k);
    std::sort(wireKeys.begin(), wireKeys.end());
    std::sort(viaKeys.begin(), viaKeys.end());

    RouteGraph rg;
    // the far end of each edge, resolved to node indices once all cells are known
    std::vector<cell_t> ends;
    const auto collect = [&](const std::vector<cell_t>& keys, bool via) {
        for (std::size_t i = 0, j = 0; i < keys.size(); i = j) {
            while (j < keys.size() && keys[j] == keys[i]) ++j;
            const cell_t key = keys[i], end = via ? g.up(key) : key + 1;
            rg.edges.push_back({0, 0, key, via, static_cast<int>(j - i)});
            ends.push_back(end);
            rg.cells.push_back(key);
            rg.cells.push_back(end);
        }
    };
    collect(wireKeys, false);
    collect(viaKeys, true);
    for (const auto& pin : net.pins) rg.cells.insert(rg.cells.end(), pin.begin(), pin.end());
    std::sort(rg.cells.begin(), rg.cells.end());
    rg.cells.erase(std::unique(rg.cells.begin(), rg.cells.end()), rg.cells.end());

    const auto node = [&](cell_t c) {
        return static_cast<int>(std::lower_bound(rg.cells.begin(), rg.cells.end(), c) -
                                rg.cells.begin());
    };
    rg.adj.resize(rg.cells.size());
    for (std::size_t i = 0; i < rg.edges.size(); ++i) {
        Edge& e = rg.edges[i];
        e.u = node(e.key);
        e.v = node(ends[i]);
        rg.adj[e.u].push_back(static_cast<int>(i));
        rg.adj[e.v].push_back(static_cast<int>(i));
    }
    rg.pinOfNode.assign(rg.cells.size(), -1);
    rg.pinNodes.resize(net.pins.size());
    for (std::size_t p = 0; p < net.pins.size(); ++p)
        for (cell_t c : net.pins[p]) {
            const int n = node(c);
            rg.pinNodes[p].push_back(n);
            if (rg.pinOfNode[n] < 0) rg.pinOfNode[n] = static_cast<int>(p);
        }
    return rg;
}

NetRoute RouteGraph::toRoute(const std::vector<char>& alive) const {
    NetRoute route;
    std::vector<std::pair<cell_t, int>> wires, segments;  // (key, mult), (start, length)
    for (std::size_t i = 0; i < edges.size(); ++i) {
        const Edge& e = edges[i];
        if (!alive[i]) continue;
        if (e.via)
            route.vias.insert(route.vias.end(), e.mult, e.key);
        else
            wires.emplace_back(e.key, e.mult);
    }
    // Copy number `level` of the route holds the edges used at least that often;
    // its segments are the runs of consecutive keys. An edge key is never the
    // last slot of its row, so a run cannot continue into the next row.
    for (int level = 1;; ++level) {
        const std::size_t before = segments.size();
        cell_t next = -1;
        for (const auto& [key, mult] : wires) {
            if (mult < level) continue;
            if (key == next)
                ++segments.back().second;
            else
                segments.emplace_back(key, 1);
            next = key + 1;
        }
        if (segments.size() == before) break;
    }
    std::sort(segments.begin(), segments.end());
    for (const auto& [start, length] : segments) {
        route.wires.push_back(start);
        route.wires.push_back(length);
    }
    return route;
}

Components components(const RouteGraph& graph, const std::vector<char>& alive) {
    std::vector<int> parent(graph.cells.size());
    std::iota(parent.begin(), parent.end(), 0);
    const auto find = [&](int n) {
        while (parent[n] != n) n = parent[n] = parent[parent[n]];
        return n;
    };
    const auto unite = [&](int a, int b) { parent[find(a)] = find(b); };

    for (std::size_t i = 0; i < graph.edges.size(); ++i)
        if (alive[i]) unite(graph.edges[i].u, graph.edges[i].v);
    for (const auto& nodes : graph.pinNodes)
        for (std::size_t i = 1; i < nodes.size(); ++i) unite(nodes[0], nodes[i]);

    Components c{std::vector<int>(graph.cells.size()), {}, 0};
    std::vector<int> label(graph.cells.size(), -1);  // of each root, in node order
    for (std::size_t n = 0; n < graph.cells.size(); ++n) {
        const int root = find(static_cast<int>(n));
        if (label[root] < 0) label[root] = c.count++;
        c.compOfNode[n] = label[root];
    }
    c.compOfPin.reserve(graph.pinNodes.size());
    for (const auto& nodes : graph.pinNodes)
        c.compOfPin.push_back(nodes.empty() ? -1 : c.compOfNode[nodes[0]]);
    return c;
}

bool connected(const Grid& g, const Net& net) {
    const RouteGraph graph = RouteGraph::build(g, net);
    const Components c = components(graph, std::vector<char>(graph.edges.size(), 1));
    return std::adjacent_find(c.compOfPin.begin(), c.compOfPin.end(), std::not_equal_to<>()) ==
           c.compOfPin.end();
}

}  // namespace sgr
