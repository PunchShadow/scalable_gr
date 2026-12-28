#include "stages/sr.h"

#include <algorithm>
#include <cmath>
#include <queue>
#include <utility>

#include "core/route_graph.h"
#include "stages/percentile.h"

namespace sgr {
namespace {

constexpr float MIN_CAPACITY = 0.01f;  // an edge with less has no room at all

// What the pass knows about a net it may change. All of it is proportional to the route.
struct NetWork {
    int net;
    RouteGraph graph;  // of the route at the start
    std::vector<char> alive;
    std::vector<int> wiresOnLayer;  // alive wire edges
    std::vector<double> p90;        // by layer, -1 until needed
    Box pins;                       // of all access points
    double tau, penalty;
    float ovflBefore;
    bool touched = false;
};

Box pinBox(const Grid& g, const Net& net) {
    Box box = emptyBox(g);
    for (const auto& pin : net.pins) cover(box, g, pin);
    return box;
}

double tauOf(const Net& net, const Box& box) {
    if (net.pins.size() != 2) return 1.0;
    return box.lx == box.ux || box.ly == box.uy ? 0.2 : 0.5;
}

NetWork makeWork(const State& state, const Net& net, const SrParams& params) {
    const Grid& g = state.snap.grid;
    NetWork w{};
    w.net = net.id;
    w.graph = RouteGraph::build(g, net);
    w.alive.assign(w.graph.edges.size(), 1);
    w.wiresOnLayer.assign(g.L, 0);
    for (const RouteGraph::Edge& e : w.graph.edges)
        if (!e.via) ++w.wiresOnLayer[e.key / (g.N * g.N)];
    w.p90.assign(g.L, -1.0);
    w.pins = pinBox(g, net);
    w.tau = tauOf(net, w.pins);
    const int hpwl = w.pins.ux - w.pins.lx + w.pins.uy - w.pins.ly;
    w.penalty = std::exp(-double(params.delta) / (0.1 * std::max(1, hpwl)));
    w.ovflBefore = wireExcess(state, net.route);
    return w;
}

// Free share of an edge's capacity under the current demand.
double availability(const State& state, cell_t e) {
    const double c = state.snap.capacity[e];
    if (c < MIN_CAPACITY) return 0;
    return std::clamp((c - wireDemand(state.snap, state.demand, e)) / c, 0.0, 1.0);
}

// Mean availability of the edge and its three neighbours on either side, as far as they
// lie in the layout.
double parallelRoom(const State& state, cell_t e) {
    const Grid& g = state.snap.grid;
    const int l = e / (g.N * g.N), across = e / g.N % g.N;
    double sum = 0;
    int count = 0;
    for (int k = -3; k <= 3; ++k) {
        if (across + k < 0 || across + k >= g.acrossLen(l)) continue;
        sum += availability(state, e + k * g.N);
        ++count;
    }
    return sum / count;
}

// Mean availability of the edges that start in the 3 x 3 GCells around that of `e`, on the
// best layer of the other direction without a wire of the net.
double perpendicularRoom(const State& state, const NetWork& w, cell_t e) {
    const Grid& g = state.snap.grid;
    int layer, x, y;
    g.xyz(e, layer, x, y);
    double best = 0;
    for (int l = 1; l < g.L; ++l) {
        if (g.vertical(l) == g.vertical(layer) || w.wiresOnLayer[l] > 0) continue;
        double sum = 0;
        int count = 0;
        for (int i = std::max(x - 1, 0); i <= std::min(x + 1, g.X - 1); ++i)
            for (int j = std::max(y - 1, 0); j <= std::min(y + 1, g.Y - 1); ++j) {
                const cell_t c = g.idx(l, i, j);
                if (!g.validEdge(c)) continue;
                sum += availability(state, c);
                ++count;
            }
        if (count > 0) best = std::max(best, sum / count);
    }
    return best;
}

// The 90th percentile (nearest rank) of min(1, demand / capacity) over the edges of layer
// l with both ends in `box`; 1 if there are none with capacity.
double p90Utilisation(const State& state, const Box& box, int l, std::vector<float>& scratch) {
    const Grid& g = state.snap.grid;
    const bool vertical = g.vertical(l);
    const int from = vertical ? box.ly : box.lx, to = vertical ? box.uy : box.ux;
    const int first = vertical ? box.lx : box.ly, last = vertical ? box.ux : box.uy;
    scratch.clear();
    for (int across = first; across <= last; ++across) {
        const cell_t row = (l * g.N + across) * g.N;
        for (cell_t e = row + from; e < row + to; ++e) {
            const float c = state.snap.capacity[e];
            if (c >= MIN_CAPACITY)
                scratch.push_back(std::min(1.0f, wireDemand(state.snap, state.demand, e) / c));
        }
    }
    return scratch.empty() ? 1 : percentile(scratch, 0.9f);
}

// Needs w.p90 of the edge's layer. All other terms use the current demand.
SrScore scoreOf(const State& state, const NetWork& w, cell_t e, const SrParams& params) {
    const Grid& g = state.snap.grid;
    SrScore s;
    const float limit = params.ut * state.snap.capacity[e];
    s.relief = std::max(0.0, double(wireDemand(state.snap, state.demand, e)) - double(limit));
    if (s.relief == 0) return s;  // the other terms cannot matter
    s.tau = w.tau;
    s.parallel = 0.5 * parallelRoom(state, e) + 0.5 * (1 - w.p90[e / (g.N * g.N)]);
    s.perpendicular = perpendicularRoom(state, w, e);
    s.feasibility = params.wTau * s.tau + params.wPar * s.parallel + params.wPerp * s.perpendicular;
    s.penalty = w.penalty;
    s.total = s.relief * s.feasibility * s.penalty;
    return s;
}

struct Candidate {
    double score;
    int work;  // index of the NetWork; these ascend with the net id
    int edge;  // index in its graph; wire edges ascend with their cell
};

// Orders the heap: the highest score on top, then the lowest net, then the lowest edge.
struct Later {
    bool operator()(const Candidate& a, const Candidate& b) const {
        if (a.score != b.score) return a.score < b.score;
        return a.work != b.work ? a.work > b.work : a.edge > b.edge;
    }
};

class EdgeRipup {
public:
    EdgeRipup(State& state, RipupResult& result) : state_(state), result_(result) {}

    // Removes the edge and, from both of its ends, what the removal leaves without use.
    // Overflow is judged by the demand of the moment, after all removals so far.
    void rip(NetWork& w, int edge) {
        const RouteGraph& graph = w.graph;
        remove(w, edge);
        nodes_ = {graph.edges[edge].v, graph.edges[edge].u};  // a stack: u with all behind it first
        while (!nodes_.empty()) {
            const int node = nodes_.back();
            nodes_.pop_back();
            if (graph.pinOfNode[node] >= 0) continue;
            left_.clear();
            for (int e : graph.adj[node])
                if (w.alive[e]) left_.push_back(e);
            // the inner node of a branch has one edge left; a Steiner point has more and
            // stays if two of them are free of overflow
            if (left_.size() > 1 && std::count_if(left_.begin(), left_.end(), [&](int e) {
                    return !overflowed(graph.edges[e]);
                }) > 1)
                continue;
            for (int e : left_) remove(w, e);
            for (auto e = left_.rbegin(); e != left_.rend(); ++e)
                nodes_.push_back(graph.edges[*e].u == node ? graph.edges[*e].v : graph.edges[*e].u);
        }
        if (!w.touched) removeInPinVias(w);
        w.touched = true;
    }

private:
    // Removes the vias that join two access points of one pin. The walk above never gets to
    // them, as it stops at the pin, but the access points are one terminal without them.
    // Project decision, to treat a pin's redundant stack of vias as net-level rip-up does;
    // the paper does not discuss it. It is done at the first change of a net, so that the
    // scores that follow see the relief.
    void removeInPinVias(NetWork& w) {
        const RouteGraph& graph = w.graph;
        for (const std::vector<int>& pin : graph.pinNodes)
            for (int node : pin)
                for (int e : graph.adj[node]) {
                    const RouteGraph::Edge& edge = graph.edges[e];
                    if (w.alive[e] && edge.via && edge.u == node &&
                        std::find(pin.begin(), pin.end(), edge.v) != pin.end())
                        remove(w, e);
                }
    }

    bool overflowed(const RouteGraph::Edge& e) const {
        return e.via ? viaOverflow(state_.snap, state_.demand, e.key)
                     : wireOverflow(state_.snap, state_.demand, e.key);
    }

    // All copies go at once if the route uses the edge several times: one copy left behind
    // would keep the net on the edge and connect what the removal is to separate.
    void remove(NetWork& w, int edge) {
        const RouteGraph::Edge& e = w.graph.edges[edge];
        w.alive[edge] = 0;
        if (e.via) {
            state_.demand.vias[e.key] -= e.mult;
            result_.rippedVias += e.mult;
        } else {
            const Grid& g = state_.snap.grid;
            state_.demand.wires[e.key] -= e.mult;
            result_.rippedWireEdges += e.mult;
            --w.wiresOnLayer[e.key / (g.N * g.N)];
        }
    }

    State& state_;
    RipupResult& result_;
    std::vector<int> nodes_, left_;
};

bool usesOverflowedWire(const State& state, const NetRoute& route) {
    for (std::size_t i = 0; i < route.wires.size(); i += 2)
        for (int k = 0; k < route.wires[i + 1]; ++k)
            if (wireOverflow(state.snap, state.demand, route.wires[i] + k)) return true;
    return false;
}

}  // namespace

SrScore srScore(const State& state, int net, cell_t e, const SrParams& params) {
    NetWork w = makeWork(state, state.nets[net], params);
    const int layer = e / (state.snap.grid.N * state.snap.grid.N);
    std::vector<float> scratch;
    w.p90[layer] = p90Utilisation(state, w.pins, layer, scratch);
    return scoreOf(state, w, e, params);
}

RipupResult ripupEdgeLevel(State& state, const SrParams& params) {
    const Grid& g = state.snap.grid;
    std::vector<NetWork> works;  // ascending net id
    std::vector<Candidate> candidates;
    std::vector<float> scratch;
    for (const Net& net : state.nets) {
        if (net.noroute) continue;
        if (!usesOverflowedWire(state, net.route) && connected(g, net)) continue;
        NetWork w = makeWork(state, net, params);
        for (std::size_t i = 0; i < w.graph.edges.size() && !w.graph.edges[i].via; ++i) {
            const cell_t e = w.graph.edges[i].key;
            if (!wireOverflow(state.snap, state.demand, e)) continue;
            // Project decision: the percentile is that of the demand at the start of the
            // pass, taken once per net and layer. The paper does not say which demand it
            // means, and this bounds the work by the sum of the box areas.
            double& p90 = w.p90[e / (g.N * g.N)];
            if (p90 < 0) p90 = p90Utilisation(state, w.pins, e / (g.N * g.N), scratch);
            candidates.push_back({scoreOf(state, w, e, params).total,
                                  static_cast<int>(works.size()), static_cast<int>(i)});
        }
        works.push_back(std::move(w));
    }

    RipupResult result;
    EdgeRipup ripup(state, result);
    std::priority_queue<Candidate, std::vector<Candidate>, Later> heap(Later{},
                                                                       std::move(candidates));
    while (!heap.empty()) {
        Candidate top = heap.top();
        heap.pop();
        NetWork& w = works[top.work];
        if (!w.alive[top.edge]) continue;
        const double now = scoreOf(state, w, w.graph.edges[top.edge].key, params).total;
        if (now <= 0) continue;
        // Only a score that has fallen goes back into the queue. One that has risen, as when
        // other removals make room for a detour, keeps the place of its old value until it
        // comes up. The order depends on the scores and the ties of Later alone, so it is
        // the same in every run.
        if (now < top.score) {
            top.score = now;
            heap.push(top);
            continue;
        }
        ripup.rip(w, top.edge);
    }

    for (const NetWork& w : works) {
        Net& net = state.nets[w.net];
        // an untouched net is still as it was at the start
        if (!w.touched && connected(g, net)) continue;
        const NetRoute before = std::exchange(net.route, w.graph.toRoute(w.alive));
        RerouteTask task;
        task.net = w.net;
        // Every connected piece left becomes a terminal, also one that contains no pin, such
        // as a loop whose connections to the pins have all gone: the paper makes a pin of
        // each preserved component. The router then connects it again.
        resetTerminals(task, g, net);
        if (task.terms.size() < 2) continue;
        task.ebox = task.box;
        task.ovflBefore = w.ovflBefore;
        task.ovflAfter = wireExcess(state, before);
        result.tasks.push_back(std::move(task));
    }
    return result;
}

}  // namespace sgr
