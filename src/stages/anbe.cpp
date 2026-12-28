#include "stages/anbe.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <functional>
#include <map>
#include <stdexcept>
#include <system_error>

#include "stages/percentile.h"
#include "stages/rudy.h"

namespace sgr {
namespace {

constexpr float MIN_CAPACITY = 0.01f;  // an edge with less has no utilisation

// ---- parameter file

std::string trimmed(const std::string& text) {
    const char* blank = " \t\r";
    const std::size_t from = text.find_first_not_of(blank);
    return from == std::string::npos ? "" : text.substr(from, text.find_last_not_of(blank) - from + 1);
}

template <class T>
bool parse(const std::string& text, T& value) {
    const std::string word = trimmed(text);
    const char* end = word.data() + word.size();
    const auto [stop, error] = std::from_chars(word.data(), end, value);
    return error == std::errc() && stop == end;
}

bool parseList(const std::string& text, std::vector<float>& values) {
    for (std::size_t from = 0;;) {
        const std::size_t comma = text.find(',', from);
        float value;
        if (!parse(text.substr(from, comma - from), value) || !std::isfinite(value) || value < 0)
            return false;
        values.push_back(value);
        if (comma == std::string::npos) return true;
        from = comma + 1;
    }
}

// ---- statistics of regions

// d_exp / capacity of each wiring edge, or NO_EDGE without an edge or capacity.
constexpr float NO_EDGE = -1;

std::vector<float> utilisation(const State& postRipup, const std::vector<RerouteTask>& tasks,
                               const AnbeParams& params) {
    const Grid& g = postRipup.snap.grid;
    std::vector<float> util = expectedDemand(postRipup, tasks, params);
    for (cell_t e = 0; e < g.cells(); ++e) {
        const float c = postRipup.snap.capacity[e];
        util[e] = g.validEdge(e) && c >= MIN_CAPACITY ? util[e] / c : NO_EDGE;
    }
    return util;
}

struct Range {
    int first, last;  // tracks
    int from, to;     // edges start at from ... to - 1
};

// The edges of layer l with both ends in the box; none if the box is empty.
Range edgesIn(const Grid& g, const Box& b, int l) {
    return g.vertical(l) ? Range{b.lx, b.ux, b.ly, b.uy} : Range{b.ly, b.uy, b.lx, b.ux};
}

// The given percentile of the utilisation over the edges of all wiring layers with both ends
// in the box; 0 if there are none.
float congestion(const Grid& g, const std::vector<float>& util, const Box& box, float pctl,
                 std::vector<float>& scratch) {
    scratch.clear();
    for (int l = 1; l < g.L; ++l) {
        const Range r = edgesIn(g, box, l);
        for (int across = r.first; across <= r.last; ++across) {
            const cell_t row = (l * g.N + across) * g.N;
            for (cell_t e = row + r.from; e < row + r.to; ++e)
                if (util[e] != NO_EDGE) scratch.push_back(util[e]);
        }
    }
    return scratch.empty() ? 0 : percentile(scratch, pctl);
}

// Mean free share of the edges of layer l in the box.
double freeShare(const Grid& g, const std::vector<float>& util, const Box& box, int l) {
    Range r = edgesIn(g, box, l);
    if (r.from == r.to) {
        // Project decision: a straight net has no edge across its line with both ends in the
        // box, and would never be expanded. It escapes through those with one end on the line.
        r.from = std::max(r.from - 1, 0);
        r.to = std::min(r.to + 1, g.alongLen(l) - 1);
    }
    double sum = 0;
    int64_t count = 0;
    for (int across = r.first; across <= r.last; ++across) {
        const cell_t row = (l * g.N + across) * g.N;
        for (cell_t e = row + r.from; e < row + r.to; ++e) {
            if (util[e] == NO_EDGE) continue;
            sum += std::clamp(1.0 - util[e], 0.0, 1.0);
            ++count;
        }
    }
    return count > 0 ? sum / count : 0;
}

// ---- the factors of the severity

float topologyFactor(const RerouteTask& task, const AnbeParams& params) {
    if (task.terms.size() != 2) return params.fTopo[2];
    const Box& b = task.box;
    return params.fTopo[b.lx == b.ux || b.ly == b.uy ? 0 : 1];
}

// h_esc: the free share of the best layer across the main direction of the box on which the
// net had no wire, times the part of all layers of that direction that such layers with
// more than usableMin make up. The main direction of a square box is horizontal.
double escapeFactor(const Grid& g, const std::vector<float>& util, const Box& box,
                    const std::vector<cell_t>& wires, const AnbeParams& params) {
    std::vector<char> used(g.L, 0);
    for (cell_t e : wires) used[e / (g.N * g.N)] = 1;
    const bool vertical = box.ux - box.lx >= box.uy - box.ly;  // of the layers to escape to
    double best = 0;
    int usable = 0, total = 0;
    for (int l = 1; l < g.L; ++l) {
        if (g.vertical(l) != vertical) continue;
        ++total;
        if (used[l]) continue;
        const double share = freeShare(g, util, box, l);
        best = std::max(best, share);
        usable += share > params.usableMin;
    }
    return total > 0 ? best * usable / total : 0;
}

// O_s / sum of O: the overflow on the net's wires before the rip-up, each edge given to the
// side its midpoint points to from the centre of the box; the centre itself to R. All 0
// without overflow.
std::array<double, 4> overflowShares(const Snapshot& snap, const Demand& before, const Box& box,
                                     const std::vector<cell_t>& wires) {
    const Grid& g = snap.grid;
    std::array<double, 4> shares{};
    const double cx = (box.lx + box.ux) / 2.0, cy = (box.ly + box.uy) / 2.0;
    const double halfWidth = std::max((box.ux - box.lx) / 2.0, 1.0),
                 halfHeight = std::max((box.uy - box.ly) / 2.0, 1.0);
    for (cell_t e : wires) {
        const double over = double(wireDemand(snap, before, e)) - snap.capacity[e];
        if (over <= 0) continue;
        int l, x, y;
        g.xyz(e, l, x, y);
        const bool vertical = g.vertical(l);
        const double nx = (x + (vertical ? 0 : 0.5) - cx) / halfWidth,
                     ny = (y + (vertical ? 0.5 : 0) - cy) / halfHeight;
        const int side = std::abs(nx) >= std::abs(ny) ? (nx < 0 ? 0 : 1) : (ny < 0 ? 2 : 3);
        shares[side] += over;
    }
    const double sum = shares[0] + shares[1] + shares[2] + shares[3];
    for (double& share : shares) share = sum > 0 ? share / sum : 0;
    return shares;
}

// The region `width` wide outside side s of the box, over the length of that side.
Box strip(const Grid& g, const Box& b, int s, int width) {
    switch (s) {
        case 0: return {std::max(b.lx - width, 0), b.ly, b.lx - 1, b.uy};
        case 1: return {b.ux + 1, b.ly, std::min(b.ux + width, g.X - 1), b.uy};
        case 2: return {b.lx, std::max(b.ly - width, 0), b.ux, b.ly - 1};
        default: return {b.lx, b.uy + 1, b.ux, std::min(b.uy + width, g.Y - 1)};
    }
}

}  // namespace

AnbeParams loadAnbeParams(const std::string& kvFile) {
    AnbeParams p;
    using Read = std::function<bool(const std::string&)>;
    const auto three = [](float (&field)[3], float most) -> Read {
        return [&field, most](const std::string& text) {
            std::vector<float> values;
            if (!parseList(text, values) || values.size() != 3) return false;
            std::copy(values.begin(), values.end(), field);
            return std::all_of(values.begin(), values.end(), [&](float v) { return v <= most; });
        };
    };
    const auto number = [](float& field) -> Read {
        return [&field](const std::string& text) {
            return parse(text, field) && std::isfinite(field) && field >= 0;
        };
    };
    const auto count = [](int& field) -> Read {
        return [&field](const std::string& text) { return parse(text, field) && field >= 0; };
    };
    const std::map<std::string, Read> fields{
        {"fTopo", three(p.fTopo, INFINITY)},
        {"pctl", [&](const std::string& t) { return number(p.pctl)(t) && p.pctl > 0 && p.pctl <= 1; }},
        {"sideStrip", count(p.sideStrip)},
        {"theta", [&](const std::string& t) {
             return three(p.theta, 1)(t) && std::all_of(p.theta, p.theta + 3, [](float v) { return v > 0; });
         }},
        {"kappa", [&](const std::string& t) { return count(p.kappa)(t) && p.kappa <= 1024; }},
        {"rhoStar", [&](const std::string& t) { return number(p.rhoStar)(t) && p.rhoStar > 0; }},
        {"layerWeight", [&](const std::string& t) {
             p.layerWeight.clear();
             return parseList(t, p.layerWeight);
         }},
        {"usableMin", number(p.usableMin)},
    };

    std::ifstream file(kvFile);
    if (!file) throw std::runtime_error(kvFile + ": cannot open");
    for (std::string line; std::getline(file, line);) {
        line = trimmed(line.substr(0, line.find('#')));
        if (line.empty()) continue;
        const std::size_t equals = line.find('=');
        const std::string key = trimmed(line.substr(0, equals));
        const auto field = fields.find(key);
        if (field == fields.end()) throw std::runtime_error(kvFile + ": unknown key '" + key + "'");
        if (equals == std::string::npos || !field->second(line.substr(equals + 1)))
            throw std::runtime_error(kvFile + ": invalid value of '" + key + "'");
    }
    if (file.bad()) throw std::runtime_error(kvFile + ": read failed");
    return p;
}

State demandAndRoutes(const State& state) {
    State copy;
    copy.demand = state.demand;
    copy.nets.resize(state.nets.size());
    for (std::size_t n = 0; n < state.nets.size(); ++n) copy.nets[n].route = state.nets[n].route;
    return copy;
}

std::vector<double> reliefFactors(const State& preRipup, const Snapshot& snap,
                                  const std::vector<RerouteTask>& tasks, const AnbeParams& params) {
    std::vector<double> factors;
    factors.reserve(tasks.size());
    Demand demand = preRipup.demand;  // without the net at hand
    for (const RerouteTask& task : tasks) {
        double factor = 0;
        if (task.ovflBefore > 0) {
            const NetRoute& route = preRipup.nets[task.net].route;
            applyRoute(demand, route, -1);
            const float others = wireExcess(snap, demand, wireEdges(route));
            applyRoute(demand, route, +1);
            if (others > 0)
                factor = 1 / std::max(1.0, double(task.ovflBefore) / others / params.rhoStar);
        }
        factors.push_back(factor);
    }
    return factors;
}

std::vector<Severity> sideSeverity(const State& preRipup, const State& postRipup,
                                   const std::vector<RerouteTask>& tasks, const AnbeParams& params) {
    const Snapshot& snap = postRipup.snap;
    const Grid& g = snap.grid;
    const std::vector<float> util = utilisation(postRipup, tasks, params);
    const std::vector<double> relief = reliefFactors(preRipup, snap, tasks, params);
    std::vector<Severity> result(tasks.size(), Severity{});
    std::vector<float> scratch;
    for (std::size_t i = 0; i < tasks.size(); ++i) {
        if (relief[i] == 0) continue;
        const RerouteTask& task = tasks[i];
        const std::vector<cell_t> wires = wireEdges(preRipup.nets[task.net].route);
        const double congested = congestion(g, util, task.box, params.pctl, scratch);
        const double common = topologyFactor(task, params) *
                              escapeFactor(g, util, task.box, wires, params) * relief[i];
        const std::array<double, 4> shares =
            overflowShares(snap, preRipup.demand, task.box, wires);
        for (int s = 0; s < 4; ++s) {
            const double beside =
                congestion(g, util, strip(g, task.box, s, params.sideStrip), params.pctl, scratch);
            result[i].side[s] =
                static_cast<float>(common * (congested + beside) / 2 * shares[s]);
        }
    }
    return result;
}

std::vector<Margins> marginsOf(const std::vector<Severity>& severity, const AnbeParams& params) {
    std::vector<Margins> margins(severity.size(), Margins{});
    if (severity.empty()) return margins;
    std::vector<float> all;
    for (const Severity& s : severity) all.insert(all.end(), s.side, s.side + 4);
    for (float p : params.theta) {
        const float theta = percentile(all, p);
        for (std::size_t i = 0; i < severity.size(); ++i)
            for (int s = 0; s < 4; ++s)
                if (severity[i].side[s] > theta) margins[i][s] += params.kappa;
    }
    return margins;
}

void applyAnbe(std::vector<RerouteTask>& tasks, const State& preRipup, const State& postRipup,
               const AnbeParams& params) {
    const Grid& g = postRipup.snap.grid;
    const std::vector<Margins> margins =
        marginsOf(sideSeverity(preRipup, postRipup, tasks, params), params);
    for (std::size_t i = 0; i < tasks.size(); ++i) {
        const Box& b = tasks[i].box;
        const auto& [left, right, bottom, top] = margins[i];
        tasks[i].ebox = {std::max(b.lx - left, 0), std::max(b.ly - bottom, 0),
                         std::min(b.ux + right, g.X - 1), std::min(b.uy + top, g.Y - 1)};
    }
}

}  // namespace sgr
