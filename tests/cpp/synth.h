#pragma once

// Hand-built cases with known answers, shared by the C++ tests and sgr_synth.
// tools/sgr/synth.py builds the same content.

#include <algorithm>
#include <vector>

#include "core/snapshot.h"

namespace sgr {

// Case S1: 5 layers, 12 x 10 GCells, six nets.
inline Snapshot makeS1() {
    Snapshot s;
    s.design = "S1";
    s.init = "synth";
    s.grid = Grid{5, 12, 10, 32, 0};
    const Grid& g = s.grid;
    s.csrnScale = 8;
    s.microns = 1000;
    s.stepX = s.stepY = 3000;
    s.m2pitch = 200;
    s.unitViaCost = 400;
    s.unitShortVioCost = {0, 50, 50, 50, 50};
    s.layerWidth.assign(g.L, 100);
    s.layerPitch.assign(g.L, 200);

    s.capacity.assign(g.cells(), 0.0f);
    s.wireDist.assign(g.cells(), 0.0f);
    s.fixedLength.assign(g.cells(), 0.0f);
    s.fixedUsage.assign(g.cells(), 0.0f);
    for (cell_t e = 0; e < g.cells(); ++e)
        if (g.validEdge(e)) {
            s.capacity[e] = 4.0f;
            s.wireDist[e] = 100.0f;
        }
    s.wires.assign(g.cells(), 0);
    s.vias.assign(g.cells(), 0);

    s.netPinOff = {0};
    s.pinApOff = {0};
    s.netWireOff = {0};
    s.netViaOff = {0};

    struct Point {
        int x, y;
    };
    // A via from layer l to l + 1 at (x, y).
    struct V {
        int x, y, l;
    };
    // A straight wire on layer l, from its lower-coordinate end.
    struct W {
        int l;
        Point a, b;
    };
    const auto net = [&](const std::vector<Point>& pins, const std::vector<W>& wires,
                         const std::vector<V>& vias, int noroute, int ovfl) {
        Box box{g.X, g.Y, 0, 0};
        for (const Point& p : pins) {
            s.apCell.push_back(g.idx(0, p.x, p.y));
            s.pinApOff.push_back(static_cast<int32_t>(s.apCell.size()));
            box = {std::min(box.lx, p.x), std::min(box.ly, p.y), std::max(box.ux, p.x),
                   std::max(box.uy, p.y)};
        }
        s.netPinOff.push_back(static_cast<int32_t>(s.pinApOff.size()) - 1);
        s.netBox.insert(s.netBox.end(), {box.lx, box.ly, box.ux, box.uy});
        for (const W& w : wires) {
            const cell_t start = g.idx(w.l, w.a.x, w.a.y);
            const int len = g.idx(w.l, w.b.x, w.b.y) - start;
            s.wireSeg.insert(s.wireSeg.end(), {start, len});
            for (int k = 0; k < len; ++k) ++s.wires[start + k];
        }
        s.netWireOff.push_back(static_cast<int32_t>(s.wireSeg.size() / 2));
        for (const V& v : vias) {
            const cell_t c = g.idx(v.l, v.x, v.y);
            s.viaCell.push_back(c);
            ++s.vias[c];
        }
        s.netViaOff.push_back(static_cast<int32_t>(s.viaCell.size()));
        s.netNoroute.push_back(noroute);
        s.ovflNet.push_back(ovfl);
    };

    net({{1, 1}, {10, 1}}, {{2, {1, 1}, {10, 1}}},
        {{1, 1, 0}, {1, 1, 1}, {10, 1, 1}, {10, 1, 0}}, 0, 1);
    net({{2, 1}, {9, 1}}, {{2, {2, 1}, {9, 1}}},
        {{2, 1, 0}, {2, 1, 1}, {9, 1, 1}, {9, 1, 0}}, 0, 1);
    net({{3, 1}, {8, 1}, {5, 6}}, {{2, {3, 1}, {8, 1}}, {1, {5, 1}, {5, 6}}},
        {{3, 1, 0}, {3, 1, 1}, {8, 1, 1}, {8, 1, 0}, {5, 1, 1}, {5, 6, 0}}, 0, 1);
    net({{1, 8}, {10, 8}}, {{2, {1, 8}, {10, 8}}},
        {{1, 8, 0}, {1, 8, 1}, {10, 8, 1}, {10, 8, 0}}, 0, 0);
    net({{6, 4}, {6, 4}}, {}, {}, 1, 0);
    net({{2, 7}, {9, 3}}, {}, {}, 0, 1);  // pattern routing is taken to have failed
    return s;
}

}  // namespace sgr
