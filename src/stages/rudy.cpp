#include "stages/rudy.h"

#include <algorithm>
#include <stdexcept>

#include "stages/anbe.h"

namespace sgr {

std::vector<float> layerWeights(const Grid& g, const AnbeParams& params) {
    if (!params.layerWeight.empty()) {
        if (params.layerWeight.size() != static_cast<std::size_t>(g.L))
            throw std::runtime_error("layerWeight has " + std::to_string(params.layerWeight.size()) +
                                     " values, the grid " + std::to_string(g.L) + " layers");
        return params.layerWeight;
    }
    int layers[2] = {0, 0};  // horizontal, vertical
    for (int l = 1; l < g.L; ++l) ++layers[g.vertical(l)];
    std::vector<float> weights(g.L, 0.0f);
    for (int l = 1; l < g.L; ++l) weights[l] = 1.0f / layers[g.vertical(l)];
    return weights;
}

std::vector<float> expectedDemand(const State& postRipup, const std::vector<RerouteTask>& tasks,
                                  const AnbeParams& params) {
    const Grid& g = postRipup.snap.grid;
    const std::vector<float> weights = layerWeights(g, params);
    std::vector<float> demand(g.cells(), 0.0f);
    // The density of the tasks on layer l at (across, along) is the sum of all differences
    // up to there. It is the same on all layers of a direction but for the weight.
    const int width = g.N + 1;
    std::vector<double> density(std::size_t(width) * width);
    for (const bool vertical : {false, true}) {
        std::fill(density.begin(), density.end(), 0.0);
        for (const RerouteTask& task : tasks) {
            const Box& b = task.box;
            const int first = vertical ? b.lx : b.ly, last = vertical ? b.ux : b.uy;
            const int from = vertical ? b.ly : b.lx, to = vertical ? b.uy : b.ux;
            const double r = 1.0 / (last - first + 1);
            // the edges start at from ... to - 1; if there are none, the terms cancel
            density[std::size_t(first) * width + from] += r;
            density[std::size_t(first) * width + to] -= r;
            density[std::size_t(last + 1) * width + from] -= r;
            density[std::size_t(last + 1) * width + to] += r;
        }
        for (int i = 0; i < width; ++i)
            for (int j = 1; j < width; ++j)
                density[std::size_t(i) * width + j] += density[std::size_t(i) * width + j - 1];
        for (int i = 1; i < width; ++i)
            for (int j = 0; j < width; ++j)
                density[std::size_t(i) * width + j] += density[std::size_t(i - 1) * width + j];

        for (int l = 1; l < g.L; ++l) {
            if (g.vertical(l) != vertical) continue;
            for (int across = 0; across < g.acrossLen(l); ++across)
                for (int along = 0; along + 1 < g.alongLen(l); ++along) {
                    const cell_t e = (l * g.N + across) * g.N + along;
                    // rounding may leave slightly less than 0 where no box is
                    const double rudy = std::max(density[std::size_t(across) * width + along], 0.0);
                    demand[e] = static_cast<float>(
                        wireDemand(postRipup.snap, postRipup.demand, e) + weights[l] * rudy);
                }
        }
    }
    return demand;
}

}  // namespace sgr
