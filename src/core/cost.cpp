#include "core/cost.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace sgr {

CostParams scheduleFor(const Snapshot& snapshot, int iter, int rrrIters) {
    if (iter < 1 || iter > rrrIters)
        throw std::invalid_argument("iteration " + std::to_string(iter) + " is not in 1.." +
                                    std::to_string(rrrIters));
    CostParams p;
    p.logisticSlope = std::ldexp(1.0f, iter);
    p.viaMultiplier = static_cast<float>(std::max(100 / std::pow(5, iter - 1), 4.0));
    p.unitViaCost = snapshot.unitViaCost;
    // evaluated in double in GGR's order and rounded once, as its setUnitVioCost(float) does
    const double initial = 0.1;
    const float discount = static_cast<float>(initial + (1.0 - initial) / rrrIters * iter);
    for (const float unit : snapshot.unitShortVioCost) p.unitShortDiscounted.push_back(unit * discount);
    return p;
}

}  // namespace sgr
