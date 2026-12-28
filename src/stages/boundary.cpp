#include "stages/boundary.h"

#include <algorithm>

namespace sgr {
namespace {

Box grown(const Box& b, int k, const Grid& g) {
    return {std::max(b.lx - k, 0), std::max(b.ly - k, 0), std::min(b.ux + k, g.X - 1),
            std::min(b.uy + k, g.Y - 1)};
}

}  // namespace

void applyFixedPad(std::vector<RerouteTask>& tasks, const Grid& g, int k) {
    for (RerouteTask& task : tasks) task.ebox = grown(task.box, k, g);
}

void expandForRetry(RerouteTask& task, const Grid& g) {
    if (++task.retries > 3) {
        task.ebox = {0, 0, g.X - 1, g.Y - 1};
        task.exclusive = true;
    } else {
        task.ebox = grown(task.ebox, KAPPA, g);
    }
}

}  // namespace sgr
