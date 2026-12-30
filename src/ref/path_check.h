#pragma once

// Whether the paths that the sweeps of a batch find are the cheapest ones: routes the batch
// on the reference and compares every attachment with leastCost().

#include <cstdint>
#include <optional>
#include <vector>

#include "stages/ripup.h"

namespace sgr::ref {

struct PathCheck {
    int64_t attached = 0;  // terminals attached
    int64_t stalled = 0;   // nets that reached no terminal; `missed` of them had a path
    int64_t missed = 0;
    int64_t aboveLeast = 0;       // attachments whose path costs more than the least
    int64_t cost = 0, least = 0;  // sums over the attachments
    double worst = 1;             // the highest cost / least of an attachment
    int mostRounds = 0;           // the most rounds of a schedule that ran until nothing changed
    // By task and its steps: the path of ref::backtrace, empty for the step it stalled in.
    std::vector<std::vector<std::vector<cell_t>>> paths;
};

// Every task attaches its terminals one after the other, as in Engine::attachStep, each by
// a schedule of `rounds`. Without `rounds`, and for an exclusive task, the schedule runs
// until nothing changes, at most `maxRounds`. The least cost is that from the routed set to
// the cheapest cell of a terminal that is left, by paths inside the ebox.
// Throws std::invalid_argument unless the eboxes are disjoint, inside the layout and hold
// the terminals of their tasks.
PathCheck checkPaths(const Grid& g, const std::vector<int32_t>& cost,
                     const std::vector<int32_t>& viaCost, const std::vector<RerouteTask>& tasks,
                     std::optional<int> rounds, int maxRounds);

}  // namespace sgr::ref
