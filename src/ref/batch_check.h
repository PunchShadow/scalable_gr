#pragma once

// Compares the sweeps of a batch, whose nets share one dist array, with the reference
// routing each net alone.

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "stages/ripup.h"

namespace sgr::ref {

class BatchCheck {
public:
    // The eboxes must be disjoint and inside the layout. A batch of one exclusive task
    // takes as many rounds as change something, at most `maxRounds`; others take `rounds`,
    // or with `converge` do as an exclusive one.
    BatchCheck(const Grid& g, const std::vector<int32_t>& cost, const std::vector<int32_t>& viaCost,
               const std::vector<RerouteTask>& tasks, int rounds, int maxRounds,
               bool converge = false);

    // One attachment step. `before` is dist before its reset: the cells of an unfinished net
    // at 0 are its routed set. `dist` and `prev` are the result of the sweeps under test.
    // Describes the first violation of:
    //   - an unfinished net has a source, and dist in its ebox is that of the reference;
    //   - dist is INF_DIST in the ebox of a finished net and on cells without an owner;
    //   - prev is a cell with the same owner, or none for a cell without one.
    std::optional<std::string> mismatch(const std::vector<char>& finished,
                                        std::vector<int32_t> before,
                                        const std::vector<int32_t>& dist,
                                        const std::vector<int32_t>& prev) const;

private:
    void route(const RerouteTask& task, int32_t* dist, int32_t* prev) const;
    int owner(int x, int y) const { return owner_[x * g_.N + y]; }
    std::string at(int owner, cell_t c) const;

    Grid g_;
    const std::vector<int32_t>& viaCost_;
    const std::vector<RerouteTask>& tasks_;
    int rounds_, maxRounds_;
    bool converge_;
    std::vector<int64_t> prefix_;
    std::vector<int32_t> owner_;  // task by x*N + y, -1 for none
};

}  // namespace sgr::ref
