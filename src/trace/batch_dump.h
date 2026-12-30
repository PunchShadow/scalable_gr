#pragma once

// One batch of a run in a file (magic SGRBAT01), complete enough to route it again
// without the snapshot.

#include <cstdint>
#include <string>
#include <vector>

#include "core/grid.h"
#include "stages/ripup.h"

namespace sgr {

struct BatchDump {
    Grid grid;
    int rr = 0, batch = 0, rounds = 0;
    bool converge = false;  // as EngineConfig::converge; `rounds` is then not used
    std::string design, variant;
    std::vector<int32_t> cost, viaCost;  // L*N*N each, as the GPU computed them
    std::vector<RerouteTask> tasks;      // in batch order; ovflBefore and ovflAfter are not kept
    // By attachment step: hashOf the whole dist array after the sweeps, before the commit.
    std::vector<uint64_t> distHash;
    // By (attachment step, task), of the tasks that were unfinished before the step: the path
    // of AttachOutcome, empty for a net that stalled.
    std::vector<std::vector<cell_t>> paths;
};

std::vector<const RerouteTask*> tasksOf(const BatchDump& dump);  // for Engine::beginBatch

// FNV-1a 64 over the little-endian bytes, as Snapshot::stateHash.
uint64_t hashOf(const std::vector<int32_t>& values);

// Both throw std::runtime_error naming the file. Reading checks that there are tasks and
// attachment steps and that the sections fit each other and the grid, but not that the boxes are disjoint and hold their terminals,
// which Engine::beginBatch does.
void writeBatchDump(const std::string& path, const BatchDump& dump);
BatchDump readBatchDump(const std::string& path);

}  // namespace sgr
