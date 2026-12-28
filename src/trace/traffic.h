#pragma once

// Estimates of the bytes that the kernels of src/gpu read from and write to device memory,
// derived from their code. Logical bytes: caches, uploads and downloads are not modelled.
//   touched  what the kernels access: the owner check wherever there is one, the data arrays
//            where the code gets to them, writes only where a value is stored
//   dense    the same launches without skipping cells and with unconditional stores; never
//            below `touched`

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "core/grid.h"
#include "core/snapshot.h"
#include "gpu/engine.h"
#include "stages/ripup.h"

namespace sgr {

struct Traffic {
    int64_t readBytes = 0, writeBytes = 0;
};

// Bytes by launch kind (as in Counters::launches) and array.
struct KindTraffic {
    std::map<std::string, int64_t> reads, writes;
};
using TrafficByKind = std::map<std::string, KindTraffic>;
Traffic totalOf(const TrafficByKind& traffic);
void add(TrafficByKind& to, const TrafficByKind& more);
std::string trafficJson(const TrafficByKind& traffic);

// The slots of the wire arrays for which the wire cost kernel does not stop at the capacity.
int64_t usableEdges(const Snapshot& snapshot);

class TrafficModel {
public:
    TrafficModel(const Grid& g, int64_t usableEdges);

    // Touched by one step of an attachment. `batch` are all tasks of the batch, whose eboxes
    // have an owner even once the net is finished, `unfinished` those of them that still
    // have a terminal to attach at the start of the step.
    void addStep(TrafficByKind& touched, const StepStat& step,
                 const std::vector<const RerouteTask*>& batch,
                 const std::vector<const RerouteTask*>& unfinished) const;
    // Touched by launches of trace mode that are not steps; ignores those that are.
    void addLaunches(TrafficByKind& touched, const std::map<std::string, uint64_t>& launches) const;
    // The dense bound of launches of either mode.
    TrafficByKind dense(const std::map<std::string, uint64_t>& launches) const;
    // Both throw std::logic_error for a launch kind that the model does not know.

    // Both tables with their basis: {"basis": text, "extents": {name: cells},
    // "quantities": {name: text}, "touched": {kind: {"read": [use], "write": [use]}},
    // "dense": the same with "launches": n, the launches that one entry stands for}, where
    // use = {"array": name, "bytes": per cell, "per": an extent or a quantity of the step}.
    std::string json() const;

private:
    std::map<std::string, int64_t> extents_;  // cells
    Grid grid_;
};

}  // namespace sgr
