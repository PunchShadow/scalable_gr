#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "core/cost.h"
#include "core/demand.h"
#include "core/grid.h"
#include "core/snapshot.h"
#include "gpu/device.h"

namespace sgr {

struct EngineConfig {
    int device = 0;
    int rounds = 5;
    bool trace = false;  // one launch per step, synchronised and counted
};

// One launch of runSchedule in trace mode.
struct StepStat {
    char axis;  // 'R' reset, 'Z' via, 'H', 'V', 'C' commit
    int round;  // from 0; the reset and the via step before the first round are in round 0
    int64_t D;     // cells whose dist strictly decreased
    int64_t ties;  // owned cells whose best candidate from another cell equals their dist
    double us;     // from an idle GPU to an idle GPU
};

// The router's state on one GPU. All arrays are L*N*N in GGR indexing. Errors of
// CUDA throw std::runtime_error, arrays of a wrong size std::invalid_argument.
class Engine {
public:
    // Limits of the grid, from arrays of fixed size in the kernels.
    static constexpr int MAX_LAYERS = 16, MAX_N = 2048;

    Engine(const Grid& grid, const EngineConfig& config);
    Engine(const Engine&) = delete;  // the buffers refer to counters_
    Engine& operator=(const Engine&) = delete;

    // Capacity, wire lengths and fixed usage; the snapshot must have the engine's grid.
    void uploadStatic(const Snapshot& snapshot);
    void uploadDemand(const Demand& demand);
    void downloadDemand(Demand& demand) const;

    // Wire costs, via costs and prefix sums of the uploaded state; 3 launches.
    // Cells GGR has no use for hold GGR_INF_COST: in the wire costs layer 0 and the
    // last slot of each row, in the via costs the top layer. Others are at least 1.
    void computeCosts(const CostParams& params);
    // Replaces the costs by given ones and rebuilds the prefix sums; for replays.
    void loadCosts(const std::vector<int32_t>& cost, const std::vector<int32_t>& viaCost);
    void downloadCosts(std::vector<int32_t>& cost, std::vector<int32_t>& viaCost) const;
    // As ref::buildPrefix; 0 on layer 0.
    void downloadPrefix(std::vector<int64_t>& prefix) const;

    // The boxes of a batch: inside the layout and disjoint. Box i belongs to owner i, on
    // all layers. No owner is finished. Call setSources next.
    void setOwners(const std::vector<Box>& eboxes);
    // On the whole storage dist = INF_DIST and prev = the cell itself; then dist = 0 on
    // `cells`. A source outside all boxes has no effect on other cells.
    void setSources(const std::vector<cell_t>& cells);
    // From the next reset on, the box of a finished owner holds INF_DIST and prev = the
    // cell itself, its sources included. Does not synchronise.
    void setFinished(int owner, bool finished);
    // ref::runSchedule in all boxes at once: reset; via; rounds x (H, V, via). Cells
    // without an owner are neither read nor written. `rounds` overrides the config's.
    // Only trace mode has stats, one per launch, replacing the content of `stats`; asking
    // for them in timed mode, which neither synchronises nor counts, is an error.
    void runSchedule(std::vector<StepStat>* stats = nullptr,
                     std::optional<int> rounds = std::nullopt);
    void downloadDist(std::vector<int32_t>& dist, std::vector<int32_t>& prev) const;

    const Counters& counters() const { return counters_; }
    // Records the device memory in use, by any process, as cudaMemGetInfo sees it.
    void sampleMemory();
    // The most that was sampled minus the use just before this engine allocated, which
    // is how GAMER's peak_gpu_bytes is measured.
    uint64_t peakGpuBytes() const { return peakUsed_ - baselineUsed_; }

private:
    void launchCosts(const CostParams& params);  // cost_kernels.cu
    void launchPrefix();                         // cost_kernels.cu

    // sweep_kernels.cu; the counting versions add to stepCounts_.
    void launchSetSources(int count);
    void launchReset();
    void launchVia(bool counting);
    // The wire layers firstLayer, firstLayer + layerStep, ...
    void launchSweep(const char* name, int firstLayer, int layerStep, bool counting);

    // Runs one launch between two syncs and reads its counts.
    template <class Launch>
    StepStat traceStep(char axis, int round, Launch launch);

    Grid grid_;
    EngineConfig config_;
    Counters counters_;  // before the buffers, which use it when destroyed
    uint64_t baselineUsed_ = 0, peakUsed_ = 0;

    DevBuf<float> capacity_, wireDist_, fixedLength_, fixedUsage_;
    DevBuf<int32_t> wires_, vias_;
    DevBuf<int32_t> cost_, viaCost_;
    DevBuf<int64_t> prefix_;

    int owners_ = 0;
    // Owner of each (x, y) or -1, in the row order of both orientations: y*N + x, then
    // (from N*N on) x*N + y.
    DevBuf<int32_t> owner_;
    DevBuf<uint8_t> finished_;  // by owner
    DevBuf<cell_t> sources_;    // grows as needed
    DevBuf<int32_t> dist_, prev_;
    DevBuf<int64_t> stepCounts_;  // D and ties
};

}  // namespace sgr
