#pragma once

#include <cstdint>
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
    bool trace = false;
};

// The router's state on one GPU. All arrays are L*N*N in GGR indexing. Errors of
// CUDA throw std::runtime_error, arrays of a wrong size std::invalid_argument.
class Engine {
public:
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

    const Counters& counters() const { return counters_; }
    // Records the device memory in use, by any process, as cudaMemGetInfo sees it.
    void sampleMemory();
    // The most that was sampled minus the use just before this engine allocated, which
    // is how GAMER's peak_gpu_bytes is measured.
    uint64_t peakGpuBytes() const { return peakUsed_ - baselineUsed_; }

private:
    void launchCosts(const CostParams& params);  // cost_kernels.cu
    void launchPrefix();                         // cost_kernels.cu

    Grid grid_;
    EngineConfig config_;
    Counters counters_;  // before the buffers, which use it when destroyed
    uint64_t baselineUsed_ = 0, peakUsed_ = 0;

    DevBuf<float> capacity_, wireDist_, fixedLength_, fixedUsage_;
    DevBuf<int32_t> wires_, vias_;
    DevBuf<float> unitShort_;  // per layer
    DevBuf<int32_t> cost_, viaCost_;
    DevBuf<int64_t> prefix_;
};

}  // namespace sgr
