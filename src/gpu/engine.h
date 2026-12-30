#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

#include "core/cost.h"
#include "core/demand.h"
#include "core/grid.h"
#include "core/snapshot.h"
#include "gpu/device.h"
#include "stages/ripup.h"

namespace sgr {

struct EngineConfig {
    int device = 0;
    int rounds = 5;
    // Every attachment step takes as many rounds as change something, at most MAX_ROUNDS,
    // instead of `rounds`: the paths are then the cheapest ones in their ebox, unless the
    // rounds run out. A batch of one exclusive task does so in any case.
    bool converge = false;
    bool trace = false;  // one launch per step, synchronised and counted
};

// One step in trace mode: a launch of runSchedule, or the selection and backtrace of an
// attachment together.
struct StepStat {
    char axis;  // 'R' reset, 'Z' via, 'H', 'V', 'C' commit
    int round;  // from 1; 0 for the reset, the via step before the first round and the commit
    int64_t D;     // cells whose dist strictly decreased
    int64_t ties;  // owned cells whose best candidate from another cell equals their dist
    double us;     // from an idle GPU to an idle GPU
};

// What trace mode learns about one computation of the costs.
struct CostTrace {
    double us;  // of the three kernels, from an idle GPU to an idle GPU
    // Wire edges whose cost is not that of the computation before; none for the first.
    std::optional<int64_t> changedEdges;
};

// What one attachment step did for one net of the batch.
struct AttachOutcome {
    int task;  // index in the batch
    int term;  // the terminal it attached, -1 if stalled
    // As ref::backtrace: from the terminal to the routed set. A single cell when the
    // terminal touches the routed set already, empty if stalled.
    std::vector<cell_t> path;
    bool finished;  // this was its last terminal
    bool stalled;   // no unattached terminal is reachable; the net has left the batch
};

// Microseconds by repetition, each of one launch from an idle GPU to an idle GPU.
struct KernelTimes {
    std::vector<double> reset, via, sweepH, sweepV;  // the kernels of timed mode
    std::vector<double> refH, refV;  // the reference kernel on the layers of either sweep
};

// The router's state on one GPU. All arrays are L*N*N in GGR indexing. Errors of
// CUDA throw std::runtime_error, arrays of a wrong size std::invalid_argument.
class Engine {
public:
    // Limits of the grid, from arrays of fixed size in the kernels.
    static constexpr int MAX_LAYERS = 16, MAX_N = 2048;
    static constexpr int MAX_ROUNDS = 64;  // of a schedule that runs until nothing changes

    Engine(const Grid& grid, const EngineConfig& config);
    Engine(const Engine&) = delete;  // the buffers refer to counters_
    Engine& operator=(const Engine&) = delete;

    // Capacity, wire lengths and fixed usage; the snapshot must have the engine's grid.
    void uploadStatic(const Snapshot& snapshot);
    void uploadDemand(const Demand& demand);
    void downloadDemand(Demand& demand) const;
    // Copies the demand of the given cells only, which may repeat; at most one launch.
    void updateDemand(const Demand& demand, const std::vector<cell_t>& wireCells,
                      const std::vector<cell_t>& viaCells);

    // Wire costs, via costs and prefix sums of the uploaded state; 3 launches.
    // Cells GGR has no use for hold GGR_INF_COST: in the wire costs layer 0 and the
    // last slot of each row, in the via costs the top layer. Others are at least 1.
    // Asking for a trace in timed mode is an error; it takes one more launch and keeps the
    // old costs in dist, so that beginBatch or setSources has to follow.
    void computeCosts(const CostParams& params, CostTrace* trace = nullptr);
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
    // For benchmarks: times the kernels in turn, `warmUps` + `repeat` times, and returns the
    // times of the last `repeat`. Every launch starts from the state after the reset and the
    // first via step, which is also the state this leaves.
    KernelTimes timeKernels(int warmUps, int repeat);
    void downloadDist(std::vector<int32_t>& dist) const;
    void downloadDist(std::vector<int32_t>& dist, std::vector<int32_t>& prev) const;

    // Starts a batch: task i owns its ebox, which holds all its terminals, and its routed
    // set is terms[0]. A batch of one exclusive task runs, in each step, as many rounds as
    // change something, at most MAX_ROUNDS, instead of the configured number; with
    // EngineConfig::converge every batch does.
    void beginBatch(const std::vector<const RerouteTask*>& tasks);
    // One schedule; then every unfinished net attaches the terminal of ref::selectTarget by
    // the path of ref::backtrace, and all cells of the terminal and along the path join its
    // routed set. Outcomes come by ascending task. Synchronises once, except for a rare
    // second time when a path has more cells than any before. The demand is not touched.
    // In trace mode `stats` gets those of the schedule and a commit step.
    // `beforeCommit`, if any, is called between the schedule and the attachments, where
    // downloadDist gives the result of the schedule. What it throws leaves the batch unusable.
    std::vector<AttachOutcome> attachStep(std::vector<StepStat>* stats = nullptr,
                                          const std::function<void()>& beforeCommit = nullptr);
    // No net has a terminal left to attach, stalled ones aside.
    bool batchDone() const { return unfinishedNets_ == 0; }

    void synchronize() const;  // waits for all launches

    const Counters& counters() const { return counters_; }
    // Records the device memory in use, by any process, as cudaMemGetInfo sees it.
    void sampleMemory();
    // The most that was sampled minus the use just before this engine allocated, which
    // is how GAMER's peak_gpu_bytes is measured.
    uint64_t peakGpuBytes() const { return peakUsed_ - baselineUsed_; }

private:
    void launchCosts(const CostParams& params);  // cost_kernels.cu
    void launchPrefix();                         // cost_kernels.cu
    void launchCostChanged();  // cost_kernels.cu; adds to stepCounts_

    // sweep_kernels.cu; the counting versions add to stepCounts_.
    void launchSetSources(int count);
    void launchReset();
    void launchVia(const char* name, bool counting);
    // The wire layers firstLayer, firstLayer + layerStep, ...
    void launchSweep(const char* name, int firstLayer, int layerStep, bool counting);
    void launchReference(int firstLayer, int layerStep);  // ref_kernel.cu; layers as launchSweep

    int firstLayer(bool vertical) const { return grid_.vertical(1) == vertical ? 1 : 2; }

    // The rounds after which nothing changes any more, at most MAX_ROUNDS.
    void runUntilConverged(std::vector<StepStat>* stats);
    // The three steps of one round in trace mode; returns the sum of their D.
    int64_t traceRound(int round, std::vector<StepStat>& steps);

    // attach_kernels.cu
    void launchDemand(int wireCount, int viaCount);
    void launchSelect();
    void launchBacktrace();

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
    bool hasCosts_ = false;

    int owners_ = 0;
    // Owner of each (x, y) or -1, in the row order of both orientations: y*N + x, then
    // (from N*N on) x*N + y.
    DevBuf<int32_t> owner_;
    DevBuf<uint8_t> finished_;  // by owner
    DevBuf<cell_t> sources_;    // grows as needed
    DevBuf<int32_t> dist_, prev_;
    DevBuf<int64_t> stepCounts_;  // D and ties

    DevBuf<int32_t> demandUpdate_;  // cells, then their values; grows as needed

    // The batch of beginBatch. On the GPU it is one array: the first terminal of each net
    // (nets + 1), the first cell of each terminal (terminals + 1), a flag per terminal
    // that is 1 once attached, and the cells.
    int batchNets_ = 0, batchTerms_ = 0;
    bool batchExclusive_ = false;
    std::vector<int> termsLeft_;  // to attach, by net; 0 once stalled
    int unfinishedNets_ = 0;
    DevBuf<int32_t> batch_;
    DevBuf<int32_t> picks_;  // terminal (-1 for none) and target cell of each net
    // By net: the attached terminal, the cells of the path, and its first pathSlot_ cells.
    PinnedBuf<int32_t> attached_;
    int pathSlot_ = 64;
};

}  // namespace sgr
