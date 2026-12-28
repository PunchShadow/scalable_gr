#include "gpu/engine.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>

namespace sgr {
namespace {

uint64_t usedDeviceBytes() {
    std::size_t free = 0, total = 0;
    SGR_CUDA(cudaMemGetInfo(&free, &total));
    return total - free;
}

}  // namespace

Engine::Engine(const Grid& grid, const EngineConfig& config) : grid_(grid), config_(config) {
    if (grid.L > MAX_LAYERS || grid.N > MAX_N)
        throw std::invalid_argument("the grid is larger than the kernels' limits");
    SGR_CUDA(cudaSetDevice(config.device));
    baselineUsed_ = peakUsed_ = usedDeviceBytes();

    const std::size_t cells = grid.cells();
    for (DevBuf<float>* buf : {&capacity_, &wireDist_, &fixedLength_, &fixedUsage_})
        *buf = DevBuf<float>(counters_, cells);
    for (DevBuf<int32_t>* buf : {&wires_, &vias_, &cost_, &viaCost_, &dist_, &prev_})
        *buf = DevBuf<int32_t>(counters_, cells);
    prefix_ = DevBuf<int64_t>(counters_, cells);
    prefix_.zero();  // no kernel writes layer 0

    const std::size_t layerSize = static_cast<std::size_t>(grid.N) * grid.N;
    owner_ = DevBuf<int32_t>(counters_, 2 * layerSize);
    finished_ = DevBuf<uint8_t>(counters_, layerSize);  // disjoint boxes: at most one per (x, y)
    stepCounts_ = DevBuf<int64_t>(counters_, 2);
    setOwners({});
}

void Engine::uploadStatic(const Snapshot& snapshot) {
    const Grid& g = snapshot.grid;
    if (g.L != grid_.L || g.X != grid_.X || g.Y != grid_.Y || g.N != grid_.N ||
        g.m1dir != grid_.m1dir)
        throw std::invalid_argument("the snapshot's grid is not the engine's");
    capacity_.upload(snapshot.capacity);
    wireDist_.upload(snapshot.wireDist);
    fixedLength_.upload(snapshot.fixedLength);
    fixedUsage_.upload(snapshot.fixedUsage);
    sampleMemory();
}

void Engine::uploadDemand(const Demand& demand) {
    wires_.upload(demand.wires);
    vias_.upload(demand.vias);
}

void Engine::downloadDemand(Demand& demand) const {
    wires_.download(demand.wires);
    vias_.download(demand.vias);
}

void Engine::computeCosts(const CostParams& params) {
    if (params.unitShortDiscounted.size() != static_cast<std::size_t>(grid_.L))
        throw std::invalid_argument("unitShortDiscounted needs one value per layer");
    launchCosts(params);
    launchPrefix();
    sampleMemory();
}

void Engine::loadCosts(const std::vector<int32_t>& cost, const std::vector<int32_t>& viaCost) {
    cost_.upload(cost);
    viaCost_.upload(viaCost);
    launchPrefix();
}

void Engine::downloadCosts(std::vector<int32_t>& cost, std::vector<int32_t>& viaCost) const {
    cost_.download(cost);
    viaCost_.download(viaCost);
}

void Engine::downloadPrefix(std::vector<int64_t>& prefix) const { prefix_.download(prefix); }

void Engine::setOwners(const std::vector<Box>& eboxes) {
    const int N = grid_.N, layerSize = N * N;
    std::vector<int32_t> owner(owner_.size(), -1);
    for (std::size_t i = 0; i < eboxes.size(); ++i) {
        const Box& b = eboxes[i];
        if (b.lx < 0 || b.ly < 0 || b.lx > b.ux || b.ly > b.uy || b.ux >= grid_.X || b.uy >= grid_.Y)
            throw std::invalid_argument("box " + std::to_string(i) + " is not inside the layout");
        for (int x = b.lx; x <= b.ux; ++x)
            for (int y = b.ly; y <= b.uy; ++y) {
                int32_t& cell = owner[layerSize + x * N + y];
                if (cell >= 0)
                    throw std::invalid_argument("boxes " + std::to_string(cell) + " and " +
                                                std::to_string(i) + " overlap");
                cell = static_cast<int32_t>(i);
            }
        for (int y = b.ly; y <= b.uy; ++y)
            std::fill_n(owner.begin() + y * N + b.lx, b.ux - b.lx + 1, static_cast<int32_t>(i));
    }
    owner_.upload(owner);
    finished_.zero();
    owners_ = static_cast<int>(eboxes.size());
    sampleMemory();
}

void Engine::setSources(const std::vector<cell_t>& cells) {
    for (cell_t c : cells)
        if (c < 0 || c >= grid_.cells())
            throw std::invalid_argument("source cell " + std::to_string(c) + " is not in the grid");
    if (cells.size() > sources_.size()) sources_ = DevBuf<cell_t>(counters_, cells.size());
    if (!cells.empty())
        detail::copyToDevice(sources_.get(), cells.data(), cells.size() * sizeof(cell_t));
    launchSetSources(static_cast<int>(cells.size()));
}

void Engine::setFinished(int owner, bool finished) {
    if (owner < 0 || owner >= owners_)
        throw std::invalid_argument("there is no owner " + std::to_string(owner));
    // a memset of device memory is queued like a launch, whereas a copy would synchronise
    SGR_CUDA(cudaMemset(finished_.get() + owner, finished, 1));
}

template <class Launch>
StepStat Engine::traceStep(char axis, int round, Launch launch) {
    using Clock = std::chrono::steady_clock;
    stepCounts_.zero();
    SGR_CUDA(cudaDeviceSynchronize());
    const Clock::time_point start = Clock::now();
    launch();
    SGR_CUDA(cudaDeviceSynchronize());
    const double us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    std::vector<int64_t> counts;
    stepCounts_.download(counts);
    return {axis, round, counts[0], counts[1], us};
}

void Engine::runSchedule(std::vector<StepStat>* stats, std::optional<int> rounds) {
    const int count = rounds.value_or(config_.rounds);
    if (count < 0) throw std::invalid_argument("negative number of rounds");
    if (!config_.trace) {
        if (stats) throw std::invalid_argument("step statistics need trace mode");
        launchReset();
        launchVia(false);
        for (int round = 0; round < count; ++round) {
            // H and V work on different layers, so their order does not matter
            launchSweep("sweep_hv", 1, 1, false);
            launchVia(false);
        }
        return;
    }

    std::vector<StepStat> steps;
    const int firstV = grid_.vertical(1) ? 1 : 2, firstH = 3 - firstV;
    // the reset only raises dist, so it has nothing to count
    steps.push_back(traceStep('R', 0, [&] { launchReset(); }));
    steps.push_back(traceStep('Z', 0, [&] { launchVia(true); }));
    for (int round = 0; round < count; ++round) {
        steps.push_back(traceStep('H', round, [&] { launchSweep("sweep_h", firstH, 2, true); }));
        steps.push_back(traceStep('V', round, [&] { launchSweep("sweep_v", firstV, 2, true); }));
        steps.push_back(traceStep('Z', round, [&] { launchVia(true); }));
    }
    if (stats) *stats = std::move(steps);
}

void Engine::downloadDist(std::vector<int32_t>& dist, std::vector<int32_t>& prev) const {
    dist_.download(dist);
    prev_.download(prev);
}

void Engine::sampleMemory() { peakUsed_ = std::max(peakUsed_, usedDeviceBytes()); }

}  // namespace sgr
