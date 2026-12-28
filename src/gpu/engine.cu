#include "gpu/engine.h"

#include <cuda_runtime.h>

namespace sgr {
namespace {

uint64_t usedDeviceBytes() {
    std::size_t free = 0, total = 0;
    SGR_CUDA(cudaMemGetInfo(&free, &total));
    return total - free;
}

}  // namespace

Engine::Engine(const Grid& grid, const EngineConfig& config) : grid_(grid), config_(config) {
    SGR_CUDA(cudaSetDevice(config.device));
    baselineUsed_ = peakUsed_ = usedDeviceBytes();

    const std::size_t cells = grid.cells();
    for (DevBuf<float>* buf : {&capacity_, &wireDist_, &fixedLength_, &fixedUsage_})
        *buf = DevBuf<float>(counters_, cells);
    for (DevBuf<int32_t>* buf : {&wires_, &vias_, &cost_, &viaCost_})
        *buf = DevBuf<int32_t>(counters_, cells);
    unitShort_ = DevBuf<float>(counters_, grid.L);
    prefix_ = DevBuf<int64_t>(counters_, cells);
    prefix_.zero();  // no kernel writes layer 0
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
    unitShort_.upload(params.unitShortDiscounted);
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

void Engine::sampleMemory() { peakUsed_ = std::max(peakUsed_, usedDeviceBytes()); }

}  // namespace sgr
