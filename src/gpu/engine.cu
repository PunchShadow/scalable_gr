#include "gpu/engine.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>

#include "core/error.h"

namespace sgr {
namespace {

uint64_t usedDeviceBytes() {
    std::size_t free = 0, total = 0;
    SGR_CUDA(cudaMemGetInfo(&free, &total));
    return total - free;
}

// Copies to the start of a buffer, which is replaced by a larger one when too small.
template <class T>
void uploadGrowing(DevBuf<T>& buf, Counters& counters, const std::vector<T>& from) {
    if (from.empty()) return;
    if (from.size() > buf.size()) buf = DevBuf<T>(counters, from.size() + from.size() / 2);
    detail::copyToDevice(buf.get(), from.data(), from.size() * sizeof(T));
}

// The time of the launches from an idle GPU to an idle GPU.
template <class Launch>
double microsOf(Launch launch) {
    using Clock = std::chrono::steady_clock;
    SGR_CUDA(cudaDeviceSynchronize());
    const Clock::time_point start = Clock::now();
    launch();
    SGR_CUDA(cudaDeviceSynchronize());
    return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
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

void Engine::updateDemand(const Demand& demand, const std::vector<cell_t>& wireCells,
                          const std::vector<cell_t>& viaCells) {
    const std::size_t cells = grid_.cells();
    if (demand.wires.size() != cells || demand.vias.size() != cells)
        throw std::invalid_argument("the demand is not that of the engine's grid");
    std::vector<int32_t> update(wireCells);
    update.insert(update.end(), viaCells.begin(), viaCells.end());
    for (cell_t c : update)
        if (c < 0 || c >= grid_.cells())
            throw std::invalid_argument("demand cell " + std::to_string(c) + " is not in the grid");
    if (update.empty()) return;
    update.reserve(2 * update.size());
    for (cell_t c : wireCells) update.push_back(demand.wires[c]);
    for (cell_t c : viaCells) update.push_back(demand.vias[c]);
    uploadGrowing(demandUpdate_, counters_, update);
    launchDemand(static_cast<int>(wireCells.size()), static_cast<int>(viaCells.size()));
}

void Engine::computeCosts(const CostParams& params, CostTrace* trace) {
    if (params.unitShortDiscounted.size() != static_cast<std::size_t>(grid_.L))
        throw std::invalid_argument("unitShortDiscounted needs one value per layer");
    if (trace && !config_.trace) throw std::invalid_argument("a cost trace needs trace mode");
    if (trace) {
        if (hasCosts_)  // dist is free between batches, a buffer of its own would add to the peak
            SGR_CUDA(cudaMemcpy(dist_.get(), cost_.get(), cost_.bytes(), cudaMemcpyDeviceToDevice));
        trace->us = microsOf([&] {
            launchCosts(params);
            launchPrefix();
        });
        trace->changedEdges.reset();
        if (hasCosts_) {
            stepCounts_.zero();
            launchCostChanged();
            std::vector<int64_t> counts;
            stepCounts_.download(counts);
            trace->changedEdges = counts[0];
        }
    } else {
        launchCosts(params);
        launchPrefix();
    }
    hasCosts_ = true;
    sampleMemory();
}

void Engine::loadCosts(const std::vector<int32_t>& cost, const std::vector<int32_t>& viaCost) {
    cost_.upload(cost);
    viaCost_.upload(viaCost);
    launchPrefix();
    hasCosts_ = true;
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
    uploadGrowing(sources_, counters_, cells);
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
    stepCounts_.zero();
    const double us = microsOf(launch);
    std::vector<int64_t> counts;
    stepCounts_.download(counts);
    return {axis, round, counts[0], counts[1], us};
}

int64_t Engine::traceRound(int round, std::vector<StepStat>& steps) {
    const int firstH = firstLayer(false), firstV = firstLayer(true);
    steps.push_back(traceStep('H', round, [&] { launchSweep("sweep_h", firstH, 2, true); }));
    steps.push_back(traceStep('V', round, [&] { launchSweep("sweep_v", firstV, 2, true); }));
    steps.push_back(traceStep('Z', round, [&] { launchVia("via", true); }));
    int64_t changed = 0;
    for (std::size_t i = steps.size() - 3; i < steps.size(); ++i) changed += steps[i].D;
    return changed;
}

void Engine::runSchedule(std::vector<StepStat>* stats, std::optional<int> rounds) {
    const int count = rounds.value_or(config_.rounds);
    if (count < 0) throw std::invalid_argument("negative number of rounds");
    if (!config_.trace) {
        if (stats) throw std::invalid_argument("step statistics need trace mode");
        launchReset();
        launchVia("via", false);
        for (int round = 0; round < count; ++round) {
            // H and V work on different layers, so their order does not matter
            launchSweep("sweep_hv", 1, 1, false);
            launchVia("via", false);
        }
        return;
    }

    std::vector<StepStat> steps;
    // the reset only raises dist, so it has nothing to count
    steps.push_back(traceStep('R', 0, [&] { launchReset(); }));
    steps.push_back(traceStep('Z', 0, [&] { launchVia("via", true); }));
    for (int round = 1; round <= count; ++round) traceRound(round, steps);
    if (stats) *stats = std::move(steps);
}

// Reading back a count per round is part of the algorithm here, so timed mode does it as
// well. There the counting sweeps are launched under the name "converge", two per round.
void Engine::runUntilConverged(std::vector<StepStat>* stats) {
    runSchedule(stats, 0);  // the reset and the first via step
    if (config_.trace) {
        std::vector<StepStat> unused;
        std::vector<StepStat>& steps = stats ? *stats : unused;
        for (int round = 1; round <= MAX_ROUNDS && traceRound(round, steps) > 0; ++round) {}
        return;
    }
    std::vector<int64_t> counts;
    for (int round = 0; round < MAX_ROUNDS; ++round) {
        stepCounts_.zero();
        launchSweep("converge", 1, 1, true);
        launchVia("converge", true);
        stepCounts_.download(counts);
        if (counts[0] == 0) return;
    }
}

KernelTimes Engine::timeKernels(int warmUps, int repeat) {
    runSchedule(nullptr, 0);
    DevBuf<int32_t> dist(counters_, dist_.size()), prev(counters_, prev_.size());
    const auto copy = [](DevBuf<int32_t>& to, const DevBuf<int32_t>& from) {
        SGR_CUDA(cudaMemcpy(to.get(), from.get(), from.bytes(), cudaMemcpyDeviceToDevice));
    };
    copy(dist, dist_);
    copy(prev, prev_);

    const int firstH = firstLayer(false), firstV = firstLayer(true);
    KernelTimes times;
    for (int i = -warmUps; i < repeat; ++i) {
        const auto time = [&](std::vector<double>& to, const auto& launch) {
            copy(dist_, dist);
            copy(prev_, prev);
            const double us = microsOf(launch);
            if (i >= 0) to.push_back(us);
        };
        time(times.reset, [&] { launchReset(); });
        time(times.via, [&] { launchVia("via", false); });
        time(times.sweepH, [&] { launchSweep("sweep_h", firstH, 2, false); });
        time(times.sweepV, [&] { launchSweep("sweep_v", firstV, 2, false); });
        // these change nothing
        time(times.refH, [&] { launchReference(firstH, 2); });
        time(times.refV, [&] { launchReference(firstV, 2); });
    }
    return times;
}

void Engine::downloadDist(std::vector<int32_t>& dist) const { dist_.download(dist); }

void Engine::downloadDist(std::vector<int32_t>& dist, std::vector<int32_t>& prev) const {
    dist_.download(dist);
    prev_.download(prev);
}

void Engine::beginBatch(const std::vector<const RerouteTask*>& tasks) {
    std::vector<Box> eboxes;
    std::vector<cell_t> sources, cells;
    std::vector<int32_t> netTerm{0}, termCell{0}, attached;
    std::vector<int> termsLeft;
    for (const RerouteTask* task : tasks) {
        const auto reject = [&](const char* why) {
            throw std::invalid_argument("the task of net " + std::to_string(task->net) + why);
        };
        if (task->terms.empty()) reject(" has no terminal");
        if (task->exclusive && tasks.size() > 1) reject(" is exclusive but not alone in its batch");
        const Box& b = task->ebox;
        for (const Terminal& term : task->terms) {
            for (cell_t c : term.cells) {
                int l = 0, x = -1, y = -1;
                if (c >= 0 && c < grid_.cells()) grid_.xyz(c, l, x, y);
                if (x < b.lx || x > b.ux || y < b.ly || y > b.uy)
                    reject(" has a terminal outside its ebox");
            }
            cells.insert(cells.end(), term.cells.begin(), term.cells.end());
            termCell.push_back(static_cast<int32_t>(cells.size()));
            attached.push_back(&term == &task->terms.front());
        }
        eboxes.push_back(b);
        const std::vector<cell_t>& first = task->terms.front().cells;
        sources.insert(sources.end(), first.begin(), first.end());
        netTerm.push_back(static_cast<int32_t>(attached.size()));
        termsLeft.push_back(static_cast<int>(task->terms.size()) - 1);
    }

    setOwners(eboxes);
    setSources(sources);
    batchNets_ = static_cast<int>(tasks.size());
    batchTerms_ = static_cast<int>(attached.size());
    batchExclusive_ = !tasks.empty() && tasks.front()->exclusive;
    termsLeft_ = std::move(termsLeft);
    unfinishedNets_ = 0;
    for (int i = 0; i < batchNets_; ++i) {
        unfinishedNets_ += termsLeft_[i] > 0;
        if (termsLeft_[i] == 0) setFinished(i, true);
    }

    std::vector<int32_t> packed;
    packed.reserve(netTerm.size() + termCell.size() + attached.size() + cells.size());
    for (const std::vector<int32_t>* part : {&netTerm, &termCell, &attached, &cells})
        packed.insert(packed.end(), part->begin(), part->end());
    uploadGrowing(batch_, counters_, packed);
    if (picks_.size() < 2 * tasks.size()) picks_ = DevBuf<int32_t>(counters_, 3 * tasks.size());
}

std::vector<AttachOutcome> Engine::attachStep(std::vector<StepStat>* stats,
                                              const std::function<void()>& beforeCommit) {
    if (batchDone()) throw std::logic_error("the batch has no net left to attach");
    if (batchExclusive_ || config_.converge)
        runUntilConverged(stats);
    else
        runSchedule(stats);
    if (beforeCommit) beforeCommit();

    const auto commit = [&] {
        launchSelect();
        for (;;) {
            const std::size_t size = static_cast<std::size_t>(batchNets_) * (2 + pathSlot_);
            if (attached_.size() < size) attached_ = PinnedBuf<int32_t>(size + size / 2);
            launchBacktrace();
            SGR_CUDA(cudaDeviceSynchronize());
            const int32_t* lengths = attached_.get() + batchNets_;
            const int longest = *std::max_element(lengths, lengths + batchNets_);
            if (longest <= pathSlot_) break;
            // the walk does not depend on what it has marked, so it can be repeated
            while (pathSlot_ < longest) pathSlot_ *= 2;
        }
    };
    if (stats)
        stats->push_back(traceStep('C', 0, commit));
    else
        commit();

    const int32_t *terms = attached_.get(), *lengths = terms + batchNets_;
    const cell_t* paths = lengths + batchNets_;
    std::vector<AttachOutcome> outcomes;
    outcomes.reserve(unfinishedNets_);
    for (int i = 0; i < batchNets_; ++i) {
        if (termsLeft_[i] == 0) continue;
        if (terms[i] >= 0 && lengths[i] == 0)
            throw InternalError("a backtrace on the GPU does not reach a source");
        const bool stalled = terms[i] < 0;
        termsLeft_[i] = stalled ? 0 : termsLeft_[i] - 1;
        const bool left = termsLeft_[i] == 0;
        unfinishedNets_ -= left;
        const cell_t* path = paths + static_cast<std::size_t>(i) * pathSlot_;
        outcomes.push_back({i, terms[i], {path, path + lengths[i]}, left && !stalled, stalled});
    }
    return outcomes;
}

void Engine::synchronize() const { SGR_CUDA(cudaDeviceSynchronize()); }

void Engine::sampleMemory() { peakUsed_ = std::max(peakUsed_, usedDeviceBytes()); }

}  // namespace sgr
