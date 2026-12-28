// The kernels of an attachment step: ref::selectTarget, ref::backtrace and the growth of
// the routed sets, with one thread per net of the batch. The boxes of a batch are disjoint
// and a path stays in the box of its net, so no thread touches the cells of another.

#include <cuda_runtime.h>

#include "gpu/engine.h"

namespace sgr {
namespace {

constexpr int NET_THREADS = 32;  // few, to spread the nets over the GPU
constexpr int DEMAND_THREADS = 256;

// The arrays of the batch, see Engine::batch_.
struct BatchView {
    Grid g;
    int nets;
    const int32_t *netTerm, *termCell;
    int32_t* attached;
    const cell_t* cells;
    uint8_t* finished;
    int32_t *dist, *prev;
    int32_t* picks;
};

BatchView viewOf(const Grid& g, int nets, int terms, int32_t* batch, uint8_t* finished,
                 int32_t* dist, int32_t* prev, int32_t* picks) {
    int32_t* termCell = batch + nets + 1;
    int32_t* attached = termCell + terms + 1;
    return {g, nets, batch, termCell, attached, attached + terms, finished, dist, prev, picks};
}

// A net without a reachable terminal has stalled and counts as finished from here on.
__global__ void selectKernel(BatchView v) {
    const int net = blockIdx.x * blockDim.x + threadIdx.x;
    if (net >= v.nets) return;
    int32_t term = -1, best = INF_DIST;
    cell_t target = -1;
    if (!v.finished[net])
        for (int t = v.netTerm[net]; t < v.netTerm[net + 1]; ++t) {
            if (v.attached[t]) continue;
            // terminals and their cells come in ascending order: the first minimum wins
            for (int i = v.termCell[t]; i < v.termCell[t + 1]; ++i) {
                const int32_t d = v.dist[v.cells[i]];
                if (d < best) {
                    best = d;
                    term = t - v.netTerm[net];
                    target = v.cells[i];
                }
            }
        }
    if (term < 0) v.finished[net] = 1;
    v.picks[2 * net] = term;
    v.picks[2 * net + 1] = target;
}

// The cells of a hop, both ends included, join the routed set.
__device__ __forceinline__ void routeHop(const BatchView& v, cell_t from, cell_t to) {
    const Grid& g = v.g;
    const cell_t lo = min(from, to), hi = max(from, to);  // also the lower and the upper layer
    if (lo / g.N == hi / g.N) {  // a wire: one row of one layer
        for (cell_t c = lo; c <= hi; ++c) v.dist[c] = 0;
        return;
    }
    int l, x, y;
    g.xyz(lo, l, x, y);
    for (; l <= hi / (g.N * g.N); ++l) v.dist[g.idx(l, x, y)] = 0;
}

// Follows prev from the picked cell to the routed set, whose cells have prev = the cell
// itself since the reset, and marks everything on the way and the terminal as routed. It
// does not read dist, so a second launch after the same select does the same again. A
// length above `slot` tells the host that the path did not fit; 0 cells with a terminal
// means a chain that does not end.
__global__ void backtraceKernel(BatchView v, int32_t* outTerm, int32_t* outLength,
                                cell_t* outPath, int slot) {
    const int net = blockIdx.x * blockDim.x + threadIdx.x;
    if (net >= v.nets) return;
    const int32_t term = v.picks[2 * net];
    outTerm[net] = term;
    if (term < 0) {
        outLength[net] = 0;
        return;
    }
    cell_t* path = outPath + static_cast<int64_t>(net) * slot;
    int length = 0;
    for (cell_t c = v.picks[2 * net + 1];;) {
        if (length < slot) path[length] = c;
        if (++length > v.g.cells()) {
            outLength[net] = 0;
            return;
        }
        const cell_t p = v.prev[c];
        if (p == c) break;
        routeHop(v, c, p);
        c = p;
    }
    outLength[net] = length;

    const int first = v.netTerm[net], t = first + term;
    for (int i = v.termCell[t]; i < v.termCell[t + 1]; ++i) v.dist[v.cells[i]] = 0;
    v.attached[t] = 1;
    bool all = true;
    for (int i = first; i < v.netTerm[net + 1]; ++i) all = all && v.attached[i];
    if (all) v.finished[net] = 1;
}

// A cell given twice comes with the same value, so the order of the writes is irrelevant.
__global__ void demandKernel(int32_t* wires, int32_t* vias, const int32_t* update, int wireCount,
                             int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) (i < wireCount ? wires : vias)[update[i]] = update[count + i];
}

int blocksFor(int items, int threads) { return (items + threads - 1) / threads; }

}  // namespace

void Engine::launchSelect() {
    const BatchView v = viewOf(grid_, batchNets_, batchTerms_, batch_.get(), finished_.get(),
                               dist_.get(), prev_.get(), picks_.get());
    SGR_LAUNCH(counters_, "select",
               selectKernel<<<blocksFor(batchNets_, NET_THREADS), NET_THREADS>>>(v));
}

void Engine::launchBacktrace() {
    const BatchView v = viewOf(grid_, batchNets_, batchTerms_, batch_.get(), finished_.get(),
                               dist_.get(), prev_.get(), picks_.get());
    int32_t* out = attached_.get();
    SGR_LAUNCH(counters_, "backtrace",
               backtraceKernel<<<blocksFor(batchNets_, NET_THREADS), NET_THREADS>>>(
                   v, out, out + batchNets_, out + 2 * batchNets_, pathSlot_));
}

void Engine::launchDemand(int wireCount, int viaCount) {
    const int count = wireCount + viaCount;
    SGR_LAUNCH(counters_, "demand",
               demandKernel<<<blocksFor(count, DEMAND_THREADS), DEMAND_THREADS>>>(
                   wires_.get(), vias_.get(), demandUpdate_.get(), wireCount, count));
}

}  // namespace sgr
