// The sweep-sharing kernels: every launch works on the whole layout and so on the boxes
// of all nets of a batch. The semantics are those of src/ref/cpu_maze.cpp, cell for cell.
//
// A cell takes the best candidate from the other cells of its line: the via stack of
// its (x, y), or the run of cells in its row that have the same owner. Two properties
// make the result independent of the timing of threads:
//   - each cell is written by one thread only, and no thread reads a cell after another
//     may have written it, so that all candidates come from before the launch;
//   - candidates are compared by (cost, source cell), a total order, so the best one does
//     not depend on the order in which a scan combines them.

#include <cuda_runtime.h>

#include <algorithm>

#include "gpu/engine.h"

namespace sgr {
namespace {

constexpr int CELL_THREADS = 256;   // of the kernels with one thread per cell or via stack
constexpr int SWEEP_THREADS = 256;  // of a block, which handles one row
constexpr int MAX_RUN = Engine::MAX_N / SWEEP_THREADS;  // cells per thread

// The state of a schedule as the kernels see it.
struct View {
    Grid g;
    const int32_t* owner;
    const uint8_t* finished;
    int32_t *dist, *prev;
    int64_t* counts;  // D and ties

    // The owners of a layer's cells, by index within the layer.
    __device__ __forceinline__ const int32_t* layerOwner(int l) const {
        return owner + (g.vertical(l) ? g.N * g.N : 0);
    }
};

// A source of a line: its dist minus or plus its position. Adding a position to
// none() must not overflow.
struct Best {
    int64_t key;
    cell_t cell;
};

__device__ __forceinline__ Best none() { return {INT64_MAX / 2, INT32_MAX}; }

__device__ __forceinline__ Best better(Best a, Best b) {
    return a.key < b.key || (a.key == b.key && a.cell < b.cell) ? a : b;
}

__device__ __forceinline__ Best sourceBelow(int32_t dist, int64_t pos, cell_t c) {
    return dist < INF_DIST ? Best{dist - pos, c} : none();
}

__device__ __forceinline__ Best sourceAbove(int32_t dist, int64_t pos, cell_t c) {
    return dist < INF_DIST ? Best{dist + pos, c} : none();
}

// The better of the best sources on both sides, as a candidate for position pos.
__device__ __forceinline__ Best candidate(Best below, Best above, int64_t pos) {
    return better({below.key + pos, below.cell}, {above.key - pos, above.cell});
}

struct Counts {
    int decreased = 0, ties = 0;
};

__device__ __forceinline__ void settle(const View& v, cell_t c, int32_t old, Best cand, Counts& n) {
    if (cand.key >= INF_DIST) return;
    if (cand.key < old) {
        v.dist[c] = static_cast<int32_t>(cand.key);
        v.prev[c] = cand.cell;
        ++n.decreased;
    } else if (cand.key == old) {
        ++n.ties;
    }
}

template <bool COUNTING>
__device__ __forceinline__ void report(const View& v, const Counts& n) {
    if (!COUNTING) return;
    auto* total = reinterpret_cast<unsigned long long*>(v.counts);
    if (n.decreased) atomicAdd(total, static_cast<unsigned long long>(n.decreased));
    if (n.ties) atomicAdd(total + 1, static_cast<unsigned long long>(n.ties));
}

__global__ void initDistKernel(int32_t* dist, int32_t* prev, int cells) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cells) return;
    dist[c] = INF_DIST;
    prev[c] = c;
}

__global__ void sourcesKernel(int32_t* dist, const cell_t* sources, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dist[sources[i]] = 0;
}

// One thread per cell of the storage.
__global__ void resetKernel(View v) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, layerSize = v.g.N * v.g.N;
    if (c >= v.g.cells()) return;
    const int owner = v.layerOwner(c / layerSize)[c % layerSize];
    if (owner < 0) return;
    if (v.finished[owner] || v.dist[c] > 0) v.dist[c] = INF_DIST;
    v.prev[c] = c;
}

// One thread per (x, y), which scans its stack upwards and then downwards.
template <bool COUNTING>
__global__ void viaKernel(View v, const int32_t* viaCost) {
    const Grid& g = v.g;
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= g.X * g.Y) return;
    const int x = t / g.Y, y = t % g.Y;
    if (v.owner[y * g.N + x] < 0) return;

    int32_t old[Engine::MAX_LAYERS];
    int64_t pos[Engine::MAX_LAYERS];
    Best below[Engine::MAX_LAYERS];
    Best best = none();
    int64_t height = 0;
    for (int l = 0; l < g.L; ++l) {
        const cell_t c = g.idx(l, x, y);
        old[l] = v.dist[c];
        pos[l] = height;
        below[l] = best;
        best = better(best, sourceBelow(old[l], height, c));
        height += viaCost[c];
    }
    best = none();
    Counts n;
    for (int l = g.L - 1; l >= 0; --l) {
        const cell_t c = g.idx(l, x, y);
        settle(v, c, old[l], candidate(below[l], best, pos[l]), n);
        best = better(best, sourceAbove(old[l], pos[l], c));
    }
    report<COUNTING>(v, n);
}

// What a stretch of a row passes on to the cells after it: the best source since the
// last border between segments, and whether there is such a border in the stretch.
struct Carry {
    Best best;
    bool border;
};

__device__ __forceinline__ Carry join(const Carry& first, const Carry& second) {
    return second.border ? second : Carry{better(first.best, second.best), first.border};
}

// One block per row, one layer per blockIdx.y. A segment is a maximal run of cells of the
// same owner; cells without an owner are never sources. Each thread takes up to MAX_RUN
// consecutive cells. It first computes what its cells pass on in both directions, the
// block scans that over the threads, and then each thread settles its own cells.
template <bool COUNTING>
__global__ void sweepKernel(View v, const int64_t* prefix, int firstLayer, int layerStep) {
    __shared__ Carry up[SWEEP_THREADS], down[SWEEP_THREADS];
    const Grid& g = v.g;
    const int l = firstLayer + blockIdx.y * layerStep, row = blockIdx.x;
    if (row >= g.acrossLen(l)) return;  // the whole block
    const int len = g.alongLen(l), run = (len + SWEEP_THREADS - 1) / SWEEP_THREADS;
    const int t = threadIdx.x, lo = min(t * run, len), n = min(run, len - lo);
    const cell_t first = l * g.N * g.N + row * g.N + lo;
    const int32_t* owner = v.layerOwner(l) + row * g.N + lo;

    int32_t old[MAX_RUN];
    int64_t pos[MAX_RUN];
    bool starts[MAX_RUN], ends[MAX_RUN], owned[MAX_RUN];
    for (int k = 0; k < n; ++k) {
        const int own = owner[k];
        owned[k] = own >= 0;
        starts[k] = lo + k == 0 || owner[k - 1] != own;
        ends[k] = lo + k + 1 == len || owner[k + 1] != own;
        old[k] = owned[k] ? v.dist[first + k] : INF_DIST;
        pos[k] = prefix[first + k];
    }

    Carry passed{none(), false};
    for (int k = 0; k < n; ++k) {
        if (starts[k]) passed = {none(), true};
        passed.best = better(passed.best, sourceBelow(old[k], pos[k], first + k));
    }
    up[t] = passed;
    passed = {none(), false};
    for (int k = n - 1; k >= 0; --k) {
        if (ends[k]) passed = {none(), true};
        passed.best = better(passed.best, sourceAbove(old[k], pos[k], first + k));
    }
    down[t] = passed;
    __syncthreads();

    // afterwards up[t] covers the threads 0..t and down[t] the threads t..last
    for (int d = 1; d < SWEEP_THREADS; d *= 2) {
        const Carry before = t >= d ? up[t - d] : Carry{none(), false};
        const Carry after = t + d < SWEEP_THREADS ? down[t + d] : Carry{none(), false};
        __syncthreads();
        up[t] = join(before, up[t]);
        down[t] = join(after, down[t]);
        __syncthreads();
    }

    Best below[MAX_RUN];
    Best best = t > 0 ? up[t - 1].best : none();
    for (int k = 0; k < n; ++k) {
        if (starts[k]) best = none();
        below[k] = best;
        best = better(best, sourceBelow(old[k], pos[k], first + k));
    }
    best = t + 1 < SWEEP_THREADS ? down[t + 1].best : none();
    Counts counts;
    for (int k = n - 1; k >= 0; --k) {
        if (ends[k]) best = none();
        if (owned[k]) settle(v, first + k, old[k], candidate(below[k], best, pos[k]), counts);
        best = better(best, sourceAbove(old[k], pos[k], first + k));
    }
    report<COUNTING>(v, counts);
}

int blocksFor(int items) { return (items + CELL_THREADS - 1) / CELL_THREADS; }

}  // namespace

void Engine::launchSetSources(int count) {
    SGR_LAUNCH(counters_, "init_dist",
               initDistKernel<<<blocksFor(grid_.cells()), CELL_THREADS>>>(dist_.get(), prev_.get(),
                                                                          grid_.cells()));
    if (count > 0)
        SGR_LAUNCH(counters_, "set_sources",
                   sourcesKernel<<<blocksFor(count), CELL_THREADS>>>(dist_.get(), sources_.get(),
                                                                     count));
}

void Engine::launchReset() {
    const View v{grid_, owner_.get(), finished_.get(), dist_.get(), prev_.get(), stepCounts_.get()};
    SGR_LAUNCH(counters_, "reset", resetKernel<<<blocksFor(grid_.cells()), CELL_THREADS>>>(v));
}

void Engine::launchVia(const char* name, bool counting) {
    const View v{grid_, owner_.get(), finished_.get(), dist_.get(), prev_.get(), stepCounts_.get()};
    const auto kernel = counting ? viaKernel<true> : viaKernel<false>;
    SGR_LAUNCH(counters_, name,
               kernel<<<blocksFor(grid_.X * grid_.Y), CELL_THREADS>>>(v, viaCost_.get()));
}

void Engine::launchSweep(const char* name, int firstLayer, int layerStep, bool counting) {
    if (firstLayer >= grid_.L) return;  // no such layer
    const View v{grid_, owner_.get(), finished_.get(), dist_.get(), prev_.get(), stepCounts_.get()};
    const dim3 rows(std::max(grid_.X, grid_.Y), (grid_.L - 1 - firstLayer) / layerStep + 1);
    const auto kernel = counting ? sweepKernel<true> : sweepKernel<false>;
    SGR_LAUNCH(counters_, name,
               kernel<<<rows, SWEEP_THREADS>>>(v, prefix_.get(), firstLayer, layerStep));
}

}  // namespace sgr
