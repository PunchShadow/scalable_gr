#pragma once

// What the sweep kernel and its reference kernel share, so that they stay comparable: the
// arrays and the way the rows of a layer are dealt out to blocks and threads.

#include <cuda_runtime.h>

#include <algorithm>

#include "gpu/engine.h"

namespace sgr {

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

// One block per row (blockIdx.x) and layer (blockIdx.y); each thread takes up to MAX_RUN
// consecutive cells. A kernel returns first of all if its block has no row: folding that
// case into RowRun as an empty run made the sweep kernel 5 % slower.
__device__ __forceinline__ int layerOfBlock(int firstLayer, int layerStep) {
    return firstLayer + blockIdx.y * layerStep;
}

__device__ __forceinline__ bool blockHasRow(const Grid& g, int l) {
    return static_cast<int>(blockIdx.x) < g.acrossLen(l);
}

struct RowRun {
    int len;               // of the row
    int lo, n;             // the thread's cells
    cell_t first;          // the cell at lo
    const int32_t* owner;  // of the cell at lo
};

__device__ __forceinline__ RowRun rowRun(const View& v, int l) {
    const Grid& g = v.g;
    const int row = blockIdx.x, t = threadIdx.x;
    const int len = g.alongLen(l), run = (len + SWEEP_THREADS - 1) / SWEEP_THREADS;
    const int lo = min(t * run, len), n = min(run, len - lo);
    return {len, lo, n, l * g.N * g.N + row * g.N + lo, v.layerOwner(l) + row * g.N + lo};
}

// The blocks for the wire layers firstLayer, firstLayer + layerStep, ...
inline dim3 rowBlocks(const Grid& g, int firstLayer, int layerStep) {
    return dim3(std::max(g.X, g.Y), (g.L - 1 - firstLayer) / layerStep + 1);
}

}  // namespace sgr
