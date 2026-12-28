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

    // Where the owners of a layer's cells begin; they go by index within the layer.
    __device__ __forceinline__ int layerOwner(int l) const {
        return g.vertical(l) ? g.N * g.N : 0;
    }
};

// One block per row (blockIdx.x) and layer (blockIdx.y); each thread takes up to MAX_RUN
// consecutive cells.
struct RowRun {
    int len;       // of the row, 0 for a block without a row
    int lo, n;     // the thread's cells
    cell_t first;  // the cell at lo
    int owner;     // index of its owner. No pointer: with a null one for no row, the compiler
                   // would fall back to generic instead of global loads
};

__device__ __forceinline__ RowRun rowRun(const View& v, int firstLayer, int layerStep) {
    const Grid& g = v.g;
    const int l = firstLayer + blockIdx.y * layerStep, row = blockIdx.x;
    if (row >= g.acrossLen(l)) return {0, 0, 0, 0, 0};
    const int len = g.alongLen(l), run = (len + SWEEP_THREADS - 1) / SWEEP_THREADS;
    const int lo = min(static_cast<int>(threadIdx.x) * run, len);
    return {len, lo, min(run, len - lo), l * g.N * g.N + row * g.N + lo,
            v.layerOwner(l) + row * g.N + lo};
}

// The blocks for the wire layers firstLayer, firstLayer + layerStep, ...
inline dim3 rowBlocks(const Grid& g, int firstLayer, int layerStep) {
    return dim3(std::max(g.X, g.Y), (g.L - 1 - firstLayer) / layerStep + 1);
}

}  // namespace sgr
