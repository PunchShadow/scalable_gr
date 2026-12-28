// The reference kernel: the cheapest pass over the cells of a sweep. It has the launch
// geometry and the arrays of the sweep kernel but no dependency between cells: every cell
// reads its owner, dist and prefix once and stores its dist, unchanged, once.

#include "gpu/rows.h"

namespace sgr {
namespace {

__global__ void referenceKernel(View v, const int64_t* prefix, int firstLayer, int layerStep) {
    const int l = layerOfBlock(firstLayer, layerStep);
    if (!blockHasRow(v.g, l)) return;
    const RowRun r = rowRun(v, l);
    for (int k = 0; k < r.n; ++k) {
        // never true, which the compiler does not know: it has to load both values in full
        const bool impossible = (r.owner[k] == INT32_MIN) | (prefix[r.first + k] == INT64_MIN);
        v.dist[r.first + k] += impossible;
    }
}

}  // namespace

void Engine::launchReference(int firstLayer, int layerStep) {
    if (firstLayer >= grid_.L) return;  // no such layer
    const View v{grid_, owner_.get(), finished_.get(), dist_.get(), prev_.get(), stepCounts_.get()};
    SGR_LAUNCH(counters_, "ref",
               referenceKernel<<<rowBlocks(grid_, firstLayer, layerStep), SWEEP_THREADS>>>(
                   v, prefix_.get(), firstLayer, layerStep));
}

}  // namespace sgr
