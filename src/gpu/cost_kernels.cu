// GGR's cost model, from Xplace cpp_to_py/gpugr/gr:
//   InCellUsage.cuh:6-34      myExp, inCellViaUsage, twoCellsViaUsage, inCellUsedArea,
//                             inCellViaCost
//   GPURouter.cu:304-319      calculateWireCost
//   GPURouter.cu:321-332      calculateViaCost
// The expressions keep GGR's order, types and implicit conversions (float operands,
// double constants), because the costs must be equal to the last digit. Ours differ
// in two ways: cells without a usable cost get GGR_INF_COST, and every cost is at
// least 1, without which a backtrace could run in a cycle.
// The prefix sums replace calculateCostSum (GPURouter.cu:435), which sums the other way.

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>

#include "gpu/engine.h"

namespace sgr {
namespace {

constexpr int COST_THREADS = 512;
constexpr int PREFIX_THREADS = 256;

// Passed by value: uploading it to a buffer would wait for all queued work.
struct LayerValues {
    float v[Engine::MAX_LAYERS];
};

__device__ __forceinline__ float myExp(float x) { return (1 << min(30, static_cast<int>(x))); }

__device__ __forceinline__ int inCellViaUsage(int idx, const int* vias, int N, int L) {
    const int below = idx / N / N - 1, y = idx / N % N, x = idx % N;
    int ans = 0;
    if (below + 2 < L) ans += vias[idx];                   // to the layer above
    if (below >= 0) ans += vias[below * N * N + x * N + y];  // from the layer below
    return ans;
}

__device__ __forceinline__ float twoCellsViaUsage(int idx, const int* vias, int N, int L) {
    return sqrt(0.5 * (inCellViaUsage(idx, vias, N, L) + inCellViaUsage(idx + 1, vias, N, L))) * 1.5;
}

__device__ __forceinline__ float inCellUsedArea(int idx, const int* wires, const float* fixed, int N) {
    float ans = 0;
    if (idx % N > 0) ans += fixed[idx - 1] + wires[idx - 1];
    if (idx % N + 1 < N) ans += fixed[idx] + wires[idx];
    return ans / 2;
}

__device__ __forceinline__ float inCellViaCost(int idx, const int* wires, const float* fixed,
                                               const float* capacity, float logisticSlope, int N) {
    return 1.0 / (1.0 + myExp(logisticSlope * (capacity[idx] - inCellUsedArea(idx, wires, fixed, N))));
}

// GGR's conversion to an integer cost, with our lower limit.
__device__ __forceinline__ int32_t toCost(float result) {
    return max(1, min(GGR_INF_COST, static_cast<int>(result)));
}

__global__ void wireCostKernel(int32_t* cost, const float* wireDist, const float* fixed,
                               const float* fixedLength, const int32_t* wires, const int32_t* vias,
                               const float* capacity, LayerValues unitShortCost,
                               float logisticSlope, int N, int L) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= L * N * N) return;
    if (idx < N * N || idx % N + 1 >= N || capacity[idx] < 0.01) {
        cost[idx] = GGR_INF_COST;
        return;
    }
    const int expectedLen = (fixed[idx] * fixedLength[idx] + wires[idx] * wireDist[idx]) / capacity[idx];
    const float remain = capacity[idx] - (fixed[idx] + wires[idx] + 1 + twoCellsViaUsage(idx, vias, N, L));
    const float result = wireDist[idx] + expectedLen / (1.0 + exp(logisticSlope * remain)) *
                                             unitShortCost.v[idx / N / N];
    cost[idx] = toCost(result);
}

__global__ void viaCostKernel(int32_t* viaCost, const int32_t* wires, const float* fixed,
                              const float* capacity, float unitViaMultiplier, float unitViaCost,
                              float logisticSlope, int N, int L) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= L * N * N) return;
    if (idx >= (L - 1) * N * N) {
        viaCost[idx] = GGR_INF_COST;
        return;
    }
    const int above = idx / N / N + 1, y = idx % (N * N) / N, x = idx % N;
    const float result =
        unitViaCost * (unitViaMultiplier + inCellViaCost(idx, wires, fixed, capacity, logisticSlope, N) +
                       inCellViaCost(above * N * N + x * N + y, wires, fixed, capacity, logisticSlope, N));
    viaCost[idx] = toCost(result);
}

// One block per row, given arrays that start at layer 1. Each thread sums a run of
// cells, the block scans those sums, and each thread then fills in its run.
__global__ void prefixKernel(const int32_t* cost, int64_t* prefix, int N) {
    __shared__ int64_t runSum[PREFIX_THREADS];
    cost += static_cast<int64_t>(blockIdx.x) * N;
    prefix += static_cast<int64_t>(blockIdx.x) * N;
    const int t = threadIdx.x, len = (N + PREFIX_THREADS - 1) / PREFIX_THREADS;
    const int lo = min(t * len, N), hi = min(lo + len, N);

    int64_t own = 0;
    for (int j = lo; j < hi; ++j) own += cost[j];
    runSum[t] = own;
    __syncthreads();
    for (int d = 1; d < PREFIX_THREADS; d *= 2) {
        const int64_t before = t >= d ? runSum[t - d] : 0;
        __syncthreads();
        runSum[t] += before;
        __syncthreads();
    }
    int64_t sum = runSum[t] - own;
    for (int j = lo; j < hi; ++j) {
        prefix[j] = sum;
        sum += cost[j];
    }
}

// Counts the cells where the arrays differ. Each thread sums over cells far apart, so that
// the atomic additions are few.
__global__ void costChangedKernel(const int32_t* cost, const int32_t* before, int64_t* count,
                                  int cells) {
    const int threads = gridDim.x * blockDim.x;
    int differ = 0;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < cells; c += threads)
        differ += cost[c] != before[c];
    if (differ)
        atomicAdd(reinterpret_cast<unsigned long long*>(count),
                  static_cast<unsigned long long>(differ));
}

}  // namespace

void Engine::launchCosts(const CostParams& p) {
    const int N = grid_.N, L = grid_.L;
    LayerValues unitShort{};
    std::copy(p.unitShortDiscounted.begin(), p.unitShortDiscounted.end(), unitShort.v);
    const int blocks = (grid_.cells() + COST_THREADS - 1) / COST_THREADS;
    SGR_LAUNCH(counters_, "cost_wire",
               wireCostKernel<<<blocks, COST_THREADS>>>(
                   cost_.get(), wireDist_.get(), fixedUsage_.get(), fixedLength_.get(), wires_.get(),
                   vias_.get(), capacity_.get(), unitShort, p.logisticSlope, N, L));
    SGR_LAUNCH(counters_, "cost_via",
               viaCostKernel<<<blocks, COST_THREADS>>>(
                   viaCost_.get(), wires_.get(), fixedUsage_.get(), capacity_.get(), p.viaMultiplier,
                   p.unitViaCost, p.logisticSlope, N, L));
}

void Engine::launchPrefix() {
    const int N = grid_.N, layerSize = N * N;
    SGR_LAUNCH(counters_, "cost_prefix",
               prefixKernel<<<(grid_.L - 1) * N, PREFIX_THREADS>>>(cost_.get() + layerSize,
                                                                  prefix_.get() + layerSize, N));
}

// Cells that are no wire edge always cost GGR_INF_COST and so never count.
void Engine::launchCostChanged() {
    SGR_LAUNCH(counters_, "cost_changed",
               costChangedKernel<<<256, 256>>>(cost_.get(), dist_.get(), stepCounts_.get(),
                                               grid_.cells()));
}

}  // namespace sgr
