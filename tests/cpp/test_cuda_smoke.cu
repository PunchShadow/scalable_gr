#include <cuda_runtime.h>

#include <catch2/catch.hpp>
#include <numeric>
#include <vector>

namespace {

__global__ void writeDoubledIndex(int* a, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] = 2 * i;
}

}  // namespace

TEST_CASE("cuda smoke") {
    constexpr int n = 1 << 20;
    constexpr int threads = 256;

    int* dev = nullptr;
    REQUIRE(cudaMalloc(&dev, n * sizeof(int)) == cudaSuccess);
    writeDoubledIndex<<<(n + threads - 1) / threads, threads>>>(dev, n);
    REQUIRE(cudaGetLastError() == cudaSuccess);

    std::vector<int> host(n);
    REQUIRE(cudaMemcpy(host.data(), dev, n * sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess);
    REQUIRE(cudaFree(dev) == cudaSuccess);

    const long long sumOnHost = std::accumulate(host.begin(), host.end(), 0LL);
    REQUIRE(sumOnHost == 1099510579200LL);  // 2 * (n-1)*n/2
}
