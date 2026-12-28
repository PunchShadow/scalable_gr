#include "gpu/device.h"

#include <cuda_runtime.h>

#include <cstdio>

namespace sgr {

void checkCuda(int error, const char* call) {
    if (error == cudaSuccess) return;
    cudaGetLastError();  // clear it, or checkLaunch would blame the next launch
    throw std::runtime_error(std::string(call) + ": " +
                             cudaGetErrorString(static_cast<cudaError_t>(error)));
}

void checkLaunch(const char* name) {
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) checkCuda(error, (std::string("launch of ") + name).c_str());
}

namespace detail {

void* deviceAlloc(std::size_t bytes) {
    void* p = nullptr;
    SGR_CUDA(cudaMalloc(&p, bytes));
    return p;
}

// Called by destructors, so a failure is reported instead of thrown.
void deviceFree(void* p) noexcept {
    const cudaError_t error = cudaFree(p);
    if (error == cudaSuccess) return;
    cudaGetLastError();  // clear it, or checkLaunch would blame the next launch
    std::fprintf(stderr, "cudaFree: %s\n", cudaGetErrorString(error));
}

void deviceZero(void* p, std::size_t bytes) { SGR_CUDA(cudaMemset(p, 0, bytes)); }

void copyToDevice(void* dst, const void* src, std::size_t bytes) {
    SGR_CUDA(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
}

void copyToHost(void* dst, const void* src, std::size_t bytes) {
    SGR_CUDA(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost));
}

}  // namespace detail
}  // namespace sgr
