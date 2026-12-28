#pragma once

// Device memory and launch accounting. This header needs no CUDA header, so that
// host-only sources can include engine.h.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sgr {

struct Counters {
    std::map<std::string, uint64_t> launches;  // by kernel
    // Bytes in live DevBufs, now and at most.
    uint64_t bytesAllocated = 0, peakBytes = 0;
};

// Throws std::runtime_error naming `call` unless `error` (a cudaError_t) is cudaSuccess.
void checkCuda(int error, const char* call);
// checkCuda for the launch that was just made.
void checkLaunch(const char* name);

// The PCI address of a device, under which nvidia-smi knows it as well.
std::string pciBusId(int device);

// Runs a CUDA API call and throws with its text if it fails.
#define SGR_CUDA(...) ::sgr::checkCuda(__VA_ARGS__, #__VA_ARGS__)

// Every kernel launch goes through this, so that `launches` is the real number of
// launches: SGR_LAUNCH(counters, "name", kernel<<<blocks, threads>>>(args));
// Variadic because the commas of <<< >>> separate macro arguments. Does not synchronise.
#define SGR_LAUNCH(counters, name, ...)  \
    do {                                 \
        ++(counters).launches[name];     \
        __VA_ARGS__;                     \
        ::sgr::checkLaunch(name);        \
    } while (0)

namespace detail {
void* deviceAlloc(std::size_t bytes);
void deviceFree(void* p) noexcept;
void deviceZero(void* p, std::size_t bytes);
void copyToDevice(void* dst, const void* src, std::size_t bytes);
void copyToHost(void* dst, const void* src, std::size_t bytes);
void* pinnedAlloc(std::size_t bytes);
void pinnedFree(void* p) noexcept;
}  // namespace detail

// An array in device memory, uninitialised at first. The Counters must outlive it.
template <class T>
class DevBuf {
public:
    DevBuf() = default;
    DevBuf(Counters& counters, std::size_t size) : counters_(&counters), size_(size) {
        if (size == 0) return;
        data_ = static_cast<T*>(detail::deviceAlloc(bytes()));
        counters.bytesAllocated += bytes();
        counters.peakBytes = std::max(counters.peakBytes, counters.bytesAllocated);
    }
    DevBuf(DevBuf&& other) noexcept { swap(other); }
    DevBuf& operator=(DevBuf&& other) noexcept {
        DevBuf taken(std::move(other));
        swap(taken);
        return *this;
    }
    ~DevBuf() {
        if (!data_) return;
        detail::deviceFree(data_);
        counters_->bytesAllocated -= bytes();
    }

    T* get() { return data_; }
    const T* get() const { return data_; }
    std::size_t size() const { return size_; }
    std::size_t bytes() const { return size_ * sizeof(T); }

    void zero() { detail::deviceZero(data_, bytes()); }
    // The sizes must agree.
    void upload(const std::vector<T>& from) {
        if (from.size() != size_)
            throw std::invalid_argument("upload of " + std::to_string(from.size()) +
                                        " elements to a device buffer of " + std::to_string(size_));
        detail::copyToDevice(data_, from.data(), bytes());
    }
    void download(std::vector<T>& to) const {
        to.resize(size_);
        detail::copyToHost(to.data(), data_, bytes());
    }

private:
    void swap(DevBuf& other) noexcept {
        std::swap(counters_, other.counters_);
        std::swap(data_, other.data_);
        std::swap(size_, other.size_);
    }

    Counters* counters_ = nullptr;
    T* data_ = nullptr;
    std::size_t size_ = 0;
};

// Page-locked host memory that kernels write directly, under the same address. What
// they wrote is there after a synchronisation, without a copy.
template <class T>
class PinnedBuf {
public:
    PinnedBuf() = default;
    explicit PinnedBuf(std::size_t size)
        : data_(static_cast<T*>(detail::pinnedAlloc(size * sizeof(T)))), size_(size) {}
    T* get() { return data_.get(); }
    const T* get() const { return data_.get(); }
    std::size_t size() const { return size_; }

private:
    struct Free {
        void operator()(T* p) const noexcept { detail::pinnedFree(p); }
    };
    std::unique_ptr<T, Free> data_;
    std::size_t size_ = 0;
};

}  // namespace sgr
