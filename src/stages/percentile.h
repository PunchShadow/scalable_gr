#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace sgr {

// The p-th percentile by nearest rank, sorted[ceil(p n) - 1], of at least one value, for
// 0 < p <= 1. Reorders the values. The rank is computed in integers, with p taken to six
// decimals: 0.99f is slightly more than 0.99, which would push ceil(p n) up by one.
inline float percentile(std::vector<float>& values, float p) {
    const int64_t n = static_cast<int64_t>(values.size()), scale = 1'000'000;
    const int64_t rank = (std::llround(double(p) * scale) * n + scale - 1) / scale;
    const auto nth = values.begin() + (std::clamp<int64_t>(rank, 1, n) - 1);
    std::nth_element(values.begin(), nth, values.end());
    return *nth;
}

}  // namespace sgr
