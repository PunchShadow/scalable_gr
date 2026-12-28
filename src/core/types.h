#pragma once

#include <cstdint>

namespace sgr {

using cell_t = int32_t;

constexpr int32_t INF_DIST = 1'000'000'000;
// INF and MAX_COST of GGR's GPURouter.cu.
constexpr int32_t GGR_INF_COST = 10'000'000;
constexpr int KAPPA = 8;

// GCell coordinates, both ends inclusive.
struct Box {
    int lx, ly, ux, uy;
};

}  // namespace sgr
