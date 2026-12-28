#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "core/grid.h"

namespace sgr {

// Routes are multisets of edges and are kept exactly as written:
//   wire segment i of the CSR is (wireSeg[2i] = start cell, wireSeg[2i+1] =
//   length in unit edges, > 0) and netWireOff counts segments;
//   viaCell holds the lower cell of each via and netViaOff indexes it.

// State of a design after pattern routing (magic SGRSNAP1).
struct Snapshot {
    std::string design, init;
    Grid grid;
    int csrnScale = 0, microns = 0, stepX = 0, stepY = 0;
    double m2pitch = 0;
    float unitViaCost = 0;
    std::vector<float> unitShortVioCost;
    std::vector<int> layerWidth, layerPitch;
    std::vector<float> capacity, wireDist, fixedLength, fixedUsage;  // L*N*N each
    std::vector<int32_t> wires, vias;                                // demand, L*N*N each
    std::vector<int32_t> netNoroute, netBox /* lx,ly,ux,uy per net */, ovflNet;
    std::vector<int32_t> netPinOff /* nets+1 */, pinApOff /* pins+1 */, apCell;
    std::vector<int32_t> netWireOff /* nets+1 */, wireSeg, netViaOff /* nets+1 */, viaCell;

    // FNV-1a 64 over the little-endian bytes of wires, then vias.
    uint64_t stateHash() const;
};

// Routes produced by a router (magic SGRSOL01).
struct Solution {
    std::string design, router, variant;
    std::vector<int32_t> netWireOff, wireSeg, netViaOff, viaCell;
};

// All four throw std::runtime_error naming the file (and the section).
Snapshot readSnapshot(const std::string& path);
void writeSnapshot(const std::string& path, const Snapshot& snapshot);
Solution readSolution(const std::string& path);
void writeSolution(const std::string& path, const Solution& solution);

}  // namespace sgr
