#pragma once

// Adaptive net-boundary expansion (ANBE), paper section III-B a): every side of a net's
// box is scored by how much it needs room for a detour, and only the sides with the
// highest scores of the design are moved out.

#include <array>
#include <string>
#include <vector>

#include "core/state.h"
#include "stages/ripup.h"

namespace sgr {

struct AnbeParams {
    float fTopo[3] = {0.2f, 0.5f, 1.0f};  // straight two-terminal net, other two-terminal, rest
    float pctl = 0.90f;                   // of the utilisation in the box and beside it
    int sideStrip = 2;                    // width of the region beside a side
    float theta[3] = {0.90f, 0.95f, 0.99f};  // percentiles of the severity, one step each
    int kappa = KAPPA;                       // GCells per step
    float rhoStar = 3.0f;
    std::vector<float> layerWeight;  // by layer, layer 0 included; empty for layerWeights()
    float usableMin = 0.1f;          // least free share of a layer that counts as usable
};

// Reads lines key=value, where the keys are the names of the fields and `#` starts a
// comment; lists are separated by commas. Fields not in the file keep their default. Throws
// std::runtime_error naming the file and the key.
AnbeParams loadAnbeParams(const std::string& kvFile);

// One value per side: L, R, B, T.
struct Severity {
    float side[4];
};
using Margins = std::array<int, 4>;

// What ANBE needs of a state before the rip-up: a State with its demand and the routes of
// its nets, and nothing else.
State demandAndRoutes(const State& state);

// Per task the factor 1 / max(1, rho / rhoStar), where rho is the overflow on the net's wire
// edges before the rip-up over what is left of it without this one net: 0 if nothing is
// left, or if there was none. Of preRipup only the demand and the routes are read.
//
// This is the project's reading of the paper, which has the term "suppress unnecessary
// expansion when ripping up the net itself already releases sufficient routing resources"
// and gives no formula for rho.
std::vector<double> reliefFactors(const State& preRipup, const Snapshot& snap,
                                  const std::vector<RerouteTask>& tasks, const AnbeParams& params);

// The score of each side of each task's box, 0 where the relief factor is 0. Of preRipup only
// the demand and the routes are read; see demandAndRoutes.
std::vector<Severity> sideSeverity(const State& preRipup, const State& postRipup,
                                   const std::vector<RerouteTask>& tasks, const AnbeParams& params);

// kappa for each of the three percentiles, over all sides of all tasks, that the severity
// of a side exceeds.
std::vector<Margins> marginsOf(const std::vector<Severity>& severity, const AnbeParams& params);

// ebox = box with each side moved out by its margin, clipped to the layout.
void applyAnbe(std::vector<RerouteTask>& tasks, const State& preRipup, const State& postRipup,
               const AnbeParams& params);

}  // namespace sgr
