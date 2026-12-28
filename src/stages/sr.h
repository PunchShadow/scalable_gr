#pragma once

// Edge-level selective rip-up (SR), paper section III-A: the overflowed edges of the
// nets are scored and removed one after another, each with the branch it lies on; the
// rest of every route stays in place.

#include "core/state.h"
#include "stages/ripup.h"

namespace sgr {

struct SrParams {
    float ut = 0.3f;  // target utilisation of an overflowed edge
    float wTau = 0.3f, wPar = 0.4f, wPerp = 0.3f;
    float delta = 2.0f;  // least detour, in GCell edges
};

// The score S = R F P of one edge of a net, and what it is made of.
struct SrScore {
    double relief = 0;        // R
    double tau = 0;           // topology of the net
    double parallel = 0;      // free resource along the edge, A_par
    double perpendicular = 0; // on layers of the other direction, A_perp
    double feasibility = 0;   // F
    double penalty = 0;       // P
    double total = 0;
};

// The score ripupEdgeLevel would start with for wire edge `e` of the net's route.
SrScore srScore(const State& state, int net, cell_t e, const SrParams& params);

// Removes selected branches until no overflowed edge of the start has a net left whose
// removal scores above 0. A net that loses a branch also loses every via between two
// access points of one pin. Tasks go to the changed nets, and to those that need a route and
// were unconnected before, if their terminalsOf() are more than one. Nets that are neither
// keep their route as it is; of noroute nets nothing is ever removed. ebox is box.
RipupResult ripupEdgeLevel(State& state, const SrParams& params);

}  // namespace sgr
