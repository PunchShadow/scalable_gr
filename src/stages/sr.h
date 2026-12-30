#pragma once

// Edge-level selective rip-up (SR), paper section III-A: the overflowed edges of the
// nets are scored and removed one after another, each with the branch it lies on; the
// rest of every route stays in place.

#include "core/state.h"
#include "stages/ripup.h"

namespace sgr {

// How the selective pass finds the edge to remove next. A removal changes the scores of the
// edges around it in both directions: the relief of an edge falls with its demand, and the
// room for a detour grows. The paper says that edges with larger scores go first and that
// the usage is updated after each removal; it does not say when a score is computed again.
enum class SrOrder {
    // A queue by the scores of the start. The score of an edge is computed again when the
    // edge comes up, and the edge goes back into the queue if the score has fallen. A score
    // that has risen is not seen before that: the edge keeps the place of its older, lower
    // score, so the edge removed is not always the one with the highest score of the moment.
    // The cost is one score per look at the queue. This is an approximation of the paper's
    // order, kept as the default for its time: on the development designs it removes within
    // 0.2% of the wire edges that Exact removes (design document, section 12, 2026-12-30).
    Lazy,
    // The edge with the highest score of the moment; of equal scores that of the lowest net,
    // then the lowest edge. After each removal the scores that depend on what was removed
    // are computed again: those of the edges on the three tracks to either side, of the
    // edges of the other direction that start in the 3 x 3 GCells around, and of the net
    // itself when it leaves a layer. That took 7 to 11 times as long as Lazy there.
    Exact,
    // As Exact, by scoring every candidate before every removal: the reference for Exact.
    // The time is that of the candidates times the removals, so for small cases only.
    Rescan,
};

struct SrParams {
    float ut = 0.3f;  // target utilisation of an overflowed edge
    float wTau = 0.3f, wPar = 0.4f, wPerp = 0.3f;
    float delta = 2.0f;  // least detour, in GCell edges
    SrOrder order = SrOrder::Lazy;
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
// removal scores above 0. The candidates are candidateNets(state, Eligible::Wire): the score
// is one of wire edges, so a net with nothing but vias in overflow keeps its route. A net
// that loses a branch also loses every via between two access points of one pin. Tasks go to
// the changed nets, and to those that need a route and were unconnected before, if their
// terminalsOf() are more than one. Nets that are neither keep their route as it is; of
// noroute nets nothing is ever removed. ebox is box.
RipupResult ripupEdgeLevel(State& state, const SrParams& params);

// Edge-level rip-up without selection: every edge of a candidate net that is overflowed at
// the start of the pass is removed with its branch, by the same walk as in ripupEdgeLevel,
// in no particular order and without a target utilisation. With Eligible::Any the vias in
// overflow start a removal as well; with Eligible::Wire they only count, like there, when
// the walk decides whether a Steiner point stays.
// Project decision: here the walk judges overflow by the demand of the start, not of the
// moment. All overflowed edges go in any case, so the result does not depend on the order of
// the nets. The paper describes the pass of its SS baseline no further than as edge-based.
// Tasks, routes and ebox are as for ripupEdgeLevel.
RipupResult ripupEdgeAll(State& state, Eligible eligible = Eligible::Wire);

}  // namespace sgr
