#pragma once

// The rip-up stage as the command line names it.

#include <string>

#include "stages/ripup.h"

namespace sgr {

// The values are those of the options --ripup, --eligible and --sr-order.
struct RipupOptions {
    // net: whole routes (ripupNetLevel); edge: selected branches, the paper's SR
    // (ripupEdgeLevel); edge-all: every overflowed branch (ripupEdgeAll).
    std::string ripup = "net";
    // wire or any, see Eligible. Empty for what the pass has always taken: any for net, wire
    // for the two edge-level passes. The selective pass scores wire edges only and takes no
    // other.
    std::string eligible;
    std::string srOrder = "lazy";  // or exact, rescan; see SrOrder. Only edge has another.
};

// Throws std::invalid_argument, naming the option, for a value that is none of these or
// does not go with the pass. A command line has no empty --eligible: with `given` an
// empty one is an error as well.
void checkRipupOptions(const RipupOptions& options, bool eligibleGiven = false);

// options.eligible, or what an empty one stands for.
std::string eligibleOf(const RipupOptions& options);

// One pass of the stage; checks the options first.
RipupResult ripUp(State& state, const RipupOptions& options);

}  // namespace sgr
