#include "stages/ripup_stage.h"

#include <stdexcept>

#include "stages/sr.h"

namespace sgr {

void checkRipupOptions(const RipupOptions& o, bool eligibleGiven) {
    if (o.ripup != "net" && o.ripup != "edge" && o.ripup != "edge-all")
        throw std::invalid_argument("--ripup must be net, edge or edge-all");
    if (o.eligible.empty() ? eligibleGiven : o.eligible != "wire" && o.eligible != "any")
        throw std::invalid_argument("--eligible must be wire or any");
    if (o.ripup == "edge" && o.eligible == "any")
        throw std::invalid_argument(
            "--eligible any needs --ripup net or edge-all: the selective pass scores wire edges");
    if (o.srOrder != "lazy" && o.srOrder != "exact" && o.srOrder != "rescan")
        throw std::invalid_argument("--sr-order must be lazy, exact or rescan");
    if (o.ripup != "edge" && o.srOrder != "lazy")
        throw std::invalid_argument("--sr-order needs --ripup edge");
}

std::string eligibleOf(const RipupOptions& o) {
    if (!o.eligible.empty()) return o.eligible;
    return o.ripup == "net" ? "any" : "wire";
}

RipupResult ripUp(State& state, const RipupOptions& o) {
    checkRipupOptions(o);
    const Eligible eligible = eligibleOf(o) == "any" ? Eligible::Any : Eligible::Wire;
    if (o.ripup == "net") return ripupNetLevel(state, eligible);
    if (o.ripup == "edge-all") return ripupEdgeAll(state, eligible);
    SrParams params;
    params.order = o.srOrder == "exact"    ? SrOrder::Exact
                   : o.srOrder == "rescan" ? SrOrder::Rescan
                                           : SrOrder::Lazy;
    return ripupEdgeLevel(state, params);
}

}  // namespace sgr
