// scalable-gr cost-dump: the wire and via costs after the rip-up of an iteration, in
// the format of the Xplace measurement build's sgr_dump_cost.

#include <string>

#include "app/commands.h"
#include "core/container.h"
#include "core/cost.h"
#include "core/state.h"
#include "gpu/engine.h"
#include "stages/ripup.h"

namespace sgr {
namespace {

Section section(const char* name, const void* data, std::size_t bytes) {
    const char* begin = static_cast<const char*>(data);
    return {name, std::vector<char>(begin, begin + bytes)};
}

}  // namespace

int runCostDump(const Args& args) {
    const Options options = parseOptions(args, {"--snapshot", "--ripup", "--iter", "--out"},
                                         {"--rrr-iters", "--gpu"});
    if (options.at("--ripup") != "net") throw UsageError("--ripup must be net");
    const int rrrIters = intOption(options, "--rrr-iters", 1, 1);
    const int iter = intOption(options, "--iter", 1, 1);
    if (iter > rrrIters) throw UsageError("--iter is larger than --rrr-iters");
    EngineConfig config;
    config.device = intOption(options, "--gpu", 0, 0);

    State state = loadState(options.at("--snapshot"));
    ripupNetLevel(state);

    const Snapshot& snap = state.snap;
    Engine engine(snap.grid, config);
    engine.uploadStatic(snap);
    engine.uploadDemand(state.demand);
    engine.computeCosts(scheduleFor(snap, iter, rrrIters));
    std::vector<int32_t> cost, viaCost;
    engine.downloadCosts(cost, viaCost);

    const std::string meta = "design=" + snap.design + "\niter=" + std::to_string(iter) +
                             "\nL=" + std::to_string(snap.grid.L) +
                             "\nN=" + std::to_string(snap.grid.N) + "\n";
    writeContainer(options.at("--out"), "SGRCOST1",
                   {section("meta", meta.data(), meta.size()),
                    section("cost", cost.data(), cost.size() * sizeof(int32_t)),
                    section("via_cost", viaCost.data(), viaCost.size() * sizeof(int32_t))});
    return 0;
}

}  // namespace sgr
