// scalable-gr path-check: whether the paths of the batch of a dump are the cheapest ones in
// their eboxes. Routes the batch on the CPU reference, once for each of --rounds or else as
// the dump was routed, and prints a JSON line each time: the attachments, those whose path
// costs more than the least cost that Dijkstra's algorithm finds, and the sums of both
// costs. Routed as the dump was, the paths must be the stored ones; exits with 1 if they are
// not. Needs no GPU.

#include <cstdio>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "app/commands.h"
#include "core/error.h"
#include "gpu/engine.h"
#include "ref/path_check.h"
#include "trace/batch_dump.h"

namespace sgr {
namespace {

// Without a value: until nothing changes.
using Rounds = std::optional<int>;

std::vector<Rounds> roundsOf(const std::string& list) {
    std::vector<Rounds> rounds;
    for (std::size_t begin = 0; begin <= list.size();) {
        const std::size_t end = std::min(list.find(',', begin), list.size());
        const std::string item = list.substr(begin, end - begin);
        if (item == "converge")
            rounds.emplace_back();
        else
            try {
                rounds.emplace_back(intOption({{"--rounds", item}}, "--rounds", 0, 1));
            } catch (const UsageError&) {
                throw UsageError("--rounds must be a list of integers of at least 1 or converge");
            }
        begin = end + 1;
    }
    return rounds;
}

// In the order of BatchDump::paths: by step, then task.
std::vector<std::vector<cell_t>> byStep(const ref::PathCheck& check) {
    std::vector<std::vector<cell_t>> paths;
    for (std::size_t step = 0, before = 0;; ++step, before = paths.size()) {
        for (const auto& ofTask : check.paths)
            if (step < ofTask.size()) paths.push_back(ofTask[step]);
        if (paths.size() == before) return paths;
    }
}

}  // namespace

int runPathCheck(const Args& args) {
    const Options given = parseOptions(args, {"--dump"}, {"--rounds"});
    const std::string& path = given.at("--dump");
    std::optional<std::vector<Rounds>> list;
    if (given.count("--rounds")) list = roundsOf(given.at("--rounds"));
    const BatchDump dump = readBatchDump(path);
    const Rounds stored = dump.converge ? Rounds() : Rounds(dump.rounds);

    int status = 0;
    for (const Rounds& rounds : list.value_or(std::vector<Rounds>{stored})) {
        ref::PathCheck check;
        try {
            check = ref::checkPaths(dump.grid, dump.cost, dump.viaCost, dump.tasks, rounds,
                                    Engine::MAX_ROUNDS);
        } catch (const std::invalid_argument& error) {
            throw std::runtime_error(path + ": " + error.what());
        } catch (const InternalError& error) {  // such as a prev chain that does not end
            std::fprintf(stderr, "scalable-gr: %s: %s\n", path.c_str(), error.what());
            return 1;
        }
        const char* same = "null";
        if (rounds == stored) {
            same = byStep(check) == dump.paths ? "true" : "false";
            if (same[0] == 'f') {
                std::fprintf(stderr, "scalable-gr: %s: the reference does not give the stored paths\n",
                             path.c_str());
                status = 1;
            }
        }
        std::printf("{\"design\": \"%s\", \"rr\": %d, \"batch\": %d, \"rounds\": %s, "
                    "\"attached\": %lld, \"stalled\": %lld, \"missed\": %lld, "
                    "\"above_least\": %lld, \"cost\": %lld, \"least_cost\": %lld, "
                    "\"worst_ratio\": %.6f, \"most_rounds\": %s, \"as_stored\": %s}\n",
                    dump.design.c_str(), dump.rr, dump.batch,
                    rounds ? std::to_string(*rounds).c_str() : "\"converge\"",
                    static_cast<long long>(check.attached), static_cast<long long>(check.stalled),
                    static_cast<long long>(check.missed),
                    static_cast<long long>(check.aboveLeast), static_cast<long long>(check.cost),
                    static_cast<long long>(check.least), check.worst,
                    rounds ? "null" : std::to_string(check.mostRounds).c_str(), same);
        if (std::fflush(stdout) != 0) throw std::runtime_error("stdout: write failed");
    }
    return status;
}

}  // namespace sgr
