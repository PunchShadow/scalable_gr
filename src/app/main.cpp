// scalable-gr <subcommand> [options]
// Exit codes: 0 done, 2 usage, input or output error; of `ripup-check` also 1 when the
// demand does not match the routes; of `replay` and `path-check` also 1 when the batch does
// not give what it should; of `route` also 3 when nets are left unconnected and 4 for an
// internal error, such as a failed self-check.

#include <cstdio>
#include <exception>

#include "app/commands.h"

namespace {

struct Command {
    const char* name;
    const char* options;  // for the usage text
    int (*run)(const sgr::Args&);
};

constexpr Command COMMANDS[] = {
    {"bench", "--dump F [--repeat 50] [--gpu 0] --out J.json", sgr::runBench},
    {"check", "--snapshot S [--solution SOL] [--out J.json]", sgr::runCheck},
    {"cost-dump", "--snapshot S --ripup net --iter I [--rrr-iters R] [--gpu G] --out F",
     sgr::runCostDump},
    {"path-check", "--dump F [--rounds 3,5,converge]", sgr::runPathCheck},
    {"replay", "--dump F [--verify] [--check-cpu] [--repeat K [--out J.json]] [--gpu 0]",
     sgr::runReplay},
    {"ripup-check",
     "--snapshot S [--ripup edge|net|edge-all] [--eligible wire|any]\n"
     "      [--sr-order lazy|exact|rescan]",
     sgr::runRipupCheck},
    {"route",
     "--snapshot S --out DIR [--ripup net|edge|edge-all] [--eligible wire|any]\n"
     "      [--sr-order lazy|exact|rescan] [--boundary pad=K|anbe] [--rrr-iters 1]\n"
     "      [--rounds 5|converge] [--mode timed|trace] [--gpu 0] [--run-id ID]\n"
     "      [--variant NAME] [--anbe-params F] [--dump-batch first|largest|RR:B,...]\n"
     "      [--batch-cap 0] [--batch-order reverse|forward]",
     sgr::runRoute},
};

void printUsage() {
    std::fputs("usage:\n", stderr);
    for (const Command& c : COMMANDS)
        std::fprintf(stderr, "  scalable-gr %s %s\n", c.name, c.options);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) throw sgr::UsageError("no subcommand");
        for (const Command& c : COMMANDS)
            if (argv[1] == std::string(c.name)) return c.run(sgr::Args(argv + 2, argv + argc));
        throw sgr::UsageError(std::string("unknown subcommand '") + argv[1] + "'");
    } catch (const sgr::UsageError& error) {
        std::fprintf(stderr, "scalable-gr: %s\n", error.what());
        printUsage();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "scalable-gr: %s\n", error.what());
    }
    return 2;
}
