// scalable-gr <subcommand> [options]
// Exit codes: 0 done, 2 usage or unreadable / inconsistent input.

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
    {"check", "--snapshot S [--solution SOL] [--out J.json]", sgr::runCheck},
    {"cost-dump", "--snapshot S --ripup net --iter I [--rrr-iters R] [--gpu G] --out F",
     sgr::runCostDump},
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
