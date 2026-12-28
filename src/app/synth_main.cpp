// sgr_synth: writes the synthetic case S1 as a snapshot file.

#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <exception>

#include "synth.h"

int main(int argc, char** argv) {
    const char* out = nullptr;
    bool printHash = false, bad = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--out") && i + 1 < argc)
            out = argv[++i];
        else if (!std::strcmp(argv[i], "--print-hash"))
            printHash = true;
        else
            bad = true;
    }
    if (!out || bad) {
        std::fprintf(stderr, "usage: sgr_synth --out FILE [--print-hash]\n");
        return 2;
    }
    try {
        const sgr::Snapshot s = sgr::makeS1();
        sgr::writeSnapshot(out, s);
        if (printHash) std::printf("%" PRIu64 "\n", s.stateHash());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "sgr_synth: %s\n", e.what());
        return 1;
    }
    return 0;
}
