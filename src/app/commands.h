#pragma once

#include "app/cli.h"

namespace sgr {

// Each returns the exit code; errors are thrown.
int runBench(const Args& args);
int runCheck(const Args& args);
int runCostDump(const Args& args);
int runPathCheck(const Args& args);
int runReplay(const Args& args);
int runRipupCheck(const Args& args);
int runRoute(const Args& args);

}  // namespace sgr
