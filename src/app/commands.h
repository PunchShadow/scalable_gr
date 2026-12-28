#pragma once

#include "app/cli.h"

namespace sgr {

// Each returns the exit code; errors are thrown.
int runCheck(const Args& args);
int runCostDump(const Args& args);

}  // namespace sgr
