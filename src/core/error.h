#pragma once

#include <stdexcept>

namespace sgr {

// The router contradicts itself: a defect of the program, not of its input. `route`
// exits with code 4.
struct InternalError : std::logic_error {
    using std::logic_error::logic_error;
};

}  // namespace sgr
