#pragma once

// The rip-up and reroute driver.

#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/state.h"

namespace sgr {

// The fields are the command line options of `scalable-gr route`.
struct RouterOptions {
    std::string ripup = "net";
    std::string boundary = "pad=0";
    int rrrIters = 1;
    int rounds = 5;
    std::string mode = "timed";
    int gpu = 0;
    std::string outDir;  // not used by runRouter
    std::string runId, variant;
    std::string anbeParams;
    std::vector<std::pair<int, int>> dumpBatches;  // (iteration, batch)
};

// The content of summary.json. Times are wall-clock seconds.
struct RouterSummary {
    std::string design, init, variant, run_id, ripup, boundary, mode;
    int gpu = 0, rrr_iters = 0, rounds = 0;
    // Sums over the iterations.
    int64_t nets_rerouted = 0, wire_edges_ripped = 0, vias_ripped = 0;
    int64_t batches = 0, max_batch = 0;
    int64_t attachments = 0;  // terminals attached, over all nets
    int64_t requeued = 0;     // a net that is requeued twice counts twice
    int64_t failed_nets = 0;  // left unconnected by the last iteration
    int64_t ovfl_nets_before = 0, ovfl_nets_after = 0;
    // maze_s covers the batch loops: costs, sweeps, attachment, download of the paths and
    // connectivity checks. rr_s runs from the first rip-up to the end of the last iteration
    // and also covers the upload of the demand after each rip-up.
    double ripup_s = 0, boundary_s = 0, batching_s = 0, maze_s = 0, rr_s = 0;
    std::map<std::string, uint64_t> launches;
    uint64_t launches_total = 0;
    uint64_t peak_gpu_bytes = 0;    // of the device, measured as for GAMER
    uint64_t peak_alloc_bytes = 0;  // in the engine's own buffers
    uint64_t snapshot_hash = 0;     // Snapshot::stateHash
};

// The final demand of the GPU, of the state and of the routes are not the same.
struct SelfCheckError : std::logic_error {
    using std::logic_error::logic_error;
};

// Throws std::invalid_argument, naming the command line option, for a value that is
// malformed or belongs to a stage that does not exist yet.
void checkOptions(const RouterOptions& options);

// Reroutes the overflowed nets of `state`, whose routes and demand it updates.
RouterSummary runRouter(State& state, const RouterOptions& options);

std::string toJson(const RouterSummary& summary);

}  // namespace sgr
