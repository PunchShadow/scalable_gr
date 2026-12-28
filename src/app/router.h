#pragma once

// The rip-up and reroute driver.

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "core/state.h"
#include "stages/ripup.h"

namespace sgr {

// The fields are the command line options of `scalable-gr route`, but for onBatch.
struct RouterOptions {
    std::string ripup = "net";
    std::string boundary = "pad=0";
    int rrrIters = 1;
    int rounds = 5;
    int batchCap = 0;  // most tasks in a batch, 0 for no limit
    std::string batchOrder = "reverse";  // of creation, or "forward"
    std::string mode = "timed";
    int gpu = 0;
    std::string outDir;  // not used by runRouter
    std::string runId, variant;
    std::string anbeParams;
    std::vector<std::pair<int, int>> dumpBatches;  // (iteration, batch)
    // Called with each batch before it is routed; for tests.
    std::function<void(const std::vector<const RerouteTask*>&)> onBatch;
};

// The content of summary.json. Times are wall-clock seconds.
struct RouterSummary {
    std::string design, init, variant, run_id, ripup, boundary, mode;
    int gpu = 0, rrr_iters = 0, rounds = 0, batch_cap = 0;
    std::string batch_order;
    // Sums over the iterations.
    int64_t nets_rerouted = 0, wire_edges_ripped = 0, vias_ripped = 0;
    int64_t batches = 0, max_batch = 0;
    int64_t attachments = 0;  // terminals attached, over all nets
    int64_t requeued = 0;     // a net that is requeued twice counts twice
    int64_t failed_nets = 0;  // left unconnected by the last iteration
    int64_t ovfl_nets_before = 0, ovfl_nets_after = 0;
    // maze_s covers the batch loops: costs, sweeps, attachment, download of the paths and
    // connectivity checks. rr_s covers the iterations in full, with the upload of the
    // demand after each rip-up, but not the self-check that follows each of them.
    double ripup_s = 0, boundary_s = 0, batching_s = 0, maze_s = 0, rr_s = 0;
    std::map<std::string, uint64_t> launches;
    uint64_t launches_total = 0;
    uint64_t peak_gpu_bytes = 0;    // of the device, measured as for GAMER
    uint64_t peak_alloc_bytes = 0;  // in the engine's own buffers
    uint64_t snapshot_hash = 0;     // Snapshot::stateHash
};

// Throws std::invalid_argument, naming the command line option, for a value that is
// malformed or belongs to a stage that does not exist yet.
void checkOptions(const RouterOptions& options);

// Reroutes the overflowed nets of `state`, whose routes and demand it updates. After
// every iteration it checks that the demand of the GPU, of the state and of the routes are
// the same and that exactly the nets counted as failed are unconnected; throws
// InternalError if not.
RouterSummary runRouter(State& state, const RouterOptions& options);

std::string toJson(const RouterSummary& summary);

}  // namespace sgr
