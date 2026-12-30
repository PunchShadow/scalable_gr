#pragma once

// The rip-up and reroute driver.

#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "core/state.h"
#include "stages/anbe.h"
#include "stages/ripup.h"
#include "stages/ripup_stage.h"
#include "trace/traffic.h"

namespace sgr {

// The fields are the command line options of `scalable-gr route`, but for onBatch;
// --dump-batch sets the two dump fields.
struct RouterOptions {
    std::string ripup = "net";
    std::string eligible;          // see RipupOptions, as ripup and srOrder
    std::string srOrder = "lazy";
    std::string boundary = "pad=0";
    int rrrIters = 1;
    int rounds = 5;
    bool converge = false;  // see EngineConfig; `rounds` is then not used
    int batchCap = 0;  // most tasks in a batch, 0 for no limit
    std::string batchOrder = "reverse";  // or "forward", as created
    std::string mode = "timed";
    int gpu = 0;
    std::string outDir;  // existing directory for the trace files; none are written if empty
    std::string runId, variant;
    std::string anbeParams;  // file for loadAnbeParams, only with boundary "anbe"; may be empty
    // Batches to write to outDir as batch_rr<iteration>_b<batch>.dump, see trace/batch_dump.h.
    // The times of a run that dumps include the dumping.
    std::vector<std::pair<int, int>> dumpBatches;  // (iteration, batch)
    bool dumpLargest = false;  // the first of those with the most nets in iteration 1
    // Called with each batch before it is routed; for tests.
    std::function<void(const std::vector<const RerouteTask*>&)> onBatch;
};

// The content of summary.json. Times are wall-clock seconds.
struct RouterSummary {
    std::string design, init, variant, run_id, ripup, boundary, mode;
    std::string eligible;                 // as used: wire or any
    std::optional<std::string> sr_order;  // of the selective pass only
    int gpu = 0, rrr_iters = 0, rounds = 0, batch_cap = 0;
    bool converge = false;  // then "rounds" is "converge" in the JSON
    std::string batch_order;
    std::optional<AnbeParams> anbe_params;  // as used, layerWeight filled in; for "anbe" only
    // Sums over the iterations. Of the candidates of the rip-up stage (nets_candidate), those
    // that lost a wire or a via are nets_changed, and those left unconnected, which get a
    // task, are nets_rerouted. `terminals` are those of the tasks before any retry: every
    // task needs one attachment less than it has terminals.
    int64_t nets_candidate = 0, nets_changed = 0, nets_rerouted = 0, terminals = 0;
    int64_t wire_edges_ripped = 0, vias_ripped = 0;
    int64_t batches = 0, max_batch = 0;
    int64_t attachments = 0;  // terminals attached, over all nets
    int64_t requeued = 0;     // a net that is requeued twice counts twice
    int64_t failed_nets = 0;  // left unconnected by the last iteration
    int64_t ovfl_nets_before = 0, ovfl_nets_after = 0;
    // Area of the eboxes over that of the boxes, summed over all tasks as the boundary stage
    // leaves them, before any retry; 1 without tasks.
    double ebox_growth = 1;
    // boundary_s includes the copy of the state before the rip-up that ANBE needs. maze_s
    // covers the batch loops: costs, sweeps, attachment, download of the paths and
    // connectivity checks. rr_s covers the iterations in full, with the upload of the
    // demand after each rip-up, but not the self-check that follows each of them.
    double ripup_s = 0, boundary_s = 0, batching_s = 0, maze_s = 0, rr_s = 0;
    // Only in trace mode: the time of the cost kernels from an idle GPU to an idle GPU, and
    // the mean over consecutive batches of the share of wire edges whose cost differs between
    // them, which needs two batches.
    std::optional<double> cost_us, cost_changed_frac;
    std::string traffic_model;  // JSON, see TrafficModel::json
    // Estimated traffic of all batches, see trace/traffic.h; the touched one in trace mode only.
    std::optional<TrafficByKind> dram_by_kind;
    Traffic dram_dense;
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
// InternalError if not. Throws std::runtime_error for a bad file of ANBE parameters.
// Writes batches.csv and nets.csv, and in trace mode steps.csv, to options.outDir; throws
// std::runtime_error if that fails. Batches to dump that never run are named on stderr.
RouterSummary runRouter(State& state, const RouterOptions& options);

std::string toJson(const RouterSummary& summary);

}  // namespace sgr
