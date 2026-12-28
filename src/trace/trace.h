#pragma once

// The trace files of a run, with the schemas of section 6 of
// Active-Region-Routing-Validation-Metrics.md and the conventions of GAMER's trace
// (SgrIO.cpp of the Xplace measurement copy), so that both are analysed by the same code:
//   steps.csv    a row per step of an attachment, in trace mode only
//   batches.csv  a row per batch
//   nets.csv     a row per net and batch
// Section 1 of the document defines V, A, L, X and D.
//
// How to read the times:
//   step_us      in trace mode times the counting variants of the kernels, with H and V as
//                separate launches and a sync around each. It is above the cost in timed mode:
//                use it for shares within a run, not as absolute time.
//   list_us      in timed mode includes waiting for the asynchronous cost kernels: read the
//                scheduling cost from the trace run.
//   wall_us      ends after the asynchronous demand launch of the batch and excludes the
//                connectivity check of Router::collectRetries.

#include <cstdint>
#include <fstream>
#include <optional>
#include <string>
#include <vector>

#include "core/grid.h"
#include "gpu/engine.h"
#include "stages/ripup.h"
#include "trace/traffic.h"

namespace sgr {

struct RunInfo {
    std::string runId, traceId, design, variant, device;
    int seed = 0;
};

// The axes are those of StepStat that search: 'H', 'V' and 'Z' (via). Others throw
// std::invalid_argument.

// V, the candidate cells of a dense step, and the layers it covers: the wiring layers of the
// direction, or all layers for vias.
struct AxisDims {
    int64_t V, layers;
};
AxisDims axisDims(const Grid& g, char axis);
// X, the positions where the kernel executes an owner check: every cell of every layer for H and
// V, but one per (x, y) stack for vias, V / L.
int64_t ownerChecks(const Grid& g, char axis);
// A: the cells of the unfinished nets' eboxes on the layers of the axis. The boxes of a batch
// are disjoint, so the sum is the size of the union.
int64_t activeArea(const Grid& g, const std::vector<const RerouteTask*>& unfinished, char axis);
// Runs of cells with the same owner along the axis: rows of the eboxes, or via stacks.
int64_t ownerRuns(const Grid& g, const std::vector<const RerouteTask*>& unfinished, char axis);

struct BatchId {
    int rr;     // iteration, from 1
    int batch;  // position in the order of execution within the iteration, from 0
    int64_t costVersion;  // number of the batch in the whole run, from 0
};

struct BatchStats {
    double listUs = 0, wallUs = 0;
    std::optional<Traffic> touched;  // needs D, so only in trace mode
    Traffic dense;
    uint64_t peakAllocBytes = 0;
    int64_t attachments = 0, nets = 0;
    int64_t requeued = 0, failed = 0;  // nets that the batch leaves unconnected
};

// Rows go through buffers that are flushed with each batch. Failures to open or write a file
// throw std::runtime_error naming it, the latter no later than at the end of the batch.
class TraceWriter {
public:
    // Creates the files in the existing directory `dir`; steps.csv only if `steps`.
    TraceWriter(const std::string& dir, const RunInfo& info, bool steps);

    // `unfinished`: the nets with a terminal to attach at the start of the step.
    void step(const BatchId& id, int attach, const StepStat& stat, const Grid& g,
              const std::vector<const RerouteTask*>& unfinished);
    // finishAttach: the last attachment step the net took part in, stalled or not.
    void net(const BatchId& id, const RerouteTask& task, int attachments, int finishAttach,
             bool stalled);
    // Ends the batch: its row has the sums of its steps, NA without steps.csv.
    void batch(const BatchId& id, const BatchStats& stats);

private:
    struct File {
        std::string path;
        std::ofstream stream;
        void open(const std::string& path, const char* header);
        void flush();
    };

    std::string batchKey(const BatchId& id) const;  // the columns run_id to batch

    RunInfo info_;
    bool hasSteps_;
    File steps_, batches_, nets_;
    double sweepUs_ = 0, commitUs_ = 0;  // of the current batch
};

}  // namespace sgr
