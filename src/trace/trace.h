#pragma once

// The trace files of a run, with the schemas of section 6 of
// Active-Region-Routing-Validation-Metrics.md and the conventions of GAMER's trace
// (SgrIO.cpp of the Xplace measurement copy), so that both are analysed by the same code:
//   steps.csv    a row per step of an attachment, in trace mode only
//   batches.csv  a row per batch
//   nets.csv     a row per net and batch
// Section 1 of the document defines V, A, L, X and D.

#include <cstdint>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "core/grid.h"
#include "gpu/engine.h"
#include "stages/ripup.h"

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
// A: the cells of the unfinished nets' eboxes on the layers of the axis. The boxes of a batch
// are disjoint, so the sum is the size of the union.
int64_t activeArea(const Grid& g, const std::vector<const RerouteTask*>& unfinished, char axis);
// Runs of cells with the same owner along the axis: rows of the eboxes, or via stacks.
int64_t ownerRuns(const Grid& g, const std::vector<const RerouteTask*>& unfinished, char axis);

// Estimated bytes that kernels read from and write to device memory.
struct Traffic {
    int64_t readBytes = 0, writeBytes = 0;
};
// Sums the table in trace.cpp over launches by kind, as in Counters::launches. Throws
// std::logic_error for a kind that is not in the table.
Traffic trafficOf(const Grid& g, const std::map<std::string, uint64_t>& launches);
// The table for this grid as JSON: {"basis": text, "kinds": {kind: {"launches": n,
// "read_B": {array: bytes}, "write_B": {array: bytes}}}}, bytes being those of n launches.
std::string trafficModelJson(const Grid& g);

struct BatchId {
    int rr;     // iteration, from 1
    int batch;  // position in the order of execution within the iteration, from 0
    int64_t costVersion;  // number of the batch in the whole run, from 0
};

struct BatchStats {
    double listUs = 0, wallUs = 0;
    Traffic traffic;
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
