#include "trace/trace.h"

#include <cstdio>
#include <stdexcept>

namespace sgr {
namespace {

// Copies of STEP_COLUMNS and BATCH_COLUMNS in tools/sgr/trace_check.py, then extension
// columns: those of GAMER's steps.csv, and the dense bound of the traffic.
constexpr const char* STEP_HEADER =
    "run_id,trace_id,design,rr,batch,attach,round,axis,direction,cost_version,tile_x,tile_y,tile_z,"
    "V,A,L,X,D,unfinished_nets,ready_tasks,owner_runs,cross_core_runs,step_us,"
    "net,A_bbox,D_in_bbox,D_out_bbox,ties,via_edges_checked,batch_unfinished";
constexpr const char* BATCH_HEADER =
    "run_id,trace_id,design,rr,batch,device,variant,seed,list_us,dispatch_us,sweep_us,wait_us,"
    "trace_commit_us,wall_us,dram_read_B,dram_write_B,peak_alloc_B,peak_local_B,spill_B,"
    "noc_payload_B,attachments,nets,valid,status,"
    "dram_read_dense_B,dram_write_dense_B";
constexpr const char* NET_HEADER =
    "run_id,design,rr,batch,net,lx,ly,ux,uy,elx,ely,eux,euy,terms,attachments,finish_attach,"
    "retries,stalled";

// Quotes a field that would break the row.
std::string csvField(const std::string& text) {
    if (text.find_first_of(",\"\r\n") == std::string::npos) return text;
    std::string out = "\"";
    for (const char c : text) out.append(c == '"' ? 2 : 1, c);
    return out + '"';
}

std::string micros(double us) {
    char text[64];
    std::snprintf(text, sizeof text, "%.3f", us);
    return text;
}

const char* axisName(char axis) {
    switch (axis) {
        case 'R': return "reset";
        case 'Z': return "via";
        case 'H': return "H";
        case 'V': return "V";
        case 'C': return "commit";
    }
    throw std::invalid_argument(std::string("unknown axis ") + axis);
}

bool searches(char axis) { return axis == 'H' || axis == 'V' || axis == 'Z'; }

}  // namespace

AxisDims axisDims(const Grid& g, char axis) {
    if (!searches(axis)) throw std::invalid_argument(std::string("no search along axis ") + axis);
    int64_t layers = g.L;
    if (axis != 'Z') {
        layers = 0;
        for (int l = 1; l < g.L; ++l) layers += g.vertical(l) == (axis == 'V');
    }
    return {layers * g.X * g.Y, layers};
}

int64_t ownerChecks(const Grid& g, char axis) {
    const int64_t V = axisDims(g, axis).V;
    return axis == 'Z' ? V / g.L : V;
}

int64_t activeArea(const Grid& g, const std::vector<const RerouteTask*>& unfinished, char axis) {
    int64_t area = 0;
    for (const RerouteTask* task : unfinished) {
        const Box& b = task->ebox;
        area += int64_t(b.ux - b.lx + 1) * (b.uy - b.ly + 1);
    }
    return area * axisDims(g, axis).layers;
}

int64_t ownerRuns(const Grid& g, const std::vector<const RerouteTask*>& unfinished, char axis) {
    int64_t runs = 0;  // on one layer
    for (const RerouteTask* task : unfinished) {
        const Box& b = task->ebox;
        const int64_t width = b.ux - b.lx + 1, height = b.uy - b.ly + 1;
        runs += axis == 'H' ? height : axis == 'V' ? width : width * height;
    }
    const int64_t layers = axisDims(g, axis).layers;
    return axis == 'Z' ? runs : runs * layers;  // a via stack is one run
}

void TraceWriter::File::open(const std::string& name, const char* header) {
    path = name;
    stream.open(path, std::ios::trunc);
    if (!stream) throw std::runtime_error(path + ": cannot open for writing");
    stream << header << '\n';
    flush();
}

void TraceWriter::File::flush() {
    if (!stream.flush()) throw std::runtime_error(path + ": write failed");
}

TraceWriter::TraceWriter(const std::string& dir, const RunInfo& info, bool steps)
    : info_(info), hasSteps_(steps) {
    for (std::string* text :
         {&info_.runId, &info_.traceId, &info_.design, &info_.variant, &info_.device})
        *text = csvField(*text);
    if (steps) steps_.open(dir + "/steps.csv", STEP_HEADER);
    batches_.open(dir + "/batches.csv", BATCH_HEADER);
    nets_.open(dir + "/nets.csv", NET_HEADER);
}

std::string TraceWriter::batchKey(const BatchId& id) const {
    return info_.runId + ',' + info_.traceId + ',' + info_.design + ',' + std::to_string(id.rr) +
           ',' + std::to_string(id.batch);
}

void TraceWriter::step(const BatchId& id, int attach, const StepStat& stat, const Grid& g,
                       const std::vector<const RerouteTask*>& unfinished) {
    if (!hasSteps_) throw std::logic_error("the trace has no steps.csv");
    std::string counts = "NA,NA,NA,NA,NA", runs = "NA", ties = "NA", viaEdges = "NA";
    if (searches(stat.axis)) {
        // a dense step dispatches every candidate (L = V), but see ownerChecks for X
        const AxisDims dims = axisDims(g, stat.axis);
        const std::string V = std::to_string(dims.V);
        const std::string A = std::to_string(activeArea(g, unfinished, stat.axis));
        const std::string X = std::to_string(ownerChecks(g, stat.axis));
        counts = V + ',' + A + ',' + V + ',' + X + ',' + std::to_string(stat.D);
        runs = std::to_string(ownerRuns(g, unfinished, stat.axis));
        ties = std::to_string(stat.ties);
        if (stat.axis == 'Z') viaEdges = std::to_string((dims.layers - 1) * g.X * g.Y);
        sweepUs_ += stat.us;
    } else if (stat.axis == 'C') {
        commitUs_ += stat.us;
    }
    const std::string round = stat.axis == 'C' ? "NA" : std::to_string(stat.round);
    const std::string left = std::to_string(unfinished.size());
    steps_.stream << batchKey(id) << ',' << attach << ',' << round << ',' << axisName(stat.axis)
                  << ",both," << id.costVersion << ",NA,NA,NA," << counts << ',' << left << ','
                  << left << ',' << runs << ",NA," << micros(stat.us) << ",NA,NA,NA,NA," << ties
                  << ',' << viaEdges << ',' << left << '\n';
}

void TraceWriter::net(const BatchId& id, const RerouteTask& task, int attachments, int finishAttach,
                      bool stalled) {
    std::ostream& out = nets_.stream;
    out << info_.runId << ',' << info_.design << ',' << id.rr << ',' << id.batch << ',' << task.net;
    for (const Box& b : {task.box, task.ebox})
        out << ',' << b.lx << ',' << b.ly << ',' << b.ux << ',' << b.uy;
    out << ',' << task.terms.size() << ',' << attachments << ',' << finishAttach << ','
        << task.retries << ',' << stalled << '\n';
}

void TraceWriter::batch(const BatchId& id, const BatchStats& s) {
    const auto stepSum = [&](double us) { return hasSteps_ ? micros(us) : std::string("NA"); };
    const auto bytes = [&](int64_t Traffic::*field) {
        return s.touched ? std::to_string((*s.touched).*field) : std::string("NA");
    };
    const std::string status = s.requeued > 0 ? "requeued:" + std::to_string(s.requeued)
                               : s.failed > 0 ? "failed:" + std::to_string(s.failed)
                                              : "ok";
    batches_.stream << batchKey(id) << ',' << info_.device << ',' << info_.variant << ','
                    << info_.seed << ',' << micros(s.listUs) << ",NA," << stepSum(sweepUs_)
                    << ",NA," << stepSum(commitUs_) << ',' << micros(s.wallUs) << ','
                    << bytes(&Traffic::readBytes) << ',' << bytes(&Traffic::writeBytes) << ','
                    << s.peakAllocBytes
                    << ",NA,NA,NA," << s.attachments << ',' << s.nets << ','
                    << (s.requeued == 0 && s.failed == 0) << ',' << status << ','
                    << s.dense.readBytes << ',' << s.dense.writeBytes << '\n';
    sweepUs_ = commitUs_ = 0;
    if (hasSteps_) steps_.flush();
    batches_.flush();
    nets_.flush();
}

}  // namespace sgr
