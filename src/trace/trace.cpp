#include "trace/trace.h"

#include <cstdio>
#include <stdexcept>

namespace sgr {
namespace {

// Copies of STEP_COLUMNS and BATCH_COLUMNS in tools/sgr/trace_check.py, then the extension
// columns of GAMER's steps.csv.
constexpr const char* STEP_HEADER =
    "run_id,trace_id,design,rr,batch,attach,round,axis,direction,cost_version,tile_x,tile_y,tile_z,"
    "V,A,L,X,D,unfinished_nets,ready_tasks,owner_runs,cross_core_runs,step_us,"
    "net,A_bbox,D_in_bbox,D_out_bbox,ties,via_edges_checked,batch_unfinished";
constexpr const char* BATCH_HEADER =
    "run_id,trace_id,design,rr,batch,device,variant,seed,list_us,dispatch_us,sweep_us,wait_us,"
    "trace_commit_us,wall_us,dram_read_B,dram_write_B,peak_alloc_B,peak_local_B,spill_B,"
    "noc_payload_B,attachments,nets,valid,status";
constexpr const char* NET_HEADER =
    "run_id,design,rr,batch,net,lx,ly,ux,uy,elx,ely,eux,euy,terms,attachments,finish_attach,"
    "retries,stalled";

// ---- the traffic model

// The part of an array that one launch goes through, in cells.
enum class Extent {
    Storage,      // all layers with their padding, L*N*N
    WireStorage,  // the same without layer 0
    OwnerMaps,    // both orientations of the owner map, 2*N*N
    Plane,        // the layout in one orientation of the owner map, X*Y
    TwoPlanes,    // ... in both
    Layout,       // L*X*Y
    WireLayout,   // the wiring layers, (L-1)*X*Y
    HLayout,      // the horizontal ones
    VLayout,      // the vertical ones
};

struct ArrayUse {
    const char* array;
    int bytes;  // per cell
    Extent extent;
};

struct LaunchTraffic {
    const char* kind;  // as in Counters::launches
    std::vector<ArrayUse> reads, writes;
    int launches = 1;  // the entry is for so many
};

constexpr const char* BASIS =
    "Estimate, not measured: every launch counts each array it reads or writes once and in full "
    "over the cells the kernel goes through, also where it skips cells without an owner or "
    "leaves dist and prev unchanged. Caches, uploads and downloads are not modelled. Kernels "
    "that touch single cells (set_sources, select, backtrace, demand) count 0, and so does "
    "cost_changed, which only traces.";

// What each kind of launch reads and writes, from the kernels in src/gpu.
const std::vector<LaunchTraffic>& trafficTable() {
    using E = Extent;
    static const std::vector<LaunchTraffic> table{
        // cost_kernels.cu
        {"cost_wire",
         {{"capacity", 4, E::Storage}, {"wire_dist", 4, E::Storage}, {"fixed_usage", 4, E::Storage},
          {"fixed_length", 4, E::Storage}, {"wires", 4, E::Storage}, {"vias", 4, E::Storage}},
         {{"cost", 4, E::Storage}}},
        {"cost_via",
         {{"wires", 4, E::Storage}, {"fixed_usage", 4, E::Storage}, {"capacity", 4, E::Storage}},
         {{"via_cost", 4, E::Storage}}},
        {"cost_prefix", {{"cost", 4, E::WireStorage}}, {{"prefix", 8, E::WireStorage}}},
        {"cost_changed", {}, {}},
        // sweep_kernels.cu
        {"init_dist", {}, {{"dist", 4, E::Storage}, {"prev", 4, E::Storage}}},
        {"set_sources", {}, {}},
        {"reset",
         {{"owner", 4, E::OwnerMaps}, {"dist", 4, E::Storage}},
         {{"dist", 4, E::Storage}, {"prev", 4, E::Storage}}},
        {"via",
         {{"owner", 4, E::Plane}, {"dist", 4, E::Layout}, {"via_cost", 4, E::Layout}},
         {{"dist", 4, E::Layout}, {"prev", 4, E::Layout}}},
        {"sweep_h",
         {{"owner", 4, E::Plane}, {"dist", 4, E::HLayout}, {"prefix", 8, E::HLayout}},
         {{"dist", 4, E::HLayout}, {"prev", 4, E::HLayout}}},
        {"sweep_v",
         {{"owner", 4, E::Plane}, {"dist", 4, E::VLayout}, {"prefix", 8, E::VLayout}},
         {{"dist", 4, E::VLayout}, {"prev", 4, E::VLayout}}},
        {"sweep_hv",
         {{"owner", 4, E::TwoPlanes}, {"dist", 4, E::WireLayout}, {"prefix", 8, E::WireLayout}},
         {{"dist", 4, E::WireLayout}, {"prev", 4, E::WireLayout}}},
        // always a pair: the work of sweep_hv, then that of via
        {"converge",
         {{"owner", 4, E::TwoPlanes}, {"dist", 4, E::WireLayout}, {"prefix", 8, E::WireLayout},
          {"owner", 4, E::Plane}, {"dist", 4, E::Layout}, {"via_cost", 4, E::Layout}},
         {{"dist", 4, E::WireLayout}, {"prev", 4, E::WireLayout},
          {"dist", 4, E::Layout}, {"prev", 4, E::Layout}},
         2},
        // attach_kernels.cu
        {"select", {}, {}},
        {"backtrace", {}, {}},
        {"demand", {}, {}},
    };
    return table;
}

int64_t cellsOf(const Grid& g, Extent extent) {
    const int64_t layer = int64_t(g.N) * g.N, plane = int64_t(g.X) * g.Y;
    switch (extent) {
        case Extent::Storage: return g.L * layer;
        case Extent::WireStorage: return (g.L - 1) * layer;
        case Extent::OwnerMaps: return 2 * layer;
        case Extent::Plane: return plane;
        case Extent::TwoPlanes: return 2 * plane;
        case Extent::Layout: return g.L * plane;
        case Extent::WireLayout: return (g.L - 1) * plane;
        case Extent::HLayout: return axisDims(g, 'H').V;
        case Extent::VLayout: return axisDims(g, 'V').V;
    }
    throw std::logic_error("unknown extent");
}

// Bytes by array.
std::map<std::string, int64_t> bytesOf(const Grid& g, const std::vector<ArrayUse>& uses) {
    std::map<std::string, int64_t> bytes;
    for (const ArrayUse& use : uses) bytes[use.array] += use.bytes * cellsOf(g, use.extent);
    return bytes;
}

int64_t total(const std::map<std::string, int64_t>& bytes) {
    int64_t sum = 0;
    for (const auto& [array, count] : bytes) sum += count;
    return sum;
}

std::string json(const std::map<std::string, int64_t>& bytes) {
    std::string text;
    for (const auto& [array, count] : bytes)
        text += (text.empty() ? "\"" : ", \"") + array + "\": " + std::to_string(count);
    return "{" + text + "}";
}

// ---- rows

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

Traffic trafficOf(const Grid& g, const std::map<std::string, uint64_t>& launches) {
    Traffic traffic;
    std::size_t known = 0;
    for (const LaunchTraffic& entry : trafficTable()) {
        const auto it = launches.find(entry.kind);
        if (it == launches.end()) continue;
        ++known;
        const int64_t count = static_cast<int64_t>(it->second);
        traffic.readBytes += total(bytesOf(g, entry.reads)) * count / entry.launches;
        traffic.writeBytes += total(bytesOf(g, entry.writes)) * count / entry.launches;
    }
    if (known == launches.size()) return traffic;
    std::string kinds;
    for (const auto& [kind, count] : launches) kinds += " " + kind;
    throw std::logic_error("the traffic model lacks one of the launch kinds" + kinds);
}

std::string trafficModelJson(const Grid& g) {
    std::string kinds;
    for (const LaunchTraffic& entry : trafficTable())
        kinds += (kinds.empty() ? "\"" : ", \"") + std::string(entry.kind) +
                 "\": {\"launches\": " + std::to_string(entry.launches) +
                 ", \"read_B\": " + json(bytesOf(g, entry.reads)) +
                 ", \"write_B\": " + json(bytesOf(g, entry.writes)) + "}";
    return std::string("{\"basis\": \"") + BASIS + "\", \"kinds\": {" + kinds + "}}";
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
        // a dense sweep dispatches and checks every candidate: L = X = V
        const AxisDims dims = axisDims(g, stat.axis);
        const std::string V = std::to_string(dims.V);
        const std::string A = std::to_string(activeArea(g, unfinished, stat.axis));
        counts = V + ',' + A + ',' + V + ',' + V + ',' + std::to_string(stat.D);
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
    const std::string status = s.requeued > 0 ? "requeued:" + std::to_string(s.requeued)
                               : s.failed > 0 ? "failed:" + std::to_string(s.failed)
                                              : "ok";
    batches_.stream << batchKey(id) << ',' << info_.device << ',' << info_.variant << ','
                    << info_.seed << ',' << micros(s.listUs) << ",NA," << stepSum(sweepUs_)
                    << ",NA," << stepSum(commitUs_) << ',' << micros(s.wallUs) << ','
                    << s.traffic.readBytes << ',' << s.traffic.writeBytes << ',' << s.peakAllocBytes
                    << ",NA,NA,NA," << s.attachments << ',' << s.nets << ','
                    << (s.requeued == 0 && s.failed == 0) << ',' << status << '\n';
    sweepUs_ = commitUs_ = 0;
    if (hasSteps_) steps_.flush();
    batches_.flush();
    nets_.flush();
}

}  // namespace sgr
