#include "trace/traffic.h"

#include <algorithm>
#include <stdexcept>

#include "trace/trace.h"

namespace sgr {
namespace {

struct ArrayUse {
    const char* array;
    int bytes;        // per cell
    const char* per;  // what the number of cells is: one of `extents_` or of QUANTITIES
};

struct KindUse {
    const char* kind;
    std::vector<ArrayUse> reads, writes;
    int launches = 1;  // the entry is for so many
};

const std::vector<std::pair<const char*, const char*>> QUANTITIES{
    {"X", "column X of the step: owner checks"},
    {"owned", "cells with an owner on the layers of the step: the eboxes of all nets of the batch, "
              "finished ones included"},
    {"A", "column A of a via step of the same attachment: cells of unfinished nets on all layers"},
    {"D", "column D of the step: cells whose dist decreased"},
};

constexpr const char* BASIS =
    "Logical bytes derived from the kernel source, not measured; caches, uploads and downloads "
    "are not modelled. An array counts once for each cell a kernel works on, not again for "
    "neighbouring cells. touched: owner checks where the kernel makes them, data arrays where its "
    "code reaches them, writes only where it stores (ties store nothing). dense: every array in "
    "full over the cells of the launch, no owner skipping, unconditional stores. select, "
    "backtrace, set_sources and demand access single cells and count 0, and so does cost_changed, "
    "which only traces.";

// Numbers are lines of cost_kernels.cu; the other kernels are in sweep_kernels.cu.
const std::vector<KindUse>& touchedTable() {
    static const std::vector<KindUse> table{
        // 67: stops at layer 0 and at the last slot of a row, then at the capacity;
        // 71-73 use the other arrays; 68 and 75 store in every cell
        {"cost_wire",
         {{"capacity", 4, "wire_slots"}, {"fixed_usage", 4, "usable_edges"},
          {"fixed_length", 4, "usable_edges"}, {"wires", 4, "usable_edges"},
          {"wire_dist", 4, "usable_edges"}, {"vias", 4, "usable_edges"}},
         {{"cost", 4, "storage"}}},
        // 88-90: without a condition, for the cell (layers 0 to L-2) and the one above it, so
        // that every layer is read (of wires and fixed_usage all but the last slot of a row, 47,
        // which is ignored here); 84 and 91 store in every cell
        {"cost_via",
         {{"wires", 4, "storage"}, {"fixed_usage", 4, "storage"}, {"capacity", 4, "storage"}},
         {{"via_cost", 4, "storage"}}},
        // 104 and 115, launched at 153: unconditional from layer 1 on
        {"cost_prefix", {{"cost", 4, "wire_storage"}}, {{"prefix", 8, "wire_storage"}}},
        {"cost_changed", {}, {}},
        // initDistKernel: unconditional
        {"init_dist", {}, {{"dist", 4, "storage"}, {"prev", 4, "storage"}}},
        {"set_sources", {}, {}},
        // resetKernel: owner of every cell of the storage; `finished` where there is one, dist
        // unless finished, and a store unless dist is 0, which holds for the few cells routed
        // so far and is not known here, so they count as stored; prev with an owner
        {"reset",
         {{"owner", 4, "storage"}, {"finished", 1, "owned"}, {"dist", 4, "A"}},
         {{"dist", 4, "owned"}, {"prev", 4, "owned"}}},
        // viaKernel: one check per stack, which ends the thread without an owner; dist and
        // viaCost on all layers; settle() stores only on a decrease
        {"via",
         {{"owner", 4, "X"}, {"dist", 4, "owned"}, {"via_cost", 4, "owned"}},
         {{"dist", 4, "D"}, {"prev", 4, "D"}}},
        // sweepKernel: owner of every cell on every layer; dist only with an owner; prefix
        // without a condition; settle() stores only on a decrease
        {"sweep_h",
         {{"owner", 4, "X"}, {"dist", 4, "owned"}, {"prefix", 8, "X"}},
         {{"dist", 4, "D"}, {"prev", 4, "D"}}},
        {"sweep_v",
         {{"owner", 4, "X"}, {"dist", 4, "owned"}, {"prefix", 8, "X"}},
         {{"dist", 4, "D"}, {"prev", 4, "D"}}},
        // attach_kernels.cu
        {"select", {}, {}},
        {"backtrace", {}, {}},
        {"demand", {}, {}},
    };
    return table;
}

// The owner map counts once for each time the kernel consults it: per layer in the sweeps and
// the reset, per stack in the via step.
const std::vector<KindUse>& denseTable() {
    static const std::vector<KindUse> table{
        {"cost_wire",
         {{"capacity", 4, "storage"}, {"fixed_usage", 4, "storage"}, {"fixed_length", 4, "storage"},
          {"wires", 4, "storage"}, {"wire_dist", 4, "storage"}, {"vias", 4, "storage"}},
         {{"cost", 4, "storage"}}},
        {"cost_via",
         {{"wires", 4, "storage"}, {"fixed_usage", 4, "storage"}, {"capacity", 4, "storage"}},
         {{"via_cost", 4, "storage"}}},
        {"cost_prefix", {{"cost", 4, "wire_storage"}}, {{"prefix", 8, "wire_storage"}}},
        {"cost_changed", {}, {}},
        {"init_dist", {}, {{"dist", 4, "storage"}, {"prev", 4, "storage"}}},
        {"set_sources", {}, {}},
        {"reset",
         {{"owner", 4, "storage"}, {"finished", 1, "storage"}, {"dist", 4, "storage"}},
         {{"dist", 4, "storage"}, {"prev", 4, "storage"}}},
        {"via",
         {{"owner", 4, "stacks"}, {"dist", 4, "layout"}, {"via_cost", 4, "layout"}},
         {{"dist", 4, "layout"}, {"prev", 4, "layout"}}},
        {"sweep_h",
         {{"owner", 4, "h_layout"}, {"dist", 4, "h_layout"}, {"prefix", 8, "h_layout"}},
         {{"dist", 4, "h_layout"}, {"prev", 4, "h_layout"}}},
        {"sweep_v",
         {{"owner", 4, "v_layout"}, {"dist", 4, "v_layout"}, {"prefix", 8, "v_layout"}},
         {{"dist", 4, "v_layout"}, {"prev", 4, "v_layout"}}},
        {"sweep_hv",
         {{"owner", 4, "wire_layout"}, {"dist", 4, "wire_layout"}, {"prefix", 8, "wire_layout"}},
         {{"dist", 4, "wire_layout"}, {"prev", 4, "wire_layout"}}},
        // of timed mode; always a pair: the work of sweep_hv, then that of via
        {"converge",
         {{"owner", 4, "wire_layout"}, {"dist", 4, "wire_layout"}, {"prefix", 8, "wire_layout"},
          {"owner", 4, "stacks"}, {"dist", 4, "layout"}, {"via_cost", 4, "layout"}},
         {{"dist", 4, "wire_layout"}, {"prev", 4, "wire_layout"},
          {"dist", 4, "layout"}, {"prev", 4, "layout"}},
         2},
        {"select", {}, {}},
        {"backtrace", {}, {}},
        {"demand", {}, {}},
    };
    return table;
}

const KindUse& entryOf(const std::vector<KindUse>& table, const std::string& kind) {
    for (const KindUse& entry : table)
        if (entry.kind == kind) return entry;
    throw std::logic_error("the traffic model does not know the launch kind " + kind);
}

bool isStep(const std::string& kind) {
    return kind == "reset" || kind == "via" || kind == "sweep_h" || kind == "sweep_v";
}

void addUses(TrafficByKind& to, const KindUse& entry, const std::map<std::string, int64_t>& cells,
             int64_t launches) {
    KindTraffic& kind = to[entry.kind];
    for (const ArrayUse& use : entry.reads)
        kind.reads[use.array] += use.bytes * cells.at(use.per) * launches / entry.launches;
    for (const ArrayUse& use : entry.writes)
        kind.writes[use.array] += use.bytes * cells.at(use.per) * launches / entry.launches;
}

std::string json(const std::map<std::string, int64_t>& values) {
    std::string text;
    for (const auto& [name, value] : values)
        text += (text.empty() ? "\"" : ", \"") + name + "\": " + std::to_string(value);
    return "{" + text + "}";
}

std::string json(const std::vector<ArrayUse>& uses) {
    std::string text;
    for (const ArrayUse& use : uses)
        text += std::string(text.empty() ? "" : ", ") + "{\"array\": \"" + use.array +
                "\", \"bytes\": " + std::to_string(use.bytes) + ", \"per\": \"" + use.per + "\"}";
    return "[" + text + "]";
}

std::string json(const std::vector<KindUse>& table, bool launches) {
    std::string text;
    for (const KindUse& entry : table) {
        text += std::string(text.empty() ? "\"" : ", \"") + entry.kind + "\": {";
        if (launches) text += "\"launches\": " + std::to_string(entry.launches) + ", ";
        text += "\"read\": " + json(entry.reads) + ", \"write\": " + json(entry.writes) + "}";
    }
    return "{" + text + "}";
}

}  // namespace

Traffic totalOf(const TrafficByKind& traffic) {
    Traffic total;
    for (const auto& [kind, arrays] : traffic) {
        for (const auto& [array, bytes] : arrays.reads) total.readBytes += bytes;
        for (const auto& [array, bytes] : arrays.writes) total.writeBytes += bytes;
    }
    return total;
}

void add(TrafficByKind& to, const TrafficByKind& more) {
    for (const auto& [kind, arrays] : more) {
        for (const auto& [array, bytes] : arrays.reads) to[kind].reads[array] += bytes;
        for (const auto& [array, bytes] : arrays.writes) to[kind].writes[array] += bytes;
    }
}

std::string trafficJson(const TrafficByKind& traffic) {
    std::string text;
    for (const auto& [kind, arrays] : traffic)
        text += (text.empty() ? "\"" : ", \"") + kind + "\": {\"read_B\": " + json(arrays.reads) +
                ", \"write_B\": " + json(arrays.writes) + "}";
    return "{" + text + "}";
}

int64_t usableEdges(const Snapshot& s) {
    const int N = s.grid.N;
    int64_t count = 0;
    for (cell_t c = N * N; c < s.grid.cells(); ++c)
        count += c % N + 1 < N && !(s.capacity[c] < 0.01);  // a double, as in the kernel
    return count;
}

TrafficModel::TrafficModel(const Grid& g, int64_t usableEdges) : grid_(g) {
    const int64_t layer = int64_t(g.N) * g.N, stacks = int64_t(g.X) * g.Y;
    extents_ = {{"storage", g.L * layer},                         // with the padding of the rows
                {"wire_storage", (g.L - 1) * layer},              // without layer 0
                {"wire_slots", (g.L - 1) * (layer - g.N)},        // and the last slot of each row
                {"usable_edges", usableEdges},
                {"stacks", stacks},
                {"layout", g.L * stacks},
                {"wire_layout", (g.L - 1) * stacks},
                {"h_layout", axisDims(g, 'H').V},
                {"v_layout", axisDims(g, 'V').V}};
}

void TrafficModel::addStep(TrafficByKind& touched, const StepStat& step,
                           const std::vector<const RerouteTask*>& batch,
                           const std::vector<const RerouteTask*>& unfinished) const {
    if (step.axis == 'C') return;  // single cells
    const bool reset = step.axis == 'R';
    const char axis = reset ? 'Z' : step.axis;  // the reset covers all layers
    const std::map<std::string, int64_t> cells{{"storage", extents_.at("storage")},
                                               {"X", reset ? 0 : ownerChecks(grid_, axis)},
                                               {"owned", activeArea(grid_, batch, axis)},
                                               {"A", activeArea(grid_, unfinished, axis)},
                                               {"D", step.D}};
    const char* kind = reset ? "reset" : axis == 'Z' ? "via" : axis == 'H' ? "sweep_h" : "sweep_v";
    addUses(touched, entryOf(touchedTable(), kind), cells, 1);
}

void TrafficModel::addLaunches(TrafficByKind& touched,
                               const std::map<std::string, uint64_t>& launches) const {
    for (const auto& [kind, count] : launches)
        if (!isStep(kind))
            addUses(touched, entryOf(touchedTable(), kind), extents_, static_cast<int64_t>(count));
}

TrafficByKind TrafficModel::dense(const std::map<std::string, uint64_t>& launches) const {
    TrafficByKind traffic;
    for (const auto& [kind, count] : launches)
        addUses(traffic, entryOf(denseTable(), kind), extents_, static_cast<int64_t>(count));
    return traffic;
}

std::string TrafficModel::json() const {
    std::string quantities;
    for (const auto& [name, text] : QUANTITIES)
        quantities +=
            std::string(quantities.empty() ? "\"" : ", \"") + name + "\": \"" + text + "\"";
    return std::string("{\"basis\": \"") + BASIS + "\", \"extents\": " + sgr::json(extents_) +
           ", \"quantities\": {" + quantities + "}, \"touched\": " +
           sgr::json(touchedTable(), false) + ", \"dense\": " + sgr::json(denseTable(), true) + "}";
}

}  // namespace sgr
