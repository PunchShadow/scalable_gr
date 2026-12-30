#include "trace/batch_dump.h"

#include <charconv>
#include <cstring>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <utility>

#include "core/container.h"

namespace sgr {
namespace {

constexpr const char* MAGIC = "SGRBAT01";

template <class T>
Section sectionOf(const char* name, const std::vector<T>& values) {
    Section s{name, std::vector<char>(values.size() * sizeof(T))};
    if (!values.empty()) std::memcpy(s.data.data(), values.data(), s.data.size());
    return s;
}

// Lists of different lengths as offsets (lists + 1) and values.
struct Csr {
    std::vector<int32_t> offsets{0}, values;

    void add(const std::vector<int32_t>& list) {
        values.insert(values.end(), list.begin(), list.end());
        offsets.push_back(static_cast<int32_t>(values.size()));
    }
    std::size_t size() const { return offsets.size() - 1; }
    std::vector<int32_t> list(std::size_t i) const {
        return {values.begin() + offsets[i], values.begin() + offsets[i + 1]};
    }
};

class Reader {
public:
    explicit Reader(const std::string& path) : path_(path) {
        for (Section& s : readContainer(path, MAGIC)) sections_[s.name] = std::move(s.data);
        const std::vector<char>& text = section("meta");
        std::istringstream lines(std::string(text.begin(), text.end()));
        for (std::string line; std::getline(lines, line);) {
            const std::size_t eq = line.find('=');
            if (eq != std::string::npos) meta_[line.substr(0, eq)] = line.substr(eq + 1);
        }
    }

    [[noreturn]] void fail(const std::string& name, const std::string& why) const {
        throw std::runtime_error(path_ + ": section '" + name + "' " + why);
    }

    bool has(const std::string& key) const { return meta_.count(key) > 0; }

    const std::string& text(const std::string& key) const {
        const auto it = meta_.find(key);
        if (it == meta_.end()) fail("meta", "lacks key '" + key + "'");
        return it->second;
    }

    int integer(const std::string& key, int least, int most) const {
        const std::string& digits = text(key);
        const char* end = digits.data() + digits.size();
        int value = 0;
        const auto [stop, error] = std::from_chars(digits.data(), end, value);
        if (error != std::errc() || stop != end || value < least || value > most)
            fail("meta", "has a bad value for '" + key + "'");
        return value;
    }

    template <class T>
    std::vector<T> array(const std::string& name) const {
        const std::vector<char>& data = section(name);
        if (data.size() % sizeof(T)) fail(name, "has a partial element");
        std::vector<T> values(data.size() / sizeof(T));
        if (!values.empty()) std::memcpy(values.data(), data.data(), data.size());
        return values;
    }

    std::vector<int32_t> array(const std::string& name, std::size_t size) const {
        std::vector<int32_t> values = array<int32_t>(name);
        if (values.size() != size)
            fail(name, "has " + std::to_string(values.size()) + " elements instead of " +
                           std::to_string(size));
        return values;
    }

    // Offsets into `count` values.
    std::vector<int32_t> offsets(const std::string& name, std::size_t count) const {
        std::vector<int32_t> values = array<int32_t>(name);
        bool ok = !values.empty() && values.front() == 0 &&
                  values.back() == static_cast<int64_t>(count);
        for (std::size_t i = 1; i < values.size(); ++i) ok = ok && values[i - 1] <= values[i];
        if (!ok) fail(name, "does not hold ascending offsets");
        return values;
    }

    // Lists of cells of the grid.
    Csr cells(const std::string& offsetName, const std::string& name, const Grid& g) const {
        Csr lists;
        lists.values = array<int32_t>(name);
        for (cell_t c : lists.values)
            if (c < 0 || c >= g.cells()) fail(name, "has a cell that is not in the grid");
        lists.offsets = offsets(offsetName, lists.values.size());
        return lists;
    }

private:
    const std::vector<char>& section(const std::string& name) const {
        const auto it = sections_.find(name);
        if (it == sections_.end())
            throw std::runtime_error(path_ + ": missing section '" + name + "'");
        return it->second;
    }

    std::string path_;
    std::map<std::string, std::string> meta_;
    std::map<std::string, std::vector<char>> sections_;
};

// Whether the steps and paths are those of a course of the batch that finishes every net.
bool pathsFit(const BatchDump& d) {
    std::vector<std::size_t> left;  // terminals to attach
    for (const RerouteTask& task : d.tasks) left.push_back(task.terms.size() - 1);
    std::size_t next = 0;
    for (std::size_t step = 0; step < d.distHash.size(); ++step) {
        const std::size_t first = next;
        for (std::size_t& terms : left) {
            if (terms == 0) continue;
            if (next == d.paths.size()) return false;
            terms = d.paths[next++].empty() ? 0 : terms - 1;
        }
        if (next == first) return false;  // a step without an unfinished net
    }
    for (std::size_t terms : left)
        if (terms > 0) return false;
    return next == d.paths.size();
}

}  // namespace

std::vector<const RerouteTask*> tasksOf(const BatchDump& dump) {
    std::vector<const RerouteTask*> tasks;
    for (const RerouteTask& task : dump.tasks) tasks.push_back(&task);
    return tasks;
}

uint64_t hashOf(const std::vector<int32_t>& values) {
    const auto* bytes = reinterpret_cast<const unsigned char*>(values.data());
    uint64_t hash = 14695981039346656037ULL;
    for (std::size_t i = 0; i < values.size() * sizeof(int32_t); ++i)
        hash = (hash ^ bytes[i]) * 1099511628211ULL;
    return hash;
}

void writeBatchDump(const std::string& path, const BatchDump& d) {
    std::string meta;
    const auto text = [&](const std::string& key, const std::string& value) {
        if (value.find('\n') != std::string::npos)
            throw std::runtime_error(path + ": newline in meta value of '" + key + "'");
        meta += key + '=' + value + '\n';
    };
    const auto number = [&](const char* key, int value) { text(key, std::to_string(value)); };
    text("design", d.design);
    text("variant", d.variant);
    number("rr", d.rr);
    number("batch", d.batch);
    number("rounds", d.rounds);
    if (d.converge) number("converge", 1);  // only then, so that other dumps are as before
    number("L", d.grid.L);
    number("X", d.grid.X);
    number("Y", d.grid.Y);
    number("N", d.grid.N);
    number("m1dir", d.grid.m1dir);
    number("version", 1);

    std::vector<int32_t> nets, boxes, eboxes, retries, exclusive, netTerm{0};
    Csr terms, paths;
    for (const RerouteTask& task : d.tasks) {
        nets.push_back(task.net);
        const Box &b = task.box, &e = task.ebox;
        boxes.insert(boxes.end(), {b.lx, b.ly, b.ux, b.uy});
        eboxes.insert(eboxes.end(), {e.lx, e.ly, e.ux, e.uy});
        retries.push_back(task.retries);
        exclusive.push_back(task.exclusive);
        for (const Terminal& term : task.terms) terms.add(term.cells);
        netTerm.push_back(static_cast<int32_t>(terms.size()));
    }
    for (const std::vector<cell_t>& p : d.paths) paths.add(p);

    writeContainer(path, MAGIC,
                   {{"meta", {meta.begin(), meta.end()}},
                    sectionOf("cost", d.cost),
                    sectionOf("via_cost", d.viaCost),
                    sectionOf("net_id", nets),
                    sectionOf("box", boxes),
                    sectionOf("ebox", eboxes),
                    sectionOf("retries", retries),
                    sectionOf("exclusive", exclusive),
                    sectionOf("net_term_off", netTerm),
                    sectionOf("term_cell_off", terms.offsets),
                    sectionOf("term_cell", terms.values),
                    sectionOf("dist_hash", d.distHash),
                    sectionOf("path_off", paths.offsets),
                    sectionOf("path_cell", paths.values)});
}

BatchDump readBatchDump(const std::string& path) {
    const Reader r(path);
    constexpr int MOST = std::numeric_limits<int>::max();
    r.integer("version", 1, 1);
    BatchDump d;
    d.design = r.text("design");
    d.variant = r.text("variant");
    d.rr = r.integer("rr", 0, MOST);
    d.batch = r.integer("batch", 0, MOST);
    d.rounds = r.integer("rounds", 0, MOST);
    d.converge = r.has("converge") && r.integer("converge", 0, 1) == 1;
    Grid& g = d.grid;
    g.L = r.integer("L", 1, MOST);
    g.N = r.integer("N", 1, 1 << 15);  // so that N*N fits an int
    g.X = r.integer("X", 1, g.N);
    g.Y = r.integer("Y", 1, g.N);
    g.m1dir = r.integer("m1dir", 0, 1);
    if (g.L > MOST / (g.N * g.N)) r.fail("meta", "describes a grid that is too large");
    d.cost = r.array("cost", g.cells());
    d.viaCost = r.array("via_cost", g.cells());

    const std::vector<int32_t> nets = r.array<int32_t>("net_id");
    const std::size_t count = nets.size();
    if (count == 0) r.fail("net_id", "is empty: the dump has no task");
    const std::vector<int32_t> boxes = r.array("box", 4 * count);
    const std::vector<int32_t> eboxes = r.array("ebox", 4 * count);
    const std::vector<int32_t> retries = r.array("retries", count);
    const std::vector<int32_t> exclusive = r.array("exclusive", count);
    const Csr terms = r.cells("term_cell_off", "term_cell", g);
    const std::vector<int32_t> netTerm = r.offsets("net_term_off", terms.size());
    if (netTerm.size() != count + 1) r.fail("net_term_off", "does not fit the number of nets");
    for (std::size_t i = 0; i < count; ++i) {
        const int32_t *b = &boxes[4 * i], *e = &eboxes[4 * i];
        RerouteTask task;
        task.net = nets[i];
        task.box = {b[0], b[1], b[2], b[3]};
        task.ebox = {e[0], e[1], e[2], e[3]};
        task.retries = retries[i];
        if (exclusive[i] != 0 && exclusive[i] != 1)
            r.fail("exclusive", "has a flag other than 0 and 1");
        task.exclusive = exclusive[i] == 1;
        if (netTerm[i] == netTerm[i + 1]) r.fail("net_term_off", "has a net without a terminal");
        for (int t = netTerm[i]; t < netTerm[i + 1]; ++t) task.terms.push_back({terms.list(t)});
        d.tasks.push_back(std::move(task));
    }

    d.distHash = r.array<uint64_t>("dist_hash");
    if (d.distHash.empty()) r.fail("dist_hash", "is empty: the dump has no attachment step");
    const Csr paths = r.cells("path_off", "path_cell", g);
    for (std::size_t i = 0; i < paths.size(); ++i) d.paths.push_back(paths.list(i));
    if (!pathsFit(d)) r.fail("dist_hash", "and the paths do not fit the nets");
    return d;
}

}  // namespace sgr
