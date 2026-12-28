#include "core/snapshot.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <sstream>
#include <stdexcept>

#include "core/container.h"

// tools/sgr/snapio.py mirrors the section order, meta keys and number formats.

namespace sgr {
namespace {

constexpr const char* SNAPSHOT_MAGIC = "SGRSNAP1";
constexpr const char* SOLUTION_MAGIC = "SGRSOL01";

std::string formatNumber(int v) { return std::to_string(v); }

std::string formatNumber(float v) {
    char buf[40];
    std::snprintf(buf, sizeof buf, "%.9g", static_cast<double>(v));
    return buf;
}

std::string formatNumber(double v) {
    char buf[40];
    std::snprintf(buf, sizeof buf, "%.17g", v);
    return buf;
}

template <class T>
std::string formatList(const std::vector<T>& values) {
    std::string out;
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i) out += ',';
        out += formatNumber(values[i]);
    }
    return out;
}

class Writer {
public:
    explicit Writer(const std::string& path) : path_(path) {}

    void meta(const std::string& key, const std::string& value) {
        if (value.find('\n') != std::string::npos)
            throw std::runtime_error(path_ + ": newline in meta value of '" + key + "'");
        meta_ += key + '=' + value + '\n';
    }

    template <class T>
    void array(const char* name, const std::vector<T>& values) {
        static_assert(sizeof(T) == 4, "sections hold float32 or int32");
        Section s{name, std::vector<char>(values.size() * sizeof(T))};
        if (!values.empty()) std::memcpy(s.data.data(), values.data(), s.data.size());
        sections_.push_back(std::move(s));
    }

    void write(const char* magic) {
        meta("version", "1");
        sections_.insert(sections_.begin(),
                         Section{"meta", std::vector<char>(meta_.begin(), meta_.end())});
        writeContainer(path_, magic, sections_);
    }

private:
    std::string path_, meta_;
    std::vector<Section> sections_;
};

class Reader {
    // strtol/strtof/strtod on the whole of `text`.
    template <class Parse>
    auto parse(const std::string& key, const std::string& text, Parse fn) const {
        char* end = nullptr;
        const auto value = fn(text.c_str(), &end);
        if (text.empty() || *end != '\0')
            throw std::runtime_error(path_ + ": section 'meta' has a bad number for '" + key + "'");
        return value;
    }

public:
    Reader(const std::string& path, const char* magic) : path_(path) {
        for (Section& s : readContainer(path, magic)) sections_[s.name] = std::move(s.data);
        const std::vector<char>& text = section("meta");
        std::istringstream lines(std::string(text.begin(), text.end()));
        for (std::string line; std::getline(lines, line);) {
            const std::size_t eq = line.find('=');
            if (eq != std::string::npos) meta_[line.substr(0, eq)] = line.substr(eq + 1);
        }
        if (str("version") != "1")
            throw std::runtime_error(path_ + ": unsupported version " + str("version"));
    }

    const std::string& str(const std::string& key) const {
        const auto it = meta_.find(key);
        if (it == meta_.end())
            throw std::runtime_error(path_ + ": section 'meta' lacks key '" + key + "'");
        return it->second;
    }

    int integer(const std::string& key) const {
        return static_cast<int>(parse(key, str(key), [](const char* s, char** end) {
            return std::strtol(s, end, 10);
        }));
    }

    float single(const std::string& key) const { return parse(key, str(key), std::strtof); }
    double real(const std::string& key) const { return parse(key, str(key), std::strtod); }

    std::vector<int> integers(const std::string& key) const {
        return list<int>(key, [](const char* s, char** end) {
            return static_cast<int>(std::strtol(s, end, 10));
        });
    }

    std::vector<float> singles(const std::string& key) const {
        return list<float>(key, std::strtof);
    }

    template <class T>
    std::vector<T> array(const std::string& name) const {
        static_assert(sizeof(T) == 4, "sections hold float32 or int32");
        const std::vector<char>& data = section(name);
        if (data.size() % sizeof(T))
            throw std::runtime_error(path_ + ": section '" + name + "' has a partial element");
        std::vector<T> values(data.size() / sizeof(T));
        if (!values.empty()) std::memcpy(values.data(), data.data(), data.size());
        return values;
    }

private:
    const std::vector<char>& section(const std::string& name) const {
        const auto it = sections_.find(name);
        if (it == sections_.end())
            throw std::runtime_error(path_ + ": missing section '" + name + "'");
        return it->second;
    }

    template <class T, class Parse>
    std::vector<T> list(const std::string& key, Parse fn) const {
        std::vector<T> values;
        std::istringstream items(str(key));
        for (std::string item; std::getline(items, item, ',');)
            values.push_back(parse(key, item, fn));
        return values;
    }

    std::string path_;
    std::map<std::string, std::string> meta_;
    std::map<std::string, std::vector<char>> sections_;
};

uint64_t fnv1a(uint64_t hash, const std::vector<int32_t>& values) {
    const auto* bytes = reinterpret_cast<const unsigned char*>(values.data());
    for (std::size_t i = 0; i < values.size() * sizeof(int32_t); ++i)
        hash = (hash ^ bytes[i]) * 1099511628211ULL;
    return hash;
}

}  // namespace

uint64_t Snapshot::stateHash() const {
    return fnv1a(fnv1a(14695981039346656037ULL, wires), vias);
}

void writeSnapshot(const std::string& path, const Snapshot& s) {
    Writer w(path);
    w.meta("design", s.design);
    w.meta("init", s.init);
    w.meta("L", formatNumber(s.grid.L));
    w.meta("X", formatNumber(s.grid.X));
    w.meta("Y", formatNumber(s.grid.Y));
    w.meta("N", formatNumber(s.grid.N));
    w.meta("m1dir", formatNumber(s.grid.m1dir));
    w.meta("csrnScale", formatNumber(s.csrnScale));
    w.meta("microns", formatNumber(s.microns));
    w.meta("stepX", formatNumber(s.stepX));
    w.meta("stepY", formatNumber(s.stepY));
    w.meta("m2pitch", formatNumber(s.m2pitch));
    w.meta("unitViaCost", formatNumber(s.unitViaCost));
    w.meta("unitShortVioCost", formatList(s.unitShortVioCost));
    w.meta("layerWidth", formatList(s.layerWidth));
    w.meta("layerPitch", formatList(s.layerPitch));
    w.array("capacity", s.capacity);
    w.array("wire_dist", s.wireDist);
    w.array("fixed_length", s.fixedLength);
    w.array("fixed_usage", s.fixedUsage);
    w.array("wires", s.wires);
    w.array("vias", s.vias);
    w.array("net_noroute", s.netNoroute);
    w.array("net_box", s.netBox);
    w.array("ovfl_net", s.ovflNet);
    w.array("net_pin_off", s.netPinOff);
    w.array("pin_ap_off", s.pinApOff);
    w.array("ap_cell", s.apCell);
    w.array("net_wire_off", s.netWireOff);
    w.array("wire_seg", s.wireSeg);
    w.array("net_via_off", s.netViaOff);
    w.array("via_cell", s.viaCell);
    w.write(SNAPSHOT_MAGIC);
}

Snapshot readSnapshot(const std::string& path) {
    const Reader r(path, SNAPSHOT_MAGIC);
    Snapshot s;
    s.design = r.str("design");
    s.init = r.str("init");
    s.grid = Grid{r.integer("L"), r.integer("X"), r.integer("Y"), r.integer("N"),
                  r.integer("m1dir")};
    s.csrnScale = r.integer("csrnScale");
    s.microns = r.integer("microns");
    s.stepX = r.integer("stepX");
    s.stepY = r.integer("stepY");
    s.m2pitch = r.real("m2pitch");
    s.unitViaCost = r.single("unitViaCost");
    s.unitShortVioCost = r.singles("unitShortVioCost");
    s.layerWidth = r.integers("layerWidth");
    s.layerPitch = r.integers("layerPitch");
    s.capacity = r.array<float>("capacity");
    s.wireDist = r.array<float>("wire_dist");
    s.fixedLength = r.array<float>("fixed_length");
    s.fixedUsage = r.array<float>("fixed_usage");
    s.wires = r.array<int32_t>("wires");
    s.vias = r.array<int32_t>("vias");
    s.netNoroute = r.array<int32_t>("net_noroute");
    s.netBox = r.array<int32_t>("net_box");
    s.ovflNet = r.array<int32_t>("ovfl_net");
    s.netPinOff = r.array<int32_t>("net_pin_off");
    s.pinApOff = r.array<int32_t>("pin_ap_off");
    s.apCell = r.array<int32_t>("ap_cell");
    s.netWireOff = r.array<int32_t>("net_wire_off");
    s.wireSeg = r.array<int32_t>("wire_seg");
    s.netViaOff = r.array<int32_t>("net_via_off");
    s.viaCell = r.array<int32_t>("via_cell");
    return s;
}

void writeSolution(const std::string& path, const Solution& s) {
    Writer w(path);
    w.meta("design", s.design);
    w.meta("router", s.router);
    w.meta("variant", s.variant);
    w.array("net_wire_off", s.netWireOff);
    w.array("wire_seg", s.wireSeg);
    w.array("net_via_off", s.netViaOff);
    w.array("via_cell", s.viaCell);
    w.write(SOLUTION_MAGIC);
}

Solution readSolution(const std::string& path) {
    const Reader r(path, SOLUTION_MAGIC);
    Solution s;
    s.design = r.str("design");
    s.router = r.str("router");
    s.variant = r.str("variant");
    s.netWireOff = r.array<int32_t>("net_wire_off");
    s.wireSeg = r.array<int32_t>("wire_seg");
    s.netViaOff = r.array<int32_t>("net_via_off");
    s.viaCell = r.array<int32_t>("via_cell");
    return s;
}

}  // namespace sgr
