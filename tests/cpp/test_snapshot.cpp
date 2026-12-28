#include <catch2/catch.hpp>

#include <unistd.h>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "core/container.h"
#include "core/snapshot.h"
#include "synth.h"

using namespace sgr;

namespace {

struct TempFile {
    std::string path;
    TempFile() {
        static int n = 0;
        path = (std::filesystem::temp_directory_path() /
                ("sgr_test_" + std::to_string(::getpid()) + "_" + std::to_string(n++) + ".bin"))
                   .string();
    }
    ~TempFile() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

std::string slurp(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

void spit(const std::string& path, const std::string& bytes) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

void requireEqual(const Snapshot& t, const Snapshot& s) {
    REQUIRE(t.design == s.design);
    REQUIRE(t.init == s.init);
    REQUIRE(t.grid.L == s.grid.L);
    REQUIRE(t.grid.X == s.grid.X);
    REQUIRE(t.grid.Y == s.grid.Y);
    REQUIRE(t.grid.N == s.grid.N);
    REQUIRE(t.grid.m1dir == s.grid.m1dir);
    REQUIRE(t.csrnScale == s.csrnScale);
    REQUIRE(t.microns == s.microns);
    REQUIRE(t.stepX == s.stepX);
    REQUIRE(t.stepY == s.stepY);
    REQUIRE(t.m2pitch == s.m2pitch);
    REQUIRE(t.unitViaCost == s.unitViaCost);
    REQUIRE(t.unitShortVioCost == s.unitShortVioCost);
    REQUIRE(t.layerWidth == s.layerWidth);
    REQUIRE(t.layerPitch == s.layerPitch);
    REQUIRE(t.capacity == s.capacity);
    REQUIRE(t.wireDist == s.wireDist);
    REQUIRE(t.fixedLength == s.fixedLength);
    REQUIRE(t.fixedUsage == s.fixedUsage);
    REQUIRE(t.wires == s.wires);
    REQUIRE(t.vias == s.vias);
    REQUIRE(t.netNoroute == s.netNoroute);
    REQUIRE(t.netBox == s.netBox);
    REQUIRE(t.ovflNet == s.ovflNet);
    REQUIRE(t.netPinOff == s.netPinOff);
    REQUIRE(t.pinApOff == s.pinApOff);
    REQUIRE(t.apCell == s.apCell);
    REQUIRE(t.netWireOff == s.netWireOff);
    REQUIRE(t.wireSeg == s.wireSeg);
    REQUIRE(t.netViaOff == s.netViaOff);
    REQUIRE(t.viaCell == s.viaCell);
}

std::string le64(uint64_t v) {
    std::string s(8, '\0');
    std::memcpy(&s[0], &v, 8);
    return s;
}

std::string rawSection(const std::string& name, const std::string& payload) {
    std::string n = name;
    n.resize(16, '\0');
    return n + le64(payload.size()) + payload;
}

std::string i32(const std::vector<int32_t>& v) {
    return std::string(reinterpret_cast<const char*>(v.data()), v.size() * 4);
}

}  // namespace

TEST_CASE("snapshot round trip") {
    TempFile tmp;
    Snapshot s = makeS1();
    writeSnapshot(tmp.path, s);
    Snapshot t = readSnapshot(tmp.path);
    REQUIRE(t.wires == s.wires);
    REQUIRE(t.apCell == s.apCell);
    REQUIRE(t.unitViaCost == 400.0f);
    REQUIRE(t.stateHash() == s.stateHash());
    requireEqual(t, s);
    REQUIRE_THROWS_WITH(readSnapshot("/nonexistent.snap"), Catch::Contains("/nonexistent.snap"));
}

TEST_CASE("S1 has its known answers") {
    Snapshot s = makeS1();
    long wl = 0, vias = 0;
    for (int32_t w : s.wires) wl += w;
    for (int32_t v : s.vias) vias += v;
    REQUIRE(wl == 35);
    REQUIRE(vias == 18);
    REQUIRE(s.netWireOff == std::vector<int32_t>{0, 1, 2, 4, 5, 5, 5});
    REQUIRE(s.netViaOff == std::vector<int32_t>{0, 4, 8, 14, 18, 18, 18});
    REQUIRE(s.netPinOff == std::vector<int32_t>{0, 2, 4, 7, 9, 11, 13});
    REQUIRE(s.pinApOff.size() == 14);
    REQUIRE(s.ovflNet == std::vector<int32_t>{1, 1, 1, 0, 0, 1});
    REQUIRE(s.netNoroute == std::vector<int32_t>{0, 0, 0, 0, 1, 0});
    // Four nets cross x in {3..7} of layer 2 at y=1 except x=8, where net 2 has left.
    const Grid& g = s.grid;
    REQUIRE(s.wires[g.idx(2, 1, 1)] == 1);
    REQUIRE(s.wires[g.idx(2, 2, 1)] == 2);
    REQUIRE(s.wires[g.idx(2, 3, 1)] == 3);
    REQUIRE(s.wires[g.idx(2, 7, 1)] == 3);
    REQUIRE(s.wires[g.idx(2, 8, 1)] == 2);
    REQUIRE(s.wires[g.idx(1, 5, 5)] == 1);
    REQUIRE(s.capacity[g.idx(2, 10, 1)] == 4.0f);
    REQUIRE(s.capacity[g.idx(2, 11, 1)] == 0.0f);
    REQUIRE(s.wireDist[g.idx(1, 0, 8)] == 100.0f);
    REQUIRE(s.capacity[g.idx(0, 0, 0)] == 0.0f);
}

TEST_CASE("snapshot floats round trip exactly") {
    TempFile tmp;
    Snapshot s = makeS1();
    s.m2pitch = 0.1 + 0.2;
    s.unitViaCost = 1.0f / 3.0f;
    s.unitShortVioCost = {0.1f, 16777216.0f, 1e-30f};
    s.capacity[1234] = 2.0f / 3.0f;
    writeSnapshot(tmp.path, s);
    requireEqual(readSnapshot(tmp.path), s);
}

TEST_CASE("state hash covers wires then vias") {
    Snapshot s;
    REQUIRE(s.stateHash() == 14695981039346656037ULL);
    Snapshot a = makeS1(), b = makeS1();
    b.wires[0] += 1;
    REQUIRE(a.stateHash() != b.stateHash());
    b = makeS1();
    b.vias[0] += 1;
    REQUIRE(a.stateHash() != b.stateHash());
}

TEST_CASE("solution round trip keeps repeated edges") {
    TempFile tmp;
    Solution s{"d", "sgr", "full", {0, 2, 2}, {7, 3, 7, 3}, {0, 0, 2}, {9, 9}};
    writeSolution(tmp.path, s);
    Solution t = readSolution(tmp.path);
    REQUIRE(t.design == "d");
    REQUIRE(t.router == "sgr");
    REQUIRE(t.variant == "full");
    REQUIRE(t.netWireOff == s.netWireOff);
    REQUIRE(t.wireSeg == s.wireSeg);
    REQUIRE(t.netViaOff == s.netViaOff);
    REQUIRE(t.viaCell == s.viaCell);
}

// The same bytes are spelled out in tests/py/test_snapio.py.
TEST_CASE("solution file layout") {
    TempFile tmp;
    writeSolution(tmp.path, Solution{"d", "sgr", "full", {0, 1}, {7, 3}, {0, 1}, {9}});
    std::string expected =
        "SGRSOL01" + rawSection("meta", "design=d\nrouter=sgr\nvariant=full\nversion=1\n") +
        rawSection("net_wire_off", i32({0, 1})) + rawSection("wire_seg", i32({7, 3})) +
        rawSection("net_via_off", i32({0, 1})) + rawSection("via_cell", i32({9}));
    REQUIRE(slurp(tmp.path) == expected);
}

TEST_CASE("readers skip unknown sections") {
    TempFile tmp;
    writeSnapshot(tmp.path, makeS1());
    spit(tmp.path, slurp(tmp.path) + rawSection("from_the_future", "xyz"));
    requireEqual(readSnapshot(tmp.path), makeS1());
}

TEST_CASE("container errors name the file and the problem") {
    TempFile tmp;
    writeSnapshot(tmp.path, makeS1());
    const std::string good = slurp(tmp.path);

    REQUIRE_THROWS_WITH(readSolution(tmp.path),
                        Catch::Contains(tmp.path) && Catch::Contains("SGRSOL01"));

    std::vector<Section> kept;
    for (auto& sec : readContainer(tmp.path, "SGRSNAP1"))
        if (sec.name != "wires") kept.push_back(sec);
    writeContainer(tmp.path, "SGRSNAP1", kept);
    REQUIRE_THROWS_WITH(readSnapshot(tmp.path),
                        Catch::Contains(tmp.path) && Catch::Contains("'wires'"));

    spit(tmp.path, good.substr(0, good.size() - 1));
    REQUIRE_THROWS_WITH(readSnapshot(tmp.path),
                        Catch::Contains(tmp.path) && Catch::Contains("truncated"));

    spit(tmp.path, good + "abc");
    REQUIRE_THROWS_WITH(readSnapshot(tmp.path),
                        Catch::Contains(tmp.path) && Catch::Contains("truncated"));

    spit(tmp.path, "SGRSNAP1" + rawSection("meta", "version=1\n"));
    REQUIRE_THROWS_WITH(readSnapshot(tmp.path),
                        Catch::Contains(tmp.path) && Catch::Contains("'design'"));

    REQUIRE_THROWS_WITH(writeContainer(tmp.path, "SGRSNAP1", {{"a_name_of_17_char", {}}}),
                        Catch::Contains("a_name_of_17_char"));
}
