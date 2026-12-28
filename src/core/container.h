#pragma once

// Named-section binary container, little-endian:
//   8-byte magic, then until end of file {char name[16] (zero padded);
//   uint64 bytes; payload}.
// Header-only and standard library only: the Xplace measurement build uses a
// copy of this file.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "the container format assumes a little-endian host"
#endif

namespace sgr {

constexpr std::size_t CONTAINER_MAGIC_LEN = 8;
constexpr std::size_t CONTAINER_NAME_LEN = 16;

struct Section {
    std::string name;
    std::vector<char> data;
};

inline void writeContainer(const std::string& path, const std::string& magic,
                           const std::vector<Section>& sections) {
    if (magic.size() != CONTAINER_MAGIC_LEN)
        throw std::runtime_error(path + ": magic '" + magic + "' is not 8 bytes");
    for (const Section& s : sections)
        if (s.name.empty() || s.name.size() > CONTAINER_NAME_LEN)
            throw std::runtime_error(path + ": bad section name '" + s.name + "'");

    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error(path + ": cannot open for writing");
    f.write(magic.data(), CONTAINER_MAGIC_LEN);
    for (const Section& s : sections) {
        char name[CONTAINER_NAME_LEN] = {};
        std::memcpy(name, s.name.data(), s.name.size());
        const uint64_t bytes = s.data.size();
        f.write(name, sizeof name);
        f.write(reinterpret_cast<const char*>(&bytes), sizeof bytes);
        f.write(s.data.data(), static_cast<std::streamsize>(bytes));
    }
    f.close();
    if (!f) throw std::runtime_error(path + ": write failed");
}

// All sections in file order; readers ignore the names they do not know.
inline std::vector<Section> readContainer(const std::string& path,
                                          const std::string& expectedMagic) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error(path + ": cannot open for reading");
    uint64_t left = static_cast<uint64_t>(f.tellg());
    f.seekg(0);

    const auto take = [&](void* dst, uint64_t n) {
        if (n > left || !f.read(static_cast<char*>(dst), static_cast<std::streamsize>(n)))
            throw std::runtime_error(path + ": truncated file");
        left -= n;
    };

    std::string magic(CONTAINER_MAGIC_LEN, '\0');
    if (left >= CONTAINER_MAGIC_LEN) take(&magic[0], CONTAINER_MAGIC_LEN);
    if (magic != expectedMagic)
        throw std::runtime_error(path + ": wrong magic, expected " + expectedMagic);

    std::vector<Section> sections;
    std::set<std::string> seen;
    while (left > 0) {
        char name[CONTAINER_NAME_LEN];
        uint64_t bytes = 0;
        take(name, sizeof name);
        take(&bytes, sizeof bytes);
        Section s;
        s.name.assign(name, strnlen(name, sizeof name));
        if (bytes > left)
            throw std::runtime_error(path + ": truncated section '" + s.name + "'");
        s.data.resize(bytes);
        take(s.data.data(), bytes);
        if (!seen.insert(s.name).second)
            throw std::runtime_error(path + ": duplicate section '" + s.name + "'");
        sections.push_back(std::move(s));
    }
    return sections;
}

}  // namespace sgr
