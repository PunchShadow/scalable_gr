#pragma once

// Command line of one subcommand: options of the form --name value, and flags --name.

#include <algorithm>
#include <charconv>
#include <map>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace sgr {

// main() answers it with the usage text and exit code 2.
struct UsageError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

using Args = std::vector<std::string>;
using Options = std::map<std::string, std::string>;

// The value of a flag is empty.
inline Options parseOptions(const Args& args, const Args& required, const Args& optional,
                            const Args& flags = {}) {
    const auto in = [](const Args& list, const std::string& s) {
        return std::find(list.begin(), list.end(), s) != list.end();
    };
    Options options;
    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string& name = args[i];
        const bool flag = in(flags, name);
        if (!flag && !in(required, name) && !in(optional, name))
            throw UsageError("unknown option '" + name + "'");
        if (!flag && ++i == args.size()) throw UsageError(name + " needs a value");
        if (!options.emplace(name, flag ? "" : args[i]).second)
            throw UsageError(name + " is given twice");
    }
    for (const std::string& name : required)
        if (!options.count(name)) throw UsageError(name + " is required");
    return options;
}

// The value of an integer option of at least `least`, or `fallback` when it is absent.
inline int intOption(const Options& options, const std::string& name, int fallback, int least) {
    const auto it = options.find(name);
    if (it == options.end()) return fallback;
    int value = 0;
    const char *begin = it->second.data(), *end = begin + it->second.size();
    const auto [stop, error] = std::from_chars(begin, end, value);
    if (error != std::errc() || stop != end || value < least)
        throw UsageError(name + " must be an integer of at least " + std::to_string(least));
    return value;
}

}  // namespace sgr
