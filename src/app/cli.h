#pragma once

// Command line of one subcommand: options of the form --name value.

#include <algorithm>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace sgr {

// main() answers it with the usage text and exit code 2.
struct UsageError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

using Args = std::vector<std::string>;
using Options = std::map<std::string, std::string>;

inline Options parseOptions(const Args& args, const Args& required, const Args& optional) {
    const auto in = [](const Args& list, const std::string& s) {
        return std::find(list.begin(), list.end(), s) != list.end();
    };
    Options options;
    for (std::size_t i = 0; i < args.size(); i += 2) {
        if (!in(required, args[i]) && !in(optional, args[i]))
            throw UsageError("unknown option '" + args[i] + "'");
        if (i + 1 == args.size()) throw UsageError(args[i] + " needs a value");
        if (!options.emplace(args[i], args[i + 1]).second)
            throw UsageError(args[i] + " is given twice");
    }
    for (const std::string& name : required)
        if (!options.count(name)) throw UsageError(name + " is required");
    return options;
}

}  // namespace sgr
