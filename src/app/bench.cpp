// scalable-gr bench: the times of the timed mode's kernels on the batch of a dump, each from
// the state after the reset and the first via step, and of the reference kernel.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <unistd.h>

#include "app/commands.h"
#include "gpu/engine.h"
#include "trace/batch_dump.h"

namespace sgr {
namespace {

constexpr int WARM_UPS = 5;

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const std::size_t n = values.size();
    return (values[(n - 1) / 2] + values[n / 2]) / 2;
}

// Times mean little while others use the device.
void warnUnlessIdle(int device) {
    const std::string command = "nvidia-smi --query-compute-apps=pid --format=csv,noheader -i " +
                                pciBusId(device) + " 2>/dev/null";
    std::string output;
    FILE* pipe = popen(command.c_str(), "r");
    if (pipe)
        for (int c; (c = std::fgetc(pipe)) != EOF;) output += static_cast<char>(c);
    if (!pipe || pclose(pipe) != 0) {
        std::fputs("scalable-gr: warning: nvidia-smi does not tell whether the GPU is idle\n", stderr);
        return;
    }
    std::string others;
    std::istringstream lines(output);
    for (std::string pid; lines >> pid;)
        if (pid != std::to_string(getpid())) others += " " + pid;
    if (!others.empty())
        std::fprintf(stderr, "scalable-gr: warning: other compute processes on the GPU:%s\n",
                     others.c_str());
}

std::string measure(Engine& engine, const Grid& g, int repeat) {
    const KernelTimes us = engine.timeKernels(WARM_UPS, repeat);
    const double ref = (median(us.refH) + median(us.refV)) / 1e3, h = median(us.sweepH) / 1e3,
                 v = median(us.sweepV) / 1e3;
    const int64_t cells = int64_t{g.L - 1} * g.X * g.Y;
    std::ostringstream json;
    json << "{\"ref_ms\": " << ref << ", \"sweep_h_ms\": " << h << ", \"sweep_v_ms\": " << v
         << ", \"via_ms\": " << median(us.via) / 1e3 << ", \"reset_ms\": " << median(us.reset) / 1e3
         << ", \"sweep_ratio\": " << (h + v) / ref << ", \"cells\": " << cells
         << ", \"cells_per_s\": " << cells / ((h + v) / 1e3) << "}\n";
    return json.str();
}

}  // namespace

int runBench(const Args& args) {
    const Options given = parseOptions(args, {"--dump", "--out"}, {"--repeat", "--gpu"});
    const int repeat = intOption(given, "--repeat", 50, 1);
    EngineConfig config;
    config.device = intOption(given, "--gpu", 0, 0);
    const std::string &path = given.at("--dump"), &out = given.at("--out");
    const BatchDump dump = readBatchDump(path);
    std::string json;
    try {
        Engine engine(dump.grid, config);
        engine.loadCosts(dump.cost, dump.viaCost);
        engine.beginBatch(tasksOf(dump));
        warnUnlessIdle(config.device);
        json = measure(engine, dump.grid, repeat);
        warnUnlessIdle(config.device);
    } catch (const std::invalid_argument& error) {  // the engine rejects the grid or the batch
        throw std::runtime_error(path + ": " + error.what());
    }
    std::ofstream file(out, std::ios::trunc);
    file << json;
    file.close();
    if (!file) throw std::runtime_error(out + ": write failed");
    return 0;
}

}  // namespace sgr
