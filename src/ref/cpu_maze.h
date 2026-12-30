#pragma once

// CPU reference maze router over one private window. This file defines the
// sweep semantics: the GPU kernels must produce the same dist cell for cell.
//
// All arrays are global, L*N*N in GGR indexing, and only cells inside `box`
// (GCell x/y, inside the layout, all layers) are read or written.

#include <cstdint>
#include <vector>

#include "core/net.h"
#include "stages/ripup.h"

namespace sgr::ref {

// prefix[row*N + j] = sum over k < j of cost[row*N + k], every row of layers >= 1.
void buildPrefix(const Grid& g, const int32_t* cost, int64_t* prefix);

// Cells with dist > 0 become INF_DIST; every prev becomes the cell itself.
void reset(const Grid& g, const Box& box, int32_t* dist, int32_t* prev);

// On every wire layer (l >= 1) of the given orientation, each row segment inside
// the box: new[j] = min(old[j], min over i != j of old[i] + |P[j] - P[i]|).
// Sources at INF_DIST and candidates reaching it are discarded. Only a strict
// improvement is written, with prev = the source cell (ties: smallest cell).
void sweepAlong(const Grid& g, const int64_t* prefix, const Box& box, bool verticalLayers,
                int32_t* dist, int32_t* prev);

// The same closure along the via stack of every (x, y): viaCost[c] is the cost
// between the lower cell c and the cell above it.
void viaRelax(const Grid& g, const int32_t* viaCost, const Box& box, int32_t* dist,
              int32_t* prev);

// reset; viaRelax; rounds x (horizontal sweep, vertical sweep, viaRelax).
void runSchedule(const Grid& g, const int64_t* prefix, const int32_t* viaCost, const Box& box,
                 int rounds, int32_t* dist, int32_t* prev);

// reset; viaRelax; then rounds of (horizontal sweep, vertical sweep, viaRelax) for as long
// as one lowers a dist, at most `maxRounds`. Returns the rounds that did. A round gives a
// path one more straight piece, so a path of k pieces needs k rounds; when the rounds end
// because nothing changes, dist is that of leastCost().
int runUntilConverged(const Grid& g, const int64_t* prefix, const int32_t* viaCost,
                      const Box& box, int maxRounds, int32_t* dist, int32_t* prev);

// The least cost of a path inside the box from its cells with dist == 0 to each of its
// cells, INF_DIST where there is none below that: Dijkstra's algorithm over single wire
// edges and vias, which shares nothing with the sweeps but the costs. Writes `least` in the
// box only.
void leastCost(const Grid& g, const int32_t* cost, const int32_t* viaCost, const Box& box,
               const int32_t* dist, int32_t* least);

struct Pick {
    int term;  // -1: no unfinished terminal is reachable
    cell_t target;
};

// The cell of smallest dist over the terminals with termDone[t] == 0; ties go to
// the lower terminal, then the lower cell. The latter relies on Terminal::cells being
// ascending and unique.
Pick selectTarget(const RerouteTask& task, const std::vector<char>& termDone, const int32_t* dist);

// target, ..., the first cell with dist == 0, following prev. Consecutive cells
// share a row of one layer or an (x, y). Throws InternalError otherwise, and
// for a chain that never reaches a source.
std::vector<cell_t> backtrace(const Grid& g, cell_t target, const int32_t* dist,
                              const int32_t* prev);

// Cost of the hops of a backtraced path under the current costs; it can be lower
// than dist[target] when a cell on the path improved after being used.
int64_t pathCost(const Grid& g, const int64_t* prefix, const int32_t* viaCost,
                 const std::vector<cell_t>& path);

// One wire segment per wire hop, one via per layer crossed by a via hop.
NetRoute pathToRoute(const Grid& g, const std::vector<cell_t>& path);

}  // namespace sgr::ref
