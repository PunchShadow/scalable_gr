#pragma once

#include "core/types.h"

// Marks what the kernels use as well.
#ifdef __CUDACC__
#define SGR_HD __host__ __device__
#else
#define SGR_HD
#endif

namespace sgr {

// GGR's grid indexing. Storage is L x N x N. On a vertical layer wires run along
// y and idx = l*N*N + x*N + y; on a horizontal layer they run along x and
// idx = l*N*N + y*N + x. A wire edge e joins cells e and e + 1.
struct Grid {
    int L = 0, X = 0, Y = 0, N = 0, m1dir = 0;

    SGR_HD bool vertical(int l) const { return ((l & 1) ^ m1dir) == 1; }

    SGR_HD cell_t idx(int l, int x, int y) const {
        return l * N * N + (vertical(l) ? x * N + y : y * N + x);
    }

    SGR_HD void xyz(cell_t c, int& l, int& x, int& y) const {
        l = c / (N * N);
        const int across = c / N % N, along = c % N;
        x = vertical(l) ? across : along;
        y = vertical(l) ? along : across;
    }

    // Same (x, y) one layer above / below; the caller keeps the layer in range.
    SGR_HD cell_t up(cell_t c) const { return shift(c, 1); }
    SGR_HD cell_t down(cell_t c) const { return shift(c, -1); }

    SGR_HD int alongLen(int l) const { return vertical(l) ? Y : X; }
    SGR_HD int acrossLen(int l) const { return vertical(l) ? X : Y; }

    // Layer >= 1 and both ends inside X x Y.
    bool validEdge(cell_t e) const {
        if (e < 0 || e >= cells()) return false;
        const int l = e / (N * N);
        return l >= 1 && e / N % N < acrossLen(l) && e % N + 1 < alongLen(l);
    }

    SGR_HD int cells() const { return L * N * N; }

private:
    SGR_HD cell_t shift(cell_t c, int dl) const {
        int l, x, y;
        xyz(c, l, x, y);
        return idx(l + dl, x, y);
    }
};

}  // namespace sgr
