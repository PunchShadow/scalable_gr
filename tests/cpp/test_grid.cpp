#include <catch2/catch.hpp>

#include "core/grid.h"

using sgr::Grid;

TEST_CASE("grid index follows GGR") {
    Grid g{5, 12, 10, 32, 0};
    REQUIRE(g.vertical(1));
    REQUIRE_FALSE(g.vertical(2));
    REQUIRE(g.idx(1, 3, 7) == 1 * 32 * 32 + 3 * 32 + 7);
    REQUIRE(g.idx(2, 3, 7) == 2 * 32 * 32 + 7 * 32 + 3);
    REQUIRE(g.up(g.idx(1, 3, 7)) == g.idx(2, 3, 7));
    REQUIRE(g.down(g.idx(2, 3, 7)) == g.idx(1, 3, 7));
    int l, x, y;
    g.xyz(g.idx(4, 11, 9), l, x, y);
    REQUIRE((l == 4 && x == 11 && y == 9));
    REQUIRE(g.validEdge(g.idx(2, 10, 1)));
    REQUIRE_FALSE(g.validEdge(g.idx(2, 11, 1)));
    REQUIRE_FALSE(g.validEdge(g.idx(0, 3, 3)));
    Grid h{5, 12, 10, 32, 1};
    REQUIRE(h.idx(1, 3, 7) == 1 * 32 * 32 + 7 * 32 + 3);  // m1dir=1 makes layer 1 horizontal
}

TEST_CASE("grid sizes follow layer direction") {
    Grid g{5, 12, 10, 32, 0};
    REQUIRE(g.cells() == 5 * 32 * 32);
    REQUIRE(g.alongLen(1) == 10);
    REQUIRE(g.acrossLen(1) == 12);
    REQUIRE(g.alongLen(2) == 12);
    REQUIRE(g.acrossLen(2) == 10);
}

TEST_CASE("grid validEdge rejects cells outside X x Y") {
    Grid g{5, 12, 10, 32, 0};
    // vertical layer: the edge runs along y
    REQUIRE(g.validEdge(g.idx(1, 11, 8)));
    REQUIRE_FALSE(g.validEdge(g.idx(1, 11, 9)));
    REQUIRE_FALSE(g.validEdge(g.idx(1, 12, 0)));
    // horizontal layer: the edge runs along x
    REQUIRE(g.validEdge(g.idx(4, 0, 9)));
    REQUIRE_FALSE(g.validEdge(g.idx(4, 0, 10)));
    REQUIRE_FALSE(g.validEdge(-1));
    REQUIRE_FALSE(g.validEdge(g.cells()));
}

TEST_CASE("grid xyz inverts idx on both directions") {
    for (int m1dir : {0, 1}) {
        Grid g{5, 12, 10, 32, m1dir};
        for (int l = 0; l < g.L; ++l)
            for (int x = 0; x < g.X; ++x)
                for (int y = 0; y < g.Y; ++y) {
                    int a, b, c;
                    g.xyz(g.idx(l, x, y), a, b, c);
                    REQUIRE((a == l && b == x && c == y));
                }
    }
}
