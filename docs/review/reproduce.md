# Reproducing the rip-up and path cost checks

These checks accompany the [implementation review](paper-alignment.md) of
[commit 4fd72e3](https://github.com/PunchShadow/scalable_gr/commit/4fd72e3909ebeeb8c5c7edf062313456d5d6f9a1).
Run the blocks in order from the repository root in one Bash session.

## Prerequisites

Follow the [build and experiment instructions](../../README.md). The checks use
`build/scalable-gr`, `build/libsgr_core.a`, GCC 11, Python 3, and the following local
experiment files, which the repository excludes from version control.

- The `weak` snapshots of the three development designs under `work/snap/`.
- The separate `work/snap/ispd18_test5.z.snap` snapshot for the ordering check.
- The largest `full` batch from each development design, saved under
  `work/runs/final/replay/<design>/` using the three-round setting in step 3 of the README.

The commands compile the diagnostics in a temporary directory. Only the GPU replay
command requires a CUDA device once the build and inputs are available. Change
`--gpu 1` to the index of an available device if needed.

~~~bash
set -eu
tmp=$(mktemp -d)
designs=(ispd18_test5 ispd19_test9 ispd19_test9_metal5)
compile=(g++-11 -std=c++17 -O2 -Isrc)
~~~

## 1. Count nets excluded before scoring

The net-level policy includes disconnected nets. To isolate nets that qualify
solely because of via overflow, the diagnostic checks both wire overflow and
connectivity after excluding `noroute` nets.

~~~bash
cat > "$tmp/pool.cpp" <<'CPP'
#include <iostream>
#include "core/route_graph.h"
#include "stages/ripup.h"
using namespace sgr;

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        const State st = loadState(argv[i]);
        const auto all = overflowNets(st);
        int total = 0, viaOnly = 0;
        for (const auto& net : st.nets) {
            if (net.noroute || !all[net.id]) continue;
            ++total;
            bool wire = false;
            for (auto e : wireEdges(net.route)) {
                if (wireOverflow(st.snap, st.demand, e)) { wire = true; break; }
            }
            if (!wire && connected(st.snap.grid, net)) ++viaOnly;
        }
        std::cout << st.snap.design << ' ' << total << ' ' << viaOnly << '\n';
    }
}
CPP
"${compile[@]}" "$tmp/pool.cpp" build/libsgr_core.a -o "$tmp/pool"
for d in "${designs[@]}"; do
  "$tmp/pool" "work/snap/$d.weak.snap"
  build/scalable-gr ripup-check --snapshot "work/snap/$d.weak.snap" --ripup edge
done
~~~

For each design, the first line gives the design name, the net-level candidate
count, and the number of connected nets with via overflow alone. The next line
contains the JSON output of `ripup-check`. Its `tasks` field counts nets that
still need a connection after edge-level rip-up.

Subtracting `tasks` from the net-level count includes both nets excluded before
scoring and eligible nets that need no further connection. The review reports
the fraction of this difference accounted for by via-only overflow.

## 2. Check whether the heap selects the highest current score

This diagnostic instruments a temporary copy of `src/stages/sr.cpp`. It scans
every remaining candidate immediately before each rip-up decision.

- The first pass follows the original heap order. It counts a miss only when
  another live candidate has a strictly higher score.
- The second pass selects the current maximum, applies the original `Later`
  tie-breaker, and returns the popped entry to the heap if it was not selected.

Both passes retain the original cached 90th percentile and recursive removal rules.
The scan visits the initial candidate list once per decision, so use the small
`z` case for this check.

~~~bash
python3 - "$tmp" <<'PY'
from pathlib import Path
import sys

src = Path("src/stages/sr.cpp").read_text()
def replace_once(old, new):
    global src
    if src.count(old) != 1:
        raise SystemExit("Review source changed, check insertion points")
    src = src.replace(old, new)

replace_once("    RipupResult result;", """
    const auto initial = candidates;
    int decisions = 0, misses = 0;
    RipupResult result;""")
replace_once("        ripup.rip(w, top.edge);", """
        ++decisions;
        Candidate best{now, top.work, top.edge};
        for (auto c : initial) {
            const auto& other = works[c.work];
            if (!other.alive[c.edge]) continue;
            c.score = scoreOf(state, other, other.graph.edges[c.edge].key, params).total;
            if (Later{}(best, c)) best = c;
        }
        if (best.score > now) ++misses;
        if (rescore && (best.work != top.work || best.edge != top.edge)) {
            heap.push(top);
            ripup.rip(works[best.work], best.edge);
        } else {
            ripup.rip(w, top.edge);
        }""")
replace_once("    for (const NetWork& w : works) {", """
    std::cout << (rescore ? "rescore" : "original") << " decisions=" << decisions;
    if (!rescore) std::cout << " misses=" << misses;
    for (const NetWork& w : works) {""")
main = r"""
int main(int argc, char** argv) {
    if (argc != 2) return 2;
    for (bool mode : {false, true}) {
        rescore = mode;
        auto state = sgr::loadState(argv[1]);
        auto r = sgr::ripupEdgeLevel(state, {});
        std::cout << " tasks=" << r.tasks.size() << " wires=" << r.rippedWireEdges
                  << " vias=" << r.rippedVias << '\n';
    }
}
"""
(Path(sys.argv[1]) / "order.cpp").write_text("#include <iostream>\nstatic bool rescore;\n" + src + main)
PY
"${compile[@]}" "$tmp/order.cpp" build/libsgr_core.a -o "$tmp/order"
"$tmp/order" work/snap/ispd18_test5.z.snap
build/scalable-gr ripup-check --snapshot work/snap/ispd18_test5.z.snap --ripup edge
~~~

The expected output for the two passes is

~~~text
original decisions=493 misses=153 tasks=389 wires=72831 vias=11239
rescore decisions=495 tasks=389 wires=72938 vias=11243
~~~

Check the original task, wire, and via counts against the unmodified
`ripup-check` output. Its corresponding fields are `tasks`, `wire_edges_ripped`,
and `vias_ripped`.

## 3. Compare GPU replay, CPU sweeps, and shortest paths

`--verify` compares distance hashes and paths at each step with the recorded
batch. `--check-cpu` checks distances and owner isolation using a separate
search box for each net. Both use the recorded number of rounds.

The additional CPU diagnostic runs multi-source Dijkstra from the cells already
connected at the start of each attachment. It uses the same box and wire and via
costs as the saved batch. After comparing the costs, it commits the recorded path
and terminal so the next attachment starts from the original state.

~~~bash
cat > "$tmp/paths.cpp" <<'CPP'
#include <algorithm>
#include <cassert>
#include <functional>
#include <iostream>
#include <queue>
#include "ref/cpu_maze.h"
#include "trace/batch_dump.h"
using namespace sgr;

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const auto b = readBatchDump(argv[1]);
    const Grid& g = b.grid;
    std::vector<int64_t> prefix(g.cells());
    ref::buildPrefix(g, b.cost.data(), prefix.data());
    std::vector<int32_t> dist(g.cells(), INF_DIST), prev(g.cells()), exact(g.cells());
    std::vector<std::vector<char>> attached;
    for (const auto& t : b.tasks) {
        assert(!t.exclusive);
        attached.emplace_back(t.terms.size(), 0);
        attached.back()[0] = 1;
        for (auto c : t.terms[0].cells) dist[c] = 0;
    }
    size_t next = 0, worse = 0;
    for (size_t step = 0; step < b.distHash.size(); ++step) {
        for (size_t i = 0; i < b.tasks.size(); ++i) {
            const auto& t = b.tasks[i];
            auto& done = attached[i];
            if (std::find(done.begin(), done.end(), 0) == done.end()) continue;
            const Box box = t.ebox;
            using Item = std::pair<int32_t, cell_t>;
            std::priority_queue<Item, std::vector<Item>, std::greater<Item>> q;
            for (int l = 0; l < g.L; ++l)
                for (int x = box.lx; x <= box.ux; ++x)
                    for (int y = box.ly; y <= box.uy; ++y) {
                        const auto c = g.idx(l, x, y);
                        exact[c] = dist[c] == 0 ? 0 : INF_DIST;
                        if (!exact[c]) q.emplace(0, c);
                    }
            while (!q.empty()) {
                auto [d, c] = q.top();
                q.pop();
                if (d != exact[c]) continue;
                int l, x, y;
                g.xyz(c, l, x, y);
                auto relax = [&](cell_t to, int32_t w) {
                    assert(w > 0);
                    if (int64_t(d) + w < exact[to]) {
                        exact[to] = d + w;
                        q.emplace(exact[to], to);
                    }
                };
                if (l > 0) relax(g.down(c), b.viaCost[g.down(c)]);
                if (l + 1 < g.L) relax(g.up(c), b.viaCost[c]);
                if (l == 0) continue;
                if (g.vertical(l) ? y > box.ly : x > box.lx) relax(c - 1, b.cost[c - 1]);
                if (g.vertical(l) ? y < box.uy : x < box.ux) relax(c + 1, b.cost[c]);
            }

            const auto& path = b.paths.at(next++);
            assert(!path.empty()); // The three batches have no stalled tasks.
            auto pick = [&](int rounds) {
                ref::runSchedule(g, prefix.data(), b.viaCost.data(), box, rounds,
                                 dist.data(), prev.data());
                return ref::selectTarget(t, done, dist.data());
            };
            const auto chosen = pick(b.rounds);
            assert(chosen.term >= 0);
            assert(ref::backtrace(g, chosen.target, dist.data(), prev.data()) == path);
            int32_t best = INF_DIST;
            for (size_t j = 0; j < t.terms.size(); ++j)
                if (!done[j])
                    for (auto c : t.terms[j].cells) best = std::min(best, exact[c]);
            auto cost = [&](const auto& p) {
                return ref::pathCost(g, prefix.data(), b.viaCost.data(), p);
            };
            const auto actual = cost(path);
            assert(actual >= exact[chosen.target] && exact[chosen.target] >= best);
            if (actual > best) {
                ++worse;
                const auto extra = pick(b.rounds + 1);
                assert(extra.term >= 0);
                auto longer = ref::backtrace(g, extra.target, dist.data(), prev.data());
                std::cout << "net=" << t.net << " step=" << step << " actual=" << actual
                          << " same_ap=" << exact[chosen.target] << " best=" << best
                          << " extra_round=" << cost(longer) << '\n';
            }

            // The next reset keeps only zeroes. Commit the recorded route and terminal.
            auto added = ref::pathToRoute(g, path);
            for (auto c : added.vias) dist[c] = dist[g.up(c)] = 0;
            for (size_t j = 0; j < added.wires.size(); j += 2)
                for (int k = 0; k <= added.wires[j + 1]; ++k) dist[added.wires[j] + k] = 0;
            for (auto c : t.terms[chosen.term].cells) dist[c] = 0;
            done[chosen.term] = 1;
        }
    }
    assert(next == b.paths.size());
    std::cout << b.design << " batch=" << b.batch << " rounds=" << b.rounds
              << " paths=" << next << " above_min=" << worse << '\n';
}
CPP
"${compile[@]}" "$tmp/paths.cpp" build/libsgr_core.a -o "$tmp/paths"
for d in "${designs[@]}"; do
  for f in work/runs/final/replay/"$d"/batch_*.dump; do
    build/scalable-gr replay --dump "$f" --verify --check-cpu --gpu 1
    "$tmp/paths" "$f"
  done
done
~~~

For each attachment above the minimum cost, the diagnostic prints four values.

| Field | Meaning |
|---|---|
| `actual` | Sum of the edge costs along the recorded backtrace |
| `same_ap` | Dijkstra cost to the recorded target access point |
| `best` | Minimum Dijkstra cost over all access points of all unconnected terminals |
| `extra_round` | Cost of the path selected by the CPU sweep with one additional round |

The expected batch summaries are

~~~text
ispd18_test5 batch=559 rounds=3 paths=433 above_min=0
ispd19_test9 batch=1290 rounds=3 paths=4637 above_min=3
ispd19_test9_metal5 batch=1107 rounds=3 paths=7257 above_min=4
~~~

This diagnostic assumes ordinary batches without retries or stalled tasks, as
in these three dumps. It uses the engine's `INF_DIST` limit and evaluates each
attachment independently. It makes no claim about the optimality of the final tree.

## 4. Recalculate the 12-design ratios

Use the existing `comparison.csv` from the `final` experiment. Each design has
equal weight. The runtime for each router is the median of five timed runs.

~~~bash
python3 - <<'PY'
import csv
from statistics import mean

with open("work/runs/final/comparison.csv", newline="") as f:
    rows = {(r["design"], r["router"]): r for r in csv.DictReader(f)
            if r["init"] == "weak" and r["router"] in {"ss", "full"}}
designs = sorted({d for d, router in rows})
assert len(designs) == 12 and len(rows) == 24
assert all(int(row["n_timed"]) == 5 for row in rows.values())
for field in ("nets_rerouted", "rr_s_median"):
    ratios = [float(rows[d, "full"][field]) / float(rows[d, "ss"][field])
              for d in designs]
    print(field, f"{mean(ratios):.3f}")
PY
~~~

The expected means are `0.896` for rerouted nets and `1.044` for runtime.
