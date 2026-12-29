# 複查拆線與路徑成本

這份附錄提供[論文一致性審查](paper-alignment.md)的複查步驟。從倉庫根目錄在同一個 Bash session 依序執行。對應版本為 [4fd72e3](https://github.com/PunchShadow/scalable_gr/commit/4fd72e3909ebeeb8c5c7edf062313456d5d6f9a1)。

依 [README](../../README.md) 建置後，使用實驗矩陣產生的三份開發集 `weak` 快照、`ispd18_test5.z.snap`，以及第 3 步保存的三個最大批次。這些大型輸入不在版本庫內。以下診斷程式都在暫存目錄編譯，只有 GPU 重播需要 CUDA 裝置。

~~~bash
set -eu
tmp=$(mktemp -d)
designs=(ispd18_test5 ispd19_test9 ispd19_test9_metal5)
compile=(g++-11 -std=c++17 -O2 -Isrc)
~~~

## 1. 哪些 net 在選邊前就被排除？

把已連通且只有 via overflow 的 net 分出來。`overflowNets` 也包含斷線，故須獨立判斷連通性。依序顯示設計、net-level 候選數、只有 via overflow 的數量。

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

第二行 JSON 的 `tasks` 是拆線後還需要重接的 net 數。`net-level 候選數 − tasks` 同時包含從未參選的 net 和進入 SR 後無須重接的 net。

## 2. 堆頂是否仍然是最高分？

在暫存副本的實際拆線點做全候選掃描。第一趟照原順序走，只計算嚴格高於當前選擇的情況。第二趟在每次決策改取當下最高分，平手照原本的 `Later`，把未選的堆頂放回。兩趟都沿用原本的 P90 快取與遞迴規則。成本隨候選數乘以決策次數成長，只對小型 `z` 案例執行。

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

原版應得到 `decisions=493 misses=153 tasks=389 wires=72831 vias=11239`。以未插入診斷碼的 `ripup-check` 交叉核對最後三項。全量重排得到 `decisions=495 tasks=389 wires=72938 vias=11243`。

## 3. GPU 重播、CPU sweep 與獨立最短路比較

`--verify` 比對每步距離雜湊與路徑，`--check-cpu` 以各 net 的私有搜尋框檢查距離及 owner。兩者都使用存檔的輪數。下方額外從每一步實際已接通的格子執行多源 Dijkstra，在同一搜尋框、同一份 wire 和 via 成本中尋找所有未連接端點的最小成本。下一步仍採用存檔路徑，避免改變後續輸入。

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

`actual` 取回溯路徑的實際邊成本總和。`same_ap` 固定同一個目標 access point，`best` 允許選擇任一未接端點的 access point。`extra_round` 只在超出最低成本時試算多一輪。此檢查限定上述無重試、無停滯的普通批次，沿用引擎的 `INF_DIST`，不評估整棵樹的最優性。
