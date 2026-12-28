# scalable-gr Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 重現論文的 sweep-sharing maze router（`scalable-gr`），並在它與 Xplace 的 GAMER 上量測 `Active-Region-Routing-Validation-Metrics.md` 的指標，兩者從同一份 pattern routing 快照出發。

**Architecture:** Xplace 的量測版複本在 pattern routing 後匯出快照；GAMER 在同一行程接著跑，`scalable-gr`（獨立 C++17/CUDA 執行檔）讀快照跑四個階段。兩邊的解答都交給同一支 Python evaluator，trace 交給同一套分析腳本。所有檔案與 CPU 端資料結構都用 GGR 的索引慣例。

**Tech Stack:** C++17、CUDA 11.8（`/usr/local/cuda-11.8`）、g++-11、CMake ≥ 3.24 + Ninja、Catch2 v2（系統已有 `/usr/include/catch2/catch.hpp`）、Python 3.10（conda env `xplace`：numpy、pandas、matplotlib；pytest 需安裝）。

**Spec:** `/home/sylab/PunchShadow/global_routing/scalable-gr/docs/superpowers/specs/2026-12-28-scalable-gr-design.md`（以下稱 spec）。指標定義在 `/home/sylab/PunchShadow/global_routing/Active-Region-Routing-Validation-Metrics.md`（以下稱指標文件）。論文是同目錄的 `Scalable_GPU-Friendly_Parallelization_for_Sweep-Based_Maze_Routing.pdf`，§III 在第 5–9 頁。

以下路徑除非另外註明，都相對於 `/home/sylab/PunchShadow/global_routing/`（記為 `$ROOT`）；`scalable-gr/` 記為 `$SGR`。

## Global Constraints

- 不可修改 `$ROOT/Xplace/` 與 `$ROOT/results_old/`（另一個 session 跑的原生 GAMER 結果）內任何檔案。Xplace 的修改只做在 `$SGR/work/xplace-meas/`（複本）。
- 工具鏈固定：`CC=gcc-11 CXX=g++-11 CUDACXX=/usr/local/cuda-11.8/bin/nvcc CUDAHOSTCXX=g++-11`，Python 用 `/home/sylab/miniconda3/envs/xplace/bin/python`（記為 `$SGR_PY`）。系統預設的 `nvcc` 是 13.3、`g++` 是 g++-10，不可用預設值。
- 索引慣例（GGR）：grid 存成 `L × N × N`，`N = nMaxGrid`。`((l & 1) ^ m1dir) == 1` 的層是「垂直層」，wire 沿 y，`idx = l*N*N + x*N + y`；否則是「水平層」，wire 沿 x，`idx = l*N*N + y*N + x`。`wires[idx]` 是 `idx → idx+1` 這條邊的需求。`vias[idx]` 是下層格 `idx` 往上一層的 via，上層格是把層內兩個座標對調。第 0 層不走 wire，但有 via。
- `timed` 模式不可有逐步同步或計數 kernel；正式時間只取自 `timed`。host 端的 launch 計數器允許。
- A 一律由 CPU 依邊界清單與未完成集合算出，不可由 D 或 kernel 行為反推。
- 兩張 trace CSV 的欄位名稱與順序照抄指標文件 §6，量不到填 `NA`，擴充欄位只能加在後面。
- 計時執行前先看 `nvidia-smi`：目標 GPU 上不可有其他 compute 行程。計時與 trace 可以分別跑在兩顆 GPU 上。
- 保留集紀律：ANBE 參數、sweep 輪數、`weak` 做法只在開發集（`ispd18_test5`、`ispd19_test9`、`ispd19_test9_metal5`）上調；Task 20 凍結後不可再改。保留集的 trace 只存檔不分析。
- 大檔（快照、解答、trace、Xplace 複本）放 `$SGR/work/`，它是指向 `/disk_249a/PunchShadow/gr/results/scalable-gr/` 的 symlink（也就是 `$ROOT/results/scalable-gr/`），不進版控。
- 同樣輸入跑兩次，解答檔必須逐位元相同。
- 每個 task 結束時在 `$SGR` 的本地 git repo commit，不 push。

## 計畫層級的決定

spec §11 留給實作者、或 spec 沒寫到而本計畫定下來的事：

1. Xplace 量測版用**複本**（`rsync`，含 `.git`），不用 git worktree，原 repo 完全不動。
2. `scalable-gr` 全程使用 GGR 索引，不轉自己的座標。GPU 模組內部可以另存轉置副本，但對外介面只講 GGR 索引。
3. 檔案格式是「具名區段容器」（Task 2），`meta` 區段是 `key=value` 文字。
4. score 沿用 ICCAD19 的權重，也就是 GGR 的 raw 單位成本：`score = 0.5·gr_wl + 4·vias + 500·est_shorts`，`gr_wl` 與 `est_shorts` 的算法照抄 Xplace 的 `calc_gr_wl_via` 與 `estimate_num_shorts`。
5. sweep 排程：每個 attachment 先做一次 `reset`、一次 via 鬆弛，再做 R 輪 `(H, V, via)`。開頭多一次 via 是為了讓位於第 0 層的 pin 在第一輪就能進入走線層。
6. 批次依建立順序的**反向**執行（`--batch-order reverse`，預設），批次不設上限（`--batch-cap 0`）。這是 GGR 迴圈的方向，也是論文的定性結論（padding 與 ANBE 降低 overflow）在三個開發集設計上都重現的順序。原先的理由「等於小的 net 先繞」不成立（那只在 GGR 每批上限 100 時成立）。Task 13 曾暫時改成正向，Task 14 取得兩種順序 × 五個變體的完整對照後改回。`forward` 與 `--batch-cap` 保留為開關。數字見 spec §12。
7. 連通檢查寫在 C++（`scalable-gr check`），router 與 evaluator 共用。
8. backtrace 與 commit 在 GPU 上做（每條 net 一個 thread），CPU 只下載每條 net 的精簡路徑。
9. `dist` 用 `int32`，`INF_DIST = 1'000'000'000`；候選值用 `int64` 計算，達到 `INF_DIST` 就捨棄。prefix 用 `int64`。
10. 冒煙測試多加 `ispd19_test3`。原因：`ispd18_test1` 在原生 Z-shape 下 overflow net 數是 0，maze 階段完全不會執行。
11. `weak` 的首選改為「iter 0 不計 wire 壅塞成本」（`blind`）；次選是「轉折只取離角落 1 格的候選」（`nearl`）。Task 5 實測後定為 `blind`：`nearl` 太溫和（0.4–4.3%），`blind` 的 overflow net 數是論文 Table I 的 1.03–2.13 倍。（原先寫的理由「純 L-shape 在這個 kernel 裡表達不出來」不正確，中段長度為 0 即可。）

（第 10、11 點同步寫回 spec §6.1、§7、§9。）

## Review Focus

spec 隱含、但容易漏掉的輸入與失效情況。每一項都已在所屬 task 加了測試。

1. **沒有任何 overflow net 的輸入**（`ispd18_test1` 原生初始解）：router 應正常結束，解答等於快照的初始 route，CSV 只有表頭。→ Task 12、Task 15
2. **目標 pin 的 access point 已在已繞集合上**（兩個 pin 共用同一格，或 SR 保留塊蓋住另一個 pin）：應以空路徑接上，不可重複 commit 需求。→ Task 9、Task 12
3. **`N > 1024`**（`ispd19_test9` 的 `N = 1440`）：一列的格數超過單一 block 的 thread 上限，sweep kernel 不可假設一格一個 thread。→ Task 11
4. **初始 route 內同一條邊出現多次**（GGR 的 route 是多重集合）：rip-up 與需求重算要按重數加減。→ Task 7、Task 13
5. **計時時 GPU 被別的行程占用**：runner 要在每次 `timed` 執行前檢查並記錄，被占用就不跑。→ Task 18

---

## 檔案結構

```
scalable-gr/
  CMakeLists.txt  env.sh  README.md  .gitignore
  src/core/     types.h grid.h container.h snapshot.{h,cpp} demand.{h,cpp} net.h
                route_graph.{h,cpp} state.{h,cpp} cost.{h,cpp}
  src/stages/   ripup.{h,cpp} sr.{h,cpp} boundary.{h,cpp} rudy.{h,cpp} anbe.{h,cpp} batching.{h,cpp}
  src/ref/      cpu_maze.{h,cpp}                      CPU 參考實作（私有視窗）
  src/gpu/      device.{h,cu} cost_kernels.cu sweep_kernels.cu attach_kernels.cu
                ref_kernel.cu engine.{h,cu}
  src/trace/    trace.{h,cpp} batch_dump.{h,cpp}
  src/app/      main.cpp router.{h,cpp} replay.cpp bench.cpp
  tools/sgr/    snapio.py synth.py evaluate.py trace_check.py xplace_worker.py weak_gate.py
                run_matrix.py collect.py analyze.py plots.py report.py frozen.json
  xplace_patch/ setup_xplace_meas.sh 0001-sgr-measurement.patch
  tests/cpp/    test_*.cpp test_*.cu synth.h
  tests/py/     test_*.py
  docs/         superpowers/{specs,plans}/  bench/  report/
  work -> /disk_249a/PunchShadow/gr/results/scalable-gr/     （snap/ runs/ xplace-meas/）
```

Xplace 複本內會動到的檔案（都在 `work/xplace-meas/cpp_to_py/gpugr/`）：`db/GRSetting.{h,cpp}`、`PyBindCppMain.cpp`、`gr/RouteForce.{h,cpp}`、`gr/GPURouter.{h,cu}`、`gr/MazeRoute.cu`、`gr/PatternRoute.{h,cu}`，新增 `gr/SgrIO.{h,cpp}`、`gr/SgrStats.h`、`gr/sgr_container.h`（由 `$SGR/src/core/container.h` 複製）。

## 共用定義

**合成案例 S1**（C++ `tests/cpp/synth.h::makeS1()` 與 Python `sgr.synth.make_s1()` 產生相同內容）：

- `L=5, X=12, Y=10, N=32, m1dir=0`（層 1、3 垂直，層 2、4 水平）。
- 層 1–4 落在 `X×Y` 內的每條邊：`capacity=4.0`、`wireDist=100.0`；其餘為 0。`fixedUsage=fixedLength=0`。
- `unitViaCost=400`、`unitShortVioCost=[0,50,50,50,50]`、`microns=1000`、`stepX=stepY=3000`、`layerPitch=[200]*5`、`layerWidth=[100]*5`、`m2pitch=200`、`csrnScale=8`。
- 每個 pin 只有一個 access point，在第 0 層。`V(x,y,l)` 表示 `(x,y)` 處第 `l` 層往上的 via，`W(l; a→b)` 表示第 `l` 層的直線 wire。

| net | pins | route | noroute | ovfl |
|---|---|---|---|---|
| 0 | (1,1) (10,1) | V(1,1,0) V(1,1,1) W(2;(1,1)→(10,1)) V(10,1,1) V(10,1,0) | 0 | 1 |
| 1 | (2,1) (9,1) | V(2,1,0) V(2,1,1) W(2;(2,1)→(9,1)) V(9,1,1) V(9,1,0) | 0 | 1 |
| 2 | (3,1) (8,1) (5,6) | V(3,1,0) V(3,1,1) W(2;(3,1)→(8,1)) V(8,1,1) V(8,1,0) V(5,1,1) W(1;(5,1)→(5,6)) V(5,6,0) | 0 | 1 |
| 3 | (1,8) (10,8) | V(1,8,0) V(1,8,1) W(2;(1,8)→(10,8)) V(10,8,1) V(10,8,0) | 0 | 0 |
| 4 | (6,4) (6,4) | 無 | 1 | 0 |
| 5 | (2,7) (9,3) | 無（模擬 pattern routing 失敗） | 0 | 1 |

S1 的已知答案：`wl_edges = 35`、`vias = 18`；走線層上 overflow 的邊恰為第 2 層 `y=1` 的 `x ∈ {3,4,5,7}`（需求 `3 + 1.5·sqrt(0.5) ≈ 4.06 > 4`）；overflow net 為 `{0,1,2,5}`。

**GGR 的用量與 overflow 定義**（出處 `Xplace/cpp_to_py/gpugr/gr/InCellUsage.cuh`、`GPURouter.cu:347-359`）：

```
inCellViaUsage(c):   layer = c/N/N - 1; a = c/N%N; b = c%N; ans = 0
                     if (layer + 2 < L) ans += vias[c]
                     if (layer >= 0)    ans += vias[layer*N*N + b*N + a]
twoCellsViaUsage(e): sqrt(0.5 * (inCellViaUsage(e) + inCellViaUsage(e+1))) * 1.5
inCellUsedArea(c):   ((c%N > 0 ? fixed[c-1] + wires[c-1] : 0) + (c%N + 1 < N ? fixed[c] + wires[c] : 0)) / 2
wireDemand(e)   = wires[e] + fixed[e] + twoCellsViaUsage(e)          （只對 e%N + 1 < N）
wireOverflow(e) = wireDemand(e) > capacity[e]
viaOverflow(v)  = inCellUsedArea(v) > capacity[v] || inCellUsedArea(up(v)) > capacity[up(v)]
net overflow    = route 內任一 wire 邊 wireOverflow，或任一 via viaOverflow，或（非 noroute 且 pins 未全部連通）
```

**成本排程**（出處 `RouteForce.cpp:44-53`）：第 `iter` 輪（`iter ≥ 1`）、總共 `rrrIters` 輪時，`logisticSlope = 1 << iter`、`viaMultiplier = max(100 / 5^(iter-1), 4.0)`、`unitShortDiscounted[l] = unitShortVioCost[l] · (0.1 + 0.9·iter/rrrIters)`。

---

## 階段 0：骨架

### Task 1: 專案骨架與工具鏈

**Files:**
- Create: `$SGR/.gitignore`、`CMakeLists.txt`、`env.sh`、`README.md`、`src/core/types.h`、`tests/cpp/test_main.cpp`、`tests/cpp/test_cuda_smoke.cu`、`tools/sgr/__init__.py`、`tests/py/test_env.py`

**Interfaces:**
- Produces: CMake targets `sgr_core`（CPU 靜態庫）、`sgr_gpu`（CUDA 靜態庫）、`scalable-gr`（執行檔）、`sgr_synth`（寫出 S1 的小工具）、`sgr_tests`（Catch2）。`src/core/types.h`：

```cpp
namespace sgr {
using cell_t = int32_t;
constexpr int32_t INF_DIST = 1'000'000'000;
constexpr int32_t GGR_INF_COST = 10'000'000;   // GPURouter.cu 的 INF 與 MAX_COST
constexpr int KAPPA = 8;
struct Box { int lx, ly, ux, uy; };            // 含端點，GCell 座標
}
```

- [ ] **Step 1: 建目錄、`git init`、work symlink**

```bash
mkdir -p /disk_249a/PunchShadow/gr/results/scalable-gr/{snap,runs}
cd $SGR && git init && ln -s /disk_249a/PunchShadow/gr/results/scalable-gr work
```
`.gitignore` 內容：`build/`、`work`、`__pycache__/`、`*.pyc`。

- [ ] **Step 2: 寫 `env.sh` 與 `CMakeLists.txt`**

`env.sh` export Global Constraints 的五個變數與 `SGR_PY`。CMake：`project(scalable_gr LANGUAGES CXX CUDA)`、C++17、預設 `Release`、`CMAKE_CUDA_ARCHITECTURES native`、`enable_testing()`、`add_test(NAME cpp COMMAND sgr_tests)`。`sgr_tests` 用 `/usr/include/catch2/catch.hpp`（`test_main.cpp` 定義 `CATCH_CONFIG_MAIN`）。

- [ ] **Step 3: 寫 CUDA 冒煙測試**

```cpp
TEST_CASE("cuda smoke") {           // tests/cpp/test_cuda_smoke.cu
    // kernel 把 a[i] = 2*i 寫入 1<<20 個 int，host 端加總
    REQUIRE(sumOnHost == 1099510579200LL);   // 2 * (n-1)*n/2, n = 1<<20
}
```

- [ ] **Step 4: 建置並跑測試**

Run: `source env.sh && cmake -S . -B build -G Ninja && cmake --build build -j 28 && ctest --test-dir build --output-on-failure`
Expected: `100% tests passed`

- [ ] **Step 5: 安裝 pytest 並跑 Python 冒煙測試**

`tests/py/test_env.py` 只檢查 `import numpy, pandas, matplotlib, sgr` 成功。
Run: `$SGR_PY -m pip install pytest && PYTHONPATH=tools $SGR_PY -m pytest tests/py -q`
Expected: `1 passed`

- [ ] **Step 6: Commit**

```bash
git add -A && git commit -m "chore: project skeleton, toolchain, test harness"
```

---

## 階段 1：共用格式與評分

### Task 2: Grid 索引與檔案格式

**Files:**
- Create: `src/core/grid.h`、`src/core/container.h`（header-only）、`src/core/snapshot.{h,cpp}`、`tools/sgr/snapio.py`、`tools/sgr/synth.py`、`tests/cpp/synth.h`、`src/app/synth_main.cpp`
- Test: `tests/cpp/test_grid.cpp`、`tests/cpp/test_snapshot.cpp`、`tests/py/test_snapio.py`

**Interfaces:**
- Produces:

```cpp
struct Grid {
    int L, X, Y, N, m1dir;
    bool vertical(int l) const;                 // ((l & 1) ^ m1dir) == 1
    cell_t idx(int l, int x, int y) const;
    void xyz(cell_t c, int& l, int& x, int& y) const;
    cell_t up(cell_t c) const;  cell_t down(cell_t c) const;   // 同 (x,y) 的上、下一層
    int alongLen(int l) const;  int acrossLen(int l) const;    // 垂直層: Y, X；水平層: X, Y
    bool validEdge(cell_t e) const;             // l >= 1 且兩端都在 X×Y 內
    int cells() const;                          // L*N*N
};
struct Snapshot {                               // snapshot.h
    std::string design, init;  Grid grid;  int csrnScale, microns, stepX, stepY;  double m2pitch;
    float unitViaCost;  std::vector<float> unitShortVioCost;  std::vector<int> layerWidth, layerPitch;
    std::vector<float> capacity, wireDist, fixedLength, fixedUsage;      // 各 L*N*N
    std::vector<int32_t> wires, vias;                                    // pattern routing 後的需求
    std::vector<int32_t> netNoroute, netBox /*4 per net*/, ovflNet;
    std::vector<int32_t> netPinOff, pinApOff, apCell;                    // CSR
    std::vector<int32_t> netWireOff, wireSeg /*(start,len) pairs*/, netViaOff, viaCell;
    uint64_t stateHash() const;                                          // FNV-1a 64，依序吃 wires、vias
};
Snapshot readSnapshot(const std::string& path);   void writeSnapshot(const std::string&, const Snapshot&);
struct Solution { std::string design, router, variant;  std::vector<int32_t> netWireOff, wireSeg, netViaOff, viaCell; };
Solution readSolution(const std::string&);        void writeSolution(const std::string&, const Solution&);
```

- 容器格式（小端序）：8 位元組 magic（`SGRSNAP1`、`SGRSOL01`、`SGRBAT01`），之後重複 `{char name[16]（補 0）; uint64 bytes; payload}` 直到檔尾。`meta` 區段是 UTF-8 的 `key=value\n`，陣列值用逗號分隔。其餘區段名稱與上面的欄位同名（`netBox` 存成 `net_box`，以此類推用 snake_case），內容是原始 `float32`/`int32` 陣列。
- `container.h`：`struct Section { std::string name; std::vector<char> data; };`、`void writeContainer(path, magic, sections)`、`std::vector<Section> readContainer(path, expectedMagic)`。讀到未知區段要略過不報錯；缺必要區段或 magic 不符要丟 `std::runtime_error`，訊息含檔名與區段名。
- Python：`snapio.read_snapshot(path) -> dict[str, np.ndarray | scalar]`、`read_solution`、`write_snapshot`、`write_solution`，鍵名同 C++ 欄位。`synth.make_s1() -> dict`。
- `sgr_synth --out FILE` 寫出 S1。

- [ ] **Step 1: 寫失敗的測試**

```cpp
TEST_CASE("grid index follows GGR") {
    Grid g{5, 12, 10, 32, 0};
    REQUIRE(g.vertical(1));  REQUIRE_FALSE(g.vertical(2));
    REQUIRE(g.idx(1, 3, 7) == 1*32*32 + 3*32 + 7);
    REQUIRE(g.idx(2, 3, 7) == 2*32*32 + 7*32 + 3);
    REQUIRE(g.up(g.idx(1, 3, 7)) == g.idx(2, 3, 7));
    REQUIRE(g.down(g.idx(2, 3, 7)) == g.idx(1, 3, 7));
    int l, x, y;  g.xyz(g.idx(4, 11, 9), l, x, y);  REQUIRE((l == 4 && x == 11 && y == 9));
    REQUIRE(g.validEdge(g.idx(2, 10, 1)));  REQUIRE_FALSE(g.validEdge(g.idx(2, 11, 1)));
    REQUIRE_FALSE(g.validEdge(g.idx(0, 3, 3)));
    Grid h{5, 12, 10, 32, 1};  REQUIRE(h.idx(1, 3, 7) == 1*32*32 + 7*32 + 3);   // m1dir=1 時層 1 水平
}
TEST_CASE("snapshot round trip") {
    Snapshot s = makeS1();  writeSnapshot(tmp, s);  Snapshot t = readSnapshot(tmp);
    REQUIRE(t.wires == s.wires);  REQUIRE(t.apCell == s.apCell);  REQUIRE(t.unitViaCost == 400.0f);
    REQUIRE(t.stateHash() == s.stateHash());
    REQUIRE_THROWS_WITH(readSnapshot("/nonexistent.snap"), Catch::Contains("/nonexistent.snap"));
}
```
```python
def test_python_reads_cpp_file(tmp_path):          # tests/py/test_snapio.py
    f = tmp_path / "s1.snap"
    subprocess.run([BUILD / "sgr_synth", "--out", f], check=True)
    a, b = snapio.read_snapshot(f), synth.make_s1()
    for k in b: assert np.array_equal(a[k], b[k]), k
def test_python_round_trip(tmp_path): ...          # write_snapshot 後 read_snapshot，逐鍵相等
```

- [ ] **Step 2: 跑測試確認失敗**（編譯錯誤或 `ImportError`）
- [ ] **Step 3: 實作 `grid.h`、`container.h`、`snapshot.cpp`、`snapio.py`、`synth.py`、`synth.h`、`synth_main.cpp`**
- [ ] **Step 4: 跑測試確認通過**

Run: `cmake --build build -j 28 && ctest --test-dir build --output-on-failure && PYTHONPATH=tools $SGR_PY -m pytest tests/py -q`
Expected: 全部通過

- [ ] **Step 5: Commit** — `git commit -am "feat: grid index helpers and snapshot/solution file formats"`

### Task 3: Evaluator（Python）

**Files:**
- Create: `tools/sgr/evaluate.py`
- Test: `tests/py/test_evaluate.py`

**Interfaces:**
- Consumes: `snapio.read_snapshot`、`read_solution`、`synth.make_s1`
- Produces:

```python
def rebuild_demand(snap, sol) -> tuple[np.ndarray, np.ndarray]      # wires, vias：int32[L*N*N]，按重數累加
def wire_demand(snap, wires, vias) -> np.ndarray                    # 共用定義的 wireDemand，float32[L*N*N]
def overflow_marks(snap, wires, vias) -> tuple[np.ndarray, np.ndarray]   # wire_ovfl, via_ovfl：bool
def overflow_nets(snap, sol, wire_ovfl, via_ovfl) -> np.ndarray     # bool[numNets]；不含連通性
def evaluate(snap, sol, weights=(0.5, 4.0, 500.0)) -> dict
```
`evaluate` 的鍵：`wl_edges`、`gr_wl`（`wl_edges · max(stepX, stepY) / layerPitch[1]`）、`vias`、`ovfl_nets`、`ovfl_edges` 與 `overflow_sum`（只算 `validEdge` 的邊，`max(0, wireDemand − capacity)` 的個數與總和）、`est_shorts`、`score`。
- `est_shorts` 照抄 `Xplace/src/core/route_force.py:106-127`：把陣列映射成 `(L, X, Y)`（規則同 `GPURouterTorch.cu:45-62` 的 `getDmdTensor`），`wire_dmd = wires + fixed`、`via_dmd = twoCellsViaUsage`；`layer_area = layerWidth`，`hId = 1 if m1dir else 0` 的隔層乘 `stepX/microns/p²`，另一半乘 `stepY/microns/p²`，`p = layerPitch[1]`；`est_shorts = Σ_l Σ max(wire_dmd − cap, 0)·layer_area[l] + Σ (wire_dmd > cap)·via_dmd`。
- CLI：`python -m sgr.evaluate --snapshot S --solution SOL --out eval.json [--xplace-json R.json]`。有 `--xplace-json` 時比對：`gr_wl` 相對誤差 ≤ 1e-6、`vias` 相等、`ovfl_nets` 相等、`est_shorts` 相對誤差 ≤ 1e-4；不符就列出差異並以 exit code 1 結束。

- [ ] **Step 1: 寫失敗的測試**

```python
def s1_solution(s):   # 把快照的初始 route 當成解答
    return dict(design="S1", router="init", variant="", netWireOff=s["netWireOff"], wireSeg=s["wireSeg"],
                netViaOff=s["netViaOff"], viaCell=s["viaCell"])
def test_s1_metrics():
    s = synth.make_s1(); r = evaluate.evaluate(s, s1_solution(s))
    assert r["wl_edges"] == 35 and r["vias"] == 18
    assert r["gr_wl"] == 35 * 3000 / 200
    assert r["ovfl_edges"] == 4 and abs(r["overflow_sum"] - 4 * (1.5 * 0.5**0.5 - 1)) < 1e-4
    assert r["score"] == pytest.approx(0.5 * r["gr_wl"] + 4 * 18 + 500 * r["est_shorts"])
def test_s1_demand_matches_snapshot():
    s = synth.make_s1(); w, v = evaluate.rebuild_demand(s, s1_solution(s))
    assert np.array_equal(w, s["wires"]) and np.array_equal(v, s["vias"])
def test_s1_overflow_nets():
    s = synth.make_s1(); sol = s1_solution(s); w, v = evaluate.rebuild_demand(s, sol)
    marks = evaluate.overflow_nets(s, sol, *evaluate.overflow_marks(s, w, v))
    assert list(np.flatnonzero(marks)) == [0, 1, 2]          # net 5 靠連通性判定，不在這裡
def test_duplicate_edge_counts_twice():
    # 把 net 3 的 wire 段重複一次，wires 在那 9 條邊上應為 2
```

- [ ] **Step 2: 跑測試確認失敗** — `PYTHONPATH=tools $SGR_PY -m pytest tests/py/test_evaluate.py -q`，Expected: `ModuleNotFoundError`
- [ ] **Step 3: 實作 `evaluate.py`**（全部用 numpy 向量化；`ispd19_test9` 有 960 萬個 via，不可用 Python 迴圈逐邊處理）
- [ ] **Step 4: 跑測試確認通過**
- [ ] **Step 5: Commit** — `git commit -am "feat: python evaluator with GGR demand/overflow definitions"`

---

## 階段 2：Xplace 量測版

### Task 4: 量測版複本、快照與解答匯出

**Files:**
- Create: `xplace_patch/setup_xplace_meas.sh`、`xplace_patch/0001-sgr-measurement.patch`（由複本的 `git diff` 產生）、`tools/sgr/xplace_worker.py`
- Modify（複本內）: `db/GRSetting.{h,cpp}`、`PyBindCppMain.cpp:13-42`、`gr/RouteForce.cpp:44-66`、`gr/GPURouter.{h,cu}`；新增 `gr/SgrIO.{h,cpp}`、`gr/sgr_container.h`
- Test: `tests/py/test_xplace_export.py`（標記 `@pytest.mark.gpu`）

**Interfaces:**
- Consumes: `container.h`（複製成 `sgr_container.h`）、`evaluate.py`
- Produces:
  - `setup_xplace_meas.sh`：`rsync -a --delete --exclude build --exclude cpp_to_py/cpybin --exclude __pycache__ $ROOT/Xplace/ $SGR/work/xplace-meas/`（每次都還原成原版原始碼，保留 build 目錄），複製 `container.h`，`git -C work/xplace-meas apply` 套用 patch，再用 Global Constraints 的工具鏈建置（`cmake -DCMAKE_CUDA_ARCHITECTURES=native -DPYTHON_EXECUTABLE=$SGR_PY -DCUDAToolkit_ROOT=/usr/local/cuda-11.8 ..`、`make -j28 && make install`）。重跑要是冪等的。
  - 新的 GR 參數（`load_gr_params` 的鍵，全部預設關閉）：`sgr_snapshot_out`、`sgr_solution_out`、`sgr_summary_out`（字串路徑）。任何 `sgr_*` 都沒給時，行為與輸出必須與原版逐位元相同。
  - `GPURouter::downloadState(std::vector<int>& wires, std::vector<int>& vias, std::vector<int>& ovflNet)`。
  - `RouteForce::run_ggr`：iter 0 的 `router.route` 之後、計時區間之外，若有 `sgr_snapshot_out` 就呼叫 `router.setToNets(grdb.grNets)` 與 `downloadState`，寫快照，並在 log 印 `SGR pr_state_hash=%016lx`。最後的 `setToNets` 之後若有 `sgr_solution_out` 就寫解答檔。
  - `xplace_worker.py`：`python -m sgr.xplace_worker --design D [--init z] [--rrr-iters 1] [--gpu 0] [--threads 16] [--snapshot-out F] [--solution-out F] [--summary-out F]`。流程照 `$ROOT/run_gamer_iccad2019.py:41-118` 的 `run_one`，`XPLACE_HOME` 換成 `work/xplace-meas`，輸入是 `$ROOT/datasets/iccad2019/<D>/<D>.input.{lef,def}`。最後印一行 `@@RESULT@@ {json}`，鍵含 `design, layers, grid_x, grid_y, ovfl_nets, gr_wl, gr_vias, est_shorts, t_parse, t_grdb, t_run_ggr, pr_state_hash`，並把同一份 JSON 寫到 `--summary-out`。

- [ ] **Step 1: 寫失敗的測試**

```python
STOCK = {"ispd18_test1": (367065.0, 19556, 0), "ispd19_test3": (798870.0, 51876, 154)}   # gr_wl, vias, ovfl_nets
@pytest.mark.gpu
@pytest.mark.parametrize("design", STOCK)
def test_export_matches_stock_and_evaluator(design, tmp_path):
    res = run_worker(design, init="z", rrr_iters=1, snapshot_out=tmp_path/"a.snap", solution_out=tmp_path/"a.sol")
    assert (res["gr_wl"], res["gr_vias"], res["ovfl_nets"]) == STOCK[design]      # 預設行為沒變
    snap, sol = snapio.read_snapshot(tmp_path/"a.snap"), snapio.read_solution(tmp_path/"a.sol")
    ev = evaluate.evaluate(snap, sol)
    assert ev["gr_wl"] == pytest.approx(res["gr_wl"], rel=1e-6) and ev["vias"] == res["gr_vias"]
    assert ev["est_shorts"] == pytest.approx(res["est_shorts"], rel=1e-4, abs=1e-6)
    init = dict(netWireOff=snap["netWireOff"], wireSeg=snap["wireSeg"], netViaOff=snap["netViaOff"], viaCell=snap["viaCell"])
    w, v = evaluate.rebuild_demand(snap, init)
    assert np.array_equal(w, snap["wires"]) and np.array_equal(v, snap["vias"])     # route 編碼理解正確
```
`STOCK` 的數字取自 `$ROOT/results_old/gamer_iccad2019/summary.csv`。`ispd19_test3` 在 pattern routing 後應有 149 條 overflow net（`snap["ovflNet"].sum() == 149`），也加進斷言。

- [ ] **Step 2: 跑測試確認失敗** — `PYTHONPATH=tools $SGR_PY -m pytest tests/py/test_xplace_export.py -q -m gpu`，Expected: worker 不存在
- [ ] **Step 3: 寫 `setup_xplace_meas.sh`，先不套 patch 建一次，確認複本能建置**（約 10 分鐘）
- [ ] **Step 4: 在複本內實作參數、`downloadState`、`SgrIO`、`run_ggr` 的兩個匯出點；寫 `xplace_worker.py`**
- [ ] **Step 5: 重建並跑測試確認通過**
- [ ] **Step 6: 產生 patch 並驗證可重現**

```bash
git -C work/xplace-meas add -A -- cpp_to_py/gpugr      # 新增的檔案要先 add 才會進 diff；只動複本自己的 index
git -C work/xplace-meas diff --cached -- cpp_to_py/gpugr ':!cpp_to_py/gpugr/gr/sgr_container.h' > xplace_patch/0001-sgr-measurement.patch
rm -rf work/xplace-meas && bash xplace_patch/setup_xplace_meas.sh && PYTHONPATH=tools $SGR_PY -m pytest tests/py/test_xplace_export.py -q -m gpu
git -C $ROOT/Xplace status --short     # 必須沒有輸出
```
- [ ] **Step 7: Commit** — `git add -A && git commit -m "feat: Xplace measurement copy with snapshot/solution export"`

### Task 5: 弱化初始解與 route 緩衝區

**Files:**
- Modify（複本內）: `gr/RouteForce.cpp:46`、`gr/PatternRoute.{h,cu}`（`cudaPatternRouteParallel` 於 `:591`，第一段迴圈於 `:644-669`，launch 於 `:1197`）、`gr/GPURouter.cu:7,890,932-963`、`db/GRSetting.{h,cpp}`、`PyBindCppMain.cpp`
- Create: `tools/sgr/weak_gate.py`、`tools/sgr/frozen.json`
- Modify: `tools/sgr/xplace_worker.py`、`xplace_patch/0001-sgr-measurement.patch`
- Test: `tests/py/test_weak_init.py`（`gpu`）

**Interfaces:**
- Produces:
  - GR 參數 `sgr_init_mode`：`z`（預設）、`blind`、`nearl`、`nearl_blind`；`sgr_route_len_per_pin`（預設 130，取代 `constexpr MAX_ROUTE_LEN_PER_PIN`）。
  - `blind`：iter 0 的 `setUnitVioCost(_unitShortVioCost, 0.1)` 改成折扣 `0.0`。via 成本不動。
  - `nearl`：`cudaPatternRouteParallel` 多一個參數 `int nearL`。為 1 時，第一段只保留「離起點 1 格」或「離終點 1 格」的 `b`（垂直層分支：`b == fromy + sgn(toy − fromy)` 或 `b == toy − sgn(toy − fromy)`；水平層分支同理換成 x），其餘維持初始化的 INF。
  - `setToNets` 把「route 用量超過緩衝區的 net 數」記到 `GPURouter::routeBufOverflowNets`，worker 以 `route_buf_overflow` 回報。worker 的 `--init` 接受上述四個值，`--route-len-per-pin N` 轉給參數。
  - worker 的 `@@RESULT@@` 多三個鍵：`pr_routed_nets`、`pr_ovfl_nets`、`route_buf_overflow`。
  - `weak_gate.py --modes blind,nearl_blind --gpu G`：對三個開發集設計各跑 `--rrr-iters 0`，印出每個 mode 的 `pr_ovfl_nets / pr_routed_nets`，第一個「三個設計都 ≥ 0.20」的 mode 寫入 `frozen.json` 的 `"weak_mode"`，並把表存到 `work/weak_gate.json`。都不過就以 exit code 2 結束。
  - `frozen.json` 初始內容：`{"weak_mode": null, "rounds": 5, "anbe": {}, "route_len_per_pin": 130, "frozen_commit": null}`。`xplace_worker.py --init weak` 解讀成 `frozen.json` 的 `weak_mode`。

- [ ] **Step 1: 寫失敗的測試**

```python
@pytest.mark.gpu
def test_default_unchanged():        # sgr_init_mode 未給時與原版相同
    assert run_worker("ispd19_test3", init="z", rrr_iters=1)["gr_wl"] == 798870.0
@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["blind", "nearl", "nearl_blind"])
def test_weak_modes_route_every_net(mode, tmp_path):
    z = run_worker("ispd19_test3", init="z", rrr_iters=0, snapshot_out=tmp_path/"z.snap")
    r = run_worker("ispd19_test3", init=mode, rrr_iters=0, snapshot_out=tmp_path/"w.snap")
    a, b = snapio.read_snapshot(tmp_path/"z.snap"), snapio.read_snapshot(tmp_path/"w.snap")
    for k in ("capacity", "wireDist", "fixedUsage", "fixedLength", "apCell", "netNoroute"):
        assert np.array_equal(a[k], b[k]), k                   # weak 不改 capacity、grid、netlist
    assert r["pr_routed_nets"] == z["pr_routed_nets"] == 7914
    if "blind" in mode: assert r["pr_ovfl_nets"] > z["pr_ovfl_nets"] == 149
    assert run_check(tmp_path/"w.snap")["pr_failed_nets"] <= run_check(tmp_path/"z.snap")["pr_failed_nets"]
@pytest.mark.gpu
def test_route_buffer_overflow_is_reported():
    base = run_worker("ispd19_test3", init="z", rrr_iters=1)
    assert base["route_buf_overflow"] == 0
    m = base["max_route_len_per_pin"]                  # setToNets 算出的 mx（log 的 "max routes[0] = M"）
    r = run_worker("ispd19_test3", init="z", rrr_iters=1, route_len_per_pin=m - 1)
    assert r["route_buf_overflow"] > 0
```
緩衝區只比實際用量少 1，溢出的幾個 int 會落在下一條 net 的緩衝區內，不會寫出配置範圍。不要用更小的值測試：kernel 內沒有邊界檢查。worker 的 `@@RESULT@@` 因此再多一個鍵 `max_route_len_per_pin`。
最後一個斷言裡的 `run_check` 依賴 Task 7 的 `scalable-gr check`；本 task 先用 Python 算「非 noroute、route 為空」的 net 數代替，Task 7 完成後換掉。

- [ ] **Step 2: 跑測試確認失敗**
- [ ] **Step 3: 實作四種 mode、執行期緩衝區大小、`route_buf_overflow` 回報**
- [ ] **Step 4: 跑測試確認通過**
- [ ] **Step 5: 跑門檻量測**

Run: `PYTHONPATH=tools $SGR_PY -m sgr.weak_gate --modes blind,nearl_blind --gpu 1`
Expected: 表格與 `PASS mode=<...>`，`frozen.json` 的 `weak_mode` 被填入。
**若 exit code 為 2：停止，把表格回報給使用者，不要繼續後面的 task**（spec §6.1）。

- [ ] **Step 6: 更新 patch、重現驗證、Commit** — 同 Task 4 Step 6，`git commit -m "feat: weak initial solution modes and route buffer overflow reporting"`

### Task 6: GAMER 的量測碼

**Files:**
- Create（複本內）: `gr/SgrStats.h`
- Modify（複本內）: `gr/GPURouter.cu:557-881`、`gr/MazeRoute.cu:990-1022`、`gr/PatternRoute.cu:1170-1214`、`gr/RouteForce.{h,cpp}`、`PyBindCppMain.cpp`
- Create: `tools/sgr/trace_check.py`
- Modify: `tools/sgr/xplace_worker.py`、patch
- Test: `tests/py/test_gamer_measure.py`（`gpu`）、`tests/py/test_trace_check.py`

**Interfaces:**
- Produces:
  - `struct SgrStats`：`launches`（依種類：`pr, cost, init, setInf, minall, sweepLR, sweepUD, path, routeFG, ripup, mark`）、每輪 `iterSec`、`ripupSec`、`batchGenSec`、`mrSec`、`mrNets`、`mrBatches`、`maxBatch`、`gpuBytesBaseline`、`gpuBytesPeak`（`cudaMemGetInfo`，取樣點：`router.initialize` 前、每輪結束）、`routeBufOverflowNets`。`RouteForce::sgrStats()` 以 dict 綁到 Python，worker 併入 `@@RESULT@@`（鍵 `launches`、`iter_sec`、`mr_nets`、`mr_batches`、`max_batch`、`peak_gpu_bytes`、…）。
  - 計數器是 host 端遞增，永遠開著。計時只用既有的同步點（`GPURouter.cu:566` 與 `:850`），不可新增同步。
  - GAMER 不可改：`use_tf`、stream、`MAX_BATCH_SIZE`、演算法都維持原狀。
  - GR 參數 `sgr_trace_dir`：設了才進 trace 模式。`getResults` 的非 tf 分支每個 kernel 後 `cudaDeviceSynchronize()` 並記時間；用一份 shadow 粗網格圖加一個計數 kernel 算 D（框內、框外分開），計數的時間不算進 `step_us`。
  - GR 參數 `sgr_dump_cost`：iter 1 第一批的成本 kernel 之後，把 `cost` 與 `viaCost`（`int32[L*N*N]`）寫成容器檔（magic `SGRCOST1`）。
  - trace 輸出 `steps.csv`、`batches.csv`、`nets.csv`。`steps.csv` 的欄位：指標文件 §6 第一張表的 23 欄，後面接擴充欄 `net,A_bbox,D_in_bbox,D_out_bbox,ties,via_edges_checked,batch_unfinished`。
  - 每個 attachment 寫 18 列：`setInf` 一列（`axis=reset`）、5 輪各三列、`Path` 一列（`axis=path`）、`routeFG` 一列（`axis=routeFG`）。
  - GAMER 各欄的填法：sweep 的 `axis` 依 kernel 實際沿哪個座標傳遞決定（沿 x 記 `H`、沿 y 記 `V`、`MinAll` 記 `via`），判定依據寫在 patch 註解；`direction=both`；`V` = 該 kernel 涵蓋的層數 × 粗網格格數；`A = L = X = V`；`A_bbox` = net 的 bounding box 換算成粗網格後的格數 × 層數；`unfinished_nets = 1`；`ready_tasks = batch_unfinished` = 該批還沒繞完的 net 數；`tile_*`、`owner_runs`、`cross_core_runs` 填 `NA`；`reset`、`path`、`routeFG` 列的 `V, A, L, X, D` 填 `NA`。
  - trace 模式另外在每批的成本 kernel 之後同步，把時間累加到 `SgrStats::costSec`（`timed` 模式量不到，回報 `NA`）。
  - `trace_check.py`：`check_steps(path) -> list[str]`（錯誤訊息清單）。檢查表頭前 23 欄逐字相符、每列 `0 ≤ D ≤ A ≤ L ≤ V`（任一為 `NA` 的列略過）、`A == 0` 的列 `D == 0`。CLI 有錯就 exit 1。`check_batches(path)` 檢查第二張表的 24 欄表頭。

- [ ] **Step 1: 寫失敗的測試**

```python
def test_trace_check_rejects_bad_rows(tmp_path):
    good = HEADER + "\nr,t,d,1,0,0,1,H,both,0,NA,NA,NA,100,40,100,100,7,3,3,12,NA,5.0"
    assert trace_check.check_steps(write(tmp_path, good)) == []
    bad = good.replace(",100,40,100,100,7,", ",100,40,100,100,41,")           # D > A
    assert "D <= A" in trace_check.check_steps(write(tmp_path, bad))[0]
    assert trace_check.check_steps(write(tmp_path, good.replace("run_id,trace_id", "trace_id,run_id")))  # 表頭順序錯
@pytest.mark.gpu
def test_gamer_counters_and_trace(tmp_path):
    t = run_worker("ispd19_test3", init="z", rrr_iters=1)
    assert t["gr_wl"] == 798870.0 and t["mr_nets"] == 149 and t["mr_batches"] == 47 and t["max_batch"] <= 100
    n_attach = t["launches"]["path"]
    assert t["launches"]["setInf"] == n_attach and t["launches"]["routeFG"] == n_attach
    assert t["launches"]["minall"] == 5 * n_attach == t["launches"]["sweepLR"] == t["launches"]["sweepUD"]
    assert t["peak_gpu_bytes"] > 0
    r = run_worker("ispd19_test3", init="z", rrr_iters=1, trace_dir=tmp_path)
    assert r["gr_wl"] == 798870.0                                             # trace 不改結果
    assert trace_check.check_steps(tmp_path/"steps.csv") == [] and trace_check.check_batches(tmp_path/"batches.csv") == []
    steps = pd.read_csv(tmp_path/"steps.csv")
    assert len(steps) == 18 * n_attach                                        # reset + 15 個 sweep + path + routeFG
```

- [ ] **Step 2: 跑測試確認失敗**
- [ ] **Step 3: 實作 `SgrStats`、計數點、記憶體取樣、trace 分支、`sgr_dump_cost`、`trace_check.py`**
- [ ] **Step 4: 跑測試確認通過**
- [ ] **Step 5: 更新 patch、重現驗證、Commit** — `git commit -m "feat: GAMER launch counters, stage timers and step trace"`

---

## 階段 3：scalable-gr 的 CPU 階段

### Task 7: 需求、overflow、route graph、連通檢查

**Files:**
- Create: `src/core/demand.{h,cpp}`、`src/core/net.h`、`src/core/route_graph.{h,cpp}`、`src/core/state.{h,cpp}`、`src/app/main.cpp`（`check` 子命令）
- Test: `tests/cpp/test_demand.cpp`、`tests/cpp/test_route_graph.cpp`、`tests/py/test_check_cli.py`

**Interfaces:**
- Consumes: `Snapshot`、`Grid`
- Produces:

```cpp
struct Demand { std::vector<int32_t> wires, vias; };                         // demand.h
int   inCellViaUsage(const Grid&, const Demand&, cell_t c);
float twoCellsViaUsage(const Grid&, const Demand&, cell_t e);
float inCellUsedArea(const Grid&, const Demand&, const float* fixed, cell_t c);
float wireDemand(const Snapshot&, const Demand&, cell_t e);
bool  wireOverflow(const Snapshot&, const Demand&, cell_t e);
bool  viaOverflow(const Snapshot&, const Demand&, cell_t lower);

struct NetRoute { std::vector<int32_t> wires /*(start,len)*/, vias; };       // net.h；多重集合
struct Net { int id; bool noroute; Box box; std::vector<std::vector<cell_t>> pins; NetRoute route; };
void applyRoute(Demand&, const NetRoute&, int sign);                         // 每條單位邊、每個 via 加 sign

struct RouteGraph {                                                          // route_graph.h
    struct Edge { int u, v; cell_t key; bool via; int mult; };               // key：wire 邊起點或 via 的下層格
    std::vector<cell_t> cells;  std::vector<Edge> edges;  std::vector<std::vector<int>> adj;
    std::vector<int> pinOfNode;                                              // 節點所屬 pin，-1 表示不是 access point
    static RouteGraph build(const Grid&, const Net&);                        // 節點 = route 經過的格 ∪ 所有 access point
    NetRoute toRoute(const std::vector<char>& alive) const;                  // 存活的邊重編成最長直線段，保留重數
};
struct Components { std::vector<int> compOfNode; std::vector<int> compOfPin; int count; };
Components components(const RouteGraph&, const std::vector<char>& alive);   // 同一個 pin 的 access point 視為相連
bool connected(const Grid&, const Net&);                                     // 所有 pin 同一塊

struct State { Snapshot snap; Demand demand; std::vector<Net> nets; };       // state.h
State makeState(Snapshot);                                                   // 由初始 route 建 nets 與 demand；測試的 stateFromS1() 即 makeState(makeS1())
State loadState(const std::string& snapshotPath);                            // makeState(readSnapshot(path))
std::vector<char> overflowNets(const State&);                                // 共用定義的 net overflow，含連通性
Solution toSolution(const State&, const std::string& router, const std::string& variant);
```
- `scalable-gr check --snapshot S [--solution SOL] [--out J.json]`：沒有 `--solution` 就檢查快照的初始 route。JSON 鍵：`disconnected`（非 noroute 且未連通的 net id）、`pr_failed_nets`、`demand_matches_snapshot`（只在沒有 `--solution` 時）、`ovfl_nets`、`ovfl_matches_snapshot`。`evaluate.py` 增加 `--check-bin PATH`，把 `disconnected` 的個數併入輸出（鍵 `disconnected_nets`）。

- [ ] **Step 1: 寫失敗的測試**

```cpp
TEST_CASE("S1 demand and overflow") {
    State st = stateFromS1();  const Grid& g = st.snap.grid;
    REQUIRE(st.demand.wires[g.idx(2, 4, 1)] == 3);  REQUIRE(st.demand.wires[g.idx(2, 1, 1)] == 1);
    REQUIRE(inCellViaUsage(g, st.demand, g.idx(1, 1, 1)) == 2);              // 下面上來一個、往上一個
    REQUIRE(wireDemand(st.snap, st.demand, g.idx(2, 3, 1)) == Approx(3 + 1.5 * std::sqrt(0.5)));
    for (int x = 1; x <= 9; ++x)
        REQUIRE(wireOverflow(st.snap, st.demand, g.idx(2, x, 1)) == (x == 3 || x == 4 || x == 5 || x == 7));
    auto ov = overflowNets(st);
    REQUIRE(std::vector<int>(ov.begin(), ov.end()) == std::vector<int>{1, 1, 1, 0, 0, 1});
}
TEST_CASE("route graph, components, multiplicity") {
    State st = stateFromS1();  const Grid& g = st.snap.grid;
    RouteGraph rg = RouteGraph::build(g, st.nets[2]);
    REQUIRE(rg.edges.size() == 16);                                           // 10 條 wire 邊 + 6 個 via
    std::vector<char> alive(rg.edges.size(), 1);
    REQUIRE(components(rg, alive).count == 1);
    alive[edgeIndex(rg, g.idx(2, 3, 1))] = 0;                                 // 切掉 (3,1)-(4,1)
    Components c = components(rg, alive);
    REQUIRE(c.count == 2);  REQUIRE(c.compOfPin[0] != c.compOfPin[1]);  REQUIRE(c.compOfPin[1] == c.compOfPin[2]);
    REQUIRE(connected(g, st.nets[4]));                                        // 兩個 pin 同一格
    REQUIRE_FALSE(connected(g, st.nets[5]));
    Net dup = st.nets[3];  dup.route.wires.insert(dup.route.wires.end(), dup.route.wires.begin(), dup.route.wires.end());
    RouteGraph d = RouteGraph::build(g, dup);
    REQUIRE(d.edges[edgeIndex(d, g.idx(2, 5, 8))].mult == 2);
    Demand dm{std::vector<int32_t>(g.cells()), std::vector<int32_t>(g.cells())};
    applyRoute(dm, d.toRoute(std::vector<char>(d.edges.size(), 1)), +1);
    REQUIRE(dm.wires[g.idx(2, 5, 8)] == 2);                                   // 重編後重數不變
}
```
```python
@pytest.mark.gpu     # 需要 Task 4 的快照
def test_check_cli_agrees_with_ggr(snap_ispd19_test3_z):
    j = run_check(snap_ispd19_test3_z)
    assert j["demand_matches_snapshot"] and j["ovfl_matches_snapshot"] and len(j["ovfl_nets"]) == 149
```

- [ ] **Step 2: 跑測試確認失敗**
- [ ] **Step 3: 實作**
- [ ] **Step 4: 跑測試確認通過**；把 Task 5 測試裡的暫代寫法換成 `scalable-gr check`
- [ ] **Step 5: Commit** — `git commit -am "feat: demand, overflow, route graph and connectivity check"`

### Task 8: net-level rip-up、終端、固定 padding、批次

**Files:**
- Create: `src/stages/ripup.{h,cpp}`、`src/stages/boundary.{h,cpp}`、`src/stages/batching.{h,cpp}`
- Test: `tests/cpp/test_ripup_net.cpp`、`tests/cpp/test_batching.cpp`

**Interfaces:**
- Consumes: `State`、`RouteGraph`、`overflowNets`
- Produces:

```cpp
struct Terminal { std::vector<cell_t> cells; };          // 一個 pin 的 access points，或一個保留塊的所有格
struct RerouteTask {
    int net;  std::vector<Terminal> terms;               // terms[0] 是初始的已繞集合
    Box box;                                             // 所有終端格的 bounding box
    Box ebox;                                            // 擴張並裁到 layout 內
    int retries = 0;  bool exclusive = false;            // exclusive：整張 layout、單獨成批
    float ovflBefore = 0, ovflAfter = 0;                 // ANBE 的 ρ 用
};
struct RipupResult { std::vector<RerouteTask> tasks; int64_t rippedWireEdges = 0, rippedVias = 0; };
RipupResult ripupNetLevel(State&);                       // 拆掉 overflowNets() 中非 noroute 的 net
std::vector<Terminal> terminalsOf(const Grid&, const Net&);   // 依目前 route 的連通塊；見下
void applyFixedPad(std::vector<RerouteTask>&, const Grid&, int k);
void expandForRetry(RerouteTask&, const Grid&);          // retries++；四邊各加 KAPPA；retries > 3 時 ebox = 整張 layout、exclusive = true
std::vector<std::vector<int>> makeBatches(const std::vector<RerouteTask>&);   // 回傳 tasks 的索引，依建立順序
```
- `ripupNetLevel`：route 清空、需求扣掉、`terms` = 原始 pins 依原順序（同 GAMER 以 pin 0 為起點）。`ovflBefore` = 拆線階段開始時該 net 各 wire 邊 `max(0, wireDemand − capacity)` 的總和，`ovflAfter` = 全部拆完後同一組邊的總和。
- `terminalsOf`：對目前的 route 取連通塊。有 route 的塊：`cells` = 塊內所有格 ∪ 附著其上的 pin 的 access points。沒被任何 route 碰到的 pin 自成一個終端。排序：格數多的在前，同數取最小格索引較小者。只有一個終端表示已連通。
- `makeBatches`：依 `ebox` 面積由大到小排序（同面積時 net id 大的在前，同 `GPURouter.cu:594-602`），每一批掃過剩下的清單，`ebox` 與批內任何 net 的 `ebox` 沒有共用任何一格才放入（相鄰但不共用格子可以同批）；`exclusive` 的 task 各自成批。沒有 100 的上限。結果必須是決定性的。

- [ ] **Step 1: 寫失敗的測試**

```cpp
TEST_CASE("net-level rip-up on S1") {
    State st = stateFromS1();  const Grid& g = st.snap.grid;
    RipupResult r = ripupNetLevel(st);
    REQUIRE(netIds(r.tasks) == std::vector<int>{0, 1, 2, 5});
    REQUIRE(r.rippedWireEdges == 26);  REQUIRE(r.rippedVias == 14);
    REQUIRE(st.demand.wires[g.idx(2, 4, 1)] == 0);  REQUIRE(st.demand.wires[g.idx(2, 4, 8)] == 1);   // net 3 不動
    REQUIRE(taskOf(r, 2).terms.size() == 3);  REQUIRE(taskOf(r, 2).terms[0].cells == std::vector<cell_t>{g.idx(0, 3, 1)});
    REQUIRE(sameBox(taskOf(r, 5).box, Box{2, 3, 9, 7}));
    REQUIRE(taskOf(r, 0).ovflBefore > 0);  REQUIRE(taskOf(r, 0).ovflAfter == 0);
}
TEST_CASE("pad and retry expansion clamp to layout") {
    // box {0,0,3,3} 在 12x10 上：pad 2 -> ebox {0,0,5,5}
    // expandForRetry 連呼叫 4 次：前三次每邊 +8 並裁邊，第四次 ebox == {0,0,11,9} 且 exclusive
}
TEST_CASE("batches are disjoint, ordered and deterministic") {
    // 5 個 task（net id 依序 10..14）：A{0,0,5,5} B{6,0,9,3} C{5,5,8,8} D{0,7,2,9} E{10,5,11,9}
    // 面積 36,16,16,9,10 -> 排序 A, C, B, E, D（B 與 C 同面積，net id 大的 C 在前）
    // 批 0 = {A, B, E, D}（C 與 A 在 (5,5) 重疊）；批 1 = {C}
    // 同一輸入呼叫兩次結果相同；每批內任兩個 ebox 不相交
}
```

- [ ] **Step 2: 跑測試確認失敗**
- [ ] **Step 3: 實作**
- [ ] **Step 4: 跑測試確認通過**
- [ ] **Step 5: Commit** — `git commit -am "feat: net-level rip-up, terminals, fixed padding, greedy batching"`

### Task 9: CPU 參考 maze

這是 sweep 語意的唯一定義，GPU kernel 的 `dist` 必須與它逐格相同。

**Files:**
- Create: `src/ref/cpu_maze.{h,cpp}`
- Test: `tests/cpp/test_cpu_maze.cpp`

**Interfaces:**
- Consumes: `Grid`、`Box`、`RerouteTask`
- Produces（`namespace sgr::ref`，陣列都是全域大小 `L*N*N`、GGR 索引，但只碰 `box` 內的格）：

```cpp
void buildPrefix(const Grid&, const int32_t* cost, int64_t* prefix);     // prefix[row*N + j] = Σ_{k<j} cost[row*N + k]，層 >= 1
void reset(const Grid&, const Box&, int32_t* dist, int32_t* prev);       // dist > 0 的格設 INF_DIST；prev = 自己
void sweepAlong(const Grid&, const int64_t* prefix, const Box&, bool verticalLayers, int32_t* dist, int32_t* prev);
void viaRelax(const Grid&, const int32_t* viaCost, const Box&, int32_t* dist, int32_t* prev);
void runSchedule(const Grid&, const int64_t* prefix, const int32_t* viaCost, const Box&, int rounds,
                 int32_t* dist, int32_t* prev);                           // reset；viaRelax；rounds × (H, V, viaRelax)
struct Pick { int term; cell_t target; };                                 // term = -1：沒有可達的終端
Pick selectTarget(const RerouteTask&, const std::vector<char>& termDone, const int32_t* dist);
std::vector<cell_t> backtrace(cell_t target, const int32_t* dist, const int32_t* prev);   // target, ..., dist==0 的格
int64_t pathCost(const Grid&, const int64_t* prefix, const int32_t* viaCost, const std::vector<cell_t>& path);
NetRoute pathToRoute(const Grid&, const std::vector<cell_t>& path);
```
- `sweepAlong` 的語意：對 axis 內每個走線層（`l ≥ 1` 且 `vertical(l) == verticalLayers`）、`box` 內每一列，令該列在 `box` 內沿走線方向的格為一段。段內每格 `j`：`new[j] = min(old[j], min_{i ≠ j} (old[i] + |P[j] − P[i]|))`，`old` 是這次 sweep 之前的值。`old[i] ≥ INF_DIST` 的來源略過；和以 `int64` 計算，`≥ INF_DIST` 的候選略過。只在嚴格變小時寫入，並設 `prev[j] = i` 所在的格。
- `viaRelax` 的語意：`box` 內每個 `(x,y)`，對 `l = 0..L−1` 的一疊格做「沿堆疊的 min-plus 閉包」：`new[l] = min_k (old[k] + Σ 兩者之間的 viaCost)`，`viaCost[c]` 是下層格 `c` 到 `up(c)` 的成本。嚴格變小才寫入，`prev` 設為來源層的格。
- `selectTarget`：在未完成終端的所有格中取 `dist` 最小者；同值取終端索引小的，再取格索引小的。最小值是 `INF_DIST` 回傳 `term = −1`。最小值是 0（目標已在已繞集合上）正常回傳，`backtrace` 的結果是只含該格的路徑。
- `backtrace` 沿 `prev` 走到 `dist == 0` 為止。相鄰兩點若同層同列就是一段 wire，若同 `(x,y)` 就是一疊 via；其他情況丟 `std::logic_error`。

- [ ] **Step 1: 寫失敗的測試**

```cpp
// 共用：uniform(g) 產生 S1 尺寸的成本：validEdge 的 cost = 100，其餘 GGR_INF_COST；viaCost 全部 400。
TEST_CASE("straight connection costs 4 vias + 9 edges") {
    // 來源 (1,1,l0)，目標 (10,1,l0)，box {1,1,10,1}，rounds = 1
    REQUIRE(dist[g.idx(0, 10, 1)] == 4 * 400 + 9 * 100);
    auto path = backtrace(g.idx(0, 10, 1), dist, prev);
    REQUIRE(path.front() == g.idx(0, 10, 1));  REQUIRE(path.back() == g.idx(0, 1, 1));
    REQUIRE(pathCost(g, prefix, viaCost, path) == 2500);
    NetRoute r = pathToRoute(g, path);  REQUIRE(r.vias.size() == 4);  REQUIRE(r.wires == std::vector<int32_t>{g.idx(2, 1, 1), 9});
}
TEST_CASE("L-shaped connection needs two rounds") {
    // 來源 (1,1,l0)，目標 (6,5,l0)，box {1,1,6,5}
    // rounds = 1：dist[target] == INF_DIST；rounds = 2：dist[target] == 4*400 + 9*100
}
TEST_CASE("sweep never leaves the box and never crosses a blocked source") {
    // box {2,2,5,5}，來源在框內：框外所有格的 dist、prev 與呼叫前完全相同
    // 所有來源都是 INF_DIST 時，runSchedule 後沒有任何格改變
}
TEST_CASE("target already on the routed set") {
    // 終端 1 的唯一格 dist == 0：selectTarget 回傳 {1, 該格}；backtrace 回傳長度 1；pathToRoute 為空
}
TEST_CASE("unreachable target") { /* 所有未完成終端的格都是 INF_DIST：selectTarget(...).term == -1 */ }
TEST_CASE("saturation") {
    // 一列上連續 150 條 GGR_INF_COST 的邊：越過 100 條後的格維持 INF_DIST，不可溢位成負數
}
```

- [ ] **Step 2: 跑測試確認失敗**
- [ ] **Step 3: 實作**（寫法以清楚為先，效能不重要）
- [ ] **Step 4: 跑測試確認通過**
- [ ] **Step 5: Commit** — `git commit -am "feat: CPU reference maze with private-window sweep schedule"`

---

## 階段 4：GPU

### Task 10: GPU 裝置層與成本 kernel

**Files:**
- Create: `src/gpu/device.{h,cu}`、`src/gpu/cost_kernels.cu`、`src/gpu/engine.{h,cu}`、`src/core/cost.{h,cpp}`
- Test: `tests/cpp/test_cost.cu`、`tests/py/test_cost_vs_xplace.py`（`gpu`）

**Interfaces:**
- Consumes: `Snapshot`、`Demand`、Task 6 的 `sgr_dump_cost`
- Produces:

```cpp
struct CostParams { float logisticSlope, viaMultiplier, unitViaCost; std::vector<float> unitShortDiscounted; };  // cost.h
CostParams scheduleFor(const Snapshot&, int iter, int rrrIters);            // 共用定義的成本排程

struct Counters { std::map<std::string, uint64_t> launches; uint64_t bytesAllocated = 0, peakBytes = 0; };       // device.h
template <class T> class DevBuf;                                             // RAII，配置時累加 Counters
#define SGR_LAUNCH(counters, name, call)                                     // 遞增 launches[name] 後執行 call

struct EngineConfig { int device = 0; int rounds = 5; bool trace = false; };                                    // engine.h
class Engine {
 public:
    Engine(const Grid&, const EngineConfig&);
    void uploadStatic(const Snapshot&);
    void uploadDemand(const Demand&);
    void computeCosts(const CostParams&);                                    // wire 成本、via 成本、prefix；3 次 launch
    void downloadCosts(std::vector<int32_t>& cost, std::vector<int32_t>& viaCost) const;
    void loadCosts(const std::vector<int32_t>& cost, const std::vector<int32_t>& viaCost);   // 重播用，會重建 prefix
    void downloadDemand(Demand&) const;
    const Counters& counters() const;
    // Task 11、12 會繼續加方法
};
```
- wire 成本照抄 `GPURouter.cu:304-319`，via 成本照抄 `GPURouter.cu:321-332` 與 `InCellUsage.cuh`（含 `myExp` 的整數位移寫法；檔頭註明出處）。另外把結果下限夾到 1，保證成本為正（backtrace 不成環的前提）。
- prefix 是 `int64`，定義同 `ref::buildPrefix`。

- [ ] **Step 1: 寫失敗的測試**

```cpp
TEST_CASE("schedule for one R&R iteration") {
    Snapshot s = makeS1();  CostParams p = scheduleFor(s, 1, 1);
    REQUIRE(p.logisticSlope == 2.0f);  REQUIRE(p.viaMultiplier == 100.0f);  REQUIRE(p.unitShortDiscounted[2] == 50.0f);
    CostParams q = scheduleFor(s, 2, 3);
    REQUIRE(q.logisticSlope == 4.0f);  REQUIRE(q.viaMultiplier == 20.0f);  REQUIRE(q.unitShortDiscounted[2] == Approx(50 * 0.7));
}
TEST_CASE("cost kernels on S1 with empty demand") {
    // demand 全 0、scheduleFor(s, 1, 1)
    REQUIRE(cost[g.idx(2, 4, 1)] == 100);                 // 沒有用量：expectedLen = 0，成本 = wireDist
    REQUIRE(cost[g.idx(0, 4, 1)] == GGR_INF_COST);        // capacity < 0.01
    REQUIRE(viaCost[g.idx(1, 4, 4)] == 40003);            // 400 * (100 + 2/257)：capacity 4、slope 2 -> myExp(8) = 256
    REQUIRE(viaCost[g.idx(0, 4, 4)] == 40201);            // 下層 capacity 0 -> 1/2：400 * (100 + 1/2 + 1/257)
    REQUIRE(prefixAt(g.idx(2, 5, 1)) - prefixAt(g.idx(2, 1, 1)) == 400);
    REQUIRE(e.counters().launches.at("cost_wire") == 1);
}
TEST_CASE("cost rises with usage") {
    // S1 原始需求、scheduleFor(s, 1, 1)：overflow 的邊 > 有一條 wire 的邊 > 沒用到的邊
    REQUIRE(cost[g.idx(2, 4, 1)] > cost[g.idx(2, 4, 8)]);  REQUIRE(cost[g.idx(2, 4, 8)] > 100);  REQUIRE(cost[g.idx(2, 4, 5)] == 100);
}
```
```python
@pytest.mark.gpu
def test_cost_matches_xplace(tmp_path):
    # 1. worker: ispd19_test3, init z, rrr_iters 1, sgr_dump_cost -> xcost
    # 2. scalable-gr cost-dump --snapshot ispd19_test3.z.snap --ripup net --iter 1 --out ours   （本 task 加的除錯子命令）
    for k in ("cost", "viaCost"):
        diff = np.abs(ours[k].astype(np.int64) - xcost[k])
        assert (diff == 0).mean() >= 0.9999 and diff.max() <= 1, k
```
這個測試同時驗證 `ripupNetLevel` 拆掉的集合與 GAMER 相同（否則需求不同、成本會大面積不符）。

- [ ] **Step 2: 跑測試確認失敗**
- [ ] **Step 3: 實作 `device`、成本 kernel、`Engine` 的這幾個方法、`cost-dump` 子命令**
- [ ] **Step 4: 跑測試確認通過**
- [ ] **Step 5: Commit** — `git commit -am "feat: GPU device layer and GGR cost kernels"`

### Task 11: sweep kernel

**Files:**
- Create: `src/gpu/sweep_kernels.cu`
- Modify: `src/gpu/engine.{h,cu}`
- Test: `tests/cpp/test_sweep.cu`

**Interfaces:**
- Consumes: `ref::runSchedule`（比對基準）、`Engine::loadCosts`
- Produces（`Engine` 新增）:

```cpp
struct StepStat { char axis; /* 'R' reset、'Z' via、'H'、'V'、'C' commit */ int round; int64_t D, ties; double us; };
void setOwners(const std::vector<Box>& eboxes);              // 建 belong map；格子不在任何框內為 -1；finished 全清為 0
void setSources(const std::vector<cell_t>& cells);           // dist 全部 INF_DIST、prev = 自己，再把這些格設 0
void setFinished(int owner, bool finished);                  // finished 的 owner 在 reset 時整框設 INF_DIST
void runSchedule(std::vector<StepStat>* stats = nullptr);    // reset；via；rounds × (H, V, via)
void downloadDist(std::vector<int32_t>& dist, std::vector<int32_t>& prev) const;
```
- 語意與 `ref::runSchedule` 相同，差別只在一次 launch 處理整張 layout 的所有框。owner 為 −1 的格不讀不寫。
- `EngineConfig::trace == false`：不同步、不計數，H 與 V 可以合併成一次 launch。`trace == true`：H、V、via 各自一次 launch，每次之後同步並填 `StepStat`（`D` = 嚴格下降的格數，`ties` = 最佳候選等於現值而未寫入的格數）。兩種模式的 `dist` 必須逐格相同。
- 注意 `N` 可達 1440，超過單一 block 1024 個 thread 的上限。
- `prev` 不要求與 CPU 參考相同，但必須是決定性的，且 `prev[c]` 與 `c` 的 owner 相同。

- [ ] **Step 1: 寫失敗的測試**

```cpp
TEST_CASE("GPU schedule equals CPU reference on S1-sized cases") { /* Task 9 的直線與 L 形兩例：dist 逐格相同 */ }
TEST_CASE("random multi-box equivalence") {
    // 固定種子 20 組：L ∈ {5,9}、m1dir ∈ {0,1}、X,Y ∈ [8,60]；cost ∈ [1,500]，5% 的邊為 GGR_INF_COST；viaCost ∈ [1,2000]
    // 1–8 個互不相交的隨機框，每框 1–4 個隨機來源格；rounds ∈ {1,3,5}
    // GPU：setOwners + setSources + runSchedule。CPU：每個框各自呼叫 ref::runSchedule。
    // 斷言：框內 dist 逐格相同；框外 dist 全為 INF_DIST、prev 為自己；每格 owner(prev[c]) == owner(c)
}
TEST_CASE("large rows: N = 1440") { /* X=1337, Y=1433, L=5，單一全圖框、3 個來源、rounds=2，dist 與 CPU 相同 */ }
TEST_CASE("trace and timed modes agree; D is exact") {
    // 同一輸入兩種模式的 dist 相同；trace 模式每步的 D 等於「該步前後 dist 嚴格變小的格數」（CPU 逐步重算）
}
TEST_CASE("finished owners stop propagating") {
    // 兩個框，setFinished(0, true) 後 runSchedule：框 0 內全為 INF_DIST，stats 的 D 只來自框 1
}
```

- [ ] **Step 2: 跑測試確認失敗**
- [ ] **Step 3: 實作 `reset`、沿向 sweep、via 鬆弛與其計數版本**（先求正確；效能在 Task 17 處理）
- [ ] **Step 4: 跑測試確認通過**
- [ ] **Step 5: Commit** — `git commit -am "feat: owner-gated dense sweep kernels matching the CPU reference"`

### Task 12: attachment 迴圈、R&R 驅動與 CLI

做完這個 task，SS 變體可以完整跑完一個設計。

**Files:**
- Create: `src/gpu/attach_kernels.cu`、`src/app/router.{h,cpp}`
- Modify: `src/gpu/engine.{h,cu}`、`src/app/main.cpp`
- Test: `tests/cpp/test_router.cu`、`tests/py/test_route_cli.py`

**Interfaces:**
- Consumes: Task 7–11 的全部介面
- Produces:

```cpp
struct AttachOutcome { int task; int term; std::vector<cell_t> path; bool finished; bool stalled; };   // engine.h
void Engine::beginBatch(const std::vector<const RerouteTask*>& tasks);    // setOwners + 終端 CSR + terms[0] 當來源
std::vector<AttachOutcome> Engine::attachStep(std::vector<StepStat>* stats = nullptr);
bool Engine::batchDone() const;

struct RouterOptions {                                                     // router.h
    std::string ripup = "net";  std::string boundary = "pad=0";  int rrrIters = 1;  int rounds = 5;
    std::string mode = "timed";  int gpu = 0;  std::string outDir;  std::string runId, variant;
    std::string anbeParams;  std::vector<std::pair<int,int>> dumpBatches;
};
struct RouterSummary;                                                      // 欄位與下面 summary.json 的鍵同名
RouterSummary runRouter(State&, const RouterOptions&);
```
- `attachStep`：`runSchedule` → 每條未完成的 net 選目標（規則同 `ref::selectTarget`）→ 沿 `prev` 回溯 → 把路徑上的格與新接上終端的所有格設為 `dist = 0` → 路徑的需求加到 GPU 的 `wires`/`vias` → 全部終端接上的 net 設 `finished`。整個步驟只在最後同步一次並下載每條 net 的精簡路徑。沒有可達終端的 net 回報 `stalled = true`，同時在 GPU 上設 `finished`（之後不再參與）。
- `runRouter` 的流程：

```
for iter = 1..rrrIters:
    params = scheduleFor(snap, iter, rrrIters)
    rip = (ripup == "net") ? ripupNetLevel(state) : ripupEdgeLevel(state, sr)      // Task 13 之前只有 net
    邊界：pad=k -> applyFixedPad；anbe -> applyAnbe（Task 14）
    engine.uploadDemand(state.demand);  queue = rip.tasks
    while queue 非空:
        batches = makeBatches(queue);  queue 清空
        for b in batches 的反向（預設；`--batch-order forward` 時依建立順序）:
            engine.computeCosts(params);  engine.beginBatch(b)             // 一批一個 cost version
            while !engine.batchDone(): 每個 outcome 用 ref::pathToRoute 併入該 net 的 route 並 applyRoute(+1)
            批內每條 net：connected() 不成立（含 stalled）-> terms = terminalsOf()；expandForRetry()；放回 queue
    斷言：這一輪所有 task 的 net 都 connected
```
- `exclusive` 的批次：`rounds` 改成「重複到某一輪的 D 為 0，最多 64 輪」（用計數版本）。64 輪後仍未連通就把該 net 記入 `summary.failed_nets`，程式以 exit code 3 結束。
- CLI：`scalable-gr route --snapshot S --out DIR [--ripup net|edge] [--boundary pad=K|anbe] [--rrr-iters 1] [--rounds 5] [--mode timed|trace] [--gpu 0] [--run-id ID] [--variant NAME] [--anbe-params F] [--dump-batch RR:B,...]`。未知選項或缺 `--snapshot`、`--out` 要印用法並以 exit code 2 結束。
- 輸出：`DIR/solution.sol`、`DIR/summary.json`。`summary.json` 的鍵：`design, init, variant, rrr_iters, rounds, nets_rerouted, wire_edges_ripped, vias_ripped, batches, max_batch, attachments, requeued, failed_nets, ovfl_nets_before, ovfl_nets_after, ripup_s, boundary_s, batching_s, maze_s, rr_s, launches{...}, launches_total, peak_gpu_bytes, snapshot_hash`。`rr_s` 不含讀快照與寫檔。
- 結束前做兩個自我檢查，不過就 exit code 4：`engine.downloadDemand()` 等於 CPU 的 `state.demand`；由最終 route 重算的需求等於 `state.demand`。

- [ ] **Step 1: 寫失敗的測試**

```cpp
TEST_CASE("SS routes S1 to a connected, consistent solution") {
    State st = stateFromS1();  RouterSummary s = runRouter(st, opts("net", "pad=0"));
    REQUIRE(s.nets_rerouted == 4);  REQUIRE(s.failed_nets == 0);
    for (auto& n : st.nets) if (!n.noroute) REQUIRE(connected(st.snap.grid, n));
    REQUIRE(st.nets[3].route.wires == stateFromS1().nets[3].route.wires);      // 沒被拆的 net 不變
    REQUIRE(s.launches_total > 0);
}
TEST_CASE("deterministic") { /* 跑兩次，toSolution() 的四個陣列逐位元相同 */ }
TEST_CASE("no overflow means nothing to do") {
    // S1 層 1–4 合法邊的 capacity 改成 100、net 5 的 noroute 設 1：nets_rerouted == 0、batches == 0，解答等於快照的初始 route
}
TEST_CASE("coincident pins attach with an empty path") {
    // net 的三個 pin 中有兩個在同一格：attachments 次數正常、該格的 vias/wires 需求沒有被多加
}
TEST_CASE("stalled net is requeued and still ends connected") {
    // rounds = 1、L 形的兩 pin net：第一批 stalled，requeued >= 1，最後 connected
}
TEST_CASE("every path stays in its own ebox and its cost is consistent") {
    // 攔截每個 AttachOutcome：path 的每一格都在該 task 的 ebox 內；pathCost(path) <= 選到目標時的 dist[target]
}
```
```python
def test_route_cli_on_s1(tmp_path):
    out = run_route(s1_snap(tmp_path), tmp_path/"o", ripup="net", boundary="pad=0")
    snap, sol = snapio.read_snapshot(...), snapio.read_solution(tmp_path/"o/solution.sol")
    assert run_check(snap_path, tmp_path/"o/solution.sol")["disconnected"] == []
    assert json.load(open(tmp_path/"o/summary.json"))["failed_nets"] == 0
def test_route_cli_usage_error(tmp_path):
    assert subprocess.run([BIN, "route", "--out", tmp_path]).returncode == 2
@pytest.mark.gpu
def test_ss_on_real_design(tmp_path, snap_ispd19_test3_z):
    out = run_route(snap_ispd19_test3_z, tmp_path/"o", ripup="net", boundary="pad=0")
    assert out["summary"]["nets_rerouted"] == 149 and out["summary"]["failed_nets"] == 0 and out["check"]["disconnected"] == []
```
最後一個測試另外把 `evaluate` 的結果印出來與 Task 4 的 GAMER 數字並排（只供人看，不斷言品質）。

- [ ] **Step 2: 跑測試確認失敗**
- [ ] **Step 3: 實作 attach kernel、`Engine` 的三個方法、`runRouter`、`route` 子命令**
- [ ] **Step 4: 跑測試確認通過**
- [ ] **Step 5: Commit** — `git commit -am "feat: attachment loop, R&R driver and route CLI (SS variant end to end)"`

---

## 階段 5：SR 與 ANBE

### Task 13: edge-level selective rip-up

**Files:**
- Create: `src/stages/sr.{h,cpp}`
- Modify: `src/app/router.cpp`
- Test: `tests/cpp/test_sr.cpp`

**Interfaces:**
- Consumes: `State`、`RouteGraph`、`components`、`terminalsOf`、`wireDemand`
- Produces:

```cpp
struct SrParams { float ut = 0.3f; float wTau = 0.3f, wPar = 0.4f, wPerp = 0.3f; float delta = 2.0f; };
RipupResult ripupEdgeLevel(State&, const SrParams&);
```
- 候選：拆線階段開始時 `wireOverflow` 的每條邊 `e`，配上每條 route 含 `e` 的非 noroute net `n`。
- 分數 `S = R·F·P`，都用當下的需求計算：
  - `R(e) = max(0, wireDemand(e) − ut·capacity(e))`。
  - `τ(n)`：2 個 pin 且 pin 的 bounding box 是一條線 → 0.2；2 個 pin 其他 → 0.5；其餘 → 1.0。
  - `A∥(e) = 0.5·m7 + 0.5·(1 − p90)`。`m7` = 同層、同一個沿向位置、橫向偏移 −3..+3 的七條邊（裁到 layout 內）的 `clamp((c − d)/c, 0, 1)` 平均，`c < 0.01` 的邊記 0。`p90` = 該層在 net 的 pin bounding box 內所有 `c ≥ 0.01` 的邊的 `min(1, d/c)` 的第 90 百分位（沒有邊時取 1）。
  - `A⊥(e)`：方向與 `e` 所在層相反、且該 net 沒有 wire 的走線層中，以 `e` 的 `(x,y)` 為中心 3×3 範圍內各邊 `clamp((c − d)/c, 0, 1)` 的平均，取各層的最大值；沒有這種層為 0。
  - `F = wTau·τ + wPar·A∥ + wPerp·A⊥`；`P = exp(−delta / (0.1·max(1, HPWL(n))))`，HPWL 取 pin bounding box。
  - 百分位一律用 nearest-rank：`sorted[ceil(p·n) − 1]`。
- 選取：最大堆，同分取 net id 小的、再取邊索引小的。取出後若該邊已不在該 net 的 route 內就丟棄；用當下需求重算分數，變小就放回堆裡；`S ≤ 0` 丟棄；否則執行拆線。堆空為止。
- 拆線（對 net `n` 的單位邊 `e`，在它的 `RouteGraph` 上）：移除 `e`，然後從兩端各自往外走：
  1. 目前節點是 pin 的 access point → 停。
  2. 存活度數為 1 → 移除那條邊，走到另一端，重複。
  3. 存活度數 ≥ 2（Steiner 點）：數它存活且「未 overflow」的鄰邊（wire 邊看 `wireOverflow`，via 看 `viaOverflow`）。若 ≤ 1 條，移除它所有存活的鄰邊，並從每個另一端繼續；否則停。
  每移除一條單位邊，需求依重數扣掉。
- 結束後，對每條被動過的 net 以及一開始就未連通的非 noroute net：`route = toRoute(alive)`、`terms = terminalsOf()`；終端數 > 1 才產生 `RerouteTask`。`box` 是所有終端格的 bounding box。`ovflBefore`/`ovflAfter` 的定義同 Task 8。
- `router.cpp`：`--ripup edge` 改呼叫 `ripupEdgeLevel`。

- [ ] **Step 1: 寫失敗的測試**

```cpp
TEST_CASE("SR on S1 rips the multi-pin net and exactly one of the straight nets") {
    State st = stateFromS1();  const Grid& g = st.snap.grid;  State orig = stateFromS1();
    RipupResult r = ripupEdgeLevel(st, SrParams{});
    REQUIRE(hasTask(r, 2));  REQUIRE(taskOf(r, 2).terms.size() == 3);  REQUIRE(st.nets[2].route.wires.empty());
    REQUIRE(hasTask(r, 0) != hasTask(r, 1));                                   // 恰好一條
    int kept = hasTask(r, 0) ? 1 : 0;
    REQUIRE(st.nets[kept].route.wires == orig.nets[kept].route.wires);
    REQUIRE(hasTask(r, 5));  REQUIRE_FALSE(hasTask(r, 3));
    REQUIRE(r.rippedWireEdges < 26);                                           // 少於 net-level
    for (int x : {3, 4, 5, 7}) {                                               // 最初 overflow 的邊都處理到目標
        cell_t e = g.idx(2, x, 1);
        REQUIRE((wireDemand(st.snap, st.demand, e) <= 0.3f * st.snap.capacity[e] || st.demand.wires[e] == 0));
    }
    REQUIRE(st.demand.wires == rebuildDemand(st).wires);  REQUIRE(st.demand.vias == rebuildDemand(st).vias);
}
TEST_CASE("only the overflowed branch of a tree is removed") {
    // 一條 4-pin 的 T 形 net，只有其中一個分支經過 overflow 邊，Steiner 點另外兩條鄰邊都沒 overflow：
    // 該分支從 Steiner 點到 pin 的邊全被移除，其餘邊不變；terms.size() == 2；terms[0] 是保留塊（含三個 pin）
}
TEST_CASE("Steiner point with one clean neighbour is dissolved") { /* 規則 3：鄰邊全部移除並繼續 */ }
TEST_CASE("multiplicity is respected") { /* route 內重複兩次的邊被拆時，需求減 2 */ }
TEST_CASE("net that stays connected yields no task") { /* route 有環，拆掉環上一段後仍連通 */ }
```
外加一個端到端測試：`runRouter(st, opts("edge", "pad=0"))` 在 S1 上所有非 noroute 的 net 都 connected、`wire_edges_ripped < 26`。

- [ ] **Step 2: 跑測試確認失敗**
- [ ] **Step 3: 實作**
- [ ] **Step 4: 跑測試確認通過**
- [ ] **Step 5: Commit** — `git commit -am "feat: edge-level selective rip-up"`

### Task 14: 方向性 RUDY 與 ANBE

**Files:**
- Create: `src/stages/rudy.{h,cpp}`、`src/stages/anbe.{h,cpp}`
- Modify: `src/app/router.cpp`
- Test: `tests/cpp/test_anbe.cpp`

**Interfaces:**
- Consumes: `RerouteTask`（含 `ovflBefore`/`ovflAfter`）、`State`、`wireDemand`
- Produces:

```cpp
struct AnbeParams {
    float fTopo[3] = {0.2f, 0.5f, 1.0f};  float pctl = 0.90f;  int sideStrip = 2;
    float theta[3] = {0.90f, 0.95f, 0.99f};  int kappa = KAPPA;  float rhoStar = 3.0f;
    std::vector<float> layerWeight;        // 空表示預設：1 / 同方向走線層數
    float usableMin = 0.1f;
};
AnbeParams loadAnbeParams(const std::string& kvFile);                       // key=value，沒列的鍵用預設
std::vector<float> expectedDemand(const State&, const std::vector<RerouteTask>&, const AnbeParams&);   // d_exp，L*N*N
struct Severity { float side[4]; };                                          // L, R, B, T
std::vector<Severity> sideSeverity(const State& preRipup, const State& postRipup,
                                   const std::vector<RerouteTask>&, const AnbeParams&);
void applyAnbe(std::vector<RerouteTask>&, const State& preRipup, const State& postRipup, const AnbeParams&);
```
- `expectedDemand`：`d_exp(e) = wireDemand_post(e) + Σ_m r_m(e)`。task `m` 對 `box(m)` 內每個走線層的每條 `validEdge`：`r_m(e) = w_l / span⊥`，垂直層 `span⊥ = ux − lx + 1`，水平層 `span⊥ = uy − ly + 1`。用 2D 差分陣列實作，不可逐 net 逐格累加。
- `util(e) = d_exp(e) / capacity(e)`，只算 `capacity ≥ 0.01` 的 `validEdge`。
- `σ(n,s) = f_topo · (g_cong + g_side(s))/2 · h_esc · O_s/ΣO · 1/max(1, ρ/ρ*)`：
  - `f_topo`：終端數 2 且 `box` 是一條線 → `fTopo[0]`；終端數 2 → `fTopo[1]`；其餘 → `fTopo[2]`。
  - `g_cong`：`box` 內所有走線層的 `util` 的第 `pctl` 百分位。`g_side(s)`：`s` 那一邊外側 `sideStrip` 格寬的帶狀區（裁到 layout，空則 0）內的同一統計。
  - `h_esc`：net 的主方向是 `box` 較長的那一邊；垂直於主方向、且該 net 在拆線前的 route 沒用過的走線層為候選。`h_esc = max_候選層 mean(clamp(1 − util, 0, 1)) · (可用層數 / 垂直方向走線層總數)`，可用層 = 候選層中上述平均 > `usableMin` 者。沒有候選層為 0。
  - `O_s`：net 在拆線前的每條 wire 邊，`o = max(0, wireDemand_pre − capacity)`。邊的位置相對 `box` 中心的偏移，各除以半寬、半高（至少 1）；`|nx| ≥ |ny|` 歸 L 或 R，否則歸 B 或 T。四邊加總後正規化；總和為 0 時四邊各 0.25。
  - `ρ = ovflBefore / max(ovflAfter, 1e-6)`。
- 門檻：本輪所有 task 四邊的 `σ` 合在一起，`θ_i` 是第 `theta[i]` 百分位（nearest-rank）。`δ_s = (σ(n,s) 嚴格大於幾個 θ_i) · kappa`。`ebox` = `box` 四邊各加 `δ_s` 後裁到 layout。
- `router.cpp`：`--boundary anbe` 在拆線前先複製一份 `State`（只需要 `demand` 與各 net 的 route），拆線後呼叫 `applyAnbe`；`--anbe-params` 沒給時用 `AnbeParams` 的預設值（runner 會把 `frozen.json` 的 `anbe` 轉成 kv 檔傳入）。

- [ ] **Step 1: 寫失敗的測試**

```cpp
TEST_CASE("directional RUDY spreads one crossing per direction") {
    // 空需求、一個 task，box {2,2,5,4}：任一條水平切線 y = 3 上，所有垂直層在 x ∈ [2,5] 的 r 加總 == Approx(1.0)
    // box 外的邊 d_exp == 0
}
TEST_CASE("percentile thresholds map to 0/1/2/3 kappa") {
    // 100 個 task，σ(n, L) = 1..100、其餘三邊為 0（直接餵給門檻函式）：400 個值
    // θ = {60, 80, 96}；δ_L == 0 (σ ≤ 60)、8 (61..80)、16 (81..96)、24 (97..100)；δ_R == δ_B == δ_T == 0
}
TEST_CASE("all-equal severities expand nothing") { /* σ 全部相同：每個 δ 都是 0 */ }
TEST_CASE("severity reacts to each factor in the right direction") {
    // 基準案例之上各改一項、其餘不變：
    //   右側帶狀區 util 提高      -> σ(n,R) 變大，σ(n,L) 不變
    //   overflow 邊全在 box 左半   -> O_L/ΣO == 1，σ(n,R) == σ(n,B) == σ(n,T) == 0
    //   ovflAfter 改為 0           -> ρ 很大，σ 四邊都變小
    //   net 用掉所有垂直方向的層   -> h_esc == 0，σ 四邊都是 0
}
TEST_CASE("ebox is clamped and contains box") { /* 靠邊的 task，δ 很大時 ebox 不超出 [0,X-1]×[0,Y-1] */ }
```
外加端到端：S1 上 `runRouter(opts("edge", "anbe"))` 與 `opts("net", "anbe")` 都 connected；每個 batch 內的 `ebox` 兩兩不相交。

- [ ] **Step 2: 跑測試確認失敗**
- [ ] **Step 3: 實作**
- [ ] **Step 4: 跑測試確認通過**
- [ ] **Step 5: Commit** — `git commit -am "feat: directional RUDY and adaptive net-boundary expansion"`

---

## 階段 6：量測

### Task 15: scalable-gr 的 trace 模式

**Files:**
- Create: `src/trace/trace.{h,cpp}`
- Modify: `src/app/router.cpp`
- Test: `tests/cpp/test_trace.cpp`、`tests/py/test_trace_mode.py`

**Interfaces:**
- Consumes: `StepStat`、`AttachOutcome`、`trace_check.py`
- Produces:

```cpp
struct RunInfo { std::string runId, traceId, design, variant, device; int seed = 0; };
struct AxisDims { int64_t V, layers; };
AxisDims axisDims(const Grid&, char axis);                 // H/V：該方向走線層數 × X × Y；via：L × X × Y
int64_t activeArea(const Grid&, const std::vector<const RerouteTask*>& unfinished, char axis);   // Σ ebox 面積 × 層數
int64_t ownerRuns(const Grid&, const std::vector<const RerouteTask*>& unfinished, char axis);    // Σ 框內列數 × 層數；via 為 Σ 面積
class TraceWriter { public: TraceWriter(const std::string& dir, const RunInfo&);
    void step(...);  void batch(...);  void net(...); };
```
- `steps.csv`：指標文件第一張表的 23 欄 + 擴充欄 `net,A_bbox,D_in_bbox,D_out_bbox,ties,via_edges_checked,batch_unfinished`（與 Task 6 相同，`scalable-gr` 的 `net`、`A_bbox`、`D_*_bbox` 填 `NA`）。每次 launch 一列：`axis ∈ {reset, via, H, V, commit}`（對應 `StepStat::axis` 的 `R, Z, H, V, C`），`round` 從 0 起（開頭的 via 是 round 0），`direction = both`。`reset` 與 `commit` 列的 `V, A, L, X, D` 填 `NA`。
- 各欄：`V = axisDims`；`A = activeArea`（當步開始時未完成的 net）；`L = X = V`；`D` 與 `ties` 來自 `StepStat`；`unfinished_nets = ready_tasks` = 未完成 net 數；`owner_runs = ownerRuns`；`cost_version` = 全程遞增的批次序號；`tile_*`、`cross_core_runs` = `NA`；`via_edges_checked = (L − 1)·X·Y`（只有 via 列）。
- `batches.csv`：指標文件第二張表的 24 欄。`device = RTX4090`、`variant`、`seed = 0`、`list_us` = `beginBatch` 的時間、`sweep_us` = 該批 H/V/via 列 `step_us` 的總和（`timed` 模式填 `NA`）、`trace_commit_us` = `commit` 列總和（`timed` 填 `NA`）、`wall_us`、`dram_read_B`/`dram_write_B` = 各次 launch 讀寫的陣列位元組數估計值加總、`peak_alloc_B`、`attachments`、`nets`、`valid`（批內 net 是否都 connected）、`status`（`ok` 或 `requeued:<n>`）；`dispatch_us, wait_us, peak_local_B, spill_B, noc_payload_B` = `NA`。
- `nets.csv`：`run_id,design,rr,batch,net,lx,ly,ux,uy,elx,ely,eux,euy,terms,attachments,finish_attach,retries,stalled`。
- `timed` 模式也寫 `batches.csv`（上述 `NA` 規則）與 `nets.csv`，不寫 `steps.csv`。`trace` 模式三張都寫，另在 `summary.json` 加 `cost_us`（成本 kernel 的同步時間總和）與 `cost_changed_frac`（相鄰兩批 wire 成本不同的邊比例的平均，由一個只在 trace 模式執行的計數 kernel 取得）。

- [ ] **Step 1: 寫失敗的測試**

```cpp
TEST_CASE("A, V and owner runs come from boxes only") {
    Grid g{5, 12, 10, 32, 0};  RerouteTask a, b;  a.ebox = {0, 0, 3, 2};  b.ebox = {5, 5, 6, 9};
    REQUIRE(axisDims(g, 'H').V == 2 * 12 * 10);  REQUIRE(axisDims(g, 'Z').V == 5 * 12 * 10);
    REQUIRE(activeArea(g, {&a, &b}, 'V') == 2 * (12 + 10));  REQUIRE(activeArea(g, {&b}, 'Z') == 5 * 10);
    REQUIRE(ownerRuns(g, {&a}, 'H') == 2 * 3);               // 水平層 2 層 × 3 列
    REQUIRE(activeArea(g, {}, 'H') == 0);
}
```
```python
def test_trace_mode_on_s1(tmp_path):
    t = run_route(s1, tmp_path/"t", mode="trace", ripup="edge", boundary="anbe")
    d = run_route(s1, tmp_path/"d", mode="timed", ripup="edge", boundary="anbe")
    assert open(tmp_path/"t/solution.sol","rb").read() == open(tmp_path/"d/solution.sol","rb").read()
    assert trace_check.check_steps(tmp_path/"t/steps.csv") == [] and trace_check.check_batches(tmp_path/"t/batches.csv") == []
    assert not (tmp_path/"d/steps.csv").exists() and (tmp_path/"d/batches.csv").exists()
    s = pd.read_csv(tmp_path/"t/steps.csv");  sw = s[s.axis.isin(["H", "V", "via"])]
    per_attach = sw.groupby(["rr", "batch", "attach"]).size()
    assert (per_attach == 1 + 3 * 5).all()                   # 開頭的 via + 5 輪 (H, V, via)
    assert (sw.groupby(["rr", "batch", "axis"]).A.apply(lambda a: a.is_monotonic_decreasing)).all()   # 同一方向的 A 只減不增
def test_empty_run_writes_headers_only(tmp_path):            # 沒有 overflow 的輸入
    run_route(s1_no_overflow, tmp_path/"e", mode="trace")
    assert len(pd.read_csv(tmp_path/"e/steps.csv")) == 0 and trace_check.check_steps(tmp_path/"e/steps.csv") == []
```

- [ ] **Step 2: 跑測試確認失敗**
- [ ] **Step 3: 實作**
- [ ] **Step 4: 跑測試確認通過**
- [ ] **Step 5: Commit** — `git commit -am "feat: step/batch/net trace for scalable-gr"`

### Task 16: 批次存檔、重播、owner 隔離檢查

**Files:**
- Create: `src/trace/batch_dump.{h,cpp}`、`src/app/replay.cpp`
- Modify: `src/app/router.cpp`、`src/app/main.cpp`
- Test: `tests/py/test_replay.py`

**Interfaces:**
- Consumes: `Engine`（`loadCosts`、`beginBatch`、`attachStep`、`downloadDist`）、`ref::runSchedule`
- Produces:

```cpp
struct BatchDump {
    Grid grid;  int rr, batch, rounds;  std::string design, variant;
    std::vector<int32_t> cost, viaCost;                       // 該批的成本陣列（GPU 算出來的）
    std::vector<RerouteTask> tasks;                           // net、terms、box、ebox、retries、exclusive，依批內順序
    std::vector<uint64_t> distHash;                           // 每個 attachment 的 sweep 結束後，dist 陣列的 FNV-1a 64
    std::vector<std::vector<cell_t>> paths;                   // 依 (attachment, task) 順序的路徑
};
void writeBatchDump(const std::string&, const BatchDump&);   BatchDump readBatchDump(const std::string&);
```
- `route --dump-batch RR:B[,RR:B...]`：指定的批次在執行時多下載 `dist` 算雜湊，寫到 `DIR/batch_rr<RR>_b<B>.dump`。`--dump-batch first` 與 `--dump-batch largest` 是兩個方便的別名（第一批、net 數最多的一批）。
- `scalable-gr replay --dump F [--verify] [--check-cpu] [--repeat K] [--gpu 0] [--out J.json]`：
  - `--verify`：重跑該批，每個 attachment 的 `dist` 雜湊與每條路徑都必須與存檔相同；不同就印出第一個不同的 attachment 並 exit 1。
  - `--check-cpu`：每個 attachment，對每條未完成的 net 在自己的 `ebox` 內跑 `ref::runSchedule`，與 GPU 的 `dist` 在該 `ebox` 內逐格比對；另外檢查所有 owner 為 −1 的格 `dist == INF_DIST`、每格 `prev` 與自己同 owner。不符 exit 1，並印出 net、格座標與兩邊的值。
  - `--repeat K`：不做任何檢查與下載，重跑 K 次，輸出每次的 wall time（ms）、平均、標準差。這是之後 G1–G3 的固定任務基準。

- [ ] **Step 1: 寫失敗的測試**

```python
def test_dump_and_replay_on_s1(tmp_path):
    run_route(s1, tmp_path/"o", ripup="edge", boundary="anbe", dump_batch="first")
    dump = next((tmp_path/"o").glob("batch_*.dump"))
    assert run_replay(dump, "--verify").returncode == 0
    assert run_replay(dump, "--check-cpu").returncode == 0
    run_replay(dump, "--repeat", "5", "--out", tmp_path/"r.json");  r = json.load(open(tmp_path/"r.json"))
    assert len(r["wall_ms"]) == 5 and all(t > 0 for t in r["wall_ms"])
def test_verify_detects_tampering(tmp_path):
    # 把存檔裡 cost 陣列的一個框內元素加 1000 後重寫：--verify 的 returncode == 1
def test_replay_missing_file():
    assert run_replay("/nonexistent.dump", "--verify").returncode != 0
@pytest.mark.gpu
def test_isolation_on_real_batch(tmp_path, snap_ispd19_test3_z):
    run_route(snap_ispd19_test3_z, tmp_path/"o", ripup="net", boundary="pad=0", dump_batch="largest")
    dump = next((tmp_path/"o").glob("batch_*.dump"))
    assert run_replay(dump, "--verify").returncode == 0 and run_replay(dump, "--check-cpu").returncode == 0
```

- [ ] **Step 2: 跑測試確認失敗**
- [ ] **Step 3: 實作**
- [ ] **Step 4: 跑測試確認通過**
- [ ] **Step 5: Commit** — `git commit -am "feat: batch dump, bit-exact replay and CPU owner-isolation check"`

### Task 17: 參考 kernel、基準測試與 sweep 最佳化

**Files:**
- Create: `src/gpu/ref_kernel.cu`、`src/app/bench.cpp`、`docs/bench/sweep-vs-ref.md`
- Modify: `src/gpu/sweep_kernels.cu`、`src/app/main.cpp`
- Test: `tests/py/test_bench.py`

**Interfaces:**
- Consumes: `Engine`、`BatchDump`
- Produces:
  - 參考 kernel：每個走線層的每一格，讀 `dist`、`prefix`（`int64`）、`belong` 各一次，寫 `dist` 一次（寫回原值），沒有任何跨格依賴。
  - `scalable-gr bench --dump F [--repeat 50] [--gpu 0] --out J.json`：載入存檔的批次（成本、框、來源），各自重複 `repeat` 次並在每次之後同步，取中位數。JSON 鍵：`ref_ms`、`sweep_h_ms`、`sweep_v_ms`、`via_ms`、`reset_ms`、`sweep_ratio = (sweep_h_ms + sweep_v_ms) / ref_ms`、`cells`（走線層格數）、`cells_per_s = cells / ((sweep_h_ms + sweep_v_ms)/1000)`。
- 目標：三個開發集設計上 `sweep_ratio ≤ 4.0`。

- [ ] **Step 1: 寫失敗的測試**

```python
def test_bench_reports_all_keys(tmp_path):                   # 在 S1 的存檔上跑，只驗證格式
    j = run_bench(s1_dump(tmp_path), repeat=3)
    for k in ("ref_ms", "sweep_h_ms", "sweep_v_ms", "via_ms", "reset_ms", "sweep_ratio", "cells", "cells_per_s"):
        assert k in j and j[k] > 0
    assert j["cells"] == 4 * 12 * 10
```
- [ ] **Step 2: 跑測試確認失敗**
- [ ] **Step 3: 實作參考 kernel 與 `bench`，跑測試確認通過**
- [ ] **Step 4: 產生開發集的快照與存檔，量基準**

```bash
for d in ispd18_test5 ispd19_test9 ispd19_test9_metal5; do
  PYTHONPATH=tools $SGR_PY -m sgr.xplace_worker --design $d --init weak --rrr-iters 0 --gpu 1 --snapshot-out work/snap/$d.weak.snap
  build/scalable-gr route --snapshot work/snap/$d.weak.snap --out work/runs/bench/$d --ripup net --boundary pad=0 --dump-batch largest --gpu 1
  build/scalable-gr bench --dump work/runs/bench/$d/batch_*.dump --gpu 1 --out work/runs/bench/$d/bench.json
done
```
把三組數字記到 `docs/bench/sweep-vs-ref.md`（表格：設計、`N`、`ref_ms`、`sweep_h_ms`、`sweep_v_ms`、`sweep_ratio`、`cells_per_s`、commit）。

- [ ] **Step 5: 若任一設計 `sweep_ratio > 4.0`，最佳化 sweep kernel**

每改一版：`ctest`（Task 11 的等價測試必須全過）→ 重跑 Step 4 的 `bench` → 在 `sweep-vs-ref.md` 加一列。可嘗試的方向：把 `dist`/`prefix` 另存成「沿向為慢軸」的轉置副本讓一個 thread 掃一列時記憶體存取連續；H、V 合併成一次 launch；`belong` 的列起點預先算好。停止條件：三個設計都 ≤ 4.0，或連續兩版沒有改善。達不到就把最終倍數記下來，報告（Task 21）要註明「sweep 占比只能當上限」。

- [ ] **Step 6: Commit** — `git commit -am "perf: reference kernel, bench command and sweep kernel tuning"`

---

## 階段 7：實驗與分析

### Task 18: 執行腳本與比較表

**Files:**
- Create: `tools/sgr/run_matrix.py`、`tools/sgr/collect.py`
- Test: `tests/py/test_run_matrix.py`

**Interfaces:**
- Consumes: `xplace_worker.py`、`scalable-gr route`、`evaluate.py`、`scalable-gr check`、`frozen.json`
- Produces:
  - 設計集合：`smoke = [ispd18_test1, ispd19_test3]`；`dev = [ispd18_test5, ispd19_test9, ispd19_test9_metal5]`；`holdout = [ispd18_test8, ispd18_test10, ispd19_test7, ispd19_test8, ispd18_test5_metal5, ispd18_test8_metal5, ispd18_test10_metal5, ispd19_test7_metal5, ispd19_test8_metal5]`；`full = dev + holdout`。
  - router 名稱與選項：`gamer`（worker `--rrr-iters 1`）、`ss`（`--ripup net --boundary pad=0`）、`ss_sr`（`edge`, `pad=0`）、`ss_anbe`（`net`, `anbe`）、`full`（`edge`, `anbe`）、`ss_pad1`、`ss_pad2`。
  - `python -m sgr.run_matrix --designs smoke|dev|holdout|full|NAME,... --init weak|z --routers LIST --modes timed,trace --repeats 5 --gpu G --tag TAG [--timeout 7200] [--dry-run] [--snapshots-only] [--force]`。`--repeats` 只套用在 `timed`，`trace` 固定跑 1 次。`--snapshots-only` 只產生缺少的快照就結束。`scalable-gr` 的 `--rounds` 與 `--anbe-params` 由 `frozen.json` 帶入。
  - 每個組合一個子行程、一個資料夾 `work/runs/<TAG>/<design>/<init>/<router>/<mode>_<rep>/`，內有 `cmd.txt, log.txt, status.json, summary.json, solution.sol, eval.json`，trace 模式另有三張 CSV。快照不存在就先產生 `work/snap/<design>.<init>.snap`。
  - 每個 `timed` 執行前查 `nvidia-smi --query-compute-apps=pid --format=csv,noheader -i G`：有其他行程就把該組合記為 `status = "gpu_busy"` 並跳過，不重試。結果寫進 `status.json`（鍵 `status, returncode, wall_s, gpu_idle_checked`）。
  - GAMER 的每次執行都比對 worker 回報的 `pr_state_hash` 與快照的 `stateHash`，不同則 `status = "pr_state_mismatch"`。
  - GAMER 回報 `route_buf_overflow > 0` 時，以兩倍的 `--route-len-per-pin` 重跑（上限 1040），並把最後用的值寫回 `frozen.json` 的 `route_len_per_pin`（只在 Task 20 凍結前允許）。
  - 一個組合失敗、逾時或被跳過不影響其他組合；結束時印出每種 `status` 的個數，有非 `ok` 就 exit 1。
  - 已有 `status == "ok"` 的資料夾預設略過（`--force` 才重跑）。
  - `python -m sgr.collect --tag TAG --out work/runs/TAG/comparison.csv`：每個（設計、初始解、router）一列：`design, init, router, n_timed, gr_wl, vias, ovfl_nets, overflow_sum, est_shorts, score, disconnected_nets, rr_s_mean, rr_s_std, nets_rerouted, batches, max_batch, peak_gpu_mb, launches_total, nondeterministic`。GAMER 的 `rr_s` 是 iter ≥ 1 的時間總和。同一組合的多次 `timed` 執行，品質欄位應完全相同：`scalable-gr` 的變體若不同，在該列加註 `!nondeterministic` 並 exit 1；`gamer` 若不同，品質欄位取平均、`nondeterministic` 欄填 1，不算錯誤（GAMER 照出廠狀態量測，不修）。

- [ ] **Step 1: 寫失敗的測試**

```python
def test_dry_run_lists_matrix(capsys):
    run_matrix.main(["--designs", "dev", "--init", "weak", "--routers", "gamer,ss,full", "--modes", "timed,trace",
                     "--repeats", "5", "--gpu", "1", "--tag", "t", "--dry-run"])
    lines = [l for l in capsys.readouterr().out.splitlines() if l.startswith("RUN ")]
    assert len(lines) == 3 * 3 * (5 + 1)
def test_failed_combo_does_not_stop_others(tmp_path, monkeypatch):
    # 把 route 指令換成 `false`、evaluate 換成假的成功：三個組合都留下 status.json，status 為 "fail"，main 回傳 1
def test_gpu_busy_is_skipped(monkeypatch, tmp_path):
    monkeypatch.setattr(run_matrix, "gpu_compute_pids", lambda g: [1234])
    # timed 組合的 status == "gpu_busy"，子行程沒有被啟動；trace 組合照跑
def test_collect_flags_nondeterminism(tmp_path):
    # router=ss 的兩個 timed 資料夾 score 不同：collect 回傳 1，輸出含 "!nondeterministic"
    # router=gamer 時回傳 0，nondeterministic 欄為 1
def test_unknown_design_is_rejected():
    with pytest.raises(SystemExit): run_matrix.main(["--designs", "nope", "--init", "z", "--routers", "ss", "--tag", "t"])
```
- [ ] **Step 2: 跑測試確認失敗**
- [ ] **Step 3: 實作**
- [ ] **Step 4: 跑測試確認通過**
- [ ] **Step 5: 跑冒煙矩陣（spec §9 第 1 項）**

Run: `PYTHONPATH=tools $SGR_PY -m sgr.run_matrix --designs smoke --init z --routers gamer,ss,ss_sr,ss_anbe,full,ss_pad1,ss_pad2 --modes timed,trace --repeats 2 --gpu 1 --tag smoke && PYTHONPATH=tools $SGR_PY -m sgr.collect --tag smoke --out work/runs/smoke/comparison.csv`
Expected: 全部 `ok`；`comparison.csv` 每列 `disconnected_nets == 0`；`ispd18_test1` 各 router 的 `nets_rerouted == 0`。再對每個 trace 資料夾跑 `python -m sgr.trace_check`，全部通過。

- [ ] **Step 6: Commit** — `git commit -am "feat: experiment runner and comparison table"`

### Task 19: 指標分析與圖

**Files:**
- Create: `tools/sgr/analyze.py`、`tools/sgr/plots.py`
- Test: `tests/py/test_analyze.py`

**Interfaces:**
- Consumes: `steps.csv`、`batches.csv`、`nets.csv`、`summary.json`
- Produces（`analyze.py`，輸入都是 pandas DataFrame）:

```python
TILE_SIZES = (16, 32, 64, 128, 256);  TAUS = (0.01, 0.05, 0.10, 0.25, 0.50)
def sweep_rows(steps) -> DataFrame                           # axis ∈ {H, V, via}
def alpha(steps) -> Series                                   # A / V；V == 0 為 NaN
def tile_L(nets, steps, grid, B) -> Series                   # 每個 sweep 列的 L(B)
def m01_alpha_summary(steps) -> dict                         # per-batch 初值/末值的分布、ΣA/ΣV、時間加權平均
def m02_m03(steps, nets, grid) -> DataFrame                  # 每個 B：gamma = ΣA/ΣL、skip = 1 − ΣL/ΣV
def m04_F(steps) -> dict                                     # {tau: Σ step_us[alpha ≤ tau] / Σ step_us}，只用 sweep 列
def m06_f(steps, summary, flow_s) -> dict                    # f_sweep、f_maze、f_flow
def m10_delta(steps) -> dict                                 # ΣD/ΣA，A == 0 的列排除
def m11_runs(nets, grid) -> DataFrame                        # 每方向：段數、長度 P10/P50/P90、長度 < 32 的比例
def m12_tail(steps, nets) -> dict                            # 未完成 ≤ 10% 的步驟時間占比、每 net 接入次數分布
def m14_beta(nets, steps, grid) -> DataFrame                 # 每個 B：beta、beta_w
def m07_memory(batches, summary) -> dict                     # peak_alloc_B、Σ dram_read_B、Σ dram_write_B，及每 attachment、每 net 的平均
def m08_sched(batches, summary) -> dict                      # ripup_s、boundary_s、batching_s、Σ list_us，及各自占 rr_s 的比例
def m13_J(steps) -> dict                                     # ready_tasks 的 P10/P50/P90
def m15_reuse(steps, summary) -> dict                        # 每個 cost_version 的 sweep 次數、cost_us、cost_changed_frac
def m18_throughput(batches, summary) -> dict                 # attachments/s、nets/s、批次 wall_us 的 P50/P95、ΣX
def analyze_run(run_dir) -> dict                             # 以上全部，寫成 run_dir/metrics.json
```
- `tile_L`：tile 是 `(x,y)` 上對齊原點的 `B×B` 方塊，不切層，邊緣裁到 `X×Y`。某步的 `L(B)` = 與任一未完成 net 的 `ebox` 相交的 tile 面積總和 × 該 axis 的層數。未完成集合由 `nets.csv` 的 `finish_attach` 決定（`attach ≤ finish_attach` 的 net 在該步未完成）。
- `m11_runs`：每個 `ebox` 的每一列是一段，長度為框沿該方向的邊長；每個批次的每個 net 各算一次。
- `m14_beta`：`beta` = `ebox` 跨超過一個 tile 的 net 比例；`beta_w` 的工作量 = 該 net 未完成期間每次 sweep 的 `ebox` 面積 × 層數的累加。
- `m12_tail`：「最後 10%」定義為 `unfinished_nets ≤ ceil(0.1 · 該批 net 數)` 的步驟。
- GAMER 的 trace 沒有 `ebox`，`m02_m03`、`m11_runs`、`m14_beta` 回傳 `None`；`alpha` 另外提供 `A_bbox / V` 的版本（鍵 `alpha_bbox`）。
- `plots.py`：`plot_alignment(run_dir, out_png)`（α、未完成 net 數、每步時間，共用 x 軸）、`plot_alpha_gamma_heatmap(run_dir, B, out_png)`（10×10 分箱，顏色是該箱的 `step_us` 占比）、`plot_tile_sizes(run_dirs, out_png)`（各 B 的 `L/V` 與 `beta_w`）。
- CLI：`python -m sgr.analyze --run RUN_DIR [--plots]`。對保留集設計的資料夾呼叫時直接拒絕（exit 2，訊息說明保留集本輪不分析），除非給 `--allow-holdout`。

- [ ] **Step 1: 寫失敗的測試**

```python
def toy():   # 一個 12x10、L=5、m1dir=0 的 grid；一批兩條 net；手工填的 steps/nets
    nets = DataFrame([dict(rr=1, batch=0, net=7, elx=0, ely=0, eux=3, euy=2, finish_attach=0),
                      dict(rr=1, batch=0, net=9, elx=5, ely=5, eux=6, euy=9, finish_attach=1)])
    steps = DataFrame([dict(rr=1, batch=0, attach=0, round=1, axis="H", V=240, A=44, D=10, step_us=30.0, unfinished_nets=2),
                       dict(rr=1, batch=0, attach=1, round=1, axis="H", V=240, A=20, D=0,  step_us=10.0, unfinished_nets=1)])
    return steps, nets, dict(L=5, X=12, Y=10, m1dir=0)
def test_alpha_and_F():
    s, n, g = toy()
    assert list(analyze.alpha(s).round(4)) == [round(44/240, 4), round(20/240, 4)]
    F = analyze.m04_F(s);  assert F[0.10] == pytest.approx(10/40) and F[0.25] == 1.0 and F[0.05] == 0.0
def test_tile_L():
    s, n, g = toy()
    # B=16：整張圖一個 tile -> 兩步的 L 都是 2*12*10 = 240
    assert list(analyze.tile_L(n, s, g, 16)) == [240, 240]
    # B=4：net 7 蓋到 tile (0,0)；net 9 蓋到 x∈[4,7] 的 tile 欄、y∈[4,7] 與 [8,9] 兩列 -> 16 + 8 格
    assert list(analyze.tile_L(n, s, g, 4)) == [2 * (16 + 16 + 8), 2 * (16 + 8)]
def test_delta_and_runs():
    s, n, g = toy()
    assert analyze.m10_delta(s)["delta"] == pytest.approx(10 / 64)
    r = analyze.m11_runs(n, g).set_index("axis")
    assert r.loc["H", "runs"] == 2 * (3 + 5) and r.loc["H", "frac_lt32"] == 1.0
def test_empty_steps_give_nan_not_crash():
    out = analyze.m04_F(toy()[0].iloc[0:0]);  assert all(np.isnan(v) for v in out.values())
def test_holdout_is_refused(tmp_path):
    assert subprocess.run([PY, "-m", "sgr.analyze", "--run", fake_run(tmp_path, "ispd18_test8")]).returncode == 2
```
- [ ] **Step 2: 跑測試確認失敗**
- [ ] **Step 3: 實作**
- [ ] **Step 4: 跑測試確認通過**；再對 Task 18 的 `smoke/ispd19_test3/z/full/trace_0` 跑 `python -m sgr.analyze --run ... --plots`，確認產出 `metrics.json` 與三張 PNG
- [ ] **Step 5: Commit** — `git commit -am "feat: metric analysis and plots"`

### Task 20: 開發集調參、凍結、nsys 核對

這個 task 沒有新程式，產出是凍結的參數與記錄。只能用開發集。

**Files:**
- Modify: `tools/sgr/frozen.json`
- Create: `docs/report/tuning-log.md`

- [ ] **Step 1: 跑開發集的批次統計**

Run: `PYTHONPATH=tools $SGR_PY -m sgr.run_matrix --designs dev --init weak --routers ss,ss_anbe,ss_pad2,ss_sr,full --modes timed --repeats 1 --gpu 1 --tag tune0`
從 `summary.json` 列出每個設計的 `batches`、`max_batch`、`nets_rerouted`、`requeued`、`failed_nets`。

- [ ] **Step 2: 調 ANBE 參數**

目標（論文 Fig. 9）：`batches(ss_anbe) / batches(ss)` 落在 1.0–1.25（論文 1.07）、`max_batch(ss_anbe) / max_batch(ss) ≥ 0.9`、`batches(ss_pad2) / batches(ss)` 明顯較大（論文 2.10）。可調的只有 `AnbeParams` 的欄位。每試一組都記到 `tuning-log.md`（參數、三個設計的兩個比值、`score`）。三個設計都落在範圍內就停；試過 8 組仍達不到，選最接近的一組並在 log 寫明差距。

- [ ] **Step 3: 調 sweep 輪數**

對 `rounds ∈ {3, 5, 8}` 跑 `full` 變體。選「`requeued == 0` 且 `score` 與 `rounds = 8` 相差 ≤ 0.5%」的最小值；都不符合就用 8。記到 log。

- [ ] **Step 4: nsys 核對 launch 次數**

```bash
for d in ispd18_test5 ispd19_test9 ispd19_test9_metal5; do
  nsys profile -o work/runs/nsys/$d.full --force-overwrite true build/scalable-gr route --snapshot work/snap/$d.weak.snap --out work/runs/nsys/$d.full.out --ripup edge --boundary anbe --gpu 1
  nsys profile -o work/runs/nsys/$d.gamer --force-overwrite true $SGR_PY -m sgr.xplace_worker --design $d --init weak --rrr-iters 1 --gpu 1 --summary-out work/runs/nsys/$d.gamer.json
  nsys stats --report cuda_api_sum --format csv -o work/runs/nsys/$d.full work/runs/nsys/$d.full.nsys-rep
  nsys stats --report cuda_api_sum --format csv -o work/runs/nsys/$d.gamer work/runs/nsys/$d.gamer.nsys-rep
done
```
`nsys` 與 `ncu` 在 `/usr/local/cuda/bin/`。
Expected: `scalable-gr` 的 `cudaLaunchKernel` 次數等於 `summary.json` 的 `launches_total`；GAMER 的差距 ≤ 1%（torch 自己會多幾次 launch）。把兩邊的次數與 `cudaLaunchKernel` 累計時間記到 log。不符就回頭修計數點，不可調整容許值。

- [ ] **Step 5: 凍結**

把選定的 `anbe`、`rounds` 寫進 `frozen.json`，`frozen_commit` 先留空；commit 之後把該 commit 的 hash 填回 `frozen_commit` 再 commit 一次。

```bash
git add -A && git commit -m "chore: freeze dev-set parameters" && \
  $SGR_PY - <<'EOF'
import json, subprocess
p = "tools/sgr/frozen.json"; j = json.load(open(p))
j["frozen_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
json.dump(j, open(p, "w"), indent=2)
EOF
git commit -am "chore: record frozen commit"
```
此後不可再改 `src/stages/`、`src/gpu/` 的行為或 `frozen.json` 的參數。

### Task 21: 完整執行與報告

**Files:**
- Create: `tools/sgr/report.py`、`docs/report/2026-12-scalable-gr-report.md`
- Test: `tests/py/test_report.py`

**Interfaces:**
- Consumes: `comparison.csv`、各 run 的 `metrics.json`、`docs/bench/sweep-vs-ref.md`、`tuning-log.md`、`work/weak_gate.json`
- Produces: `python -m sgr.report --tag TAG --out docs/report/2026-12-scalable-gr-report.md`。報告的章節固定為：
  1. 設定（硬體、commit、`frozen.json`、`weak` 用了哪種做法與各設計的 overflow 比例、GAMER 的已知限制：同批 net 循序執行、每批上限 100、`route_len_per_pin` 最後的值）
  2. 比較表（12 個設計 × 5 個 router，`weak`）：對應論文 Table II（品質與 `rr_s`）、Table IV（launch 次數）、Table V（批次數、最大批次、GPU 記憶體峰值）；開發集另列 `z` 初始解與 `ss_pad1`、`ss_pad2`
  3. spec §9 的 8 項驗收條件，逐項寫「通過／未通過」與依據（數字或檔案路徑）
  4. 開發集的指標（spec §8 的每一列：數值、取得方式、限制；「部分」與「無」的指標照 spec 註明原因）
  5. 三張圖（每個開發集設計、`full` 與 `gamer` 各一組）
  6. dense sweep 相對參考 kernel 的倍數；未達 4× 時寫明 sweep 占比只能當上限
  7. 限制：score 不是官方 ISPD24 evaluator、不對論文絕對數字、保留集的 trace 未分析、M05/M13/M16/M17 不在本輪
- `report.py` 遇到缺檔要在對應章節寫「缺：<路徑>」，不可中斷，也不可留空白表格。

- [ ] **Step 1: 寫失敗的測試**

```python
def test_report_from_fixture(tmp_path):
    tag = make_fixture_runs(tmp_path, designs=["ispd18_test5"], routers=["gamer", "ss", "full"])   # 假的 comparison.csv 與 metrics.json
    md = report.build(tag_dir=tag)
    for h in ("## 1. 設定", "## 2. 比較表", "## 3. 驗收條件", "## 4. 開發集指標", "## 5. 圖", "## 6. dense sweep", "## 7. 限制"):
        assert h in md
    assert "ispd18_test5" in md and "缺：" in md               # fixture 故意少放 bench 檔
    assert "官方 ISPD24 evaluator" in md
```
- [ ] **Step 2: 跑測試確認失敗，實作 `report.py`，跑測試確認通過**
- [ ] **Step 3: 跑完整矩陣**（兩顆 GPU 都要空；`timed` 用 GPU 1，`trace` 用 GPU 0，分兩個指令同時跑）

```bash
R=gamer,ss,ss_sr,ss_anbe,full
PYTHONPATH=tools $SGR_PY -m sgr.run_matrix --designs full --init weak --routers $R --gpu 1 --tag final --snapshots-only
PYTHONPATH=tools $SGR_PY -m sgr.run_matrix --designs dev --init z --routers $R --gpu 1 --tag final --snapshots-only
PYTHONPATH=tools $SGR_PY -m sgr.run_matrix --designs full --init weak --routers $R --modes timed --repeats 5 --gpu 1 --tag final &
PYTHONPATH=tools $SGR_PY -m sgr.run_matrix --designs full --init weak --routers $R --modes trace --repeats 1 --gpu 0 --tag final &
wait
PYTHONPATH=tools $SGR_PY -m sgr.run_matrix --designs dev --init weak --routers ss_pad1,ss_pad2 --modes timed,trace --repeats 5 --gpu 1 --tag final
PYTHONPATH=tools $SGR_PY -m sgr.run_matrix --designs dev --init z --routers $R --modes timed,trace --repeats 5 --gpu 1 --tag final
```
Expected: 每個指令結尾的統計只有 `ok`。保留集只跑這一次；有失敗就修執行環境後用 `--force` 重跑該組合，不可改參數。預估總時間 10–20 小時（最慢的是 `weak` 初始解下的 GAMER）。

- [ ] **Step 4: 彙整、分析、驗證**

```bash
PYTHONPATH=tools $SGR_PY -m sgr.collect --tag final --out work/runs/final/comparison.csv
for d in ispd18_test5 ispd19_test9 ispd19_test9_metal5; do for i in weak z; do for r in gamer ss ss_sr ss_anbe full; do
  PYTHONPATH=tools $SGR_PY -m sgr.trace_check work/runs/final/$d/$i/$r/trace_0/steps.csv work/runs/final/$d/$i/$r/trace_0/batches.csv
  PYTHONPATH=tools $SGR_PY -m sgr.analyze --run work/runs/final/$d/$i/$r/trace_0 --plots
done; done; done
for d in ispd18_test5 ispd19_test9 ispd19_test9_metal5; do
  build/scalable-gr route --snapshot work/snap/$d.weak.snap --out work/runs/final/replay/$d --ripup edge --boundary anbe --dump-batch largest --gpu 1
  build/scalable-gr replay --dump work/runs/final/replay/$d/batch_*.dump --verify && build/scalable-gr replay --dump work/runs/final/replay/$d/batch_*.dump --check-cpu
  /usr/local/cuda/bin/ncu --set full -o work/runs/final/ncu/$d build/scalable-gr replay --dump work/runs/final/replay/$d/batch_*.dump --repeat 1 --gpu 1 || echo "ncu unavailable: $d"
done
```
Expected: `collect` exit 0（沒有 `!nondeterministic`）、`trace_check` 全過、兩種 replay 都 exit 0。`ncu` 的報告用來填 M07 的 L2 命中率與 DRAM 頻寬（只看 sweep kernel）；`ncu` 跑不起來或沒有這兩項就填 NA，並在報告寫明原因。

- [ ] **Step 5: 產生報告並逐項核對 spec §9**

Run: `PYTHONPATH=tools $SGR_PY -m sgr.report --tag final --out docs/report/2026-12-scalable-gr-report.md`
人工讀一遍第 3 章。任何一項「未通過」都要有具體解釋（例如 SS 的 launch 次數沒有明顯低於 GAMER 的原因），不可只列數字。把圖複製到 `docs/report/fig/`。

- [ ] **Step 6: Commit** — `git add -A && git commit -m "docs: experiment report for the 12-design comparison and dev-set metrics"`

---

## Spec 對照

| spec | task |
|---|---|
| §2 目標 1（四個階段） | 8、12（階段 2–4）、13（SR）、14（ANBE） |
| §2 目標 2（變體開關） | 12、13、14、18 |
| §2 目標 3（相同起點與評分）、§6.1 | 3、4、5、10（成本一致性） |
| §2 目標 4、§6.4（兩張 CSV） | 6、15、19 |
| §2 目標 5、§6.2（批次存檔與重播） | 16 |
| §2 目標 6（比較表） | 18、21 |
| §6.3 效能門檻 | 17 |
| §6.5 評分與正確性 | 3、7、12、16 |
| §7 實驗設定與保留集紀律 | 18、19（拒絕分析保留集）、20、21 |
| §9 驗收條件 1–8 | 18 Step 5；4；21；15 與 21 Step 4；16 與 21 Step 4；5；17；21 |
