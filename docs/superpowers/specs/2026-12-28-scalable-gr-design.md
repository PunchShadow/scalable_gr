# scalable-gr 設計文件

日期：2026-12-28　狀態：已核准（2026-12-28）。同日依寫實作計畫時的發現修訂，見 §12。

## 1. 目的

`scalable-gr` 重現 Chiang 等人〈Scalable GPU-Friendly Parallelization for Sweep-Based Maze Routing〉（TCAD 2026，以下稱「論文」）的 maze routing 流程，作為 active-region 研究的量測基準，也就是 `Active-Region-Routing-Validation-Metrics.md`（以下稱「指標文件」）裡的 G0。

做完之後要能回答指標文件的第一個決策問題的前半：共享地圖的 GPU router 在低 α 時段花了多少時間。同一套量測也要套在 Xplace 裡的 GAMER 上，兩邊從完全相同的輸入出發。

重點是「機制正確、量得到、可重播」，不是追論文 Table II 的絕對數字。

參考檔案（都在 `/home/sylab/PunchShadow/global_routing/`）：

- `Scalable_GPU-Friendly_Parallelization_for_Sweep-Based_Maze_Routing.pdf`：論文，§III 是演算法，§IV 是實驗。
- `Active-Region-Routing-Validation-Metrics.md`：指標定義（V、A、L、X、D、M01–M18）與 CSV 欄位。
- `Xplace/cpp_to_py/gpugr/`：GGR，內含 GAMER（`gr/MazeRoute.cu`、`gr/GPURouter.cu`、`gr/RouteForce.cpp`）。
- `datasets/iccad2019/`：26 個設計的 LEF/DEF。
- `run_gamer_iccad2019.py`、`results_old/gamer_iccad2019/`：另一個 session 已經建好 Xplace 並跑原生 GAMER 的腳本與結果。可以參考、重用其 worker 寫法，但不要寫入那個結果資料夾。本專案的輸出放 `results/scalable-gr/`。

## 2. 目標、非目標、反目標

### 目標

1. 新目錄 `scalable-gr/`，獨立的 C++17/CUDA 專案，實作論文四個階段：edge-level selective rip-up（SR）、adaptive net-boundary expansion（ANBE）與 batch generation、`belong` map 前處理、3D sweep-sharing maze routing 與 backtrace。
2. 用開關組出論文的變體：SS（不含 SR、ANBE）、SS+SR、SS+ANBE、Full，以及固定 padding 的 SS。
3. GAMER 與 `scalable-gr` 共用同一份初始解、grid、capacity、成本模型與評分程式。
4. 兩個 router 都能輸出指標文件 §6 的兩張 CSV，並由分析腳本算出本輪範圍內的指標（見 §8）。
5. 能把指定批次的完整輸入存檔並重播，供固定任務的重複計時，也是之後 G1–G3 的起點。
6. 一份比較表：WL、via、overflow、score、R&R 時間、批次數、最大批次、GPU 記憶體峰值、kernel launch 次數。

### 非目標

- active tile 版本（G1–G3）與 TT Blackhole（T0、T1），以及只在 TT 上有意義的 M13 核心利用率、M16、M17。
- M05 的實際節省時間 ΔT（需要 active 版本才量得到）。
- 對上論文的絕對數字、使用 CUGR 2.0 或官方 ISPD24 evaluator。
- 改動 pattern routing 的品質、placement、detailed routing。

### 反目標（做到了也算失敗）

- 量測碼影響到正式計時。正式時間一律來自沒有逐步同步、沒有計數 kernel 的執行。
- 兩個 router 的起點或評分方式不同。
- A 由 D 或實際執行的 thread 數反推（指標文件 §1 明令禁止）。
- 動到原本的 `Xplace/` 工作目錄，讓既有的 GAMER 結果無法重現。

## 3. 現況與限制

- 硬體：2× RTX 4090（各 24 GB）、32 核、125 GB RAM。論文用 48 GB 的 A6000，所以記憶體與批次大小的數字不會相同。
- 軟體：conda env `xplace`（Python 3.10、torch 2.5.1+cu118）；系統有 CUDA 11.8、12.x、13.3 toolkit；`nsys`、`ncu` 可用。Xplace 已建好（`Xplace/build`、`Xplace/cpp_to_py/cpybin`），git 狀態乾淨，在 `main`。
- 計時的執行不可與其他工作共用同一顆 GPU。開工前先看 `nvidia-smi`，另一個 session 可能正在用 GPU 0。
- GGR 的資料慣例（`scalable-gr` 讀快照時要遵守）：
  - grid 存成 `LAYER × N × N`，`N = nMaxGrid`（`max(X,Y)` 進位到 32 的倍數）。
  - 每層依自己的走線方向轉置：`(layer & 1) ^ m1direction` 為 1 時 `idx = layer*N*N + x*N + y`，否則 `idx = layer*N*N + y*N + x`。`wires[idx]` 是 `idx` 到 `idx+1` 這條邊的需求。
  - `vias[idx]` 是下層格 `idx` 往上一層的 via；上層格的索引要把層內兩個座標對調。
  - 第 0 層（M1）不走線。
  - 每條 net 的 route 是 `(起點 idx, 長度)` 的 wire 段與 `(idx, -1)` 的 via。pin 是一組 access point 的 idx。
- GAMER 在 Xplace 的行為：
  - 粗網格（`csrnScale`，預設 8 或 7）上每條 net 一張 cost map，每個 attachment 做 5 輪 `MinAll`/`sweepLR`/`sweepUD`，再用 `routeFG` 在細網格上繞；每批上限 100 條 net；整條 net rip-up。
  - 編譯進去的路徑是 `use_tf = false`（`MazeRoute.cu:990`）。那裡的 `streams` 陣列沒有呼叫 `cudaStreamCreate`，所以全部 kernel 都送到預設 stream，同批的 net 實際上是一條接一條循序執行。
  - route 寫進固定大小的緩衝區（`MAX_ROUTE_LEN_PER_PIN = 130`），kernel 內沒有邊界檢查，只在 `setToNets` 事後報錯。
- 原生流程的 maze 工作量很小。GGR 的 Z-shape pattern routing 之後，`ispd18_test5` 只有 471 條 net 要重繞（論文 Table I：36,812），`ispd19_test8` 是 1,349（論文：198,848）。`PatternRoute.cu` 裡的 `cudaLshapePR` 只是空殼，不能直接用。
- GGR 會把不需要繞的 net 標成 `noroute`，ISPD18 的設計還會把很小的 net 一併標掉（`GRDatabase.cpp:905`）。`ispd18_test5` 的 72K 條 net 只有 38,612 條進 pattern routing，所以工作量的目標要以「GGR 實際繞的 net 數」為分母，不能直接對論文的絕對數字。
- 論文沒寫清楚的部分：ANBE 各項（`f_topo`、`g_cong`、`g_side`、`h_esc`、`O_s`、`ρ`）的算式、門檻 `θ_i`、sweep 輪數、R&R 次數、成本函式。§6.3 給預設，屬於本設計的決定。

## 4. 做法比較

| | 做法 | 優點 | 缺點 |
|---|---|---|---|
| A（採用） | 獨立的 `scalable-gr/`，讀 Xplace 在 pattern routing 後匯出的快照；GAMER 從同一份狀態接著跑；共用評分程式 | 輸入完全相同；不依賴 torch；快照與批次存檔就是「固定任務重播」需要的東西 | 要在 Xplace 加匯出與量測碼；成本函式要在 `scalable-gr` 重寫一份並驗證一致 |
| B | 在 Xplace 的 build 裡加第二個 maze 引擎，直接用 `GRDatabase` | 程式最少，成本 kernel 可直接重用 | 綁死 GGR 的固定大小陣列與 torch；難以離線重播單一批次；之後移植困難 |
| C | 照論文的實驗流程：CUGR 2.0 的 L-shape 初始解加 ISPD24 evaluator | 數字最接近 Table II | Xplace 的 GAMER 吃不了 CUGR2 的初始解，兩邊起點不同；工作量最大 |

使用者把「怎麼做」交給實作方，採用 A。理由是這個專案的用途是量測，輸入一致與可重播比程式量少重要。

## 5. 架構

```
datasets/iccad2019/<design>.input.{lef,def}
        │  Xplace parser + GGR pattern routing（init = weak 或 z）
        ▼
   快照 <design>.<init>.snap          ← 由 Xplace 量測版匯出
     ├──► Xplace GAMER（rrrIters ≥ 1）──► 解答檔 + trace
     └──► scalable-gr（SS / SS+SR / SS+ANBE / Full）──► 解答檔 + trace
                                   │
                  evaluator（單一實作）＋ 分析腳本
                                   ▼
                    比較表、指標 CSV、圖
```

目錄配置（細節可調）：

```
scalable-gr/
  src/            router（C++/CUDA）
  tools/          Python：執行矩陣、evaluator、分析、畫圖
  xplace_patch/   Xplace 的 patch 與建立量測版工作目錄的腳本
  tests/
  docs/
  work/           快照、解答、trace（不進版控；檔案大時可 symlink 到 /disk_249a）
```

## 6. 元件

### 6.1 Xplace 量測版

放在 Xplace 的 git worktree 或複本，另外建置，原本的 `Xplace/` 不動。修改以 patch 形式存在 `scalable-gr/xplace_patch/`。新增的東西全部由參數或編譯旗標控制，預設關閉時行為與原版一致。

1. **初始解開關 `init`**
   - `z`：原生 Z-shape pattern routing。
   - `weak`：刻意弱化的初始解，讓 R&R 工作量接近論文 Table I 的量級。首選做法是「iter 0 不計 wire 壅塞成本」（`setUnitVioCost` 的折扣設 0，模式名 `blind`）。另一個做法是限制 `cudaPatternRouteParallel` 的轉折位置（`nearl`：只取離角落 1 格的候選），實測太溫和，達不到門檻。兩者可以單用或合用，也可以用其他只改 pattern routing 的手段；報告裡寫明用了什麼。
   - `weak` 不可以改 capacity、grid 或 netlist。
   - 通過門檻：三個開發集設計上，pattern routing 後的 overflow net 數都至少是 GGR 實際繞線 net 數的 20%（論文 Table I 的比例是 11–56%）。達不到就停下來回報，不要開跑完整集。
2. **快照匯出**：iter 0 結束後寫出 §6.2 的快照。
3. **解答匯出**：最後一輪結束後寫出每條 net 的 wire 與 via。
4. **量測**（編譯旗標）：kernel launch 計數、階段計時（rip-up、batch generation、成本計算、maze）、逐步 trace（見 §6.4）。
5. **GAMER 照出廠狀態量測**：不開 `use_tf`、不補 stream、不改 100 條的批次上限、不改演算法。報告裡要把「同批 net 循序執行」寫成已知限制。唯一允許的調整是緩衝區大小：量測版要偵測 route 緩衝區溢位，若 `weak` 工作量下發生，就調大 `MAX_ROUTE_LEN_PER_PIN` 並在報告註明新值。

### 6.2 檔案格式

三種檔案都要有版本號與設計名稱，二進位排列由實作者決定，Python 與 C++ 都要能讀。

- **快照**：`LAYER`、`X`、`Y`、`N`、`m1direction`、`csrnScale`；`capacity`、`wireDist`、`fixedLength`、`fixedUsage` 四個 float 陣列；成本參數（`unitViaCost`、每層 `unitShortVioCost`，以及 `RouteForce::run_ggr` 的逐輪排程公式所需常數）；每條 net 的 id、`noroute`、bounding box、pins（每個 pin 一組 access point）、初始 route；pattern routing 後的 overflow net 清單。
- **解答檔**：每條 net 的 wire 段與 via，編碼同快照。
- **批次存檔**：某一批的完整輸入，含成本陣列、`belong` map、每條 net 的擴張邊界、pins 與 access points、已繞集合、net 順序、sweep 輪數設定。`scalable-gr replay` 能讀它並重跑同一批指定次數。

### 6.3 scalable-gr router

沿用 GGR 的成本模型，算式與 `calculateWireCost`、`calculateViaCost`、`InCellUsage.cuh` 相同，逐輪排程與 `run_ggr` 相同。成本在每批開始時算一次，批內不變（論文 §III-B(c)），一個批次對應一個 cost version。

**階段 1：rip-up（CPU，循序）**

- `--ripup net`：凡經過 overflow 邊或 via 的 net 整條拆掉，overflow 定義同 GGR 的 `markOverflowWires`/`markOverflowVias`。這是 SS 的設定。
- `--ripup edge`：論文 §III-A。分數 `S(e) = R(e)·F(e)·P(e)`，`u_t = 0.3`，`(w_τ, w_∥, w_⊥) = (0.3, 0.4, 0.3)`，`τ(e)` 為 0.2/0.5/1.0，`Δ(e) = 2`，`P(e) = exp(-Δ(e) / (0.1·HPWL))`。分數高的先處理，從選中的邊遞迴拆到 Steiner point，直到殘餘使用率降到 `u_t` 或沒有正分候選。拆完後每個連通塊變成一個 pin，塊內所有 GCell 都是 access point。
- `--ripup edge-all`：不做選擇的 edge-level rip-up，用來把「拆的範圍」與「選擇」分開量（§12，2026-12-30）。候選 net 在這一輪開始時 overflow 的邊全部拆掉，連同它的分支，遞迴規則與 `edge` 相同；不算分數、沒有目標使用率、不提早停。overflow 以這一輪開始時的需求為準，結果與 net 的處理順序無關。
- `--eligible any|wire`：哪一種 overflow 讓一條 net 成為候選。`any` 是 wire 或 via（`net` 的預設，也就是 SS 的設定），`wire` 只看 wire（`edge` 與 `edge-all` 的預設）。`edge` 只接受 `wire`，因為論文的分數只定義在 wire 邊上。沒接通的 net 在兩種設定下都是候選。
- `--sr-order lazy|exact|rescan`：`edge` 怎麼找下一條要拆的邊。`lazy`（預設）是依開始時的分數排的佇列，輪到某條邊時才重算它的分數，變低就放回去；分數變高的邊要等輪到它才會被看見，所以拆掉的不一定是當下分數最高的邊，是一個近似。`exact` 每次都拆當下分數最高的邊，每拆一次就重算分數會受影響的候選；`rescan` 每次重算全部候選，只當 `exact` 的對照。
- 拆線階段另外回報三個數：候選 net（`nets_candidate`）、至少被拆掉一段的 net（`nets_changed`）、拆完後需要重新連接的 net（`nets_rerouted`），以及後者的 terminal 數。
- 拆線後與每批繞完後各做一次 BFS 連通檢查，沒接上的 net 送回重繞。

**階段 2：邊界與批次（CPU）**

- `--boundary pad=k`：四邊各加 k 個 GCell，SS 用 `k = 0`。
- `--boundary anbe`：論文 §III-B(a)。先用方向性 RUDY 估拆線後的需求 `d_exp`，再算每條 net 每一邊的嚴重度 `σ(n,s)`，轉成 `δ_s(n) = |{i : σ(n,s) > θ_i}|·κ`，`κ = 8` 個 GCell，`ρ* = 3`。論文沒給的部分用下列預設，全部做成可調參數：
  - `f_topo`：直線兩 pin 為 0.2，非直線兩 pin 為 0.5，多 pin 為 1.0。
  - `g_cong`：bounding box 內 `d_exp / capacity` 的第 90 百分位。`g_side`：該邊外側 2 個 GCell 寬的帶狀區域的同一統計。
  - `h_esc`：未使用的垂直方向層中，最空那層的剩餘比例，再乘上可用層數的比例。
  - `O_s`：net 原有 wire 所在邊的 overflow，依相對 net 中心的方向分到四邊後正規化。
  - `ρ(n)`：net 所在邊拆線前後 overflow 的比值。
  - `θ_i`：全設計 `σ` 分布的 P90、P95、P99，對應 1κ、2κ、3κ。
  - 調參目標是論文 Fig. 9 的行為：相對於 padding 0，批次數約 1.07 倍、最大批次幾乎不變。
- 批次生成：依擴張後面積由大到小排序，逐條放入第一個不重疊的批次；同批邊界嚴格不重疊。批次大小只受 GPU 記憶體限制，不設 100 的上限。

**階段 3：`belong` map**

每批建立一張 owner 表：格子落在某條 net 的擴張邊界內就是那條 net 在批內的編號，否則 −1。邊界是 2D 矩形，表可以只存 `X × Y`。

**階段 4：sweep-sharing maze（GPU，細網格）**

- 全設計只有一張 `dist` 與一張 `prev`（`LAYER × X × Y`），直接在細網格上 sweep，不做粗化。
- 每個 attachment step：
  1. 初始化：未完成 net 的已繞集合設 0，其餘設無限大。
  2. 做 R 輪 propagation（預設 R = 5，可調）。每輪依序對水平層做左右兩向 sweep、對垂直層做上下兩向 sweep、再做層間 via 鬆弛。每次 launch 涵蓋整張 layout 與批內所有 net。一輪讓路徑多一段直線，所以 R 輪找得到的路徑最多 R 段；`--rounds converge` 改成做到沒有任何 `dist` 再變小為止（上限 64 輪），這時路徑就是邊界內成本最低的路徑。
  3. 傳遞只在同一列或行中 owner 相同且非負的連續段內發生（論文 Fig. 6）。owner 為 −1 的格子不被更新，也不當來源。
  4. 每條未完成的 net 在尚未連上的 pins 的 access points 中取 `dist` 最小者當目標，沿 `prev` 回溯到已繞集合，commit 路徑並更新需求。
  5. 所有 pin 都接上的 net 標為完成，之後不再參與，它的區域從下一步起不算在 A 裡。
- 批內所有 net 都完成才換下一批。
- 目標不可達時：該 net 本批放棄，四邊各加 κ 後排入後面的批次；重試三次仍失敗就用整張 layout 單獨成批。任何 net 最後都必須連通。
- R&R 輪數 `--rrr-iters`，預設 1，與 GAMER 的執行設定相同。
- 效能門檻：指標文件把 G0 定義為「最佳合法 dense scan」，kernel 太慢會高估 active-region 能省的時間。所以計畫裡要有一段最佳化與基準測試：
  - 寫一個參考 kernel，對同樣的陣列（`dist`、成本 prefix、`belong`）各讀一次、`dist` 寫一次，代表記憶體頻寬的下限。
  - 開發集上，一次全圖 sweep 的時間以參考 kernel 的 4 倍以內為目標。
  - 報告列出實測倍數與每秒處理的格數。達不到目標時，sweep 占比只能當上限解讀，並在報告寫明。

**執行模式**

- `timed`：只有階段層級的 wall time、launch 計數與記憶體峰值，沒有逐步同步。正式時間由此產生。
- `trace`：逐步紀錄，見 §6.4。
- `dump-batch` 與 `replay`：見 §6.2。

### 6.4 量測與 trace

輸出指標文件 §6 的兩張 CSV，欄位名稱照抄；另存每條 net 一列的表（擴張邊界、pin 數、attachment 次數、完成時的 step）。量不到的欄位填 NA。

`scalable-gr` 逐步紀錄的定義：

| 欄位 | 定義 |
|---|---|
| V | 這次 sweep 的 dense 範圍：適用層數 × X × Y。via 以候選目的格計，另記檢查的 via 邊數 |
| A | 當步未完成 net 的擴張邊界聯集 × 適用層數。由 CPU 依邊界清單與未完成集合算出，不看 kernel 做了什麼 |
| L | dense 版本等於 V。各 tile 尺寸 B 的 L 由分析腳本從邊界清單離線算，另存一張表 |
| X | dense 版本等於 V |
| D | 這次 sweep 後距離嚴格下降的格數。同距離換 parent 的次數另記一欄 |
| step_us | trace 模式下每步同步後的時間。只用來算時間占比，不當正式時間 |

每列必須滿足 `0 ≤ D ≤ A ≤ L ≤ V`。

GAMER 的對應方式：

- 每條 net 有自己的地圖，所以紀錄多一層 net；`axis` 除了 H、V、via，再加一類表示細網格的 `routeFG`。
- V 是該 net 一次 sweep 涵蓋的粗網格格數（整張粗網格）。
- GAMER 的粗網格 sweep 沒有搜尋範圍限制，照指標文件的定義 A 等於 V。為了看出「整張圖裡有多少是離 net 很遠的」，另加一欄 `A_bbox`，是該 net bounding box 內的格數，並把 D 分成框內與框外。
- 出廠狀態下同批的 net 本來就循序執行（見 §3），所以 trace 模式只要在每步後同步就能取得各步時間，不必另外改成循序。整批時間仍以 `timed` 模式為準。

kernel launch 次數與時間：程式內計數為主；另用 `nsys` 對開發集各跑一次，核對 `cudaLaunchKernel` 的次數與累計時間。

### 6.5 評分與正確性

evaluator 是單一 Python 程式，輸入快照與解答檔，兩個 router 都用它：

- WL、via 數、overflow（依 GGR 的需求定義算每條邊超出 capacity 的量，加總）、overflow 邊數、overflow net 數。
- score = WL 項 + via 項 + overflow 項，權重沿用 GGR 的單位成本，可由設定改。計畫定為 `0.5·gr_wl + 4·vias + 500·est_shorts`（ICCAD19 的權重，也就是 GGR 的 raw 單位成本），`gr_wl` 與 `est_shorts` 照 Xplace 自己的算法。報告需註明這不是官方 ISPD24 evaluator，只用於相對比較。
- 自我驗證：對 GAMER 的解答，WL、via、overflow net 數要與 Xplace 自己回報的數字一致。

正確性檢查：

- 每條 net 的所有 pin 連通；由解答重算的需求與 router 內部的需求陣列一致。
- owner 隔離：CPU 參考實作對抽樣批次中的每條 net 在自己的視窗內跑同樣的 sweep 排程，`dist` 必須與共享地圖中該 net 區域逐格相同；owner 為 −1 的格子從未被寫入；`prev` 不跨 owner。
- 同樣輸入跑兩次，解答相同。

### 6.6 執行與分析

- 一支 Python 執行腳本跑「設計 × 初始解 × router 變體 × 模式」的矩陣，每個組合一個子行程、一個結果資料夾，失敗不影響其他組合。
- 分析腳本產出 §8 的指標與指標文件 §6 列的圖中本輪做得到的三張：α(t) 與未完成 net 數、每步時間的對齊曲線；α × γ 的 G0 耗時占比熱圖；各 tile 尺寸的 L/V 與 βw。
- 最後產出一份報告：比較表（對應論文 Table II、IV、V 的欄位）加上各指標的結果與限制。

## 7. 實驗設定

- 冒煙測試：`ispd18_test1` 與 `ispd19_test3`。`ispd18_test1` 在原生 Z-shape 下沒有任何 overflow net，只能驗證流程；`ispd19_test3`（130×130，pattern routing 後有 149 條 overflow net）用來實際跑 maze。兩者都不在論文的 12 個設計內。
- 開發集：`ispd18_test5`、`ispd19_test9`、`ispd19_test9_metal5`（論文 Table I 的 Case 0、5、11）。
- 完整集：論文 Table I 的 12 個設計。
- 初始解：`weak` 為主，`z` 為對照。
- Router：GAMER、SS（padding 0）、SS+SR、SS+ANBE、Full；SS 的 padding 1、2 只在開發集跑。
- 每個組合 `timed` 跑 5 次並回報離散程度，`trace` 跑 1 次。
- 保留集紀律（依指標文件 §4）：開發集以外的 9 個設計是保留集。
  - ANBE 的參數、sweep 輪數、`weak` 的做法只在開發集上調，調完凍結，再對保留集各跑一次。
  - 保留集只產出比較表（品質、時間、launch 次數、記憶體、批次）。它們的 trace 照樣存檔，但本輪不分析。
  - 與 tile 尺寸有關的指標（M02、M03、M14）和 α、F(τ) 的分析只做開發集，避免之後替 G1–G3 選 tile 尺寸時已經看過保留集。

## 8. 本輪涵蓋的指標

| 指標 | 本輪 | 取得方式 |
|---|---|---|
| M01 α(t) | 有 | 逐步的 A/V |
| M02 γ(t,B)、M03 | 有 | 由邊界清單離線算 B = 16/32/64/128/256 |
| M04 F(τ) | 有 | trace 的逐步時間，τ = 1/5/10/25/50% |
| M05 ΔT | 無 | 需要 active 版本；本輪只交付批次存檔與重播 |
| M06 f | 有 | 階段計時：sweep、整個 maze、完整流程 |
| M07 記憶體流量 | 部分 | 配置峰值；讀寫量用各 kernel 存取的陣列大小估算；L2 命中率與頻寬只對重播批次用 `ncu` 取樣，取不到填 NA |
| M08 排程成本 | 部分 | rip-up、ANBE、批次生成、`belong` 建表的時間；active 清單相關填 NA |
| M09 品質與正確性 | 有 | §6.5 |
| M10 δ | 有 | D/A |
| M11 連續段 | 有 | 由 `belong` map 統計各方向的段數與長度分布 |
| M12 批次拖尾 | 有 | 每步未完成 net 數、每條 net 的 attachment 次數、最後 10% net 的時間占比 |
| M13 | 只記 J | 每步可獨立派發的任務數 |
| M14 β、βw | 有 | 離線，依 tile 尺寸 |
| M15 資料重用 | 部分 | 每個 cost version 的輪數、prefix 重建時間、相鄰批次間成本改變的邊比例 |
| M16、M17 | 無 | TT 專用 |
| M18 吞吐量 | 有 | attachments/s、nets/s、批次延遲 P50/P95 |

## 9. 驗收條件

1. `ispd18_test1` 與 `ispd19_test3` 上所有變體跑完，§6.5 的檢查全過。
2. evaluator 對 GAMER 解答算出的 WL、via、overflow net 數與 Xplace 回報一致。
3. 開發集、`weak` 初始解下，論文的定性結論成立，或有具體解釋為何不成立：
   - SS 的 kernel launch 次數與 GPU 記憶體峰值明顯低於 GAMER。
   - Full 重繞的 net 數少於 SS。
   - ANBE 的批次數接近 padding 0，明顯少於固定 padding 2。
   - SS 與 Full 的 score 與 GAMER 相比沒有無法解釋的惡化。
4. trace 的每一列都滿足 `0 ≤ D ≤ A ≤ L ≤ V`，欄位符合指標文件 §6。
5. 批次存檔重播的結果與原執行逐格相同。
6. `weak` 初始解在三個開發集設計上都達到 §6.1 的 20% 門檻。
7. 報告列出 dense sweep 相對參考 kernel 的實測倍數（§6.3 的效能門檻）。
8. 12 個設計的比較表，加上開發集的 §8 指標結果，寫成報告。保留集的處理符合 §7。

## 10. 本設計自行做的決定

使用者只指定了目的與名稱，下列都是設計方的決定，請檢查：

1. 採用做法 A；語言為 C++17/CUDA 加 Python 工具；Xplace 的修改放在另一個工作目錄。
2. 主要實驗用弱化的初始解，原生 Z-shape 當對照。
3. `scalable-gr` 直接在細網格上 sweep，不沿用 GAMER 的粗細兩層。依據是論文 §III-C、D 的描述與 Table V 的記憶體用量。
4. 成本模型與排程沿用 GGR，不用 CUGR2 的。
5. score 用 GGR 的單位成本自行定義，不是官方 ISPD24 evaluator。
6. GAMER 的 A 照定義等於 V，另加 `A_bbox` 與框內外的 D。
7. 本輪不做 G1–G3、TT、M05；但交付批次存檔與重播。
8. R&R 預設 1 輪；sweep 預設 5 輪；ANBE 的未定義項用 §6.3 的預設。
9. 完整集是論文的 12 個設計，不跑全部 26 個，也不另外跑 `ispd2018`、`ispd2019` 資料夾（與 `iccad2019` 是同一批設計）。
10. GAMER 照出廠狀態量測：同批 net 循序執行、每批上限 100 條，只允許調大 route 緩衝區。
11. `weak` 初始解的通過門檻是 overflow net 數達到 GGR 實際繞線 net 數的 20%。
12. dense sweep 的效能目標是參考 kernel 的 4 倍以內。
13. 開發集以外的 9 個設計當保留集，本輪只進比較表，不分析它們的 trace。

## 11. 留給實作者決定

- sweep kernel 的寫法（分段 prefix scan 的演算法、thread 配置、是否合併 launch）、backtrace 在 GPU 或 CPU。
- 檔案的二進位排列、快照是否轉成自己的座標順序。
- route tree 的 CPU 資料結構、RUDY 與百分位的實作。
- 測試的組織方式、CMake 細節、結果資料夾命名。
- Xplace 量測版用 git worktree 還是複本，以及 `weak` 初始解用哪一種做法。

## 12. 修訂紀錄

2026-12-28，寫實作計畫（`docs/superpowers/plans/2026-12-28-scalable-gr.md`）時的發現：

- 冒煙測試加上 `ispd19_test3`（§7、§9）。`ispd18_test1` 原生初始解的 overflow net 數是 0，maze 階段不會執行。
- `weak` 的首選做法改成「iter 0 不計 wire 壅塞成本」（§6.1）。當時的理由是「純 L-shape 在 `cudaPatternRouteParallel` 裡表達不出來」，這個說法不對（中段長度為 0 就是 L-shape），見下一則。
- score 的算式定案（§6.5）。
- 專案目錄已整理過：原生 GAMER 的結果在 `results_old/gamer_iccad2019/`，`results/` 指向 `/disk_249a/PunchShadow/gr/results/`（§1）。

2026-12-28，Task 5 的量測結果（`work/weak_gate.json`）：

- `weak` 定為 `blind`。pattern routing 後的 overflow net 數占 GGR 實際繞線 net 數的比例，依 `ispd18_test5`、`ispd19_test9`、`ispd19_test9_metal5` 的順序：原生 `z` 是 1.2%、0.2%、3.3%；`blind` 是 98.0%、83.1%、82.6%；只限制轉折位置的 `nearl` 是 1.7%、0.4%、4.3%。
- `blind` 的 overflow net 數是 37,826、716,872、712,669，分別是論文 Table I（36,812、336,227、341,262）的 1.03、2.13、2.09 倍，量級相符。比例高是因為 GGR 先排除了 `noroute` 的 net，分母比論文小。沒有另外加中間強度的模式。
- 限制轉折位置的做法（含純 L-shape）不採用，原因是太溫和，不是表達不出來。

2026-12-28，Task 12／12b 的量測結果（`work/runs/task12/`、`work/runs/diag/`；`weak` 初始解、一輪 R&R、SS = net-level rip-up + `pad=0`）：

- 批次的執行順序改為**正向**（依建立順序，大的 net 先繞），批次不設上限。這是論文 §III-B 的字面讀法（依面積由大到小排序，B1、B2……）。計畫原本寫「反向，與 GGR 相同」，前提不成立：GGR 每批上限 100，反向才幾乎等於小 net 先繞。`--batch-order reverse` 與 `--batch-cap K` 保留為開關。
- overflow net 數（GAMER／SS 反向／SS 正向／SS 反向且每批上限 100）：`ispd19_test9` 15,589／44,160／19,427／6,417；`ispd18_test5` 2,049／514／645／406；`ispd19_test9_metal5` 的 SS 反向 44,201、正向 26,743。`ispd19_test9` 上 `pad=2`（反向）是 17,864。
- score 在 `ispd19_test9` 上 SS 的每一種設定都低於 GAMER（167.7M–169.6M 對 171.5M）：線長多約 7%，via 少約 60%。
- 時間（`rr_s`）：`ispd19_test9` SS 353 s、GAMER 646 s；`ispd18_test5` SS 21.8 s、GAMER 23.2 s。kernel launch 106 萬對 5,160 萬，GPU 記憶體峰值 0.93 GB 對 19.7 GB。加速比遠小於論文（3.3 倍與 10.8 倍），原因是原版 GAMER 在 RTX 4090 上每條 net 的時間約為論文 GAMER* 的 1/3 到 1/4；SS 每條 net 的時間與論文相近。
- GAMER 從 `weak` 初始解會留下未連通的 net（`ispd19_test9` 227 條、`ispd18_test5` 5 條）。比較表加一欄 `disconnected`。
- `pad=2` 的批次數是 `pad=0` 的 1.08 倍（論文 Fig. 9 是 2.10 倍）。

2026-12-28，Task 13／14 的量測結果與三項裁定（`work/runs/task13/`、`work/runs/task14/`、`work/runs/diag/`）：

- **批次執行順序定為反向**（上一則的「正向」撤回）。完整方法（SR + ANBE）在三個開發集設計上，overflow net 數正向／反向是 `ispd18_test5` 378／278、`ispd19_test9` 12,103／19,636、`ispd19_test9_metal5` 18,259／20,989；score 三個設計都是反向較好（16.149M／15.907M、167.589M／167.071M、161.397M／161.165M）。ANBE 相對於不用 ANBE 的 overflow net 數：反向是 0.76–0.82 倍（三個設計），正向是 0.92、1.21、1.08 倍。固定 `pad=2` 也是反向才降低 overflow（`ispd19_test9`：反向 44,160 → 17,864，正向 19,427 → 45,423）。論文的定性結論只在反向下重現，反向也是 GGR 迴圈的方向。overflow net 的條數對順序很敏感：留下的 overflow 幾乎都是「剛好滿載的邊再加一個 via 的 0.06 track」，取決於小 net 多晚才繞。
- **SR 動到的 net 一併移除 pin 內 via**（兩端都是同一個 pin 的接入點的 via）。它們對連通沒有作用，整條重繞時自然消失；不移除的話 `ispd19_test9` 會留下 573 萬個。evaluator 另外輸出 `vias_in_pin` 與 `score_excl_pin`。主要指標維持 §6.5 的 `score`，兩者並列。
- **ANBE 的壅塞紓解項 ρ 改為逐條 net 計算**：`ρ(n) = before(n) / self(n)`，`self(n)` 是「只移除這條 net 自己的線與 via 之後，它原本經過的邊剩下的 overflow」；`self = 0` 時該 net 不擴張，沒有線 overflow 的 net 也不擴張。原本用「所有 net 拆完之後的 overflow」，在真實設計上幾乎都是 0，使排序失效。依據是論文 §III-B「拆掉這條 net 本身就已釋放足夠資源時，抑制不必要的擴張」；論文沒有給公式。
- SR 相對於整條拆線（反向、`pad=0`）：`ispd19_test9` 的 `rr_s` 353 → 307 s，overflow net 44,160 → 24,779；重繞的 net 是 overflow net 的 0.92（論文 0.58），拆線階段占 `rr_s` 的 17%（論文 11.3%）。


2026-12-30，對照論文的 review（PR #1，`docs/review/paper-alignment.md`）之後的修改與量測（`work/runs/review1/`：開發集、`weak`、timed 各一次，凍結參數不變）：

- Review 的四項發現在程式裡都成立，數字也都重現。修改全部是新增的開關（§6.3），預設行為不變：`ss`、`ss_sr`、`ss_anbe`、`full` 在三個開發集設計上重跑，解答檔與 `final` 逐位元相同。以下三個數一組的，順序都是 `ispd18_test5`、`ispd19_test9`、`ispd19_test9_metal5`。
- **`ss` 與 `ss_sr` 之間差了三件事，不是一件。** 現在各有一個變體，可以一次只變一件：候選資格（`ss` → `ss_wire`）、拆的範圍（`ss_wire` → `ss_edge`）、選擇（`ss_edge` → `ss_sr`）。

  | 步驟 | 重繞的 net | terminal | attachment | `rr_s` | score |
  |---|---|---|---|---|---|
  | 資格：不含只有 via overflow 的 net | 0.969、0.940、0.941 | 0.989、0.974、0.975 | 0.992、0.983、0.983 | 0.999、0.997、1.001 | 1.0014、1.0043、1.0050 |
  | 範圍：拆分支而不是整條 | 1、1、1 | 0.808、0.785、0.783 | 0.773、0.732、0.729 | 0.795、0.775、0.851 | 0.9943、0.9824、0.9809 |
  | 選擇：SR 的分數與目標使用率 | 0.995、0.977、0.978 | 0.991、0.976、0.976 | 0.990、0.975、0.975 | 1.183、1.242、1.324 | 0.9992、1.0006、1.0006 |

  - `final` 裡 `ss_sr` 比 `ss` 省下的 attachment 與 score 的改善，幾乎都來自「只拆分支、保留其餘線段」，這與論文 §IV-A 對 SS 的說明一致。
  - 選擇本身只再少繞 0.5%、2.3%、2.2% 的 net，maze 時間少 2%–4%；拆線時間卻從 0.7、9.0、8.5 s 變成 3.1、57.8、35.6 s（CPU 循序），所以 `rr_s` 反而多 18%–32%。score 幾乎不變，overflow net 數是 0.856、0.829、0.839 倍。
  - 加上 ANBE 也一樣：`full` 相對於 `ss_edge_anbe`，重繞的 net 0.995、0.977、0.978，`rr_s` 1.21、1.21、1.28，score 0.9993、1.0005、1.0009。
  - 所以論文的 0.58（重繞 net 數）與 0.86（時間）在對齊基準之後離得更遠，不是更近。`final` 的 0.896 之中，大部分是候選資格的差別。
  - 選擇省下多少 net，主要由目標使用率 `u_t` 決定。`u_t = 0.3`（論文的值）時，一條 overflow 的邊要等需求降到容量的三成才不再是候選，候選 net 有 99.5%、97.7%、97.8% 會被拆到。只跑拆線階段、其餘不變：`u_t = 0.9` 時是 77.1%、30.6%、30.7%，`u_t = 1.0` 時是 69.1%、18.4%、18.4%。論文的 0.58 落在這個範圍裡，論文裡 `u_t` 的用法可能與這裡的讀法不同；這一點沒有再查，`u_t` 也沒有改。
  - 只有 via overflow 的 net 若用 edge-level 處理（`ss_edge_any`），1,169、43,318、41,894 條裡只有 44、1、0 條需要重繞。它們 overflow 的 via 是 pin 內接入點之間的堆疊，拆掉之後 net 仍然連通。
- **SR 的佇列是近似，維持為預設。** `ispd18_test5.z` 上 `lazy` 拆 72,831 條 wire 邊、11,239 個 via；`exact` 與 `rescan` 都是 72,938、11,243，與 review 的窮舉結果相同，任務數都是 389。`weak` 上 `exact` 拆的 wire 邊是 `lazy` 的 1.00001、1.00013、0.999998 倍，重繞的 net 差 0、2、2 條；整輪跑完，score 是 1.0001、1.0002、1.0001 倍，overflow net 數 0.994、0.987、1.0003 倍。`exact` 的拆線時間是 `lazy` 的 11、6.7、6.9 倍（34、388、245 s）。
- **固定輪數找不到所有最低成本路徑，但收斂沒有換到更好的結果，凍結值維持 3。**
  - `scalable-gr path-check` 在 CPU 上重繞存檔的批次，逐條與邊界內的 Dijkstra 最低成本比。三個最大批次共 12,327 條路徑，高於最低成本的條數：3 輪 7 條（與 review 相同），4 輪 1 條，5 輪 0 條。做到收斂最多需要 6、6、15 輪。
  - 整輪 R&R（`ss`）：`rr_s` 在 4 輪、5 輪、收斂時是 3 輪的 1.22–1.25、1.45–1.49、1.75–2.06 倍。score：`ispd18_test5` 與 `ispd19_test9` 的變化在 ±0.01% 以內，5 輪的繞線結果就與收斂完全相同；`ispd19_test9_metal5` 是 +0.18%、+0.30%、+0.39%（變差）。`full` 的趨勢相同（收斂時 `rr_s` 1.54–1.66 倍，`ispd19_test9_metal5` 的 score +0.42%）。
  - 內部成本最低的路徑在 `ispd19_test9_metal5` 上換來較差的 score，原因沒有查。
- 報告（`docs/report/`）沒有重新產生，它描述的仍是 `final`；上面的數字只記在這裡。保留集沒有重跑。
