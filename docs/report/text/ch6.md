dense sweep 夠快，可以當公平的比較基準，但這個結論不包括 via 步驟：在 `ispd19_test9` 上，一次 via 步驟（0.738 ms）比 H 與 V 兩個 sweep 加起來（0.593 ms）還久，而它沒有參考 kernel。

下表量的是 SS 的最大批次。同一份記錄裡，`full` 的最大批次在 `ispd18_test5` 與 `ispd19_test9` 上是 2.59 倍與 2.07 倍，也在目標之內。倍數會隨批次與起始狀態改變；試過最慢的起始狀態、並改用不寫入的參考 kernel 時，最高是 2.92 倍（`docs/bench/sweep-vs-ref.md`）。
