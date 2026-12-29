所有比較用同一份初始解、同一支 evaluator 和一組事先凍結的參數；量測用的程式從凍結到跑完沒有改過。

**執行內容。** tag `final` 共 486 次執行，全部成功，沒有重跑：timed 405 次（每個組合 5 次），trace 81 次（每個組合 1 次）。timed 在 GPU 1、trace 在 GPU 0，兩邊同時進行，共用 CPU 與磁碟。

**版本**（`work/runs/final/provenance.txt`，寫報告前重算過 sha256，三個都相同）：

| 項目 | 值 |
|---|---|
| 量測時的 commit | `69d8386b70c427da92d758fcf338c0e2d5fc25af` |
| 參數凍結的 commit | `93c5eee4d2da3d730a2d48d5d7ce6c1b9ffa611d` |
| `build/scalable-gr` | `c183f2234f551e0709840885a194910a25ae699c12a436c851d56365aa59fd6b` |
| `xplace_patch/0001-sgr-measurement.patch` | `ca7442e62ae9ec6ca8c2006d1d612ea9361295ebd5b5f34239560c056251c284` |
| Xplace 量測版的 `gpugr` 函式庫 | `874c7cad42da545bc5472075109354e3876a0da6bfaa3e5c23c0788ba8f44949` |

396 份 scalable-gr 的 `cmd.txt` 都有 `--rounds 3`，都沒有 `--anbe-params`。下面「產生本報告時的 commit」包含產生這份報告所用的程式、文字與資料；報告檔本身在它的下一個 commit。它不是量測的版本。

**為什麼用 `weak` 初始解。** 原生的 `z` 只留下 0.2–3.3% 的 overflow net，maze 階段幾乎沒有工作。`blind` 在三個開發集設計上是 98.0%、83.1%、82.6%，都超過 20% 的門檻。overflow net 數是論文 Table I（36,812、336,227、341,262）的 1.03、2.13、2.09 倍，所以兩個 `ispd19` 設計的工作量約是論文的兩倍。只限制轉折位置的做法（`nearl`）太溫和，只有 1.7%、0.4%、4.3%（設計 spec §12），沒有採用。

**GAMER 的 route 緩衝區。** 凍結值 130 夠用，沒有設計需要調大；每個 pin 的 route 長度，90 次 GAMER 執行的最大值是 114（`ispd19_test8`），開發集是 109；`route_buf_overflow` 全部是 0。
