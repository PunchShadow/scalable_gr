"""The experiment report, in Traditional Chinese, from the files of one tag.

python -m sgr.report --tag TAG --out docs/report/2026-12-scalable-gr-report.md

Next to the report go fig/<design>.<router>.<name>.png and data/comparison.csv, copied from the
runs. Hand-written text comes from docs/report/text/summary.md (before chapter 1) and ch1.md to
ch7.md (under the chapter headings); the verdicts of chapter 3 come from
docs/report/data/acceptance.json. An input that does not exist is named in the report as
「缺：<path>」 and does not stop it; only a text file may be absent without a word.
"""
import argparse
import pathlib
import re
import shutil
import subprocess
import sys

from sgr import report_metrics as metrics
from sgr import report_tables as t
from sgr import run_matrix
from sgr.report_tables import blocks, bullets, missing, share, table
from sgr.run_matrix import DEV, HOLDOUT, ROUTERS
from sgr.xplace_worker import SGR

REPORT = SGR / "docs" / "report"
CHAPTERS = ["設定", "比較表", "驗收條件", "開發集指標", "圖", "dense sweep", "限制"]
FIGURES = ["alignment.png", "alpha_gamma_B64.png", "tile_sizes.png"]
SWEEP_TARGET = 4.0

WEAK_MODES = {
    "z": "一般的初始解（原生的 Z-shape pattern routing）。",
    "blind": "iteration 0 的 pattern routing 不計 wire 的壅塞成本。",
    "nearl_blind": "轉折位置只取接近 L-shape 的候選，再加上 `blind`。",
}

# design spec, section 9
ACCEPTANCE = [
    "`ispd18_test1` 與 `ispd19_test3` 上所有變體跑完，spec §6.5 的檢查全過",
    "evaluator 對 GAMER 解答算出的 WL、via、overflow net 數與 Xplace 回報一致",
    "開發集、`weak` 初始解下，論文的定性結論成立，或有具體解釋為何不成立",
    "trace 的每一列都滿足 `0 ≤ D ≤ A ≤ L ≤ V`，欄位符合指標文件 §6",
    "批次存檔重播的結果與原執行逐格相同",
    "`weak` 初始解在三個開發集設計上都達到 20% 門檻",
    "報告列出 dense sweep 相對參考 kernel 的實測倍數",
    "12 個設計的比較表，加上開發集的 §8 指標結果，寫成報告；保留集的處理符合 §7",
]


# ---- chapter 1 -----------------------------------------------------------------------------------

def _first(path, pattern):
    """The first group of `pattern` in the file at `path`, or None."""
    text = t.read_text(path)
    found = re.search(pattern, text, re.M) if text else None
    return found and " ".join(found.group(1).split())


def _hardware():
    proc = pathlib.Path("/proc")
    gpus = [_first(path, r"^Model:\s*(.+)$")
            for path in sorted((proc / "driver/nvidia/gpus").glob("*/information"))]
    memory = _first(proc / "meminfo", r"^MemTotal:\s*(\d+)")
    rows = [("CPU", _first(proc / "cpuinfo", r"^model name\s*:\s*(.+)$"), proc / "cpuinfo"),
            ("RAM", memory and f"{int(memory) / 2**20:.0f} GiB", proc / "meminfo"),
            ("GPU", "、".join(filter(None, gpus)), proc / "driver/nvidia/gpus"),
            ("NVIDIA driver", _first(proc / "driver/nvidia/version", r"Kernel Module\s+([\d.]+)"),
             proc / "driver/nvidia/version")]
    return blocks("產生本報告的機器：", table(["項目", "值"], [row[:2] for row in rows if row[1]],
                                         [missing(row[2]) for row in rows if not row[1]]))


def _commit():
    done = subprocess.run(["git", "-C", str(SGR), "rev-parse", "HEAD"], capture_output=True,
                          text=True)
    return done.stdout.strip() if done.returncode == 0 else None


def _frozen_section(path, frozen, tuning_log):
    commit = _commit()
    head = f"產生本報告時的 commit：`{commit}`" if commit else missing(SGR / ".git")
    log = f"調參記錄：`{t.show(tuning_log)}`。" if tuning_log.is_file() else missing(tuning_log)
    if frozen is None:
        return blocks(head, bullets([missing(path), log]))
    rows = [[f"`{key}`", f"`{value}`"] for key, value in frozen.items()]
    return blocks(head, f"凍結的參數（`{t.show(path)}`；`anbe` 是 `{{}}` 時全部用 router 的預設值）：",
                  table(["參數", "值"], rows), bullets([log]))


def _weak_section(path):
    gate = t.read_json(path)
    why = ("`weak` 用 `blind`：iteration 0 的 pattern routing 不計 wire 的壅塞成本。原生的 `z` 留下的 "
           "overflow net 太少，maze 階段幾乎沒有工作。")
    if gate is None:
        return blocks(why, bullets([missing(path)]))
    rows = [[mode, design, t.count(run["pr_routed_nets"]), t.count(run["pr_ovfl_nets"]),
             share(run["ratio"]), t.count(t.PAPER[design][0]),
             f"{run['pr_ovfl_nets'] / t.PAPER[design][0]:.2f}", run["max_route_len_per_pin"]]
            for mode, designs in gate["modes"].items() for design, run in designs.items()
            if design in DEV]
    notes = [f"門檻是每個設計的比例都不低於 {share(gate['threshold'])}；選定的是 "
             f"`{gate['weak_mode']}`。比例的分母是 GGR 實際繞線的 net 數。"]
    notes += [f"`{mode}`：{WEAK_MODES[mode]}" for mode in gate["modes"] if mode in WEAK_MODES]
    return blocks(why, table(["模式", "design", "繞線的 net", "overflow net", "比例", "論文 Table I",
                              "對論文的倍數", "`max_route_len_per_pin`"], rows, notes))


def _gamer_section(tag_dir, frozen, gate_path):
    """The known limits of GAMER as shipped, and what its route buffer needed."""
    lines = ["GAMER 照出廠狀態量測：`use_tf` 關閉，同批的 net 一條接一條循序執行，每批上限 100 條。"
             "只允許調大 route 緩衝區。"]
    if frozen:
        lines.append(f"`route_len_per_pin` 的凍結值是 {frozen['route_len_per_pin']}。")
    path = tag_dir / "route_len_per_pin.json"
    larger = t.read_json(path)
    if larger:
        lines.append("需要更大緩衝區的設計（`" + t.show(path) + "`）：" + "、".join(
            f"`{design}` {length}" for design, length in larger.items())
            + "。GAMER 在這些設計上的記憶體峰值反映的是較大的緩衝區。")
    elif tag_dir.is_dir():
        lines.append(f"沒有設計需要更大的緩衝區（沒有 `{t.show(path)}`）。")
    seen = {}
    for design in DEV:
        for run in sorted((tag_dir / design / "weak" / "gamer").glob("*_*")):
            length = (t.read_json(run / "summary.json") or {}).get("max_route_len_per_pin")
            if length is not None:
                seen[run] = length
    gate = t.read_json(gate_path)
    for mode, designs in (gate["modes"] if gate else {}).items():
        for design, run in designs.items():
            seen[f"{t.show(gate_path)}，{mode}，{design}"] = run["max_route_len_per_pin"]
    if seen:
        where = max(seen, key=seen.get)
        lines.append(f"開發集上觀察到的最大 `max_route_len_per_pin` 是 {seen[where]}"
                     f"（{where if isinstance(where, str) else t.show(where)}）。")
    if not any(isinstance(where, pathlib.Path) for where in seen):
        lines.append(missing(tag_dir / t.braces(DEV) / "weak/gamer/timed_1/summary.json"))
    return bullets(lines)


def chapter_1(src):
    frozen = t.read_json(src.frozen)
    routers = [[f"`{name}`", "Xplace 的 GAMER" if ROUTERS[name] is None
                else f"`{' '.join(ROUTERS[name])}`"] for name in [*t.MAIN, "ss_pad1", "ss_pad2"]]
    return blocks(
        "### 硬體", _hardware(),
        "### 版本與參數", _frozen_section(src.frozen, frozen, src.tuning_log),
        "### Router", table(["名稱", "`scalable-gr route` 的選項"], routers),
        f"設計：開發集 {'、'.join(DEV)}；其餘 {len(HOLDOUT)} 個是保留集，只出現在第 2 章的比較表"
        "（以及下面 route 緩衝區的清單）。",
        "### 初始解 weak", _weak_section(src.weak_gate),
        "### GAMER 的已知限制", _gamer_section(src.tag_dir, frozen, src.weak_gate))


# ---- chapter 2 -----------------------------------------------------------------------------------

def chapter_2(src):
    data = src.comparison
    weak = t.matrix_keys(data, "weak", run_matrix.SETS["full"], t.MAIN)
    z = t.matrix_keys(data, "z", DEV, t.MAIN)
    padded = [(design, "weak", router) for design in DEV for router in t.PADDED]
    failed = t.failed_runs(src.tag_dir)
    return blocks(
        f"來源是 `{t.show(data.path)}`。除非另外註明，初始解是 `weak`，品質欄來自同一支 evaluator。",
        "### 品質（weak，對應論文 Table II）", t.comparison_table(data, weak, t.QUALITY),
        "`score` 與 `score_excl_pin`（不計 `vias_in_pin`）並列，主要指標是 `score`。",
        t.score_side_notes(data, "weak"),
        t.disconnected_notes(data), t.xplace_notes(data), t.empty_route_notes(data),
        t.trace_notes(data),
        "### 執行時間（weak，對應論文 Table II）", t.comparison_table(data, weak, t.TIME),
        t.repetition_notes(data),
        "### kernel launch 次數（weak，對應論文 Table IV）",
        t.comparison_table(data, weak, t.LAUNCHES),
        "### 批次與 GPU 記憶體（weak，對應論文 Table V）",
        t.comparison_table(data, weak, t.BATCHES),
        "### 對 GAMER 的幾何平均（weak）", t.geomean_table(data, "weak"),
        "### 與論文 Table II 的時間對照", t.paper_time_table(data),
        "### 開發集的 z 初始解", t.comparison_table(data, z, t.SUMMARY),
        "### 開發集的固定 padding（weak）", t.comparison_table(data, padded, t.SUMMARY),
        "### 批次數與論文 Fig. 9 對照", t.batching_table(data),
        src.tuning_log.is_file() and f"ANBE 參數的取捨見 `{t.show(src.tuning_log)}`。",
        "### 批次順序的敏感度",
        "實驗採用 `reverse`：這是 GGR 迴圈的方向，論文關於 padding 與 ANBE 的定性結論也是在這個順序下，"
        "才在三個開發集設計上都重現（設計 spec §12）。overflow net 數對順序敏感，因為留下的 overflow "
        "幾乎都是「剛好滿載的邊再加一個 via」，約 0.06 track。以下 scalable-gr 各 run 都是 `rounds = 5`，"
        "不是凍結的輪數；GAMER 沒有這個選項，用的是本 tag 的 `weak` 結果。",
        t.diagnosis_table(data, src.runs_dir), "四個變體在兩種順序下：", t.order_table(src.runs_dir),
        "### 批次大小的敏感度",
        "實驗不設每批上限（論文的設定），GAMER 每批上限是 100。`dev_order` 是 `rounds = 5`，`tune_dev` 是"
        "凍結的參數。上限對 α 的影響見第 4 章。",
        t.cap_table(src.runs_dir),
        failed and "### 沒有成功的執行", failed)


# ---- chapter 3 -----------------------------------------------------------------------------------

def chapter_3(src):
    path = src.data_dir / "acceptance.json"
    found = t.read_json(path)
    verdicts = {entry["item"]: entry for entry in found or []
                if entry.get("status") in ("通過", "未通過") and entry.get("evidence")}
    rows, notes, explained = [], [], []
    for item, text in enumerate(ACCEPTANCE, 1):
        entry = verdicts.get(item)
        rows.append([item, text, entry["status"] if entry else "未通過（缺依據）",
                     entry["evidence"] if entry else "缺"])
        if entry and entry.get("explanation"):
            explained.append(f"第 {item} 項：{entry['explanation']}")
        elif entry and entry["status"] == "未通過":
            notes.append(missing(path, f"第 {item} 項未通過，但沒有 explanation"))
    absent = [str(item) for item in range(1, len(ACCEPTANCE) + 1) if item not in verdicts]
    if found is None:
        notes.insert(0, missing(path))
    elif absent:
        notes.insert(0, missing(path, f"沒有第 {'、'.join(absent)} 項的判定"))
    gate = t.read_json(src.weak_gate)
    blind = gate and gate["modes"].get("blind")
    gate_table = (table(["design", "overflow net 的比例（blind）", "門檻"], [
        [design, share(run["ratio"]), share(gate["threshold"])] for design, run in blind.items()
        if design in DEV]) if blind else bullets([missing(src.weak_gate)]))
    return blocks(table(["項", "條件（設計 spec §9）", "判定", "依據"], rows, notes),
                  explained and blocks("說明：", bullets(explained)),
                  "### 第 2 項的數字", t.xplace_notes(src.comparison),
                  t.xplace_table(src.comparison),
                  "### 第 3 項的數字", t.acceptance_ratios(src.comparison),
                  "### 第 6 項的數字", gate_table,
                  "### 第 7 項的數字", _sweep_table(src.bench)[0])


# ---- chapter 4 -----------------------------------------------------------------------------------

def chapter_4(src):
    parts = ["只含開發集，初始解是 `weak`。比值與次數來自每個組合的 `trace_1/metrics.json`，時間與速率"
             "來自 timed 執行。`gamer` 與 `full` 是優先比較的兩列。"]
    for heading, coverage, build_table, how, limit in metrics.METRICS:
        parts += [f"### {heading}" + (f"（{coverage}）" if coverage else ""),
                  build_table and build_table(src),
                  bullets([f"取得方式：{how}", f"限制：{limit}"] if how else [f"原因：{limit}"])]
    return blocks(*parts)


# ---- chapters 5 to 7 -----------------------------------------------------------------------------

def figures(tag_dir):
    """(design, router, source, name in the report) of the figures of the report."""
    return [(design, router, tag_dir / design / "weak" / router / "trace_1" / name,
             f"fig/{design}.{router}.{name}")
            for design in DEV for router in ("gamer", "full") for name in FIGURES]


def chapter_5(src):
    parts = {}
    for design, router, source, name in figures(src.tag_dir):
        images, gaps = parts.setdefault(f"### {design}，{router}", ([], []))
        if source.is_file():
            images.append(f"![{design} {router} {source.stem}]({name})")
            continue
        why = ""
        if source.name != "alignment.png":
            try:
                why = metrics.trace("m02")(src.runs, design, router)[1] or ""
            except metrics.NoFile:
                pass
        gaps.append(missing(source, why))
    return blocks(*(blocks(heading, *images, bullets(gaps))
                    for heading, (images, gaps) in parts.items()))


def _sweep_table(path):
    """(block, rows of the last kernel version) of the sweep against the reference kernel."""
    text = t.read_text(path)
    if text is None:
        return bullets([missing(path)]), []
    rows = [row for row in t.markdown_tables(text) if "sweep_ratio" in row]
    if not rows:
        return bullets([missing(path, "沒有 sweep_ratio 的表格")]), []
    last = [row for row in rows if row.get("kernel version") == rows[-1].get("kernel version")]
    names = ["design", "ref_ms", "sweep_h_ms", "sweep_v_ms", "sweep_ratio"]
    return table(names, [[row.get(name) or "NA" for name in names] for row in last],
                 [f"來源：`{t.show(path)}`，最後的 kernel 版本；每個設計量一個批次（最大的那個）。"]), last


def chapter_6(src):
    block, rows = _sweep_table(src.bench)
    if not rows:
        return block
    ratios = [float(row["sweep_ratio"]) for row in rows]
    met = max(ratios) <= SWEEP_TARGET
    text = (f"dense 的 H 與 V sweep 是參考 kernel 的 {min(ratios):.2f}–{max(ratios):.2f} 倍"
            f"（{len(rows)} 個批次的範圍），目標是 {SWEEP_TARGET:g} 倍以內，"
            + ("已達到。" if met else "沒有達到，因此 sweep 占比只能當上限。"))
    found = re.search(r"One via step takes\s+([\d., and\s]+?)\s*ms", t.read_text(src.bench))
    via = re.findall(r"\d+\.\d+", found.group(1)) if found else []
    if len(via) == len(rows):
        vias = table(["design", "一次 via 步驟 (ms)", "H 加 V sweep (ms)"], [
            [row["design"], ms, f"{float(row['sweep_h_ms']) + float(row['sweep_v_ms']):.3f}"]
            for row, ms in zip(rows, via)])
    else:
        vias = bullets([missing(src.bench, "沒有各設計一次 via 步驟的時間")])
    return blocks(text, block, "這個倍數只涵蓋 H 與 V sweep。via 步驟沒有參考 kernel，倍數不能套用到它；"
                  "它的時間與兩個 sweep 相加的比較：", vias)


def chapter_7(src):
    return blocks(bullets([
        "`score` 不是官方 ISPD24 evaluator 的分數，而是 `0.5·gr_wl + 4·vias + 500·est_shorts`，"
        "只用於相對比較。",
        "不對論文的絕對數字：硬體、初始解、成本模型與 evaluator 都不同，只比較定性結論與比值。",
        "保留集的 trace 只存檔，未分析；保留集只有第 2 章的比較表。",
        "M05、M16、M17 不在本輪；M13 只記 J，核心使用率不在本輪。",
        "M06 與 M18 的時間只取自 timed 執行；trace 執行含量測負擔，只用來算占比。",
        "X（owner 檢查數）在 via 列上，兩個 router 的定義不同，不能互相比較。",
        "GAMER 每批上限 100，scalable-gr 沒有上限；批次大小與數量的差異有一部分來自這裡。"]),
        "### 重現時必須自行解讀論文的地方", "設計 spec §12 記錄的三項裁定：", bullets([
            "SR 動到的 net 一併移除 pin 內的 via（兩端都是同一個 pin 的接入點）。它們對連通沒有作用；"
            "`score_excl_pin` 與 `vias_in_pin` 因此並列在品質表。",
            "ANBE 的壅塞紓解項 ρ 逐條 net 計算：只移除這條 net 自己的線與 via 之後，看它原本經過的邊還剩多少 "
            "overflow。論文沒有給公式。",
            "批次的執行順序是 `reverse`（小的 net 先繞）。論文 §III-B 的字面讀法是正向，但定性結論只在反向下"
            "重現。"]))


# ---- the report ----------------------------------------------------------------------------------

class Sources:
    """Where the report reads from."""

    def __init__(self, tag_dir, weak_gate=None, frozen=None, bench=None, tuning_log=None,
                 runs_dir=None, text_dir=None, data_dir=None):
        self.tag_dir = pathlib.Path(tag_dir)
        self.weak_gate = weak_gate or SGR / "work" / "weak_gate.json"
        self.frozen = frozen or run_matrix.FROZEN
        self.bench = bench or SGR / "docs" / "bench" / "sweep-vs-ref.md"
        self.tuning_log = tuning_log or REPORT / "tuning-log.md"
        self.runs_dir = runs_dir or SGR / "work" / "runs"
        self.text_dir = text_dir or REPORT / "text"
        self.data_dir = data_dir or REPORT / "data"
        self.comparison = t.Comparison(self.tag_dir / "comparison.csv")
        self.runs = metrics.Runs(self.tag_dir)


def build(tag_dir, **paths):
    """The Markdown text of the report on the runs in `tag_dir`.

    `paths` replaces the default inputs, see Sources. runs_dir holds the runs that are not of
    this tag: dev_order, diag, task13 and task14 for the order of the batches, tune_dev for
    their cap.
    """
    src = Sources(tag_dir, **paths)
    summary = t.read_text(src.text_dir / "summary.md")
    parts = ["# scalable-gr 實驗報告", summary and blocks("## 摘要", summary)]
    builders = [chapter_1, chapter_2, chapter_3, chapter_4, chapter_5, chapter_6, chapter_7]
    for number, (title, builder) in enumerate(zip(CHAPTERS, builders), 1):
        parts += [f"## {number}. {title}", t.read_text(src.text_dir / f"ch{number}.md"),
                  builder(src)]
    return blocks(*parts) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m sgr.report",
                                     description=__doc__.split("\n")[0])
    parser.add_argument("--tag", required=True)
    parser.add_argument("--out", required=True, type=pathlib.Path)
    args = parser.parse_args(argv)
    tag_dir = run_matrix.RUNS / args.tag
    if not tag_dir.is_dir():
        parser.error(f"no runs under {tag_dir}")
    text = build(tag_dir)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    copies = [(source, name) for _, _, source, name in figures(tag_dir)]
    for source, name in [*copies, (tag_dir / "comparison.csv", "data/comparison.csv")]:
        if source.is_file():
            target = args.out.parent / name
            target.parent.mkdir(exist_ok=True)
            shutil.copyfile(source, target)
    print(f"wrote {args.out}, which names {text.count('缺：')} missing inputs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
