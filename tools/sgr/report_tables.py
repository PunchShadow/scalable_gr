"""The tables of the report (sgr.report): reading the inputs, formatting and table building.

A builder returns a block of Markdown. What it cannot read is named in the block as
「缺：<path>」, and a value that a run does not have is NA with the reason below the table, so
that a table has neither empty cells nor only a header.

Run directories are opened for the development designs only. Hold-out designs come from
comparison.csv, plus the status.json and log.txt of runs that failed.
"""
import csv
import json
import re
import statistics

from sgr import collect
from sgr.run_matrix import DEV, HOLDOUT, ROUTERS, SETS, read_status
from sgr.xplace_worker import SGR

MAIN = ["gamer", "ss", "ss_sr", "ss_anbe", "full"]
PADDED = ["ss", "ss_pad1", "ss_pad2"]
CAPPED = ["gamer", "ss", "ss_cap100", "full", "full_cap100"]
FULL_REPEATS = 5
MARK = "†"
FEW = f"{MARK} 重複次數少於 {FULL_REPEATS} 次。"

# Table I (overflow nets after pattern routing) and Table II (run time in s of GAMER*, SS and
# Ours) of the paper
PAPER = {
    "ispd18_test5": (36812, 57.50, 17.64, 14.72),
    "ispd18_test8": (92568, 170.14, 36.66, 35.59),
    "ispd18_test10": (102129, 156.44, 39.81, 38.32),
    "ispd19_test7": (41452, 150.66, 35.04, 32.74),
    "ispd19_test8": (198848, 626.86, 73.61, 67.27),
    "ispd19_test9": (336227, 1252.52, 115.72, 90.81),
    "ispd18_test5_metal5": (37440, 49.80, 14.78, 13.42),
    "ispd18_test8_metal5": (94038, 127.49, 31.41, 28.10),
    "ispd18_test10_metal5": (102217, 129.90, 35.74, 27.81),
    "ispd19_test7_metal5": (41848, 103.67, 24.02, 21.15),
    "ispd19_test8_metal5": (203222, 403.47, 61.52, 42.36),
    "ispd19_test9_metal5": (341262, 772.22, 93.29, 70.72),
}
# Fig. 9 of the paper, averages over its 12 benchmarks, relative to SS with padding 0
PAPER_FIG9 = (1.07, 0.99, 2.10)


# ---- text ----------------------------------------------------------------------------------------

def show(path):
    """`path` relative to the repository where it is below it."""
    return str(path.relative_to(SGR)) if path.is_relative_to(SGR) else str(path)


def missing(path, why=""):
    return f"缺：{show(path)}" + (f"（{why}）" if why else "")


def bullets(lines):
    return "\n".join(f"- {line}" for line in lines)


def blocks(*parts):
    """The non-empty parts, with a blank line between them."""
    return "\n\n".join(part.strip("\n") for part in parts if part)


def cell(text):
    return re.sub(r"\s*\n\s*", " ", str(text).strip()).replace("|", r"\|") or "NA"


def table(header, rows, notes=()):
    """A Markdown table, without rows only the notes, which are listed below it."""
    lines = []
    if rows:
        lines = ["| " + " | ".join(map(cell, row)) + " |" for row in [header, *rows]]
        lines.insert(1, "|" + "---|" * len(header))
    return blocks("\n".join(lines), bullets(notes))


def count(x):
    return "NA" if x is None else f"{x:,.0f}" if x == int(x) or abs(x) >= 1000 else f"{x:.4g}"


def seconds(x):
    return "NA" if x is None else f"{x:.1f}" if x >= 100 else f"{x:.2f}" if x >= 1 else f"{x:.4f}"


def ratio(x, digits=3):
    return "NA" if x is None else f"{x:.{digits}f}"


def share(x):
    return "NA" if x is None else f"{100 * x:.3g}%"


def divide(a, b):
    return None if a is None or not b else a / b


def read_json(path):
    """The content of a JSON file, None when there is none; a broken file is an error."""
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from None


def read_text(path):
    return path.read_text(encoding="utf-8") if path.is_file() else None


def markdown_tables(text):
    """The rows, as dicts, of every pipe table in `text`."""
    header = None
    for line in text.splitlines():
        if not line.startswith("|"):
            header = None
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if header is None:
            header = cells
        elif not all(re.fullmatch(r":?-+:?", c) for c in cells):
            yield dict(zip(header, cells))


# ---- comparison.csv ------------------------------------------------------------------------------

def num(row, name):
    """A number of a comparison row, None where the row or the value is missing."""
    value = None if row is None else row.get(name)
    return None if value is None or value == "" else float(value)


class Comparison:
    """The rows of a comparison.csv by (design, init, router)."""

    def __init__(self, path):
        self.path, self.columns, self.rows = path, [], {}
        if path.is_file():
            with open(path, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                self.rows = {(r["design"], r["init"], r["router"]): r for r in reader}
                self.columns = reader.fieldnames or []

    def get(self, design, init, router):
        return self.rows.get((design, init, router))

    def gaps(self, keys, columns=()):
        """What of `keys` and `columns` the file does not have, as lines."""
        if not self.columns:
            return [missing(self.path)]
        lost, groups = {}, {}
        for design, init, router in keys:
            if (design, init, router) not in self.rows:
                lost.setdefault((design, init), []).append(router)
        for (design, init), routers in lost.items():
            groups.setdefault((init, tuple(routers)), []).append(design)
        lines = [missing(self.path, f"沒有 {braces(designs)}/{init}/{braces(routers)} 的列")
                 for (init, routers), designs in groups.items()]
        absent = [name for name in columns if name not in self.columns]
        return lines + ([missing(self.path, f"沒有欄位 {'、'.join(absent)}")] if absent else [])


def braces(names):
    names = list(dict.fromkeys(names))
    return names[0] if len(names) == 1 else "{" + ",".join(names) + "}"


def path_gaps(paths):
    """A line per group of missing files that differ only in the router: <tag>/D/I/{a,b}/..."""
    groups = {}
    for path in dict.fromkeys(paths):
        parts = path.parts
        at = max((i for i, part in enumerate(parts) if part in ROUTERS), default=None)
        key = (parts, ()) if at is None else (parts[:at], parts[at + 1:])
        groups.setdefault(key, []).append("" if at is None else parts[at])
    return [missing(type(path)(*head, *([braces(routers)] if routers[0] else []), *tail))
            for (head, tail), routers in groups.items()]


def rr_median(row):
    """Median of rr_s. A file older than that column has it as the mean of one or two runs."""
    median = num(row, "rr_s_median")
    if median is None and row and "rr_s_median" not in row and (num(row, "n_timed") or 9) <= 2:
        return num(row, "rr_s_mean")
    return median


def few(*rows):
    return MARK if any((num(row, "n_timed") or 0) < FULL_REPEATS for row in rows) else ""


def rr_cell(row):
    median, low, high = rr_median(row), num(row, "rr_s_min"), num(row, "rr_s_max")
    if median is None:
        return "NA"
    spread = "" if low is None or high is None or num(row, "n_timed") == 1 else f" [{seconds(low)}–{seconds(high)}]"
    return seconds(median) + spread + few(row)


def speedup(row, base):
    value = divide(rr_median(base), rr_median(row))
    return "NA" if value is None else f"{value:.2f}×{few(row, base)}"


# column title -> (columns of comparison.csv, text of (row, row of gamer))
def _plain(name):
    return name, ([name], lambda row, base: count(num(row, name)))


def _over(name, digits=3):
    return f"{name} / gamer", ([name], lambda row, base: ratio(
        divide(num(row, name), num(base, name)), digits))


RR = ["rr_s_median", "rr_s_min", "rr_s_max"]
COLUMNS = dict([
    *map(_plain, ["gr_wl", "vias", "vias_in_pin", "ovfl_nets", "overflow_sum", "est_shorts",
                  "disconnected_nets", "score", "score_excl_pin", "n_timed", "nets_rerouted",
                  "batches", "max_batch", "launches_total", "peak_gpu_mb"]),
    _over("score", 4), _over("score_excl_pin", 4), _over("launches_total"), _over("batches"),
    _over("max_batch"), _over("peak_gpu_mb"),
    ("rr_s 中位數 [最小–最大]", (RR, lambda row, base: rr_cell(row))),
    ("加速比（gamer / 本列）", (RR[:1], speedup)),
])
RR_TITLE, SPEEDUP_TITLE = "rr_s 中位數 [最小–最大]", "加速比（gamer / 本列）"
QUALITY = ["gr_wl", "vias", "vias_in_pin", "ovfl_nets", "disconnected_nets", "overflow_sum",
           "est_shorts", "score", "score / gamer", "score_excl_pin", "score_excl_pin / gamer"]
TIME = [RR_TITLE, "n_timed", SPEEDUP_TITLE, "nets_rerouted"]
LAUNCHES = ["launches_total", "launches_total / gamer"]
BATCHES = ["batches", "batches / gamer", "max_batch", "max_batch / gamer", "peak_gpu_mb",
           "peak_gpu_mb / gamer"]
SUMMARY = ["ovfl_nets", "disconnected_nets", "score", "score_excl_pin", "vias_in_pin", RR_TITLE,
           "n_timed", "nets_rerouted", "batches", "max_batch", "launches_total", "peak_gpu_mb"]


def comparison_table(comparison, keys, titles):
    """One row per (design, init, router) of `keys` that the file has."""
    rows, used, untimed = [], [], []
    for key in keys:
        row = comparison.get(*key)
        if row is None:
            continue
        if not num(row, "n_timed"):
            untimed.append("/".join(key))
        base = comparison.get(*key[:2], "gamer")
        rows.append([key[0], key[2], *(COLUMNS[title][1](row, base) for title in titles)])
        used.append(row)
    names = dict.fromkeys(name for title in titles for name in COLUMNS[title][0])
    notes = comparison.gaps(keys, names)
    if untimed:
        notes.append(f"NA：{'、'.join(untimed)} 沒有成功的 timed run（n_timed = 0）")
    if RR_TITLE in titles and any(map(few, used)):
        notes.append(FEW)
    odd = [f"{r['design']}/{r['init']}/{r['router']}（{r['nondeterministic']}）" for r in used
           if r.get("nondeterministic") not in (None, "", "0")]
    if odd:
        notes.append("各次執行的結果不一致：" + "、".join(odd)
                     + "。`1` 是 gamer 各次的解答不同，該列是平均值；`!` 開頭的是 scalable-gr 的錯誤。")
    return table(["design", "router", *titles], rows, notes)


def disconnected_sentence(comparison):
    """Which designs GAMER leaves with disconnected nets from the weak start, and the others."""
    counts = {"gamer": [], "scalable-gr": []}
    for (design, init, router), row in comparison.rows.items():
        if init == "weak" and num(row, "disconnected_nets"):
            text = design if router == "gamer" else f"{design} {router}"
            counts["gamer" if router == "gamer" else "scalable-gr"].append(
                f"{text} {count(num(row, 'disconnected_nets'))} 條")
    if not comparison.rows or "disconnected_nets" not in comparison.columns:
        return ""
    return "".join(f"{name} 從 `weak` 初始解" + (f"留下未連通的 net：{'、'.join(found)}。" if found else
                                          "沒有留下未連通的 net。") for name, found in counts.items())


def matrix_keys(comparison, init, designs, routers):
    """The planned combinations, then those of other designs that the file has."""
    others = dict.fromkeys(d for d, i, _ in comparison.rows if i == init and d not in SETS["full"])
    return [(d, init, r) for d in designs for r in routers] + \
        [(d, init, r) for d in others for r in routers if comparison.get(d, init, r)]


def geomean_table(comparison, init):
    """Geometric means over the designs of the ratios against GAMER."""
    names = ["score", "score_excl_pin", "launches_total", "batches", "max_batch", "peak_gpu_mb"]
    designs = list(dict.fromkeys(d for d, i, _ in comparison.rows if i == init))
    rows = []
    for label, group in (("全部", designs), ("開發集", [d for d in designs if d in DEV]),
                         ("保留集", [d for d in designs if d in HOLDOUT])):
        for router in MAIN[1:]:
            pairs = [(comparison.get(d, init, router), comparison.get(d, init, "gamer"))
                     for d in group]
            pairs = [(row, base) for row, base in pairs if row and base]
            if not pairs:
                continue
            speed = _geomean([divide(rr_median(base), rr_median(row)) for row, base in pairs])
            rows.append([label, router, len(pairs),
                         "NA" if speed is None else
                         f"{speed:.2f}×{MARK if any(few(*pair) for pair in pairs) else ''}",
                         *(ratio(_geomean([divide(num(row, name), num(base, name))
                                           for row, base in pairs]), 4) for name in names)])
    notes = [] if rows else [
        missing(comparison.path, f"沒有 {init} 的 gamer 與 scalable-gr 成對的列")
        if comparison.columns else missing(comparison.path)]
    if any("NA" in row for row in rows):
        notes.append("NA：這一組裡有設計缺少該欄的值，或值是 0。")
    if any(MARK in row[3] for row in rows):
        notes.append(FEW)
    return table(["設計", "router", "設計數", SPEEDUP_TITLE, *(f"{n} / gamer" for n in names)],
                 rows, notes)


def _geomean(values):
    if any(value is None or value <= 0 for value in values):
        return None
    return statistics.geometric_mean(values)


def paper_time_table(comparison):
    """Our run times next to those of Table II of the paper."""
    rows, gamer, ss = [], [], []
    for design, (nets, *paper) in PAPER.items():
        ours = [comparison.get(design, "weak", router) for router in ("gamer", "ss", "full")]
        if not any(ours):
            continue
        times = [rr_median(row) for row in ours]
        per_net = [divide(t, num(row, "nets_rerouted")) for t, row in zip(times[:2], ours)]
        for found, value, theirs in zip((gamer, ss), per_net, paper):
            if value:
                found.append(theirs / nets / value)
        rows.append([design, *map(seconds, paper), *(seconds(t) for t in times),
                     *(f"{paper[0] / t:.2f}×" for t in paper[1:]),
                     *(speedup(row, ours[0]) for row in ours[1:]),
                     " / ".join(ratio(1e3 * t / nets) for t in paper[:2]),
                     " / ".join(ratio(t and 1e3 * t) for t in per_net)])
    notes = comparison.gaps([(d, "weak", r) for d in PAPER for r in ("gamer", "ss", "full")],
                            RR[:1])
    if gamer and ss:
        notes.append(f"論文 GAMER* 每條 net 的時間是本次 gamer 的 {_span(gamer)} 倍，論文 SS 是本次 ss "
                     f"的 {_span(ss)} 倍。前者除以後者，大致就是論文的加速比與本次加速比的差距。"
                     "本次的 gamer 是原版 GAMER，跑在 RTX 4090 上；論文用 RTX A6000。")
    if rows:
        notes.append("每條 net 的時間：論文是 Table II 的時間除以 Table I 的 overflow net 數，本次是 rr_s "
                     "除以 nets_rerouted。")
    return table(["design", "論文 GAMER* (s)", "論文 SS (s)", "論文 Ours (s)", "gamer rr_s", "ss rr_s",
                  "full rr_s", "論文 SS 加速", "論文 Ours 加速", "ss 加速", "full 加速",
                  "論文 ms/net（GAMER* / SS）", "本次 ms/net（gamer / ss）"], rows, notes)


def _span(values, digits=2):
    low, high = (f"{value:.{digits}f}" for value in (min(values), max(values)))
    return low if low == high else f"{low}–{high}"


def batching_table(comparison):
    """Batch counts and sizes under ANBE and padding against Fig. 9 of the paper."""
    rows = []
    for design in DEV:
        ss, anbe, pad = (comparison.get(design, "weak", r) for r in ("ss", "ss_anbe", "ss_pad2"))
        if ss:
            rows.append([design, ratio(divide(num(anbe, "batches"), num(ss, "batches"))),
                         ratio(divide(num(anbe, "max_batch"), num(ss, "max_batch"))),
                         ratio(divide(num(pad, "batches"), num(ss, "batches"))),
                         ratio(divide(num(ss, "nets_rerouted"), PAPER[design][0]), 2)])
    notes = comparison.gaps([(d, "weak", r) for d in DEV for r in ("ss", "ss_anbe", "ss_pad2")],
                            ["batches", "max_batch", "nets_rerouted"])
    if rows:
        rows.insert(0, ["論文 Fig. 9（12 個設計平均）", *(ratio(x, 2) for x in PAPER_FIG9), "1.00"])
        notes.append("padding 的批次比值與論文不同時，可能的原因（沒有另外驗證）是 `weak` 初始解要重繞的 "
                     "net 較多，見最後一欄。")
    return table(["design", "batches(ss_anbe) / batches(ss)", "max_batch(ss_anbe) / max_batch(ss)",
                  "batches(ss_pad2) / batches(ss)", "重繞 net 數(ss) / 論文 Table I"], rows, notes)


def acceptance_ratios(comparison):
    """The ratios behind acceptance item 3, a column per development design."""
    pairs = [("launches_total", "ss", "gamer"), ("peak_gpu_mb", "ss", "gamer"),
             ("nets_rerouted", "full", "ss"), ("batches", "ss_anbe", "ss"),
             ("batches", "ss_pad2", "ss"), ("score", "ss", "gamer"), ("score", "full", "gamer"),
             ("score_excl_pin", "ss", "gamer"), ("score_excl_pin", "full", "gamer")]
    rows = [[f"{name}({a}) / {name}({b})",
             *(ratio(divide(num(comparison.get(d, "weak", a), name),
                            num(comparison.get(d, "weak", b), name)), 4) for d in DEV)]
            for name, a, b in pairs]
    if all(value == "NA" for row in rows for value in row[1:]):
        rows = []
    routers = dict.fromkeys(router for _, a, b in pairs for router in (b, a))
    return table(["比值（weak）", *DEV], rows, comparison.gaps(
        [(d, "weak", r) for d in DEV for r in routers], dict.fromkeys(name for name, *_ in pairs)))


def failed_runs(tag_dir):
    """The run directories whose status.json does not say ok."""
    rows = []
    for run in sorted(tag_dir.glob("*/*/*/*")):
        if run.parent.name not in ROUTERS or not re.fullmatch(r"(timed|trace)_\d+", run.name):
            continue
        status = read_status(run).get("status", "沒有可讀的 status.json")
        if status != "ok":
            log = run / "log.txt"
            lines = (log.read_text(encoding="utf-8", errors="replace").strip().splitlines()
                     if log.is_file() else [])
            rows.append([run.relative_to(tag_dir), status,
                         lines[-1].removeprefix("run_matrix: ") if lines else "沒有 log.txt"])
    return table(["run", "status", "log.txt 的最後一行"], rows)


# ---- order of the batches and their cap ----------------------------------------------------------

# Runs before run_matrix, which have no status.json, below the directory of all tags. None: that
# run was never made.
GAMER_RUNS = {"ispd18_test5": "diag/ispd18_test5.gamer", "ispd19_test9": "diag/ispd19_test9.gamer"}
FORWARD_RUNS = {
    ("ispd18_test5", "ss_sr"): "task13/ispd18_test5.ss_sr",
    ("ispd19_test9", "ss_sr"): "task13/ispd19_test9.ss_sr",
    ("ispd19_test9_metal5", "ss_sr"): "diag/ispd19_test9_metal5.ss_sr.forward",
    ("ispd18_test5", "ss_anbe"): "task14/ispd18_test5.ss_anbe.forward",
    ("ispd19_test9", "ss_anbe"): "task14/ispd19_test9.ss_anbe.forward",
    ("ispd19_test9_metal5", "ss_anbe"): None,
}


def loose_run(directory):
    """A comparison row of a single run that run_matrix did not make; None if it is missing."""
    summary, result = (read_json(directory / f"{name}.json") for name in ("summary", "eval"))
    if summary is None or result is None:
        return None
    row = dict(result, n_timed=1, max_batch=summary.get("max_batch"),
               launches_total=summary.get("launches_total"),
               peak_gpu_mb=divide(summary.get("peak_gpu_bytes"), 2**20))
    if "mr_batches" in summary:  # GAMER
        row.update(rr_s_mean=sum(summary["iter_sec"][1:]), batches=summary["mr_batches"],
                   nets_rerouted=summary["mr_nets"])
    else:
        row.update(rr_s_mean=summary["rr_s"], batches=summary["batches"],
                   nets_rerouted=summary["nets_rerouted"])
    return row


def _setting_rows(entries, titles):
    """Rows of (labels, comparison row) pairs, and the notes that they need."""
    rows = [[*labels, *(COLUMNS[title][1](row, None) for title in titles)]
            for labels, row in entries]
    return rows, [FEW] if any(few(row) for _, row in entries) else []


def diagnosis_table(comparison, runs_dir):
    """GAMER and the settings of SS that change the order, the size or the padding of batches."""
    order = Comparison(runs_dir / "dev_order" / "comparison.csv")
    settings = {"ss": "SS，reverse", "ss_fwd": "SS，forward", "ss_cap100": "SS，reverse，每批上限 100",
                "ss_pad2": "SS，reverse，pad=2"}
    entries, notes = [], order.gaps([(d, "weak", r) for d in DEV for r in settings])
    for design in DEV:
        path = runs_dir / GAMER_RUNS[design] if design in GAMER_RUNS else None
        gamer, source = (loose_run(path), path) if path else (
            comparison.get(design, "weak", "gamer"), comparison.path)
        if gamer:
            entries.append(([design, "GAMER", show(source)], gamer))
        else:
            notes.append(missing(source, "" if path else f"沒有 {design}/weak/gamer 的列"))
        entries += [([design, label, show(order.path)], row) for router, label in settings.items()
                    if (row := order.get(design, "weak", router))]
    titles = ["ovfl_nets", "disconnected_nets", "score", "score_excl_pin", RR_TITLE, "batches",
              "max_batch"]
    rows, more = _setting_rows(entries, titles)
    if any("NA" in row for row in rows):
        notes.append("NA：該 run 早於 evaluator 的這一欄（score_excl_pin）。")
    return table(["design", "設定", "來源", *titles], rows, notes + more)


def order_table(runs_dir):
    """The two batch orders for the four variants."""
    order = Comparison(runs_dir / "dev_order" / "comparison.csv")
    routers = ("ss", "ss_fwd", "ss_anbe", "ss_sr", "full", "full_fwd")
    rows, notes = [], order.gaps([(d, "weak", r) for d in DEV for r in routers])
    for design in DEV:
        for router in ("ss", "ss_anbe", "ss_sr", "full"):
            reverse = order.get(design, "weak", router)
            if router in ("ss", "full"):
                forward, source = order.get(design, "weak", f"{router}_fwd"), order.path
            elif FORWARD_RUNS[design, router] is None:
                forward, source = None, None
                notes.append(f"NA：{design} 沒有跑過 {router} 的 forward。")
            else:
                source = runs_dir / FORWARD_RUNS[design, router]
                forward = loose_run(source)
                if forward is None:
                    notes.append(missing(source))
            if reverse is None and forward is None:
                continue
            values = [num(row, name) for name in ("ovfl_nets", "score", "score_excl_pin")
                      for row in (reverse, forward)]
            rows.append([design, router, *map(count, values),
                         show(source) if forward else "NA"])
    return table(["design", "router", *(f"{name} {way}" for name in ("ovfl_nets", "score",
                                                                   "score_excl_pin")
                                        for way in ("reverse", "forward")), "forward 的來源"],
                 rows, notes)


def cap_rows(runs_dir):
    """(design, router) -> comparison row of the same-cap runs, read from their directories."""
    rows = {}
    for design in DEV:
        for router in CAPPED:
            row = collect.row(design, "weak", router,
                              runs_dir / "tune_dev" / design / "weak" / router)
            if row["n_timed"]:
                rows[design, router] = row
    return rows


def cap_table(runs_dir):
    """Batches without a cap against batches of at most 100 nets."""
    order = Comparison(runs_dir / "dev_order" / "comparison.csv")
    entries, notes = [], order.gaps([(d, "weak", r) for d in DEV for r in ("ss", "ss_cap100")])
    entries += [([d, r, show(order.path)], row) for d in DEV for r in ("ss", "ss_cap100")
                if (row := order.get(d, "weak", r))]
    found, tag = cap_rows(runs_dir), runs_dir / "tune_dev"
    entries += [([d, r, show(tag)], row) for (d, r), row in found.items()]
    notes += path_gaps([tag / d / "weak" / r / "timed_1" for d in DEV for r in CAPPED
                        if (d, r) not in found])
    titles = ["ovfl_nets", "score", "score_excl_pin", RR_TITLE, "batches", "max_batch"]
    rows, more = _setting_rows(entries, titles)
    return table(["design", "router", "來源", *titles], rows, notes + more)
