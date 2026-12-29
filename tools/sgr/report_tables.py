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
# Spread of the timed runs above which a combination is named. The peak is a device-wide figure,
# with a few MiB of jitter and, for GAMER, allocator steps of 128 MiB.
RR_SPREAD_LIMIT = 0.05  # (max - min) / median of rr_s
PEAK_SPREAD_LIMIT = 0.05  # (max - min) / max of the peak memory

# What a column of comparison.csv covers for GAMER and for scalable-gr, where that differs
DEFINITIONS = {
    "launches_total": "`launches_total` 的範圍不同：gamer 的包含 pattern routing 階段，scalable-gr 的只有 "
                      "R&R。",
    "peak_gpu_mb": "`peak_gpu_mb` 的範圍不同：gamer 的是整個 router（每條 net 的 map 與 route 緩衝區只配置"
                   "一次，兩個階段共用），scalable-gr 的是 R&R engine。",
}
RIPUP_NOTE = ("`nets_rerouted(full) / nets_rerouted(ss)`：edge-level rip-up 只考慮有 wire overflow 或連線"
              "中斷的 net，net-level rip-up 還包括只被 via 標記為 overflow 的 net。所以比值中有一部分是選擇性 "
              "rip-up 從來不看的 net。")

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
    """A percentage. Only exactly 1 is 100%: a value just below it gets another digit."""
    if x is None:
        return "NA"
    text = f"{100 * x:.3g}"
    if x < 1 and float(text) == 100:
        text = f"{100 * x:.4g}"
        if float(text) == 100:
            return ">99.9%"
    return f"{text}%"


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
        """What of `keys` and `columns` the file does not have, as lines.

        A combination without an ok timed run has a row without values.
        """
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
        if absent:
            lines.append(missing(self.path, f"沒有欄位 {'、'.join(absent)}"))
        untimed = ["/".join(key) for key in dict.fromkeys(keys)
                   if key in self.rows and not num(self.rows[key], "n_timed")]
        if untimed:
            lines.append(f"NA：{'、'.join(untimed)} 沒有成功的 timed run（n_timed = 0）")
        return lines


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
    single = low is None or high is None or num(row, "n_timed") == 1
    spread = "" if single else f" [{seconds(low)}–{seconds(high)}]"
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


def definition_notes(names):
    """The notes on those of the columns `names` that do not cover the same in both routers."""
    return [text for name, text in DEFINITIONS.items() if name in names]


def comparison_table(comparison, keys, titles):
    """One row per (design, init, router) of `keys` that the file has."""
    rows, used = [], []
    for key in keys:
        row = comparison.get(*key)
        if row is None:
            continue
        base = comparison.get(*key[:2], "gamer")
        rows.append([key[0], key[2], *(COLUMNS[title][1](row, base) for title in titles)])
        used.append(row)
    names = dict.fromkeys(name for title in titles for name in COLUMNS[title][0])
    notes = comparison.gaps(keys, names)
    if any(row["router"] == "gamer" for row in used):
        notes += definition_notes(names)
    if RR_TITLE in titles and any(map(few, used)):
        notes.append(FEW)
    odd = [f"{r['design']}/{r['init']}/{r['router']}（{r['nondeterministic']}）" for r in used
           if r.get("nondeterministic") not in (None, "", "0")]
    if odd:
        notes.append("各次執行的結果不一致：" + "、".join(odd)
                     + "。`1` 是 gamer 各次的解答不同，該列是平均值；`!` 開頭的是 scalable-gr 的錯誤。")
    return table(["design", "router", *titles], rows, notes)


def disconnected_notes(comparison):
    """What GAMER and scalable-gr leave disconnected from the weak start, where that is known."""
    lines = []
    for name in ("gamer", "scalable-gr"):
        found = {design if name == "gamer" else f"{design} {router}":
                 num(row, "disconnected_nets")
                 for (design, init, router), row in comparison.rows.items()
                 if init == "weak" and (router == "gamer") == (name == "gamer")}
        known = {label: value for label, value in found.items() if value is not None}
        if not known:
            lines.append(missing(comparison.path, f"{name} 沒有 `weak` 的 disconnected_nets"))
            continue
        left = "、".join(f"{label}（{count(value)} 條）" for label, value in known.items() if value)
        text = f"{name}：有值的 {len(known)} 個組合" + (
            f"中，留下未連通 net 的是 {left}。" if left else "都沒有留下未連通的 net。")
        unknown = [label for label in found if label not in known]
        lines.append(text + (f"沒有值：{'、'.join(unknown)}。" if unknown else ""))
    return bullets(lines)


def _label(row):
    return f"{row['design']}/{row['init']}/{row['router']}"


def xplace_notes(comparison):
    """Whether the evaluator agrees with Xplace on the solutions of GAMER, where that is known."""
    found = {_label(row): row.get("xplace_check") for (_, _, router), row in
             comparison.rows.items() if router == "gamer"}
    known = {label: value for label, value in found.items() if value}
    if not known:
        return bullets([missing(comparison.path, "gamer 沒有 xplace_check 的值")])
    wrong = [f"{label}（{value}）" for label, value in known.items() if value != "ok"]
    unknown = [label for label in found if label not in known]
    return bullets([
        f"evaluator 與 Xplace 自己回報的數字核對：有值的 {len(known)} 個 gamer 組合（各次 timed 與 trace "
        "執行）" + (f"中，不一致的是 {'、'.join(wrong)}。" if wrong else "全部一致。")
        + "一致的條件是 `gr_wl` 與 `vias` 相等，`est_shorts` 的相對誤差不超過 "
        f"{collect.EST_SHORTS_TOLERANCE['rel_tol']:g}，`ovfl_nets` 等於 Xplace 的數加上 "
        "`empty_route_nets`。" + (f"沒有值：{'、'.join(unknown)}。" if unknown else "")])


def xplace_table(comparison):
    """The overflow nets of GAMER by the evaluator and by Xplace, development designs only."""
    rows = [[row["design"], row["init"], *(count(num(row, name)) for name in (
        "ovfl_nets", "ovfl_nets_xplace", "empty_route_nets")), row["xplace_check"]]
        for row in comparison.rows.values()
        if row["router"] == "gamer" and row["design"] in DEV and row.get("xplace_check")]
    return table(["design", "init", "ovfl_nets（evaluator）", "ovfl_nets（Xplace）", "empty_route_nets",
                  "核對"], rows)


def empty_route_notes(comparison):
    """The combinations that leave nets without any route, which only the evaluator counts."""
    found = [row for row in comparison.rows.values() if num(row, "empty_route_nets")]
    if not found:
        return ""
    text = ("留下完全沒有 route 的 net（`empty_route_nets`）的組合：" + "、".join(
        f"{_label(row)}（{count(num(row, 'empty_route_nets'))} 條）" for row in found)
        + "。evaluator 把這種 net 算成 overflow net，Xplace 不算")
    if all(row.get("xplace_check") == "ok" for row in found):
        text += "，所以這些列的 `ovfl_nets` 是 Xplace 的數加上這些 net"
    return bullets([text + "。"])


def score_side_notes(comparison, init):
    """The designs where score and score_excl_pin disagree on which side of GAMER a router is."""
    sides = {}
    for (design, i, router), row in comparison.rows.items():
        if i != init or router not in MAIN[1:]:
            continue
        base = comparison.get(design, init, "gamer")
        plain, without = (divide(num(row, name), num(base, name))
                          for name in ("score", "score_excl_pin"))
        if None not in (plain, without) and (plain - 1) * (without - 1) < 0:
            sides.setdefault(plain < 1, {}).setdefault(design, []).append(router)
    lines = []
    for below, designs in sides.items():
        signs = ("小於", "大於") if below else ("大於", "小於")
        where = "、".join(f"{design}（{', '.join(routers)}）" for design, routers in designs.items())
        lines.append(f"`score / gamer` {signs[0]} 1 而 `score_excl_pin / gamer` {signs[1]} 1：{where}。"
                     "在這些組合上，相對 gamer 是較好或較差，取決於 pin 內的 via 是否計入。")
    return bullets(lines)


def trace_notes(comparison):
    """The combinations where the trace run of GAMER did not repeat the timed solution."""
    found = [row for row in comparison.rows.values() if row["router"] == "gamer"]
    if found and all(num(row, "trace_differs") is None for row in found):
        return bullets([missing(comparison.path, "gamer 沒有 trace_differs 的值")])
    differ = [_label(row) for row in found if num(row, "trace_differs")]
    return bullets([f"gamer 的 trace 執行與 timed 執行得到不同解答的組合：{'、'.join(differ)}。這些組合由 "
                    "trace 算出的指標，描述的不是比較表上的那個解答。"]) if differ else ""


def repetition_notes(comparison):
    """How far the timed runs of a combination are apart in peak memory and in rr_s."""
    if not comparison.rows:
        return ""
    repeated = [row for row in comparison.rows.values() if (num(row, "n_timed") or 0) > 1]
    if not repeated:
        return bullets(["沒有任何組合有 2 次以上的 timed 執行，無法檢查重複執行之間的差異。"])
    lines = [f"重複執行之間的差異：檢查了 {len(repeated)} 個有 2 次以上 timed 執行的組合。"]
    for title, unit, form, names, base, limit in (
            ("GPU 記憶體峰值的（最大 − 最小）/ 最大", "MiB", lambda x: f"{x:,.1f}",
             ("peak_gpu_mb_min", "peak_gpu_mb_max"), lambda row: num(row, "peak_gpu_mb_max"),
             PEAK_SPREAD_LIMIT),
            ("`rr_s` 的（最大 − 最小）/ 中位數", "s", seconds, ("rr_s_min", "rr_s_max"), rr_median,
             RR_SPREAD_LIMIT)):
        spreads, unknown = [], []
        for row in repeated:
            low, high = (num(row, name) for name in names)
            spread = None if None in (low, high) else divide(high - low, base(row))
            if spread is None:
                unknown.append(_label(row))
            else:
                spreads.append((spread, f"{_label(row)}（{form(low)}–{form(high)} {unit}，"
                                        f"{share(spread)}）"))
        if unknown:
            lines.append(missing(comparison.path, f"沒有 {'、'.join(names)} 的值：{'、'.join(unknown)}"))
        if not spreads:
            continue
        largest, where = max(spreads, key=lambda found: found[0])
        wide = [text for spread, text in spreads if spread > limit]
        lines.append(f"{title}：" + (f"最大的是 {where}。" if largest else "各組合都是 0。")
                     + (f"超過 {share(limit)} 的組合：{'、'.join(wide)}。" if wide
                        else f"沒有組合超過 {share(limit)}。"))
    return bullets(lines)


def matrix_keys(comparison, init, designs, routers):
    """The planned combinations, then those of other designs that the file has."""
    others = dict.fromkeys(d for d, i, _ in comparison.rows if i == init and d not in SETS["full"])
    return [(d, init, r) for d in designs for r in routers] + \
        [(d, init, r) for d in others for r in routers if comparison.get(d, init, r)]


def geomean_table(comparison, init):
    """Geometric means over the designs of the ratios against GAMER.

    A design counts for a router when both have an ok timed run, and for a column when both
    values are there and not 0; the others are named.
    """
    names = ["score", "score_excl_pin", "overflow_sum", "est_shorts", "launches_total", "batches",
             "max_batch", "peak_gpu_mb"]
    designs = list(dict.fromkeys(d for d, i, _ in comparison.rows if i == init))
    rows, excluded, unusable = [], {}, {}
    for label, group in (("全部", designs), ("開發集", [d for d in designs if d in DEV]),
                         ("保留集", [d for d in designs if d in HOLDOUT])):
        for router in MAIN[1:]:
            pairs = []
            for design in group:
                pair = [comparison.get(design, init, r) for r in (router, "gamer")]
                if all(num(row, "n_timed") for row in pair):
                    pairs.append(pair)
                elif label == "全部":
                    excluded.setdefault(router, []).append(design)
            if not pairs:
                continue
            speed = _geomean([divide(rr_median(base), rr_median(row)) for row, base in pairs])
            means = []
            for name in names:
                usable = [(num(row, name), num(base, name)) for row, base in pairs
                          if num(row, name) and num(base, name)]
                means.append(_geomean([a / b for a, b in usable]) if usable else None)
                if label == "全部" and len(usable) < len(pairs):
                    unusable[name, router] = [row["design"] for row, base in pairs
                                              if not (num(row, name) and num(base, name))]
            rows.append([label, router, len(pairs),
                         "NA" if speed is None else
                         f"{speed:.2f}×{MARK if any(few(*pair) for pair in pairs) else ''}",
                         *(ratio(value, 4) for value in means)])
    notes = [] if rows else [
        missing(comparison.path, f"沒有 {init} 的 gamer 與 scalable-gr 成對的列")
        if comparison.columns else missing(comparison.path)]
    if any("NA" in row for row in rows):
        notes.append("NA：這一組裡沒有可計入該欄的設計；加速比則是有設計缺少時間。")
    notes += [f"未計入 {router}：{'、'.join(found)}（該 router 或 gamer 沒有成功的 timed run）"
              for router, found in excluded.items()]
    notes += [f"`{name} / gamer` 未計入 {router}：{'、'.join(found)}（該 router 或 gamer 的值是 0 或缺少，"
              "不能取幾何平均；該格只含其餘的設計）" for (name, router), found in unusable.items()]
    if rows:
        notes += definition_notes(names)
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
        rows.append([design, *(f"{value:.2f}" for value in paper), *(seconds(t) for t in times),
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
        notes.append("最後一欄是 `ss` 重繞的 net 數對論文 Table I 的倍數；padding 的批次比值與論文的差異，"
                     "見本章開頭的說明。")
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
    names = dict.fromkeys(name for name, *_ in pairs)
    notes = comparison.gaps([(d, "weak", r) for d in DEV for r in routers], names)
    if rows:
        notes += [*definition_notes(names), RIPUP_NOTE]
    return table(["比值（weak）", *DEV], rows, notes)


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

# Runs of scalable-gr before run_matrix, which have no status.json, below the directory of all
# tags. None: that run was never made.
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
    return dict(result, n_timed=1, rr_s_mean=summary["rr_s"], batches=summary["batches"])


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
    entries = []
    notes = comparison.gaps([(d, "weak", "gamer") for d in DEV]) + \
        order.gaps([(d, "weak", r) for d in DEV for r in settings])
    for design in DEV:
        if gamer := comparison.get(design, "weak", "gamer"):
            entries.append(([design, "GAMER", show(comparison.path)], gamer))
        entries += [([design, label, show(order.path)], row) for router, label in settings.items()
                    if (row := order.get(design, "weak", router))]
    titles = ["ovfl_nets", "disconnected_nets", "score", "score_excl_pin", RR_TITLE, "batches",
              "max_batch"]
    rows, more = _setting_rows(entries, titles)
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
                elif forward.get("score_excl_pin") is None:
                    notes.append(missing(source / "eval.json", "沒有 score_excl_pin"))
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
