"""Chapter 4 of the report (sgr.report): the metrics of the design spec, section 8, as tables.

The values come from the metrics.json that sgr.analyze wrote into the run directories, which are
opened for the development designs only, initial solution weak: ratios and counts from trace_1,
times and rates from the timed runs. See sgr.report_tables for what a table does with a value or
a file that does not exist.
"""
import functools
import statistics

from sgr import analyze
from sgr import report_tables as t
from sgr.report_tables import blocks, bullets, missing, read_json, share, table
from sgr.run_matrix import DEV, read_status

TILE_SIZES = analyze.TILE_SIZES
TAUS = [str(tau) for tau in analyze.TAUS]

NOMINAL_ATTACHMENTS = (
    "GAMER 的 attachment 數是名目值：`nets.csv` 對每條 net 都記 terms − 1，沒有接通的 net 也一樣；它的 "
    "`batches.csv` 對每一批都寫 `valid = 1`，所以不能用來判斷批次裡的 net 是否都接通。")
ONE_TIMED_RUN = "取自 `timed_1/metrics.json` 一次執行，不是各次 timed 執行的中位數。"


# ---- metrics.json --------------------------------------------------------------------------------

class NoFile(Exception):
    """A value cannot be given because the file `path` does not exist.

    `path` is None where the builder of the table reports the gap itself.
    """

    def __init__(self, path):
        super().__init__(str(path))
        self.path = path


class Runs:
    """The analysed runs of the development designs under a tag, initial solution weak."""

    def __init__(self, tag_dir):
        self.tag_dir = tag_dir
        self.metrics = functools.lru_cache(maxsize=None)(self._metrics)
        self.times = functools.lru_cache(maxsize=None)(self._times)

    def directory(self, design, router):
        if design not in DEV:
            raise ValueError(f"{design} is not a development design; its runs are not analysed")
        return self.tag_dir / design / "weak" / router

    def _metrics(self, design, router, mode):
        """metrics.json of the first run of `mode`."""
        path = self.directory(design, router) / f"{mode}_1" / "metrics.json"
        found = read_json(path)
        if found is None:
            raise NoFile(path)
        return found

    def _times(self, design, router):
        """Medians of (rr_s, maze_s, flow_s) over the ok timed runs; None where not recorded."""
        directory = self.directory(design, router)
        summaries = [read_json(path / "summary.json") for path in sorted(directory.glob("timed_*"))
                     if read_status(path).get("status") == "ok"]
        summaries = [summary for summary in summaries if summary]
        if not summaries:
            raise NoFile(directory / "timed_1" / "summary.json")
        columns = zip(*((*analyze._rr_times(s), analyze._flow_s(s)) for s in summaries))
        return [None if None in values else statistics.median(values) for values in columns]


def lookup(metrics, path):
    """(value, None) at `path` of a metrics.json, or (None, reason).

    A step (name, value) of the path selects the entry of a list whose `name` is `value`.
    """
    found = metrics
    for step in path:
        if isinstance(step, tuple):
            inner = next((entry for entry in found if entry.get(step[0]) == step[1]), None)
            reason = None
        else:
            inner = found.get(step)
            reason = found.get(f"{step}_reason") or found.get("rates_reason") or found.get("note")
        if inner is None and "per_axis" in path:
            return None, "trace 沒有這個方向的 sweep 列，或比值的分母是 0"
        if inner is None:
            name = ".".join(str(s[1] if isinstance(s, tuple) else s) for s in path)
            return None, reason or f"metrics.json 的 {name} 是 null 或不存在，沒有註明原因"
        found = inner
    return found, None


def trace(*path):
    return lambda runs, design, router: lookup(runs.metrics(design, router, "trace"), path)


def timed(*path):
    return lambda runs, design, router: lookup(runs.metrics(design, router, "timed"), path)


def metric_table(runs, columns, routers=t.MAIN, bbox=None, extra=None):
    """One row per development design and router.

    columns: (title, format, getter) with getter(runs, design, router) -> (value, reason).
    bbox: getters, or None, for a second row of GAMER, whose A is the bounding box of the net.
    extra: the (design, router) -> texts of columns put before the others, with their titles.
    """
    titles, texts = extra or ([], {})
    rows, gaps, reasons = [], [], {}
    for design in DEV:
        for router in routers:
            variants = [(router, [getter for _, _, getter in columns])]
            if bbox and router == "gamer":
                variants.append(("gamer（A_bbox）", bbox))
            for label, getters in variants:
                values, lost = [], 0
                for (title, form, _), getter in zip(columns, getters):
                    if getter is None:
                        values.append("不適用")
                        continue
                    try:
                        value, reason = getter(runs, design, router)
                    except NoFile as error:
                        gaps += [error.path] if error.path else []
                        values.append("缺")
                        lost += 1
                        continue
                    values.append("NA" if value is None else form(value))
                    if value is None:
                        reasons.setdefault((reason, label), {}).setdefault(title, []).append(design)
                before = texts.get((design, router), ["缺"] * len(titles))
                if lost < len(getters) or (design, router) in texts:
                    rows.append([design, label, *before, *values])
    notes = t.path_gaps(gaps)
    for (reason, label), found in reasons.items():
        where = "全部欄位" if len(found) == len(columns) else "、".join(found)
        designs = "、".join(dict.fromkeys(d for ds in found.values() for d in ds))
        notes.append(f"NA：`{label}`，{where}（{designs}）：{reason}")
    return table(["design", "router", *titles, *(title for title, _, _ in columns)], rows, notes)


def ncu_table(path):
    """L2 hit rate and DRAM bandwidth of the replayed batch of each development design."""
    found, rows, notes = read_json(path), [], []
    if found is None:
        notes.append(missing(path, "L2 命中率與 DRAM 頻寬因此都是 NA"))
        found = {}
    else:
        notes += [missing(path, f"沒有 {design}") for design in DEV if design not in found]
    for design in DEV:
        entry = found.get(design)
        if entry is None:
            continue
        values = [entry.get(name) for name in ("l2_hit_rate", "dram_read_GBps", "dram_write_GBps")]
        why = entry.get("na") or ("ncu.json 沒有註明原因" if None in values else "—")
        rows.append([design, share(values[0]), *map(t.count, values[1:]), why])
    return table(["design", "L2 命中率", "DRAM 讀 (GB/s)", "DRAM 寫 (GB/s)", "NA 的原因"], rows, notes)


# ---- the metrics ---------------------------------------------------------------------------------

def _boxed(*columns):
    """(columns, getters of GAMER's A_bbox row) from (title, format, getter, bbox getter)."""
    return [column[:3] for column in columns], [column[3] for column in columns]


def _minus(getter):
    def value(*args):
        found, reason = getter(*args)
        return (None, reason) if found is None else (1 - found, None)
    return value


def _flow_share(runs, design, router):
    """GAMER's f_flow; for scalable-gr that of GAMER's flow with its R&R stage replaced."""
    if router == "gamer":
        return timed("m06", "f_flow")(runs, design, router)
    gamer_rr, _, flow = runs.times(design, "gamer")
    rr, maze, _ = runs.times(design, router)
    if None in (gamer_rr, flow, rr, maze):
        return None, "summary.json 沒有算 flow_s 需要的時間"
    return maze / (flow - gamer_rr + rr), None


def _sweep_share_bound(runs, design, router):
    """f_maze of the timed run times the share of the sweeps in the steps of the trace run.

    An upper bound of the sweep share of R&R: maze_s holds more than the steps.
    """
    maze, reason = timed("m06", "f_maze")(runs, design, router)
    if maze is None:
        return None, reason
    steps, reason = trace("m06", "sweep_share_of_steps")(runs, design, router)
    return (None, reason) if steps is None else (maze * steps, None)


def _cost_share(runs, design, router):
    """Time to rebuild costs and prefixes over R&R, both of the trace run."""
    cost, reason = trace("m15", "cost_us")(runs, design, router)
    if cost is None:
        return None, reason
    rr, reason = trace("m06", "rr_s")(runs, design, router)
    return (None, reason) if not rr else (cost / 1e6 / rr, None)


def _cost_changed(runs, design, router):
    found, reason = trace("m15", "cost_changed_frac")(runs, design, router)
    if found is None and router == "gamer":
        reason = "GAMER 的 summary.json 不記錄這個值"
    return found, reason


def _per_rr(comparison, name):
    """Column `name` of comparison.csv per second of the median rr_s."""
    def value(runs, design, router):
        row = comparison.get(design, "weak", router)
        if row is None:
            raise NoFile(None)
        found = t.divide(t.num(row, name), t.rr_median(row))
        return found, None if found is not None else f"comparison.csv 沒有 {name} 或 rr_s_median"
    return value


def _m01(src):
    axes = [(f"α（{axis}）", share, trace("m01", "per_axis", axis),
             trace("m01", "bbox", "per_axis", axis)) for axis in ("H", "V", "via")]
    points = [(f"{label} {p}", share, trace("m01", key, p), trace("m01", "bbox", key, p))
              for key, label, ps in (("step", "每步 α", ("p10", "p50", "p90")),
                                     ("batch_initial", "批次初始 α", ("p50",)),
                                     ("batch_final", "批次最後 α", ("p50",))) for p in ps]
    columns, bbox = _boxed(
        ("ΣA/ΣV", share, trace("m01", "alpha"), trace("m01", "alpha_bbox")),
        ("1 − ΣA/ΣV", share, _minus(trace("m01", "alpha")), _minus(trace("m01", "alpha_bbox"))),
        *axes, *points, ("時間加權 α", share, trace("m01", "time_weighted_alpha"),
                         trace("m01", "bbox", "time_weighted_alpha")))
    return metric_table(src.runs, columns, bbox=bbox)


def _same_cap(src):
    rows = t.cap_rows(src.runs_dir)
    names = ["ovfl_nets", "score", t.RR_TITLE, "batches", "max_batch"]
    texts = {key: [t.COLUMNS[name][1](row, None) for name in names] for key, row in rows.items()}
    found = metric_table(Runs(src.runs_dir / "tune_dev"), [
        ("ΣA/ΣV", share, trace("m01", "alpha")),
        ("沒有 owner 的格", share, trace("m03", "no_owner_share")),
        *((f"δ（{axis}）", share, trace("m10", "per_axis", axis)) for axis in ("H", "V", "via"))],
        routers=t.CAPPED, extra=(names, texts))
    return blocks(found, bullets([t.FEW]) if rows else "")


def _m02(src):
    return blocks(
        "γ(B) = ΣA/ΣL(B)：", metric_table(src.runs, [
            (f"γ（B={B}）", share, trace("m02", "per_B", ("B", B), "gamma")) for B in TILE_SIZES]),
        "M03，可跳過的格數比例：", metric_table(src.runs, [
            *((f"1 − ΣL/ΣV（B={B}）", share, trace("m03", "per_B", ("B", B), "skip"))
              for B in TILE_SIZES),
            ("在所有未完成 net 的框外（1 − ΣA/ΣV）", share, _minus(trace("m01", "alpha"))),
            ("沒有 owner 的格", share, trace("m03", "no_owner_share")),
            ("X/V", share, trace("m03", "x_over_v"))]),
        "「框外」比「沒有 owner」多，因為同一批裡已經完成的 net，它們的框仍留在 owner 表裡，"
        "但不再屬於 A。")


def _m04(src):
    columns, bbox = _boxed(*((f"F（τ={100 * float(tau):g}%）", share, trace("m04", tau),
                              trace("m04", "bbox", tau)) for tau in TAUS))
    return metric_table(src.runs, columns, bbox=bbox)


def _m06(src):
    return blocks(metric_table(src.runs, [
        ("f_maze（timed）", share, timed("m06", "f_maze")), ("f_flow（timed）", share, _flow_share),
        ("sweep 占逐步時間（trace）", share, trace("m06", "sweep_share_of_steps")),
        ("sweep 占 R&R 的上限（f_maze × 占逐步時間）", share, _sweep_share_bound),
        ("sweep 占 R&R（trace 實測，分子分母都含量測負擔）", share, trace("m06", "f_sweep"))]),
        "scalable-gr 沒有完整流程的時間，以 GAMER 的流程換掉 R&R 階段計算：`flow_s(sgr) = "
        "flow_s(gamer) − rr_s(gamer) + rr_s(sgr)`，`f_flow = maze_s(sgr) / flow_s(sgr)`；各項都是"
        "同一設計、同一初始解的 timed 各次中位數。",
        "`f_maze`（timed）× `sweep_share_of_steps`（trace）只是 sweep 占 R&R 的上限：`maze_s` 除了 kernel "
        "步驟，還含每批在 host 上的工作（scalable-gr 是下載路徑、commit、連通檢查、建 owner 表、寫 CSV 列），"
        "乘積把這些也當成步驟時間。Amdahl 估算的輸入要用 trace 實測的占比（trace 執行的 `sweep_s / rr_s`）；"
        "它的分子與分母都含量測負擔，所以不等於 timed 執行裡的占比。實測是 NA 的列只有上限可用。")


def _m07(src):
    per = [(f"{word}（MB/{unit}）", lambda x: t.count(x / 1e6), trace("m07", f"{name}_B_per_{key}"))
           for key, unit in (("attachment", "attachment"), ("net", "net"))
           for name, word in (("read", "讀"), ("write", "寫"))]
    return blocks(metric_table(src.runs, [
        ("配置峰值（MiB）", lambda x: t.count(x / 2**20), trace("m07", "peak_alloc_B")), *per,
        ("讀，實際 / dense", share, trace("m07", "touched_over_dense_read")),
        ("寫，實際 / dense", share, trace("m07", "touched_over_dense_write"))]),
        "`ncu` 對每個開發集設計的重播批次（只看 sweep kernel）：",
        ncu_table(src.data_dir / "ncu.json"))


def _m08(src):
    stages = [("rip-up", "ripup"), ("ANBE", "boundary"), ("批次生成", "batching")]
    return blocks(metric_table(src.runs, [
        *((f"{word}（s）", t.seconds, timed("m08", f"{name}_s")) for word, name in stages),
        ("`belong` 建表（s）", lambda x: t.seconds(x / 1e6), timed("m08", "list_us")),
        *((f"{word} / R&R", share, timed("m08", f"{name}_share"))
          for word, name in (*stages, ("`belong` 建表", "list")))]),
        "active 清單的建立、更新與模式切換：NA，dense 版本沒有 active 清單。")


def _m09(src):
    keys = [(design, "weak", router) for design in DEV for router in t.MAIN]
    return t.comparison_table(src.comparison, keys, [
        "gr_wl", "vias", "ovfl_nets", "overflow_sum", "est_shorts", "disconnected_nets", "score",
        "score_excl_pin"])


def _m10(src):
    return metric_table(src.runs, [
        ("δ = ΣD/ΣA", share, trace("m10", "delta")),
        *((f"δ（{axis}）", share, trace("m10", "per_axis", axis)) for axis in ("H", "V", "via")),
        ("框內 δ（只有 GAMER 另外記）", share, lambda runs, design, router: (
            trace("m10", "delta_bbox") if router == "gamer" else trace("m10", "delta"))(
                runs, design, router))])


def _m11(src):
    return metric_table(src.runs, [
        (f"{axis} {title}", form, trace("m11", ("axis", axis), name)) for axis in ("H", "V")
        for title, form, name in (("段數", t.count, "runs"), ("P10", t.count, "p10"),
                                  ("P50", t.count, "p50"), ("P90", t.count, "p90"),
                                  ("長度 < 32", share, "frac_lt32"))])


def _m12(src):
    return metric_table(src.runs, [
        ("最後 10% net 的時間占比", share, trace("m12", "tail_time_share")),
        *((f"每條 net 的 attachment {p}", t.count, trace("m12", "attachments_per_net", p))
          for p in ("mean", "p50", "p90", "max"))])


def _m13(src):
    return metric_table(src.runs, [(f"J {p}", t.count, trace("m13", p))
                                   for p in ("mean", "p10", "p50", "p90")])


def _m14(src):
    return metric_table(src.runs, [
        (f"{word}（B={B}）", share, trace("m14", ("B", B), name))
        for name, word in (("beta", "β"), ("beta_w", "βw")) for B in TILE_SIZES])


def _m15(src):
    return metric_table(src.runs, [
        ("cost version 數", t.count, trace("m15", "cost_versions")),
        ("sweep 數", t.count, trace("m15", "sweeps")),
        ("每個 version 的 sweep 數，平均", t.count, trace("m15", "sweeps_per_version", "mean")),
        ("P50", t.count, trace("m15", "sweeps_per_version", "p50")),
        ("P90", t.count, trace("m15", "sweeps_per_version", "p90")),
        ("成本與 prefix 重建 / R&R（trace）", share, _cost_share),
        ("相鄰批次間成本改變的邊", share, _cost_changed)])


def _m18(src):
    keys = [(design, "weak", router) for design in DEV for router in t.MAIN]
    return blocks(metric_table(src.runs, [
        ("attachments / rr_s", t.count, _per_rr(src.comparison, "attachments")),
        ("nets / rr_s", t.count, _per_rr(src.comparison, "nets_rerouted")),
        ("attachments/s（批次時間）", t.count, timed("m18", "attachments_per_s")),
        ("nets/s（批次時間）", t.count, timed("m18", "nets_per_s")),
        ("批次延遲 P50（ms）", lambda x: t.count(x / 1e3), timed("m18", "batch_wall_us_p50")),
        ("批次延遲 P95（ms）", lambda x: t.count(x / 1e3), timed("m18", "batch_wall_us_p95"))]),
        bullets(src.comparison.gaps(keys, ["attachments", "nets_rerouted", "rr_s_median"])))


# (heading, coverage in spec section 8, builder, how it is obtained, limits or the spec's reason)
METRICS = [
    ("M01 α(t)", "有", _m01, "trace 的逐步 A/V；比值一律是總和相除。",
     "GAMER 的粗網格 sweep 沒有搜尋範圍，照定義 A = V；`gamer（A_bbox）` 列改用 net 的 bounding box。"
     "GAMER 的 V 是每條 net 一張粗網格，scalable-gr 的 V 是整批共用的細網格，兩者的比值可以並列，"
     "ΣV 不能直接相比。"),
    ("批次上限相同時的比較（weak）", None, _same_cap,
     "tag `tune_dev`：凍結的參數，`ss_cap100` 與 `full_cap100` 的每批上限和 GAMER 一樣是 100；"
     "`timed` 與 `trace` 各跑一次。",
     "只跑一次，`rr_s` 沒有離散程度；`ovfl_nets` 對批次順序與大小敏感（第 2 章）。"),
    ("M02 γ(t,B)、M03 可跳過的格數", "有", _m02,
     "由每條 net 的擴張邊界離線算 L(B)，不看 kernel 做了什麼。",
     "GAMER 的 trace 沒有擴張邊界，所以沒有 γ 與 L(B)。scalable-gr 的 via 列，X 是每個 (x, y) 檢查一次"
     " owner，GAMER 則是 X = V，因此 X/V 只能在同一個 router 內比較。可跳過的比例不是時間加速。"),
    ("M04 F(τ)", "有", _m04, "trace 的逐步時間中，α ≤ τ 的 sweep 步驟所占的比例。",
     "trace 每步都同步，時間只能當占比。分母只有 sweep 列（H、V、via）的時間；指標文件的定義是全部步驟的"
     "時間。GAMER 的 A = V，所以 F 是 0，要看 `gamer（A_bbox）` 列。"),
    ("M05 ΔT", "無", None, None, "需要 active 版本；本輪只交付批次存檔與重播。"),
    ("M06 可替換時間比例 f", "有", _m06, "時間來自 timed 執行，逐步占比來自 trace。",
     "trace 把 H 與 V sweep 分成兩個各自同步的 launch，所以 sweep 占比偏高。GAMER 的逐步時間不含"
     f"計數用的 kernel。`f_maze` 與 gamer 的 `f_flow` {ONE_TIMED_RUN}"),
    ("M07 記憶體流量", "部分", _m07,
     "配置峰值來自 trace 執行的 `batches.csv`（timed 的峰值在第 2 章）；讀寫量用各 kernel 存取的陣列大小"
     "估算；L2 命中率與頻寬只對重播批次用 `ncu` 取樣。",
     "讀寫量是模型估計，不是量測，也沒有計入快取。GAMER 沒有這項估計。`ncu` 取不到就填 NA。"
     "配置峰值的範圍不同：GAMER 的是整個 router，scalable-gr 的是 R&R engine。"),
    ("M08 排程成本", "部分", _m08, "timed 執行的階段計時。",
     "active 清單相關的項目填 NA。GAMER 沒有擴張邊界的階段，也不記錄清單時間。這張表"
     f"{ONE_TIMED_RUN}"),
    ("M09 品質與正確性", "有", _m09, "兩個 router 的解答都交給同一支 evaluator，數字取自 `comparison.csv`。",
     "score 不是官方 ISPD24 evaluator。逐格的正確性檢查見第 3 章第 1、2、5 項。"),
    ("M10 更新率 δ", "有", _m10, "A > 0 的 sweep 列的 ΣD/ΣA。",
     "GAMER 的 A 是整張粗網格，和 scalable-gr 比較時要看「框內 δ」：GAMER 是框內的 D 除以 `A_bbox`，"
     "scalable-gr 的 A 本來就是框內。"),
    ("M11 連續段", "有", _m11, "由擴張邊界統計各方向的段數與長度分布。",
     "GAMER 的 trace 沒有擴張邊界，所以沒有這一項。"),
    ("M12 批次拖尾", "有", _m12,
     "未完成的 net 不多於該批 10%（無條件進位）的步驟，占全部步驟時間的比例；每步未完成的 net "
     "數畫在第 5 章的 `alignment` 圖。",
     "GAMER 同批的 net 循序執行，它的拖尾和 scalable-gr 的意義不同。只有少數 net 的批次，整批都算拖尾。"
     f"{NOMINAL_ATTACHMENTS}"),
    ("M13 平行工作供給", "只記 J", _m13, "每次 sweep 可獨立派發的任務數 J。",
     "本輪只記 J，不量核心使用率。GAMER 出廠狀態是循序執行，並沒有用到這些平行度。"),
    ("M14 跨 tile 比率 β、βw", "有", _m14, "由擴張邊界離線算，工作量取每條 net 各步 A 的累加。",
     "GAMER 的 trace 沒有擴張邊界，所以沒有這一項。"),
    ("M15 資料重用", "部分", _m15, "trace 中同一個 cost version 的 sweep 數，以及重建成本的時間占比。",
     "只有每個 cost version 的輪數、重建時間與改變的邊比例；讀入次數沒有量。重建時間取自 trace 執行，"
     "所以只列占比，不列絕對時間；分母是同一次 trace 的 R&R 時間，含量測負擔，所以占比偏低。"),
    ("M16 SRAM 可容納程度、M17 NoC 成本", "無", None, None, "TT 專用；本輪都在 GPU 上執行。"),
    ("M18 有效吞吐量", "有", _m18,
     "前兩欄用 `comparison.csv` 的總數除以 `rr_s` 中位數。兩個 router 可以直接比較的是 `nets / rr_s`；"
     "`attachments / rr_s` 的 GAMER 值用的是名目的 attachment 數（見限制）。其餘來自 timed 執行的 "
     "`batches.csv`。",
     "GAMER 的 timed 執行沒有 `batches.csv`，所以沒有批次時間的數字。trace 的時間含量測負擔，不引用。"
     f"後四欄（批次時間與延遲）{ONE_TIMED_RUN}{NOMINAL_ATTACHMENTS}"),
]
