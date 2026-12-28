"""The metrics of Active-Region-Routing-Validation-Metrics.md from the trace of one run.

python -m sgr.analyze --run RUN_DIR [--plots]     writes RUN_DIR/metrics.json and the plots

RUN_DIR is a directory of sgr.run_matrix whose status.json says ok; --allow-unverified takes a
directory without a status.json. Hold-out designs are refused unless --allow-holdout is given.
Exit code 2 for a refused directory.

Sweep rows are the rows of steps.csv with axis H, V or via. Aggregate ratios are ratios of sums.
step_us of a trace run is good for shares within that run only, not as absolute time.
"""
import argparse
import json
import math
import pathlib
import sys

import numpy as np
import pandas as pd

from sgr import snapio
from sgr.run_matrix import HOLDOUT, SNAPS
from sgr.trace_check import BATCH_COLUMNS, STEP_COLUMNS

TILE_SIZES = (16, 32, 64, 128, 256)
TAUS = (0.01, 0.05, 0.10, 0.25, 0.50)
AXES = ("H", "V", "via")
BOX = ["elx", "ely", "eux", "euy"]

# The columns that are read, with compact types; a GAMER trace has tens of millions of rows.
# Counts that may be NA and can exceed 2^24 need float64.
_STEP_TYPES = {
    "rr": "int16", "batch": "int32", "attach": "int32",
    "axis": pd.CategoricalDtype([*AXES, "reset", "commit"]), "cost_version": "int32",
    "V": "float64", "A": "float64", "X": "float64", "D": "float64",
    "unfinished_nets": "int32", "ready_tasks": "int32", "step_us": "float64",
    "net": "float32", "A_bbox": "float64", "D_in_bbox": "float32", "batch_unfinished": "float32",
}
_NET_TYPES = {
    "rr": "int16", "batch": "int32", "net": "int32", **{name: "float32" for name in BOX},
    "attachments": "int32", "finish_attach": "int32",
}
_X_NOTE = ("X of a via row of a scalable-gr trace is one owner check per (x, y) stack, not V; "
           "GAMER has X = V. Compare X ratios within one router only.")


class Refused(Exception):
    """The run directory is not analysed."""


# ---- steps -------------------------------------------------------------------------------------

def sweep_rows(steps):
    """The rows of the searching steps; `steps` itself when it has no other row."""
    keep = steps["axis"].isin(AXES)
    return steps if keep.all() else steps[keep]


def _divide(a, b):
    return a / b if b else math.nan


def alpha(steps):
    """A / V per row; NaN where V is 0 or NA."""
    return steps["A"] / steps["V"].where(steps["V"] != 0)


def _percentiles(values):
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if not values.size:
        return dict(p10=math.nan, p50=math.nan, p90=math.nan, mean=math.nan)
    p10, p50, p90 = np.percentile(values, [10, 50, 90])
    return dict(p10=p10, p50=p50, p90=p90, mean=values.mean())


def _batch_keys(table):
    return table["rr"].to_numpy(np.int64) * 2**32 + table["batch"].to_numpy(np.int64)


def _alpha_stats(sweeps, column):
    """Sums, and the distribution over attachment steps and over the two ends of the batches."""
    # a step is a run of rows of one attachment; a GAMER trace has them per net
    keys = [sweeps[name].to_numpy() for name in ("rr", "batch", "attach")]
    if "net" in sweeps:
        keys.append(np.nan_to_num(sweeps["net"].to_numpy(), nan=-1.0))
    new = np.zeros(len(sweeps), dtype=bool)
    new[:1] = True
    for key in keys:
        new[1:] |= key[1:] != key[:-1]
    step = np.cumsum(new) - 1
    a = np.bincount(step, sweeps[column].to_numpy(float))
    v = np.bincount(step, sweeps["V"].to_numpy(float))
    per_step = pd.DataFrame(dict(batch=_batch_keys(sweeps)[new], A=a,
                                 alpha=a / np.where(v == 0, np.nan, v)))
    first = per_step.groupby("batch", sort=False)["alpha"].first()
    last = per_step[per_step["A"] > 0].groupby("batch", sort=False)["alpha"].last()

    ratio = sweeps[column] / sweeps["V"].where(sweeps["V"] != 0)
    time = sweeps["step_us"].where(ratio.notna())
    out = dict(step=_percentiles(per_step["alpha"]), batch_initial=_percentiles(first),
               batch_final=_percentiles(last),
               time_weighted_alpha=_divide((ratio * time).sum(), time.sum()),
               per_axis={})
    for axis in AXES:
        rows = sweeps["axis"] == axis
        if rows.any():
            out["per_axis"][axis] = _divide(sweeps.loc[rows, column].sum(),
                                            sweeps.loc[rows, "V"].sum())
    return out


def m01_alpha_summary(steps):
    """Active ratio; alpha_bbox / bbox are the same of A_bbox (GAMER, whose A is V)."""
    sweeps = sweep_rows(steps)
    total = sweeps["V"].sum()
    out = dict(sum_A=sweeps["A"].sum(), sum_V=total, alpha=_divide(sweeps["A"].sum(), total),
               **_alpha_stats(sweeps, "A"))
    if "A_bbox" in sweeps and sweeps["A_bbox"].notna().any():
        out["alpha_bbox"] = _divide(sweeps["A_bbox"].sum(), total)
        out["bbox"] = _alpha_stats(sweeps, "A_bbox")
    return out


def m04_F(steps, column="A"):
    """{tau: share of the sweep time in steps with alpha <= tau}."""
    sweeps = sweep_rows(steps)
    ratio = (sweeps[column] / sweeps["V"].where(sweeps["V"] != 0)).to_numpy(float)
    time = sweeps["step_us"].to_numpy(float)
    total = time.sum()
    return {tau: _divide(time[ratio <= tau].sum(), total) for tau in TAUS}


# ---- boxes -------------------------------------------------------------------------------------

def has_boxes(nets):
    return nets is not None and all(name in nets for name in BOX) and bool(nets["elx"].notna().any())


def _layers(grid, axis):
    if axis == "via":
        return grid["L"]
    return sum((((l & 1) ^ grid["m1dir"]) == 1) == (axis == "V") for l in range(1, grid["L"]))


def _row_layers(sweeps, grid):
    axis = sweeps["axis"].astype(str).to_numpy()
    out = np.zeros(len(sweeps), dtype=np.int64)
    for name in AXES:
        out[axis == name] = _layers(grid, name)
    return out


class _Lookup:
    """Sums of `value` over the entries of one group whose `level` is at least, or at most, a bound."""

    def __init__(self, group, level, value):
        self.groups = np.unique(group)
        self.span = int(level.max(initial=0)) + 2
        keys = np.searchsorted(self.groups, group) * self.span + level
        order = np.argsort(keys, kind="stable")
        self.keys = keys[order]
        self.sums = np.concatenate([[0], np.cumsum(value[order])])

    def _start(self, group, level):
        """(known group, position of (group, level), its code) for each query."""
        code = np.searchsorted(self.groups, group)
        known = code < len(self.groups)
        known[known] = self.groups[code[known]] == group[known]
        position = np.searchsorted(self.keys, code * self.span + np.clip(level, 0, self.span - 1))
        return known, position, code

    def at_least(self, group, level):
        known, start, code = self._start(group, level)
        end = np.searchsorted(self.keys, (code + 1) * self.span)
        return np.where(known, self.sums[end] - self.sums[start], 0)

    def at_most(self, group, level):
        known, end, code = self._start(group, level + 1)
        start = np.searchsorted(self.keys, code * self.span)
        return np.where(known, self.sums[end] - self.sums[start], 0)


def _areas(nets):
    lx, ly, ux, uy = (nets[name].to_numpy(np.int64) for name in BOX)
    return (ux - lx + 1) * (uy - ly + 1)


class _Tiles:
    """The B x B tiles under the eboxes. A tile is in L as long as one of its nets is unfinished."""

    def __init__(self, nets, grid, B):
        lx, ly, ux, uy = (nets[name].to_numpy(np.int64) // B for name in BOX)
        width = ux - lx + 1
        counts = width * (uy - ly + 1)
        net = np.repeat(np.arange(len(nets)), counts)
        offset = np.arange(len(net)) - np.repeat(np.cumsum(counts) - counts, counts)
        tx = lx[net] + offset % width[net]
        ty = ly[net] + offset // width[net]
        self.crossing = counts > 1
        tiles = pd.DataFrame(dict(batch=_batch_keys(nets)[net], tx=tx, ty=ty,
                                  finish=nets["finish_attach"].to_numpy(np.int64)[net]))
        tiles = tiles.groupby(["batch", "tx", "ty"], sort=False, as_index=False)["finish"].max()
        tx, ty = tiles["tx"].to_numpy(), tiles["ty"].to_numpy()
        # clipped to the map
        area = ((np.minimum((tx + 1) * B, grid["X"]) - tx * B)
                * (np.minimum((ty + 1) * B, grid["Y"]) - ty * B))
        self.lookup = _Lookup(tiles["batch"].to_numpy(), tiles["finish"].to_numpy(), area)


def tile_L(nets, steps, grid, B):
    """L(B) of every sweep row: tiles under the unfinished eboxes times the layers of its axis."""
    sweeps = sweep_rows(steps)
    area = _Tiles(nets, grid, B).lookup.at_least(_batch_keys(sweeps),
                                                 sweeps["attach"].to_numpy(np.int64))
    return pd.Series(area * _row_layers(sweeps, grid), index=sweeps.index)


def check_boxes(nets, steps, grid):
    """Whether the eboxes, the grid and finish_attach give column A back, and the grid column V.

    A does not depend on the size of the map, which clips L, so V is what checks X and Y.
    """
    sweeps = sweep_rows(steps)
    layers = _row_layers(sweeps, grid)
    if not np.array_equal(layers * (grid["X"] * grid["Y"]), sweeps["V"].to_numpy(float)):
        return False
    lookup = _Lookup(_batch_keys(nets), nets["finish_attach"].to_numpy(np.int64), _areas(nets))
    area = lookup.at_least(_batch_keys(sweeps), sweeps["attach"].to_numpy(np.int64))
    return bool(np.array_equal(area * layers, sweeps["A"].to_numpy(float)))


def owned_volume(nets, steps, grid):
    """Sum over sweep rows of the cells with an owner: eboxes of all nets of the batch."""
    sweeps = sweep_rows(steps)
    lookup = _Lookup(_batch_keys(nets), np.zeros(len(nets), dtype=np.int64), _areas(nets))
    area = lookup.at_least(_batch_keys(sweeps), np.zeros(len(sweeps), dtype=np.int64))
    return int((area * _row_layers(sweeps, grid)).sum())


def m02_m03(steps, nets, grid, sizes=TILE_SIZES):
    """Per tile size B: gamma = sum A / sum L and skip = 1 - sum L / sum V; None without eboxes."""
    if not has_boxes(nets):
        return None
    sweeps = sweep_rows(steps)
    A, V = sweeps["A"].sum(), sweeps["V"].sum()
    rows = []
    for B in sizes:
        L = tile_L(nets, sweeps, grid, B).sum()
        rows.append(dict(B=B, sum_A=A, sum_L=L, sum_V=V, gamma=_divide(A, L),
                         skip=1 - _divide(L, V)))
    return pd.DataFrame(rows)


def m10_delta(steps):
    """sum D / sum A over the sweep rows with A > 0; delta_bbox is D_in_bbox / A_bbox."""
    sweeps = sweep_rows(steps)

    def ratio(table, d, a):
        rows = table[a] > 0
        return _divide(table.loc[rows, d].sum(), table.loc[rows, a].sum())

    out = dict(delta=ratio(sweeps, "D", "A"), per_axis={})
    for axis in AXES:
        rows = sweeps[sweeps["axis"] == axis]
        if len(rows):
            out["per_axis"][axis] = ratio(rows, "D", "A")
    if "D_in_bbox" in sweeps and sweeps["D_in_bbox"].notna().any():
        out["delta_bbox"] = ratio(sweeps, "D_in_bbox", "A_bbox")
    return out


def _weighted_percentile(values, weights, q):
    """The smallest value at or below which lies the share q of the weight."""
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(weights[order])
    return values[order][np.searchsorted(cumulative, q * cumulative[-1])]


def m11_runs(nets, grid):
    """Per direction, the segments of the eboxes: a box row (H) or column (V) on each layer."""
    if not has_boxes(nets):
        return None
    width = (nets["eux"] - nets["elx"] + 1).to_numpy(np.int64)
    height = (nets["euy"] - nets["ely"] + 1).to_numpy(np.int64)
    rows = []
    for axis, length, count in (("H", width, height), ("V", height, width)):
        count = count * _layers(grid, axis)
        total = count.sum()
        row = dict(axis=axis, runs=total)
        for name, q in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9)):
            row[name] = _weighted_percentile(length, count, q) if total else math.nan
        row["frac_lt32"] = _divide(count[length < 32].sum(), total)
        rows.append(row)
    return pd.DataFrame(rows)


def m14_beta(nets, steps, grid, sizes=TILE_SIZES):
    """beta: share of nets whose ebox crosses tiles; beta_w: their share of the sum of A."""
    if not has_boxes(nets):
        return None
    sweeps = sweep_rows(steps)
    # a net works ebox area x layers in every sweep of its batch up to finish_attach
    layers = _Lookup(_batch_keys(sweeps), sweeps["attach"].to_numpy(np.int64),
                     _row_layers(sweeps, grid))
    work = _areas(nets) * layers.at_most(_batch_keys(nets),
                                         nets["finish_attach"].to_numpy(np.int64))
    rows = []
    for B in sizes:
        crossing = _Tiles(nets, grid, B).crossing
        rows.append(dict(B=B, beta=_divide(crossing.sum(), len(nets)),
                         beta_w=_divide(work[crossing].sum(), work.sum())))
    return pd.DataFrame(rows)


# ---- times, traffic and scheduling ---------------------------------------------------------------

def _rr_times(summary):
    """(rr_s, maze_s) of a run, None where the summary lacks the terms."""
    if "rr_s" in summary:
        return summary["rr_s"], summary.get("maze_s")
    # GAMER: iter_sec[0] is pattern routing
    return (sum(summary.get("iter_sec", [])[1:]) or None,
            sum(summary["mr_sec"]) if "mr_sec" in summary else None)


def m06_f(steps, summary, flow_s):
    """Share of the part to be replaced: maze stage over R&R (f_maze) and over the flow
    (f_flow), and the sweeps over the step time (sweep_share_of_steps) and over R&R (f_sweep).

    All times are of one run. steps is None for a timed run, which has no steps.csv. A value
    that the run cannot give is None with a "<name>_reason".
    """
    mode = "timed" if steps is None else summary.get("mode", "trace")
    rr, maze = _rr_times(summary)
    out = dict(mode=mode, f_maze=None if maze is None or not rr else maze / rr,
               f_flow=None if maze is None or not flow_s else maze / flow_s,
               sweep_share_of_steps=None, f_sweep=None,
               sweep_s=None, maze_s=maze, rr_s=rr, flow_s=flow_s)
    if out["f_maze"] is None:
        out["f_maze_reason"] = "summary.json has no maze and R&R times"
    if out["f_flow"] is None:
        out["f_flow_reason"] = "summary.json has no time of the whole flow (--flow-s)"
    if steps is None:
        out["sweep_share_of_steps_reason"] = out["f_sweep_reason"] = \
            "a timed run has no steps.csv"
    else:
        sweep = sweep_rows(steps)["step_us"].sum()
        total = steps["step_us"].sum()
        out["sweep_s"] = sweep / 1e6
        if total:
            out["sweep_share_of_steps"] = sweep / total
        else:
            out["sweep_share_of_steps_reason"] = "no step rows"
        if "rr_s" not in summary:  # GAMER
            out["f_sweep_reason"] = ("step_us of GAMER excludes its counting kernel, while rr_s "
                                     "includes it")
        elif rr:
            out["f_sweep"] = sweep / 1e6 / rr
        else:
            out["f_sweep_reason"] = "summary.json has no R&R time"
    if mode == "trace":
        out["note"] = ("The times of a trace run include the instrumentation: take f_maze and "
                       "f_flow from a timed run of the same combination. The sweep share of R&R "
                       "is f_sweep of the trace run, measured with the instrumentation in both "
                       "sweep_s and rr_s. f_maze (timed) x sweep_share_of_steps (trace) is only an "
                       "upper bound of it: maze_s also holds the host work of each batch (in "
                       "scalable-gr the path download, commit, connectivity check, owner map and "
                       "CSV rows), which the product counts as step time.")
    return out


def _column_sum(table, name):
    return table[name].sum(min_count=1) if name in table else math.nan


def m07_memory(batches, summary):
    """Peak allocation and the traffic estimates (NaN where the run has none)."""
    out = dict(peak_alloc_B=batches["peak_alloc_B"].max())
    attachments, nets = batches["attachments"].sum(), batches["nets"].sum()
    for name, column in (("read", "dram_read_B"), ("write", "dram_write_B")):
        touched = _column_sum(batches, column)
        dense = _column_sum(batches, f"dram_{name}_dense_B")
        out[column] = touched
        out[f"dram_{name}_dense_B"] = dense
        out[f"touched_over_dense_{name}"] = _divide(touched, dense)
        for kind, value in (("", touched), ("dense_", dense)):
            out[f"{kind}{name}_B_per_attachment"] = _divide(value, attachments)
            out[f"{kind}{name}_B_per_net"] = _divide(value, nets)
    model = summary.get("traffic_model")
    if model:
        out["traffic_model_basis"] = model["basis"]
        out["traffic_model"] = "model estimates, not measured; see traffic_model in summary.json"
    elif np.isnan(out["dram_read_B"]):
        out["note"] = "no traffic estimate: GAMER traces and timed runs have none"
    return out


def m08_sched(batches, summary):
    """Host scheduling times and their share of R&R."""
    if "rr_s" in summary:
        out = {name: summary.get(name) for name in ("ripup_s", "boundary_s", "batching_s")}
    else:  # GAMER has no boundary stage, and records no list time
        out = dict(ripup_s=sum(summary["ripup_sec"]) if "ripup_sec" in summary else None,
                   boundary_s=None,
                   batching_s=sum(summary["batch_gen_sec"]) if "batch_gen_sec" in summary else None)
    out["list_us"] = _column_sum(batches, "list_us")
    rr = _rr_times(summary)[0]
    for name, seconds in (("ripup", out["ripup_s"]), ("boundary", out["boundary_s"]),
                          ("batching", out["batching_s"]), ("list", out["list_us"] / 1e6)):
        out[f"{name}_share"] = None if seconds is None or not rr else seconds / rr
    out["rr_s"] = rr
    if "rr_s" not in summary:
        out["note"] = "GAMER records no list_us and no boundary stage"
    return out


def unfinished_column(steps):
    """The column with the unfinished nets of the batch.

    It is batch_unfinished where there is one: GAMER writes 1 into unfinished_nets.
    """
    if "batch_unfinished" in steps and steps["batch_unfinished"].notna().any():
        return "batch_unfinished"
    return "unfinished_nets"


def m12_tail(steps, nets):
    """Share of step time with at most ceil(10 %) of the batch's nets unfinished."""
    column = unfinished_column(steps)
    sizes = pd.Series(_batch_keys(nets)).value_counts(sort=False)
    batch_size = sizes.reindex(_batch_keys(steps)).to_numpy(float)
    # integer ceil(n / 10): 0.1 * n in floating point rounds some multiples of ten up
    tail = steps[column].to_numpy(float) <= np.floor((batch_size + 9) / 10)
    time = steps["step_us"].to_numpy(float)
    attachments = nets["attachments"].to_numpy(float)
    return dict(tail_time_share=_divide(time[tail].sum(), time.sum()), tail_step_us=time[tail].sum(),
                total_step_us=time.sum(),
                attachments_per_net=dict(_percentiles(attachments),
                                         max=attachments.max() if attachments.size else math.nan))


def m13_J(steps):
    """Independently dispatchable tasks per sweep."""
    return _percentiles(sweep_rows(steps)["ready_tasks"])


def m15_reuse(steps, summary):
    """Sweeps that share one cost version, and what a new version costs."""
    sweeps = sweep_rows(steps)
    counts = sweeps.groupby("cost_version", sort=False).size()
    cost_us = summary.get("cost_us")
    if cost_us is None and "cost_sec" in summary:
        cost_us = sum(summary["cost_sec"]) * 1e6
    return dict(cost_versions=len(counts), sweeps=len(sweeps),
                sweeps_per_version=_percentiles(counts), cost_us=cost_us,
                cost_changed_frac=summary.get("cost_changed_frac"))


def m18_throughput(batches, summary, steps=None):
    """Attachments and nets per second of batch wall time; sum_X needs `steps`.

    batches is None for a run without batches.csv, which has only design_rr_s.
    """
    out = dict(attachments_per_s=None, nets_per_s=None, batch_wall_us_p50=None,
               batch_wall_us_p95=None, design_rr_s=_rr_times(summary)[0])
    if batches is None:
        out["rates_reason"] = "no batches.csv"
    else:
        seconds = batches["wall_us"].sum() / 1e6
        out.update(attachments_per_s=_divide(batches["attachments"].sum(), seconds),
                   nets_per_s=_divide(batches["nets"].sum(), seconds),
                   batch_wall_us_p50=batches["wall_us"].quantile(0.5),
                   batch_wall_us_p95=batches["wall_us"].quantile(0.95))
    if steps is not None:
        out["sum_X"] = sweep_rows(steps)["X"].sum()
        out["x_note"] = _X_NOTE
    return out


# ---- a run directory -----------------------------------------------------------------------------

def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path, types=None, first_columns=()):
    with open(path, encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split(",")
    if header[:len(first_columns)] != list(first_columns):
        raise ValueError(f"{path}: the first columns are not {','.join(first_columns)}")
    if types is None:
        return pd.read_csv(path)
    types = {name: kind for name, kind in types.items() if name in header}
    return pd.read_csv(path, usecols=list(types), dtype=types)


def check_run(run_dir, allow_holdout=False, allow_unverified=False):
    """The summary of a run that may be analysed; raises Refused otherwise."""
    run_dir = pathlib.Path(run_dir)
    status = run_dir / "status.json"
    if status.is_file():
        found = _read_json(status).get("status")
        if found != "ok":
            raise Refused(f"{run_dir}: status.json says {found}, not ok")
    elif not allow_unverified:
        raise Refused(f"{run_dir}: no status.json (--allow-unverified for a hand-made run)")
    if not (run_dir / "summary.json").is_file():
        raise Refused(f"{run_dir}: no summary.json")
    summary = _read_json(run_dir / "summary.json")
    if summary["design"] in HOLDOUT and not allow_holdout:
        raise Refused(f"{run_dir}: {summary['design']} is a hold-out design, which is not analysed "
                      "in this round (--allow-holdout overrides)")
    return summary


def find_grid(summary):
    """{L, X, Y, m1dir} of the design, or None.

    GAMER's summary has the dimensions (and no m1dir, which only box metrics need); the summary
    of scalable-gr has none, so they come from a snapshot of the design.
    """
    if all(name in summary for name in ("L", "X", "Y", "m1dir")):
        return {name: summary[name] for name in ("L", "X", "Y", "m1dir")}
    if "grid_x" in summary:
        return dict(L=summary["layers"], X=summary["grid_x"], Y=summary["grid_y"], m1dir=None)
    for path in sorted(SNAPS.glob(f"{summary['design']}.*.snap")):
        meta = snapio.read_meta(path)
        return {name: int(meta[name]) for name in ("L", "X", "Y", "m1dir")}
    return None


_loaded = (None, None)  # one run is kept, so that the plots do not read a large trace again


def load_run(run_dir, **allow):
    """(summary, steps, batches, nets) of a run directory; see check_run for `allow`.

    A file that the run does not have is None: timed runs have no steps.csv, and those of
    GAMER have no CSV file at all.
    """
    global _loaded
    summary = check_run(run_dir, **allow)
    run_dir = pathlib.Path(run_dir).resolve()
    paths = [run_dir / name for name in ("steps.csv", "batches.csv", "nets.csv")]
    key = tuple((p, p.stat().st_mtime_ns, p.stat().st_size) for p in paths if p.is_file())
    if _loaded[0] != key:
        _loaded = (None, None)  # free the previous one first
        steps = (_read_csv(paths[0], _STEP_TYPES, STEP_COLUMNS) if paths[0].is_file() else None)
        batches = (_read_csv(paths[1], first_columns=BATCH_COLUMNS) if paths[1].is_file()
                   else None)
        nets = _read_csv(paths[2], _NET_TYPES) if paths[2].is_file() else None
        _loaded = (key, (steps, batches, nets))
    return (summary, *_loaded[1])


def router_of(summary):
    return summary.get("variant", "gamer")


def _json_value(value):
    """`value` with plain Python types and None for NaN, for strict JSON."""
    if isinstance(value, pd.DataFrame):
        value = value.to_dict("records")
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        if value.is_integer() and abs(value) >= 2**24:  # sums of counts
            return int(value)
    return value


def analyze_run(run_dir, flow_s=None, **allow):
    """All metrics of a run as a dict, also written to run_dir/metrics.json."""
    summary, steps, batches, nets = load_run(run_dir, **allow)
    router = router_of(summary)
    gamer = router == "gamer"
    out = dict(design=summary["design"], router=router,
               mode=summary.get("mode", "timed" if steps is None else "trace"),
               rows=dict(steps=0 if steps is None else len(steps),
                         batches=None if batches is None else len(batches),
                         nets=None if nets is None else len(nets)))

    def missing(key, reason):
        out[key], out[f"{key}_reason"] = None, reason

    sweeps = None if steps is None else sweep_rows(steps)
    no_steps = ("no steps.csv: a timed run has none" if steps is None else
                "no sweep rows in steps.csv: no net was rerouted" if not len(sweeps) else None)

    # metrics of the sweep rows alone
    if no_steps:
        for key in ("m01", "m04", "m10", "m12", "m13", "m15"):
            missing(key, no_steps)
    else:
        out["m01"] = m01_alpha_summary(sweeps)
        out["m04"] = m04_F(sweeps)
        if "A_bbox" in sweeps and sweeps["A_bbox"].notna().any():
            out["m04"]["bbox"] = m04_F(sweeps, "A_bbox")
        out["m10"] = m10_delta(sweeps)
        if nets is None:
            missing("m12", "no nets.csv")
        else:
            out["m12"] = m12_tail(steps, nets)
        out["m13"] = m13_J(sweeps)
        out["m15"] = m15_reuse(sweeps, summary)

    # metrics that need the boxes
    grid = None if gamer else find_grid(summary)
    no_boxes = (no_steps or
                ("a GAMER trace has no ebox" if gamer else
                 "no nets.csv" if nets is None else
                 "nets.csv has no ebox" if not has_boxes(nets) else
                 f"no grid dimensions: no snapshot of {summary['design']} in {SNAPS}"
                 if grid is None else
                 "the eboxes of nets.csv and the grid do not give column A, or the grid does not "
                "give column V, of steps.csv"
                 if not check_boxes(nets, sweeps, grid) else None))
    if no_boxes:
        for key in ("m02", "m11", "m14"):
            missing(key, no_boxes)
    else:
        table = m02_m03(sweeps, nets, grid)
        out["m02"] = dict(per_B=table[["B", "sum_A", "sum_L", "sum_V", "gamma"]])
        out["m11"] = m11_runs(nets, grid)
        out["m14"] = m14_beta(nets, sweeps, grid)

    # M03 keeps the X ratios when it has no boxes
    if no_steps:
        missing("m03", no_steps)
    else:
        V, X = sweeps["V"].sum(), sweeps["X"].sum()
        per_axis = sweeps.groupby("axis", observed=True)[["X", "V"]].sum()
        out["m03"] = dict(
            per_B=None, x_over_v=_divide(X, V), x_reduction=1 - _divide(X, V),
            x_over_v_per_axis={str(a): _divide(r.X, r.V) for a, r in per_axis.iterrows()},
            x_note=_X_NOTE, no_owner_share=None)
        if no_boxes:
            out["m03"]["per_B_reason"] = out["m03"]["no_owner_share_reason"] = no_boxes
        else:
            out["m03"]["per_B"] = table[["B", "skip"]].assign(L_over_V=table["sum_L"] / V)
            out["m03"]["no_owner_share"] = 1 - _divide(owned_volume(nets, sweeps, grid), V)

    # M06 has f_maze also without steps
    out["m06"] = m06_f(steps, summary, flow_s if flow_s is not None else _flow_s(summary))
    if all(out["m06"][name] is None
           for name in ("f_maze", "f_flow", "sweep_share_of_steps", "f_sweep")):
        missing("m06", "summary.json has no R&R times")

    if batches is None:
        missing("m07", "no batches.csv")
        out["m18"] = m18_throughput(None, summary, sweeps)
    elif len(batches):
        out["m07"] = m07_memory(batches, summary)
        out["m18"] = m18_throughput(batches, summary, sweeps)
    else:
        for key in ("m07", "m18"):
            missing(key, "no batches: no net was rerouted")
    if out["mode"] == "trace" and out["m18"] is not None:
        out["m18"]["note"] = "rates of a trace run include the instrumentation; use a timed run"
    out["m08"] = m08_sched(pd.DataFrame() if batches is None else batches, summary)

    missing("m05", "needs the paired G1/G2 runs with active tile lists, which do not exist")
    missing("m09", "quality and correctness are in eval.json, compared by sgr.collect")
    missing("m16", "Tensix SRAM occupancy; this run is on a GPU")
    missing("m17", "Tensix NoC traffic; this run is on a GPU")

    out = _json_value(dict(sorted(out.items())))
    path = pathlib.Path(run_dir) / "metrics.json"
    path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return out


def _flow_s(summary):
    """GAMER's run is the whole flow: parsing, the database and run_ggr."""
    names = ("t_parse", "t_grdb", "t_run_ggr")
    return sum(summary[n] for n in names) if all(n in summary for n in names) else None


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m sgr.analyze",
                                     description=__doc__.split("\n")[0])
    parser.add_argument("--run", required=True, help="a run directory")
    parser.add_argument("--plots", action="store_true", help="also write the PNG files")
    parser.add_argument("--allow-holdout", action="store_true")
    parser.add_argument("--allow-unverified", action="store_true",
                        help="analyse a directory that has no status.json")
    parser.add_argument("--flow-s", type=float, help="seconds of the whole flow, for M06 f_flow")
    args = parser.parse_args(argv)
    allow = dict(allow_holdout=args.allow_holdout, allow_unverified=args.allow_unverified)
    try:
        analyze_run(args.run, flow_s=args.flow_s, **allow)
    except Refused as error:
        print(f"sgr.analyze: {error}", file=sys.stderr)
        return 2
    run_dir = pathlib.Path(args.run)
    print(f"wrote {run_dir / 'metrics.json'}")
    if args.plots:
        from sgr import plots  # imports this module, and matplotlib

        for name, draw in (
                ("alignment.png", lambda out: plots.plot_alignment(run_dir, out, **allow)),
                ("alpha_gamma_B64.png",
                 lambda out: plots.plot_alpha_gamma_heatmap(run_dir, 64, out, **allow)),
                ("tile_sizes.png", lambda out: plots.plot_tile_sizes([run_dir], out, **allow))):
            (run_dir / name).unlink(missing_ok=True)
            if draw(run_dir / name):
                print(f"wrote {run_dir / name}")
            else:
                why = ("a GAMER trace has no boxes" if name != "alignment.png"
                       and (run_dir / "steps.csv").is_file()
                       and router_of(check_run(run_dir, **allow)) == "gamer"
                       else "no data, see metrics.json")
                print(f"skipped {name}: {why}")
    return 0


if __name__ == "__main__":
    # through the imported module, so that sgr.plots shares its Refused and its loaded run
    from sgr import analyze
    sys.exit(analyze.main())
