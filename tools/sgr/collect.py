"""One table of all runs of a tag: a row per design, initial solution and router.

python -m sgr.collect --tag TAG --out work/runs/TAG/comparison.csv

Only runs whose status.json says ok count; the others are named on stderr. Quality columns come
from eval.json, which the evaluator wrote, times and counts from the router's summary.json of
the timed runs, the dram columns from that of the trace run. A column that does not apply or
has no run is empty. rr_s is the time of the maze iterations; rr_s_std is the sample standard
deviation (0 for one run), and rr_s_median, rr_s_min and rr_s_max are over the same timed
runs; peak_gpu_mb is the largest of the runs, in MiB.

Timed runs of a scalable-gr variant must agree in eval.json, nets_rerouted, batches,
max_batch, launches_total and the solution file; otherwise the nondeterministic column
says !nondeterministic. A trace run whose solution file differs from that of the timed
runs says !trace_differs. Both make the exit code 1. GAMER is measured as shipped: where
its timed runs differ, the row has their means and nondeterministic is 1.
"""
import argparse
import csv
import json
import statistics
import sys

from sgr import run_matrix

QUALITY = ["gr_wl", "vias", "ovfl_nets", "overflow_sum", "est_shorts", "score",
           "disconnected_nets"]
COUNTS = ["nets_rerouted", "batches", "max_batch", "launches_total"]
STAGES = ["ripup_s", "boundary_s", "batching_s", "maze_s"]
DRAM = ["dram_read_B", "dram_write_B", "dram_read_dense_B", "dram_write_dense_B"]
IN_PIN = ["vias_in_pin", "score_excl_pin"]
COLUMNS = (["design", "init", "router", "n_timed", *QUALITY, "rr_s_mean", "rr_s_std", *COUNTS[:3],
            "peak_gpu_mb", "launches_total", "nondeterministic", *IN_PIN,
            *[f"{name}_mean" for name in STAGES], "attachments", *DRAM, "trace_wall_s",
            "rr_s_median", "rr_s_min", "rr_s_max"])


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _load(directory, gamer):
    """What one ok run reports, under one set of names for both routers; None if not ok."""
    status = run_matrix.read_status(directory)
    if status.get("status") != "ok":
        return None
    summary, result = _json(directory / "summary.json"), _json(directory / "eval.json")
    if gamer:
        values = {"rr_s": sum(summary["iter_sec"][1:]), "nets_rerouted": summary["mr_nets"],
                  "batches": summary["mr_batches"], "max_batch": summary["max_batch"],
                  "launches_total": summary["launches_total"],
                  # GAMER launches one path kernel per attachment
                  "attachments": summary["launches"].get("path")}
    else:
        values = {name: summary.get(name)
                  for name in ["rr_s", *COUNTS, "attachments", *STAGES, *DRAM]}
    values["peak_gpu_mb"] = summary["peak_gpu_bytes"] / 2**20
    values.update({name: result.get(name) for name in [*QUALITY, *IN_PIN]})
    return {"values": values, "eval": result, "sha256": status["solution_sha256"],
            "wall_s": status["wall_s"]}


def _mean(values):
    """The common value, or the mean where they differ; None without values."""
    values = [value for value in values if value is not None]
    if not values:
        return None
    return values[0] if all(v == values[0] for v in values) else statistics.fmean(values)


def row(design, init, router, directory):
    """The row of one router directory, which holds the <mode>_<rep> run directories."""
    gamer = router == "gamer"
    timed = [run for path in sorted(directory.glob("timed_*")) if (run := _load(path, gamer))]
    traces = [run for path in sorted(directory.glob("trace_*")) if (run := _load(path, gamer))]
    result = dict(design=design, init=init, router=router, n_timed=len(timed))
    for name in [*QUALITY, *IN_PIN, *COUNTS, "attachments"]:
        result[name] = _mean([run["values"][name] for run in timed])
    if timed:
        times = [run["values"]["rr_s"] for run in timed]
        result["rr_s_mean"] = statistics.fmean(times)
        result["rr_s_std"] = statistics.stdev(times) if len(times) > 1 else 0.0
        result.update(rr_s_median=statistics.median(times), rr_s_min=min(times),
                      rr_s_max=max(times))
        result["peak_gpu_mb"] = max(run["values"]["peak_gpu_mb"] for run in timed)
    for name in STAGES:
        result[f"{name}_mean"] = _mean([run["values"].get(name) for run in timed])
    if traces:
        result["trace_wall_s"] = traces[0]["wall_s"]
        for name in DRAM:
            result[name] = traces[0]["values"].get(name)

    def outcome(run):
        return (run["eval"], [run["values"][name] for name in COUNTS], run["sha256"])

    differ = any(outcome(run) != outcome(timed[0]) for run in timed[1:])
    if gamer:
        result["nondeterministic"] = int(differ)
    else:
        flags = ["!nondeterministic"] if differ else []
        hashes = {run["sha256"] for run in timed}
        if timed and any(run["sha256"] not in hashes for run in traces):
            flags.append("!trace_differs")
        result["nondeterministic"] = " ".join(flags) or 0
    return result


def _order(path):
    """Sort key of a <design>/<init>/<router> directory: the order of run_matrix."""
    design, init, router = path.parts[-3:]
    known = [*run_matrix.SETS["smoke"], *run_matrix.SETS["full"]]
    routers = list(run_matrix.ROUTERS)
    return (known.index(design) if design in known else len(known), design, init,
            routers.index(router))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m sgr.collect",
                                     description=__doc__.split("\n")[0])
    parser.add_argument("--tag", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    root = run_matrix.RUNS / args.tag
    directories = [path for path in root.glob("*/*/*")
                   if path.is_dir() and path.name in run_matrix.ROUTERS]
    if not directories:
        parser.error(f"no runs under {root}")
    rows = [row(*path.parts[-3:], path) for path in sorted(directories, key=_order)]
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    for path in sorted(directories, key=_order):
        for run in sorted([*path.glob("timed_*"), *path.glob("trace_*")]):
            found = run_matrix.read_status(run).get("status", "no readable status.json")
            if found != "ok":
                print(f"collect: {run}: {found}", file=sys.stderr)

    status = 0
    for entry in rows:
        name = f"{entry['design']} {entry['init']} {entry['router']}"
        if str(entry["nondeterministic"]).startswith("!"):
            print(f"collect: {name}: {entry['nondeterministic']}", file=sys.stderr)
            status = 1
        if entry["n_timed"] == 0:
            print(f"collect: {name}: no ok timed run", file=sys.stderr)
    print(f"{len(rows)} rows in {args.out}")
    return status


if __name__ == "__main__":
    sys.exit(main())
