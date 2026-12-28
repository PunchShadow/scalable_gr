"""Shared constants for the Python tests."""
import csv
import json
import os
import pathlib
import subprocess

from sgr import analyze, collect, snapio, synth, trace_check, xplace_worker

SGR = pathlib.Path(__file__).resolve().parents[2]
ROOT = SGR.parent
BUILD = SGR / "build"
CHECK_BIN = BUILD / "scalable-gr"
PY = "/home/sylab/miniconda3/envs/xplace/bin/python"
SGR_GPU = int(os.environ.get("SGR_GPU", "1"))


def run_worker(design, init="z", rrr_iters=1, gpu=SGR_GPU, **options):
    """Run sgr.xplace_worker in a subprocess; see xplace_worker.launch."""
    return xplace_worker.launch(design, init=init, rrr_iters=rrr_iters, gpu=gpu, **options)


def run_check(snapshot, solution=None):
    """The JSON of `scalable-gr check` on a snapshot, or on a solution of it."""
    command = [str(CHECK_BIN), "check", "--snapshot", str(snapshot)]
    if solution is not None:
        command += ["--solution", str(solution)]
    return json.loads(subprocess.run(command, check=True, stdout=subprocess.PIPE).stdout)


def s1_snap(tmp_path):
    """Write the synthetic case S1 and return the path of its snapshot."""
    path = pathlib.Path(tmp_path) / "s1.snap"
    snapio.write_snapshot(path, synth.make_s1())
    return path


def route_command(snapshot, out_dir, gpu=SGR_GPU, **opts):
    """The command line of `scalable-gr route`; rrr_iters=2 -> --rrr-iters 2."""
    command = [str(CHECK_BIN), "route", "--snapshot", str(snapshot), "--out", str(out_dir)]
    for key, value in dict(gpu=gpu, **opts).items():
        command += ["--" + key.replace("_", "-"), str(value)]
    return command


def run_route(snapshot, out_dir, **opts):
    """Route a snapshot and check the solution: {"summary": ..., "check": ...}."""
    subprocess.run(route_command(snapshot, out_dir, **opts), check=True)
    out_dir = pathlib.Path(out_dir)
    return {"summary": json.loads((out_dir / "summary.json").read_text()),
            "check": run_check(snapshot, out_dir / "solution.sol")}


def is_stale(target, sources):
    """True when `target` is missing or older than one of `sources`."""
    return not target.exists() or any(s.stat().st_mtime > target.stat().st_mtime for s in sources)


def run_replay(dump, *args, gpu=SGR_GPU):
    """The finished process of `scalable-gr replay` on a batch dump."""
    command = [str(CHECK_BIN), "replay", "--dump", str(dump), "--gpu", str(gpu), *map(str, args)]
    return subprocess.run(command, capture_output=True, text=True)


def bench_command(dump, out, gpu=SGR_GPU, **opts):
    """The command line of `scalable-gr bench`, which ends with --out."""
    command = [str(CHECK_BIN), "bench", "--dump", str(dump)]
    for key, value in dict(gpu=gpu, **opts).items():
        command += ["--" + key, str(value)]
    return command + ["--out", str(out)]


STEP_EXTRA = ("net", "A_bbox", "D_in_bbox", "D_out_bbox", "ties", "via_edges_checked",
              "batch_unfinished")
NET_COLUMNS = ("run_id,design,rr,batch,net,lx,ly,ux,uy,elx,ely,eux,euy,terms,attachments,"
               "finish_attach,retries,stalled").split(",")


def write_trace_csv(path, columns, rows):
    """A CSV with `columns`; each row is a dict, and a column it lacks is NA."""
    lines = [",".join(columns)] + [",".join(str(row.get(c, "NA")) for c in columns) for row in rows]
    pathlib.Path(path).write_text("".join(line + "\n" for line in lines))


def fake_run(tmp_path, design="ispd19_test3", steps=(), batches=(), nets=(), summary=(),
             status="ok", name="run"):
    """A run directory as sgr.run_matrix leaves it; without rows the CSVs are header-only."""
    out = pathlib.Path(tmp_path) / name
    out.mkdir()
    write_trace_csv(out / "steps.csv", [*trace_check.STEP_COLUMNS, *STEP_EXTRA], steps)
    write_trace_csv(out / "batches.csv", [*trace_check.BATCH_COLUMNS, "dram_read_dense_B",
                                          "dram_write_dense_B"], batches)
    write_trace_csv(out / "nets.csv", NET_COLUMNS, nets)
    (out / "summary.json").write_text(json.dumps({"design": design, **dict(summary)}))
    if status is not None:
        (out / "status.json").write_text(json.dumps({"status": status}))
    return str(out)


FIXTURE_FLOW = dict(t_parse=1.0, t_grdb=1.0, t_run_ggr=18.0)  # GAMER's whole flow takes 20 s
# rr_s of the first timed run, maze_s, and the columns of comparison.csv that differ by router
FIXTURE_ROUTERS = {
    "gamer": (10.0, 9.0, dict(score=2000.0, score_excl_pin=1000.0, launches_total=4000,
                              batches=50, max_batch=100, peak_gpu_mb=800.0, nets_rerouted=200)),
    "ss": (5.0, 4.0, dict(score=1900.0, score_excl_pin=900.0, launches_total=400, batches=40,
                          max_batch=300, peak_gpu_mb=200.0, nets_rerouted=200)),
    "full": (4.0, 3.0, dict(score=1800.0, score_excl_pin=800.0, launches_total=300, batches=44,
                            max_batch=240, peak_gpu_mb=200.0, nets_rerouted=150)),
}


def make_fixture_runs(tmp_path, designs, routers, init="weak", repeats=5, columns=None):
    """A tag directory as run_matrix, collect and analyze leave it; returns its path.

    Timed run K of a router takes K - 1 seconds longer than the first one. `columns` limits
    the columns of comparison.csv.
    """
    tag = pathlib.Path(tmp_path) / "runs" / "final"
    rows = []
    for design in designs:
        for router in routers:
            directory = tag / design / init / router
            directory.mkdir(parents=True)
            rr, maze, values = FIXTURE_ROUTERS.get(router, FIXTURE_ROUTERS["ss"])
            _fixture_run(directory, design, router, "trace_1", rr, maze)
            for k in range(repeats):
                _fixture_run(directory, design, router, f"timed_{k + 1}", rr + k, maze + k)
            rows.append(dict(
                dict(design=design, init=init, router=router, n_timed=repeats, gr_wl=100.0,
                     vias=50, ovfl_nets=7, overflow_sum=1.5, est_shorts=0.5, disconnected_nets=0,
                     vias_in_pin=5, nondeterministic=0, attachments=300,
                     rr_s_mean=rr + (repeats - 1) / 2, rr_s_median=rr + (repeats - 1) / 2,
                     rr_s_min=rr, rr_s_max=rr + repeats - 1, empty_route_nets=0, trace_differs=0,
                     **(dict(peak_gpu_mb_min=values["peak_gpu_mb"],
                             peak_gpu_mb_max=values["peak_gpu_mb"]) if repeats > 1 else {}),
                     **(dict(xplace_check="ok", ovfl_nets_xplace=7) if router == "gamer" else {})),
                **values))
    with open(tag / "comparison.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, columns or collect.COLUMNS, extrasaction="ignore",
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return tag


def _fixture_run(parent, design, router, name, rr, maze):
    """One analysed run: a batch of two nets on a 12 x 10 grid with L=5."""
    gamer, trace = router == "gamer", name.startswith("trace")
    boxes = [dict(elx=0, ely=0, eux=3, euy=2), dict(elx=5, ely=5, eux=6, euy=9)]
    steps, nets = [], []
    for attach, area in enumerate((44, 20)):
        extra = dict(A=240, A_bbox=area, D_in_bbox=5, net=7, batch_unfinished=2 - attach) \
            if gamer else dict(A=area)
        steps.append(dict(rr=1, batch=0, attach=attach, round=1, axis="H", cost_version=0, V=240,
                          L=240, X=240, D=10, unfinished_nets=2 - attach, ready_tasks=1,
                          step_us=30.0 - 20 * attach, **extra))
        nets.append(dict(rr=1, batch=0, net=attach, attachments=attach + 1, finish_attach=attach,
                         **({} if gamer else boxes[attach])))
    batches = [dict(rr=1, batch=0, wall_us=100.0, attachments=3, nets=2, peak_alloc_B=64,
                    list_us=20.0)]
    summary = (dict(FIXTURE_FLOW, layers=5, grid_x=12, grid_y=10, iter_sec=[1.0, rr],
                    mr_sec=[maze], ripup_sec=[0.1], batch_gen_sec=[0.1],
                    max_route_len_per_pin=43) if gamer else
               dict(L=5, X=12, Y=10, m1dir=0, variant=router, mode=name.split("_")[0], rr_s=rr,
                    maze_s=maze, ripup_s=0.1, boundary_s=0.1, batching_s=0.1))
    if trace:  # only trace runs time the cost update
        summary.update(dict(cost_sec=[0.01]) if gamer else
                       dict(cost_us=1e4, cost_changed_frac=0.001))
    out = pathlib.Path(fake_run(parent, design, steps, batches, nets, summary, name=name))
    if not trace:
        for file in ("steps.csv", "batches.csv", "nets.csv") if gamer else ("steps.csv",):
            (out / file).unlink()
    if name in ("trace_1", "timed_1"):
        analyze.analyze_run(out, allow_holdout=True)
