"""Shared constants for the Python tests."""
import json
import os
import pathlib
import subprocess

from sgr import snapio, synth, trace_check, xplace_worker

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
