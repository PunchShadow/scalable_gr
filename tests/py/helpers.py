"""Shared constants for the Python tests."""
import json
import os
import pathlib
import subprocess

from sgr import xplace_worker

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


def is_stale(target, sources):
    """True when `target` is missing or older than one of `sources`."""
    return not target.exists() or any(s.stat().st_mtime > target.stat().st_mtime for s in sources)
