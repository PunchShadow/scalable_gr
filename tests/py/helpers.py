"""Shared constants for the Python tests."""
import json
import os
import pathlib
import subprocess

SGR = pathlib.Path(__file__).resolve().parents[2]
ROOT = SGR.parent
BUILD = SGR / "build"
PY = "/home/sylab/miniconda3/envs/xplace/bin/python"
SGR_GPU = int(os.environ.get("SGR_GPU", "1"))
RESULT_MARK = "@@RESULT@@ "


def run_worker(design, init="z", rrr_iters=1, gpu=SGR_GPU, snapshot_out=None,
               solution_out=None, summary_out=None, timeout=3600, **extra):
    """Run sgr.xplace_worker in a subprocess and return its @@RESULT@@ JSON.

    Extra keywords become worker options: route_len_per_pin=8 -> --route-len-per-pin 8.
    """
    options = dict(design=design, init=init, rrr_iters=rrr_iters, gpu=gpu,
                   snapshot_out=snapshot_out, solution_out=solution_out,
                   summary_out=summary_out, **extra)
    cmd = [PY, "-m", "sgr.xplace_worker"]
    for key, value in options.items():
        if value is not None:
            cmd += ["--" + key.replace("_", "-"), str(value)]
    env = dict(os.environ, PYTHONPATH=str(SGR / "tools"))
    proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors="replace", timeout=timeout)
    results = [line for line in proc.stdout.splitlines() if line.startswith(RESULT_MARK)]
    if proc.returncode != 0 or not results:
        tail = "\n".join(proc.stdout.splitlines()[-40:])
        raise RuntimeError(f"{' '.join(cmd)}\nexit code {proc.returncode}, "
                           f"{len(results)} result lines; log tail:\n{tail}")
    return json.loads(results[-1][len(RESULT_MARK):])
