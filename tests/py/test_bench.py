"""`scalable-gr bench`: the kernels on a stored batch, against the reference kernel."""
import json
import subprocess
import time

import pytest

from helpers import CHECK_BIN, SGR_GPU, bench_command, run_route, s1_snap
from sgr import snapio

TIMES = ("ref_ms", "sweep_h_ms", "sweep_v_ms", "via_ms", "reset_ms")


def s1_dump(tmp_path):
    run_route(s1_snap(tmp_path), tmp_path / "o", ripup="net", boundary="pad=0", dump_batch="largest")
    (dump,) = (tmp_path / "o").glob("batch_*.dump")
    return dump


def bench(dump, out, **options):
    return subprocess.run(bench_command(dump, out, **options), capture_output=True, text=True)


def run_bench(dump, **options):
    out = dump.with_suffix(".bench.json")
    done = bench(dump, out, **options)
    assert done.returncode == 0, done.stderr
    return json.loads(out.read_text())


def test_bench_reports_all_keys(tmp_path):
    j = run_bench(s1_dump(tmp_path), repeat=3)
    assert set(j) == {*TIMES, "sweep_ratio", "cells", "cells_per_s"}
    assert all(value > 0 for value in j.values())
    assert j["cells"] == 4 * 12 * 10
    sweeps = j["sweep_h_ms"] + j["sweep_v_ms"]
    assert j["sweep_ratio"] == pytest.approx(sweeps / j["ref_ms"], rel=1e-2)
    assert j["cells_per_s"] == pytest.approx(j["cells"] / (sweeps / 1000), rel=1e-2)


def test_bench_errors(tmp_path):
    dump = s1_dump(tmp_path)
    out = tmp_path / "j.json"
    for command in (bench_command(dump, out, repeat=0), bench_command(dump, out)[:-2],
                    [str(CHECK_BIN), "bench", "--out", str(out)]):
        done = subprocess.run(command, capture_output=True, text=True)
        assert done.returncode == 2 and "usage:" in done.stderr
    done = bench(tmp_path / "none.dump", out)
    assert done.returncode == 2 and "none.dump" in done.stderr
    # boxes outside the layout are found by the engine
    magic, sections = snapio.read_container(dump)
    bad = tmp_path / "bad.dump"
    snapio.write_container(bad, magic, {**sections, "ebox": b"\x63\0\0\0" * (len(sections["ebox"]) // 4)})
    done = bench(bad, out)
    assert done.returncode == 2 and str(bad) in done.stderr
    assert not out.exists()


def test_bench_warns_of_another_process(tmp_path):
    dump = s1_dump(tmp_path)
    command = [str(CHECK_BIN), "replay", "--dump", str(dump), "--gpu", str(SGR_GPU),
               "--repeat", "100000000"]
    other = subprocess.Popen(command, stdout=subprocess.DEVNULL)
    try:
        query = ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"]
        for _ in range(100):
            if str(other.pid) in subprocess.run(query, capture_output=True, text=True).stdout.split():
                break
            time.sleep(0.1)
        done = bench(dump, tmp_path / "j.json", repeat=1)
        assert other.poll() is None
    finally:
        other.kill()
        other.wait()
    assert done.returncode == 0
    assert "warning" in done.stderr and str(other.pid) in done.stderr
