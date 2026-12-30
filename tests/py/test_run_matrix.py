"""The experiment runner and the comparison table; every router command is a stub."""
import csv
import hashlib
import json
import os
import subprocess
import sys

import pytest

from helpers import SGR_GPU
from sgr import collect, run_matrix, snapio, synth

ENSURE_SNAPSHOT = run_matrix.ensure_snapshot  # the sandbox replaces it

PATTERN_HASH = f"{snapio.state_hash(synth.make_s1()):016x}"
EVAL = {"design": "ispd18_test1", "router": "r", "gr_wl": 10.0, "vias": 4, "ovfl_nets": 1,
        "overflow_sum": 2.0, "est_shorts": 0.5, "score": 100.0, "disconnected_nets": 0,
        "vias_in_pin": 2, "score_excl_pin": 92.0, "empty_route_nets": 0}
# what Xplace itself reports for the solution of EVAL
XPLACE = {"gr_wl": 10.0, "gr_vias": 4, "ovfl_nets": 1, "est_shorts": 0.5}

# Stands for both routers: argv = out directory, what to report as JSON.
STUB = """
import json, pathlib, sys
out, report = pathlib.Path(sys.argv[1]), json.loads(sys.argv[2])
(out / "solution.sol").write_text(report.pop("solution", "routes"))
(out / "summary.json").write_text(json.dumps(report))
(out / "ran").write_text("1")
"""


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """Runs, snapshots and frozen.json under tmp_path, with no GPU, Xplace or router."""
    frozen = tmp_path / "frozen.json"
    frozen.write_text(json.dumps({"weak_mode": "blind", "rounds": 5, "anbe": {},
                                  "route_len_per_pin": 130, "frozen_commit": None}))
    snap = tmp_path / "s1.snap"
    snapio.write_snapshot(snap, synth.make_s1())
    monkeypatch.setattr(run_matrix, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(run_matrix, "FROZEN", frozen)
    monkeypatch.setattr(run_matrix, "ensure_snapshot", lambda *args: snap)
    monkeypatch.setattr(run_matrix, "gpu_compute_pids", lambda g: [])
    monkeypatch.setattr(run_matrix, "eval_command", lambda snapshot, out: [
        sys.executable, "-c", "import pathlib, sys; pathlib.Path(sys.argv[1]).write_text(sys.argv[2])",
        str(out / "eval.json"), json.dumps(EVAL)])
    return tmp_path


def stub_router(monkeypatch, report):
    """`report(combo, length)` is what the stubbed router says; returns the commands made."""
    made = []

    def command(combo, out, snapshot, gpu, frozen, run_id):
        made.append((combo, frozen["route_len_per_pin"]))
        return [sys.executable, "-c", STUB, str(out),
                json.dumps(report(combo, frozen["route_len_per_pin"]))]

    monkeypatch.setattr(run_matrix, "router_command", command)
    return made


def good_report(combo, length):
    if combo.router == "gamer":
        return {**XPLACE, "pr_state_hash": PATTERN_HASH, "route_buf_overflow": 0, "iter_sec": [9.0, 1.0, 0.5],
                "mr_nets": 3, "mr_batches": 2, "max_batch": 2, "launches_total": 40,
                "launches": {"path": 5}, "peak_gpu_bytes": 2 << 20}
    return {"rr_s": 2.0, "nets_rerouted": 3, "batches": 2, "max_batch": 2, "launches_total": 30,
            "peak_gpu_bytes": 3 << 20, "ripup_s": 0.5, "boundary_s": 0.25, "batching_s": 0.125,
            "maze_s": 1.0, "attachments": 5, "dram_read_B": 11, "dram_write_B": 12,
            "dram_read_dense_B": 13, "dram_write_dense_B": 14}


def matrix(*extra, routers="ss", modes="timed", repeats="1"):
    return run_matrix.main(["--designs", "ispd18_test1", "--init", "z", "--routers", routers,
                            "--modes", modes, "--repeats", repeats, "--gpu", "1", "--tag", "t",
                            *extra])


def run_dir(sandbox, router, run):
    return sandbox / "runs" / "t" / "ispd18_test1" / "z" / router / run


def status(sandbox, router, run="timed_1"):
    return json.loads((run_dir(sandbox, router, run) / "status.json").read_text())


def table(sandbox):
    out = sandbox / "comparison.csv"
    code = collect.main(["--tag", "t", "--out", str(out)])
    with open(out, newline="") as f:
        return code, {row["router"]: row for row in csv.DictReader(f)}, out.read_text()


def test_dry_run_lists_matrix(capsys):
    run_matrix.main(["--designs", "dev", "--init", "weak", "--routers", "gamer,ss,full",
                     "--modes", "timed,trace", "--repeats", "5", "--gpu", "1", "--tag", "t",
                     "--dry-run"])
    lines = [l for l in capsys.readouterr().out.splitlines() if l.startswith("RUN ")]
    assert len(lines) == 3 * 3 * (5 + 1)


def test_design_sets():
    sets = run_matrix.SETS
    assert sets["smoke"] == ["ispd18_test1", "ispd19_test3"]
    assert len(sets["dev"]) == 3 and len(sets["holdout"]) == 9
    assert sets["full"] == sets["dev"] + sets["holdout"]


@pytest.mark.parametrize("router, expected", [
    ("ss", ["--ripup", "net", "--boundary", "pad=0"]),
    ("ss_sr", ["--ripup", "edge", "--boundary", "pad=0"]),
    ("ss_anbe", ["--ripup", "net", "--boundary", "anbe"]),
    ("full", ["--ripup", "edge", "--boundary", "anbe"]),
    ("ss_pad1", ["--ripup", "net", "--boundary", "pad=1"]),
    ("ss_pad2", ["--ripup", "net", "--boundary", "pad=2"]),
    ("ss_fwd", ["--batch-order", "forward"]),
    ("full_fwd", ["--boundary", "anbe", "--batch-order", "forward"]),
    ("ss_cap100", ["--boundary", "pad=0", "--batch-cap", "100"]),
    ("full_cap100", ["--ripup", "edge", "--boundary", "anbe", "--batch-cap", "100"]),
    ("ss_wire", ["--ripup", "net", "--boundary", "pad=0", "--eligible", "wire"]),
    ("ss_edge", ["--ripup", "edge-all", "--boundary", "pad=0"]),
    ("ss_edge_any", ["--ripup", "edge-all", "--boundary", "pad=0", "--eligible", "any"]),
    ("ss_edge_anbe", ["--ripup", "edge-all", "--boundary", "anbe"]),
    ("ss_sr_exact", ["--ripup", "edge", "--boundary", "pad=0", "--sr-order", "exact"]),
    ("full_exact", ["--ripup", "edge", "--boundary", "anbe", "--sr-order", "exact"]),
])
def test_router_commands(router, expected, tmp_path):
    frozen = {"rounds": 7, "anbe": {}, "route_len_per_pin": 130}
    combo = run_matrix.Combo("ispd18_test1", "z", router, "timed", 1)
    command = run_matrix.router_command(combo, tmp_path, tmp_path / "a.snap", 1, frozen, "id")
    assert " ".join(expected) in " ".join(command)
    pairs = dict(zip(command[2::2], command[3::2]))
    assert (pairs["--rounds"], pairs["--mode"], pairs["--variant"]) == ("7", "timed", router)
    assert "--anbe-params" not in pairs
    # only the variants named for it leave the default batch order and cap
    assert ("--batch-order" in pairs) == router.endswith("_fwd")
    assert ("--batch-cap" in pairs) == router.endswith("_cap100")
    assert ("--eligible" in pairs) == (router in ("ss_wire", "ss_edge_any"))
    assert ("--sr-order" in pairs) == router.endswith("_exact")


@pytest.mark.parametrize("router, rounds", [
    ("ss_r4", "4"), ("ss_r5", "5"), ("ss_conv", "converge"),
    ("full_r4", "4"), ("full_r5", "5"), ("full_conv", "converge"),
])
def test_variants_with_their_own_rounds(router, rounds, tmp_path):
    frozen = {"rounds": 7, "anbe": {}, "route_len_per_pin": 130}
    combo = run_matrix.Combo("ispd18_test1", "z", router, "timed", 1)
    command = run_matrix.router_command(combo, tmp_path, tmp_path / "a.snap", 1, frozen, "id")
    assert command.count("--rounds") == 1
    pairs = dict(zip(command[2::2], command[3::2]))
    assert (pairs["--rounds"], pairs["--variant"]) == (rounds, router)
    base = run_matrix.ROUTERS["full" if router.startswith("full") else "ss"]
    assert run_matrix.ROUTERS[router][:len(base)] == base


def test_the_measured_variants_are_as_they_were():
    """What the frozen comparison ran: new variants come after them and leave them alone."""
    assert list(run_matrix.ROUTERS)[:11] == [
        "gamer", "ss", "ss_sr", "ss_anbe", "full", "ss_pad1", "ss_pad2", "ss_fwd", "full_fwd",
        "ss_cap100", "full_cap100"]
    assert run_matrix.ROUTERS["ss"] == ["--ripup", "net", "--boundary", "pad=0"]
    assert run_matrix.ROUTERS["ss_sr"] == ["--ripup", "edge", "--boundary", "pad=0"]
    assert run_matrix.ROUTERS["ss_anbe"] == ["--ripup", "net", "--boundary", "anbe"]
    assert run_matrix.ROUTERS["full"] == ["--ripup", "edge", "--boundary", "anbe"]


def test_frozen_anbe_parameters_reach_the_router(tmp_path):
    frozen = {"rounds": 5, "anbe": {"kappa": 4, "theta": [0.8, 0.9, 1]}, "route_len_per_pin": 130}
    for router, takes in (("full", True), ("ss", False)):
        combo = run_matrix.Combo("ispd18_test1", "z", router, "timed", 1)
        command = run_matrix.router_command(combo, tmp_path, tmp_path / "a", 1, frozen, "id")
        assert ("--anbe-params" in command) == takes
    assert (tmp_path / "anbe.kv").read_text() == "kappa=4\ntheta=0.8,0.9,1\n"


def test_gamer_commands(tmp_path):
    frozen = {"rounds": 5, "anbe": {}, "route_len_per_pin": 260}
    timed, trace = (run_matrix.router_command(
        run_matrix.Combo("ispd18_test1", "weak", "gamer", mode, 1), tmp_path, tmp_path / "a", 1,
        frozen, "id") for mode in ("timed", "trace"))
    assert "sgr.xplace_worker" in timed
    assert " ".join(["--rrr-iters", "1"]) in " ".join(timed)
    assert timed[timed.index("--route-len-per-pin") + 1] == "260"
    assert "--snapshot-out" not in timed + trace and "--trace-dir" not in timed
    assert trace[trace.index("--trace-dir") + 1] == str(tmp_path)


def test_ok_run_is_recorded_and_not_repeated(sandbox, monkeypatch):
    made = stub_router(monkeypatch, good_report)
    assert matrix(routers="ss,gamer") == 0
    for router in ("ss", "gamer"):
        record = status(sandbox, router)
        assert (record["status"], record["returncode"], record["gpu_idle_checked"]) == ("ok", 0, True)
        assert record["wall_s"] > 0
        assert record["solution_sha256"] == hashlib.sha256(b"routes").hexdigest()
        assert str(sys.executable) in (run_dir(sandbox, router, "timed_1") / "cmd.txt").read_text()
    assert matrix(routers="ss,gamer") == 0 and len(made) == 2
    assert matrix("--force", routers="ss,gamer") == 0 and len(made) == 4


def test_failed_combo_does_not_stop_others(sandbox, monkeypatch, capsys):
    monkeypatch.setattr(run_matrix, "router_command", lambda *args: ["false"])
    assert matrix(routers="ss,ss_sr,full") == 1
    for router in ("ss", "ss_sr", "full"):
        assert (status(sandbox, router)["status"], status(sandbox, router)["returncode"]) == ("fail", 1)
    assert "fail: 3" in capsys.readouterr().out


def test_failed_evaluation_is_a_failure(sandbox, monkeypatch):
    stub_router(monkeypatch, good_report)
    monkeypatch.setattr(run_matrix, "eval_command", lambda *args: ["false"])
    assert matrix() == 1
    assert status(sandbox, "ss")["status"] == "fail"


def test_timeout(sandbox, monkeypatch):
    monkeypatch.setattr(run_matrix, "router_command", lambda *args: ["sleep", "30"])
    assert matrix("--timeout", "0.2") == 1
    assert status(sandbox, "ss")["status"] == "timeout"


def test_gpu_busy_is_skipped(sandbox, monkeypatch):
    made = stub_router(monkeypatch, good_report)
    monkeypatch.setattr(run_matrix, "gpu_compute_pids", lambda g: [1234])
    assert matrix(modes="timed,trace") == 1
    assert status(sandbox, "ss")["status"] == "gpu_busy"
    assert not (run_dir(sandbox, "ss", "timed_1") / "ran").exists()
    assert status(sandbox, "ss", "trace_1")["status"] == "ok"
    assert [combo.mode for combo, _ in made] == ["trace"]


def test_own_children_do_not_make_the_gpu_busy(monkeypatch):
    child = subprocess.Popen(["sleep", "30"])
    try:
        monkeypatch.setattr(run_matrix, "gpu_compute_pids", lambda g: [child.pid, os.getpid(), 1])
        assert run_matrix.foreign_pids(1) == [1]
    finally:
        child.kill()
        child.wait()


def test_trace_needs_disk_space(sandbox, monkeypatch):
    made = stub_router(monkeypatch, good_report)
    monkeypatch.setattr(run_matrix, "free_bytes", lambda path: 19 * 2**30)
    assert matrix(modes="timed,trace") == 1
    assert status(sandbox, "ss", "trace_1")["status"] == "disk_low"
    assert status(sandbox, "ss")["status"] == "ok"
    assert [combo.mode for combo, _ in made] == ["timed"]


def test_pattern_state_mismatch(sandbox, monkeypatch):
    stub_router(monkeypatch, lambda c, n: {**good_report(c, n), "pr_state_hash": "0" * 16})
    assert matrix(routers="gamer") == 1
    assert status(sandbox, "gamer")["status"] == "pr_state_mismatch"


def test_route_buffer_overflow_doubles_the_limit(sandbox, monkeypatch):
    made = stub_router(monkeypatch, lambda c, n: {**good_report(c, n),
                                                  "route_buf_overflow": int(n < 500)})
    assert matrix(routers="gamer") == 0
    assert [length for _, length in made] == [130, 260, 520]
    assert json.loads(run_matrix.FROZEN.read_text())["route_len_per_pin"] == 520


def test_route_buffer_limit_stops_at_1040(sandbox, monkeypatch):
    made = stub_router(monkeypatch, lambda c, n: {**good_report(c, n), "route_buf_overflow": 1})
    assert matrix(routers="gamer") == 1
    assert [length for _, length in made] == [130, 260, 520, 1040]
    assert status(sandbox, "gamer")["status"] == "route_buf_overflow"


def freeze():
    frozen = json.loads(run_matrix.FROZEN.read_text())
    run_matrix.FROZEN.write_text(json.dumps({**frozen, "frozen_commit": "abc"}))
    return run_matrix.FROZEN.read_bytes()


def limits(sandbox):
    return json.loads((sandbox / "runs" / "t" / "route_len_per_pin.json").read_text())


def stub_snapshot(monkeypatch, sandbox, needed):
    """The real ensure_snapshot, whose pattern routing needs `needed` ints per pin."""
    patch, source = sandbox / "a.patch", sandbox / "source.snap"
    patch.write_text("")
    snapio.write_snapshot(source, {**synth.make_s1(), "init": "z"})
    made = []

    def command(design, init, gpu, out, summary, length):
        made.append(length)
        return [sys.executable, "-c",
                "import pathlib, shutil, sys; shutil.copy(sys.argv[1], sys.argv[2]); "
                "pathlib.Path(sys.argv[3]).write_text(sys.argv[4])",
                str(source), str(out), str(summary),
                json.dumps({"route_buf_overflow": int(length < needed)})]

    monkeypatch.setattr(run_matrix, "ensure_snapshot", ENSURE_SNAPSHOT)
    monkeypatch.setattr(run_matrix, "SNAPS", sandbox / "snap")
    monkeypatch.setattr(run_matrix, "PATCH", patch)
    monkeypatch.setattr(run_matrix, "snapshot_command", command)
    return made


def overflows_below(needed):
    return lambda c, n: {**good_report(c, n), "route_buf_overflow": int(n < needed)}


def test_frozen_limit_is_doubled_but_not_written(sandbox, monkeypatch):
    before = freeze()
    made = stub_router(monkeypatch, overflows_below(500))
    assert matrix(routers="gamer,ss", repeats="2") == 0
    # the second GAMER run of the design starts where the first one ended
    assert [n for c, n in made if c.router == "gamer"] == [130, 260, 520, 520]
    assert run_matrix.FROZEN.read_bytes() == before
    assert limits(sandbox) == {"ispd18_test1": 520}
    assert status(sandbox, "gamer")["route_len_per_pin"] == 520
    assert status(sandbox, "gamer", "timed_2")["route_len_per_pin"] == 520
    assert "route_len_per_pin" not in status(sandbox, "ss")


def test_snapshot_overflow_doubles_the_limit(sandbox, monkeypatch):
    snapshots = stub_snapshot(monkeypatch, sandbox, needed=200)
    made = stub_router(monkeypatch, good_report)
    assert matrix(routers="gamer") == 0
    assert snapshots == [130, 260] and [n for _, n in made] == [260]
    assert json.loads(run_matrix.FROZEN.read_text())["route_len_per_pin"] == 260
    assert not (sandbox / "runs" / "t" / "route_len_per_pin.json").exists()
    assert status(sandbox, "gamer")["route_len_per_pin"] == 260


def test_snapshot_overflow_in_the_frozen_case(sandbox, monkeypatch):
    before = freeze()
    snapshots = stub_snapshot(monkeypatch, sandbox, needed=200)
    assert matrix("--snapshots-only") == 0
    assert snapshots == [130, 260]
    assert run_matrix.FROZEN.read_bytes() == before
    assert limits(sandbox) == {"ispd18_test1": 260}
    (sandbox / "snap" / "ispd18_test1.z.snap").unlink()
    assert matrix("--snapshots-only") == 0
    assert snapshots == [130, 260, 260]


@pytest.mark.parametrize("frozen", [False, True])
def test_snapshot_overflow_stops_at_1040(frozen, sandbox, monkeypatch):
    if frozen:
        freeze()
    snapshots = stub_snapshot(monkeypatch, sandbox, needed=2000)
    made = stub_router(monkeypatch, good_report)
    assert matrix() == 1
    assert snapshots == [130, 260, 520, 1040] and made == []
    assert status(sandbox, "ss")["status"] == "route_buf_overflow"
    assert not (sandbox / "snap" / "ispd18_test1.z.snap").exists()


@pytest.mark.parametrize("frozen", [False, True])
def test_doubled_limit_survives_a_failed_retry(frozen, sandbox, monkeypatch):
    if frozen:
        freeze()

    def command(combo, out, snapshot, gpu, values, run_id):
        if values["route_len_per_pin"] > 130:
            return ["false"]
        return [sys.executable, "-c", STUB, str(out), json.dumps(overflows_below(200)(combo, 130))]

    monkeypatch.setattr(run_matrix, "router_command", command)
    assert matrix(routers="gamer") == 1
    record = status(sandbox, "gamer")
    assert (record["status"], record["route_len_per_pin"]) == ("fail", 260)
    kept = (limits(sandbox)["ispd18_test1"] if frozen
            else json.loads(run_matrix.FROZEN.read_text())["route_len_per_pin"])
    assert kept == 260


def test_snapshot_is_made_once_and_remade_when_stale(tmp_path, monkeypatch):
    patch = tmp_path / "a.patch"
    patch.write_text("")
    source = tmp_path / "source.snap"
    snapio.write_snapshot(source, {**synth.make_s1(), "init": "blind"})
    made = []

    def command(design, init, gpu, out, summary, length):
        made.append(init)
        return [sys.executable, "-c",
                "import pathlib, shutil, sys; shutil.copy(sys.argv[1], sys.argv[2]); "
                "pathlib.Path(sys.argv[3]).write_text('{\"route_buf_overflow\": 0}')",
                str(source), str(out), str(summary)]

    monkeypatch.setattr(run_matrix, "SNAPS", tmp_path / "snap")
    monkeypatch.setattr(run_matrix, "PATCH", patch)
    monkeypatch.setattr(run_matrix, "snapshot_command", command)
    monkeypatch.setattr(run_matrix, "RUNS", tmp_path / "runs")
    frozen = {"weak_mode": "blind", "route_len_per_pin": 130}
    path = run_matrix.ensure_snapshot("ispd18_test1", "weak", 1, 60, frozen, "t")
    assert path == tmp_path / "snap" / "ispd18_test1.weak.snap" and made == ["weak"]
    run_matrix.ensure_snapshot("ispd18_test1", "weak", 1, 60, frozen, "t")
    assert len(made) == 1
    os.utime(path, (1000, 1000))  # older than the patch
    run_matrix.ensure_snapshot("ispd18_test1", "weak", 1, 60, frozen, "t")
    assert len(made) == 2
    # weak now stands for another mode than the one the snapshot was made with
    with pytest.raises(run_matrix.RunFailed, match="nearl"):
        run_matrix.ensure_snapshot("ispd18_test1", "weak", 1, 60,
                                   {**frozen, "weak_mode": "nearl"}, "t")
    assert len(made) == 3


def contents(directory):
    return {path.name: path.read_bytes() for path in directory.iterdir()}


@pytest.mark.parametrize("earlier", ["ok", "fail"])
@pytest.mark.parametrize("mode, reason", [("timed", "gpu_busy"), ("trace", "disk_low")])
def test_a_run_that_cannot_start_keeps_the_earlier_result(earlier, mode, reason, sandbox,
                                                          monkeypatch, capsys):
    made = stub_router(monkeypatch, good_report)
    if earlier == "fail":
        monkeypatch.setattr(run_matrix, "eval_command", lambda *args: ["false"])
    matrix(modes=mode)
    assert status(sandbox, "ss", f"{mode}_1")["status"] == earlier
    before = contents(run_dir(sandbox, "ss", f"{mode}_1"))
    monkeypatch.setattr(run_matrix, "gpu_compute_pids", lambda g: [1])
    monkeypatch.setattr(run_matrix, "free_bytes", lambda path: 0)
    assert matrix("--force", modes=mode) == 1
    assert contents(run_dir(sandbox, "ss", f"{mode}_1")) == before and len(made) == 1
    assert f"{reason}: 1" in capsys.readouterr().out


def test_gpu_busy_before_a_retry_is_recorded(sandbox, monkeypatch):
    made = stub_router(monkeypatch, good_report)
    assert matrix(routers="gamer") == 0
    made = stub_router(monkeypatch, overflows_below(200))
    monkeypatch.setattr(run_matrix, "gpu_compute_pids", lambda g: [1] * len(made))
    assert matrix("--force", routers="gamer") == 1
    assert [length for _, length in made] == [130]
    assert status(sandbox, "gamer")["status"] == "gpu_busy"


def test_unreadable_status_counts_as_not_ok(sandbox, monkeypatch, capsys):
    made = stub_router(monkeypatch, good_report)
    assert matrix(routers="ss,full") == 0
    path = run_dir(sandbox, "ss", "timed_1") / "status.json"
    path.write_text(path.read_text()[:20])
    code, rows, _ = table(sandbox)
    assert code == 0 and rows["ss"]["n_timed"] == "0" and rows["full"]["n_timed"] == "1"
    assert f"{path.parent}: no readable status.json" in capsys.readouterr().err
    assert matrix(routers="ss,full") == 0
    assert [combo.router for combo, _ in made] == ["ss", "full", "ss"]
    assert status(sandbox, "ss")["status"] == "ok"


def test_a_kill_during_the_write_leaves_no_status(sandbox, monkeypatch):
    stub_router(monkeypatch, good_report)

    def killed(*args):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(run_matrix.os, "replace", killed)
        with pytest.raises(KeyboardInterrupt):
            matrix()
    directory = run_dir(sandbox, "ss", "timed_1")
    assert (directory / "ran").exists() and not (directory / "status.json").exists()
    assert matrix() == 0
    assert not list(directory.glob("status.json.*"))


def test_failed_snapshot_is_tried_once_per_design(sandbox, monkeypatch):
    stub_snapshot(monkeypatch, sandbox, needed=0)
    made = []
    monkeypatch.setattr(run_matrix, "snapshot_command",
                        lambda design, *args: made.append(design) or ["false"])
    assert run_matrix.main(["--designs", "smoke", "--init", "z", "--routers", "ss,full",
                            "--modes", "timed", "--repeats", "2", "--tag", "t"]) == 1
    assert made == run_matrix.SETS["smoke"]
    for router in ("ss", "full"):
        for run in ("timed_1", "timed_2"):
            assert (status(sandbox, router, run)["status"],
                    status(sandbox, router, run)["returncode"]) == ("fail", 1)
            assert "snapshot run failed" in (run_dir(sandbox, router, run) / "log.txt").read_text()


def test_failed_snapshot_keeps_an_ok_result(sandbox, monkeypatch):
    stub_router(monkeypatch, good_report)
    assert matrix() == 0
    before = contents(run_dir(sandbox, "ss", "timed_1"))

    def broken(*args):
        raise run_matrix.RunFailed("no snapshot")

    monkeypatch.setattr(run_matrix, "ensure_snapshot", broken)
    assert matrix("--force") == 1
    assert contents(run_dir(sandbox, "ss", "timed_1")) == before


def test_collect_names_the_runs_that_are_not_ok(sandbox, monkeypatch, capsys):
    stub_router(monkeypatch, good_report)
    assert matrix(modes="timed,trace", repeats="3") == 0
    busy = run_dir(sandbox, "ss", "timed_2")
    (busy / "status.json").write_text(json.dumps({"status": "gpu_busy"}))
    (run_dir(sandbox, "ss", "trace_1") / "status.json").unlink()
    capsys.readouterr()
    code, rows, _ = table(sandbox)
    errors = capsys.readouterr().err.splitlines()
    assert code == 0 and rows["ss"]["n_timed"] == "2"
    assert errors == [f"collect: {busy}: gpu_busy",
                      f"collect: {run_dir(sandbox, 'ss', 'trace_1')}: no readable status.json"]


def test_snapshots_only(sandbox, monkeypatch):
    made = stub_router(monkeypatch, good_report)
    assert matrix("--snapshots-only") == 0
    assert made == [] and not (sandbox / "runs").exists()


def test_collect_maps_the_columns(sandbox, monkeypatch):
    stub_router(monkeypatch, lambda c, n: {**good_report(c, n), **(
        {"rr_s": 2.0 + 2 * c.rep, "maze_s": float(c.rep)} if c.router == "ss" else {})})
    assert matrix(routers="ss,gamer", modes="timed,trace", repeats="2") == 0
    code, rows, _ = table(sandbox)
    assert code == 0
    ss, gamer = rows["ss"], rows["gamer"]
    assert (ss["design"], ss["init"], ss["n_timed"]) == ("ispd18_test1", "z", "2")
    assert (float(ss["score"]), int(ss["disconnected_nets"])) == (100.0, 0)
    assert (float(ss["rr_s_mean"]), float(ss["rr_s_std"])) == (5.0, pytest.approx(2**0.5))
    assert (float(ss["maze_s_mean"]), float(ss["peak_gpu_mb"])) == (1.5, 3.0)
    assert [ss[k] for k in ("nets_rerouted", "batches", "max_batch", "launches_total", "attachments",
                            "dram_read_B", "dram_write_B", "dram_read_dense_B",
                            "dram_write_dense_B", "nondeterministic")] == \
        ["3", "2", "2", "30", "5", "11", "12", "13", "14", "0"]
    assert float(gamer["rr_s_mean"]) == 1.5  # without the pattern routing iteration
    assert [gamer[k] for k in ("nets_rerouted", "batches", "launches_total", "attachments",
                               "maze_s_mean", "dram_read_B")] == ["3", "2", "40", "5", "", ""]
    assert float(gamer["peak_gpu_mb"]) == 2.0
    assert float(ss["trace_wall_s"]) > 0 and float(gamer["trace_wall_s"]) > 0
    assert list(ss) == collect.COLUMNS
    # the sizes of the rip-up stage: not in this report, and never for GAMER
    assert [ss[k] for k in collect.RIPUP] == [gamer[k] for k in collect.RIPUP] == [""] * 5


def test_collect_has_the_sizes_of_the_ripup_stage(sandbox, monkeypatch):
    sizes = {"nets_candidate": 9, "nets_changed": 8, "terminals": 21, "wire_edges_ripped": 70,
             "vias_ripped": 30}
    stub_router(monkeypatch, lambda c, n: {**good_report(c, n), **sizes})
    assert matrix(routers="ss,gamer", repeats="2") == 0
    code, rows, _ = table(sandbox)
    assert code == 0 and collect.COLUMNS[-5:] == collect.RIPUP == list(sizes)
    assert [rows["ss"][k] for k in sizes] == [str(v) for v in sizes.values()]
    assert [rows["gamer"][k] for k in sizes] == [""] * 5


def test_collect_has_the_median_and_range_of_rr_s(sandbox, monkeypatch):
    times = {1: 7.0, 2: 2.0, 3: 3.0}
    stub_router(monkeypatch, lambda c, n: {**good_report(c, n), "rr_s": times[c.rep]})
    assert matrix(repeats="3") == 0
    assert matrix(routers="full", modes="trace") == 0  # no timed run
    _, rows, _ = table(sandbox)
    names = ["rr_s_median", "rr_s_min", "rr_s_max"]
    first = collect.COLUMNS.index("xplace_check")  # before the columns of the checks
    assert collect.COLUMNS[first - 3:first] == names
    assert [float(rows["ss"][name]) for name in names] == [3.0, 2.0, 7.0]
    assert [rows["full"][name] for name in names] == ["", "", ""]


def test_collect_flags_nondeterminism(sandbox, monkeypatch):
    stub_router(monkeypatch, good_report)
    assert matrix(routers="ss,gamer", repeats="2") == 0
    for router in ("ss", "gamer"):
        path = run_dir(sandbox, router, "timed_2") / "eval.json"
        path.write_text(json.dumps({**EVAL, "score": 200.0}))
    code, rows, text = table(sandbox)
    assert code == 1 and "!nondeterministic" in text
    assert rows["ss"]["nondeterministic"] == "!nondeterministic"
    assert rows["gamer"]["nondeterministic"] == "1" and float(rows["gamer"]["score"]) == 150.0
    # GAMER alone is not an error
    for child in (run_dir(sandbox, "ss", "timed_2")).iterdir():
        child.unlink()
    code, rows, text = table(sandbox)
    assert code == 0 and "!" not in text and rows["gamer"]["nondeterministic"] == "1"


def test_collect_flags_another_solution_with_equal_quality(sandbox, monkeypatch):
    stub_router(monkeypatch, lambda c, n: {**good_report(c, n), "solution": f"routes {c.rep}"})
    assert matrix(repeats="2") == 0
    code, rows, _ = table(sandbox)
    assert code == 1 and rows["ss"]["nondeterministic"] == "!nondeterministic"


def test_collect_flags_a_trace_that_differs(sandbox, monkeypatch):
    stub_router(monkeypatch, lambda c, n: {**good_report(c, n), "solution": c.mode})
    assert matrix(routers="ss,gamer", modes="timed,trace") == 0
    code, rows, _ = table(sandbox)
    assert code == 1 and rows["ss"]["nondeterministic"] == "!trace_differs"
    assert rows["gamer"]["nondeterministic"] == "0"
    assert (rows["ss"]["trace_differs"], rows["gamer"]["trace_differs"]) == ("1", "1")
    for child in run_dir(sandbox, "ss", "trace_1").iterdir():
        child.unlink()
    code, rows, _ = table(sandbox)  # of GAMER it is a mark, not an error
    assert code == 0
    assert (rows["ss"]["trace_differs"], rows["gamer"]["trace_differs"]) == ("", "1")


def test_collect_compares_the_evaluator_with_xplace(sandbox, monkeypatch, capsys):
    stub_router(monkeypatch, good_report)
    assert matrix(routers="ss,gamer", modes="timed,trace", repeats="2") == 0
    code, rows, _ = table(sandbox)
    assert code == 0 and rows["gamer"]["trace_differs"] == "0"
    names = ["xplace_check", "ovfl_nets_xplace", "empty_route_nets"]
    assert [rows["gamer"][name] for name in names] == ["ok", "1", "0"]
    assert [rows["ss"][name] for name in names] == ["", "", "0"]

    # nets without any route: only the evaluator counts them; est_shorts within the tolerance
    for run in ("timed_1", "timed_2", "trace_1"):
        path = run_dir(sandbox, "gamer", run) / "eval.json"
        path.write_text(json.dumps({**EVAL, "ovfl_nets": 53, "empty_route_nets": 52,
                                    "est_shorts": 0.50001}))
    code, rows, _ = table(sandbox)
    assert code == 0
    assert [rows["gamer"][name] for name in names] == ["ok", "1", "52"]

    # different fields differ in two runs, one of them the trace run
    capsys.readouterr()
    for run, changes in (("timed_2", {"vias": 5}), ("trace_1", {"gr_wl": 10.001, "ovfl_nets": 2,
                                                                "est_shorts": 0.51})):
        path = run_dir(sandbox, "gamer", run) / "eval.json"
        path.write_text(json.dumps({**EVAL, **changes}))
    code, rows, _ = table(sandbox)
    assert code == 1
    assert rows["gamer"]["xplace_check"] == "mismatch: vias, gr_wl, est_shorts, ovfl_nets"
    errors = capsys.readouterr().err.splitlines()
    assert errors == [
        f"collect: {run_dir(sandbox, 'gamer', 'timed_2')}: the evaluator disagrees with Xplace: "
        "vias 5, expected 4",
        f"collect: {run_dir(sandbox, 'gamer', 'trace_1')}: the evaluator disagrees with Xplace: "
        "gr_wl 10.001, expected 10.0, est_shorts 0.51, expected 0.5, ovfl_nets 2, expected 1"]


def test_collect_does_not_pass_a_value_that_xplace_lacks(sandbox, monkeypatch):
    stub_router(monkeypatch, lambda c, n: {**good_report(c, n), "est_shorts": None})
    assert matrix(routers="gamer") == 0
    code, rows, _ = table(sandbox)
    assert code == 1 and rows["gamer"]["xplace_check"] == "mismatch: est_shorts"


def test_collect_has_the_range_of_the_peak(sandbox, monkeypatch):
    stub_router(monkeypatch, lambda c, n: {
        **good_report(c, n), "peak_gpu_bytes": (3 + (c.rep if c.router == "full" else 0)) << 20})
    assert matrix(routers="ss,full", repeats="2") == 0
    assert matrix(routers="ss_sr") == 0  # one run has no range
    code, rows, _ = table(sandbox)
    assert code == 0
    names = ("peak_gpu_mb", "peak_gpu_mb_min", "peak_gpu_mb_max")
    assert [[rows[router][name] for name in names] for router in ("ss", "full", "ss_sr")] == [
        ["3.0", "3.0", "3.0"], ["5.0", "4.0", "5.0"], ["3.0", "", ""]]


@pytest.mark.parametrize("argv", [
    ["--designs", "nope", "--init", "z", "--routers", "ss", "--tag", "t"],
    ["--designs", "dev", "--init", "z", "--routers", "nope", "--tag", "t"],
    ["--designs", "dev", "--init", "z", "--routers", "ss", "--modes", "nope", "--tag", "t"],
])
def test_unknown_design_is_rejected(argv):
    with pytest.raises(SystemExit):
        run_matrix.main(argv)


# ---- GPU: the ANBE parameters on the real router ----

@pytest.mark.gpu
def test_anbe_parameters_reach_the_real_router(tmp_path, monkeypatch, snap_ispd19_test3_z):
    frozen = tmp_path / "frozen.json"
    settings = json.loads(run_matrix.FROZEN.read_text())
    monkeypatch.setattr(run_matrix, "FROZEN", frozen)
    monkeypatch.setattr(run_matrix, "RUNS", tmp_path / "runs")

    def run(tag, anbe):
        frozen.write_text(json.dumps({**settings, "anbe": anbe}))
        assert run_matrix.main(["--designs", "ispd19_test3", "--init", "z", "--routers", "ss_anbe",
                                "--modes", "trace", "--gpu", str(SGR_GPU), "--tag", tag]) == 0
        out = tmp_path / "runs" / tag / "ispd19_test3" / "z" / "ss_anbe" / "trace_1"
        return (out, json.loads((out / "status.json").read_text()),
                json.loads((out / "summary.json").read_text()))

    out, plain, summary = run("default", {})
    assert plain["status"] == "ok" and not (out / "anbe.kv").exists()
    # every field of AnbeParams; layerWeight as the router fills it in for this design
    every = summary["anbe_params"]
    weights = every["layerWeight"]
    assert len(weights) > 1
    assert every == {"fTopo": [0.2, 0.5, 1], "pctl": 0.9, "sideStrip": 2,
                     "theta": [0.9, 0.95, 0.99], "kappa": 8, "rhoStar": 3, "layerWeight": weights,
                     "usableMin": 0.1}

    out, listed, again = run("listed", every)
    assert "--anbe-params" in (out / "cmd.txt").read_text()
    assert listed["status"] == "ok" and again["anbe_params"] == every
    assert listed["solution_sha256"] == plain["solution_sha256"]

    out, changed, other = run("changed", {**every, "kappa": 2})
    assert changed["status"] == "ok" and "kappa=2\n" in (out / "anbe.kv").read_text()
    assert "--anbe-params" in (out / "cmd.txt").read_text()
    assert other["anbe_params"]["kappa"] == 2 and other["max_batch"] != summary["max_batch"]
    assert changed["solution_sha256"] != plain["solution_sha256"]
