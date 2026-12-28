"""`scalable-gr check` and the evaluator's --check-bin."""
import json
import subprocess

import numpy as np
import pytest

from helpers import CHECK_BIN, run_check
from sgr import evaluate, snapio, synth

S1_UNROUTED = 5  # the net of S1 whose pattern routing "failed"


def cli(*args):
    return subprocess.run([str(CHECK_BIN), *map(str, args)], capture_output=True, text=True)


@pytest.fixture
def s1(tmp_path):
    snap = synth.make_s1()
    path = tmp_path / "s1.snap"
    snapio.write_snapshot(path, snap)
    return snap, path


def routes_of(snap, **changes):
    sol = {key: snap[key] for key in ("netWireOff", "wireSeg", "netViaOff", "viaCell")}
    return {"design": snap["design"], "router": "test", "variant": "", **sol, **changes}


def without_net0_wire(snap):
    """S1's routes with net 0 cut: its only wire segment removed."""
    off = snap["netWireOff"].copy()
    off[1:] -= 1
    return routes_of(snap, netWireOff=off, wireSeg=snap["wireSeg"][2:])


def test_check_s1_snapshot(s1, tmp_path):
    _, path = s1
    expected = {"disconnected": [S1_UNROUTED], "pr_failed_nets": 1,
                "demand_matches_snapshot": True, "ovfl_nets": [0, 1, 2, 5],
                "ovfl_matches_snapshot": True}
    assert run_check(path) == expected
    out = tmp_path / "j.json"
    done = cli("check", "--snapshot", path, "--out", out)
    assert (done.returncode, done.stdout) == (0, "")
    assert json.loads(out.read_text()) == expected


def test_check_reports_mismatches(s1):
    snap, path = s1
    snap["wires"] = snap["wires"].copy()
    snap["wires"][np.flatnonzero(snap["wires"])[0]] += 1
    snap["ovflNet"] = np.zeros_like(snap["ovflNet"])
    snapio.write_snapshot(path, snap)
    j = run_check(path)
    assert not j["demand_matches_snapshot"] and not j["ovfl_matches_snapshot"]


def test_check_solution_agrees_with_evaluator(s1, tmp_path):
    snap, path = s1
    sol = without_net0_wire(snap)
    sol_path = tmp_path / "a.sol"
    snapio.write_solution(sol_path, sol)
    j = run_check(path, sol_path)
    assert set(j) == {"disconnected", "pr_failed_nets", "ovfl_nets"}
    assert j["disconnected"] == [0, 5] and j["pr_failed_nets"] == 1
    marks = evaluate.overflow_nets(snap, sol, *evaluate.overflow_marks(
        snap, *evaluate.rebuild_demand(snap, sol)))
    assert j["ovfl_nets"] == sorted(set(np.flatnonzero(marks).tolist()) | set(j["disconnected"]))


def test_evaluate_check_bin(s1, tmp_path):
    snap, path = s1
    sol_path, out = tmp_path / "a.sol", tmp_path / "eval.json"
    snapio.write_solution(sol_path, without_net0_wire(snap))
    args = ["--snapshot", str(path), "--solution", str(sol_path), "--out", str(out)]
    assert evaluate.main(args) == 0
    assert "disconnected_nets" not in json.loads(out.read_text())
    assert evaluate.main(args + ["--check-bin", str(CHECK_BIN)]) == 0
    assert json.loads(out.read_text())["disconnected_nets"] == 2


@pytest.mark.parametrize("check_bin", ["/nonexistent/scalable-gr", "/bin/false"])
def test_evaluate_check_bin_failure(check_bin, s1, tmp_path, capsys):
    snap, path = s1
    sol_path, out = tmp_path / "a.sol", tmp_path / "eval.json"
    snapio.write_solution(sol_path, routes_of(snap))
    assert evaluate.main(["--snapshot", str(path), "--solution", str(sol_path), "--out", str(out),
                          "--check-bin", check_bin]) == 2
    assert check_bin in capsys.readouterr().err and not out.exists()


@pytest.mark.parametrize("args", [
    [], ["frobnicate"], ["check"], ["check", "--out", "x.json"], ["check", "--snapshot"],
    ["check", "--snapshot", "a", "--bogus", "b"], ["check", "--snapshot", "a", "--snapshot", "a"],
    ["check", "a"],
])
def test_usage_errors(args):
    done = cli(*args)
    assert done.returncode == 2 and "usage:" in done.stderr and done.stdout == ""


def test_bad_input_names_the_file(s1, tmp_path):
    snap, path = s1
    missing = tmp_path / "missing.snap"
    garbage = tmp_path / "garbage"
    garbage.write_bytes(b"not a container")
    broken_snap = tmp_path / "broken.snap"
    snapio.write_snapshot(broken_snap, {**snap, "viaCell": snap["viaCell"][:-1]})
    wrong_nets = tmp_path / "wrong.sol"
    snapio.write_solution(wrong_nets, routes_of(snap, netWireOff=snap["netWireOff"][:-1]))
    cases = [(["--snapshot", missing], missing), (["--snapshot", garbage], garbage),
             (["--snapshot", broken_snap], broken_snap),
             (["--snapshot", path, "--solution", garbage], garbage),
             (["--snapshot", path, "--solution", wrong_nets], wrong_nets),
             (["--snapshot", path, "--out", tmp_path / "no" / "j.json"], tmp_path / "no" / "j.json")]
    for args, culprit in cases:
        done = cli("check", *args)
        assert done.returncode == 2 and str(culprit) in done.stderr, args


@pytest.mark.gpu  # needs the Task 4 snapshot
def test_check_cli_agrees_with_ggr(snap_ispd19_test3_z):
    j = run_check(snap_ispd19_test3_z)
    assert j["demand_matches_snapshot"] and j["ovfl_matches_snapshot"] and len(j["ovfl_nets"]) == 149
    assert j["disconnected"] == [] and j["pr_failed_nets"] == 0
