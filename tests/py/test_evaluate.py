"""The evaluator on S1, plus hand-computed cases for what S1 does not reach."""
import json
import os
import subprocess

import numpy as np
import pytest

from helpers import PY, SGR
from sgr import evaluate, snapio, synth

N = 32  # S1 grid: layers 1 and 3 vertical, 2 and 4 horizontal


def s1_solution(s):  # the snapshot's initial routes, taken as a solution
    return dict(design="S1", router="init", variant="", netWireOff=s["netWireOff"], wireSeg=s["wireSeg"],
                netViaOff=s["netViaOff"], viaCell=s["viaCell"])


def horizontal(layer, x, y):
    return layer * N * N + y * N + x


def vertical(layer, x, y):
    return layer * N * N + x * N + y


def test_s1_metrics():
    s = synth.make_s1()
    r = evaluate.evaluate(s, s1_solution(s))
    assert r["wl_edges"] == 35 and r["vias"] == 18
    assert r["gr_wl"] == 35 * 3000 / 200
    assert r["ovfl_edges"] == 4 and abs(r["overflow_sum"] - 4 * (1.5 * 0.5**0.5 - 1)) < 1e-4
    assert r["est_shorts"] == 0.0
    assert r["ovfl_nets"] == 4 and r["empty_route_nets"] == 1
    assert r["vias_in_pin"] == 0 and r["score_excl_pin"] == r["score"]
    assert r["score"] == pytest.approx(0.5 * r["gr_wl"] + 4 * 18 + 500 * r["est_shorts"])
    assert r["design"] == "S1" and r["router"] == "init"


def test_vias_inside_a_pin():
    """Net 0 of S1 with more access points: counted are the vias with both ends in one pin."""
    s = synth.make_s1()
    first = [horizontal(0, 1, 1), vertical(1, 1, 1), horizontal(2, 1, 1)]  # pin 0, layers 0 to 2
    s["apCell"] = np.concatenate([first, s["apCell"][1:]]).astype(np.int32)
    s["pinApOff"] = s["pinApOff"].copy()
    s["pinApOff"][1:] += 2
    sol = s1_solution(s)
    r = evaluate.evaluate(s, sol)
    assert (r["vias"], r["vias_in_pin"]) == (18, 2)
    assert r["score_excl_pin"] == r["score"] - 4 * 2

    # a second copy of the lower via counts; net 1 using the same via does not
    sol["viaCell"] = np.concatenate([[first[0]], s["viaCell"][:4], [first[0]], s["viaCell"][4:]])
    sol["netViaOff"] = s["netViaOff"] + np.array([0, 1, 2, 2, 2, 2, 2], np.int32)
    r = evaluate.evaluate(s, sol)
    assert (r["vias"], r["vias_in_pin"]) == (20, 3)
    assert r["score_excl_pin"] == pytest.approx(0.5 * r["gr_wl"] + 4 * 17 + 500 * r["est_shorts"])


def test_s1_demand_matches_snapshot():
    s = synth.make_s1()
    w, v = evaluate.rebuild_demand(s, s1_solution(s))
    assert w.dtype == np.int32 and v.dtype == np.int32
    assert np.array_equal(w, s["wires"]) and np.array_equal(v, s["vias"])


def test_s1_overflow_edges():
    s = synth.make_s1()
    wire_ovfl, via_ovfl = evaluate.overflow_marks(s, s["wires"], s["vias"])
    valid_layers = np.flatnonzero(wire_ovfl & (s["capacity"] > 0))
    assert list(valid_layers) == [horizontal(2, x, 1) for x in (3, 4, 5, 7)]
    demand = evaluate.wire_demand(s, s["wires"], s["vias"])
    assert demand.dtype == np.float32
    assert demand[horizontal(2, 3, 1)] == pytest.approx(3 + 1.5 * 0.5**0.5)


def test_s1_overflow_nets():
    s = synth.make_s1()
    sol = s1_solution(s)
    w, v = evaluate.rebuild_demand(s, sol)
    marks = evaluate.overflow_nets(s, sol, *evaluate.overflow_marks(s, w, v))
    assert list(np.flatnonzero(marks)) == [0, 1, 2]  # net 5 is decided by connectivity, not here


def test_duplicate_edge_counts_twice():
    s = synth.make_s1()
    sol = s1_solution(s)
    first, end = s["netWireOff"][3], s["netWireOff"][4]
    assert end - first == 1
    seg = s["wireSeg"][2 * first:2 * end]
    sol["wireSeg"] = np.concatenate([s["wireSeg"][:2 * end], seg, s["wireSeg"][2 * end:]])
    sol["netWireOff"] = s["netWireOff"].copy()
    sol["netWireOff"][4:] += 1

    w, v = evaluate.rebuild_demand(s, sol)
    edges = [horizontal(2, x, 8) for x in range(1, 10)]
    assert list(w[edges]) == [2] * 9
    extra = w - s["wires"]
    assert list(np.flatnonzero(extra)) == edges and np.all(extra[edges] == 1)
    assert np.array_equal(v, s["vias"])
    assert evaluate.evaluate(s, sol)["wl_edges"] == 35 + 9


def test_via_overflow_marks_net_through_either_end():
    s = synth.make_s1()
    # The via of net 4's cell (6,4) from layer 1 to 2: blocking either end's wires marks it.
    lower, upper = vertical(1, 6, 4), horizontal(2, 6, 4)
    sol = s1_solution(s)
    sol["viaCell"] = np.append(s["viaCell"][:s["netViaOff"][5]], lower).astype(np.int32)
    sol["netViaOff"] = s["netViaOff"].copy()
    sol["netViaOff"][5:] += 1
    for blocked in (lower, upper):
        t = dict(s, fixedUsage=s["fixedUsage"].copy())
        t["fixedUsage"][blocked] = 10.0  # used area 5 > capacity 4
        wires, vias = evaluate.rebuild_demand(t, sol)
        _, via_ovfl = evaluate.overflow_marks(t, wires, vias)
        assert via_ovfl[lower]
        no_wire = np.zeros_like(via_ovfl)
        assert list(np.flatnonzero(evaluate.overflow_nets(t, sol, no_wire, via_ovfl))) == [4]


@pytest.mark.parametrize("layer, step", [(1, "stepY"), (2, "stepX")])
def test_est_shorts_area_and_via_terms(layer, step):
    """m1dir = 0: odd (vertical) layers scale by stepY, even layers by stepX."""
    s = synth.make_s1()
    s["stepX"], s["stepY"] = 3000, 5000
    edge = (vertical if layer == 1 else horizontal)(layer, 2, 3)
    s["fixedUsage"][edge] = 6.0  # 2 over capacity 4
    sol = dict(design="S1", router="none", variant="", netWireOff=np.zeros(7, np.int32),
               wireSeg=np.zeros(0, np.int32), netViaOff=np.array([0, 1, 1, 1, 1, 1, 1], np.int32),
               viaCell=np.array([edge], np.int32))
    via_dmd = np.float32(1.5 * 0.5**0.5)  # one via on one end of the edge
    area = 100 * s[step] / 1000 / 200 / 200
    assert evaluate.evaluate(s, sol)["est_shorts"] == pytest.approx(2 * area + via_dmd, rel=1e-6)
    assert not evaluate.rebuild_demand(s, sol)[0].any()


def test_est_shorts_covers_xplace_tensor_slots_only():
    """Xplace's (L, X, Y) tensors hold the slot after a row's last edge, not what lies beyond."""
    s = synth.make_s1()
    s["fixedUsage"][horizontal(2, 11, 3)] = 1.0  # last x of the grid: in the tensor
    s["fixedUsage"][horizontal(2, 12, 3)] = 1.0  # outside X x Y: not in it
    s["fixedUsage"][horizontal(2, 0, 10)] = 1.0
    r = evaluate.evaluate(s, s1_solution(s))
    assert r["est_shorts"] == pytest.approx(100 * 3000 / 1000 / 200 / 200, rel=1e-6)
    assert r["ovfl_edges"] == 4  # none of the three is a valid edge


def run_cli(*args):
    env = dict(os.environ, PYTHONPATH=str(SGR / "tools"))
    return subprocess.run([PY, "-m", "sgr.evaluate", *map(str, args)], env=env,
                          capture_output=True, text=True, check=False)


def test_cli_exit_codes(tmp_path):
    s = synth.make_s1()
    snap, sol, out, ref = (tmp_path / n for n in ("s1.snap", "s1.sol", "eval.json", "r.json"))
    snapio.write_snapshot(snap, s)
    snapio.write_solution(sol, s1_solution(s))
    base = ("--snapshot", snap, "--solution", sol, "--out", out)

    p = run_cli(*base)
    assert p.returncode == 0, p.stderr
    result = json.loads(out.read_text())
    assert result == evaluate.evaluate(s, s1_solution(s))

    good = {"gr_wl": 525.0, "gr_vias": 18, "ovfl_nets": 4, "est_shorts": 0.0, "other": "x"}
    ref.write_text(json.dumps(good))
    p = run_cli(*base, "--xplace-json", ref)
    assert p.returncode == 0, p.stdout + p.stderr

    ref.write_text(json.dumps(dict(good, gr_wl=525.01, gr_vias=19, ovfl_nets=3, est_shorts=1.0)))
    p = run_cli(*base, "--xplace-json", ref)
    assert p.returncode == 1
    for field, ours, theirs in (("gr_wl", "525.0", "525.01"), ("gr_vias", "18", "19"),
                                ("ovfl_nets", "4", "3"), ("est_shorts", "0.0", "1.0")):
        line = next(line for line in p.stdout.splitlines() if line.startswith(field + ":"))
        assert ours in line and theirs in line

    bad = tmp_path / "bad.bin"
    bad.write_bytes(b"not a container")
    missing = tmp_path / "missing.sol"
    p = run_cli("--snapshot", snap, "--solution", missing, "--out", out)
    assert p.returncode == 2 and str(missing) in p.stderr
    for args in (("--snapshot", bad, "--solution", sol, "--out", out),
                 ("--snapshot", snap, "--solution", bad, "--out", out),
                 (*base, "--xplace-json", bad)):
        p = run_cli(*args)
        assert p.returncode == 2 and str(bad) in p.stderr, p.stderr

    ref.write_text(json.dumps({"gr_wl": 525.0}))  # required keys missing
    p = run_cli(*base, "--xplace-json", ref)
    assert p.returncode == 2 and str(ref) in p.stderr

    short = s1_solution(s)  # readable, but one net too few for this snapshot
    short["netWireOff"] = short["netWireOff"][:-1]
    snapio.write_solution(sol, short)
    p = run_cli(*base)
    assert p.returncode == 2 and str(sol) in p.stderr
