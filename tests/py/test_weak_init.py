import json

import numpy as np
import pytest

from helpers import ROOT, is_stale, run_check, run_worker
from sgr import snapio, weak_gate, xplace_worker

STOCK_DIR = ROOT / "results_old" / "gamer_iccad2019"
# (gr_wl, gr_vias, ovfl_nets, est_shorts) of the stock build, STOCK_DIR/summary.csv
STOCK = {"ispd18_test1": (367065.0, 19556, 0, 0.0),
         "ispd19_test3": (798870.0, 51876, 154, 209.707763671875)}


# ---- GPU: the modes and the route buffer ----

@pytest.mark.gpu
@pytest.mark.parametrize("design", STOCK)
@pytest.mark.parametrize("options", [{"no_sgr_params": True}, {"init": "z"}],
                         ids=["no_sgr_parameter", "explicit_z"])
def test_default_unchanged(design, options, tmp_path):
    res = run_worker(design, rrr_iters=1, guide_out=tmp_path / "a.guide", **options)
    assert (res["gr_wl"], res["gr_vias"], res["ovfl_nets"], res["est_shorts"]) == STOCK[design]
    # compare as a bool: pytest would try to diff two files of several MB
    same = (tmp_path / "a.guide").read_bytes() == (STOCK_DIR / "guides" / f"{design}.guide").read_bytes()
    assert same, "guide file differs from stock"
    # proves that the first case really set no sgr_* parameter
    assert (res["pr_state_hash"] is None) == ("no_sgr_params" in options)


def far_bends(snap):
    """Among two-pin nets with one (x, y) per pin: wires whose track is > 1 cell from both pins."""
    N, count, wires_seen = snap["N"], 0, 0

    def xy(cell):
        layer, across, along = cell // (N * N), cell // N % N, cell % N
        vertical = ((layer & 1) ^ snap["m1dir"]) == 1
        return ((across, along) if vertical else (along, across)), vertical

    for net in np.flatnonzero(np.diff(snap["netPinOff"]) == 2):
        first = snap["netPinOff"][net]
        pins = []
        for pin in (first, first + 1):
            cells = snap["apCell"][snap["pinApOff"][pin]:snap["pinApOff"][pin + 1]]
            pins.append({xy(int(c))[0] for c in cells})
        if any(len(p) != 1 for p in pins):
            continue
        (x1, y1), (x2, y2) = (next(iter(p)) for p in pins)
        for start, _ in snap["wireSeg"].reshape(-1, 2)[snap["netWireOff"][net]:snap["netWireOff"][net + 1]]:
            (x, y), vertical = xy(int(start))
            wires_seen += 1
            count += (min(abs(x - x1), abs(x - x2)) if vertical else min(abs(y - y1), abs(y - y2))) > 1
    assert wires_seen > 0
    return count


@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["blind", "nearl", "nearl_blind"])
def test_weak_modes_route_every_net(mode, tmp_path):
    z = run_worker("ispd19_test3", init="z", rrr_iters=0, snapshot_out=tmp_path / "z.snap")
    r = run_worker("ispd19_test3", init=mode, rrr_iters=0, snapshot_out=tmp_path / "w.snap")
    a, b = snapio.read_snapshot(tmp_path / "z.snap"), snapio.read_snapshot(tmp_path / "w.snap")
    for k in ("capacity", "wireDist", "fixedUsage", "fixedLength", "apCell", "netNoroute",
              "unitShortVioCost"):
        assert np.array_equal(a[k], b[k]), k  # weak changes no capacity, grid or netlist
    assert a["unitViaCost"] == b["unitViaCost"]
    assert (a["init"], b["init"]) == ("z", mode)
    assert r["pr_state_hash"] != z["pr_state_hash"]
    assert r["pr_routed_nets"] == z["pr_routed_nets"] == 7914
    assert z["pr_ovfl_nets"] == a["ovflNet"].sum() == 149
    assert r["pr_ovfl_nets"] == b["ovflNet"].sum()
    if "blind" in mode:
        assert r["pr_ovfl_nets"] > z["pr_ovfl_nets"]
    assert far_bends(a) > 0
    assert (far_bends(b) == 0) == ("nearl" in mode)
    z_check, w_check = run_check(tmp_path / "z.snap"), run_check(tmp_path / "w.snap")
    assert w_check["pr_failed_nets"] <= z_check["pr_failed_nets"]
    assert len(w_check["disconnected"]) <= len(z_check["disconnected"])
    assert w_check["demand_matches_snapshot"] and w_check["ovfl_matches_snapshot"]


@pytest.mark.gpu
def test_route_buffer_overflow_is_reported(capsys):
    base = run_worker("ispd19_test3", init="z", rrr_iters=1)
    assert base["route_buf_overflow"] == 0
    assert "route buffer" not in capsys.readouterr().err
    m = base["max_route_len_per_pin"]
    # m is the smallest limit without an overflow
    assert run_worker("ispd19_test3", rrr_iters=1, route_len_per_pin=m)["route_buf_overflow"] == 0
    r = run_worker("ispd19_test3", init="z", rrr_iters=1, route_len_per_pin=m - 1)
    assert r["route_buf_overflow"] > 0 and r["max_route_len_per_pin"] == m
    assert "route buffer" in capsys.readouterr().err
    # the limit only reports: the buffer is never smaller than stock, so the result is the same
    assert (r["gr_wl"], r["gr_vias"], r["ovfl_nets"], r["est_shorts"]) == STOCK["ispd19_test3"]


@pytest.mark.gpu
def test_larger_route_buffer_keeps_the_result():
    r = run_worker("ispd19_test3", init="z", rrr_iters=1, route_len_per_pin=200)
    assert (r["gr_wl"], r["gr_vias"], r["ovfl_nets"], r["est_shorts"]) == STOCK["ispd19_test3"]
    assert r["route_buf_overflow"] == 0


# ---- CPU ----

def test_init_weak_resolves_to_frozen_mode(tmp_path):
    frozen = tmp_path / "frozen.json"
    frozen.write_text(json.dumps({"weak_mode": "nearl_blind"}))
    assert xplace_worker.resolve_init("weak", frozen) == "nearl_blind"
    assert xplace_worker.resolve_init("blind", frozen) == "blind"


def test_init_weak_fails_while_unset(tmp_path, monkeypatch, capsys):
    frozen = tmp_path / "frozen.json"
    frozen.write_text(json.dumps({"weak_mode": None}))
    monkeypatch.setattr(xplace_worker, "FROZEN", frozen)
    with pytest.raises(SystemExit) as error:
        xplace_worker.main(["--design", "ispd19_test3", "--init", "weak"])
    assert error.value.code == 2
    assert "weak_mode" in capsys.readouterr().err


@pytest.mark.parametrize("option", ["--trace-dir", "--dump-cost", "--run-id"])
def test_no_sgr_params_excludes_measurement_options(option, capsys):
    with pytest.raises(SystemExit) as error:
        xplace_worker.main(["--design", "ispd19_test3", "--no-sgr-params", option, "x"])
    assert error.value.code == 2 and "--no-sgr-params excludes" in capsys.readouterr().err


def test_run_id_must_fit_a_csv_field(capsys):
    with pytest.raises(SystemExit) as error:
        xplace_worker.main(["--design", "ispd19_test3", "--run-id", "a,b"])
    assert error.value.code == 2 and "--run-id" in capsys.readouterr().err


GOOD = {"ispd18_test5": 0.5, "ispd19_test9": 0.3, "ispd19_test9_metal5": 0.9}


@pytest.mark.parametrize("ratios, expected", [
    (GOOD, True),
    ({**GOOD, "ispd19_test9": 0.1999}, False),
    ({**GOOD, "ispd19_test9": 0.20}, True),
    ({}, False),
    ({"ispd18_test5": 0.5}, False),  # an unmeasured design is not a pass
])
def test_mode_passes(ratios, expected):
    assert weak_gate.mode_passes(ratios) is expected


def fake_worker(ovfl):
    """Stand-in for the worker: `ovfl[mode]` overflow nets out of 100 on every design."""
    def launch(design, init, rrr_iters, gpu):
        assert rrr_iters == 0
        return {"pr_routed_nets": 100, "pr_ovfl_nets": ovfl[init], "route_buf_overflow": 0,
                "max_route_len_per_pin": 40}
    return launch


@pytest.mark.parametrize("ovfl, code, weak_mode", [
    ({"z": 1, "blind": 19, "nearl_blind": 20}, 0, "nearl_blind"),
    ({"z": 1, "blind": 30, "nearl_blind": 60}, 0, "blind"),  # first in order, not the largest
    ({"z": 1, "blind": 5, "nearl_blind": 19}, 2, None),
])
def test_gate(ovfl, code, weak_mode, tmp_path, monkeypatch, capsys):
    frozen, table = tmp_path / "frozen.json", tmp_path / "weak_gate.json"
    frozen.write_text(json.dumps({"weak_mode": None, "rounds": 5}))
    monkeypatch.setattr(weak_gate, "FROZEN", frozen)
    monkeypatch.setattr(weak_gate, "TABLE", table)
    monkeypatch.setattr(weak_gate, "launch", fake_worker(ovfl))
    assert weak_gate.main(["--modes", "blind,nearl_blind", "--gpu", "1"]) == code
    assert json.loads(frozen.read_text()) == {"weak_mode": weak_mode, "rounds": 5}
    saved = json.loads(table.read_text())
    assert saved["weak_mode"] == weak_mode
    for mode in ("z", "blind", "nearl_blind"):  # every mode is recorded, not only the winner
        for design in weak_gate.DESIGNS:
            assert saved["modes"][mode][design]["ratio"] == ovfl[mode] / 100
    out = capsys.readouterr().out
    assert (f"PASS mode={weak_mode}" in out) if code == 0 else ("PASS" not in out)


def test_is_stale(tmp_path):
    import os
    target, source = tmp_path / "a.snap", tmp_path / "a.patch"
    source.write_text("")
    assert is_stale(target, [source])
    target.write_text("")
    os.utime(source, (1000, 1000))
    os.utime(target, (2000, 2000))
    assert not is_stale(target, [source])
    os.utime(source, (3000, 3000))
    assert is_stale(target, [source])


# ---- the gate and frozen.json ----

def gate(tmp_path, monkeypatch, frozen_data, worker, modes="blind"):
    frozen = tmp_path / "frozen.json"
    frozen.write_text(json.dumps(frozen_data))
    monkeypatch.setattr(weak_gate, "FROZEN", frozen)
    monkeypatch.setattr(weak_gate, "TABLE", tmp_path / "weak_gate.json")
    monkeypatch.setattr(weak_gate, "launch", worker)
    return frozen, lambda: weak_gate.main(["--modes", modes, "--gpu", "1"])


def test_failed_gate_rerun_clears_the_weak_mode(tmp_path, monkeypatch, capsys):
    frozen, run = gate(tmp_path, monkeypatch, {"weak_mode": "blind", "rounds": 5},
                       fake_worker({"z": 1, "blind": 5}))
    assert run() == 2
    assert json.loads(frozen.read_text()) == {"weak_mode": None, "rounds": 5}
    assert "weak_mode = null" in capsys.readouterr().out


def test_crashed_gate_rerun_clears_the_weak_mode(tmp_path, monkeypatch, capsys):
    def crash(design, init, rrr_iters, gpu):
        raise RuntimeError("worker died")

    frozen, run = gate(tmp_path, monkeypatch, {"weak_mode": "blind", "rounds": 5}, crash)
    with pytest.raises(RuntimeError, match="worker died"):
        run()
    assert json.loads(frozen.read_text()) == {"weak_mode": None, "rounds": 5}
    assert "weak_mode = null" in capsys.readouterr().out


def test_gate_leaves_a_frozen_file_alone(tmp_path, monkeypatch, capsys):
    def never(**kwargs):
        raise AssertionError("measured although the result cannot be written")

    data = {"weak_mode": "nearl", "frozen_commit": "abc123"}
    frozen, run = gate(tmp_path, monkeypatch, data, never)
    before = frozen.read_bytes()
    assert run() == 2
    assert frozen.read_bytes() == before
    assert "frozen_commit" in capsys.readouterr().err


@pytest.mark.parametrize("overflowing", ["z", "blind"])
def test_gate_fails_on_a_route_buffer_overflow(overflowing, tmp_path, monkeypatch, capsys):
    passing = fake_worker({"z": 1, "blind": 50})

    def launch(design, init, rrr_iters, gpu):
        result = passing(design, init, rrr_iters, gpu)
        if init == overflowing and design == weak_gate.DESIGNS[1]:
            result["route_buf_overflow"] = 3
        return result

    frozen, run = gate(tmp_path, monkeypatch, {"weak_mode": "blind"}, launch)
    assert run() == 2
    assert json.loads(frozen.read_text()) == {"weak_mode": None}
    out = capsys.readouterr().out
    assert "route_buf_overflow" in out and "PASS" not in out
