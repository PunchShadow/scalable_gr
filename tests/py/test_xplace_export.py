import json

import numpy as np
import pytest

from helpers import run_worker
from sgr import evaluate, snapio

pytestmark = pytest.mark.gpu

# (gr_wl, vias, ovfl_nets) of the stock build, results_old/gamer_iccad2019/summary.csv
STOCK = {"ispd18_test1": (367065.0, 19556, 0), "ispd19_test3": (798870.0, 51876, 154)}
STOCK_OVFL_AFTER_PR = {"ispd18_test1": 0, "ispd19_test3": 149}


def assert_consistent(snap):
    """Array sizes, offsets and access points fit the grid and the net count."""
    L, X, Y, N = (snap[k] for k in ("L", "X", "Y", "N"))
    nets = len(snap["netNoroute"])
    for key in ("capacity", "wireDist", "fixedLength", "fixedUsage", "wires", "vias"):
        assert snap[key].size == L * N * N, key
    for key in ("unitShortVioCost", "layerWidth", "layerPitch"):
        assert snap[key].size == L, key
    assert snap["ovflNet"].size == nets and snap["netBox"].size == 4 * nets
    for off, count in (("netPinOff", snap["pinApOff"].size - 1), ("pinApOff", snap["apCell"].size),
                       ("netWireOff", snap["wireSeg"].size // 2), ("netViaOff", snap["viaCell"].size)):
        assert snap[off][0] == 0 and snap[off][-1] == count, off
        assert np.all(np.diff(snap[off]) >= 0), off
    assert snap["netPinOff"].size == snap["netWireOff"].size == snap["netViaOff"].size == nets + 1

    # access points decode to cells inside the layout; netBox is their bounding box
    layer, across, along = np.unravel_index(snap["apCell"], (L, N, N))
    vertical = ((layer & 1) ^ snap["m1dir"]) == 1
    x, y = np.where(vertical, across, along), np.where(vertical, along, across)
    assert x.max() < X and y.max() < Y
    first_ap = snap["pinApOff"][snap["netPinOff"][:-1]]
    box = np.stack([op.reduceat(v, first_ap) for op, v in
                    ((np.minimum, x), (np.minimum, y), (np.maximum, x), (np.maximum, y))], axis=1)
    assert np.array_equal(snap["netBox"].reshape(-1, 4), box)

    # a noroute net has no route
    routed = (np.diff(snap["netWireOff"]) > 0) | (np.diff(snap["netViaOff"]) > 0)
    assert not np.any(routed & (snap["netNoroute"] == 1))


@pytest.mark.parametrize("design", STOCK)
def test_export_matches_stock_and_evaluator(design, tmp_path):
    res = run_worker(design, init="z", rrr_iters=1, snapshot_out=tmp_path / "a.snap",
                     solution_out=tmp_path / "a.sol", summary_out=tmp_path / "a.json")
    assert (res["gr_wl"], res["gr_vias"], res["ovfl_nets"]) == STOCK[design]
    assert json.loads((tmp_path / "a.json").read_text()) == res

    snap = snapio.read_snapshot(tmp_path / "a.snap")
    sol = snapio.read_solution(tmp_path / "a.sol")
    assert (snap["design"], snap["init"]) == (design, "z")
    assert (sol["design"], sol["router"], sol["variant"]) == (design, "gamer", "")
    assert (snap["L"], snap["X"], snap["Y"]) == (res["layers"], res["grid_x"], res["grid_y"])
    assert_consistent(snap)
    assert snap["ovflNet"].sum() == STOCK_OVFL_AFTER_PR[design]
    assert int(res["pr_state_hash"], 16) == snapio.state_hash(snap)

    ev = evaluate.evaluate(snap, sol)
    assert ev["gr_wl"] == pytest.approx(res["gr_wl"], rel=1e-6) and ev["vias"] == res["gr_vias"]
    assert ev["ovfl_nets"] == res["ovfl_nets"]
    assert ev["est_shorts"] == pytest.approx(res["est_shorts"], rel=1e-4, abs=1e-6)

    # the exported initial routes reproduce GGR's demand and overflow marks
    init = {k: snap[k] for k in ("netWireOff", "wireSeg", "netViaOff", "viaCell")}
    wires, vias = evaluate.rebuild_demand(snap, init)
    assert np.array_equal(wires, snap["wires"]) and np.array_equal(vias, snap["vias"])
    marks = evaluate.overflow_nets(snap, init, *evaluate.overflow_marks(snap, wires, vias))
    empty = (np.diff(snap["netWireOff"]) == 0) & (np.diff(snap["netViaOff"]) == 0)
    assert np.array_equal(marks | (empty & (snap["netNoroute"] == 0)), snap["ovflNet"] == 1)


def test_hash_without_snapshot(tmp_path):
    """A timed run writes no snapshot but still proves which state it started from."""
    with_snapshot = run_worker("ispd19_test3", rrr_iters=0, snapshot_out=tmp_path / "a.snap")
    without = run_worker("ispd19_test3", rrr_iters=1)
    assert without["pr_state_hash"] == with_snapshot["pr_state_hash"]
    assert int(without["pr_state_hash"], 16) == snapio.state_hash(snapio.read_snapshot(tmp_path / "a.snap"))


def test_snapshot_fixture(snap_ispd19_test3_z):
    snap = snapio.read_snapshot(snap_ispd19_test3_z)
    assert snap["design"] == "ispd19_test3" and snap["ovflNet"].sum() == 149
