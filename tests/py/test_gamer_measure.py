"""Counters, timers, trace files and cost dump of GAMER in the Xplace measurement copy."""
import numpy as np
import pandas as pd
import pytest

from helpers import run_worker
from sgr import snapio, trace_check

pytestmark = pytest.mark.gpu

KINDS = ("pr", "cost", "init", "setInf", "minall", "sweepLR", "sweepUD", "path", "routeFG", "ripup",
         "mark", "other", "aux", "trace_count")
QUALITY = ("gr_wl", "gr_vias", "ovfl_nets", "est_shorts", "pr_state_hash")
EXTENSION = ["net", "A_bbox", "D_in_bbox", "D_out_bbox", "ties", "via_edges_checked", "batch_unfinished"]
NET_COLUMNS = ("run_id,design,rr,batch,net,lx,ly,ux,uy,elx,ely,eux,euy,terms,attachments,finish_attach,"
               "retries,stalled").split(",")


def read_csv(path):
    return pd.read_csv(path, low_memory=False)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """The same routing timed and traced: (directory, timed result, traced result)."""
    out = tmp_path_factory.mktemp("gamer")
    timed = run_worker("ispd19_test3", init="z", rrr_iters=1, solution_out=out / "timed.sol",
                       snapshot_out=out / "z.snap")
    traced = run_worker("ispd19_test3", init="z", rrr_iters=1, solution_out=out / "traced.sol",
                        trace_dir=out / "trace", run_id="run7", dump_cost=out / "traced.cost")
    return out, timed, traced


def test_counters(runs):
    _, t, r = runs
    assert t["gr_wl"] == 798870.0 and t["mr_nets"] == 149 and t["mr_batches"] == 47 and t["max_batch"] <= 100
    n = t["launches"]
    assert tuple(n) == KINDS
    n_attach = n["path"]
    assert n_attach >= t["mr_nets"]
    assert n["setInf"] == n_attach and n["routeFG"] == n_attach
    assert n["minall"] == 5 * n_attach == n["sweepLR"] == n["sweepUD"]
    assert n["ripup"] == 1 and n["mark"] == 2 * 3 and n["other"] == 0
    assert n["pr"] > 0 and n["pr"] % 2 == 0
    # per maze batch: 3 fine and 3 coarse cost kernels and 2 prefix sums for each of 8 wire layers
    assert n["cost"] == 3 * (n["pr"] // 2) + (3 + 3 + 2 * 8) * t["mr_batches"]
    assert n["init"] == 2 * t["mr_batches"] + 2 * t["mr_nets"]
    assert n["trace_count"] == 0 and n["aux"] == 2
    assert t["launches_total"] == sum(n.values()) - n["aux"]
    # the trace adds counting kernels and nothing else
    assert r["launches"] == {**n, "trace_count": 16 * n_attach}
    assert r["launches_total"] == t["launches_total"]


def test_timers_and_memory(runs):
    _, t, r = runs
    assert len(t["iter_sec"]) == 2
    assert len(t["ripup_sec"]) == len(t["batch_gen_sec"]) == len(t["mr_sec"]) == 1
    parts = (t["ripup_sec"][0], t["batch_gen_sec"][0], t["mr_sec"][0])
    assert min(parts) > 0 and sum(parts) <= t["iter_sec"][1]
    assert t["cost_sec"] is None
    assert 0 < r["cost_sec"][0] < r["mr_sec"][0]
    assert t["peak_gpu_bytes"] > 0 and t["gpu_bytes_baseline"] > 0


def test_stock_run_issues_no_extra_launch():
    n = run_worker("ispd19_test3", rrr_iters=1, no_sgr_params=True)["launches"]
    assert n["aux"] == n["trace_count"] == n["other"] == 0 and n["path"] > 0


def test_pattern_only_run():
    r = run_worker("ispd19_test3", rrr_iters=0)
    assert (r["mr_nets"], r["mr_batches"], r["max_batch"]) == (0, 0, 0)
    assert len(r["iter_sec"]) == 1 and r["mr_sec"] == []
    assert r["launches"]["path"] == r["launches"]["ripup"] == 0


def test_trace_does_not_change_the_result(runs):
    out, t, r = runs
    assert {k: r[k] for k in QUALITY} == {k: t[k] for k in QUALITY}
    same = (out / "timed.sol").read_bytes() == (out / "traced.sol").read_bytes()
    assert same, "solution file differs between timed and trace mode"


def test_steps(runs):
    out, t, _ = runs
    path = out / "trace" / "steps.csv"
    assert trace_check.check_steps(path) == []
    steps = read_csv(path)
    assert list(steps.columns) == trace_check.STEP_COLUMNS + EXTENSION
    n_attach = t["launches"]["path"]
    assert len(steps) == 18 * n_attach

    assert set(steps["run_id"]) == {"run7"} and set(steps["trace_id"]) == {"ispd19_test3.z.gamer"}
    assert set(steps["design"]) == {"ispd19_test3"} and set(steps["rr"]) == {1}
    assert set(steps["direction"]) == {"both"} and set(steps["unfinished_nets"]) == {1}
    # GAMER runs the kernels of one attachment in this order
    axes = ["reset"] + ["via", "V", "H"] * 5 + ["path", "routeFG"]
    assert steps["axis"].tolist() == axes * n_attach
    rounds = np.array([0] + [r for r in range(1, 6) for _ in range(3)] + [np.nan, np.nan])
    assert np.array_equal(steps["round"].to_numpy(float), np.tile(rounds, n_attach), equal_nan=True)
    assert (steps["step_us"] > 0).all()
    assert steps[["tile_x", "tile_y", "tile_z", "owner_runs", "cross_core_runs", "ties"]].isna().all(axis=None)

    # sizes from the snapshot: layer 0 has no wires, so no sweep covers it
    snap = snapio.read_snapshot(out / "z.snap")
    scale = snap["csrnScale"]
    coarse = -(-snap["X"] // scale) * -(-snap["Y"] // scale)
    vertical = [l for l in range(1, snap["L"]) if ((l & 1) ^ snap["m1dir"]) == 1]
    layers = {"via": snap["L"], "V": len(vertical), "H": snap["L"] - 1 - len(vertical)}
    counts = ["V", "A", "L", "X", "D", "A_bbox", "D_in_bbox", "D_out_bbox"]
    sweeps = steps[steps["axis"].isin(list(layers))]
    assert steps.drop(sweeps.index)[counts].isna().all(axis=None)
    assert not sweeps[counts].isna().any(axis=None)
    assert (sweeps["V"] == sweeps["axis"].map(layers) * coarse).all()
    for column in ("A", "L", "X"):
        assert (sweeps[column] == sweeps["V"]).all()
    assert (sweeps["D"] == sweeps["D_in_bbox"] + sweeps["D_out_bbox"]).all()
    assert (sweeps["D_in_bbox"] <= sweeps["A_bbox"]).all() and (sweeps["A_bbox"] <= sweeps["V"]).all()
    for axis in layers:
        assert sweeps.loc[sweeps["axis"] == axis, "D"].sum() > 0
    assert sweeps["D_out_bbox"].sum() > 0  # GAMER sweeps the whole map, also outside the net's box
    via = steps["axis"] == "via"
    assert (steps.loc[via, "via_edges_checked"] == (snap["L"] - 1) * coarse).all()
    assert steps.loc[~via, "via_edges_checked"].isna().all()


def test_axes_and_updates_of_the_first_round(tmp_path):
    """The first round of a net's first attachment has a known D, on a grid that is not square.

    The map is 0 at the access points of pin 0, all in one (x, y), and INF elsewhere. MinAll fills
    their column. Then a sweep along y fills the rest of one line in each vertical layer, and a
    sweep along x that of one line in each horizontal layer.
    """
    run_worker("ispd18_test3", rrr_iters=1, snapshot_out=tmp_path / "z.snap", trace_dir=tmp_path)
    snap, steps = snapio.read_snapshot(tmp_path / "z.snap"), read_csv(tmp_path / "steps.csv")
    assert trace_check.check_steps(tmp_path / "steps.csv") == []
    scale, L = snap["csrnScale"], snap["L"]
    X, Y = -(-snap["X"] // scale), -(-snap["Y"] // scale)
    assert X != Y
    vertical = sum(((l & 1) ^ snap["m1dir"]) == 1 for l in range(1, L))
    first = steps[(steps["attach"] == 0) & (steps["round"] == 1)]
    first = first.pivot(index="net", columns="axis", values=["D", "D_out_bbox"])
    assert len(first) == snap["ovflNet"].sum() > 100
    start_layers = np.diff(snap["pinApOff"])[snap["netPinOff"][first.index]]
    assert (first["D"]["via"] == L - start_layers).all() and (first["D_out_bbox"]["via"] == 0).all()
    assert (first["D"]["V"] == vertical * (Y - 1)).all()
    assert (first["D"]["H"] == (L - 1 - vertical) * (X - 1)).all()


def test_batches_and_nets(runs):
    out, t, r = runs
    path = out / "trace" / "batches.csv"
    assert trace_check.check_batches(path) == []
    batches, nets = read_csv(path), read_csv(out / "trace" / "nets.csv")
    steps = read_csv(out / "trace" / "steps.csv")
    assert list(batches.columns) == trace_check.BATCH_COLUMNS and list(nets.columns) == NET_COLUMNS
    assert batches["batch"].tolist() == list(range(47)) and batches["nets"].max() == t["max_batch"]
    assert len(nets) == batches["nets"].sum() == 149 and nets["net"].is_unique
    assert batches["attachments"].sum() == nets["attachments"].sum() == t["launches"]["path"]
    assert set(batches["device"]) == {"RTX4090"} and set(batches["variant"]) == {"gamer"}
    assert set(batches["status"]) == {"ok"} and set(batches["valid"]) == {1} and set(batches["seed"]) == {0}

    sweep = steps[steps["axis"].isin(["H", "V", "via"])].groupby("batch")["step_us"].sum()
    commit = steps[steps["axis"].isin(["path", "routeFG"])].groupby("batch")["step_us"].sum()
    assert np.allclose(batches["sweep_us"], sweep, atol=1) and np.allclose(batches["trace_commit_us"], commit, atol=1)
    assert (batches["wall_us"] > batches["sweep_us"] + batches["trace_commit_us"]).all()
    assert batches["wall_us"].sum() * 1e-6 <= r["mr_sec"][0] * 1.001
    assert 0 < batches["peak_alloc_B"].max() <= r["peak_gpu_bytes"]
    unmeasured = ["list_us", "dispatch_us", "wait_us", "dram_read_B", "dram_write_B", "peak_local_B", "spill_B",
                  "noc_payload_B"]
    assert batches[unmeasured].isna().all(axis=None)
    assert nets[["elx", "ely", "eux", "euy", "retries", "stalled"]].isna().all(axis=None)
    assert (steps["cost_version"] == steps["batch"]).all()  # one maze iteration

    # steps, nets and snapshot describe the same nets
    snap = snapio.read_snapshot(out / "z.snap")
    terms = np.diff(snap["netPinOff"])[nets["net"]]
    assert np.array_equal(nets["terms"], terms) and np.array_equal(nets["attachments"], terms - 1)
    assert np.array_equal(nets["finish_attach"], terms - 2)
    assert set(nets["net"]) == set(np.flatnonzero((snap["ovflNet"] == 1) & (snap["netNoroute"] == 0)))
    pin_box = snap["netBox"].reshape(-1, 4)[nets["net"]]  # GrNet's box contains it
    assert (nets[["lx", "ly"]].to_numpy() <= pin_box[:, :2]).all()
    assert (nets[["ux", "uy"]].to_numpy() >= pin_box[:, 2:]).all()
    assert steps.groupby(["batch", "net"], sort=False)["attach"].max().tolist() == nets["finish_attach"].tolist()

    # nets of a batch run one after another: unfinished counts down by one per net
    left = steps.groupby(["batch", "net"], sort=False)["batch_unfinished"].agg(["min", "max"]).reset_index()
    position = left.groupby("batch").cumcount()
    assert (left["min"] == left["max"]).all()
    assert (left["max"] == left["batch"].map(batches["nets"]) - position).all()
    assert (steps["ready_tasks"] == steps["batch_unfinished"]).all()

    # A_bbox is that box in coarse cells times the layers of the kernel
    scale = snap["csrnScale"]
    box = nets.set_index("net")[["lx", "ly", "ux", "uy"]] // scale
    cells = (box["ux"] - box["lx"] + 1) * (box["uy"] - box["ly"] + 1)
    via = steps[steps["axis"] == "via"]
    assert (via["A_bbox"] == via["net"].map(cells) * snap["L"]).all()


def test_cost_dump(runs, tmp_path):
    out, t, _ = runs
    r = run_worker("ispd19_test3", rrr_iters=1, dump_cost=tmp_path / "a.cost")
    assert r["gr_wl"] == t["gr_wl"] and r["launches"] == t["launches"]
    same = (tmp_path / "a.cost").read_bytes() == (out / "traced.cost").read_bytes()
    assert same, "cost dump is not reproducible"

    magic, sections = snapio.read_container(tmp_path / "a.cost")
    snap = snapio.read_snapshot(out / "z.snap")
    L, N = snap["L"], snap["N"]
    assert magic == "SGRCOST1" and list(sections) == ["meta", "cost", "via_cost"]
    assert sections["meta"].decode() == f"design=ispd19_test3\niter=1\nL={L}\nN={N}\n"
    cost, via = (np.frombuffer(sections[k], "<i4").reshape(L, N, N) for k in ("cost", "via_cost"))
    assert (cost[:, :, -1] == 0).all() and (via[-1] == 0).all()  # never written by GGR
    capacity, dist = (snap[k].reshape(L, N, N)[:, :, :-1] for k in ("capacity", "wireDist"))
    blocked = capacity < 0.01
    assert (cost[:, :, :-1][blocked] == 10_000_000).all()
    # congestion only adds to the wire length; GGR caps the sum at 10^7
    assert (cost[:, :, :-1][~blocked] >= np.minimum(np.floor(dist[~blocked]), 10_000_000)).all()
    # iteration 1 has a via multiplier of 100, to which congestion adds
    assert via[:-1].min() >= int(snap["unitViaCost"] * 100) - 1
