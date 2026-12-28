"""The files that `scalable-gr route` writes in trace mode and in timed mode."""
import json

import pandas as pd
import pytest

from helpers import run_route, s1_snap
from sgr import snapio, synth, trace_check

STEP_EXTENSION = ["net", "A_bbox", "D_in_bbox", "D_out_bbox", "ties", "via_edges_checked",
                  "batch_unfinished"]
NET_COLUMNS = ("run_id,design,rr,batch,net,lx,ly,ux,uy,elx,ely,eux,euy,terms,attachments,"
               "finish_attach,retries,stalled").split(",")
SWEEPS = ["H", "V", "via"]


def read(out_dir):
    """steps, batches and nets of a run in trace mode."""
    assert trace_check.check_steps(out_dir / "steps.csv") == []
    assert trace_check.check_batches(out_dir / "batches.csv") == []
    return [pd.read_csv(out_dir / f"{name}.csv") for name in ("steps", "batches", "nets")]


def rebuilt_A(step, nets, snap):
    """A of a sweep row from the boxes in nets.csv alone."""
    layers = {"H": 2, "V": 2, "via": snap["L"]}[step.axis]
    left = nets[(nets.rr == step.rr) & (nets.batch == step.batch) & (nets.finish_attach >= step.attach)]
    return layers * ((left.eux - left.elx + 1) * (left.euy - left.ely + 1)).sum()


def test_trace_mode_on_s1(tmp_path):
    s1 = s1_snap(tmp_path)
    options = dict(ripup="edge", boundary="anbe", run_id="r1", variant="full")
    trace = run_route(s1, tmp_path / "t", mode="trace", **options)["summary"]
    timed = run_route(s1, tmp_path / "d", mode="timed", **options)["summary"]
    assert (tmp_path / "t/solution.sol").read_bytes() == (tmp_path / "d/solution.sol").read_bytes()
    steps, batches, nets = read(tmp_path / "t")
    assert not (tmp_path / "d/steps.csv").exists()

    assert list(steps.columns) == trace_check.STEP_COLUMNS + STEP_EXTENSION
    assert list(batches.columns) == trace_check.BATCH_COLUMNS and list(nets.columns) == NET_COLUMNS
    for table in (steps, batches):
        assert set(table.run_id) == {"r1"} and set(table.trace_id) == {"S1.synth.full"}
    sw = steps[steps.axis.isin(SWEEPS)]
    per_attach = sw.groupby(["rr", "batch", "attach"]).size()
    assert (per_attach == 1 + 3 * 5).all()  # the opening via and 5 rounds of H, V, via
    assert sw.groupby(["rr", "batch", "axis"]).A.apply(lambda a: a.is_monotonic_decreasing).all()
    one = steps[(steps.batch == 0) & (steps.attach == 0)]
    assert list(one.axis) == ["reset", "via"] + ["H", "V", "via"] * 5 + ["commit"]
    assert list(one["round"].iloc[:-1]) == [0, 0] + [r for r in range(1, 6) for _ in range(3)]
    assert one["round"].isna().iloc[-1]
    others = steps[~steps.axis.isin(SWEEPS)]
    assert others[["V", "A", "L", "X", "D"]].isna().all().all() and (steps.step_us > 0).all()
    assert (sw.L == sw.V).all() and (sw.X == sw.V).all() and sw.D.sum() > 0

    snap = snapio.read_snapshot(s1)
    assert [rebuilt_A(row, nets, snap) for row in sw.itertuples()] == list(sw.A)
    assert list(batches.batch) == list(range(trace["batches"]))
    assert batches.attachments.sum() == nets.attachments.sum() == trace["attachments"]
    assert batches.nets.sum() == len(nets) == trace["nets_rerouted"]
    assert (batches.valid == 1).all() and (batches.status == "ok").all()
    assert batches.sweep_us.sum() == pytest.approx(sw.step_us.sum(), abs=0.1)
    assert batches.trace_commit_us.sum() == pytest.approx(
        steps[steps.axis == "commit"].step_us.sum(), abs=0.1)
    assert batches.peak_alloc_B.iloc[-1] == trace["peak_gpu_bytes"] > 0
    assert (batches.wall_us > batches.sweep_us + batches.trace_commit_us + batches.list_us).all()

    assert trace["cost_us"] > 0 and 0 <= trace["cost_changed_frac"] <= 1
    assert trace["peak_alloc_bytes"] == timed["peak_alloc_bytes"]  # tracing needs no memory
    assert timed["cost_us"] is None and timed["cost_changed_frac"] is None


def test_timed_mode_writes_batches_and_nets(tmp_path):
    s1 = s1_snap(tmp_path)
    for mode in ("trace", "timed"):
        run_route(s1, tmp_path / mode, mode=mode, rounds=1, rrr_iters=2)  # with retries
    assert not (tmp_path / "timed/steps.csv").exists()
    assert trace_check.check_batches(tmp_path / "timed/batches.csv") == []
    assert (tmp_path / "timed/nets.csv").read_bytes() == (tmp_path / "trace/nets.csv").read_bytes()
    timed, trace = (pd.read_csv(tmp_path / m / "batches.csv") for m in ("timed", "trace"))
    assert timed.sweep_us.isna().all() and timed.trace_commit_us.isna().all()
    assert (timed.list_us > 0).all() and (timed.wall_us > timed.list_us).all()
    # the modes launch the same work
    same = ["rr", "batch", "dram_read_B", "dram_write_B", "attachments", "nets", "valid", "status"]
    assert timed[same].equals(trace[same])
    assert (timed.dram_read_B > timed.dram_write_B).all() and (timed.dram_write_B > 0).all()


def test_stalled_nets(tmp_path):
    """One round cannot turn a corner, so nets stall until they are routed alone."""
    s1 = s1_snap(tmp_path)
    summary = run_route(s1, tmp_path / "o", mode="trace", rounds=1)["summary"]
    steps, batches, nets = read(tmp_path / "o")
    assert summary["requeued"] > 0 and summary["failed_nets"] == 0
    assert nets.stalled.sum() == summary["requeued"]
    assert list(batches.batch) == list(range(len(batches)))  # requeued batches go on counting
    for batch in batches.itertuples():
        stalled = nets[nets.batch == batch.batch].stalled.sum()
        assert batch.valid == (stalled == 0)
        assert batch.status == (f"requeued:{stalled}" if stalled else "ok")
    # a net counts as active in the step in which it stalls
    snap = snapio.read_snapshot(s1)
    sw = steps[steps.axis.isin(SWEEPS)]
    assert [rebuilt_A(row, nets, snap) for row in sw.itertuples()] == list(sw.A)
    assert nets.retries.max() == 4
    # requeued nets are listed with the box they were routed in
    alone = nets[nets.retries == 4].iloc[0]
    assert (alone.elx, alone.ely, alone.eux, alone.euy) == (0, 0, snap["X"] - 1, snap["Y"] - 1)


def test_iterations_number_their_batches(tmp_path):
    snap = synth.make_s1()
    snap["capacity"] = snap["capacity"].clip(max=0.5)  # every net overflows for ever
    path = tmp_path / "tight.snap"
    snapio.write_snapshot(path, snap)
    run_route(path, tmp_path / "o", mode="trace", rrr_iters=2)
    steps, batches, _ = read(tmp_path / "o")
    assert sorted(set(batches.rr)) == [1, 2]
    for _, of_iteration in batches.groupby("rr"):
        assert list(of_iteration.batch) == list(range(len(of_iteration)))
    assert list(steps.cost_version.drop_duplicates()) == list(range(len(batches)))


def test_traffic_model_explains_the_estimate(tmp_path):
    out = run_route(s1_snap(tmp_path), tmp_path / "o", mode="timed")
    model, launches = out["summary"]["traffic_model"], out["summary"]["launches"]
    batches = pd.read_csv(tmp_path / "o/batches.csv")
    assert model["basis"] and set(launches) <= set(model["kinds"])
    for column, access in (("dram_read_B", "read_B"), ("dram_write_B", "write_B")):
        total = sum(count * sum(model["kinds"][kind][access].values()) / model["kinds"][kind]["launches"]
                    for kind, count in launches.items())
        assert batches[column].sum() == total


def test_empty_run_writes_headers_only(tmp_path):
    snap = synth.make_s1()
    snap["capacity"] = snap["capacity"] * 100
    snap["netNoroute"][5] = 1  # it has no route, which counts as overflow
    path = tmp_path / "free.snap"
    snapio.write_snapshot(path, snap)
    summary = run_route(path, tmp_path / "e", mode="trace")["summary"]
    steps, batches, nets = read(tmp_path / "e")
    assert len(steps) == len(batches) == len(nets) == 0
    assert summary["cost_us"] == 0 and summary["cost_changed_frac"] is None
    assert json.loads((tmp_path / "e/summary.json").read_text())["batches"] == 0
