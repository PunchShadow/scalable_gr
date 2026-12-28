"""The files that `scalable-gr route` writes in trace mode and in timed mode."""
import json

import pandas as pd
import pytest

from helpers import run_route, s1_snap
from sgr import snapio, synth, trace_check

STEP_EXTENSION = ["net", "A_bbox", "D_in_bbox", "D_out_bbox", "ties", "via_edges_checked",
                  "batch_unfinished"]
BATCH_EXTENSION = ["dram_read_dense_B", "dram_write_dense_B"]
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
    assert list(batches.columns) == trace_check.BATCH_COLUMNS + BATCH_EXTENSION
    assert list(nets.columns) == NET_COLUMNS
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
    assert (sw.L == sw.V).all() and sw.D.sum() > 0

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
    same = ["rr", "batch", *BATCH_EXTENSION, "attachments", "nets", "valid", "status"]
    assert timed[same].equals(trace[same])
    assert (timed.dram_write_dense_B > 0).all()
    touched = ["dram_read_B", "dram_write_B"]
    assert timed[touched].isna().all().all() and (trace[touched] > 0).all().all()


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


TRAFFIC = ["dram_read_B", "dram_write_B", "dram_read_dense_B", "dram_write_dense_B"]
KINDS = {"reset": "reset", "via": "via", "H": "sweep_h", "V": "sweep_v"}


def touched_bytes(model, kind, access, **quantities):
    """Bytes of one launch from the published table and the quantities of a step."""
    cells = {**model["extents"], **quantities}
    return sum(use["bytes"] * cells[use["per"]] for use in model["touched"][kind][access])


@pytest.mark.parametrize("rounds", [5, 1])  # one round leaves stalled nets and an exclusive batch
def test_touched_traffic_follows_from_the_rows(tmp_path, rounds):
    path = s1_snap(tmp_path)
    summary = run_route(path, tmp_path / "o", mode="trace", rounds=rounds)["summary"]
    steps, batches, nets = read(tmp_path / "o")
    model, layers = summary["traffic_model"], snapio.read_snapshot(path)["L"]
    nets["area"] = (nets.eux - nets.elx + 1) * (nets.euy - nets.ely + 1)
    by_kind = {}
    for batch in batches.itertuples():
        area = nets[nets.batch == batch.batch].area.sum()  # finished nets keep their boxes
        rows = steps[steps.batch == batch.batch]
        for access, written in (("read", batch.dram_read_B), ("write", batch.dram_write_B)):
            total = 0
            for kind in ("cost_wire", "cost_via", "cost_prefix", "init_dist"):
                total += touched_bytes(model, kind, access)
            for row in rows[rows.axis != "commit"].itertuples():
                if row.axis == "reset":
                    active = rows[(rows.attach == row.attach) & (rows.axis == "via")].A.iloc[0]
                    values = dict(owned=layers * area, A=active)
                else:
                    owned = area * {"H": 2, "V": 2, "via": layers}[row.axis]
                    values = dict(X=row.X, owned=owned, D=row.D)
                count = touched_bytes(model, KINDS[row.axis], access, **values)
                by_kind[KINDS[row.axis], access] = by_kind.get((KINDS[row.axis], access), 0) + count
                total += count
            assert total == written
    for (kind, access), count in by_kind.items():
        assert sum(summary["dram_by_kind"][kind][access + "_B"].values()) == count
    assert (batches.dram_read_B <= batches.dram_read_dense_B).all()
    assert (batches.dram_write_B <= batches.dram_write_dense_B).all()
    assert [summary[name] for name in TRAFFIC] == [batches[name].sum() for name in TRAFFIC]

    via, sweeps = (steps[steps.axis.isin(axes)] for axes in (["via"], ["H", "V"]))
    assert (via.X == via.V / layers).all() and (sweeps.X == sweeps.V).all()


def test_dense_traffic_follows_from_the_launches(tmp_path):
    summary = run_route(s1_snap(tmp_path), tmp_path / "o", mode="timed", rounds=1)["summary"]
    model, launches = summary["traffic_model"], summary["launches"]
    assert model["basis"] and "converge" in launches and set(launches) <= set(model["dense"])
    for access in ("read", "write"):
        total = 0
        for kind, count in launches.items():
            entry = model["dense"][kind]
            total += count * sum(use["bytes"] * model["extents"][use["per"]]
                                 for use in entry[access]) / entry["launches"]
        assert summary[f"dram_{access}_dense_B"] == total
    assert summary["dram_read_B"] is summary["dram_write_B"] is summary["dram_by_kind"] is None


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
