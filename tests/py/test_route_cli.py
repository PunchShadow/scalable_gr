"""`scalable-gr route`: files, exit codes and a real design."""
import csv
import json
import subprocess

import numpy as np
import pytest

from helpers import CHECK_BIN, SGR_GPU, route_command, run_check, run_route, run_worker, s1_snap
from sgr import evaluate, snapio, synth

SUMMARY_KEYS = {
    "design", "init", "variant", "rrr_iters", "rounds", "nets_rerouted", "wire_edges_ripped",
    "vias_ripped", "batches", "max_batch", "attachments", "requeued", "failed_nets",
    "ovfl_nets_before", "ovfl_nets_after", "ripup_s", "boundary_s", "batching_s", "maze_s", "rr_s",
    "launches", "launches_total", "peak_gpu_bytes", "peak_alloc_bytes", "snapshot_hash", "ripup",
    "boundary", "mode", "gpu", "run_id", "batch_cap", "batch_order",
    "anbe_params", "ebox_growth", "cost_us", "cost_changed_frac", "traffic_model",
    "dram_read_B", "dram_write_B", "dram_read_dense_B", "dram_write_dense_B", "dram_by_kind",
    "eligible", "sr_order", "nets_candidate", "nets_changed", "terminals",
}


def sizes(summary):
    return [summary[key] for key in ("nets_candidate", "nets_changed", "nets_rerouted",
                                     "terminals", "wire_edges_ripped", "vias_ripped")]


def route(*args):
    return subprocess.run([str(CHECK_BIN), "route", *map(str, args)], capture_output=True, text=True)


def test_route_cli_on_s1(tmp_path):
    path = s1_snap(tmp_path)
    out = run_route(path, tmp_path / "new" / "o", ripup="net", boundary="pad=0", run_id='a "b"',
                    variant="ss")
    summary, snap = out["summary"], snapio.read_snapshot(path)
    sol = snapio.read_solution(tmp_path / "new" / "o" / "solution.sol")
    assert out["check"]["disconnected"] == []
    assert (sol["design"], sol["router"], sol["variant"]) == ("S1", "scalable-gr", "ss")

    assert set(summary) == SUMMARY_KEYS
    assert summary["failed_nets"] == 0 and summary["nets_rerouted"] == 4
    assert (summary["run_id"], summary["variant"], summary["init"]) == ('a "b"', "ss", "synth")
    assert (summary["ripup"], summary["boundary"], summary["mode"]) == ("net", "pad=0", "timed")
    assert (summary["eligible"], summary["sr_order"]) == ("any", None)
    # one of the four candidates has no route to lose; three nets of two pins and one of three
    assert sizes(summary) == [4, 3, 4, 9, 26, 14]
    assert summary["attachments"] == summary["terminals"] - summary["nets_rerouted"]
    assert (summary["rrr_iters"], summary["rounds"], summary["gpu"]) == (1, 5, SGR_GPU)
    assert (summary["batch_cap"], summary["batch_order"]) == (0, "reverse")
    assert summary["anbe_params"] is None and summary["ebox_growth"] == 1
    assert summary["launches_total"] == sum(summary["launches"].values()) > 0
    assert len(summary["snapshot_hash"]) == 16 and int(summary["snapshot_hash"], 16) > 0
    # the router and the evaluator agree on what is left
    assert summary["ovfl_nets_after"] == evaluate.evaluate(snap, sol)["ovfl_nets"]


def test_batch_switches_on_s1(tmp_path):
    path = s1_snap(tmp_path)
    out = run_route(path, tmp_path / "o", batch_cap=3, batch_order="forward")
    summary = out["summary"]
    assert (summary["batch_cap"], summary["batch_order"]) == (3, "forward")
    assert summary["max_batch"] <= 3
    assert out["check"]["disconnected"] == []
    one = run_route(path, tmp_path / "one", batch_cap=1)["summary"]
    assert one["max_batch"] == 1 and one["batches"] == 4


def test_default_batch_order_is_reverse(tmp_path):
    path = s1_snap(tmp_path)
    default = run_route(path, tmp_path / "default", ripup="net", boundary="pad=0")["summary"]
    run_route(path, tmp_path / "reverse", ripup="net", boundary="pad=0", batch_order="reverse")
    assert default["batch_order"] == "reverse"
    solutions = [(tmp_path / d / "solution.sol").read_bytes() for d in ("default", "reverse")]
    assert solutions[0] == solutions[1]


def test_edge_level_ripup_on_s1(tmp_path):
    path = s1_snap(tmp_path)
    out = run_route(path, tmp_path / "o", ripup="edge", variant="ss_sr")
    summary = out["summary"]
    assert set(summary) == SUMMARY_KEYS
    assert (summary["ripup"], summary["variant"]) == ("edge", "ss_sr")
    assert (summary["eligible"], summary["sr_order"]) == ("wire", "lazy")
    assert out["check"]["disconnected"] == [] and summary["failed_nets"] == 0
    assert summary["nets_rerouted"] == 3 and 0 < summary["wire_edges_ripped"] < 26
    assert sizes(summary)[:4] == [4, 2, 3, 7]  # one net is spared, one has no route


@pytest.mark.parametrize("order", ["exact", "rescan"])
def test_other_orders_of_the_selection_on_s1(tmp_path, order):
    """S1 has no score that rises: every order removes the same."""
    path = s1_snap(tmp_path)
    lazy = run_route(path, tmp_path / "lazy", ripup="edge")["summary"]
    out = run_route(path, tmp_path / "o", ripup="edge", sr_order=order)
    summary = out["summary"]
    assert set(summary) == SUMMARY_KEYS and summary["sr_order"] == order
    assert out["check"]["disconnected"] == [] and summary["failed_nets"] == 0
    assert sizes(summary) == sizes(lazy)
    solutions = [(tmp_path / d / "solution.sol").read_bytes() for d in ("lazy", "o")]
    assert solutions[0] == solutions[1]


@pytest.mark.parametrize("eligible", [None, "wire", "any"])
def test_edge_level_ripup_without_selection_on_s1(tmp_path, eligible):
    path = s1_snap(tmp_path)
    options = {} if eligible is None else {"eligible": eligible}
    out = run_route(path, tmp_path / "o", ripup="edge-all", variant="ss_edge", **options)
    summary = out["summary"]
    assert set(summary) == SUMMARY_KEYS
    assert (summary["ripup"], summary["eligible"], summary["sr_order"]) == (
        "edge-all", eligible or "wire", None)
    assert out["check"]["disconnected"] == [] and summary["failed_nets"] == 0
    # no net is spared, and S1's routes are single wires, which have no part to keep
    assert sizes(summary) == [4, 3, 4, 9, 26, 14]


def test_net_level_ripup_by_wire_overflow_on_s1(tmp_path):
    path = s1_snap(tmp_path)
    out = run_route(path, tmp_path / "o", ripup="net", eligible="wire")
    summary = out["summary"]
    assert (summary["ripup"], summary["eligible"], summary["sr_order"]) == ("net", "wire", None)
    assert out["check"]["disconnected"] == [] and summary["failed_nets"] == 0
    # S1 has no net with overflow in vias only
    run_route(path, tmp_path / "any", ripup="net")
    solutions = [(tmp_path / d / "solution.sol").read_bytes() for d in ("o", "any")]
    assert solutions[0] == solutions[1]


def test_rounds_until_nothing_changes_on_s1(tmp_path):
    path = s1_snap(tmp_path)
    out = run_route(path, tmp_path / "o", rounds="converge")
    summary = out["summary"]
    assert set(summary) == SUMMARY_KEYS and summary["rounds"] == "converge"
    assert out["check"]["disconnected"] == [] and summary["failed_nets"] == 0
    assert summary["requeued"] == 0
    assert summary["launches"]["converge"] > 0 and "sweep_hv" not in summary["launches"]
    five = run_route(path, tmp_path / "five")["summary"]
    assert five["rounds"] == 5 and "converge" not in five["launches"]


def test_adaptive_boundary_on_s1(tmp_path):
    path, params = tmp_path / "s1.snap", tmp_path / "anbe.kv"
    snap = synth.make_s1()
    row = 2 * snap["N"] ** 2 + snap["N"]  # layer 2, y = 1; no net alone causes its overflow
    snap["capacity"][row:row + 11] = 1
    snapio.write_snapshot(path, snap)
    out = run_route(path, tmp_path / "o", ripup="edge", boundary="anbe", variant="full")
    summary = out["summary"]
    assert set(summary) == SUMMARY_KEYS
    assert out["check"]["disconnected"] == [] and summary["failed_nets"] == 0
    defaults = {"fTopo": [0.2, 0.5, 1], "pctl": 0.9, "sideStrip": 2, "theta": [0.9, 0.95, 0.99],
                "kappa": 8, "rhoStar": 3, "layerWeight": [0, 0.5, 0.5, 0.5, 0.5], "usableMin": 0.1}
    assert summary["anbe_params"] == defaults
    assert summary["ebox_growth"] > 1

    params.write_text("kappa=0  # nothing moves\nlayerWeight=0,1,1,0,0\n")
    summary = run_route(path, tmp_path / "none", ripup="edge", boundary="anbe",
                        anbe_params=params)["summary"]
    assert summary["anbe_params"] == {**defaults, "kappa": 0, "layerWeight": [0, 1, 1, 0, 0]}
    assert summary["ebox_growth"] == 1
    run_route(path, tmp_path / "pad", ripup="edge", boundary="pad=0")
    none, pad = ((tmp_path / d / "solution.sol").read_bytes() for d in ("none", "pad"))
    assert none == pad

    for text, message in (("kapa=1", "kapa"), ("layerWeight=1,1", "layerWeight")):
        params.write_text(text)
        done = route("--snapshot", path, "--out", tmp_path / "bad", "--gpu", SGR_GPU,
                     "--boundary", "anbe", "--anbe-params", params)
        assert done.returncode == 2 and message in done.stderr
        assert not (tmp_path / "bad" / "summary.json").exists()


def ripup_check(snapshot, level, **opts):
    command = [str(CHECK_BIN), "ripup-check", "--snapshot", str(snapshot), "--ripup", level]
    for key, value in opts.items():
        command += ["--" + key.replace("_", "-"), value]
    return json.loads(subprocess.run(command, check=True, stdout=subprocess.PIPE).stdout)


def test_ripup_check_on_s1(tmp_path):
    path = s1_snap(tmp_path)
    net, edge = (ripup_check(path, level) for level in ("net", "edge"))
    assert net["demand_matches_routes"] and edge["demand_matches_routes"]
    assert (net["tasks"], net["terminals"]) == (4, 9)
    assert (net["wire_edges_ripped"], net["vias_ripped"]) == (26, 14)
    assert (edge["tasks"], edge["terminals"]) == (3, 7)
    assert (net["eligible"], net["sr_order"]) == ("any", None)
    assert (edge["eligible"], edge["sr_order"]) == ("wire", "lazy")
    assert (net["candidates"], net["changed"]) == (4, 3)
    assert (edge["candidates"], edge["changed"]) == (4, 2)
    # without --ripup the pass is the selective one
    command = [str(CHECK_BIN), "ripup-check", "--snapshot", str(path)]
    assert json.loads(subprocess.run(command, check=True, stdout=subprocess.PIPE).stdout)[
        "ripup"] == "edge"


def test_ripup_check_modes_on_s1(tmp_path):
    path = s1_snap(tmp_path)
    same = ("candidates", "changed", "tasks", "terminals", "wire_edges_ripped", "vias_ripped")
    lazy = ripup_check(path, "edge")
    for order in ("exact", "rescan"):
        other = ripup_check(path, "edge", sr_order=order)
        assert other["sr_order"] == order and other["demand_matches_routes"]
        assert [other[k] for k in same] == [lazy[k] for k in same]
    net = ripup_check(path, "net")
    for eligible in ("wire", "any"):
        whole = ripup_check(path, "net", eligible=eligible)
        every = ripup_check(path, "edge-all", eligible=eligible)
        assert (whole["eligible"], every["eligible"]) == (eligible, eligible)
        assert every["ripup"] == "edge-all" and every["sr_order"] is None
        assert every["demand_matches_routes"]
        assert [whole[k] for k in same] == [every[k] for k in same] == [net[k] for k in same]
    assert ripup_check(path, "edge-all")["eligible"] == "wire"


@pytest.mark.parametrize("args, message", [
    (["--ripup", "all"], "--ripup must be"),
    (["--eligible", "via"], "--eligible must be"),
    (["--eligible", ""], "--eligible must be"),
    (["--ripup", ""], "--ripup must be"),
    (["--sr-order", ""], "--sr-order must be"),
    (["--eligible", "any"], "--eligible any needs"),  # the pass is edge
    (["--sr-order", "eager"], "--sr-order must be"),
    (["--ripup", "net", "--sr-order", "exact"], "--sr-order needs --ripup edge"),
    (["--ripup", "edge-all", "--sr-order", "rescan"], "--sr-order needs --ripup edge"),
])
def test_ripup_check_bad_values(tmp_path, args, message):
    command = [str(CHECK_BIN), "ripup-check", "--snapshot", str(s1_snap(tmp_path)), *args]
    done = subprocess.run(command, capture_output=True, text=True)
    assert done.returncode == 2 and message in done.stderr.splitlines()[0]
    assert done.stdout == ""


def test_trace_mode_gives_the_same_solution(tmp_path):
    path = s1_snap(tmp_path)
    for mode in ("timed", "trace"):
        run_route(path, tmp_path / mode, mode=mode, rounds=1, rrr_iters=2)  # with retries
    timed, trace = ((tmp_path / m / "solution.sol").read_bytes() for m in ("timed", "trace"))
    assert timed == trace


def test_route_cli_usage_error(tmp_path):
    for args in (["--out", tmp_path], ["--snapshot", "x.snap"],
                 ["--snapshot", "x.snap", "--out", tmp_path, "--color", "red"]):
        done = route(*args)
        assert done.returncode == 2 and "usage:" in done.stderr


@pytest.mark.parametrize("option, value, message", [
    ("--dump-batch", "1", "--dump-batch must be"),
    ("--dump-batch", "last", "--dump-batch must be"),
    ("--dump-batch", "first,,1:0", "--dump-batch must be"),
    ("--dump-batch", "1:0,", "--dump-batch must be"),
    ("--dump-batch", "1:0x", "--dump-batch must be"),
    ("--dump-batch", "1:0;", "--dump-batch must be"),
    ("--ripup", "all", "--ripup must be"),
    ("--eligible", "via", "--eligible must be"),
    ("--eligible", "", "--eligible must be"),
    ("--sr-order", "eager", "--sr-order must be"),
    ("--sr-order", "exact", "--sr-order needs --ripup edge"),  # the pass is net
    ("--boundary", "pad=x", "--boundary must be"),
    ("--mode", "fast", "--mode must be"),
    ("--rounds", "0", "--rounds must be"),
    ("--rounds", "converged", "--rounds must be"),
    ("--rounds", "", "--rounds must be"),
    ("--rrr-iters", "0", "--rrr-iters must be"),
    ("--batch-cap", "-1", "--batch-cap must be"),
    ("--batch-cap", "many", "--batch-cap must be"),
    ("--anbe-params", "x.kv", "--anbe-params needs --boundary anbe"),
    ("--batch-order", "sideways", "--batch-order must be"),
])
def test_route_cli_bad_values(option, value, message, tmp_path):
    done = route("--snapshot", s1_snap(tmp_path), "--out", tmp_path / "o", option, value)
    assert done.returncode == 2 and message in done.stderr.splitlines()[0]
    assert not (tmp_path / "o").exists()


def test_route_cli_options_that_do_not_go_together(tmp_path):
    done = route("--snapshot", s1_snap(tmp_path), "--out", tmp_path / "o", "--ripup", "edge",
                 "--eligible", "any")
    assert done.returncode == 2 and "--eligible any needs" in done.stderr.splitlines()[0]
    assert not (tmp_path / "o").exists()


def test_route_cli_io_errors(tmp_path):
    assert route("--snapshot", tmp_path / "none.snap", "--out", tmp_path / "o").returncode == 2
    path = s1_snap(tmp_path)
    done = route("--snapshot", path, "--out", path / "o", "--gpu", SGR_GPU)
    assert done.returncode == 2 and str(path) in done.stderr


def test_unroutable_net_gives_exit_code_3(tmp_path):
    """Two pins 150 blocked edges apart: every candidate saturates at INF_DIST."""
    layers, length = 5, 160
    cells = layers * length * length
    zeros, floats = np.zeros(cells, np.int32), np.zeros(cells, np.float32)

    def ints(*values):
        return np.array(values, np.int32)

    snap = {**synth.make_s1(), "design": "blocked", "X": 151, "Y": 3, "N": length,
            "capacity": floats, "wireDist": floats, "fixedLength": floats, "fixedUsage": floats,
            "wires": zeros, "vias": zeros, "netNoroute": ints(0), "netBox": ints(0, 1, 150, 1),
            "ovflNet": ints(1), "netPinOff": ints(0, 2), "pinApOff": ints(0, 1, 2),
            "apCell": ints(length, length + 150),  # layer 0 is horizontal: row y = 1
            "netWireOff": ints(0, 0), "wireSeg": ints(), "netViaOff": ints(0, 0), "viaCell": ints()}
    path, out = tmp_path / "blocked.snap", tmp_path / "o"
    snapio.write_snapshot(path, snap)
    assert subprocess.run(route_command(path, out)).returncode == 3
    summary = json.loads((out / "summary.json").read_text())
    assert summary["failed_nets"] == 1 and summary["requeued"] == 4 and summary["attachments"] == 0
    assert run_check(path, out / "solution.sol")["disconnected"] == [0]
    with open(out / "batches.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["status"] for r in rows] == ["requeued:1"] * 4 + ["failed:1"]
    assert {r["valid"] for r in rows} == {"0"}


@pytest.mark.gpu
def test_edge_level_ripup_on_real_design(snap_ispd18_test5_weak):
    """The demand after the pass is that of the remaining routes, which are most of them."""
    net, edge = (ripup_check(snap_ispd18_test5_weak, level) for level in ("net", "edge"))
    print(f"\n{net}\n{edge}")
    assert net["demand_matches_routes"] and edge["demand_matches_routes"]
    assert 0 < edge["tasks"] < net["tasks"]
    assert 0 < edge["wire_edges_ripped"] < net["wire_edges_ripped"]


@pytest.mark.gpu
def test_ripup_modes_on_real_design(snap_ispd18_test5_weak):
    """From whole routes of all overflow nets to selected branches, each step removes less."""
    snap = snap_ispd18_test5_weak
    net = ripup_check(snap, "net")
    net_wire = ripup_check(snap, "net", eligible="wire")
    every = ripup_check(snap, "edge-all")
    every_any = ripup_check(snap, "edge-all", eligible="any")
    edge = ripup_check(snap, "edge")
    for result in (net, net_wire, every, every_any, edge):
        print(result)
        assert result["demand_matches_routes"]
    # the nets with overflow in vias only make the difference between the candidates
    assert net["candidates"] == every_any["candidates"] > net_wire["candidates"]
    assert net_wire["candidates"] == every["candidates"] == edge["candidates"]
    # by net, every candidate has a task; by edge without selection all of them change,
    # and one with vias in overflow only may stay connected
    assert net["tasks"] == net["changed"] == net["candidates"]
    assert every["tasks"] == every["changed"] == every["candidates"]
    assert every_any["changed"] == every_any["candidates"] >= every_any["tasks"] > every["tasks"]
    assert edge["changed"] < edge["candidates"]
    keys = ("wire_edges_ripped", "vias_ripped", "terminals")
    for more, less in ((net, net_wire), (net_wire, every), (every, edge), (net, every_any),
                       (every_any, every)):
        assert all(more[k] > less[k] for k in keys)


@pytest.mark.gpu
def test_ss_on_real_design(tmp_path, snap_ispd19_test3_z):
    out = run_route(snap_ispd19_test3_z, tmp_path / "o", ripup="net", boundary="pad=0")
    summary = out["summary"]
    assert summary["nets_rerouted"] == 149 and summary["failed_nets"] == 0
    assert out["check"]["disconnected"] == []

    # side by side with GAMER from the same start, for people to read (pytest -s)
    run_worker("ispd19_test3", init="z", rrr_iters=1, solution_out=tmp_path / "gamer.sol")
    snap = snapio.read_snapshot(snap_ispd19_test3_z)
    ours, gamer = (evaluate.evaluate(snap, snapio.read_solution(p))
                   for p in (tmp_path / "o" / "solution.sol", tmp_path / "gamer.sol"))
    print(f"\n{'ispd19_test3':>14} {'SS':>14} {'GAMER':>14}")
    for key in ("ovfl_nets", "gr_wl", "vias", "est_shorts", "score"):
        print(f"{key:>14} {ours[key]:14.6g} {gamer[key]:14.6g}")
