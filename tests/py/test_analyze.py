import json
import os
import subprocess

import numpy as np
import pandas as pd
import pytest
from pandas import DataFrame

from helpers import PY, SGR, fake_run
from sgr import analyze, plots, snapio, synth


def toy():
    """A 12x10 grid with L=5 and m1dir=0, and one batch of two nets."""
    nets = DataFrame([dict(rr=1, batch=0, net=7, elx=0, ely=0, eux=3, euy=2, finish_attach=0),
                      dict(rr=1, batch=0, net=9, elx=5, ely=5, eux=6, euy=9, finish_attach=1)])
    steps = DataFrame([dict(rr=1, batch=0, attach=0, round=1, axis="H", V=240, A=44, D=10,
                            step_us=30.0, unfinished_nets=2),
                       dict(rr=1, batch=0, attach=1, round=1, axis="H", V=240, A=20, D=0,
                            step_us=10.0, unfinished_nets=1)])
    return steps, nets, dict(L=5, X=12, Y=10, m1dir=0)


def test_alpha_and_F():
    s, n, g = toy()
    assert list(analyze.alpha(s).round(4)) == [round(44/240, 4), round(20/240, 4)]
    F = analyze.m04_F(s)
    assert F[0.10] == pytest.approx(10/40) and F[0.25] == 1.0 and F[0.05] == 0.0


def test_tile_L():
    s, n, g = toy()
    # B=16: one tile for the whole map, so L is 2*12*10 = 240 in both steps
    assert list(analyze.tile_L(n, s, g, 16)) == [240, 240]
    # B=4: net 7 covers tile (0,0); net 9 the tile column x in [4,7], rows y in [4,7] and [8,9]
    assert list(analyze.tile_L(n, s, g, 4)) == [2 * (16 + 16 + 8), 2 * (16 + 8)]


def test_delta_and_runs():
    s, n, g = toy()
    assert analyze.m10_delta(s)["delta"] == pytest.approx(10 / 64)
    r = analyze.m11_runs(n, g).set_index("axis")
    assert r.loc["H", "runs"] == 2 * (3 + 5) and r.loc["H", "frac_lt32"] == 1.0
    # V runs: width 4 and 2 columns on two layers, of lengths 3 and 5
    assert r.loc["V", "runs"] == 2 * (4 + 2) and r.loc["V", "p50"] == 3 and r.loc["V", "p90"] == 5


def test_empty_steps_give_nan_not_crash():
    out = analyze.m04_F(toy()[0].iloc[0:0])
    assert all(np.isnan(v) for v in out.values())


def test_sweep_rows_drop_reset_and_commit():
    s = toy()[0]
    other = s.assign(axis=["reset", "commit"])
    assert list(analyze.sweep_rows(pd.concat([s, other]))["A"]) == [44, 20]


def test_m01_sums_and_batch_ends():
    s = toy()[0]
    out = analyze.m01_alpha_summary(s)
    assert out["alpha"] == pytest.approx(64 / 480)
    assert out["batch_initial"]["p50"] == pytest.approx(44 / 240)
    assert out["batch_final"]["p50"] == pytest.approx(20 / 240)
    assert out["time_weighted_alpha"] == pytest.approx((44 * 30 + 20 * 10) / 240 / 40)
    assert "alpha_bbox" not in out
    out = analyze.m01_alpha_summary(s.assign(A_bbox=[24, 12]))
    assert out["alpha_bbox"] == pytest.approx(36 / 480)


def test_m02_m03_ratios_of_sums():
    s, n, g = toy()
    table = analyze.m02_m03(s, n, g).set_index("B")
    assert list(table.index) == list(analyze.TILE_SIZES)
    assert table.loc[16, "gamma"] == pytest.approx(64 / 480)
    assert table.loc[16, "skip"] == 0.0
    assert analyze.m02_m03(s, n.assign(elx=np.nan, ely=np.nan, eux=np.nan, euy=np.nan), g) is None


def test_tile_L_of_nets_sharing_a_tile_and_of_two_batches():
    s, n, g = toy()
    second = n.assign(batch=1)
    both = pd.concat([n, second.iloc[[0]]])
    steps = pd.concat([s, s.iloc[[0]].assign(batch=1)])
    # B=16: the two nets of batch 0 share the one tile, which counts once
    assert list(analyze.tile_L(both, steps, g, 16)) == [240, 240, 240]
    assert list(analyze.tile_L(both, steps, g, 4)) == [80, 48, 32]


def test_m06_shares_of_one_run():
    s = toy()[0]
    out = analyze.m06_f(s, dict(rr_s=1e-4, maze_s=6e-5), 2e-4)
    assert out["f_sweep"] == pytest.approx(0.4) and out["f_maze"] == pytest.approx(0.6)
    assert out["f_flow"] == pytest.approx(0.3)
    gamer = analyze.m06_f(s, dict(iter_sec=[5.0, 8e-5], mr_sec=[4e-5]), None)
    assert gamer["f_sweep"] is None and gamer["f_maze"] == pytest.approx(0.5)
    assert gamer["f_flow"] is None


def test_m07_and_m08_and_m18():
    batches = DataFrame(dict(dram_read_B=[100, 300], dram_write_B=[10, 30], peak_alloc_B=[5, 7],
                             dram_read_dense_B=[1000, 1000], dram_write_dense_B=[100, 100],
                             attachments=[3, 1], nets=[1, 1], list_us=[100.0, 300.0],
                             wall_us=[1000.0, 3000.0]))
    memory = analyze.m07_memory(batches, dict(traffic_model=dict(basis="model")))
    assert memory["peak_alloc_B"] == 7 and memory["dram_read_B"] == 400
    assert memory["read_B_per_attachment"] == 100 and memory["write_B_per_net"] == 20
    assert memory["touched_over_dense_read"] == pytest.approx(0.2)
    assert memory["traffic_model_basis"] == "model"
    gamer = analyze.m07_memory(batches.assign(dram_read_B=np.nan, dram_write_B=np.nan)
                               .drop(columns=["dram_read_dense_B", "dram_write_dense_B"]), {})
    assert gamer["peak_alloc_B"] == 7 and np.isnan(gamer["dram_read_B"])
    sched = analyze.m08_sched(batches, dict(ripup_s=0.1, boundary_s=0.2, batching_s=0.3, rr_s=2.0))
    assert sched["list_us"] == 400 and sched["ripup_share"] == pytest.approx(0.05)
    assert sched["list_share"] == pytest.approx(400e-6 / 2)
    speed = analyze.m18_throughput(batches, dict(rr_s=2.0))
    assert speed["attachments_per_s"] == pytest.approx(1000) and speed["nets_per_s"] == 500
    assert speed["batch_wall_us_p50"] == 2000 and speed["design_rr_s"] == 2.0


def test_m12_tail():
    s, n, g = toy()
    # two nets: the last 10 % is ceil(0.2) = 1 unfinished net
    out = analyze.m12_tail(s, n.assign(attachments=[1, 2]))
    assert out["tail_time_share"] == pytest.approx(0.25)
    assert out["attachments_per_net"]["max"] == 2 and out["attachments_per_net"]["mean"] == 1.5
    gamer = analyze.m12_tail(s.assign(batch_unfinished=[1, 2]), n.assign(attachments=1))
    assert gamer["tail_time_share"] == pytest.approx(0.75)


def test_m13_m14_m15():
    s, n, g = toy()
    assert analyze.m13_J(s.assign(ready_tasks=[2, 1]))["p50"] == pytest.approx(1.5)
    beta = analyze.m14_beta(n, s, g).set_index("B")
    assert beta.loc[16, "beta"] == 0 and beta.loc[16, "beta_w"] == 0
    # B=4: only net 9 crosses tiles; net 7 works 12 cells * 2 layers, net 9 10 * 2 in two sweeps
    beta = analyze.m14_beta(n, s, g, sizes=(4,)).set_index("B")
    assert beta.loc[4, "beta"] == 0.5 and beta.loc[4, "beta_w"] == pytest.approx(40 / 64)
    reuse = analyze.m15_reuse(s.assign(cost_version=[0, 0]),
                              dict(cost_us=12.0, cost_changed_frac=0.5))
    assert reuse["cost_versions"] == 1 and reuse["sweeps_per_version"]["p50"] == 2
    assert reuse["cost_us"] == 12.0 and reuse["cost_changed_frac"] == 0.5


def toy_run(tmp_path, gamer=False, design="ispd19_test3", status="ok", name="run"):
    steps, nets, grid = toy()
    boxes = ("elx", "ely", "eux", "euy")
    steps = [dict(row, X=240, L=240, ready_tasks=1, cost_version=0)
             for row in steps.to_dict("records")]
    nets = [dict(row, attachments=row["finish_attach"] + 1) for row in nets.to_dict("records")]
    batches = [dict(rr=1, batch=0, wall_us=100.0, attachments=3, nets=2, peak_alloc_B=64)]
    if gamer:
        steps = [dict(row, A=240, A_bbox=row["A"], net=7, batch_unfinished=1) for row in steps]
        nets = [{k: v for k, v in row.items() if k not in boxes} for row in nets]
        summary = dict(layers=5, grid_x=12, grid_y=10, iter_sec=[1.0, 1e-3], mr_sec=[5e-4],
                       t_parse=0.1, t_grdb=0.1, t_run_ggr=0.3)
    else:
        summary = dict(grid, variant="full", mode="trace", rr_s=1e-3, maze_s=5e-4, ripup_s=1e-4,
                       boundary_s=1e-4, batching_s=1e-4)
    return fake_run(tmp_path, design, steps, batches, nets, summary, status, name)


METRICS = [f"m{i:02d}" for i in range(1, 19)]


def load_strict(run):
    def refuse(name):
        raise ValueError(name)
    with open(os.path.join(run, "metrics.json")) as f:
        return json.load(f, parse_constant=refuse)


def test_analyze_run_writes_every_metric(tmp_path):
    run = toy_run(tmp_path)
    analyze.analyze_run(run)
    out = load_strict(run)
    assert out["design"] == "ispd19_test3" and out["router"] == "full" and out["mode"] == "trace"
    assert out["rows"] == dict(steps=2, batches=1, nets=2)
    for key in METRICS:
        assert (out[key] is None) == (f"{key}_reason" in out), key
    assert [k for k in METRICS if out[k] is None] == ["m05", "m09", "m16", "m17"]
    assert out["m03"]["no_owner_share"] == pytest.approx(1 - (44 + 44) / 480)
    assert out["m04"]["0.1"] == pytest.approx(0.25)


def test_analyze_run_of_gamer_has_no_box_metrics(tmp_path):
    run = toy_run(tmp_path, gamer=True)
    out = analyze.analyze_run(run)
    assert out["router"] == "gamer" and out["mode"] == "trace"
    for key in ("m02", "m11", "m14"):
        assert out[key] is None and "ebox" in out[f"{key}_reason"]
    assert out["m01"]["alpha"] == 1.0 and out["m01"]["alpha_bbox"] == pytest.approx(64 / 480)
    assert out["m04"]["bbox"]["0.1"] == pytest.approx(0.25)
    assert out["m06"]["f_flow"] == pytest.approx(5e-4 / 0.5)
    assert out["m03"]["x_over_v"] == 1.0 and out["m03"]["per_B"] is None


def test_eboxes_that_do_not_give_A_are_not_used(tmp_path):
    run = toy_run(tmp_path)
    steps = os.path.join(run, "steps.csv")
    text = open(steps).read().replace(",240,44,", ",240,46,")
    open(steps, "w").write(text)
    out = analyze.analyze_run(run)
    assert out["m02"] is None and "column A" in out["m02_reason"]


def test_header_only_trace(tmp_path):
    run = fake_run(tmp_path, "ispd18_test1", summary=dict(variant="full", mode="trace"))
    out = analyze.analyze_run(run)
    assert out["rows"] == dict(steps=0, batches=0, nets=0)
    for key in ("m01", "m02", "m04", "m07", "m11", "m18"):
        assert out[key] is None and out[f"{key}_reason"], key
    load_strict(run)


def test_timed_run_has_no_steps(tmp_path):
    run = toy_run(tmp_path)
    os.remove(os.path.join(run, "steps.csv"))
    out = analyze.analyze_run(run)
    assert out["m01"] is None and "steps.csv" in out["m01_reason"]
    assert out["m18"]["nets_per_s"] == pytest.approx(2e4)
    assert out["m06"]["f_sweep"] is None and out["m06"]["f_maze"] == pytest.approx(0.5)


def cli(run, *args):
    env = dict(os.environ, PYTHONPATH=str(SGR / "tools"))
    return subprocess.run([PY, "-m", "sgr.analyze", "--run", run, *args], env=env,
                          capture_output=True, text=True)


def test_holdout_is_refused(tmp_path):
    run = fake_run(tmp_path, "ispd18_test8")
    done = cli(run)
    assert done.returncode == 2 and "hold-out" in done.stderr
    assert not os.path.exists(os.path.join(run, "metrics.json"))
    assert cli(run, "--allow-holdout").returncode == 0


@pytest.mark.parametrize("status", ["fail", None])
def test_run_that_is_not_ok_is_refused(tmp_path, status):
    run = toy_run(tmp_path, status=status)
    done = cli(run)
    assert done.returncode == 2 and "status.json" in done.stderr
    # only a missing status.json, as of a hand-made run, can be allowed
    assert cli(run, "--allow-unverified").returncode == (0 if status is None else 2)


def png_size(path):
    with open(path, "rb") as f:
        head = f.read(24)
    assert head[:8] == b"\x89PNG\r\n\x1a\n"
    return int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")


def test_cli_plots(tmp_path):
    run = toy_run(tmp_path)
    done = cli(run, "--plots")
    assert done.returncode == 0, done.stderr
    for name in ("alignment.png", "alpha_gamma_B64.png", "tile_sizes.png"):
        assert png_size(os.path.join(run, name)) == (1600, 900), name
    run = toy_run(tmp_path, gamer=True, name="gamer")
    done = cli(run, "--plots")
    assert done.returncode == 0, done.stderr
    assert "skipped alpha_gamma_B64.png" in done.stdout and "skipped tile_sizes.png" in done.stdout
    assert os.path.exists(os.path.join(run, "alignment.png"))
    assert not os.path.exists(os.path.join(run, "alpha_gamma_B64.png"))


def test_tile_sizes_of_several_runs(tmp_path):
    runs = [toy_run(tmp_path, name="a"), toy_run(tmp_path, name="b"),
            toy_run(tmp_path, gamer=True, name="c")]
    out = tmp_path / "sizes.png"
    assert plots.plot_tile_sizes(runs, out) and png_size(out) == (1600, 900)


def test_grid_of_a_scalable_gr_run_comes_from_a_snapshot(tmp_path, monkeypatch):
    snapio.write_snapshot(tmp_path / "toy.z.snap", synth.make_s1())
    monkeypatch.setattr(analyze, "SNAPS", tmp_path)
    assert analyze.find_grid(dict(design="toy")) == dict(L=5, X=12, Y=10, m1dir=0)
    assert analyze.find_grid(dict(design="other")) is None


STEP_METRICS = ("m01", "m02", "m03", "m04", "m10", "m11", "m12", "m13", "m14", "m15")


def timed_run(tmp_path, gamer):
    """A timed directory: GAMER's has no CSV file at all, scalable-gr's only lacks steps.csv."""
    run = toy_run(tmp_path, gamer=gamer)
    for name in ("steps.csv", "batches.csv", "nets.csv") if gamer else ("steps.csv",):
        os.remove(os.path.join(run, name))
    if not gamer:
        path = os.path.join(run, "summary.json")
        with open(path) as f:
            summary = json.load(f)
        with open(path, "w") as f:
            json.dump(dict(summary, mode="timed"), f)
    return run


@pytest.mark.parametrize("gamer", [True, False])
def test_timed_directory(tmp_path, gamer):
    run = timed_run(tmp_path, gamer)
    done = cli(run, "--plots")
    assert done.returncode == 0, done.stderr
    assert "a GAMER trace" not in done.stdout
    out = load_strict(run)
    assert out["mode"] == "timed"
    for key in STEP_METRICS:
        assert out[key] is None and out[f"{key}_reason"], key
    m06 = out["m06"]
    assert m06["mode"] == "timed" and "note" not in m06
    assert m06["f_maze"] == pytest.approx(0.5)
    for key in ("f_sweep", "sweep_share_of_steps"):
        assert m06[key] is None and "timed" in m06[f"{key}_reason"], key
    assert out["m08"]["rr_s"] == pytest.approx(1e-3)
    assert out["m18"]["design_rr_s"] == pytest.approx(1e-3) and "note" not in out["m18"]
    if gamer:
        assert m06["f_flow"] == pytest.approx(1e-3)
        assert out["rows"] == dict(steps=0, batches=None, nets=None)
        assert out["m07"] is None and "batches.csv" in out["m07_reason"]
        assert out["m18"]["nets_per_s"] is None
    else:
        assert out["m18"]["nets_per_s"] == pytest.approx(2e4)


def test_m06_of_trace_runs(tmp_path):
    for gamer in (True, False):
        out = analyze.analyze_run(toy_run(tmp_path, gamer=gamer, name=str(gamer)))
        m06 = out["m06"]
        assert m06["mode"] == "trace"
        assert "timed run" in m06["note"] and "sweep_share_of_steps" in m06["note"]
        assert "upper bound" in m06["note"] and "estimate" not in m06["note"]
        assert m06["sweep_share_of_steps"] == 1.0 and m06["f_maze"] == pytest.approx(0.5)
        assert "timed run" in out["m18"]["note"]
        if gamer:
            assert m06["f_sweep"] is None and "counting kernel" in m06["f_sweep_reason"]
        else:
            assert m06["f_sweep"] == pytest.approx(40e-6 / 1e-3)


def test_m06_share_of_steps_counts_every_step():
    s = toy()[0]
    steps = pd.concat([s, s.iloc[[0]].assign(axis="commit", step_us=40.0)])
    out = analyze.m06_f(steps, dict(variant="full", mode="trace", rr_s=1.0, maze_s=0.5), None)
    assert out["sweep_share_of_steps"] == pytest.approx(0.5)


def test_m08_shares_of_gamer():
    batches = DataFrame(dict(list_us=[np.nan]))
    out = analyze.m08_sched(batches, dict(iter_sec=[9.0, 1.0, 1.0], ripup_sec=[0.1, 0.1],
                                          batch_gen_sec=[0.05]))
    assert out["rr_s"] == 2.0 and out["ripup_share"] == pytest.approx(0.1)
    assert out["batching_share"] == pytest.approx(0.025)
    assert out["boundary_share"] is None and np.isnan(out["list_us"])


@pytest.mark.parametrize("wrong", [dict(X=13), dict(Y=50)])
def test_grid_with_a_wrong_X_or_Y_is_not_used(tmp_path, wrong):
    run = toy_run(tmp_path)
    path = os.path.join(run, "summary.json")
    with open(path) as f:
        summary = json.load(f)
    with open(path, "w") as f:
        json.dump(dict(summary, **wrong), f)
    out = analyze.analyze_run(run)
    for key in ("m02", "m11", "m14"):
        assert out[key] is None and "column V" in out[f"{key}_reason"], key
    assert out["m03"]["per_B"] is None


def test_alignment_plots_the_unfinished_nets_of_the_batch():
    s = toy()[0]
    # GAMER writes 1 into unfinished_nets; the count of the batch is in batch_unfinished
    gamer = s.assign(unfinished_nets=1, batch_unfinished=[2, 1], A_bbox=[24, 12])
    assert analyze.unfinished_column(gamer) == "batch_unfinished"
    assert analyze.unfinished_column(s) == "unfinished_nets"
    assert analyze.unfinished_column(s.assign(batch_unfinished=np.nan)) == "unfinished_nets"
    x, panels = plots.alignment_series(gamer, gamer=True)
    assert list(x) == [0.5, 1.5] and list(panels[1][1]) == [2, 1]
