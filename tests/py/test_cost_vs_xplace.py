"""`scalable-gr cost-dump` against the costs GGR computed itself."""
import subprocess

import numpy as np
import pytest

from helpers import CHECK_BIN, SGR_GPU, run_worker
from sgr import snapio

INF_COST = 10_000_000


def read_costs(path):
    """(meta text, cost, via_cost) with the arrays shaped L x N x N."""
    magic, sections = snapio.read_container(path)
    assert magic == "SGRCOST1" and list(sections) == ["meta", "cost", "via_cost"]
    meta = dict(line.split("=", 1) for line in sections["meta"].decode().splitlines())
    shape = (int(meta["L"]), int(meta["N"]), int(meta["N"]))
    arrays = [np.frombuffer(sections[k], "<i4").reshape(shape) for k in ("cost", "via_cost")]
    return (sections["meta"], *arrays)


@pytest.mark.gpu
def test_cost_matches_xplace(snap_ispd19_test3_z, tmp_path):
    """Also shows that ripupNetLevel removes the same nets as GAMER: the demand must agree."""
    run_worker("ispd19_test3", init="z", rrr_iters=1, dump_cost=tmp_path / "xplace")
    subprocess.run([str(CHECK_BIN), "cost-dump", "--snapshot", str(snap_ispd19_test3_z), "--ripup", "net",
                    "--iter", "1", "--gpu", str(SGR_GPU), "--out", str(tmp_path / "ours")], check=True)
    meta, cost, via = read_costs(tmp_path / "ours")
    x_meta, x_cost, x_via = read_costs(tmp_path / "xplace")
    assert meta == x_meta

    # Layer 0 has no wires: GGR prices it but never reads the price, ours is INF_COST. The
    # last slot of a row is no edge and the top layer has no vias, so GGR has no value there.
    assert (cost[0] == INF_COST).all() and (cost[:, :, -1] == INF_COST).all()
    assert (via[-1] == INF_COST).all()
    for name, ours, theirs in (("cost", cost[1:, :, :-1], x_cost[1:, :, :-1]),
                               ("via_cost", via[:-1], x_via[:-1])):
        diff = np.abs(ours.astype(np.int64) - theirs)
        assert (diff == 0).mean() >= 0.9999 and diff.max() <= 1, name

    # not only bare wire lengths: congestion adds to many of the compared costs
    snap = snapio.read_snapshot(snap_ispd19_test3_z)
    capacity, length = (snap[k].reshape(cost.shape)[1:, :, :-1] for k in ("capacity", "wireDist"))
    wire = cost[1:, :, :-1]
    congested = (capacity >= 0.01) & (wire < INF_COST) & (wire > length)
    assert congested.sum() >= 1000


@pytest.mark.gpu
def test_worker_fails_without_a_cost_dump(tmp_path):
    """No maze batch runs, so GGR writes no dump; an old file must not pass for one."""
    path = tmp_path / "missing.cost"
    path.write_bytes(b"from an earlier run")
    with pytest.raises(RuntimeError, match=rf"exit code 1, (.|\n)*no cost dump(.|\n)*{path.name}"):
        run_worker("ispd19_test3", init="z", rrr_iters=0, dump_cost=path)
    assert not path.exists()


@pytest.mark.parametrize("change, message", [
    ({"--ripup": "edge"}, "--ripup"), ({"--iter": "x"}, "--iter"), ({"--iter": "0"}, "--iter"),
    ({"--iter": "2"}, "--iter"), ({"--iter": "1x"}, "--iter"), ({"--gpu": "-1"}, "--gpu"),
    ({"--rrr-iters": "0"}, "--rrr-iters"), ({"--iter": None}, "--iter"),
])
def test_cost_dump_usage_errors(change, message, tmp_path):
    options = {"--snapshot": "unused.snap", "--ripup": "net", "--iter": "1",
               "--out": str(tmp_path / "out"), **change}
    args = [part for name, value in options.items() if value is not None for part in (name, value)]
    done = subprocess.run([str(CHECK_BIN), "cost-dump", *args], capture_output=True, text=True)
    assert done.returncode == 2 and "usage:" in done.stderr
    assert message in done.stderr.splitlines()[0]
