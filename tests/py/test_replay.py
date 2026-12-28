"""Batch dumps of `scalable-gr route --dump-batch` and `scalable-gr replay`."""
import hashlib
import json
import statistics
import subprocess

import numpy as np
import pandas as pd
import pytest

from helpers import CHECK_BIN, route_command, run_replay, run_route, s1_snap
from sgr import snapio

MAGIC = "SGRBAT01"
SECTIONS = ["meta", "cost", "via_cost", "net_id", "box", "ebox", "retries", "exclusive",
            "net_term_off", "term_cell_off", "term_cell", "dist_hash", "path_off", "path_cell"]
# With one round no path can turn, so nets stall, are requeued and end up routed alone.
STALLING = dict(ripup="net", boundary="pad=0", rounds=1, rrr_iters=2)
ADAPTIVE = dict(ripup="edge", boundary="anbe")

# What the last version without --dump-batch gave on S1: the SHA-256 of solution.sol and the
# launches.
BEFORE = [
    (ADAPTIVE, "e8ee4ca11ad3e5ea0a49924df23af746ce699e9d4dff08d0bc8f71d750386c43",
     {"backtrace": 3, "cost_prefix": 2, "cost_via": 2, "cost_wire": 2, "demand": 2, "init_dist": 2,
      "reset": 3, "select": 3, "set_sources": 2, "sweep_hv": 15, "via": 18}),
    (STALLING, "724df63f9687a9de85c4e803b2242d08f52c53f9f6d61ef7494fe2bb3e53b706",
     {"backtrace": 12, "converge": 8, "cost_prefix": 10, "cost_via": 10, "cost_wire": 10,
      "demand": 7, "init_dist": 10, "reset": 12, "select": 12, "set_sources": 10, "sweep_hv": 11,
      "via": 23}),
]


def names(out_dir):
    return sorted(p.name for p in out_dir.glob("*.dump"))


def ints(sections, name):
    return np.frombuffer(sections[name], "<i4")


def rewrite(dump, path, **changed):
    """A copy of the dump with some sections replaced."""
    _, sections = snapio.read_container(dump)
    assert set(changed) <= set(sections)
    snapio.write_container(path, MAGIC, {**sections, **changed})
    return path


@pytest.fixture
def dump(tmp_path):
    run_route(s1_snap(tmp_path), tmp_path / "o", dump_batch="first", **ADAPTIVE)
    return tmp_path / "o" / "batch_rr1_b0.dump"


def test_dump_and_replay_on_s1(tmp_path, dump):
    assert names(tmp_path / "o") == [dump.name]
    done = run_replay(dump, "--verify")
    assert done.returncode == 0, done.stderr
    done = run_replay(dump, "--check-cpu")
    assert done.returncode == 0, done.stderr
    done = run_replay(dump, "--repeat", 5, "--out", tmp_path / "r.json")
    assert done.returncode == 0, done.stderr
    r = json.loads((tmp_path / "r.json").read_text())
    assert set(r) == {"wall_ms", "mean_ms", "std_ms", "attachments", "nets"}
    assert len(r["wall_ms"]) == 5 and all(t > 0 for t in r["wall_ms"])
    assert r["mean_ms"] == pytest.approx(statistics.mean(r["wall_ms"]), abs=1e-3)
    assert r["std_ms"] == pytest.approx(statistics.stdev(r["wall_ms"]), abs=1e-3)
    batch = pd.read_csv(tmp_path / "o/batches.csv").iloc[0]
    _, sections = snapio.read_container(dump)
    assert r["nets"] == batch.nets and r["attachments"] == len(sections["dist_hash"]) // 8


def test_dump_content(tmp_path, dump):
    magic, sections = snapio.read_container(dump)
    assert magic == MAGIC and list(sections) == SECTIONS
    meta = dict(line.split("=", 1) for line in sections["meta"].decode().splitlines())
    assert meta == {"design": "S1", "variant": "", "rr": "1", "batch": "0", "rounds": "5", "L": "5",
                    "X": "12", "Y": "10", "N": "32", "m1dir": "0", "version": "1"}
    assert len(ints(sections, "cost")) == len(ints(sections, "via_cost")) == 5 * 32 * 32
    nets = pd.read_csv(tmp_path / "o/nets.csv")
    nets = nets[(nets.rr == 1) & (nets.batch == 0)]
    assert list(ints(sections, "net_id")) == list(nets.net)
    assert ints(sections, "box").tolist() == nets[["lx", "ly", "ux", "uy"]].values.ravel().tolist()
    eboxes = nets[["elx", "ely", "eux", "euy"]].values
    assert ints(sections, "ebox").tolist() == eboxes.ravel().tolist()
    assert np.diff(ints(sections, "net_term_off")).tolist() == list(nets.terms)
    # nothing stalls here: a path per attached terminal, from the terminal to the first one
    offsets, cells = ints(sections, "path_off"), ints(sections, "path_cell")
    assert len(offsets) - 1 == nets.attachments.sum() and offsets[-1] == len(cells)
    first_end = ints(sections, "term_cell_off")[1]
    assert cells[offsets[1] - 1] in ints(sections, "term_cell")[:first_end]


def test_dump_selection(tmp_path):
    s1 = s1_snap(tmp_path)
    run_route(s1, tmp_path / "a", dump_batch="first,largest", **STALLING)
    batches = pd.read_csv(tmp_path / "a/batches.csv")
    nets = batches[batches.rr == 1].nets
    largest = int(nets.idxmax())  # the earliest of the largest
    assert largest > 0 and names(tmp_path / "a") == ["batch_rr1_b0.dump",
                                                     f"batch_rr1_b{largest}.dump"]
    # a retry has a number after those of the first round; other iterations count anew
    run_route(s1, tmp_path / "b", dump_batch=f"1:6,2:0,1:{largest},largest", **STALLING)
    expected = ["batch_rr1_b6.dump", "batch_rr2_b0.dump", f"batch_rr1_b{largest}.dump"]
    assert names(tmp_path / "b") == sorted(expected)
    same = f"batch_rr1_b{largest}.dump"
    assert (tmp_path / "a" / same).read_bytes() == (tmp_path / "b" / same).read_bytes()


def test_a_batch_that_never_runs_is_reported(tmp_path):
    command = route_command(s1_snap(tmp_path), tmp_path / "o", dump_batch="first,1:99", **ADAPTIVE)
    done = subprocess.run(command, capture_output=True, text=True)
    assert done.returncode == 0 and "1:99" in done.stderr
    assert names(tmp_path / "o") == ["batch_rr1_b0.dump"]


@pytest.mark.parametrize("options, solution, launches", BEFORE)
def test_dumping_changes_nothing_else(tmp_path, options, solution, launches):
    s1 = s1_snap(tmp_path)
    plain = run_route(s1, tmp_path / "plain", **options)["summary"]
    dumped = run_route(s1, tmp_path / "dumped", dump_batch="first,largest", **options)["summary"]
    for name, summary in (("plain", plain), ("dumped", dumped)):
        data = (tmp_path / name / "solution.sol").read_bytes()
        assert hashlib.sha256(data).hexdigest() == solution
        assert summary["launches"] == launches
    assert plain["peak_alloc_bytes"] == dumped["peak_alloc_bytes"]
    assert names(tmp_path / "plain") == []
    assert (tmp_path / "plain/nets.csv").read_bytes() == (tmp_path / "dumped/nets.csv").read_bytes()


def test_trace_mode_dumps_the_same(tmp_path):
    s1 = s1_snap(tmp_path)
    for mode in ("timed", "trace"):
        run_route(s1, tmp_path / mode, mode=mode, dump_batch="1:2,1:6", **STALLING)
    for name in ("batch_rr1_b2.dump", "batch_rr1_b6.dump"):
        assert (tmp_path / "timed" / name).read_bytes() == (tmp_path / "trace" / name).read_bytes()


def test_replay_of_stalled_and_exclusive_batches(tmp_path):
    run_route(s1_snap(tmp_path), tmp_path / "o", dump_batch="1:2,1:6", **STALLING)
    nets = pd.read_csv(tmp_path / "o/nets.csv")
    assert nets[(nets.rr == 1) & (nets.batch == 2)].stalled.sum() == 1
    for batch, exclusive in ((2, 0), (6, 1)):
        path = tmp_path / f"o/batch_rr1_b{batch}.dump"
        assert set(ints(snapio.read_container(path)[1], "exclusive")) == {exclusive}
        done = run_replay(path, "--verify", "--check-cpu", "--repeat", 2)
        assert done.returncode == 0, done.stderr


def test_verify_detects_tampering(tmp_path, dump):
    _, sections = snapio.read_container(dump)
    cost, path = ints(sections, "cost").copy(), ints(sections, "path_cell")
    hop = next(i for i in range(len(path) - 1) if path[i] // 32 == path[i + 1] // 32)
    cost[min(path[hop], path[hop + 1])] += 1000  # an edge that the first net uses
    done = run_replay(rewrite(dump, tmp_path / "cost.dump", cost=cost.tobytes()), "--verify")
    assert done.returncode == 1 and "attachment 0" in done.stderr
    # the reference gets the same costs, so the changed problem is still solved consistently
    assert run_replay(tmp_path / "cost.dump", "--check-cpu").returncode == 0

    hashes = np.frombuffer(sections["dist_hash"], "<u8").copy()
    hashes[-1] ^= 1
    done = run_replay(rewrite(dump, tmp_path / "hash.dump", dist_hash=hashes.tobytes()), "--verify")
    assert done.returncode == 1 and f"attachment {len(hashes) - 1}" in done.stderr

    cells = path.copy()
    cells[1] += 1
    done = run_replay(rewrite(dump, tmp_path / "path.dump", path_cell=cells.tobytes()), "--verify")
    assert done.returncode == 1 and "attachment 0" in done.stderr
    assert f"net {ints(sections, 'net_id')[0]}" in done.stderr


def test_replay_missing_file():
    done = run_replay("/nonexistent.dump", "--verify")
    assert done.returncode == 2 and "/nonexistent.dump" in done.stderr


def test_replay_invalid_dumps(tmp_path, dump):
    _, good = snapio.read_container(dump)
    bad = tmp_path / "bad.dump"

    def rejected(because):
        done = run_replay(bad, "--verify")
        assert done.returncode == 2 and str(bad) in done.stderr, done.stderr
        assert because in done.stderr, done.stderr

    bad.write_bytes(dump.read_bytes()[:-1])
    rejected("truncated")
    snapio.write_container(bad, "SGRSNAP1", good)
    rejected("magic")
    snapio.write_container(bad, MAGIC, {k: v for k, v in good.items() if k != "ebox"})
    rejected("ebox")
    cases = [("cost", good["cost"][:-4]),
             ("meta", good["meta"].replace(b"version=1", b"version=2")),
             ("meta", good["meta"].replace(b"N=32", b"N=-1")),
             ("meta", good["meta"].replace(b"rounds=5", b"rounds=x")),
             ("dist_hash", good["dist_hash"][:-8]), ("dist_hash", good["dist_hash"][:-1]),
             ("term_cell", np.full_like(ints(good, "term_cell"), 5 * 32 * 32).tobytes()),
             ("path_off", ints(good, "path_off")[::-1].tobytes()),
             ("exclusive", np.full_like(ints(good, "exclusive"), 7).tobytes()),
             ("ebox", np.full_like(ints(good, "ebox"), 99).tobytes())]
    for name, data in cases:
        rewrite(dump, bad, **{name: data})
        rejected("" if name == "ebox" else name)  # the engine finds boxes outside the layout


def without_steps(sections, tasks):
    """The changes that take the attachment steps out of a dump, and all tasks unless `tasks`."""
    none, offsets = b"", np.zeros(1, "<i4").tobytes()
    changed = dict(dist_hash=none, path_off=offsets, path_cell=none)
    if tasks:  # each net keeps its first terminal only, so that nothing is left to attach
        first = ints(sections, "net_term_off")[:-1]
        begin = ints(sections, "term_cell_off")
        cells = [ints(sections, "term_cell")[begin[t]:begin[t + 1]] for t in first]
        changed.update(net_term_off=np.arange(len(first) + 1, dtype="<i4").tobytes(),
                       term_cell_off=np.cumsum([0] + [len(c) for c in cells], dtype="<i4").tobytes(),
                       term_cell=np.concatenate(cells).tobytes())
    else:
        changed.update({name: none for name in ("net_id", "box", "ebox", "retries", "exclusive",
                                                "term_cell")},
                       net_term_off=offsets, term_cell_off=offsets)
    return changed


@pytest.mark.parametrize("tasks, message", [(False, "no task"), (True, "no attachment step")])
@pytest.mark.parametrize("action", ["--verify", "--check-cpu", "--repeat"])
def test_replay_rejects_a_dump_with_nothing_to_do(tmp_path, dump, tasks, message, action):
    _, sections = snapio.read_container(dump)
    path = rewrite(dump, tmp_path / "empty.dump", **without_steps(sections, tasks))
    done = run_replay(path, action, *([2] if action == "--repeat" else []))
    assert done.returncode == 2 and str(path) in done.stderr and message in done.stderr


@pytest.mark.parametrize("action", ["--verify", "--check-cpu", "--repeat"])
def test_replay_that_stalls_early_fails(tmp_path, dump, action):
    """Without rounds no path can leave its stack: all nets stall in the first step."""
    _, sections = snapio.read_container(dump)
    stored = len(sections["dist_hash"]) // 8
    assert stored > 1
    meta = sections["meta"].replace(b"rounds=5", b"rounds=0")
    path = rewrite(dump, tmp_path / "stall.dump", meta=meta)
    done = run_replay(path, action, *([2] if action == "--repeat" else []))
    assert done.returncode == 1, done.stderr
    if action != "--verify":  # which stops at the first difference
        assert f"1 attachment steps instead of {stored}" in done.stderr
    assert done.stdout == ""


def test_replay_usage_errors(tmp_path, dump):
    for args in ([], ["--repeat", 0], ["--repeat"], ["--verify", "--out", tmp_path / "x.json"],
                 ["--verify", "--verify"], ["--quick"]):
        done = run_replay(dump, *args)
        assert done.returncode == 2 and "usage:" in done.stderr
    done = subprocess.run([str(CHECK_BIN), "replay", "--verify"], capture_output=True, text=True)
    assert done.returncode == 2 and "--dump" in done.stderr


@pytest.mark.gpu
def test_isolation_on_real_batch(tmp_path, snap_ispd19_test3_z):
    run_route(snap_ispd19_test3_z, tmp_path / "o", ripup="net", boundary="pad=0",
              dump_batch="largest")
    (dump,) = (tmp_path / "o").glob("batch_*.dump")
    _, sections = snapio.read_container(dump)
    # otherwise there would be no isolation to check
    assert len(ints(sections, "net_id")) > 1 and len(sections["dist_hash"]) // 8 > 1
    for check in ("--verify", "--check-cpu"):
        done = run_replay(dump, check)
        assert done.returncode == 0, done.stderr
