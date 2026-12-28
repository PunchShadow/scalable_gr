import struct
import subprocess

import numpy as np
import pytest

from helpers import BUILD
from sgr import snapio, synth


def assert_same(a, b):
    assert set(a) == set(b)
    for k in b:
        assert type(a[k]) is type(b[k]), k
        if isinstance(b[k], np.ndarray):
            assert a[k].dtype == b[k].dtype, k
        assert np.array_equal(a[k], b[k]), k


def naive_fnv1a(data):
    h = 14695981039346656037
    for byte in data:
        h = ((h ^ byte) * 1099511628211) % 2**64
    return h


def section(name, payload):
    return name.encode().ljust(16, b"\0") + struct.pack("<Q", len(payload)) + payload


def i32(*v):
    return struct.pack(f"<{len(v)}i", *v)


def run_synth(path, *extra):
    cmd = [BUILD / "sgr_synth", "--out", path, *extra]
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def test_python_reads_cpp_file(tmp_path):
    f = tmp_path / "s1.snap"
    run_synth(f)
    assert_same(snapio.read_snapshot(f), synth.make_s1())


def test_python_writes_the_same_bytes_as_cpp(tmp_path):
    run_synth(tmp_path / "cpp.snap")
    snapio.write_snapshot(tmp_path / "py.snap", synth.make_s1())
    assert (tmp_path / "py.snap").read_bytes() == (tmp_path / "cpp.snap").read_bytes()


def test_python_round_trip(tmp_path):
    s = synth.make_s1()
    s["m2pitch"] = 0.1 + 0.2
    s["unitViaCost"] = float(np.float32(1.0 / 3.0))
    s["unitShortVioCost"] = np.array([0.1, 16777216.0, 1e-30], dtype=np.float32)
    s["capacity"][1234] = 2.0 / 3.0
    snapio.write_snapshot(tmp_path / "a.snap", s)
    assert_same(snapio.read_snapshot(tmp_path / "a.snap"), s)


def test_s1_known_answers():
    s = synth.make_s1()
    assert int(s["wires"].sum()) == 35
    assert int(s["vias"].sum()) == 18
    assert s["ovflNet"].tolist() == [1, 1, 1, 0, 0, 1]
    assert s["netNoroute"].tolist() == [0, 0, 0, 0, 1, 0]


def test_state_hash_matches_cpp(tmp_path):
    out = run_synth(tmp_path / "s1.snap", "--print-hash")
    assert snapio.state_hash(synth.make_s1()) == int(out.strip())


def test_state_hash_is_fnv1a_of_wires_then_vias():
    rng = np.random.default_rng(1)
    wires = rng.integers(-3, 4, 500).astype(np.int32)
    vias = np.zeros(300, dtype=np.int32)
    vias[[0, 17, 200]] = [1, 2**31 - 1, 5]
    snap = {"wires": wires, "vias": vias}
    assert snapio.state_hash(snap) == naive_fnv1a(wires.tobytes() + vias.tobytes())


# The same bytes are spelled out in tests/cpp/test_snapshot.cpp.
SOLUTION_BYTES = (
    b"SGRSOL01"
    + section("meta", b"design=d\nrouter=sgr\nvariant=full\nversion=1\n")
    + section("net_wire_off", i32(0, 1))
    + section("wire_seg", i32(7, 3))
    + section("net_via_off", i32(0, 1))
    + section("via_cell", i32(9))
)


def test_solution_file_layout_and_round_trip(tmp_path):
    sol = {
        "design": "d",
        "router": "sgr",
        "variant": "full",
        "netWireOff": np.array([0, 1], dtype=np.int32),
        "wireSeg": np.array([7, 3], dtype=np.int32),
        "netViaOff": np.array([0, 1], dtype=np.int32),
        "viaCell": np.array([9], dtype=np.int32),
    }
    snapio.write_solution(tmp_path / "a.sol", sol)
    assert (tmp_path / "a.sol").read_bytes() == SOLUTION_BYTES
    assert_same(snapio.read_solution(tmp_path / "a.sol"), sol)


def test_container_keeps_order_and_unknown_sections_are_skipped(tmp_path):
    f = tmp_path / "c.bin"
    snapio.write_container(f, "SGRBAT01", {"zz": b"1", "aa": b"", "mm": b"23"})
    magic, sections = snapio.read_container(f)
    assert magic == "SGRBAT01"
    assert list(sections.items()) == [("zz", b"1"), ("aa", b""), ("mm", b"23")]

    f.write_bytes(SOLUTION_BYTES + section("from_the_future", b"xyz"))
    assert snapio.read_solution(f)["viaCell"].tolist() == [9]


@pytest.mark.parametrize(
    "data, message",
    [
        (b"SGRSNAP1", "SGRSOL01"),
        (b"SGR", "magic"),
        (SOLUTION_BYTES[:-1], "truncated"),
        (SOLUTION_BYTES + b"abc", "truncated"),
        (b"SGRSOL01" + section("meta", b"version=1\n"), "design"),
        (SOLUTION_BYTES[: -len(section("via_cell", i32(9)))], "via_cell"),
    ],
)
def test_errors_name_the_file_and_the_problem(tmp_path, data, message):
    f = tmp_path / "bad.sol"
    f.write_bytes(data)
    with pytest.raises(ValueError) as e:
        snapio.read_solution(f)
    assert str(f) in str(e.value)
    assert message in str(e.value)


def test_writer_rejects_long_section_name(tmp_path):
    with pytest.raises(ValueError, match="a_name_of_17_char"):
        snapio.write_container(tmp_path / "c.bin", "SGRBAT01", {"a_name_of_17_char": b""})
