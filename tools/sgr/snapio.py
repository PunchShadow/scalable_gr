"""Snapshot, solution and generic section-container files.

Mirrors src/core/container.h and src/core/snapshot.cpp: same section order, meta
keys and number formats, so both sides write identical bytes.
"""
import struct

import numpy as np

SNAPSHOT_MAGIC = "SGRSNAP1"
SOLUTION_MAGIC = "SGRSOL01"

_NAME_LEN = 16
_HEADER = struct.Struct(f"<{_NAME_LEN}sQ")

# meta keys in file order, with the kind of each value
_SNAPSHOT_META = [
    ("design", "str"), ("init", "str"),
    ("L", "int"), ("X", "int"), ("Y", "int"), ("N", "int"), ("m1dir", "int"),
    ("csrnScale", "int"), ("microns", "int"), ("stepX", "int"), ("stepY", "int"),
    ("m2pitch", "double"), ("unitViaCost", "float"),
    ("unitShortVioCost", "floats"), ("layerWidth", "ints"), ("layerPitch", "ints"),
]
_SOLUTION_META = [("design", "str"), ("router", "str"), ("variant", "str")]

# (section, dict key, dtype) in file order
_ROUTE_ARRAYS = [
    ("net_wire_off", "netWireOff", "<i4"), ("wire_seg", "wireSeg", "<i4"),
    ("net_via_off", "netViaOff", "<i4"), ("via_cell", "viaCell", "<i4"),
]
_SNAPSHOT_ARRAYS = [
    ("capacity", "capacity", "<f4"), ("wire_dist", "wireDist", "<f4"),
    ("fixed_length", "fixedLength", "<f4"), ("fixed_usage", "fixedUsage", "<f4"),
    ("wires", "wires", "<i4"), ("vias", "vias", "<i4"),
    ("net_noroute", "netNoroute", "<i4"), ("net_box", "netBox", "<i4"),
    ("ovfl_net", "ovflNet", "<i4"), ("net_pin_off", "netPinOff", "<i4"),
    ("pin_ap_off", "pinApOff", "<i4"), ("ap_cell", "apCell", "<i4"),
] + _ROUTE_ARRAYS


def write_container(path, magic, sections):
    """Write `sections` (name -> bytes) in iteration order."""
    head = magic.encode()
    if len(head) != 8:
        raise ValueError(f"{path}: magic {magic!r} is not 8 bytes")
    chunks = [head]
    for name, data in sections.items():
        raw = name.encode()
        if not 0 < len(raw) <= _NAME_LEN:
            raise ValueError(f"{path}: bad section name {name!r}")
        chunks += [_HEADER.pack(raw, len(data)), data]
    with open(path, "wb") as f:
        f.write(b"".join(chunks))


def read_container(path):
    """Return (magic, {name: bytes}) with the sections in file order."""
    with open(path, "rb") as f:
        blob = f.read()
    if len(blob) < 8:
        raise ValueError(f"{path}: too short to hold a magic")
    magic = blob[:8].decode("latin-1")
    sections = {}
    pos = 8
    while pos < len(blob):
        if pos + _HEADER.size > len(blob):
            raise ValueError(f"{path}: truncated file")
        raw, size = _HEADER.unpack_from(blob, pos)
        name = raw.split(b"\0", 1)[0].decode("latin-1")
        pos += _HEADER.size
        if size > len(blob) - pos:
            raise ValueError(f"{path}: truncated section '{name}'")
        if name in sections:
            raise ValueError(f"{path}: duplicate section '{name}'")
        sections[name] = blob[pos:pos + size]
        pos += size
    return magic, sections


def read_meta(path):
    """The meta section of a container that starts with one, without reading the arrays."""
    with open(path, "rb") as f:
        f.seek(8)  # the magic
        head = f.read(_HEADER.size)
        if len(head) < _HEADER.size or _HEADER.unpack(head)[0].rstrip(b"\0") != b"meta":
            raise ValueError(f"{path}: the first section is not 'meta'")
        text = f.read(_HEADER.unpack(head)[1]).decode()
    return dict(line.split("=", 1) for line in text.splitlines())


def _format(kind, value):
    if kind == "str":
        return value
    if kind == "int":
        return "%d" % value
    if kind == "float":
        return "%.9g" % np.float32(value)
    if kind == "double":
        return "%.17g" % value
    return ",".join(_format(kind[:-1], v) for v in value)


def _parse(kind, text):
    if kind == "str":
        return text
    if kind == "int":
        return int(text)
    if kind == "float":
        return float(np.float32(text))
    if kind == "double":
        return float(text)
    dtype = np.float32 if kind == "floats" else np.int32
    return np.array([_parse(kind[:-1], t) for t in text.split(",") if t], dtype=dtype)


def _write(path, magic, data, meta_spec, array_spec):
    lines = []
    for key, kind in meta_spec:
        value = _format(kind, data[key])
        if "\n" in value:
            raise ValueError(f"{path}: newline in meta value of '{key}'")
        lines.append(f"{key}={value}\n")
    lines.append("version=1\n")
    sections = {"meta": "".join(lines).encode()}
    for name, key, dtype in array_spec:
        array = np.asarray(data[key])
        if array.size:  # refuse lossy conversions such as float -> int
            array = array.astype(dtype, casting="same_kind")
        sections[name] = array.astype(dtype).tobytes()
    write_container(path, magic, sections)


def _read(path, magic, meta_spec, array_spec):
    found, sections = read_container(path)
    if found != magic:
        raise ValueError(f"{path}: wrong magic {found!r}, expected {magic}")

    def section(name):
        if name not in sections:
            raise ValueError(f"{path}: missing section '{name}'")
        return sections[name]

    meta = dict(line.split("=", 1) for line in section("meta").decode().split("\n") if "=" in line)

    def value(key):
        if key not in meta:
            raise ValueError(f"{path}: section 'meta' lacks key '{key}'")
        return meta[key]

    if value("version") != "1":
        raise ValueError(f"{path}: unsupported version {value('version')}")
    data = {}
    for key, kind in meta_spec:
        text = value(key)
        try:
            data[key] = _parse(kind, text)
        except ValueError:
            raise ValueError(f"{path}: section 'meta' has a bad number for '{key}'") from None
    for name, key, dtype in array_spec:
        raw = section(name)
        if len(raw) % 4:
            raise ValueError(f"{path}: section '{name}' has a partial element")
        data[key] = np.frombuffer(raw, dtype=dtype).copy()
    return data


def read_snapshot(path):
    return _read(path, SNAPSHOT_MAGIC, _SNAPSHOT_META, _SNAPSHOT_ARRAYS)


def write_snapshot(path, snap):
    _write(path, SNAPSHOT_MAGIC, snap, _SNAPSHOT_META, _SNAPSHOT_ARRAYS)


def read_solution(path):
    return _read(path, SOLUTION_MAGIC, _SOLUTION_META, _ROUTE_ARRAYS)


def write_solution(path, sol):
    _write(path, SOLUTION_MAGIC, sol, _SOLUTION_META, _ROUTE_ARRAYS)


def state_hash(snap):
    """FNV-1a 64 over the bytes of wires, then vias (Snapshot::stateHash)."""
    data = b"".join(np.asarray(snap[k], dtype="<i4").tobytes() for k in ("wires", "vias"))
    prime, mask = 1099511628211, (1 << 64) - 1
    h, done = 14695981039346656037, 0
    # A zero byte only multiplies by the prime, so each run of zeros (most of a
    # demand array) is applied as one power.
    for i in np.flatnonzero(np.frombuffer(data, dtype=np.uint8)).tolist():
        h = (h * pow(prime, i - done, 1 << 64)) & mask
        h = ((h ^ data[i]) * prime) & mask
        done = i + 1
    return (h * pow(prime, len(data) - done, 1 << 64)) & mask
