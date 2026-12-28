"""Score a routing solution against its snapshot; every router is judged by this.

Demand and overflow follow GGR (InCellUsage.cuh and the markOverflow* kernels of
GPURouter.cu); gr_wl and est_shorts follow Xplace (calc_gr_wl_via and
estimate_num_shorts in src/core/route_force.py, on the tensors built by
GPURouterTorch.cu). Arrays are flat L*N*N in GGR indexing.

CLI: python -m sgr.evaluate --snapshot S --solution SOL --out eval.json
     [--xplace-json R.json] [--check-bin PATH]

With --check-bin (the scalable-gr executable) the output gains disconnected_nets,
the number of nets that `scalable-gr check` reports as disconnected.
Exit codes: 0 ok, 1 differs from Xplace, 2 bad input or output file.
"""
import argparse
import json
import subprocess
import sys

import numpy as np

from sgr import snapio

# (Xplace worker key, evaluate() key, relative tolerance; 0 means equal)
_XPLACE_CHECKS = [
    ("gr_wl", "gr_wl", 1e-6),
    ("gr_vias", "vias", 0.0),
    ("ovfl_nets", "ovfl_nets", 0.0),
    ("est_shorts", "est_shorts", 1e-4),
]


def _cells(snap):
    return snap["L"] * snap["N"] * snap["N"]


def _vertical(snap, layer):
    return ((layer & 1) ^ snap["m1dir"]) == 1


def _inside(snap, margin):
    """Mask of the wire slots e -> e+1 (e % N + 1 < N) within X x Y.

    With margin 0 the slot after a row's last edge is included, as in Xplace's
    (L, X, Y) tensors; margin 1 keeps only edges with both ends inside.
    """
    L, N = snap["L"], snap["N"]
    mask = np.zeros((L, N, N), dtype=bool)
    for layer in range(L):
        along, across = snap["X"], snap["Y"]
        if _vertical(snap, layer):
            along, across = across, along
        mask[layer, :across, :min(along - margin, N - 1)] = True
    return mask.ravel()


def rebuild_demand(snap, sol):
    """(wires, vias) of the solution's routes, each use counted."""
    cells = _cells(snap)
    seg = sol["wireSeg"].reshape(-1, 2).astype(np.int64)
    # +1 where a segment starts and -1 past its last edge, then accumulate
    step = (np.bincount(seg[:, 0], minlength=cells)
            - np.bincount(seg[:, 0] + seg[:, 1], minlength=cells))
    wires = np.cumsum(step).astype(np.int32)
    vias = np.bincount(sol["viaCell"], minlength=cells).astype(np.int32)
    return wires, vias


def _via_usage(snap, vias):
    """inCellViaUsage of every cell: vias to the layer above and from the one below."""
    L, N = snap["L"], snap["N"]
    by_layer = vias.reshape(L, N, N)
    usage = np.zeros((L, N, N), dtype=np.int64)
    usage[:-1] += by_layer[:-1]
    usage[1:] += by_layer[:-1].transpose(0, 2, 1)  # the two layers swap coordinates
    return usage.ravel()


def _two_cells_via_usage(snap, vias):
    """twoCellsViaUsage of every slot e % N + 1 < N (0 elsewhere), float32."""
    N = snap["N"]
    usage = _via_usage(snap, vias).reshape(-1, N)
    result = np.zeros(usage.shape, dtype=np.float32)
    result[:, :-1] = np.sqrt(0.5 * (usage[:, :-1] + usage[:, 1:])) * 1.5
    return result.ravel()


def wire_demand(snap, wires, vias):
    """wireDemand of every slot e % N + 1 < N (0 elsewhere), float32."""
    demand = wires.astype(np.float32) + snap["fixedUsage"] + _two_cells_via_usage(snap, vias)
    demand[snap["N"] - 1::snap["N"]] = 0.0
    return demand


def overflow_marks(snap, wires, vias):
    """(wire_ovfl, via_ovfl) as markOverflowWires and markOverflowVias set them."""
    L, N = snap["L"], snap["N"]
    capacity = snap["capacity"]
    wire_ovfl = wire_demand(snap, wires, vias) > capacity
    wire_ovfl[N - 1::N] = False

    # inCellUsedArea: half of the wire usage on the two edges at each cell
    edge = (snap["fixedUsage"] + wires.astype(np.float32)).reshape(-1, N)
    area = np.zeros_like(edge)
    area[:, 1:] += edge[:, :-1]
    area[:, :-1] += edge[:, :-1]
    full = (area.ravel() / 2 > capacity).reshape(L, N, N)
    via_ovfl = np.zeros((L, N, N), dtype=bool)
    via_ovfl[:-1] = full[:-1] | full[1:].transpose(0, 2, 1)
    return wire_ovfl, via_ovfl.ravel()


def _net_of(offsets):
    return np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))


def overflow_nets(snap, sol, wire_ovfl, via_ovfl):
    """Nets whose route uses an overflowed wire edge or via; connectivity is ignored."""
    marks = np.zeros(len(sol["netWireOff"]) - 1, dtype=bool)
    seg = sol["wireSeg"].reshape(-1, 2).astype(np.int64)
    before = np.concatenate([[0], np.cumsum(wire_ovfl)])  # overflowed edges below each index
    hit = before[seg[:, 0] + seg[:, 1]] > before[seg[:, 0]]
    marks[_net_of(sol["netWireOff"])[hit]] = True
    marks[_net_of(sol["netViaOff"])[via_ovfl[sol["viaCell"]]]] = True
    return marks


def vias_in_pin(snap, sol):
    """Vias, with multiplicity, that join two access points of one pin of their net."""
    N, cells = snap["N"], _cells(snap)
    pin = _net_of(snap["pinApOff"])  # of each access point
    cell = snap["apCell"].astype(np.int64)
    # the cell above, whose layer swaps the two coordinates
    layer, across, along = cell // (N * N), cell // N % N, cell % N
    above = (layer + 1) * N * N + along * N + across
    lower = (layer + 1 < snap["L"]) & np.isin(pin * cells + above, pin * cells + cell)
    net = _net_of(snap["netPinOff"])[pin[lower]]
    via_net = _net_of(sol["netViaOff"])
    return int(np.isin(via_net * cells + sol["viaCell"], net * cells + cell[lower]).sum())


def _est_shorts(snap, wires, vias):
    pitch = float(snap["layerPitch"][1])
    h_first = 1 if snap["m1dir"] else 0
    area = snap["layerWidth"].astype(np.float32)
    area[h_first::2] *= np.float32(snap["stepX"] / snap["microns"] / pitch / pitch)
    area[1 - h_first::2] *= np.float32(snap["stepY"] / snap["microns"] / pitch / pitch)

    inside = _inside(snap, margin=0)
    wire_dmd = wires.astype(np.float32) + snap["fixedUsage"]
    over = np.where(inside, np.maximum(wire_dmd - snap["capacity"], 0), 0)
    short_area = (over.reshape(snap["L"], -1).sum(axis=1, dtype=np.float64) * area).sum()
    short_vias = _two_cells_via_usage(snap, vias)[over > 0].sum(dtype=np.float64)
    return float(short_area + short_vias)


def evaluate(snap, sol, weights=(0.5, 4.0, 500.0)):
    """Metrics of `sol`; score = weights . (gr_wl, vias, est_shorts).

    score_excl_pin leaves out the vias_in_pin, which no connection needs.
    """
    wires, vias = rebuild_demand(snap, sol)
    wire_ovfl, via_ovfl = overflow_marks(snap, wires, vias)

    wl_edges = int(sol["wireSeg"][1::2].sum(dtype=np.int64))
    num_vias = len(sol["viaCell"])
    gr_wl = wl_edges * max(snap["stepX"], snap["stepY"]) / int(snap["layerPitch"][1])

    # GGR marks a failed pattern route (no route at all) as overflow.
    empty = ((np.diff(sol["netWireOff"]) == 0) & (np.diff(sol["netViaOff"]) == 0)
             & (snap["netNoroute"] == 0))
    empty_route_nets = int(empty.sum())
    ovfl_nets = int(overflow_nets(snap, sol, wire_ovfl, via_ovfl).sum()) + empty_route_nets

    excess = wire_demand(snap, wires, vias) - snap["capacity"]
    valid = _inside(snap, margin=1)
    valid[:snap["N"] * snap["N"]] = False  # layer 0 has no wires
    excess = excess[valid]
    excess = excess[excess > 0]

    est_shorts = _est_shorts(snap, wires, vias)
    in_pin = vias_in_pin(snap, sol)

    def score(via_count):
        return float(weights[0] * gr_wl + weights[1] * via_count + weights[2] * est_shorts)

    return {
        "design": sol["design"], "router": sol["router"],
        "wl_edges": wl_edges, "gr_wl": gr_wl, "vias": num_vias,
        "ovfl_nets": ovfl_nets, "empty_route_nets": empty_route_nets,
        "ovfl_edges": int(excess.size), "overflow_sum": float(excess.sum(dtype=np.float64)),
        "est_shorts": est_shorts,
        "score": score(num_vias),
        "vias_in_pin": in_pin, "score_excl_pin": score(num_vias - in_pin),
    }


class _BadFile(Exception):
    pass


def _load(path, reader):
    try:
        return reader(path)
    except (OSError, ValueError) as error:
        raise _BadFile(f"{path}: {error}") from None


def _check_fits(path, snap, sol):
    """Reject a solution that does not belong to the snapshot's nets and grid."""
    nets = len(snap["netNoroute"])
    seg, via = sol["wireSeg"], sol["viaCell"]
    for key, count in (("netWireOff", len(seg) / 2), ("netViaOff", len(via))):
        off = sol[key]
        if (len(off) != nets + 1 or off[0] != 0 or off[-1] != count or np.any(np.diff(off) < 0)):
            raise _BadFile(f"{path}: {key} does not describe {nets} nets")
    start, length = seg[0::2].astype(np.int64), seg[1::2].astype(np.int64)
    cells = _cells(snap)
    if (np.any(start < 0) or np.any(length < 0) or np.any(start % snap["N"] + length >= snap["N"])
            or np.any(start >= cells) or np.any(via < 0) or np.any(via >= cells)):
        raise _BadFile(f"{path}: route leaves the grid")


def _read_reference(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    for key, _, _ in _XPLACE_CHECKS:
        if not isinstance(data, dict) or not isinstance(data.get(key), (int, float)):
            raise ValueError(f"no number under key '{key}'")
    return data


def _disconnected_nets(check_bin, snapshot, solution):
    command = [check_bin, "check", "--snapshot", snapshot, "--solution", solution]
    try:
        done = subprocess.run(command, capture_output=True, text=True)
        if done.returncode != 0:
            raise ValueError(f"exit code {done.returncode}: {done.stderr.strip()}")
        return len(json.loads(done.stdout)["disconnected"])
    except (OSError, ValueError, KeyError) as error:
        raise _BadFile(f"{check_bin}: {error}") from None


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m sgr.evaluate", description=__doc__.split("\n")[0])
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--solution", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--xplace-json", help="Xplace worker result to compare against")
    parser.add_argument("--check-bin", help="scalable-gr executable, to count disconnected nets")
    args = parser.parse_args(argv)

    try:
        snap = _load(args.snapshot, snapio.read_snapshot)
        sol = _load(args.solution, snapio.read_solution)
        _check_fits(args.solution, snap, sol)
        reference = _load(args.xplace_json, _read_reference) if args.xplace_json else None
        result = evaluate(snap, sol)
        if args.check_bin:
            result["disconnected_nets"] = _disconnected_nets(args.check_bin, args.snapshot,
                                                             args.solution)
        try:
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2)
                f.write("\n")
        except OSError as error:
            raise _BadFile(f"{args.out}: {error}") from None
    except _BadFile as error:
        print(f"evaluate: {error}", file=sys.stderr)
        return 2

    status = 0
    for theirs_key, key, tolerance in _XPLACE_CHECKS if reference else []:
        ours, theirs = result[key], reference[theirs_key]
        if not abs(ours - theirs) <= tolerance * abs(theirs):
            print(f"{theirs_key}: evaluator {ours} != xplace {theirs}")
            status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
