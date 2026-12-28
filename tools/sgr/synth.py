"""Hand-built cases with known answers; same content as tests/cpp/synth.h."""
import numpy as np

_L, _X, _Y, _N, _M1DIR = 5, 12, 10, 32, 0

# S1 nets: pins (x, y); wires (layer, from, to), lower end first; vias
# (x, y, lower layer); noroute; ovfl.
_S1_NETS = [
    ([(1, 1), (10, 1)], [(2, (1, 1), (10, 1))],
     [(1, 1, 0), (1, 1, 1), (10, 1, 1), (10, 1, 0)], 0, 1),
    ([(2, 1), (9, 1)], [(2, (2, 1), (9, 1))],
     [(2, 1, 0), (2, 1, 1), (9, 1, 1), (9, 1, 0)], 0, 1),
    ([(3, 1), (8, 1), (5, 6)], [(2, (3, 1), (8, 1)), (1, (5, 1), (5, 6))],
     [(3, 1, 0), (3, 1, 1), (8, 1, 1), (8, 1, 0), (5, 1, 1), (5, 6, 0)], 0, 1),
    ([(1, 8), (10, 8)], [(2, (1, 8), (10, 8))],
     [(1, 8, 0), (1, 8, 1), (10, 8, 1), (10, 8, 0)], 0, 0),
    ([(6, 4), (6, 4)], [], [], 1, 0),
    ([(2, 7), (9, 3)], [], [], 0, 1),  # pattern routing is taken to have failed
]


def _vertical(layer):
    return ((layer & 1) ^ _M1DIR) == 1


def _idx(layer, x, y):
    across, along = (x, y) if _vertical(layer) else (y, x)
    return layer * _N * _N + across * _N + along


def _int32(values):
    return np.array(values, dtype=np.int32)


def make_s1():
    cells = _L * _N * _N
    capacity = np.zeros(cells, dtype=np.float32)
    wire_dist = np.zeros(cells, dtype=np.float32)
    for layer in range(1, _L):
        along, across = (_Y, _X) if _vertical(layer) else (_X, _Y)
        for row in range(across):
            start = layer * _N * _N + row * _N
            capacity[start:start + along - 1] = 4.0
            wire_dist[start:start + along - 1] = 100.0

    wires = np.zeros(cells, dtype=np.int32)
    vias = np.zeros(cells, dtype=np.int32)
    net_pin_off, pin_ap_off, ap_cell, net_box = [0], [0], [], []
    net_wire_off, wire_seg, net_via_off, via_cell = [0], [], [0], []
    noroute, ovfl = [], []
    for pins, net_wires, net_vias, no_route, overflow in _S1_NETS:
        for x, y in pins:
            ap_cell.append(_idx(0, x, y))
            pin_ap_off.append(len(ap_cell))
        net_pin_off.append(len(pin_ap_off) - 1)
        xs, ys = zip(*pins)
        net_box += [min(xs), min(ys), max(xs), max(ys)]
        for layer, a, b in net_wires:
            start = _idx(layer, *a)
            length = _idx(layer, *b) - start
            wire_seg += [start, length]
            wires[start:start + length] += 1
        net_wire_off.append(len(wire_seg) // 2)
        for x, y, layer in net_vias:
            via_cell.append(_idx(layer, x, y))
            vias[via_cell[-1]] += 1
        net_via_off.append(len(via_cell))
        noroute.append(no_route)
        ovfl.append(overflow)

    return {
        "design": "S1", "init": "synth",
        "L": _L, "X": _X, "Y": _Y, "N": _N, "m1dir": _M1DIR,
        "csrnScale": 8, "microns": 1000, "stepX": 3000, "stepY": 3000,
        "m2pitch": 200.0, "unitViaCost": 400.0,
        "unitShortVioCost": np.array([0, 50, 50, 50, 50], dtype=np.float32),
        "layerWidth": _int32([100] * _L), "layerPitch": _int32([200] * _L),
        "capacity": capacity, "wireDist": wire_dist,
        "fixedLength": np.zeros(cells, dtype=np.float32),
        "fixedUsage": np.zeros(cells, dtype=np.float32),
        "wires": wires, "vias": vias,
        "netNoroute": _int32(noroute), "netBox": _int32(net_box), "ovflNet": _int32(ovfl),
        "netPinOff": _int32(net_pin_off), "pinApOff": _int32(pin_ap_off),
        "apCell": _int32(ap_cell),
        "netWireOff": _int32(net_wire_off), "wireSeg": _int32(wire_seg),
        "netViaOff": _int32(net_via_off), "viaCell": _int32(via_cell),
    }
