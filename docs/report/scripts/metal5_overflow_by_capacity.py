"""Capacity classes of the overflowed edges, per router (dev design only)."""
import sys
import numpy as np
from sgr import snapio, evaluate

snap = snapio.read_snapshot(sys.argv[1])
L, N, X, Y = snap["L"], snap["N"], snap["X"], snap["Y"]
cap = snap["capacity"].reshape(L, N, N)
fixed = snap["fixedUsage"].reshape(L, N, N)
free = cap - fixed
bins = [-1e9, 0.01, 1, 2, 4, 8, 1e9]
names = ["free<0.01", "<1", "<2", "<4", "<8", ">=8"]
init_w, init_v = snap["wires"], snap["vias"]
def report(tag, wires, vias):
    dem = evaluate.wire_demand(snap, wires, vias).reshape(L, N, N)
    w = wires.reshape(L, N, N)
    over = np.clip(dem - cap, 0, None); over[:, :, N-1] = 0
    print(tag, f"overflow_sum {over.sum():.0f}")
    for l in (1, 2, 3, 4):
        valid = cap[l] >= 0.01
        row = []
        for lo, hi, name in zip(bins[:-1], bins[1:], names):
            m = valid & (free[l] >= lo) & (free[l] < hi)
            row.append(f"{name}: slots {m.sum():7d} wires {w[l][m].sum():8d} ovfl {over[l][m].sum():9.0f}")
        print(f"  layer {l}: " + " | ".join(row))
report("initial (weak)", init_w, init_v)
for path in sys.argv[2:]:
    sol = snapio.read_solution(path)
    report(path.split("/weak/")[1], *evaluate.rebuild_demand(snap, sol))
