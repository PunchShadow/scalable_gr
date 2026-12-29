"""Are the wires that scalable-gr leaves on blocked vertical edges forced by the net's box? (dev design only)"""
# copied from the whole-branch review; run on tag final, development design only
import sys
import numpy as np
from sgr import snapio

snap = snapio.read_snapshot(sys.argv[1])
sol = snapio.read_solution(sys.argv[2])
L, N, X, Y, m1 = snap["L"], snap["N"], snap["X"], snap["Y"], snap["m1dir"]
cap = snap["capacity"].reshape(L, N, N)
fixed = snap["fixedUsage"].reshape(L, N, N)
flen = snap["fixedLength"].reshape(L, N, N)
wdist = snap["wireDist"].reshape(L, N, N)
blocked = (cap - fixed) < 1.0            # no room for one more track (includes cap < 0.01)
zero = cap < 0.01
vlayers = [l for l in range(1, L) if ((l & 1) ^ m1) == 1]
print("vertical wire layers", vlayers)
for l in vlayers:
    b = blocked[l][:X, :Y - 1]; z = zero[l][:X, :Y - 1]
    soft = b & ~z
    print(f" layer {l}: blocked share {b.mean():.3f} (zero-capacity {z.mean():.3f}, capacity>0 but full {soft.mean():.3f});"
          f" fixedLength/wireDist on full edges: median {np.median((flen[l][:X,:Y-1]/np.maximum(wdist[l][:X,:Y-1],1e-9))[soft]):.3f}"
          f" mean capacity there {cap[l][:X,:Y-1][soft].mean():.2f}, mean fixed {fixed[l][:X,:Y-1][soft].mean():.2f}")
# cumulative blocked counts along y, per vertical layer
cum = {l: np.concatenate([np.zeros((N, 1), np.int32), np.cumsum(blocked[l], axis=1, dtype=np.int32)], axis=1) for l in vlayers}
seg = sol["wireSeg"].reshape(-1, 2).astype(np.int64)
net_of = np.repeat(np.arange(len(sol["netWireOff"]) - 1), np.diff(sol["netWireOff"]))
box = snap["netBox"].reshape(-1, 4)
layer = seg[:, 0] // (N * N)
rng = np.random.default_rng(1)
tot = dict(segments=0, edges=0, forced=0, forced_edges=0, alt=0, alt_edges=0)
for l in vlayers:
    idx = np.flatnonzero(layer == l)
    x = (seg[idx, 0] // N) % N; y0 = seg[idx, 0] % N; y1 = y0 + seg[idx, 1]     # edges y0..y1-1
    crossed = cum[l][x, y1] - cum[l][x, y0]
    hit = np.flatnonzero(crossed > 0)
    print(f" layer {l}: {len(idx)} segments, {len(hit)} cross blocked edges, {int(crossed.sum())} blocked edges crossed")
    pick = hit if len(hit) <= 40000 else rng.choice(hit, 40000, replace=False)
    for i in pick:
        s = idx[i]; n = net_of[s]; lx, ly, ux, uy = box[n]
        col = blocked[l][x[i], y0[i]:y1[i]]
        ys = np.flatnonzero(col); ylo, yhi = y0[i] + ys[0], y0[i] + ys[-1] + 1
        free_somewhere = any(((cum[k][lx:ux + 1, yhi] - cum[k][lx:ux + 1, ylo]) == 0).any() for k in vlayers)
        tot["segments"] += 1; tot["edges"] += len(ys)
        key = "alt" if free_somewhere else "forced"
        tot[key] += 1; tot[key + "_edges"] += len(ys)
print(tot)
print(f"sampled crossing segments whose box has NO column free of blocked edges over the same rows on any vertical layer: "
      f"{tot['forced'] / max(1, tot['segments']):.3f} of segments, {tot['forced_edges'] / max(1, tot['edges']):.3f} of blocked edges")
