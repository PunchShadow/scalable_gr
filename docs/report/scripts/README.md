# Analysis scripts behind the report texts

Numbers in `docs/report/text/` that no generated table prints. Development designs only
(`ispd18_test5`, `ispd19_test9`, `ispd19_test9_metal5`), plus the smoke design `ispd19_test3`, which is
not one of the twelve. Do not point them at a hold-out design. They only read, on the CPU, and need the
files of tag `final` under `work/`. Run from the repository root:

```
source env.sh; export CUDA_VISIBLE_DEVICES= PYTHONPATH=tools
S=docs/report/scripts
W=work/snap/ispd19_test9_metal5.weak.snap
R=work/runs/final/ispd19_test9_metal5/weak

$SGR_PY $S/text_numbers.py
$SGR_PY $S/metal5_overflow_by_capacity.py $W $R/gamer/timed_1/solution.sol $R/ss/timed_1/solution.sol $R/full/timed_1/solution.sol
$SGR_PY $S/metal5_overflow_forced.py $W $R/ss/timed_1/solution.sol
$SGR_PY $S/depth.py
$SGR_PY $S/ncu_values.py ispd18_test5 ispd19_test9 ispd19_test9_metal5
$SGR_PY $S/replay_vs_matrix.py
```

| Script | Reads | Produces |
|---|---|---|
| `text_numbers.py` | `comparison.csv`, `metrics.json` of `timed_1` and `trace_1`; `work/runs/nsys_def/` | summary: limit of the speed-up, low-α share of R&R. Chapter 2: stage times of `full` − `ss`, rip-up share, nets per step under `weak` and `z`. Chapter 4: F(10%) × sweep share, overestimate of the product against `nsys` (10, 6, 15%) |
| `metal5_overflow_by_capacity.py` | the snapshot and the solutions named | Chapter 2: 94% of the overflow of `ss` is on vertical edges with no free capacity (`free<0.01` of layers 2 and 4: (138,394 + 133,146) / 287,995) |
| `metal5_overflow_forced.py` | the same, one solution | Chapter 2: the fixed usage fills those edges; 85% of the segments that cross them have no free column in their box (a random sample, fixed seed) |
| `depth.py` | `timed_1/nets.csv` | Chapter 2: deepest overlap of the boxes (510, 1,257, 1,080; 598, 1,349, 1,210 with padding 2), batches / overlap 1.01–1.03 |
| `ncu_values.py` | `work/runs/final/ncu/` | Chapter 4: L2 hit rate and DRAM bandwidth. The JSON at the end of its output is `docs/report/data/ncu.json` |
| `replay_vs_matrix.py` | `work/runs/final/replay/`, `full/timed_1` of the same designs, `work/runs/smoke/ispd19_test3/` | Chapter 3, items 1 and 5: the replayed solutions differ from the measured ones only in the label `variant` |
