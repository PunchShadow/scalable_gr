"""Is the solution of the run that dumped a batch for replay the solution of the measured run?

Prints the keys of the two solution files that differ: only 'variant', a label, is expected.
"""
import numpy as np

from sgr import snapio

F = "work/runs/final"
PAIRS = {d: (f"{F}/replay/{d}/solution.sol", f"{F}/{d}/weak/full/timed_1/solution.sol")
         for d in ("ispd18_test5", "ispd19_test9", "ispd19_test9_metal5")}
PAIRS["ispd19_test3"] = (f"{F}/replay/ispd19_test3/solution.sol",
                         "work/runs/smoke/ispd19_test3/z/full/timed_1/solution.sol")
for design, paths in PAIRS.items():
    a, b = map(snapio.read_solution, paths)
    assert a.keys() == b.keys()
    print(design, "differing keys:", [k for k in a if not np.array_equal(a[k], b[k])],
          "| wire segments", len(a["wireSeg"]) // 2, "vias", len(a["viaCell"]))
