# scalable-gr

C++17/CUDA sweep-sharing maze router and the Python tools that measure it
against Xplace's GAMER. Design: `docs/superpowers/specs/`.

## Build and test

```bash
source env.sh
cmake -S . -B build -G Ninja
cmake --build build -j 28
ctest --test-dir build --output-on-failure
$SGR_PY -m pytest -q          # GPU tests are skipped by default
$SGR_PY -m pytest -q -m gpu   # GPU tests only
```

`work/` is an untracked symlink to the large-file area
(`/disk_249a/PunchShadow/gr/results/scalable-gr/`).

## Reproducing the experiment

All commands run from the root of this repository, in a shell that has done:

```bash
source env.sh; unset CUDA_VISIBLE_DEVICES
export PYTHONPATH=tools
```

### What is expected where

| Path | Content |
|---|---|
| `../Xplace` | the stock tree of <https://github.com/cuhk-eda/Xplace> (`git clone --recursive`), at commit `49cf66bc75ba9908f145bb6686f03cde692367cf`; it is only read |
| `../datasets/iccad2019` | the ICCAD 2019 benchmarks, `<design>/<design>.input.lef` and `.input.def`; see the data preparation in Xplace's README for the source |
| `$SGR_PY` | the Python of a conda environment that can build and run Xplace (PyTorch, Cairo) and has numpy, pandas, matplotlib and pytest |
| `work` | a symlink to a directory on a large disk (`ln -s /big/disk/scalable-gr work`); snapshots, runs and the Xplace copy go there. One GAMER trace of a large design takes about 10 GB |

These are specific to the machine of the experiment; change them for another one:

- `env.sh` has the absolute path of the interpreter (`SGR_PY`) and of `nvcc` 11.8.
- `xplace_patch/setup_xplace_meas.sh` has `/usr/local/cuda-11.8` and `make -j28`.
- The profiling command in step 3 below calls `/usr/local/cuda/bin/ncu`.
- The trace rows of both routers say `RTX4090` in the `device` column, whatever the GPU is
  (`src/app/router.cpp` and the Xplace patch).

### Build

Build the router as above, then the measurement copy of Xplace:

```bash
xplace_patch/setup_xplace_meas.sh
```

It copies the stock tree to `work/xplace-meas`, applies `xplace_patch/0001-sgr-measurement.patch`
(exports, counters, stage times and the trace; no change to the default routing) and builds the
copy. GAMER always runs from there. Running the script again resets the sources and builds
incrementally.

### Parameters and the hold-out rule

`tools/sgr/frozen.json` holds the parameters of the experiment: the mode behind `--init weak`,
the sweep rounds, the ANBE parameters and GAMER's route buffer. How they were chosen is in
`docs/report/tuning-log.md`. They were tuned on the three development designs only (`dev`:
`ispd18_test5`, `ispd19_test9`, `ispd19_test9_metal5`). The other nine designs are held out:
they are run only after the freeze, no parameter is changed because of them, and their traces are
stored but not analysed (`sgr.analyze` refuses them).

Use one tag per parameter set. `run_matrix` skips a run directory whose status is `ok`, and does
not notice that the parameters, the router or the patch have changed: after a change, take a new
tag or pass `--force`. For the same reason an interrupted matrix is continued by running the same
commands again.

### 1. The weak initial solution

`weak_gate` measures the candidate modes, writes `work/weak_gate.json`, which the report reads,
and stores the first mode that passes as `weak_mode`. It refuses to run while `frozen.json` has a
`frozen_commit`. To repeat the measurement, set `frozen_commit` to `null`, run it, and restore the
file before anything else runs:

```bash
$SGR_PY -m sgr.weak_gate --modes blind,nearl_blind --gpu 1
git checkout tools/sgr/frozen.json
```

### 2. The matrix

Timed runs go to GPU 1 and trace runs to GPU 0. A timed run needs an idle GPU: another process
would disturb its times, and also its peak memory, which is measured for the whole device. The
runner checks this once before each timed run and records `gpu_busy` instead of running; it does
not notice a process that starts later. The times of a trace run include the instrumentation and
are used for shares only. With both GPUs the matrix takes about 12–15 hours.

First the snapshots, which both parts need, then the timed runs:

```bash
R=gamer,ss,ss_sr,ss_anbe,full
M="$SGR_PY -m sgr.run_matrix"
$M --designs full --init weak --routers $R --gpu 1 --tag final --snapshots-only
$M --designs dev --init z --routers $R --gpu 1 --tag final --snapshots-only

$M --designs full --init weak --routers $R --modes timed --repeats 5 --gpu 1 --tag final
$M --designs dev --init weak --routers ss_pad1,ss_pad2 --modes timed --repeats 5 --gpu 1 --tag final
$M --designs dev --init z --routers $R --modes timed --repeats 5 --gpu 1 --tag final
```

The trace runs, in a second shell once the snapshots exist (set `R` and `M` there too):

```bash
$M --designs full --init weak --routers $R --modes trace --repeats 1 --gpu 0 --tag final
$M --designs dev --init weak --routers ss_pad1,ss_pad2 --modes trace --repeats 1 --gpu 0 --tag final
$M --designs dev --init z --routers $R --modes trace --repeats 1 --gpu 0 --tag final
```

Every command should end with a count of `ok` runs only. The runs are in
`work/runs/final/<design>/<init>/<router>/`, as `timed_1` to `timed_5` and `trace_1`.

### 3. Collect, check, analyse

`collect` writes the comparison table. It exits with 1 when runs of scalable-gr differ or when
the evaluator disagrees with Xplace's own numbers on a GAMER solution. `trace_check` checks the
form of every trace, hold-out designs included; it analyses nothing.

```bash
$SGR_PY -m sgr.collect --tag final --out work/runs/final/comparison.csv
for t in work/runs/final/*/*/*/trace_1; do
  $SGR_PY -m sgr.trace_check $t/steps.csv $t/batches.csv || echo "FAILED $t"
done
for d in ispd18_test5 ispd19_test9 ispd19_test9_metal5; do for i in weak z; do
  for r in gamer ss ss_sr ss_anbe full; do
    $SGR_PY -m sgr.analyze --run work/runs/final/$d/$i/$r/trace_1 --plots
    $SGR_PY -m sgr.analyze --run work/runs/final/$d/$i/$r/timed_1
  done
done; done
```

`analyze` needs about 16 GB of memory for a GAMER trace of a large design.

The replay of the largest batch of each development design, for acceptance item 5, and its `ncu`
profile, whose L2 hit rate and DRAM bandwidth are entered by hand in `docs/report/data/ncu.json`
(`--rounds` is the frozen value; the default of the program is 5):

```bash
for d in ispd18_test5 ispd19_test9 ispd19_test9_metal5; do
  out=work/runs/final/replay/$d; mkdir -p $out work/runs/final/ncu
  build/scalable-gr route --snapshot work/snap/$d.weak.snap --out $out --ripup edge \
    --boundary anbe --rounds 3 --dump-batch largest --gpu 1
  build/scalable-gr replay --dump $out/batch_*.dump --verify --gpu 1
  build/scalable-gr replay --dump $out/batch_*.dump --check-cpu --gpu 1
  /usr/local/cuda/bin/ncu --set full -o work/runs/final/ncu/$d \
    build/scalable-gr replay --dump $out/batch_*.dump --repeat 1 --gpu 1
done
```

### 4. The report

```bash
$SGR_PY -m sgr.report --tag final --out docs/report/2026-12-scalable-gr-report.md
```

The hand-written parts come from `docs/report/text/`, the verdicts on the acceptance items from
`docs/report/data/acceptance.json`. An input that does not exist is named in the report as
「缺：<path>」. That includes the runs of earlier tags that the sensitivity tables use, such as
`dev_order` (batch order, `rounds` = 5) and `tune_dev` (batch cap).
