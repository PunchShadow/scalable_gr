"""Run a matrix of design x initial solution x router x mode x repetition, one by one.

python -m sgr.run_matrix --designs smoke|dev|holdout|full|NAME,... --init weak|z
    --routers LIST --modes timed,trace --repeats 5 --gpu G --tag TAG
    [--timeout 7200] [--dry-run] [--snapshots-only] [--force]

Every run is a subprocess with its own directory
work/runs/TAG/<design>/<init>/<router>/<mode>_<rep>/ holding cmd.txt, log.txt, status.json,
summary.json, solution.sol, eval.json and, in trace mode, the three CSV files. --repeats
applies to timed runs; a trace run is made once. The snapshot work/snap/<design>.<init>.snap
is made when it is missing, older than the measurement patch, or of another init mode than
--init now means.

status.json has status, returncode, wall_s (of the router process, without the evaluator),
gpu_idle_checked and solution_sha256. status is one of
  ok                   a directory with this status is skipped unless --force is given
  fail, timeout        the router or the evaluator failed, or took too long
  gpu_busy             a timed run was due while another process computed on the GPU
  disk_low             less than 20 GB were free for a trace run
  pr_state_mismatch    GAMER did not start from the state of the snapshot
  route_buf_overflow   GAMER's routes do not fit even the largest allowed limit
A run that is not ok does not stop the others; the exit code is then 1. A status.json that
cannot be read counts as not ok. An earlier result is deleted only when the new run is about
to start: the directory stays as it is when the run ends gpu_busy or disk_low before that,
and an ok one also when its snapshot fails. A snapshot that failed is not tried again for the
other runs of the design.

The sweep rounds, the ANBE parameters and GAMER's route length limit come from frozen.json;
only the variants named for their rounds (_r4, _r5, _conv) have others.
A route buffer overflow, in a snapshot run or a GAMER run, repeats the run with twice the
limit, up to 1040. The limit is a capacity of GAMER, not a tuned setting, so this also holds
after the freeze. The new value is written as soon as it is doubled: to frozen.json while
frozen_commit is null, afterwards for the design only, to
work/runs/TAG/route_len_per_pin.json, where later runs of the design under the tag pick it
up. status.json of a GAMER run has route_len_per_pin, the limit of its last attempt.
"""
import argparse
import collections
import functools
import hashlib
import json
import os
import pathlib
import shlex
import shutil
import subprocess
import sys
import time
import traceback
from typing import NamedTuple

from sgr import snapio
from sgr.xplace_worker import DATA_ROOT, FROZEN, SGR, resolve_init

RUNS = SGR / "work" / "runs"
SNAPS = SGR / "work" / "snap"
CHECK_BIN = SGR / "build" / "scalable-gr"
PATCH = SGR / "xplace_patch" / "0001-sgr-measurement.patch"

DEV = ["ispd18_test5", "ispd19_test9", "ispd19_test9_metal5"]
HOLDOUT = ["ispd18_test8", "ispd18_test10", "ispd19_test7", "ispd19_test8", "ispd18_test5_metal5",
           "ispd18_test8_metal5", "ispd18_test10_metal5", "ispd19_test7_metal5",
           "ispd19_test8_metal5"]
SETS = {"smoke": ["ispd18_test1", "ispd19_test3"], "dev": DEV, "holdout": HOLDOUT,
        "full": DEV + HOLDOUT}


def _sgr(ripup, boundary, *extra):
    return ["--ripup", ripup, "--boundary", boundary, *extra]


# the options of `scalable-gr route`; None for GAMER, which the worker runs
ROUTERS = {
    "gamer": None,
    "ss": _sgr("net", "pad=0"),
    "ss_sr": _sgr("edge", "pad=0"),
    "ss_anbe": _sgr("net", "anbe"),
    "full": _sgr("edge", "anbe"),
    "ss_pad1": _sgr("net", "pad=1"),
    "ss_pad2": _sgr("net", "pad=2"),
    # development only, to report how much the order of the batches matters
    "ss_fwd": _sgr("net", "pad=0", "--batch-order", "forward"),
    "full_fwd": _sgr("edge", "anbe", "--batch-order", "forward"),
    "ss_cap100": _sgr("net", "pad=0", "--batch-cap", "100"),
    "full_cap100": _sgr("edge", "anbe", "--batch-cap", "100"),
    # From ss to ss_sr one difference at a time: without the nets that have overflow in vias
    # only (ss_wire), then the removal by edge instead of by net (ss_edge), then the selection
    # (ss_sr). ss_edge_any is ss with the removal by edge alone.
    "ss_wire": _sgr("net", "pad=0", "--eligible", "wire"),
    "ss_edge": _sgr("edge-all", "pad=0"),
    "ss_edge_any": _sgr("edge-all", "pad=0", "--eligible", "any"),
    "ss_edge_anbe": _sgr("edge-all", "anbe"),
    # the selection by the highest score of the moment instead of the queue
    "ss_sr_exact": _sgr("edge", "pad=0", "--sr-order", "exact"),
    "full_exact": _sgr("edge", "anbe", "--sr-order", "exact"),
    # other numbers of sweep rounds than the frozen one, and as many as change something
    "ss_r4": _sgr("net", "pad=0", "--rounds", "4"),
    "ss_r5": _sgr("net", "pad=0", "--rounds", "5"),
    "ss_conv": _sgr("net", "pad=0", "--rounds", "converge"),
    "full_r4": _sgr("edge", "anbe", "--rounds", "4"),
    "full_r5": _sgr("edge", "anbe", "--rounds", "5"),
    "full_conv": _sgr("edge", "anbe", "--rounds", "converge"),
}
MODES = ("timed", "trace")
MAX_ROUTE_LEN_PER_PIN = 1040
MIN_TRACE_FREE_BYTES = 20 * 2**30
OUTPUTS = ("cmd.txt", "log.txt", "status.json", "summary.json", "solution.sol", "eval.json",
           "steps.csv", "batches.csv", "nets.csv", "anbe.kv", "status.json.partial")
CANNOT_START = ("gpu_busy", "disk_low")


class Combo(NamedTuple):
    design: str
    init: str
    router: str
    mode: str
    rep: int

    def directory(self, tag):
        return RUNS / tag / self.design / self.init / self.router / f"{self.mode}_{self.rep}"


class RunFailed(Exception):
    """A step of one run failed; `status` goes into its status.json."""

    def __init__(self, message, status="fail", returncode=None):
        super().__init__(message)
        self.status, self.returncode = status, returncode


def load_frozen():
    return json.loads(FROZEN.read_text(encoding="utf-8"))


def _python(module, *args):
    return [sys.executable, "-m", module, *map(str, args)]


def router_command(combo, out, snapshot, gpu, frozen, run_id):
    """The command of one run; writes out/anbe.kv when frozen.json has ANBE parameters."""
    trace = combo.mode == "trace"
    if ROUTERS[combo.router] is None:
        return _python("sgr.xplace_worker", "--design", combo.design, "--init", combo.init,
                       "--rrr-iters", 1, "--gpu", gpu,
                       "--route-len-per-pin", frozen["route_len_per_pin"],
                       "--solution-out", out / "solution.sol", "--summary-out", out / "summary.json",
                       *(["--trace-dir", out, "--run-id", run_id] if trace else []))
    options = ROUTERS[combo.router]
    rounds = [] if "--rounds" in options else ["--rounds", str(frozen["rounds"])]
    command = [str(CHECK_BIN), "route", "--snapshot", str(snapshot), "--out", str(out),
               *options, *rounds, "--mode", combo.mode,
               "--gpu", str(gpu), "--variant", combo.router, "--run-id", run_id]
    if frozen["anbe"] and "anbe" in ROUTERS[combo.router]:
        path = out / "anbe.kv"
        path.write_text("".join(
            f"{key}={','.join(map(str, value)) if isinstance(value, list) else value}\n"
            for key, value in frozen["anbe"].items()), encoding="utf-8")
        command += ["--anbe-params", str(path)]
    return command


def eval_command(snapshot, out):
    return _python("sgr.evaluate", "--snapshot", snapshot, "--solution", out / "solution.sol",
                   "--out", out / "eval.json", "--check-bin", CHECK_BIN)


def snapshot_command(design, init, gpu, out, summary, route_len_per_pin):
    return _python("sgr.xplace_worker", "--design", design, "--init", init, "--rrr-iters", 0,
                   "--gpu", gpu, "--route-len-per-pin", route_len_per_pin,
                   "--snapshot-out", out, "--summary-out", summary)


def execute(command, log, timeout):
    """The exit code of `command`, whose output goes to `log`; raises RunFailed on a timeout."""
    # PCI order makes the router's device numbers those of nvidia-smi
    env = dict(os.environ, PYTHONPATH=str(SGR / "tools"), CUDA_DEVICE_ORDER="PCI_BUS_ID")
    env.pop("CUDA_VISIBLE_DEVICES", None)
    with open(log, "a", encoding="utf-8") as f:
        try:
            return subprocess.run(command, env=env, stdout=f, stderr=subprocess.STDOUT,
                                  timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            raise RunFailed(f"timed out after {timeout} s", "timeout") from None


@functools.lru_cache(maxsize=None)
def _snapshot_meta(path, mtime_ns):
    """(init mode, stateHash as the worker prints it) of the snapshot at `path`."""
    snap = snapio.read_snapshot(path)
    return snap["init"], f"{snapio.state_hash(snap):016x}"


def snapshot_meta(path):
    return _snapshot_meta(path, path.stat().st_mtime_ns)


def _design_limits(tag):
    """(path, {design: route_len_per_pin}) kept for `tag` once frozen.json is frozen."""
    path = RUNS / tag / "route_len_per_pin.json"
    return path, json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def with_route_buffer(design, tag, run):
    """Call run(route_len_per_pin) with a doubled limit until it no longer says "overflow"."""
    frozen = load_frozen()
    length = max(frozen["route_len_per_pin"], _design_limits(tag)[1].get(design, 0))
    while run(length):
        if length >= MAX_ROUTE_LEN_PER_PIN:
            raise RunFailed(f"route buffer overflow at {length} ints per pin", "route_buf_overflow")
        print(f"route buffer overflow of {design} at {length} ints per pin", flush=True)
        length = min(2 * length, MAX_ROUTE_LEN_PER_PIN)
        # write at once, so that a retry that fails does not lose the value
        frozen = load_frozen()
        if frozen.get("frozen_commit"):
            path, limits = _design_limits(tag)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({**limits, design: length}, indent=2) + "\n",
                            encoding="utf-8")
        else:
            frozen["route_len_per_pin"] = length
            FROZEN.write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")


def ensure_snapshot(design, init, gpu, timeout, frozen, tag):
    """work/snap/<design>.<init>.snap, made by a pattern routing run when missing or stale."""
    path = SNAPS / f"{design}.{init}.snap"
    mode = frozen["weak_mode"] if init == "weak" else init
    if (not path.exists() or path.stat().st_mtime < PATCH.stat().st_mtime
            or snapshot_meta(path)[0] != mode):
        SNAPS.mkdir(parents=True, exist_ok=True)
        partial, summary = path.with_suffix(".partial"), path.with_suffix(".json")
        log = path.with_suffix(".log")
        log.unlink(missing_ok=True)

        def route(length):
            print(f"SNAPSHOT {path}", flush=True)
            code = execute(snapshot_command(design, init, gpu, partial, summary, length),
                           log, timeout)
            if code != 0:
                raise RunFailed(f"snapshot run failed, see {log}", returncode=code)
            return json.loads(summary.read_text(encoding="utf-8"))["route_buf_overflow"]

        with_route_buffer(design, tag, route)
        # rename only a complete file, so an interrupted run leaves nothing to reuse
        partial.replace(path)
    found = snapshot_meta(path)[0]
    if found != mode:
        raise RunFailed(f"{path} was made with init {found}, --init {init} means {mode}")
    return path


def gpu_compute_pids(gpu):
    """Processes computing on GPU `gpu`."""
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader",
                          "-i", str(gpu)], check=True, stdout=subprocess.PIPE, text=True).stdout
    return [int(line) for line in out.split()]


def _descends_from(pid, ancestor):
    while pid > 1:
        if pid == ancestor:
            return True
        try:
            stat = pathlib.Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
        except OSError:
            return False
        pid = int(stat.rsplit(")", 1)[1].split()[1])  # the parent; the name may hold spaces
    return False


def foreign_pids(gpu):
    """gpu_compute_pids without this process and its children."""
    return [pid for pid in gpu_compute_pids(gpu) if not _descends_from(pid, os.getpid())]


def read_status(directory):
    """The status.json of a run directory; {} if there is none or it cannot be read."""
    try:
        record = json.loads((directory / "status.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return record if isinstance(record, dict) and "status" in record else {}


def _write_status(directory, record):
    """Write status.json through a rename, so that a kill leaves no half of it."""
    partial = directory / "status.json.partial"
    partial.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    os.replace(partial, directory / "status.json")


def free_bytes(path):
    return shutil.disk_usage(path).free


def _clean(out):
    for name in OUTPUTS:
        (out / name).unlink(missing_ok=True)


def _attempt(combo, args, frozen, snapshot, record):
    """One router process and its evaluation; returns the router's summary."""
    out = combo.directory(args.tag)
    if combo.mode == "timed":
        record["gpu_idle_checked"] = True
        busy = foreign_pids(args.gpu)
        if busy:
            raise RunFailed(f"GPU {args.gpu} is used by processes {busy}", "gpu_busy")
    elif free_bytes(out) < MIN_TRACE_FREE_BYTES:
        raise RunFailed(f"less than {MIN_TRACE_FREE_BYTES >> 30} GB free under {out}", "disk_low")
    if record["wall_s"] is None:  # the first attempt; from here on the run starts
        _clean(out)
    run_id = f"{args.tag}.{combo.design}.{combo.init}.{combo.router}.{combo.mode}_{combo.rep}"
    command = router_command(combo, out, snapshot, args.gpu, frozen, run_id)
    evaluation = eval_command(snapshot, out)
    with open(out / "cmd.txt", "a", encoding="utf-8") as f:
        f.write(shlex.join(command) + "\n" + shlex.join(evaluation) + "\n")

    if ROUTERS[combo.router] is None:
        record["route_len_per_pin"] = frozen["route_len_per_pin"]
    start = time.monotonic()
    try:
        record["returncode"] = execute(command, out / "log.txt", args.timeout)
    finally:
        record["wall_s"] = time.monotonic() - start
    if record["returncode"] != 0:
        raise RunFailed(f"the router exited with {record['returncode']}",
                        returncode=record["returncode"])
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    if ROUTERS[combo.router] is None:
        expected = snapshot_meta(snapshot)[1]
        if summary["pr_state_hash"] != expected:
            raise RunFailed(f"pr_state_hash {summary['pr_state_hash']}, the snapshot has {expected}",
                            "pr_state_mismatch", 0)
        if summary["route_buf_overflow"]:
            return summary  # not worth evaluating; the caller decides what to do
    code = execute(evaluation, out / "log.txt", args.timeout)
    if code != 0:
        raise RunFailed(f"the evaluator exited with {code}", returncode=code)
    record["solution_sha256"] = hashlib.sha256((out / "solution.sol").read_bytes()).hexdigest()
    return summary


def _run(combo, args, record, broken):
    """Make one run, repeating a GAMER run whose routes overflow the route buffer."""
    if combo.design in broken:
        raise broken[combo.design]
    frozen = load_frozen()
    try:
        snapshot = ensure_snapshot(combo.design, combo.init, args.gpu, args.timeout, frozen,
                                   args.tag)
    except Exception as error:
        broken[combo.design] = error
        raise
    if ROUTERS[combo.router] is not None:
        _attempt(combo, args, frozen, snapshot, record)
        return

    def route(length):
        summary = _attempt(combo, args, {**frozen, "route_len_per_pin": length}, snapshot, record)
        return summary["route_buf_overflow"]

    with_route_buffer(combo.design, args.tag, route)


def run_one(combo, args, broken):
    """Run `combo` unless it is done already; returns its status.

    `broken` maps the designs whose snapshot failed in this invocation to the error.
    """
    out = combo.directory(args.tag)
    if not args.force and read_status(out).get("status") == "ok":
        print(f"SKIP {out}: already ok", flush=True)
        return "ok"
    out.mkdir(parents=True, exist_ok=True)
    record = {"status": "ok", "returncode": None, "wall_s": None, "gpu_idle_checked": False,
              "solution_sha256": None}
    try:
        _run(combo, args, record, broken)
    except Exception as error:  # whatever goes wrong, the other runs go on
        expected = isinstance(error, RunFailed)
        record["status"] = error.status if expected else "fail"
        if expected and error.returncode is not None:
            record["returncode"] = error.returncode
        print(f"run_matrix: {out}: {error}", file=sys.stderr, flush=True)
        # _clean removes status.json, so one that is still there is of an earlier run
        cannot_start = record["status"] in CANNOT_START
        if ((out / "status.json").is_file()
                and (cannot_start or read_status(out).get("status") == "ok")):
            print(f"DONE {out}: {record['status']}, the earlier result is kept", flush=True)
            return record["status"]
        if record["wall_s"] is None and not cannot_start:
            _clean(out)
        with open(out / "log.txt", "a", encoding="utf-8") as f:
            f.write(f"run_matrix: {error}\n" if expected else traceback.format_exc())
    _write_status(out, record)
    took = "" if record["wall_s"] is None else f" {record['wall_s']:.1f} s"
    print(f"DONE {out}: {record['status']}{took}", flush=True)
    return record["status"]


def _names(parser, option, text, known):
    names = text.split(",")
    unknown = [name for name in names if not known(name)]
    if unknown:
        parser.error(f"{option}: unknown {', '.join(map(repr, unknown))}")
    return list(dict.fromkeys(names))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m sgr.run_matrix",
                                     description=__doc__.split("\n")[0])
    parser.add_argument("--designs", required=True, help=f"{'|'.join(SETS)} or NAME,...")
    parser.add_argument("--init", required=True, choices=["weak", "z"])
    parser.add_argument("--routers", required=True, help=",".join(ROUTERS))
    parser.add_argument("--modes", default="timed", help=",".join(MODES))
    parser.add_argument("--repeats", type=int, default=5, help="of each timed run")
    parser.add_argument("--gpu", type=int, default=1)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--timeout", type=float, default=7200, help="seconds, per process")
    parser.add_argument("--dry-run", action="store_true", help="only list the runs")
    parser.add_argument("--snapshots-only", action="store_true",
                        help="make the missing snapshots and stop")
    parser.add_argument("--force", action="store_true", help="run again what is already ok")
    args = parser.parse_args(argv)

    in_a_set = set().union(*SETS.values())
    designs = SETS.get(args.designs) or _names(
        parser, "--designs", args.designs,
        lambda name: name in in_a_set or (name != "" and (DATA_ROOT / name).is_dir()))
    routers = _names(parser, "--routers", args.routers, ROUTERS.__contains__)
    modes = _names(parser, "--modes", args.modes, MODES.__contains__)
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    try:
        resolve_init(args.init, FROZEN)
    except ValueError as error:
        parser.error(str(error))

    combos = [Combo(design, args.init, router, mode, rep)
              for design in designs for router in routers for mode in modes
              for rep in range(1, (args.repeats if mode == "timed" else 1) + 1)]
    if args.dry_run:
        frozen = load_frozen()
        for combo in combos:
            print(f"RUN {combo.design} {combo.init} {combo.router} {combo.mode}_{combo.rep}")
        print(f"{len(combos)} runs into {RUNS / args.tag}, rounds {frozen['rounds']}")
        return 0
    if args.snapshots_only:
        failed = 0
        for design in designs:
            try:
                ensure_snapshot(design, args.init, args.gpu, args.timeout, load_frozen(),
                                args.tag)
            except RunFailed as error:
                failed += 1
                print(f"run_matrix: {design}: {error}", file=sys.stderr)
        return 1 if failed else 0

    start = time.monotonic()
    broken = {}
    counts = collections.Counter(run_one(combo, args, broken) for combo in combos)
    print(f"{len(combos)} runs in {time.monotonic() - start:.0f} s; "
          + ", ".join(f"{status}: {n}" for status, n in sorted(counts.items())))
    return 0 if set(counts) <= {"ok"} else 1


if __name__ == "__main__":
    sys.exit(main())
