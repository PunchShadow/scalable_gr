"""Route one ICCAD 2019 design with the Xplace measurement copy (GGR + GAMER).

Same flow as run_one in run_gamer_iccad2019.py, on work/xplace-meas instead of the
stock tree. The last line printed is `@@RESULT@@ {json}`; --summary-out gets the
same JSON.

Reported by the router:
  pr_state_hash          Snapshot::stateHash of the demand after pattern routing, 16 hex digits
  pr_routed_nets         nets handled by pattern routing
  pr_ovfl_nets           overflow nets after pattern routing
  route_buf_overflow     nets whose route was longer than --route-len-per-pin ints per pin in
                         any iteration; with a limit >= 130 the result is then not trustworthy
  max_route_len_per_pin  smallest --route-len-per-pin that reports no overflow
They are null with --no-sgr-params, which sets no sgr_* parameter at all, as stock Xplace.
t_run_ggr includes hashing the state and writing the requested files.
"""
import argparse
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time

SGR = pathlib.Path(__file__).resolve().parents[2]
XPLACE_HOME = (SGR / "work" / "xplace-meas").resolve()
DATA_ROOT = SGR.parent / "datasets" / "iccad2019"
FROZEN = pathlib.Path(__file__).resolve().with_name("frozen.json")
RESULT_MARK = "@@RESULT@@ "
WARNING_MARK = "SGR WARNING: "
INIT_MODES = ("z", "blind", "nearl", "nearl_blind")
ROUTER_KEYS = ("pr_state_hash", "pr_routed_nets", "pr_ovfl_nets", "route_buf_overflow",
               "max_route_len_per_pin")


def resolve_init(init, frozen=None):
    """The pattern routing mode; "weak" stands for the weak_mode chosen in frozen.json."""
    if init != "weak":
        return init
    frozen = frozen or FROZEN
    mode = json.loads(frozen.read_text(encoding="utf-8"))["weak_mode"]
    if mode is None:
        raise ValueError(f"--init weak: weak_mode in {frozen} is not set; run sgr.weak_gate first")
    return mode


def launch(design, init="z", rrr_iters=1, gpu=0, timeout=3600, **options):
    """Run this worker in a subprocess and return its result; its warnings go to stderr.

    Options are the command line ones: route_len_per_pin=200 -> --route-len-per-pin 200,
    no_sgr_params=True -> --no-sgr-params; None leaves an option out.
    """
    cmd = [sys.executable, "-m", "sgr.xplace_worker"]
    for key, value in dict(design=design, init=init, rrr_iters=rrr_iters, gpu=gpu, **options).items():
        if value is not None:
            cmd += ["--" + key.replace("_", "-")] + ([] if value is True else [str(value)])
    env = dict(os.environ, PYTHONPATH=str(SGR / "tools"))
    proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors="replace", timeout=timeout)
    lines = proc.stdout.splitlines()
    for line in lines:
        if line.startswith(WARNING_MARK):
            print(line, file=sys.stderr)
    results = [line for line in lines if line.startswith(RESULT_MARK)]
    if proc.returncode != 0 or not results:
        tail = "\n".join(lines[-40:])
        raise RuntimeError(f"{' '.join(cmd)}\nexit code {proc.returncode}, "
                           f"{len(results)} result lines; log tail:\n{tail}")
    return json.loads(results[-1][len(RESULT_MARK):])


def check_imports():
    """Fail if any Xplace code in this process comes from outside the copy."""
    files = [getattr(m, "__file__", None) for name, m in list(sys.modules.items())
             if name.split(".")[0] in ("cpp_to_py", "src", "utils")]
    with open("/proc/self/maps", encoding="utf-8") as f:  # also the libraries they link to
        files += [line.split(None, 5)[5].strip() for line in f
                  if "/cpybin/" in line or "libxplace_common" in line or "libflute" in line]
    files = {pathlib.Path(f).resolve() for f in files if f}
    outside = sorted(str(f) for f in files if XPLACE_HOME not in f.parents)
    # explicit raises rather than assert, which python -O would drop
    if outside:
        raise RuntimeError(f"Xplace files loaded from outside {XPLACE_HOME}: {outside}")
    if not any(f.name.startswith("gpugr.") and f.parent.name == "cpybin" for f in files):
        raise RuntimeError(f"gpugr was not loaded from {XPLACE_HOME}")


def run(args, router_summary):
    """Route args.design; `router_summary` is where the router reports."""
    sys.path.insert(0, str(XPLACE_HOME))
    import torch
    from utils import IOParser
    from cpp_to_py import gpugr
    from src import Flute
    from src.core.route_force import calc_gr_wl_via, estimate_num_shorts
    check_imports()

    design = args.design
    params = {
        "benchmark": "iccad2019",
        "lef": str(DATA_ROOT / design / f"{design}.input.lef"),
        "def": str(DATA_ROOT / design / f"{design}.input.def"),
        "design_name": design,
    }
    Flute.register(
        args.threads,
        POWVFILE=str(XPLACE_HOME / "thirdparty/flute/POWV9.dat"),
        POSTFILE=str(XPLACE_HOME / "thirdparty/flute/POST9.dat"),
    )
    device = f"cuda:{args.gpu}"
    torch.zeros(1, device=device)  # create the CUDA context before timing
    torch.cuda.synchronize(device)

    t0 = time.time()
    rawdb, gpdb = IOParser().read(
        params, verbose_log=False, lite_mode=True, random_place=False, num_threads=args.threads
    )
    t_parse = time.time() - t0

    gr_params = {
        "device_id": args.gpu,
        "route_xSize": 0,  # 0 -> use the GCELLGRID defined in the DEF
        "route_ySize": 0,
        "rrrIters": args.rrr_iters,
    }
    if args.guide_out:
        gr_params["route_guide"] = str(args.guide_out)
    if not args.no_sgr_params:
        gr_params.update(sgr_design=design, sgr_hash_state=True, sgr_init_mode=args.init,
                         sgr_route_len_per_pin=args.route_len_per_pin,
                         sgr_summary_out=str(router_summary))
        if args.snapshot_out:
            gr_params["sgr_snapshot_out"] = str(args.snapshot_out)
        if args.solution_out:
            gr_params["sgr_solution_out"] = str(args.solution_out)
    gpugr.load_gr_params(gr_params)

    t0 = time.time()
    grdb = gpugr.create_grdatabase(rawdb, gpdb)
    t_grdb = time.time() - t0

    t0 = time.time()
    routeforce = gpugr.create_routeforce(grdb)
    routeforce.run_ggr()
    torch.cuda.synchronize(device)
    t_run_ggr = time.time() - t0

    # metrics as defined in Xplace's src/core/route_force.py
    _, wire_dmd_map, via_dmd_map = routeforce.dmd_map()
    cap_map = routeforce.cap_map()
    gr_wl, gr_vias = calc_gr_wl_via(grdb, routeforce)
    est_shorts = estimate_num_shorts(routeforce, gpdb, cap_map, wire_dmd_map, via_dmd_map)

    router = {} if args.no_sgr_params else json.loads(router_summary.read_text())
    return {
        "design": design,
        "layers": int(cap_map.shape[0]),
        "grid_x": int(cap_map.shape[1]),
        "grid_y": int(cap_map.shape[2]),
        "ovfl_nets": int(routeforce.num_ovfl_nets()),
        "gr_wl": float(gr_wl),
        "gr_vias": int(gr_vias),
        "est_shorts": float(est_shorts),
        "t_parse": t_parse,
        "t_grdb": t_grdb,
        "t_run_ggr": t_run_ggr,
        **{key: router.get(key) for key in ROUTER_KEYS},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m sgr.xplace_worker",
                                     description=__doc__.split("\n")[0])
    # absolute, because the run changes directory
    path = lambda text: pathlib.Path(text).absolute()  # noqa: E731
    parser.add_argument("--design", required=True)
    parser.add_argument("--init", choices=[*INIT_MODES, "weak"], default="z",
                        help="pattern routing mode; weak = weak_mode of frozen.json")
    parser.add_argument("--rrr-iters", type=int, default=1, help="maze iterations; 0 = pattern only")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--snapshot-out", type=path, help="state after pattern routing")
    parser.add_argument("--solution-out", type=path, help="final routes")
    parser.add_argument("--summary-out", type=path, help="copy of the result JSON")
    parser.add_argument("--guide-out", type=path, help="GGR's route guide file")
    parser.add_argument("--route-len-per-pin", type=int, default=130,
                        help="route length limit in ints per pin; the buffer is never below 130")
    parser.add_argument("--no-sgr-params", action="store_true",
                        help="set no sgr_* parameter, to compare with stock Xplace")
    args = parser.parse_args(argv)
    if args.no_sgr_params and (args.init != "z" or args.route_len_per_pin != 130
                               or args.snapshot_out or args.solution_out):
        parser.error("--no-sgr-params excludes --init, --route-len-per-pin, "
                     "--snapshot-out and --solution-out")
    try:
        args.init = resolve_init(args.init)
    except ValueError as error:
        parser.error(str(error))

    os.chdir(XPLACE_HOME)
    with tempfile.TemporaryDirectory(prefix="sgr_worker_") as tmp:
        result = run(args, pathlib.Path(tmp) / "router.json")
    text = json.dumps(result)
    if args.summary_out:
        args.summary_out.write_text(text + "\n", encoding="utf-8")
    sys.stdout.flush()
    if result["route_buf_overflow"]:
        print(f"{WARNING_MARK}route buffer overflow: {result['route_buf_overflow']} nets of "
              f"{args.design} exceed {args.route_len_per_pin} ints per pin; "
              f"{result['max_route_len_per_pin']} are needed")
    print(RESULT_MARK + text, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
