"""Route one ICCAD 2019 design with the Xplace measurement copy (GGR + GAMER).

Same flow as run_one in run_gamer_iccad2019.py, on work/xplace-meas instead of the
stock tree. The last line printed is `@@RESULT@@ {json}`; --summary-out gets the
same JSON.

pr_state_hash is Snapshot::stateHash of the demand after pattern routing as 16 hex
digits. It is null unless --snapshot-out or --summary-out is given, so that a run
without output options sets no sgr_* parameter and behaves like stock Xplace.
t_run_ggr includes the time spent writing the requested files.
"""
import argparse
import json
import os
import pathlib
import sys
import tempfile
import time

SGR = pathlib.Path(__file__).resolve().parents[2]
XPLACE_HOME = (SGR / "work" / "xplace-meas").resolve()
DATA_ROOT = SGR.parent / "datasets" / "iccad2019"
RESULT_MARK = "@@RESULT@@ "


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
    """Route args.design; `router_summary` is where the router reports, or None."""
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
    outputs = {"sgr_snapshot_out": args.snapshot_out, "sgr_solution_out": args.solution_out,
               "sgr_summary_out": router_summary}
    outputs = {key: str(path) for key, path in outputs.items() if path}
    if outputs:
        gr_params.update(outputs, sgr_design=design)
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

    router = json.loads(router_summary.read_text()) if router_summary else {}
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
        "pr_state_hash": router.get("pr_state_hash"),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m sgr.xplace_worker",
                                     description=__doc__.split("\n")[0])
    # absolute, because the run changes directory
    path = lambda text: pathlib.Path(text).absolute()  # noqa: E731
    parser.add_argument("--design", required=True)
    parser.add_argument("--init", choices=["z"], default="z", help="pattern routing mode")
    parser.add_argument("--rrr-iters", type=int, default=1, help="maze iterations; 0 = pattern only")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--snapshot-out", type=path, help="state after pattern routing")
    parser.add_argument("--solution-out", type=path, help="final routes")
    parser.add_argument("--summary-out", type=path, help="copy of the result JSON")
    args = parser.parse_args(argv)

    os.chdir(XPLACE_HOME)
    with tempfile.TemporaryDirectory(prefix="sgr_worker_") as tmp:
        wants_hash = args.snapshot_out or args.summary_out
        result = run(args, pathlib.Path(tmp) / "router.json" if wants_hash else None)
    text = json.dumps(result)
    if args.summary_out:
        args.summary_out.write_text(text + "\n", encoding="utf-8")
    sys.stdout.flush()
    print(RESULT_MARK + text, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
