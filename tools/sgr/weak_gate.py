"""Choose the weak initial solution mode for the whole experiment.

Runs pattern routing only (--rrr-iters 0) on the three development designs for each
mode in the order given, plus stock `z` for reference. The first mode whose share of
overflow nets, pr_ovfl_nets / pr_routed_nets, is at least 0.20 on every design becomes
weak_mode in frozen.json. All measurements go to work/weak_gate.json. The gate fails when
no mode passes or a run reports route_buf_overflow > 0, whose measurements cannot be
trusted: weak_mode becomes null and the exit code is 2. weak_mode also becomes null when
a run fails. Once frozen.json has a frozen_commit, nothing is measured or written.
"""
import argparse
import json
import sys

from sgr.xplace_worker import FROZEN, INIT_MODES, SGR, launch

DESIGNS = ("ispd18_test5", "ispd19_test9", "ispd19_test9_metal5")
THRESHOLD = 0.20
TABLE = SGR / "work" / "weak_gate.json"
KEYS = ("pr_routed_nets", "pr_ovfl_nets", "route_buf_overflow", "max_route_len_per_pin")


def mode_passes(ratios):
    """True if `ratios` (design -> overflow share) reaches THRESHOLD on every design."""
    return all(design in ratios and ratios[design] >= THRESHOLD for design in DESIGNS)


def measure(mode, gpu):
    """Overflow share and route length of `mode` on every design; prints one row each."""
    rows = {}
    for design in DESIGNS:
        result = launch(design, init=mode, rrr_iters=0, gpu=gpu)
        row = {key: result[key] for key in KEYS}
        row["ratio"] = row["pr_ovfl_nets"] / row["pr_routed_nets"]
        rows[design] = row
        print(f"{mode:12} {design:20} {row['pr_routed_nets']:>9} {row['pr_ovfl_nets']:>9} "
              f"{row['ratio']:>7.4f} {row['max_route_len_per_pin']:>8} "
              f"{row['route_buf_overflow']:>9}", flush=True)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m sgr.weak_gate",
                                     description=__doc__.split("\n")[0])
    parser.add_argument("--modes", required=True, help="comma-separated, in order of preference")
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args(argv)
    modes = args.modes.split(",")
    for mode in modes:
        if mode not in INIT_MODES or mode == "z":
            parser.error(f"not a weak mode: {mode!r}")

    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    if frozen.get("frozen_commit"):
        print(f"weak_gate: {FROZEN} is frozen (frozen_commit = {frozen['frozen_commit']}); "
              f"it is not written any more", file=sys.stderr)
        return 2

    def store(weak_mode):
        frozen["weak_mode"] = weak_mode
        FROZEN.write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")

    print(f"{'mode':12} {'design':20} {'routed':>9} {'overflow':>9} {'ratio':>7} "
          f"{'len/pin':>8} {'buf_ovfl':>9}")
    try:
        table = {mode: measure(mode, args.gpu) for mode in ["z", *modes]}
    except BaseException:
        store(None)
        print(f"FAIL a run failed; weak_mode = null in {FROZEN}", flush=True)
        raise
    overflowed = [f"{mode} on {design}" for mode, rows in table.items()
                  for design, row in rows.items() if row["route_buf_overflow"] > 0]
    passing = [] if overflowed else [
        mode for mode in modes
        if mode_passes({design: row["ratio"] for design, row in table[mode].items()})]
    weak_mode = passing[0] if passing else None
    TABLE.write_text(json.dumps({"threshold": THRESHOLD, "weak_mode": weak_mode, "modes": table},
                                indent=2) + "\n", encoding="utf-8")
    store(weak_mode)
    if weak_mode is None:
        reason = (f"route_buf_overflow > 0 for {', '.join(overflowed)}" if overflowed
                  else f"no mode reaches {THRESHOLD:.2f} on every design")
        print(f"FAIL {reason}; weak_mode = null in {FROZEN}")
        return 2
    print(f"PASS mode={weak_mode}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
