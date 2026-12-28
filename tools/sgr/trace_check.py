"""Check the trace files against section 6 of Active-Region-Routing-Validation-Metrics.md.

python -m sgr.trace_check steps.csv [batches.csv]    exit code 1 when a file breaks a rule
"""
import argparse
import csv
import sys

STEP_COLUMNS = (
    "run_id,trace_id,design,rr,batch,attach,round,axis,direction,cost_version,tile_x,tile_y,tile_z,V,A,L,X,D,unfinished_nets,ready_tasks,owner_runs,cross_core_runs,step_us"
).split(",")
BATCH_COLUMNS = (
    "run_id,trace_id,design,rr,batch,device,variant,seed,list_us,dispatch_us,sweep_us,wait_us,trace_commit_us,wall_us,dram_read_B,dram_write_B,peak_alloc_B,peak_local_B,spill_B,noc_payload_B,attachments,nets,valid,status"
).split(",")

MAX_ERRORS = 100  # stop reading a file after this many
_COUNTS = [STEP_COLUMNS.index(name) for name in ("V", "A", "L", "X", "D")]


def _check(path, columns, check_row):
    """The header must start with `columns`; every row has as many fields as the header."""
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, [])
        if header[:len(columns)] != columns:
            return [f"{path}: line 1: the first {len(columns)} columns are not {','.join(columns)}"]
        errors = []
        for row in reader:
            if len(row) != len(header):
                found = [f"{len(row)} fields, the header has {len(header)}"]
            else:
                found = check_row(row)
            errors += [f"{path}: line {reader.line_num}: {text}" for text in found]
            if len(errors) >= MAX_ERRORS:
                errors.append(f"{path}: too many errors, stopped at line {reader.line_num}")
                break
    return errors


def _step_errors(row):
    texts = [row[i] for i in _COUNTS]
    if "NA" in texts:
        return []
    try:
        V, A, L, X, D = map(int, texts)
    except ValueError:
        return [f"V,A,L,X,D = {','.join(texts)}: not an integer"]
    if 0 <= D <= A <= L <= V and X >= 0:
        return []
    rules = [("0 <= D", 0 <= D), ("D <= A", D <= A), ("A <= L", A <= L), ("L <= V", L <= V),
             ("0 <= X", 0 <= X),
             ("D == 0 where A == 0", A != 0 or D == 0)]
    return [f"violates {rule} (V={V} A={A} L={L} X={X} D={D})" for rule, holds in rules if not holds]


def check_steps(path):
    """Errors in a steps.csv: header, 0 <= D <= A <= L <= V, 0 <= X, and D == 0 where A == 0."""
    return _check(path, STEP_COLUMNS, _step_errors)


def check_batches(path):
    """Errors in the header and row lengths of a batches.csv."""
    return _check(path, BATCH_COLUMNS, lambda row: [])


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m sgr.trace_check",
                                     description=__doc__.split("\n")[0])
    parser.add_argument("steps")
    parser.add_argument("batches", nargs="?")
    args = parser.parse_args(argv)
    errors = check_steps(args.steps)
    if args.batches:
        errors += check_batches(args.batches)
    for error in errors:
        print(error)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
