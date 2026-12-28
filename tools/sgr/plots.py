"""The plots of sgr.analyze: one PNG of 1600 x 900 per call.

Every function returns False, and writes nothing, when the run has no data for its plot.
`allow` is that of analyze.check_run.
"""
import json
import pathlib

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sgr import analyze  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, GRID = "#666666", "#e4e4e4"
MAX_POINTS = 2000


def _figure(rows=1, cols=1, **options):
    fig, axes = plt.subplots(rows, cols, figsize=(16, 9), dpi=100, squeeze=False, **options)
    for axis in axes.flat:
        axis.grid(True, color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(colors=INK)
    return fig, axes


def _save(fig, path):
    fig.savefig(path)
    plt.close(fig)
    return True


def _title(summary):
    return f"{summary['design']}, {analyze.router_of(summary)}"


def alignment_series(steps, gamer):
    """(x, [(label, values, colour)]) of the alignment plot: the sweeps in at most MAX_POINTS bins."""
    sweeps = analyze.sweep_rows(steps)
    column = "A_bbox" if gamer else "A"
    n = len(sweeps)
    points = min(n, MAX_POINTS)
    bins = np.arange(n, dtype=np.int64) * points // n  # consecutive sweeps

    def total(name):
        return np.bincount(bins, sweeps[name].to_numpy(float), minlength=points)

    count = np.bincount(bins, minlength=points)
    x = (np.arange(points) + 0.5) * n / points
    return x, [
        ("alpha = sum A_bbox / sum V" if gamer else "alpha = sum A / sum V",
         total(column) / total("V"), BLUE),
        ("unfinished nets (mean)", total(analyze.unfinished_column(sweeps)) / count, ORANGE),
        ("step time, us (mean)", total("step_us") / count, AQUA),
    ]


def plot_alignment(run_dir, out_png, **allow):
    """alpha, unfinished nets and step time of the sweeps, in order of execution."""
    summary, steps, _, _ = analyze.load_run(run_dir, **allow)
    if steps is None or not len(sweeps := analyze.sweep_rows(steps)):
        return False
    n = len(sweeps)
    x, panels = alignment_series(sweeps, analyze.router_of(summary) == "gamer")
    points = len(x)
    fig, axes = _figure(3, 1, sharex=True)
    for axis, (label, values, color) in zip(axes[:, 0], panels):
        axis.plot(x, values, color=color, linewidth=1.2, marker="o" if points < 50 else None)
        axis.set_ylabel(label, color=INK)
        positive = values[values > 0]
        if label.startswith("step") and positive.size and positive.max() > 100 * positive.min():
            axis.set_yscale("log")
        else:
            axis.set_ylim(bottom=0)
    each = "one point per sweep" if points == n else f"each point is about {n / points:,.0f} sweeps"
    axes[0, 0].set_title(f"{_title(summary)}: {n:,} sweeps of a trace run, {each}")
    axes[-1, 0].set_xlabel("sweep, in order of execution", color=INK)
    fig.tight_layout()
    return _save(fig, out_png)


def plot_alpha_gamma_heatmap(run_dir, B, out_png, **allow):
    """Share of the sweep time in 10 x 10 bins of alpha and gamma(B)."""
    summary, steps, _, nets = analyze.load_run(run_dir, **allow)
    if (steps is None or analyze.router_of(summary) == "gamer" or not analyze.has_boxes(nets)
            or not len(sweeps := analyze.sweep_rows(steps))):
        return False
    grid = analyze.find_grid(summary)
    if grid is None or not analyze.check_boxes(nets, sweeps, grid):
        return False
    A = sweeps["A"].to_numpy(float)
    L = analyze.tile_L(nets, sweeps, grid, B).to_numpy(float)
    time = sweeps["step_us"].to_numpy(float)
    used = A > 0
    share, _, _ = np.histogram2d(A[used] / sweeps["V"].to_numpy(float)[used], A[used] / L[used],
                                 bins=10, range=[[0, 1], [0, 1]], weights=time[used] / time.sum())

    fig, axes = _figure()
    axis = axes[0, 0]
    axis.grid(False)
    shown = np.ma.masked_equal(share.T, 0)
    image = axis.imshow(shown, origin="lower", extent=(0, 1, 0, 1), aspect="auto", cmap="Blues",
                        vmin=0)
    for i, j in zip(*np.nonzero(share >= 0.01)):
        dark = share[i, j] > 0.6 * share.max()
        axis.text((i + 0.5) / 10, (j + 0.5) / 10, f"{share[i, j]:.0%}", ha="center", va="center",
                  color="white" if dark else "black")
    ticks = np.linspace(0, 1, 11)
    axis.set_xticks(ticks)
    axis.set_yticks(ticks)
    axis.set_xlabel("alpha = A / V", color=INK)
    axis.set_ylabel(f"gamma = A / L({B})", color=INK)
    axis.set_title(f"{_title(summary)}: share of sweep step time, B = {B}")
    fig.colorbar(image, ax=axis, label="share of sweep step time")
    fig.tight_layout()
    return _save(fig, out_png)


def _per_B(run_dir, allow):
    """(title, B, L/V, beta_w) of a run from its metrics.json, made if missing; None without boxes."""
    analyze.check_run(run_dir, **allow)
    path = pathlib.Path(run_dir) / "metrics.json"
    metrics = (json.loads(path.read_text(encoding="utf-8")) if path.is_file()
               else analyze.analyze_run(run_dir, **allow))
    if not metrics["m14"] or not metrics["m03"]["per_B"]:
        return None
    return (f"{metrics['design']}, {metrics['router']}", [r["B"] for r in metrics["m14"]],
            [r["L_over_V"] for r in metrics["m03"]["per_B"]],
            [r["beta_w"] for r in metrics["m14"]])


def plot_tile_sizes(run_dirs, out_png, **allow):
    """L/V and beta_w for each tile size, one panel per run that has boxes."""
    runs = [run for run in (_per_B(d, allow) for d in run_dirs) if run]
    if not runs:
        return False
    cols = int(np.ceil(np.sqrt(len(runs))))
    rows = int(np.ceil(len(runs) / cols))
    fig, axes = _figure(rows, cols)
    for axis, (title, sizes, ratio, beta) in zip(axes.flat, runs):
        for values, color, label in ((ratio, BLUE, "L / V"), (beta, ORANGE, "beta_w")):
            values = np.array(values, dtype=float)
            axis.plot(sizes, values, color=color, marker="o", markersize=8, linewidth=2,
                      label=label)
            for x, y in ((sizes[0], values[0]), (sizes[-1], values[-1])):
                axis.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(0, 8),
                              ha="center", color=INK)
        axis.set_xscale("log", base=2)
        axis.set_xticks(sizes, [str(B) for B in sizes])
        axis.set_ylim(0, 1.08)
        axis.set_xlabel("tile size B", color=INK)
        axis.set_ylabel("share", color=INK)
        axis.set_title(title)
        axis.legend(frameon=False)
    for axis in axes.flat[len(runs):]:
        axis.remove()
    fig.tight_layout()
    return _save(fig, out_png)
