"""Redraw the OVIS figures from the primary and supplementary aggregate tables."""

import argparse
import csv
from io import StringIO
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


PROJECT = Path(__file__).resolve().parents[1]
GROUPS = {
    "iou": "Last-mask IoU",
    "last": "Last appearance",
    "fifo": "FIFO memory",
    "diversity": "Diversity memory",
    "fixed": "Fixed fusion",
    "decay": "Decayed fusion",
}
BLUE, ORANGE = "tab:blue", "#D55E00"
CATEGORIES = {
    "C": ("Recovered", BLUE),
    "W": ("Wrong old ID", ORANGE),
    "F": ("False new ID", "#F2C14E"),
    "U": ("Deferred", "#D9D9D9"),
}
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Liberation Sans"],
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titlepad": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "grid.color": "0.85",
    "grid.linewidth": 0.6,
    "grid.linestyle": "--",
    "legend.frameon": False,
    "legend.fontsize": 9,
    "svg.fonttype": "none",
    "svg.hashsalt": "ovis-reassociation",
}


def method_panels(width_ratios=(1, 1)):
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(9.6, 3.45),
                             width_ratios=width_ratios)
    fig.subplots_adjust(left=0.17, right=0.975, top=0.88, bottom=0.285, wspace=0.16)
    axes[0].set_yticks(range(len(GROUPS)), labels=list(GROUPS.values()))
    axes[0].set_ylim(len(GROUPS) - 0.45, -0.55)
    for ax in axes:
        ax.grid(axis="x")
        ax.tick_params(axis="y", length=0, pad=6)
    return fig, axes


def rate_axis(ax, step):
    upper = ax.dataLim.xmax
    top = min(100, (int(upper / step) + 1) * step)
    ax.set_xticks(range(0, top + 1, step))
    ax.set_xlim(-0.025 * top, top)  # Keep caps at zero clear of the vertical axis.


def draw_outcomes(table):
    old_n = int(table["all", "iou", "recovery"]["denominator"])
    new_n = int(table["all", "iou", "new_claim"]["denominator"])
    fig, (old, new) = method_panels((1.8, 1))
    old.set_title(f"(a) Returns (n = {old_n:,})")
    new.set_title(f"(b) New appearances (n = {new_n:,})")
    old.set_xlabel("Share of returns (%)")
    new.set_xlabel("Assigned an existing ID (%)")

    for y, group in enumerate(GROUPS):
        row = table["all", group, "recovery"]
        counts = {key: int(row[key]) for key in CATEGORIES}
        if sum(counts.values()) != old_n:
            raise ValueError(f"Inconsistent returning-individual denominator for {group}")
        left = 0
        for key, (_, color) in CATEGORIES.items():
            width = 100 * counts[key] / old_n
            old.barh(y, width, left=left, height=0.64, color=color)
            left += width

        row = table["all", group, "new_claim"]
        if int(row["denominator"]) != new_n:
            raise ValueError(f"Inconsistent new-appearance denominator for {group}")
        lo, mid, hi = (100 * float(row[k]) for k in ("ci_low", "estimate", "ci_high"))
        new.plot([lo, hi], [y, y], "|-", color="black", ms=7, lw=1)
        new.plot(mid, y, "ko", ms=5)

    old.set_xlim(0, 100)
    rate_axis(new, 5)
    handles = [Patch(facecolor=color, label=label) for label, color in CATEGORIES.values()]
    handles.append(Line2D([], [], marker="o", ms=5, color="black", lw=1,
                          label="95% video-bootstrap CI"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), columnspacing=1.6)
    return fig


def draw_displacement(table):
    strata = ("displacement_lt_1", "displacement_ge_1")
    small, large = (int(table[s, "iou", "recovery"]["denominator"]) for s in strata)
    fig, axes = method_panels()
    panels = [("recovery", "(a) Correct ID recovery", 20),
              ("wrong_old", "(b) Wrong existing ID", 5)]
    for ax, (metric, title, step) in zip(axes, panels):
        for y, group in enumerate(GROUPS):
            a, b = (100 * float(table[s, group, metric]["estimate"]) for s in strata)
            ax.plot([a, b], [y, y], color="0.65", lw=1)
            ax.plot(a, y, "o", color=BLUE, mfc="white", mew=1.4, ms=6)
            ax.plot(b, y, "s", color=ORANGE, ms=5)
        ax.set_title(title)
        ax.set_xlabel("Share of returns (%)")
        rate_axis(ax, step)
    handles = [
        Line2D([], [], ls="none", marker="o", color=BLUE, mfc="white", mew=1.4,
               label=f"Displacement < 1 diagonal (n = {small:,})"),
        Line2D([], [], ls="none", marker="s", color=ORANGE, ms=5,
               label=f"Displacement ≥ 1 diagonal (n = {large:,})"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2)
    return fig


def recovery_gaps(table):
    return sorted(int(s.split("=")[1]) for s, group, metric in table
                  if s.startswith("gap=") and group == "iou" and metric == "recovery")


def draw_recovery(table):
    gaps = recovery_gaps(table)
    # Open markers keep smaller symbols visible when estimates nearly coincide.
    styles = {
        "iou": ("#1768A4", "o", "-", 9, False),
        "last": ("#525C68", "X", (0, (1, 1.6)), 6, True),
        "fifo": ("#A96A00", "s", (0, (4, 2)), 4, True),
        "diversity": ("#8053A5", "D", (0, (7, 2, 1, 2)), 8, False),
        "fixed": ("#CD4C12", "^", "-", 7, True),
        "decay": ("#008269", "v", (0, (6, 2.5)), 6, True),
    }
    fig, ax = plt.subplots(figsize=(9.6, 6.35))
    fig.subplots_adjust(left=0.075, right=0.89, top=0.9, bottom=0.11)
    for group, label in GROUPS.items():
        color, marker, line, size, filled = styles[group]
        rows = [table[f"gap={gap}", group, "recovery"] for gap in gaps]
        rates = [100 * float(r["estimate"]) for r in rows]
        lows = [100 * float(r["ci_low"]) for r in rows]
        highs = [100 * float(r["ci_high"]) for r in rows]
        ax.fill_between(gaps, lows, highs, color=color, alpha=0.055, lw=0)
        ax.plot(gaps, rates, color=color, ls=line, lw=1.9, label=label,
                marker=marker, ms=size, mfc=color if filled else "none",
                mec="white" if filled else color, mew=0.65 if filled else 1.45,
                zorder=4 if filled else 3)
    ax.set_xticks(gaps)
    # Keep early high scores visible while expanding the dense 20–60% range.
    ax.set_yscale("function", functions=(
        lambda y: np.where(y <= 60, y, 60 + (y - 60) / 2),
        lambda y: np.where(y <= 60, y, 60 + (y - 60) * 2),
    ))
    low, high = ax.dataLim.intervaly
    ticks = [*range(0, 61, 5), 70, 80, 90, 100]
    ax.set_yticks(ticks)
    ax.set_ylim(15 if low >= 16 else 0, 95 if high <= 94 else 100)
    ax.margins(x=0.025)
    ax.grid(axis="y")
    ax.get_ygridlines()[ticks.index(60)].set(color="0.55", ls="-", lw=0.8)
    ax.text(0.985, 0.845, "Grid spacing changes from 5 to 10 percentage points above 60%",
            transform=ax.transAxes, ha="right", color="0.35", fontsize=9)

    # Separate the final labels without moving the observations.
    to_axes = ax.transData - ax.transAxes
    last, spacing = 0, 0.045
    for i, series in enumerate(sorted(ax.lines, key=lambda s: s.get_ydata()[-1])):
        y = series.get_ydata()[-1]
        point = (gaps[-1], y)
        label_y = max(last + spacing, to_axes.transform(point)[1])
        last = min(label_y, 0.96 - (len(ax.lines) - i - 1) * spacing)
        color = series.get_color()
        ax.annotate(f"{y:.2f}%", xy=point, xytext=(1.045, last),
                    textcoords="axes fraction", color=color, va="center",
                    fontsize=10, arrowprops=dict(arrowstyle="-", color=color, lw=0.9,
                                                shrinkA=1, shrinkB=5))

    ax.set_ylabel("ID recovery (%, 95% bootstrap CI)", fontsize=11)
    ax.set_xlabel("Gap (annotation steps)", fontsize=11)
    fig.legend(loc="upper center", ncol=6, handlelength=2.5, handletextpad=0.5,
               columnspacing=1.25, borderaxespad=1.1)
    return fig


def draw_tables(table):
    """Typeset the primary results as three-rule tables from the same CSV as the plots."""
    gaps = recovery_gaps(table)
    n = int(table["all", "iou", "recovery"]["denominator"])
    m = int(table["all", "iou", "new_claim"]["denominator"])
    fig, axes = plt.subplots(3, 1, figsize=(max(9.6, 3 + 1.4 * len(gaps)), 10.2))
    fig.subplots_adjust(left=0.045, right=0.955, top=0.985, bottom=0.05, hspace=0.13)

    def rate(group, stratum="all", metric="recovery"):
        value = table[stratum, group, metric]["estimate"]
        return f"{float(value):.2%}" if value else "—"

    def panel(ax, title, headers, rows):
        ax.set_axis_off()
        ax.set_xlim(0, 1)
        ax.set_ylim(len(rows) + 1.25, -1.3)
        ax.text(0, -0.74, title, size=12, weight="bold", va="center")
        for y, width in [(0, 1.2), (1, 0.6), (len(rows) + 1, 1.2)]:
            ax.axhline(y, color="black", lw=width)
        for i, cells in enumerate([headers, *rows]):
            for j, cell in enumerate(cells):
                x = 0.01 if j == 0 else 0.23 + 0.76 * j / (len(headers) - 1)
                ax.text(x, i + 0.5, cell, va="center", ha="right" if j else "left",
                        weight="normal" if i else "bold", size=10)

    outcomes, recovery, displacement = [], [], []
    for group, label in GROUPS.items():
        row = table["all", group, "recovery"]
        outcomes.append([label, rate(group), rate(group, metric="coverage"),
                         row["W"], row["F"], row["U"], row["new_claimed"] + "/" + str(m)])
        recovery.append([label, *(rate(group, f"gap={gap}") for gap in gaps)])
        displacement.append([label, *(rate(group, s, metric)
                            for metric in ("recovery", "wrong_old")
                            for s in ("displacement_lt_1", "displacement_ge_1"))])
    panel(axes[0], f"1   Decisions on {n:,} returns and {m:,} new appearances",
          ["Method", "Recovery", "Coverage", "Wrong ID", "False new", "Deferred", "Claims"], outcomes)
    panel(axes[1], "2   Correct ID recovery by gap (annotation steps)",
          ["Method", *(str(gap) for gap in gaps)], recovery)
    panel(axes[2], "3   Recovery and wrong existing IDs by relative displacement",
          ["Method", "Recovery, d < 1", "Recovery, d ≥ 1", "Wrong, d < 1", "Wrong, d ≥ 1"], displacement)
    fig.text(0.045, 0.03, "Wrong ID, false new and deferred count returns. Claims count new objects assigned an existing ID.", size=9)
    fig.text(0.045, 0.012, "Relative displacement d is the distance between box centres divided by the previous box diagonal.", size=9)
    return fig


def read_sensitivity(folder):
    """Index the recovery rows needed for the two supplementary figures."""
    def load(name, field):
        with (folder / name).open(encoding="utf-8-sig", newline="") as stream:
            return {(r["stratum"], r["aggregation"], r[field]): r
                    for r in csv.DictReader(stream) if r["metric"] == "recovery"}

    return load("sensitivity.csv", "group"), load("sensitivity_pairs.csv", "comparison")


def percent(row, key):
    return 100 * float(row[key] or "nan")


def draw_aggregation(rates, pairs):
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.6, 3.65))
    fig.subplots_adjust(left=0.17, right=0.97, top=0.88, bottom=0.26, wspace=0.62)
    modes = [
        ("candidate_micro", "Candidate micro", BLUE, "o"),
        ("event_macro", "Event macro", ORANGE, "s"),
        ("video_macro", "Video macro", "0.25", "^"),
    ]
    comparisons = {
        "fixed-diversity": "Fixed − Diversity",
        "fixed-iou": "Fixed − IoU",
        "decay-diversity": "Decay − Diversity",
        "diversity-fifo": "Diversity − FIFO",
    }
    for offset, (mode, label, color, marker) in zip((-0.24, 0, 0.24), modes):
        x = [percent(rates["all", mode, g], "estimate") for g in GROUPS]
        left.plot(x, [i + offset for i in range(len(x))], marker, color=color,
                  label=label, ms=5)
        for i, contrast in enumerate(comparisons):
            row = pairs["all", mode, contrast]
            lo, point, hi = (percent(row, k) for k in ("ci_low", "difference", "ci_high"))
            y = i + offset
            right.plot([lo, hi], [y, y], "|-", lw=1, ms=5, color=color)
            right.plot(point, y, marker, color=color, ms=5)
    for ax, labels in ((left, GROUPS), (right, comparisons)):
        ax.set_yticks(range(len(labels)), labels=list(labels.values()))
        ax.set_ylim(len(labels) - 0.5, -0.5)
        ax.tick_params(axis="y", length=0, pad=6)
        ax.grid(axis="x")
        ax.margins(x=0.08)
    left.set_title("(a) ID recovery by method")
    left.set_xlabel("Recovery rate (%)")
    right.set_title("(b) Paired differences (95% CI)")
    right.set_xlabel("Difference (percentage points)")
    right.axvline(0, lw=0.8, color="0.35", zorder=0)
    fig.legend(loc="lower center", ncol=3)
    return fig


def draw_object_count(rates, pairs):
    bins = ("1-2", "3-5", "6+")
    x = range(len(bins))
    strata = [f"old_count={b}" for b in bins]
    labels = [f"{b.replace('-', '–')}\n({rates[s, 'candidate_micro', 'fixed']['events']} events)"
              for b, s in zip(bins, strata)]
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.6, 3.9))
    fig.subplots_adjust(left=0.075, right=0.975, top=0.89, bottom=0.33, wspace=0.25)
    for group, style, color in (("fixed", "o-", BLUE), ("decay", "s--", ORANGE),
                                ("diversity", "^:", "0.25")):
        y = [percent(rates[s, "candidate_micro", group], "estimate") for s in strata]
        left.plot(x, y, style, color=color, lw=1.5, ms=5, label=GROUPS[group])
        if group == "diversity":
            continue
        rows = [pairs[s, "candidate_micro", f"{group}-diversity"] for s in strata]
        right.plot(x, [percent(r, "difference") for r in rows], style, color=color, lw=1.5, ms=5)
        for i, row in enumerate(rows):
            bounds = [percent(row, key) for key in ("ci_low", "ci_high")]
            right.plot([i, i], bounds, "_-", color=color, lw=1, ms=7)
    for ax in (left, right):
        ax.set_xticks(x, labels)
        ax.set_xlim(-0.22, len(bins) - 0.78)
        ax.grid(axis="y")
        ax.margins(y=0.12)
    left.set_title("(a) Candidate-level recovery")
    left.set_ylabel("Recovery rate (%)")
    right.set_title("(b) Difference from diversity memory (95% CI)")
    right.set_ylabel("Difference (percentage points)")
    right.axhline(0, lw=0.8, color="0.35", zorder=0)
    fig.supxlabel("Returning objects per event", fontsize=10, y=0.13)
    fig.legend(loc="lower center", ncol=3)
    return fig


def save_figure(fig, path):
    svg = StringIO()
    fig.savefig(svg, format="svg", metadata={"Date": None, "Creator": "Matplotlib"})
    plt.close(fig)
    # Matplotlib leaves trailing spaces in multiline SVG paths.
    lines = (line.rstrip() for line in svg.getvalue().splitlines())
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=PROJECT / "results/ovis/A/metrics.csv")
    parser.add_argument("--out", type=Path, help="Output directory (default: figures/ beside --metrics)")
    parser.add_argument("--sensitivity-dir", type=Path,
                        help="Directory with both sensitivity tables (default: beside --metrics)")
    args = parser.parse_args()
    out = args.out or args.metrics.parent / "figures"
    with args.metrics.open(encoding="utf-8-sig", newline="") as stream:
        table = {(r["stratum"], r["group"], r["metric"]): r for r in csv.DictReader(stream)}
    plt.rcParams.update(STYLE)
    out.mkdir(parents=True, exist_ok=True)
    for name, draw in [("outcomes", draw_outcomes), ("displacement", draw_displacement),
                       ("recovery_by_gap", draw_recovery), ("tables", draw_tables)]:
        save_figure(draw(table), out / f"{name}.svg")

    folder = args.sensitivity_dir or args.metrics.parent
    if args.sensitivity_dir or (folder / "sensitivity.csv").exists() or (folder / "sensitivity_pairs.csv").exists():
        rates, pairs = read_sensitivity(folder)
        save_figure(draw_aggregation(rates, pairs), out / "aggregation.svg")
        save_figure(draw_object_count(rates, pairs), out / "object_count.svg")


if __name__ == "__main__":
    main()
