"""Redraw the published OVIS figures from the aggregate metrics table."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter


PROJECT = Path(__file__).resolve().parents[1]
GROUPS = {
    "iou": "Last-mask IoU",
    "last": "Last appearance",
    "fifo": "FIFO memory",
    "diversity": "Diversity memory",
    "fixed": "Fixed fusion",
    "decay": "Decayed fusion",
}
CATEGORIES = {
    "C": ("Recovered", "#116A65"),
    "W": ("Wrong old ID", "#AA3D68"),
    "F": ("False new ID", "#E7A34F"),
    "U": ("Deferred", "#DDE3E8"),
}
INK = "#213345"
MUTED = "#4D6071"
GRID = "#DCE2E7"
TEAL = "#116A65"
PURPLE = "#904266"


def figure_with_heading(title, subtitle, size):
    fig = plt.figure(figsize=size, facecolor="white")
    fig.text(0.035, 0.965, title, fontsize=17, weight="bold", va="top")
    fig.text(0.035, 0.873, subtitle, fontsize=10, color=MUTED, va="top")
    return fig


def style_axis(ax, axis="x"):
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(axis=axis, color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=5)


def add_methods(ax):
    ax.set_yticks(range(len(GROUPS)), labels=GROUPS.values())
    ax.set_ylim(len(GROUPS) - 0.48, -0.52)


def draw_outcomes(table):
    old_n = int(table["all", "iou", "recovery"]["denominator"])
    new_n = int(table["all", "iou", "new_claim"]["denominator"])
    fig = figure_with_heading(
        "Identity decisions at the return frame",
        f"{old_n:,} old-ID returns and {new_n} new same-class appearances "
        "in the locked test events",
        (10.8, 4.85),
    )
    old, new = fig.subplots(1, 2, gridspec_kw={"width_ratios": [2.4, 1]})
    fig.subplots_adjust(left=0.165, right=0.95, bottom=0.245, top=0.715, wspace=0.23)
    old.set_title("Decisions for old-ID returns", loc="left", pad=10)
    new.set_title("New objects claiming old IDs", loc="left", pad=10)

    for y, group in enumerate(GROUPS):
        row = table["all", group, "recovery"]
        counts = {key: int(row[key]) for key in CATEGORIES}
        if sum(counts.values()) != old_n:
            raise ValueError(f"Inconsistent returning-individual denominator for {group}")
        left = 0
        for key, (_, color) in CATEGORIES.items():
            width = 100 * counts[key] / old_n
            old.barh(y, width, left=left, color=color, height=0.67,
                     edgecolor="white", linewidth=0.5)
            if key == "C":
                old.text(left + width / 2, y, f"{width:.1f}%", ha="center", va="center",
                         color="white", fontsize=9, weight="bold")
            left += width

        row = table["all", group, "new_claim"]
        if int(row["denominator"]) != new_n:
            raise ValueError(f"Inconsistent new-appearance denominator for {group}")
        lo, mid, hi = (100 * float(row[k]) for k in ("ci_low", "estimate", "ci_high"))
        new.hlines(y, lo, hi, color=INK, linewidth=1.6)
        new.scatter(mid, y, color=INK, s=28, zorder=3)
        new.text(1.035, y, f"{row['numerator']}/{new_n}", transform=new.get_yaxis_transform(),
                 va="center", ha="left", fontsize=9)

    add_methods(old)
    add_methods(new)
    new.tick_params(labelleft=False)
    old.set_xlim(0, 100)
    max_hi = max(100 * float(table["all", group, "new_claim"]["ci_high"]) for group in GROUPS)
    new_limit = 5 * (int(max_hi / 5) + 1)
    new.set_xlim(-0.4, new_limit)
    new.set_xticks(range(0, new_limit + 1, 5))
    for ax in (old, new):
        style_axis(ax)
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    fig.legend(handles=[Patch(facecolor=color, label=label) for label, color in CATEGORIES.values()],
               loc="lower left", bbox_to_anchor=(0.027, 0.091), ncol=4, handlelength=1.2,
               columnspacing=1.7, fontsize=9)
    fig.text(0.035, 0.043, "New-appearance whiskers show 95% video-bootstrap intervals. "
             "Each method uses its own locked calibration thresholds.", color=MUTED, fontsize=9)
    return fig


def draw_displacement(table):
    strata = ["displacement_lt_1", "displacement_ge_1"]
    small, large = (table[s, "iou", "recovery"]["denominator"] for s in strata)
    fig = figure_with_heading(
        "Recovery and wrong bindings under displacement",
        "Displacement is mask-centre movement divided by the previous mask-box diagonal.",
        (10.8, 4.85),
    )
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.165, right=0.965, bottom=0.245, top=0.715, wspace=0.17)
    for ax, metric, title, step in zip(
        axes, ("recovery", "wrong_old"), ("Recovered original ID", "Assigned a different old ID"), (20, 5)
    ):
        values = []
        for y, group in enumerate(GROUPS):
            a, b = (100 * float(table[s, group, metric]["estimate"]) for s in strata)
            values.extend((a, b))
            ax.plot([a, b], [y, y], color="#B4BFC7", lw=1.8, zorder=1)
            ax.scatter(a, y, s=45, facecolor="white", edgecolor=TEAL, linewidth=1.6, zorder=2)
            ax.scatter(b, y, s=45, marker="D", color=PURPLE, zorder=3)
        ax.set_title(title, loc="left", pad=10)
        top = (int(max(values) / step) + 1) * step
        ax.set_xlim(-0.035 * top, top + 0.025 * top)
        ax.set_xticks(range(0, top + 1, step))
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        add_methods(ax)
        style_axis(ax)
    axes[1].tick_params(labelleft=False)
    handles = [
        Line2D([], [], linestyle="", marker="o", markerfacecolor="white", markeredgewidth=1.6,
               markeredgecolor=TEAL, label=f"Below one diagonal (n = {int(small):,})"),
        Line2D([], [], linestyle="", marker="D", color=PURPLE,
               label=f"At least one diagonal (n = {int(large):,})"),
    ]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.027, 0.091),
               ncol=2, fontsize=9, columnspacing=2)
    fig.text(0.035, 0.043, "Each percentage uses all old returns in its displacement group. "
             "The two panels use different horizontal scales.", color=MUTED, fontsize=9)
    return fig


def draw_recovery(table):
    gaps = sorted(int(s.split("=")[1]) for s, group, metric in table
                  if s.startswith("gap=") and group == "iou" and metric == "recovery")
    fig = figure_with_heading(
        "Old-ID recovery by annotation gap",
        "The gap counts annotation steps between the frozen history and the return frame.",
        (10.8, 4.85),
    )
    axes = fig.subplots(1, 3, sharey=True)
    fig.subplots_adjust(left=0.085, right=0.96, bottom=0.255, top=0.715, wspace=0.24)
    for ax, groups, title in zip(axes, [("iou", "last"), ("fifo", "diversity"), ("fixed", "decay")],
                                 ["Single observation", "Appearance memory", "Three-stream fusion"]):
        for group, marker, color in zip(groups, ["o", "s"], [TEAL, PURPLE]):
            rows = [table[f"gap={gap}", group, "recovery"] for gap in gaps]
            rates = [100 * float(r["estimate"]) for r in rows]
            lows = [100 * float(r["ci_low"]) for r in rows]
            highs = [100 * float(r["ci_high"]) for r in rows]
            ax.fill_between(gaps, lows, highs, color=color, alpha=0.12, linewidth=0)
            ax.plot(gaps, rates, color=color, marker=marker, ms=5, lw=1.8, label=GROUPS[group])
        ax.set_title(title, loc="left", pad=10)
        ax.set_xlim(min(gaps) - 0.8, max(gaps) + 0.8)
        ax.set_xticks(gaps)
        ax.set_ylim(0, 100)
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        style_axis(ax, "y")
        ax.legend(loc="upper left", bbox_to_anchor=(-0.05, -0.11), fontsize=8.5, ncol=1)
    fig.text(0.035, 0.043, "Shading shows 95% video-bootstrap intervals. "
             "Each gap contains a separately sampled set of return events.", color=MUTED, fontsize=9)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=PROJECT / "results/ovis/metrics.csv")
    parser.add_argument("--out", type=Path, default=PROJECT / "results/ovis/figures")
    args = parser.parse_args()
    with args.metrics.open(encoding="utf-8-sig", newline="") as stream:
        table = {(r["stratum"], r["group"], r["metric"]): r for r in csv.DictReader(stream)}
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.5, "text.color": INK,
        "axes.labelcolor": INK, "axes.titleweight": "bold", "axes.titlesize": 10,
        "xtick.color": MUTED, "ytick.color": INK, "legend.frameon": False,
        "svg.fonttype": "none", "svg.hashsalt": "ovis-reassociation",
    })
    args.out.mkdir(parents=True, exist_ok=True)
    for name, draw in [("outcomes", draw_outcomes), ("displacement", draw_displacement),
                       ("recovery_by_gap", draw_recovery)]:
        fig = draw(table)
        fig.savefig(args.out / f"{name}.svg", metadata={"Date": None, "Creator": "Matplotlib"})
        plt.close(fig)


if __name__ == "__main__":
    main()
