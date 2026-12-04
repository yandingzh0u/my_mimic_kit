"""Plot physical outcomes from archived fixed-start interaction summaries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
import numpy as np


PAPER = Path(__file__).resolve().parents[2]
METHODS = ("MIRA", "ADD", "DeepMimic", "AMP", "guide")
LABELS = {**{m: m for m in METHODS}, "guide": "Guide only"}
COLORS = {
    "MIRA": "#007c73",
    "ADD": "#b37426",
    "DeepMimic": "#466a95",
    "AMP": "#646970",
    "guide": "#885e90",
}
MARKERS = dict(zip(METHODS, ("o", "s", "^", "X", "D")))
INK = "#253638"
MUTED = "#536162"


def read_task(source: Path, task: str, *, guide: bool):
    data = {}
    for method in METHODS if guide else METHODS[:-1]:
        report = json.loads((source / task / method / "summary.json").read_text())
        episodes = report["episodes"]
        assert report["n"] == len(episodes) == 256
        assert report["start"] == "phase0" and report["evaluation_seed"] == 0
        assert report["success"] == sum(row["success"] for row in episodes)
        data[method] = report
    for method in list(data)[1:]:
        for key in ("task", "criteria", "reference", "horizon", "control_hz"):
            assert data[method][key] == data["MIRA"][key]
    return data


def titles(ax, main, y=None):
    ax.set_title(main, loc="left", fontweight="bold", fontsize=9.2, pad=8, y=y)


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#a6b3b1")
    ax.tick_params(color="#a6b3b1", length=2.5)
    ax.set_axisbelow(True)
    ax.grid(color="#e6eceb", lw=.5)


def carry_panel(ax, data):
    rows = []
    for report in data.values():
        e = report["episodes"]
        rows.append([sum(x["pickup"] for x in e),
                     sum(x["transport"] for x in e),
                     report["success"]])
    cmap = LinearSegmentedColormap.from_list(
        "teal", ("#f1f5f3", "#c0deda", "#3b817b", "#095d55"))
    ax.imshow(rows, vmin=0, vmax=256, cmap=cmap, interpolation="none", aspect="auto")
    ax.set_xticks(range(3), ["Pickup", "Transport", "Placed + full"])
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(data)), [LABELS[m] for m in data])
    ax.set_xticks(np.arange(-.5, len(rows[0])), minor=True)
    ax.set_yticks(np.arange(-.5, len(rows)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(axis="both", which="both", length=0, pad=5)
    for i, (method, values) in enumerate(zip(data, rows)):
        ax.get_yticklabels()[i].set_color(COLORS[method])
        for j, value in enumerate(values):
            ax.text(j, i, str(value), ha="center", va="center",
                    color="white" if value > 156 else INK,
                    fontweight="bold" if j == 2 else "normal", fontsize=8)
    ax.set_xlabel("Trials reaching each stage (out of 256)")
    ax.spines[:].set_visible(False)
    titles(ax, "A   Box Carry  /  completion stages")


def quantile(e, key):
    values = [row[key] for row in e if row[key] is not None]
    return np.percentile(values, [10, 50, 90])


def timing_panel(ax, data):
    tidy(ax)
    ax.grid(axis="y", visible=False)
    reference = data["MIRA"]["reference"]["impact_time_s"]
    width = data["MIRA"]["criteria"]["timing_s"]
    ax.axvspan(reference - width, reference + width, color="#e5f1eb")
    ax.axvline(reference, color="#687a75", ls="--", lw=.9)
    for i, (method, report) in enumerate(data.items()):
        lo, med, hi = quantile(report["episodes"], "first_contact_s")
        color = COLORS[method]
        ax.errorbar(med, i, xerr=[[med - lo], [hi - med]], color=color,
                    marker=MARKERS[method], ms=4.5, lw=1.25, capsize=2)
        foot = report["episodes"][0]["first_foot"]
        assert all(row["first_foot"] == foot for row in report["episodes"])
        ax.text(1.381, i, f'{foot.capitalize()}   {report["success"]}/256',
                color=color, va="center", ha="left", fontsize=7, clip_on=False)
    ax.text(1.381, 1.025, "Foot   Success", color=MUTED,
            transform=ax.get_xaxis_transform(), ha="left", fontsize=7, clip_on=False)
    ax.set(ylim=(len(data) - .55, -.45), xlim=(.88, 1.37),
           xticks=[.9, 1.0, 1.1, 1.2, 1.3], xlabel="First ball contact (s)")
    ax.set_yticks(range(len(data)), [LABELS[m] for m in data])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    for i, method in enumerate(data):
        ax.get_yticklabels()[i].set_color(COLORS[method])
    titles(ax, "B   Soccer  /  contact timing", y=1.13)


def paired_panel(ax, data, xkey, ykey, *, yscale=1.0):
    for method, report in data.items():
        e = [row for row in report["episodes"] if row[xkey] is not None and row[ykey] is not None]
        xlo, xmed, xhi = quantile(e, xkey)
        ylo, ymed, yhi = quantile(e, ykey) * yscale
        ax.errorbar(xmed, ymed, xerr=[[xmed - xlo], [xhi - xmed]],
                    yerr=[[ymed - ylo], [yhi - ymed]], color=COLORS[method],
                    marker=MARKERS[method], ms=4.5, lw=1.15, capsize=2)


def shot_panel(ax, data):
    tidy(ax)
    limits = (3.05, 57)
    c = data["MIRA"]["criteria"]
    ax.add_patch(Rectangle((c["travel_m"], 0), limits[0] - c["travel_m"], c["direction_deg"],
                           color="#e5f1eb", lw=0, zorder=-1))
    ax.axhline(c["direction_deg"], color="#7b918a", ls="--", lw=.8)
    ax.axvline(c["travel_m"], color="#7b918a", ls="--", lw=.8)
    ax.text(2.96, 27.3, "Passes both ball criteria", fontsize=7,
            color="#536d64", va="top", ha="right")
    paired_panel(ax, data, "travel_m", "direction_deg")
    labels = {"AMP": (.21, 47.8), "DeepMimic": (1.48, 15.2),
              "MIRA": (1.78, 10.3), "ADD": (2.47, 9.7), "guide": (2.14, 2.6)}
    for method, (x, y) in labels.items():
        ax.text(x, y, LABELS[method], fontsize=7, color=COLORS[method], va="center",
                ha="right" if method == "guide" else "left")
    ax.set(xlim=(-.02, limits[0]), ylim=(0, limits[1]),
           xlabel="Ball travel in 0.2 s (m)", ylabel="Direction error (deg)",
           yticks=[0, 15, 30, 45])
    titles(ax, "C   Soccer  /  ball displacement and direction")


def sofa_panel(ax, data):
    tidy(ax)
    paired_panel(ax, data, "mean_seat_support_n", "mean_pelvis_speed_m_s", yscale=1000.)
    labels = {"AMP": (378., 10.0), "ADD": (369., 5.45),
              "MIRA": (394., 6.55), "DeepMimic": (404., 5.4)}
    for method, (x, y) in labels.items():
        ax.text(x, y, LABELS[method], fontsize=7, color=COLORS[method], va="center")
    ax.text(422, 11.36, "All methods: 256/256 seated", ha="right", va="top",
            fontsize=7, color=MUTED)
    ax.set(xlim=(357, 424), ylim=(5.05, 11.65),
           xlabel="Seat support force (N)", ylabel="Pelvis speed (mm/s)",
           xticks=[360, 380, 400, 420], yticks=[6, 8, 10])
    titles(ax, "D   Sofa Sit  /  final 0.5 s")


def plot(source: Path, destination: Path) -> None:
    carry = read_task(source, "carry_box", guide=True)
    soccer = read_task(source, "soccer_cmu_10_02", guide=True)
    sofa = read_task(source, "sofa003", guide=False)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "pdf.fonttype": 42,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK,
        "ytick.color": INK, "axes.titlecolor": INK,
    })
    fig = plt.figure(figsize=(7.15, 4.42))
    layout = fig.add_gridspec(2, 2, left=.13, right=.98, bottom=.11, top=.89,
                              hspace=.66, wspace=.35)
    carry_panel(fig.add_subplot(layout[0, 0]), carry)
    # Contact timing shares its cell with a right-aligned outcome column.
    timing_layout = layout[0, 1].subgridspec(1, 2, width_ratios=(3.15, 1), wspace=0)
    timing_panel(fig.add_subplot(timing_layout[0, 0]), soccer)
    shot_panel(fig.add_subplot(layout[1, 0]), soccer)
    sofa_panel(fig.add_subplot(layout[1, 1]), sofa)
    fig.savefig(destination, bbox_inches="tight", pad_inches=.035)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=PAPER / "build/interaction_eval")
    parser.add_argument("--out", type=Path, default=PAPER / "figures/mira_appendix_outcomes.pdf")
    args = parser.parse_args()
    plot(args.source, args.out)
