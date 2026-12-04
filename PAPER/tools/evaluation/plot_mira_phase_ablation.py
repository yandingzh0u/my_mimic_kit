#!/usr/bin/env python3
"""Render motion quarters and Backflip ablations from the measured paper reports."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np


PAPER = Path(__file__).resolve().parents[2]
FIGURES = PAPER / "figures"
INK = "#202931"
MUTED = "#53606b"
GRID = "#dfe6e8"
TEAL = "#0f766e"
COLUMNS = (
    "root_pos_err", "root_rot_err", "body_pos_err", "body_rot_err",
    "dof_vel_err", "root_vel_err", "root_ang_vel_err",
)
METRICS = (
    "Root position", "Root rotation", "Body position", "Body rotation",
    "Joint velocity", "Root linear velocity", "Root angular velocity",
)
METHODS = {
    "MIRA": (TEAL, "-", "o"),
    "ADD": ("#c25e00", "--", "s"),
    "DeepMimic": ("#3b6998", "-.", "^"),
    "AMP": ("#6b7280", ":", "D"),
}
VARIANTS = {
    "mira": ("MIRA", TEAL, "-", "o"),
    "signed": ("Signed weights", "#6b7280", "--", "s"),
    "no_sqrt": (r"No $\sqrt{d_g}$ scaling", "#bf6604", "--", "^"),
    "no_b": ("No diagonal normalization", "#b91c1c", "-", "D"),
}


def _axes(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set(color=GRID, linewidth=.65)
    ax.tick_params(axis="both", length=0, pad=3, colors=MUTED, labelsize=8)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=.55)


def _line(ax, x, y, style, *, mira=False):
    color, dash, marker = style
    ax.plot(x, y, color=color, linestyle=dash, marker=marker, linewidth=1.7 if mira else 1.1,
            markersize=3.6 if mira else 3.0, markeredgewidth=.65,
            markerfacecolor=color if mira else "white", zorder=4 if mira else 3)


def _legend_line(label, style, *, mira=False):
    color, dash, marker = style
    return Line2D([], [], color=color, linestyle=dash, marker=marker, label=label,
                  linewidth=1.7 if mira else 1.1, markersize=4.0,
                  markeredgewidth=.65, markerfacecolor=color if mira else "white")


def _save(fig, output, title):
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, metadata={"Title": title, "CreationDate": None})
    plt.close(fig)


def plot_phase(data, output=FIGURES / "mira_appendix_phase_errors.pdf"):
    if tuple(data["columns"]) != COLUMNS or not data["same_weight_per_motion"]:
        raise ValueError("Expected seven tracking errors and equal weights per motion")
    means = np.asarray([data["phase_means"][m] for m in METHODS])
    counts = (means[0] < means[1:].min(axis=0)).sum(axis=1)
    if not np.array_equal(counts, data["mira_lowest_ERR_metrics_per_quarter"]):
        raise ValueError("Quarter winner counts do not match the recorded means")

    units = ("cm", "deg", "cm", "deg", "rad/s", "cm/s", "rad/s")
    factors = (100, 180 / np.pi, 100, 180 / np.pi, 1, 100, 1)
    phase = np.arange(4)
    with plt.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42}):
        fig, axes = plt.subplots(2, 4, figsize=(7.10, 3.80))
        fig.subplots_adjust(left=.060, right=.991, top=.832, bottom=.083, wspace=.37, hspace=.60)
        fig.legend(handles=[_legend_line(name, style, mira=name == "MIRA")
                            for name, style in METHODS.items()], loc="upper center",
                   bbox_to_anchor=(.51, .987), ncol=4, frameon=False, fontsize=9,
                   columnspacing=1.75, handletextpad=.45)
        for i, ax in enumerate(axes.flat):
            _axes(ax)
            ax.set(xticks=phase, xticklabels=("Q1", "Q2", "Q3", "Q4"), xlim=(-.34, 3.34))
            ax.axvspan(1.5, 3.34, color="#eff7f5", zorder=0)
            if i == len(COLUMNS):
                ax.set_title("Metrics led by MIRA", loc="left", fontsize=8.25, weight="bold",
                             color=INK, pad=5)
                ax.set(ylim=(0, 8.45), yticks=(0, 2, 4, 6))
                ax.bar(phase, counts, width=.51, color=TEAL, edgecolor=TEAL, linewidth=.65, zorder=2)
                for x, n in zip(phase, counts):
                    ax.text(x, n + .15, f"{n}/7", color=TEAL, weight="bold", fontsize=8,
                            va="bottom", ha="center")
                continue
            name = {5: "Root linear vel.", 6: "Root angular vel."}.get(i, METRICS[i])
            ax.set_title(f"{name} [{units[i]}]", loc="left", fontsize=8.25, weight="bold", color=INK, pad=5)
            values = means[:, :, i] * factors[i]
            low, high = values.min(), values.max()
            padding = .14 * (high - low)
            ax.set_ylim(max(0, low - padding), high + padding)
            ax.yaxis.set_major_locator(MaxNLocator(4))
            for (method, style), series in zip(METHODS.items(), values):
                _line(ax, phase, series, style, mira=method == "MIRA")
        _save(fig, output, "Tracking errors across four motion quarters")


def plot_backflip_intervals(data, output=FIGURES / "mira_main_ablation_intervals.pdf"):
    if tuple(data["columns"]) != COLUMNS:
        raise ValueError("Unexpected Backflip tracking error order")
    intervals = data["steps_1_based"]
    x = np.arange(len(intervals))
    labels = [f"{first}–{last}" for first, last in intervals]
    means = np.asarray([data["interval_means"][k] for k in VARIANTS])
    panels = ((1, 180 / np.pi, "Root rotation [deg]", (0, 5, 10, 15), 19),
              (6, 1, "Root ang. vel. [rad/s]", (0, 1, 2, 3), 3.2))
    with plt.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42}):
        fig, axes = plt.subplots(1, 2, figsize=(3.43, 1.98))
        fig.subplots_adjust(left=.10, right=.988, bottom=.22, top=.675, wspace=.30)
        handles = [_legend_line("No diagonal norm." if key == "no_b" else name,
                                (color, dash, marker), mira=key == "mira")
                   for key, (name, color, dash, marker) in VARIANTS.items()]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.512, 1.0), ncol=2,
                   frameon=False, fontsize=8, columnspacing=1.25, handlelength=1.5,
                   handletextpad=.40, labelspacing=.23)
        fig.supxlabel("Control steps", x=.552, y=.027, fontsize=8, color=INK)
        for ax, (i, factor, title, yticks, ymax) in zip(axes, panels):
            _axes(ax)
            ax.set_title(title, loc="left", fontsize=8, weight="bold", color=INK, pad=5)
            ax.set(xticks=x, xticklabels=labels, xlim=(-.10, 3.42), ylim=(0, ymax), yticks=yticks)
            ax.tick_params(axis="x", labelsize=7.6)
            for (key, (_, color, dash, marker)), series in zip(VARIANTS.items(), means[:, :, i] * factor):
                _line(ax, x, series, (color, dash, marker), mira=key == "mira")
            for n, fmt in ((0, ".2f" if factor != 1 else ".3f"),
                           (len(VARIANTS) - 1, ".1f" if factor != 1 else ".2f")):
                value = means[n, -1, i] * factor
                color = list(VARIANTS.values())[n][1]
                ax.annotate(format(value, fmt), xy=(3, value), xytext=(4 if n else 3, 4 if n else 2),
                            textcoords="offset points",
                            color=color, fontsize=7.4, weight="bold", ha="center", va="bottom")
        _save(fig, output, "Backflip root errors on the shared 26-step window")


def plot_ablation_bars(data, output=FIGURES / "mira_appendix_ablation_bars.pdf"):
    keys = ("signed", "no_sqrt", "no_b")
    windows = {"signed": "60", "no_sqrt": "60", "no_b": "26"}
    y = np.arange(len(METRICS))
    with plt.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42}):
        fig, ax = plt.subplots(figsize=(4.25, 4.10))
        fig.subplots_adjust(left=.30, right=.975, bottom=.125, top=.825)
        labels = ("Signed (60 steps)", r"No $\sqrt{d_g}$ (60 steps)", "No diagonal (26 steps)")
        fig.legend(handles=[Patch(facecolor=VARIANTS[key][1], alpha=.86, label=label)
                            for key, label in zip(keys, labels)],
                   loc="upper left", bbox_to_anchor=(.274, 1.002), frameon=False,
                   fontsize=7.9, handlelength=1.2, handletextpad=.48, labelspacing=.28)
        _axes(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, linewidth=.55)
        ax.axvline(0, color="#728088", linewidth=.8, zorder=2)
        ax.set(xticks=(0, 20, 40, 60, 80), xlim=(0, 98), ylim=(6.58, -.58))
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        for sep in y[:-1] + .5:
            ax.axhline(sep, color=GRID, linewidth=.45, zorder=0)
        height = .275
        for offset, key in zip((-height, 0, height), keys):
            window = windows[key]
            base = np.asarray(data["mira"]["windows"][window])
            variant = np.asarray(data[key]["windows"][window])
            reduction = 100 * (1 - base / variant)
            color = VARIANTS[key][1]
            ax.barh(y + offset, reduction, height=height * .76, color=color, alpha=.86, zorder=3)
            for row, gain in zip(y + offset, reduction):
                ax.text(gain + (1.2 if gain >= 0 else -1.2), row, f"{gain:+.1f}%",
                        color=INK, fontsize=6.4, va="center", ha="left" if gain >= 0 else "right")
        ax.set_yticks(y, METRICS)
        ax.tick_params(axis="y", labelsize=7.6)
        fig.supxlabel("MIRA error reduction relative to each variant (%)", x=.64, y=.035,
                      fontsize=7.9, color=INK)
        _save(fig, output, "Backflip error reductions on pairwise matched windows")


def main():
    errors = json.loads((PAPER / "results/appendix_tracking_errors.json").read_text())
    ablations = json.loads((PAPER / "generated/mira_supplement_results.json").read_text())["ablations"]
    plot_phase(errors["nominal_phase_macro"])
    plot_backflip_intervals(errors["backflip_common_prefix"])
    plot_ablation_bars(ablations)


if __name__ == "__main__":
    main()
