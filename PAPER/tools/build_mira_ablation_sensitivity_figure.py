#!/usr/bin/env python3
"""Build unified Fig. 4: Backflip structural ablations (a) and discriminator sensitivity (b)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
import numpy as np


PAPER = Path(__file__).resolve().parents[1]
FIGURES = PAPER / "figures"
OUTPUT_PDF = FIGURES / "mira_ablation_sensitivity.pdf"
OUTPUT_PNG = FIGURES / "mira_ablation_sensitivity.png"

WIDTH, HEIGHT = 7.125, 3.05
INK, MUTED, GRID, SUBTLE_BG = "#0F172A", "#475569", "#E2E8F0", "#F8FAFC"
TEAL = "#0F766E"
SLATE = "#64748B"
AMBER = "#D97706"
CRIMSON = "#DC2626"

METRICS = (
    "Root position",
    "Root rotation",
    "Body position",
    "Body rotation",
    "Joint velocity",
    "Root linear vel.",
    "Root angular vel.",
)


def build_figure() -> None:
    ablations = json.loads((PAPER / "generated/mira_supplement_results.json").read_text())["ablations"]
    sens = json.loads((PAPER / "results/backflip_shared_replay_sensitivity.json").read_text())
    threshold = sens["protocol"]["reward_analysis_threshold"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 7.8,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#94A3B8",
        "axes.axisbelow": True,
        "axes.labelcolor": INK,
        "axes.linewidth": 0.60,
        "grid.color": GRID,
        "grid.linewidth": 0.55,
        "xtick.major.size": 2.3,
        "ytick.major.size": 2.3,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "savefig.facecolor": "white",
    })

    fig = plt.figure(figsize=(WIDTH, HEIGHT), facecolor="white")

    # Section headers
    fig.text(0.012, 0.972, "(a) Backflip structural ablation error reductions",
             va="top", ha="left", fontsize=8.8, weight="bold", color=INK)
    fig.text(0.520, 0.972, "(b) Shared-replay discriminator sensitivity",
             va="top", ha="left", fontsize=8.8, weight="bold", color=INK)

    # Vertical separator
    fig.add_artist(Line2D([0.502, 0.502], [0.05, 0.965], transform=fig.transFigure,
                          color=GRID, linewidth=0.85))

    # ------------------------------------------------------------------
    # Panel (a): Backflip horizontal grouped bars
    # ------------------------------------------------------------------
    ax_bar = fig.add_axes([0.145, 0.140, 0.335, 0.655])
    keys = ("signed", "no_sqrt", "no_b")
    windows = {"signed": "60", "no_sqrt": "60", "no_b": "26"}
    colors = {"signed": SLATE, "no_sqrt": AMBER, "no_b": CRIMSON}
    labels = ("Signed (60)", r"No $\sqrt{d_g}$ (60)", "No diag. (26)")

    y = np.arange(len(METRICS))
    # Subtle alternating row backgrounds
    for row in range(len(METRICS)):
        if row % 2 == 1:
            ax_bar.axhspan(row - 0.48, row + 0.48, color=SUBTLE_BG, zorder=0)

    bar_h = 0.255
    for offset, key in zip((-bar_h, 0.0, bar_h), keys):
        w = windows[key]
        base = np.asarray(ablations["mira"]["windows"][w], dtype=float)
        variant = np.asarray(ablations[key]["windows"][w], dtype=float)
        reduction = 100.0 * (1.0 - base / variant)
        ax_bar.barh(y + offset, reduction, height=bar_h * 0.80,
                    color=colors[key], edgecolor="none", zorder=3)
        for row_y, gain in zip(y + offset, reduction):
            ax_bar.text(gain + 1.4, row_y, f"{gain:+.1f}%",
                        color=INK, fontsize=6.1, va="center", ha="left", zorder=4)

    ax_bar.set_yticks(y, METRICS)
    ax_bar.tick_params(axis="y", length=0, pad=4, labelsize=7.3, colors=INK)
    ax_bar.tick_params(axis="x", labelsize=7.0, pad=2.5)
    ax_bar.set(xlim=(0, 102), ylim=(6.55, -0.55), xticks=(0, 20, 40, 60, 80))
    ax_bar.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax_bar.spines["left"].set(color="#94A3B8", linewidth=0.7)
    ax_bar.grid(axis="x", color=GRID, linewidth=0.55)
    ax_bar.set_xlabel("MIRA error reduction vs. ablated variant (%)",
                      fontsize=7.4, labelpad=3.5, color=INK)

    leg_a = fig.legend(
        handles=[Patch(facecolor=colors[k], edgecolor="none", label=lbl) for k, lbl in zip(keys, labels)],
        loc="upper center", bbox_to_anchor=(0.250, 0.908), ncol=3,
        frameon=True, fancybox=True, facecolor=SUBTLE_BG, edgecolor=GRID,
        fontsize=6.9, handlelength=1.05, handletextpad=0.38, columnspacing=0.85, borderpad=0.28,
    )
    leg_a.get_frame().set_linewidth(0.65)

    # ------------------------------------------------------------------
    # Panel (b): Shared-replay sensitivity (2 top curves + 1 bottom drop)
    # ------------------------------------------------------------------
    models_spec = (
        ("mira", "MIRA", TEAL, "o", "-"),
        ("no_diagonal", "No diagonal norm.", CRIMSON, "D", "--"),
    )

    ax_score = fig.add_axes([0.585, 0.475, 0.165, 0.285])
    ax_rew = fig.add_axes([0.818, 0.475, 0.165, 0.285])
    ax_drop = fig.add_axes([0.635, 0.140, 0.348, 0.205])

    for key, label, color, marker, style in models_spec:
        curve = sens["models"][key]["radial_curve"]
        alpha = [row["alpha"] for row in curve]
        for ax, metric_name in ((ax_score, "score"), (ax_rew, "reward")):
            stats = [row[metric_name] for row in curve]
            ax.fill_between(alpha, [r["p25"] for r in stats], [r["p75"] for r in stats],
                            color=color, alpha=0.14, zorder=2)
            ax.plot(alpha, [r["median"] for r in stats], color=color, marker=marker,
                    linestyle=style, linewidth=1.75 if key == "mira" else 1.4,
                    markersize=3.1, markeredgecolor="white", markeredgewidth=0.35,
                    zorder=4 if key == "mira" else 3)

    for ax in (ax_score, ax_rew):
        ax.axvline(1.0, color="#94A3B8", linewidth=0.75, linestyle=":", zorder=1)
        ax.set(xlim=(-0.04, 1.44), xticks=(0.0, 0.6, 1.0, 1.4))
        ax.set_xlabel(r"Error multiplier $\alpha$", fontsize=7.1, labelpad=2.0, color=INK)
        ax.tick_params(axis="both", labelsize=6.8, pad=2.0)
        ax.grid(axis="y", color=GRID, linewidth=0.55)

    ax_score.set_title("Pre-sigmoid output", fontsize=7.7, weight="bold", color=INK, pad=4.0)
    ax_score.set_ylabel(r"$-f_\theta(\alpha\mathbf{z})$", fontsize=7.3, labelpad=1.5)

    ax_rew.set_title("Imitation reward", fontsize=7.7, weight="bold", color=INK, pad=4.0)
    ax_rew.set_ylabel(r"$r(\alpha\mathbf{z})$", fontsize=7.3, labelpad=1.5)
    ax_rew.set_yscale("log")
    ax_rew.set_ylim(2e-9, 1.5e1)
    ax_rew.set_yticks((1e-8, 1e-5, 1e-2, 1e1))
    ax_rew.axhline(threshold, color="#64748B", linewidth=0.75, linestyle="--", zorder=2)
    # Place cleanly in open right whitespace ABOVE threshold (red curve is at 1e-6, green at 0.3)
    ax_rew.text(1.40, threshold * 1.9, r"$r = 0.01$", fontsize=6.4, color=MUTED,
                ha="right", va="bottom",
                bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.85))

    # Legend for Panel (b), horizontally aligned with Panel (a) legend
    handles_b = [
        Line2D([], [], color=color, marker=marker, linestyle=style,
               linewidth=1.75 if key == "mira" else 1.4, markersize=3.8,
               markeredgecolor="white", markeredgewidth=0.35, label=label)
        for key, label, color, marker, style in models_spec
    ]
    leg_b = fig.legend(
        handles=handles_b, loc="upper center", bbox_to_anchor=(0.760, 0.908), ncol=2,
        frameon=True, fancybox=True, facecolor=SUBTLE_BG, edgecolor=GRID,
        fontsize=6.9, handlelength=1.65, handletextpad=0.42, columnspacing=1.25, borderpad=0.28,
    )
    leg_b.get_frame().set_linewidth(0.65)

    # Bottom contrast panel with ratio callouts
    ratios = []
    for row_idx, entry_key in enumerate((None, "counterfactual_common_anchor")):
        meds = {}
        for offset, (key, _, color, marker, _) in zip((-0.15, 0.15), models_spec):
            model = sens["models"][key]
            entry = model if entry_key is None else model[entry_key]
            q = entry["radial_contrast_0_8_to_1_2"]["absolute_reward_drop"]
            x = q["median"]
            meds[key] = x
            ax_drop.errorbar(
                x, row_idx + offset,
                xerr=[[max(0.0, x - q["p25"])], [max(0.0, q["p75"] - x)]],
                color=color, fmt=marker, markersize=4.3, linewidth=1.6,
                capsize=2.4, markeredgecolor="white", markeredgewidth=0.4, zorder=4,
            )
        ratios.append((row_idx, meds["mira"] / meds["no_diagonal"], meds["no_diagonal"], meds["mira"]))

    ax_drop.axhline(0.5, color=GRID, linewidth=0.65)
    ax_drop.set(
        yticks=(0, 1), yticklabels=("Trained\nanchors", "Zero-\naligned"),
        ylim=(1.45, -0.48), xscale="log", xlim=(3.5e-7, 0.45),
        xticks=(1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1),
    )
    ax_drop.set_xlabel(r"Paired reward drop $r(0.8\mathbf{z}) - r(1.2\mathbf{z})$",
                       fontsize=7.3, labelpad=3.0, color=INK)
    ax_drop.spines["left"].set_visible(False)
    ax_drop.tick_params(axis="y", length=0, pad=4, labelsize=7.0, colors=INK)
    ax_drop.tick_params(axis="x", labelsize=6.8, pad=2.2)
    ax_drop.grid(axis="x", color=GRID, linewidth=0.55)
    ax_drop.minorticks_off()

    # Crisp ratio badges positioned cleanly in open gap
    badge_positions = [(0, 0.028, -0.15, "173×"), (1, 0.0045, 0.05, "5,800×")]
    for row_idx, x_pos, y_off, txt in badge_positions:
        ax_drop.text(x_pos, row_idx + y_off,
                     txt, fontsize=6.5, weight="bold", color=TEAL,
                     ha="center", va="center",
                     bbox=dict(boxstyle="round,pad=0.15,rounding_size=0.14",
                               facecolor="#E6F4F1", edgecolor="#99D6CE", linewidth=0.55),
                     zorder=5)

    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PDF, metadata={"Title": "MIRA Backflip ablations and discriminator sensitivity", "CreationDate": None})
    fig.savefig(OUTPUT_PNG, dpi=220)
    plt.close(fig)
    print(f"Saved {OUTPUT_PDF} and {OUTPUT_PNG}")


if __name__ == "__main__":
    build_figure()
