"""Plot the paired Backflip sensitivity probe from its measured JSON."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAPER = Path(__file__).resolve().parents[2]
MODELS = (("mira", "MIRA", "#0F766E"),
          ("no_diagonal", "No diagonal normalization", "#B91C1C"))


def plot_main_contrast(source: Path, destination: Path) -> None:
    models = json.loads(source.read_text())["models"]
    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(3.43, 1.44))
    fig.subplots_adjust(left=.24, right=.97, bottom=.30, top=.76)
    for (key, label, color), dy, marker in zip(MODELS, (-.14, .14), ("o", "s")):
        model = models[key]
        for j, entry in enumerate((model, model["counterfactual_common_anchor"])):
            q = entry["radial_contrast_0_8_to_1_2"]["absolute_reward_drop"]
            median = q["median"]
            ax.errorbar(median, j + dy,
                        xerr=[[median - q["p25"]], [q["p75"] - median]],
                        color=color, fmt=marker, ms=4, lw=1.4, capsize=2,
                        label=label if j == 0 else None)
    ax.set(xscale="log", xlim=(4e-7, .40), ylim=(1.43, -.43),
           yticks=(0, 1), yticklabels=("Trained\nanchors", "Shared\nanchor"),
           xticks=(1e-6, 1e-4, 1e-2), xlabel="Paired reward drop")
    ax.minorticks_off()
    ax.axhline(.5, color=".88", lw=.55)
    ax.grid(axis="x", color=".86", lw=.55)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(".7")
    ax.tick_params(axis="both", length=0)
    fig.legend(loc="upper center", bbox_to_anchor=(.55, 1.0), ncol=2,
               frameon=False, columnspacing=.85, handletextpad=.35)
    fig.savefig(destination)
    plt.close(fig)


def plot(source: Path, destination: Path, *, with_anchor: bool = False,
         column: bool = False) -> None:
    data = json.loads(source.read_text())
    threshold = data["protocol"]["reward_analysis_threshold"]
    plt.rcParams.update({"figure.dpi": 140, "font.size": 8 if column else 9, "pdf.fonttype": 42})
    contrast = None
    if with_anchor:
        figure = plt.figure(figsize=(3.43, 2.98) if column else (7.125, 3.12),
                            layout="constrained")
        rows = figure.add_gridspec(2, 2, height_ratios=(1.8, 1))
        axes = [figure.add_subplot(rows[0, i]) for i in range(2)]
        contrast = figure.add_subplot(rows[1, :])
    else:
        figure, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), sharex=True,
                                   constrained_layout=True)
    for (key, label, color), marker, style in zip(MODELS, ("o", "D"), ("-", "--")):
        curve = data["models"][key]["radial_curve"]
        alpha = [row["alpha"] for row in curve]
        for ax, name in zip(axes, ("score", "reward")):
            stats = [row[name] for row in curve]
            ax.fill_between(alpha, [row["p25"] for row in stats],
                            [row["p75"] for row in stats], color=color, alpha=0.16)
            ax.plot(alpha, [row["median"] for row in stats], color=color, marker=marker,
                    ls=style, lw=1.9 if key == "mira" else 1.5, ms=3, label=label)
    for ax in axes:
        ax.axvline(1, color="0.55", lw=0.8, ls=":")
        ax.set(xlabel=r"Error multiplier $\alpha$", xlim=(-0.025, 1.425),
               xticks=[0, .6, 1, 1.4] if column else [0, .6, .8, 1, 1.2, 1.4])
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="0.89", lw=0.5)
    axes[0].set(title="Pre-sigmoid output", ylabel=r"$-f_\theta(\alpha\mathbf{z})$")
    if column:
        handles, _ = axes[0].get_legend_handles_labels()
        contrast.legend(handles, ("MIRA", "No diag. norm."), frameon=False,
                        fontsize=7.6, ncol=2, loc="lower center",
                        bbox_to_anchor=(.5, 1.0), columnspacing=1.1)
    else:
        axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    axes[1].set(title="Imitation reward", ylabel=r"$r(\alpha\mathbf{z})$", yscale="log")
    axes[1].axhline(threshold, color="0.55", lw=0.8, ls="--")
    axes[1].text(0.025, threshold * 0.65, "Reward = 0.01", fontsize=7, color="0.35",
                 va="top")
    if contrast is not None:
        for offset, (key, _, color), marker in zip((-.14, .14), MODELS, ("o", "D")):
            model = data["models"][key]
            for j, entry in enumerate((model, model["counterfactual_common_anchor"])):
                q = entry["radial_contrast_0_8_to_1_2"]["absolute_reward_drop"]
                x = q["median"]
                contrast.errorbar(x, j+offset,
                                  xerr=[[x-q["p25"]], [q["p75"]-x]],
                                  color=color, fmt=marker, ms=4.2, lw=1.7, capsize=2.3)
        contrast.set(yticks=[0, 1], yticklabels=["Trained outputs", "Both set to zero"],
                     ylim=(1.45, -.45), xscale="log",
                     xlabel=r"Paired reward drop $r(0.8\mathbf{z})-r(1.2\mathbf{z})$")
        contrast.spines[["top", "right", "left"]].set_visible(False)
        contrast.tick_params(axis="y", length=0)
        contrast.grid(axis="x", color="0.89", lw=.55)
    figure.savefig(destination, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        default=PAPER / "results/backflip_shared_replay_sensitivity.json")
    parser.add_argument("--out", type=Path,
                        default=PAPER / "figures/mira_backflip_shared_replay_sensitivity.pdf")
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--with-anchor", action="store_true")
    variants.add_argument("--main-contrast", action="store_true")
    parser.add_argument("--column", action="store_true", help="Use a one-column full probe layout.")
    args = parser.parse_args()
    if args.main_contrast:
        plot_main_contrast(args.input, args.out)
    else:
        plot(args.input, args.out, with_anchor=args.with_anchor or args.column, column=args.column)
