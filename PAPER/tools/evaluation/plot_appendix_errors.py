#!/usr/bin/env python3
"""Draw ERR-only views from matched appendix windows."""
from __future__ import annotations

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np

from build_mira_precision import COLS, METHODS, PAPER, data_by_motion
from plot_mira_phase_ablation import plot_phase

MOTIONS = {"sofa003": "Sofa Sit", "carry_box": "Box Carry",
           "soccer_cmu_10_02": "Soccer", "drop_turn3329": "Jump Down",
           "platform20": "Turning Run"}
METRICS = ("Root position", "Root rotation", "Body position", "Body rotation",
           "Joint velocity", "Root linear velocity", "Root angular velocity")
FIGS = PAPER / "figures"
INK = "#272727"
MID = "#696969"
GRID = "#dedede"


def clean(ax):
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.tick_params(length=0, colors=INK)
    ax.set_axisbelow(True)


def nominal_map():
    """Compare each published motion/metric cell with its strongest baseline."""
    from build_appendix_nominal import results

    records, _ = results()
    means = np.array([[records[motion][method][0] for method in METHODS] for motion in MOTIONS])
    winner = means[:, 1:].argmin(axis=1) + 1
    best = np.take_along_axis(means, winner[:, None, :], axis=1)[:, 0, :]
    gain = 100 * (1 - means[:, 0] / best)

    cols = ("Root\nposition", "Root\nrotation", "Body\nposition", "Body\nrotation",
            "Joint\nvelocity", "Root linear\nvelocity", "Root angular\nvelocity")
    fig = plt.figure(figsize=(7.05, 3.25))
    ax = fig.add_axes((.150, .177, .845, .651))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "tracking_error", ["#934015", "#e4ad89", "#f8f6f2", "#a8ced9", "#175468"])
    limit = 10 * np.ceil(np.abs(gain).max() / 10)
    grid = ax.pcolormesh(gain, cmap=cmap, vmin=-limit, vmax=limit,
                         edgecolors="white", linewidth=1.3)
    clean(ax)
    ax.set_xticks(np.arange(len(cols)) + .5, cols, fontsize=8.7)
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", pad=6)
    ax.set_yticks(np.arange(len(MOTIONS)) + .5, MOTIONS.values(), fontsize=8.7)
    ax.tick_params(axis="y", pad=7)
    ax.invert_yaxis()
    for (i, j), value in np.ndenumerate(gain):
        color = grid.cmap(grid.norm(value))[:3]
        srgb = np.asarray(color)
        rgb = np.where(srgb <= .04045, srgb / 12.92, ((srgb + .055) / 1.055) ** 2.4)
        ink = "white" if rgb @ [.2126, .7152, .0722] < .20 else INK
        ax.text(j+.5, i+.40, f"{value:+.1f}%", ha="center", va="center",
                fontsize=9.7, weight="bold", color=ink)
        ax.text(j+.5, i+.72, METHODS[winner[i, j]], ha="center", va="center",
                fontsize=7.3, color=ink)
    cax = fig.add_axes((.337, .078, .46, .037))
    ticks = np.linspace(-limit, limit, 5)
    colorbar = fig.colorbar(grid, cax=cax, orientation="horizontal", ticks=ticks)
    colorbar.ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    colorbar.ax.tick_params(length=2, labelsize=7.2, colors=INK)
    colorbar.outline.set_visible(False)
    fig.text(.325, .097, "Higher MIRA ERR", ha="right", va="center", fontsize=7.8, color=INK)
    fig.text(.808, .097, "Lower MIRA ERR", ha="left", va="center", fontsize=7.8, color=INK)
    fig.savefig(FIGS / "mira_appendix_motion_error_map.pdf")
    plt.close(fig)


def summary(rows):
    m = np.stack([x.mean(1) for _, x in rows]).mean(0)
    winner = m[1:].argmin(axis=0) + 1
    best_baseline = m[winner, np.arange(len(COLS))]
    improvement = 100 * (1 - m[0] / best_baseline)
    fig, ax = plt.subplots(figsize=(7.05, 3.06), layout="constrained")
    y = np.arange(7)
    clean(ax)
    ax.barh(y, improvement, height=.55, color="#494949")
    ax.set(yticks=y, yticklabels=METRICS, xlim=(0, 48), ylim=(6.65, -.7),
           xlabel="Lower mean error than the strongest baseline in each column")
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_xticks((0, 10, 20, 30, 40))
    ax.grid(axis="x", color=GRID, linewidth=.6)
    for i, p in enumerate(improvement):
        ax.text(p+.8, i, f"{p:.1f}%", va="center", fontsize=8.8)
    fig.savefig(FIGS / "mira_appendix_mean_errors.pdf")
    return dict(methods=list(METHODS), columns=list(COLS), mean_error=m.tolist(),
                relative_gain_vs_best_baseline_pct=improvement.tolist(),
                best_baseline=[METHODS[w] for w in winner])


def profile(rows):
    """Draw absolute ERR by reference quarter on the same five-motion sample."""
    per_motion = {}
    phase_arrays = []
    for motion, data in rows:
        means = np.stack([x.mean(1) for x in np.array_split(data, 4, axis=1)], axis=1)
        phase_arrays.append(means)
        per_motion[motion] = {"steps": data.shape[1], "phase_means": dict(zip(METHODS, means.tolist()))}
    macro = np.stack(phase_arrays).mean(axis=0)
    counts = (macro[0] < macro[1:].min(axis=0)).sum(axis=1)
    aggregate = {"methods": list(METHODS), "columns": list(COLS),
                 "same_weight_per_motion": True,
                 "phase_means": dict(zip(METHODS, macro.tolist())),
                 "mira_lowest_ERR_metrics_per_quarter": counts.tolist(),
                 "mira_lowest_ERR_metrics_by_held_out_motion": {}}
    phase_values = np.stack(phase_arrays)
    for i, (motion, _) in enumerate(rows):
        held_out = np.delete(phase_values, i, axis=0).mean(axis=0)
        ranking = (held_out[0] < held_out[1:].min(axis=0)).sum(axis=1)
        aggregate["mira_lowest_ERR_metrics_by_held_out_motion"][motion] = ranking.tolist()
    plot_phase(aggregate)
    return per_motion, aggregate


def tail_metrics(trials):
    quantiles = (.90, .95, .99)
    gains, quantile_means = [], {}
    for q in quantiles:
        each = np.stack([np.quantile(x.reshape(len(METHODS), -1, len(COLS)), q, axis=1)
                         for _, x in trials])
        mean = each.mean(axis=0)
        best = mean[1:].argmin(axis=0) + 1
        gain = 100 * (1 - mean[0] / mean[best, np.arange(len(COLS))])
        quantile_means[f"P{100*q:.0f}"] = {
            "means": dict(zip(METHODS, mean.tolist())),
            "mira_gain_vs_best_baseline_pct": gain.tolist(),
            "best_baseline": [METHODS[i] for i in best],
            "per_motion": {motion: dict(zip(METHODS, e.tolist()))
                           for (motion, _), e in zip(trials, each)},
        }
        gains.append(gain)
    fig, axes = plt.subplots(1, 3, figsize=(7.05, 4.54), sharey=True, layout="constrained",
                             gridspec_kw={"wspace": .07})
    y = np.arange(len(METRICS))
    for ax, q, values in zip(axes, quantiles, gains):
        clean(ax)
        ax.set_title(f"P{q*100:.0f}", loc="left", fontsize=10.5, weight="bold", pad=8)
        ax.set(xlim=(-23, 61), ylim=(6.6, -.6), xticks=(-20, 0, 20, 40, 60))
        ax.axvline(0, color="#636363", lw=.75)
        ax.grid(axis="x", color=GRID, lw=.55)
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.tick_params(axis="x", labelsize=8)
        for i, value in enumerate(values):
            is_lower = value >= 0
            ax.barh(i, value, height=.48, facecolor=INK if is_lower else "white",
                    edgecolor=INK, linewidth=.75)
            ax.text(value+1.4 if is_lower else 1.4, i, f"{value:+.1f}%",
                    ha="left", va="center", fontsize=7.8, color=INK)
    axes[0].set_yticks(y, METRICS)
    fig.supxlabel("MIRA error reduction relative to the lowest baseline error", fontsize=9)
    fig.savefig(FIGS / "mira_appendix_tail_errors.pdf")
    plt.close(fig)
    return quantile_means


def ablation():
    variants = ("mira", "signed", "no_sqrt", "no_b")
    labels = ("MIRA", "Signed weights", r"No $\sqrt{d_g}$ scaling", "No diagonal scaling")
    styles = (("o", "#202020", "#202020"), ("s", "white", "#606060"),
              ("^", "#9a9a9a", "#525252"), ("D", "white", "#353535"))
    data = []
    for variant in variants:
        path = PAPER / "build/appendix_backflip_eval" / variant / "timeseries.npz"
        with np.load(path) as z:
            window = 26
            assert tuple(z["tracking_error_names"][:7]) == COLS
            assert z["alive"][:window].shape == (window, 256) and z["alive"][:window].all()
            e = z["tracking_error"][:window, :, :7].mean(axis=1, dtype=np.float64)
        data.append(np.stack([part.mean(axis=0) for part in np.array_split(e, 4)]))
    series = np.stack(data)
    time_labels = ["1–7", "8–14", "15–20", "21–26"]
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 3.08), layout="constrained")
    fig.get_layout_engine().set(rect=(0, 0.05, 1, .84))
    for ax, j, factor, title in (
        (axes[0], 1, 180/np.pi, "Root rotation ERR [deg]"),
        (axes[1], 6, 1.0, "Root angular velocity ERR [rad/s]"),
    ):
        clean(ax)
        ax.grid(axis="y", color=GRID, lw=.60)
        ax.set(xticks=range(4), xticklabels=time_labels, xlim=(-.4, 3.4),
               ylim=(0, float(series[:, :, j].max()*factor) * 1.12))
        ax.set_xlabel("Control steps", fontsize=8.5)
        ax.set_title(title, loc="left", fontsize=10, weight="bold", pad=7)
        for offset, values, (marker, fill, edge) in zip((-.23, -.075, .075, .23), series, styles):
            ax.scatter(np.arange(4)+offset, values[:, j]*factor, s=34,
                       marker=marker, facecolors=fill, edgecolors=edge,
                       linewidths=1, zorder=3)
    legend = [Line2D([], [], color=edge, marker=marker, markerfacecolor=fill,
                     markeredgewidth=1, linestyle="none", markersize=5.5, label=label)
              for label, (marker, fill, edge) in zip(labels, styles)]
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(.51, .991), ncol=4,
               frameon=False, fontsize=8.5, columnspacing=1.4, handletextpad=.35)
    fig.savefig(FIGS / "mira_appendix_ablation_intervals.pdf")
    plt.close(fig)
    return {
        "columns": COLS, "steps_1_based": [[1, 7], [8, 14], [15, 20], [21, 26]],
        "interval_means": dict(zip(variants, series.tolist())),
    }


def tail_table(tail):
    words = [
        r"\begin{apptable}",
        r"\caption{Absolute tracking errors at P90 and P95, averaged over the five matched motions.}",
        r"\label{tab:app_tail_err}",
        r"\renewcommand{\arraystretch}{1.14}\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrr@{}}",
        r"\toprule",
        r"& \multicolumn{2}{c}{Root pose} & \multicolumn{2}{c}{Body pose}",
        r"& \multicolumn{3}{c}{Velocity} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-8}",
        r"Method & Pos. [m] & Rot. [rad] & Pos. [m] & Rot. [rad]",
        r"& Joint [rad/s] & Root [m/s] & Root ang. [rad/s] \\",
    ]
    for percentile in ('P90', 'P95'):
        means = tail[percentile]["means"]
        best = [min(values) for values in zip(*means.values())]
        words.extend([r"\midrule", rf"\multicolumn{{8}}{{@{{}}l}}{{\textbf{{{percentile}}}}} \\"])
        for method in ("AMP", "DeepMimic", "ADD", "MIRA"):
            vals = [
                rf"\textbf{{{value:.5f}}}" if value == low else f"{value:.5f}"
                for value, low in zip(means[method], best)
            ]
            words.append(" & ".join((method, *vals)) + r" \\")
    words += [r"\bottomrule\end{tabular*}", r"\end{apptable}", ""]
    (PAPER / "generated/mira_appendix_tail_err.tex").write_text("\n".join(words))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nominal-map-only", action="store_true",
                        help="Draw the per-motion map from the published nominal results.")
    args = parser.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42})
    if args.nominal_map_only:
        nominal_map()
        return
    trials = list(data_by_motion(retain_trials=True))
    rows = [(motion, x.mean(axis=2)) for motion, x in trials]
    per_motion_phases, phase_macro = profile(rows)
    tail = tail_metrics(trials)
    tail_table(tail)
    report = {"nominal_five_motion_macro": summary(rows),
              "nominal_phase_errors": per_motion_phases, "nominal_phase_macro": phase_macro,
              "instantaneous_error_quantiles": tail, "backflip_common_prefix": ablation()}
    (PAPER / "results/appendix_tracking_errors.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
