"""Plot best-baseline error reductions for the matched root-push sweep."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

PAPER = Path(__file__).resolve().parents[2]
METRICS = {
    "root_pos_err": "Root\nposition",
    "root_rot_err": "Root\nrotation",
    "body_pos_err": "Body\nposition",
    "body_rot_err": "Body\nrotation",
    "dof_vel_err": "Joint\nvelocity",
    "root_vel_err": "Root linear\nvelocity",
    "root_ang_vel_err": "Root angular\nvelocity",
}


def main():
    data = json.loads((PAPER / "results/mira_randomized_root_pushes.json").read_text())
    if not data["protocol"]["complete"]:
        raise ValueError("Expected the complete four-motion benchmark")
    forces = data["protocol"]["force_levels_n"]
    macro = data["macro_by_force"]
    if any(str(force) not in macro for force in forces):
        raise ValueError("Cannot plot a partial force sweep")
    values = np.array([[macro[str(force)]["mira_pct_lower_than_best_baseline"][error]
                        for error in METRICS] for force in forces])
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite force results")
    colors = LinearSegmentedColormap.from_list(
        "tracking_gain", ["#bc5c42", "#fcfaf7", "#b9ddd7", "#0f766e"])
    # Center the no-difference color at zero, and include negative values
    # if subsequent test runs show that another method has lower error.
    low, high = min(-1, values.min()), max(1, values.max())
    norm = matplotlib.colors.TwoSlopeNorm(vmin=low, vcenter=0, vmax=high)
    fig, ax = plt.subplots(figsize=(7.12, 2.33))
    fig.subplots_adjust(left=.095, right=.993, top=.746, bottom=.12)
    nrows, ncols = values.shape
    for i in range(nrows):
        for j in range(ncols):
            v = values[i, j]
            rgba = colors(norm(v))
            ax.add_patch(plt.Rectangle((j+.04, i+.055), .92, .89,
                                       facecolor=rgba, edgecolor="white", linewidth=.5))
            luminance = .2126 * rgba[0] + .7152 * rgba[1] + .0722 * rgba[2]
            ax.text(j+.5, i+.5, f"{v:+.1f}%", ha="center", va="center",
                    size=8.4, color="#24373d" if luminance > .58 else "white")
    ax.set_xlim(0, ncols)
    ax.set_ylim(nrows, 0)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labeltop=True, labelbottom=False)
    ax.set_xticks(np.arange(ncols)+.5, METRICS.values(), fontsize=8.4)
    ax.set_yticks(np.arange(nrows)+.5, [f"{f} N" for f in forces], fontsize=8.4)
    fig.text(.095, .961, "MIRA error reduction relative to the lowest baseline error",
             fontsize=10, weight="bold", color="#24373d", va="top")
    fig.savefig(PAPER / "figures/mira_randomized_root_pushes.pdf",
                metadata={"Title": "Tracking after paired pelvis pushes", "CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
