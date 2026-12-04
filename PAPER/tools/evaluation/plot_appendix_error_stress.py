#!/usr/bin/env python3
"""Compare ERR on equal-length windows from the saved test-time rollouts."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


PAPER = Path(__file__).resolve().parents[2]
CHALLENGES = PAPER / "build/appendix_challenges"
SOCCER = PAPER / "build/appendix_soccer_offsets"
METHODS = ("MIRA", "ADD", "DeepMimic", "AMP")
STYLE = {
    "MIRA": ("#147b73", "o"),
    "ADD": ("#a95525", "s"),
    "DeepMimic": ("#516692", "^"),
    "AMP": ("#813b65", "P"),
    "Guide": ("#6b747a", "D"),
}
METRICS = (
    "root_pos_err", "root_rot_err", "body_pos_err", "body_rot_err",
    "dof_vel_err", "root_vel_err", "root_ang_vel_err",
)
PHASE_STEPS = 10
RADII_CM = (0., 1.5, 3., 6., 9.)


def metadata(directory):
    return json.loads((directory / "summary.json").read_text())


def trace(directory):
    with np.load(directory / "timeseries.npz") as data:
        ix = [data["tracking_error_names"].tolist().index(k) for k in METRICS]
        return data["alive"], data["tracking_error"][..., ix]


def shared_end(masks, start):
    lengths = [mask.sum(axis=0) for mask in masks.values()]
    end = min(int(length.min()) for length in lengths)
    if end <= start or not all(mask[start:end].all() for mask in masks.values()):
        raise ValueError(f"No common uninterrupted window from frame {start + 1}")
    return end


def aggregate(errors, start, end, selectors):
    result = {}
    for key, lanes in selectors.items():
        window = errors[start:end, lanes, :]
        if not window.size or not np.isfinite(window).all():
            raise ValueError(f"Incomplete error traces in condition {key}")
        result[key] = dict(zip(METRICS, window.mean((0, 1), dtype=np.float64).tolist()))
    return result


def soccer_errors():
    traces, masks, offsets = {}, {}, None
    for method in (*METHODS, "Guide"):
        directory = SOCCER / ("guide" if method == "Guide" else method)
        record = metadata(directory)
        protocol = record["offset_protocol"]
        assert protocol["train_radius_m"] == .03 and record["control_hz"] == 60
        current = np.asarray(protocol["offsets_m"])
        if offsets is None:
            offsets = current
        np.testing.assert_array_equal(offsets, current)
        with np.load(directory / "trajectories.npz") as data:
            ix = [record["tracking_columns"].index(k) for k in METRICS]
            traces[method] = data["tracking_error"][..., ix]
            masks[method] = data["active"]
    radii = np.linalg.norm(offsets, axis=1) * 100.
    selectors = {r: np.isclose(radii, r) for r in RADII_CM}
    end = shared_end(masks, 0)
    err = {m: aggregate(v, 0, end, selectors) for m, v in traces.items()}
    return err, end


def pulse_errors():
    traces, masks, forces, pulse = {}, {}, None, None
    for method in METHODS:
        directory = CHALLENGES / "push" / method
        protocol = metadata(directory)["protocol"]
        assert np.isclose(protocol["timestep_seconds"], 1 / 30)
        current_pulse = protocol["push"]
        if pulse is None:
            pulse = current_pulse
        assert pulse == current_pulse
        with np.load(directory / "episodes.npz") as data:
            current = data["push_force_n"]
        if forces is None:
            forces = current
        np.testing.assert_array_equal(forces, current)
        masks[method], traces[method] = trace(directory)
    start = pulse["completed_steps_at_start"] + pulse["control_steps"]
    end = shared_end(masks, start)
    selectors = {int(f): np.isclose(np.abs(forces), f) for f in pulse["levels_n"]}
    assert all((forces == f).sum() == (forces == -f).sum() for f in selectors)
    err = {m: aggregate(v, start, end, selectors) for m, v in traces.items()}
    return err, start, end


def phase_errors(motion, methods):
    errors, phases, eligibility = {}, None, None
    for method in methods:
        directory = CHALLENGES / "phase" / motion / method
        with np.load(directory / "episodes.npz") as data:
            current_phase = data["start_phase"]
            eligible = data["expected_step_count"] >= PHASE_STEPS
        if phases is None:
            phases, eligibility = current_phase, eligible
        np.testing.assert_array_equal(phases, current_phase)
        np.testing.assert_array_equal(eligibility, eligible)
        alive, err = trace(directory)
        assert alive[:PHASE_STEPS, eligible].all()
        selectors = {
            lo * 20: (phases >= lo * .2) & (phases < (lo + 1) * .2) & eligible
            for lo in range(5)
        }
        errors[method] = aggregate(err, 0, PHASE_STEPS, selectors)
    return errors


def dots(ax, data, metric, scale, *, ymax=None):
    conditions = list(next(iter(data.values())))
    x = np.arange(len(conditions))
    shifts = np.linspace(-.22, .22, len(data)) if len(data) > 1 else [0]
    for shift, (method, values) in zip(shifts, data.items()):
        color, marker = STYLE[method]
        ax.scatter(x + shift,
                   [values[k][metric] * scale for k in conditions],
                   marker=marker, s=20, edgecolors=color, linewidth=.8,
                   facecolors="white" if method == "Guide" else color,
                   zorder=3, clip_on=False)
    ax.set(xlim=(-.48, len(conditions) - .52), xticks=x,
           xticklabels=[f"{k:g}" for k in conditions], ylim=(0, ymax))
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#cad2d4")
    ax.grid(axis="y", color="#dde2e3", linewidth=.55)
    ax.tick_params(axis="both", length=0, pad=2.3, labelsize=7.1)


def comparison_pair(fig, slots, data, *, shading=False):
    a, b = [fig.add_subplot(slot) for slot in slots]
    for ax, metric, scale, title in (
        (a, "body_pos_err", 100., "Body position ERR [cm]"),
        (b, "body_rot_err", np.degrees(1.), "Body rotation ERR [deg]"),
    ):
        dots(ax, data, metric, scale)
        ax.set_title(title, loc="left", color="#25363c", fontsize=8.25, pad=4)
        if shading:
            ax.axvspan(2.5, 4.48, color="#ebeeec", zorder=0)
    return a, b


def stress_macro(errors):
    """Give each of the measured nonzero perturbation levels one vote."""
    return {method: {
        metric: float(np.mean([v[metric] for level, v in means.items() if level > 0]))
        for metric in METRICS
    } for method, means in errors.items()}


def report_table(soccer, pulse):
    lines = [
        r"\begin{apptable}",
        r"\caption{Mean tracking ERR at nonzero perturbations. The four",
        r"offset radii and three force magnitudes receive equal weight in their",
        r"respective tests. Bold identifies the lowest ERR among learned policies;",
        r"the fixed guide is a Soccer reference controller.}",
        r"\label{tab:app_stress_macro}",
        r"\setlength{\tabcolsep}{3pt}\renewcommand{\arraystretch}{1.08}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrr@{}}",
        r"\toprule",
        r"Method & Root pos. & Root rot. & Body pos. & Body rot. & Joint vel. & Root vel. & Root ang. vel. \\",
        r"& [m] & [rad] & [m] & [rad] & [rad/s] & [m/s] & [rad/s] \\",
    ]
    for label, data in (("Soccer: offset radii of 1.5, 3, 6, and 9 cm", soccer),
                        ("Turning Run: lateral forces of 150, 300, and 600 N", pulse)):
        lines += [r"\midrule", r"\multicolumn{8}{@{}l}{\itshape " + label + r"} \\"]
        for name, values in data.items():
            cells = [name]
            for metric in METRICS:
                value = values[metric]
                cell = f"{value:.5f}"
                if name in METHODS and value == min(data[m][metric] for m in METHODS):
                    cell = r"\textbf{" + cell + "}"
                cells.append(cell)
            lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule\end{tabular*}", r"\end{apptable}", ""]
    (PAPER / "generated/mira_appendix_stress_macro.tex").write_text("\n".join(lines))


def main():
    soccer, soccer_steps = soccer_errors()
    push, push_start, push_end = pulse_errors()
    phases = {
        "Jump Down": phase_errors("drop_turn3329", METHODS),
        "Turning Run": phase_errors("platform20", METHODS),
        "Backflip": phase_errors("Backflip", ("MIRA",)),
    }
    soccer_macro, pulse_macro = stress_macro(soccer), stress_macro(push)
    report_table(soccer_macro, pulse_macro)
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42,
                         "text.color": "#17282d", "xtick.color": "#35484f",
                         "ytick.color": "#35484f"})
    fig = plt.figure(figsize=(7.05, 4.05))
    first = fig.add_gridspec(1, 2, left=.058, right=.942,
                            bottom=.588, top=.824, wspace=.25)
    second = fig.add_gridspec(1, 2, left=.058, right=.942,
                             bottom=.128, top=.366, wspace=.25)
    comparison_pair(fig, [first[0, i] for i in range(2)], soccer, shading=True)
    comparison_pair(fig, [second[0, i] for i in range(2)], push)
    fig.text(.035, .958, "A   Soccer  /  Initial ball offset [cm]", fontsize=10.3, fontweight="bold")
    fig.text(.035, .907,
             f"First {soccer_steps} matched frames; shaded radii exceed the 3 cm training range.",
             fontsize=7.6, color="#51636b")
    fig.text(.035, .503, "B   Turning Run  /  Absolute lateral force [N]", fontsize=10.3, fontweight="bold")
    fig.text(.035, .451,
             f"First {push_end - push_start} matched frames after the pulse; both force signs pooled.",
             fontsize=7.6, color="#51636b")
    legend = [Line2D([], [], color=color, linestyle="none", marker=marker, markersize=4.7,
                     markerfacecolor="white" if method == "Guide" else color, label=method)
              for method, (color, marker) in STYLE.items()]
    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(.5, .001),
               ncol=5, frameon=False, borderpad=0, columnspacing=1.8,
               handletextpad=.19, fontsize=7.8)
    fig.savefig(PAPER / "figures/mira_appendix_error_stress.pdf")
    report = dict(soccer=dict(frames_1_based=[1, soccer_steps], mean_ERR_by_radius_cm=soccer,
                              nonzero_level_mean_ERR=soccer_macro),
                  pulse=dict(frames_1_based=[push_start + 1, push_end], mean_ERR_by_force_N=push,
                             nonzero_level_mean_ERR=pulse_macro),
                  phase=dict(frames_after_reset=PHASE_STEPS, means_by_phase_bin_pct=phases))
    (PAPER / "results/mira_appendix_error_stress.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
