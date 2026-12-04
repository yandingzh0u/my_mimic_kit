"""Build the appendix training curves and coverage/cost tables from archived logs.

Run with python PAPER/tools/evaluation/plot_appendix_efficiency.py from any
working directory. No simulator or checkpoints are used.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import REPO_ROOT, resolve_relocated_path

PAPER = REPO_ROOT / "PAPER"
METHODS = ("AMP", "DeepMimic", "ADD", "MIRA")
MOTIONS = (
    ("sofa003", "Sofa Sit", 171, 100),
    ("carry_box", "Box Carry", 197, 100),
    ("soccer_cmu_10_02", "Soccer", 130, 20),
    ("backflip", "Backflip", 60, 100),
    ("drop_turn3329", "Jump Down", 86, 100),
    ("platform20", "Turning Run", 88, 100),
)
TRANSITIONS_PER_ROUND = 8192 * 32
ROUNDS = 2000
COVERAGE = 0.95
CONSECUTIVE_CHECKS = 3
METHOD_STYLE = {
    "AMP": ("#8A5599", (0, (1, 1.5)), 1.3),
    "DeepMimic": ("#326399", (0, (3, 1.7)), 1.3),
    "ADD": ("#B75B14", (0, (4.5, 1.2, 1.2, 1.2)), 1.3),
    "MIRA": ("#007965", "-", 1.85),
}


def log_path(method: str, motion: str) -> str:
    prefix = method.lower()
    if method == "MIRA":
        width = 68 if motion == "carry_box" else 64
        date = {
            "backflip": "20261113",
            "drop_turn3329": "20261125",
            "platform20": "20261125",
        }.get(motion, "20261122")
        run = f"mira_cmnn{width}_group_rms_{motion}_2000_8192_seed0_{date}"
    elif motion in {"drop_turn3329", "platform20"}:
        date = "20261125" if method == "ADD" else "20261203"
        run = f"{prefix}_{motion}_2000_8192_seed0_{date}"
    else:
        date = "" if motion == "backflip" else "_20261122"
        run = f"{prefix}_{motion}_2k_8192_seed0{date}"
    return f"output/{run}/train_metrics.jsonl"


def read_run(method: str, motion: str, horizon: int, log_interval: int) -> dict:
    source = log_path(method, motion)
    text = resolve_relocated_path(source).read_bytes()
    raw = [json.loads(line) for line in text.decode().splitlines() if line.strip()]
    rows = []
    for row in raw:
        rnd = row["Iteration"] + 1
        samples = row["Samples"]
        if samples != rnd * TRANSITIONS_PER_ROUND:
            raise ValueError(f"Unexpected sample count at round {rnd}: {source}")
        legacy = motion == "backflip" and method != "MIRA"
        # The historical Backflip baselines record the reference-start length
        # under the original field name. Later runs also log random-start tests.
        phase0 = row["Test_Episode_Length" if legacy else "Test_Episode_Length_Start0"]
        train = row["Train_Episode_Length"]
        no_train_episodes = row["Train_Episodes"] == 0
        minutes = 60 * row["Wall_Time"]  # Logger writes cumulative hours.
        if not all(math.isfinite(x) and x >= 0 for x in (phase0, train, minutes)):
            raise ValueError(f"Invalid measurement at round {rnd}: {source}")
        rows.append({
            "round": rnd,
            "samples": samples,
            "wall_minutes": minutes,
            "train_episode_length": None if no_train_episodes else train,
            "phase0_episode_length": phase0,
        })
    if [row["round"] for row in rows] != [
        *range(1, ROUNDS, log_interval), ROUNDS
    ]:
        raise ValueError(f"Unexpected logging schedule: {source}")
    if any(a["wall_minutes"] >= b["wall_minutes"] for a, b in zip(rows, rows[1:])):
        raise ValueError(f"Non-increasing logged wall time: {source}")

    consecutive = 0
    milestone = None
    for row in rows:
        consecutive = consecutive + 1 if row["phase0_episode_length"] >= COVERAGE * horizon else 0
        if consecutive == CONSECUTIVE_CHECKS:
            milestone = row
            break
    return {
        "source": source,
        "sha256": hashlib.sha256(text).hexdigest(),
        "resumes": raw[-1].get("Resume_Count", 0),
        "milestone": milestone,
        "checks": rows,
    }


def build() -> dict:
    return {
        "seed": 0,
        "num_envs": 8192,
        "rollout_steps_per_round": 32,
        "max_rounds": ROUNDS,
        "milestone_fraction_of_horizon": COVERAGE,
        "milestone_consecutive_checks": CONSECUTIVE_CHECKS,
        "motions": {
            motion: {
                "label": label,
                "horizon": horizon,
                "log_interval_rounds": interval,
                "methods": {
                    method: read_run(method, motion, horizon, interval) for method in METHODS
                },
            }
            for motion, label, horizon, interval in MOTIONS
        },
    }


def plot(data: dict) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.titlesize": 8.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 8,
        "axes.labelcolor": "#253142",
        "xtick.color": "#4F5A68",
        "ytick.color": "#4F5A68",
        "axes.edgecolor": "#A4AEB8",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.55,
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
    })
    fig, axes = plt.subplots(2, 3, figsize=(7.05, 3.15), sharex=True, sharey=True)
    for rec, ax in zip(data["motions"].values(), axes.flat):
        horizon = rec["horizon"]
        ax.set_title(rec["label"], loc="left", color="#1E2A3B", pad=5)
        ax.annotate(
            f"H = {horizon}",
            xy=(1, 1),
            xycoords="axes fraction",
            xytext=(0, 5),
            textcoords="offset points",
            ha="right",
            va="bottom",
            fontsize=7.3,
            color="#576779",
        )
        ax.set_facecolor("#F8FAFC")
        ax.grid(axis="y", color="#E1E6ED", linewidth=0.55, zorder=0)
        ax.set_xticks([0, 500, 1000, 1500, 2000])
        ax.set_xticklabels(["0", "500", "1,000", "1,500", "2,000"])
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.tick_params(axis="both", length=2.3, width=0.5, labelsize=6.9, pad=2.4)
        ax.set(xlim=(0, ROUNDS + 60), ylim=(0, 1.045))
        for method, run in rec["methods"].items():
            rows = run["checks"]
            x = [r["round"] for r in rows]
            y = [math.nan if r["train_episode_length"] is None
                 else r["train_episode_length"] / horizon for r in rows]
            color, linestyle, lw = METHOD_STYLE[method]
            ax.plot(x, y, color=color, linestyle=linestyle, linewidth=lw, label=method,
                    solid_capstyle="round", zorder=3 if method == "MIRA" else 2)
            if method == "MIRA":
                ax.scatter(x[-1], y[-1], s=8, color=color, zorder=4, linewidth=0)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.51, 0.99),
               ncol=len(METHODS), frameon=False, handlelength=3.4, columnspacing=2.2)
    fig.supxlabel("Completed PPO rounds", y=0.018, fontsize=8.5, color="#253142")
    fig.supylabel("Mean training length / phase-zero horizon", x=0.017, y=0.50,
                  fontsize=8.5, color="#253142")
    fig.subplots_adjust(top=0.84, bottom=0.133, left=0.096, right=0.976, wspace=0.11,
                        hspace=0.34)
    fig.savefig(PAPER / "figures/mira_appendix_training_progress.pdf",
                metadata={"CreationDate": None})
    plt.close(fig)


def bold(text: str, select: bool) -> str:
    return rf"\textbf{{{text}}}" if select else text


def milestone_table(data: dict) -> list[str]:
    heading = r"Motion & AMP & DeepMimic & ADD & MIRA \\"
    table = [r"\par\smallskip\noindent\begin{minipage}{\linewidth}",
             r"\MiraEfficiencyCaptionType{table}\centering\footnotesize",
             r"\caption{First confirmed phase-zero coverage milestone. Cells report round / million training transitions / elapsed minutes. Bold marks the fewest rounds (ties retained); an em dash denotes no confirmed crossing by round 2,000.}",
             r"\label{tab:app_coverage_milestone}",
             r"\begin{tabular*}{0.98\linewidth}{@{\extracolsep{\fill}}lcccc@{}}",
             r"\toprule", heading, r"\midrule"]
    for rec in data["motions"].values():
        hits = [rec["methods"][method]["milestone"] for method in METHODS]
        best = min(hit["round"] for hit in hits if hit is not None)
        cells = [rec["label"]]
        for hit in hits:
            if hit is None:
                cells.append(r"\textemdash")
            else:
                text = (
                    f'{hit["round"]:,} / {hit["samples"] / 1e6:.1f} / '
                    f'{hit["wall_minutes"]:.1f}'
                )
                cells.append(bold(text, hit["round"] == best))
        table.append(" & ".join(cells) + r" \\")
    table += [r"\bottomrule", r"\end{tabular*}", r"\end{minipage}\par"]
    return table


def endpoint_table(data: dict) -> list[str]:
    table = [r"\par\smallskip\noindent\begin{minipage}{\linewidth}",
             r"\MiraEfficiencyCaptionType{table}\centering\footnotesize",
             r"\caption{Equal-budget endpoint at round 2,000. Each cell reports mean training episode length (control steps) / elapsed minutes. Bold marks the shortest observed time per motion.}",
             r"\label{tab:app_train_cost}",
             r"\begin{tabular*}{0.98\linewidth}{@{\extracolsep{\fill}}lcccc@{}}",
             r"\toprule", r"Motion & AMP & DeepMimic & ADD & MIRA \\", r"\midrule"]
    for rec in data["motions"].values():
        final = [rec["methods"][method]["checks"][-1] for method in METHODS]
        best = min(z["wall_minutes"] for z in final)
        cells = [
            f'{z["train_episode_length"]:.2f} / '
            + bold(f'{z["wall_minutes"]:.1f}', z["wall_minutes"] == best)
            for z in final
        ]
        table.append(" & ".join([rec["label"], *cells]) + r" \\")
    table += [r"\bottomrule", r"\end{tabular*}", r"\end{minipage}\par"]
    return table


def write_tex(data: dict) -> None:
    lines = [
        "% Generated by PAPER/tools/evaluation/plot_appendix_efficiency.py.",
        r"\begingroup\makeatletter",
        r"\newcommand{\MiraEfficiencyCaptionType}[1]{\def\@captype{#1}}",
        r"\makeatother",
        r"Every run uses $2{,}000$ PPO rounds, $8{,}192$ environments and $32$ simulator",
        r"transitions per environment and round ($524.288$ million transitions in total).",
        r"Figure~\ref{fig:app_training_progress} aligns the logged",
        r"\emph{Train\_Episode\_Length} by completed round. We divide by the",
        r"phase-zero horizon $H$ for display. On motions with randomized starts,",
        r"later initial phases can reduce the mean length. This normalized",
        r"length is distinct from the percentage of successful episodes.",
        r"",
        r"\par\smallskip\noindent\begin{minipage}{\linewidth}",
        r"\MiraEfficiencyCaptionType{figure}\centering",
        r"\includegraphics[width=\linewidth]{figures/mira_appendix_training_progress.pdf}",
        r"\caption{Training episode length on the six current motions. Lines connect",
        r"logged checkpoints; dots mark MIRA's equal-budget endpoints. Soccer's",
        r"first check had no completed training episodes and is omitted.}",
        r"\label{fig:app_training_progress}",
        r"\end{minipage}\par\smallskip",
        r"",
        r"\noindent\textbf{Coverage milestone.} We use the first logged check that",
        r"confirms three consecutive fixed-start mean lengths at least $0.95H$.",
        r"Checks are every $100$ rounds except Soccer ($20$); every method on the",
        r"same motion uses the same schedule and logs the last round. The milestone",
        r"measures coverage only; it does not condition on tracking error or object",
        r"outcome. MIRA reaches it in the fewest rounds on Sofa Sit and ties for",
        r"fewest on Soccer and Jump Down. DeepMimic leads on the other three motions.",
        r"",
        *milestone_table(data),
        r"",
        *endpoint_table(data),
        r"",
        r"\smallskip\noindent\textbf{Logged costs.} Times accumulate on one RTX 5080",
        r"and include periodic evaluation but exclude pauses between resumed segments.",
        r"The older Backflip baselines log fixed-start tests only; the newer logs also",
        r"include random-start tests. DeepMimic is fastest at the full budget on all",
        r"six motions under these recorded protocols.",
        r"\par\endgroup",
    ]
    (PAPER / "generated/mira_appendix_efficiency.tex").write_text("\n".join(lines) + "\n")


def main() -> None:
    data = build()
    plot(data)
    write_tex(data)
    # Keep an audit of the tabulated values and data sources. The plot series
    # can be recovered from the same logs.
    for motion in data["motions"].values():
        for run in motion["methods"].values():
            run["endpoint"] = run.pop("checks")[-1]
    (PAPER / "generated/mira_appendix_efficiency.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
