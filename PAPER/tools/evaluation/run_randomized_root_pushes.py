"""Evaluate paired random horizontal pelvis pushes on four frozen tracking tasks."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from PAPER.tools.paths import resolve_relocated_path  # noqa: E402

METHODS = ("MIRA", "ADD", "DeepMimic", "AMP")
MOTIONS = (
    ("sofa003", "samp_sofa003", 171),
    ("carry_box", "continuous_box_transport", 197),
    ("drop_turn3329", "drop_turn3329", 86),
    ("platform20", "platform20", 88),
)
FORCES_N = (0, 100, 150, 200, 250)
SEED = 1847
REPLICAS = 64
PULSE_STEPS = 3
POST_STEPS = 15
PHASE_BOUNDS = (.30, .70)
MEASUREMENTS = (
    "root_pos_err", "root_rot_err", "body_pos_err", "body_rot_err",
    "dof_vel_err", "root_vel_err", "root_ang_vel_err",
)
PAPER = ROOT / "PAPER"


def model_dir(motion: str, method: str) -> Path:
    terrain = motion in {"drop_turn3329", "platform20"}
    if method == "MIRA":
        width = 68 if motion == "carry_box" else 64
        run = f"mira_cmnn{width}_group_rms_{motion}_2000_8192_seed0_{'20261125' if terrain else '20261122'}"
    elif terrain:
        run = f"{method.lower()}_{motion}_2000_8192_seed0_{'20261125' if method == 'ADD' else '20261203'}"
    else:
        run = f"{method.lower()}_{motion}_2k_8192_seed0_20261122"
    return resolve_relocated_path(Path("output") / run)


def make_plan(horizon: int, motion_index: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(np.random.SeedSequence([SEED, motion_index]))
    first = int(np.ceil(horizon * PHASE_BOUNDS[0]))
    last = min(int(np.floor(horizon * PHASE_BOUNDS[1])), horizon - PULSE_STEPS - POST_STEPS)
    steps = rng.integers(first, last + 1, size=REPLICAS)
    angle = rng.uniform(0., 2. * np.pi, size=REPLICAS)
    # Each phase/direction draw is shared by all force levels; rotating force
    # assignment across rows avoids fixing a single level to one grid column.
    assignment = np.vstack([rng.permutation(FORCES_N) for _ in range(REPLICAS)])
    return {
        "completed_steps_at_start": np.repeat(steps, len(FORCES_N)),
        "force_n": assignment.reshape(-1),
        "world_direction_xy": np.repeat(np.stack((np.cos(angle), np.sin(angle)), axis=1),
                                        len(FORCES_N), axis=0),
        "pair_id": np.repeat(np.arange(REPLICAS), len(FORCES_N)),
    }


def invoke(motion: str, run_label: str, method: str, horizon: int, plan: Path, run_out: Path,
           python: Path) -> None:
    files = {f"{label}-config": model_dir(run_label, method) / f"{label}_config.yaml"
             for label in ("env", "engine", "agent")}
    files["model-file"] = model_dir(run_label, method) / "model.pt"
    for path in files.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    expected = hashlib.sha256(plan.read_bytes()).hexdigest()
    if (run_out / "summary.json").is_file():
        old = json.loads((run_out / "summary.json").read_text())
        if old["protocol"].get("push_schedule", {}).get("sha256") == expected:
            return
        raise ValueError(f"Refusing to resume stale experiment at {run_out}")
    cmd = [str(python), "-u", str(ROOT / "PAPER/tools/evaluation/evaluate_checkpoint.py"),
           "--motion", motion, "--method", method, "--steps", str(horizon), "--seed", "0",
           "--out-dir", str(run_out), "--push-schedule", str(plan),
           "--push-steps", str(PULSE_STEPS), "--num-envs", str(REPLICAS * len(FORCES_N))]
    for label, path in files.items():
        cmd.extend((f"--{label}", str(path)))
    run_out.mkdir(parents=True, exist_ok=True)
    with (run_out / "console.log").open("w") as stream:
        subprocess.run(cmd, cwd=ROOT, check=True, stdout=stream, stderr=subprocess.STDOUT,
                       env=dict(os.environ, ACCEPT_EULA="Y", OMNI_KIT_DISABLE_TELEMETRY="1",
                                OMP_NUM_THREADS="4", MKL_NUM_THREADS="4"))
    print(f"{motion}: {method} ({len(FORCES_N)} amplitudes × {REPLICAS} paired replicas)", flush=True)


def read_windows(run: Path, plan: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Gather the first 15 post-pulse frames, excluding an early-failure frame."""
    protocol = json.loads((run / "summary.json").read_text())["protocol"]
    if not np.isclose(protocol["push_schedule"]["duration_seconds"], .1):
        raise ValueError(f"Expected 0.1-second applied pulse: {run}")
    with np.load(run / "episodes.npz", allow_pickle=False) as episode:
        if (not np.array_equal(episode["push_start_step"], plan["completed_steps_at_start"])
                or not np.array_equal(episode["push_force_n"], plan["force_n"])
                or not np.array_equal(episode["push_world_direction_xy"], plan["world_direction_xy"])):
            raise ValueError(f"Recorded forces do not match the paired plan: {run}")
        last_valid = episode["step_count"] - (episode["done_reason"] == 1)
    with np.load(run / "timeseries.npz", allow_pickle=False) as archive:
        names = archive["tracking_error_names"].tolist()
        errors = archive["tracking_error"][..., [names.index(key) for key in MEASUREMENTS]]
        alive = archive["alive"]
    envs = np.arange(len(plan["force_n"]))[:, None]
    indices = plan["completed_steps_at_start"][:, None] + PULSE_STEPS + np.arange(POST_STEPS)
    select = (np.minimum(indices, len(errors) - 1), envs)
    windows = errors[select].astype(np.float64)
    valid = ((indices < last_valid[:, None]) & (indices < len(errors))
             & alive[select] & np.isfinite(windows).all(axis=-1))
    return windows, valid


def map_metrics(values: np.ndarray) -> dict[str, float]:
    return dict(zip(MEASUREMENTS, map(float, values)))


def summarize_motion(destination: Path, run_label: str, i: int, horizon: int) -> dict | None:
    directories = {method: destination / run_label / method for method in METHODS}
    if not all((run / "summary.json").is_file() for run in directories.values()):
        return None
    plan = make_plan(horizon, i)
    methods = [read_windows(directories[m], plan) for m in METHODS]
    windows, validity = map(np.stack, zip(*methods))
    report = {}
    nominal = np.flatnonzero(plan["force_n"] == 0)
    for force in FORCES_N:
        selected = np.flatnonzero(plan["force_n"] == force)
        if not np.array_equal(plan["pair_id"][nominal], plan["pair_id"][selected]):
            raise ValueError("Force replicas have lost their nominal pairing")
        # All four methods and their paired nominal rollouts contribute the
        # same phase/relative frames to both absolute errors and differences.
        common = (validity[:, selected] & validity[:, nominal]).all(axis=0)
        if not common.any():
            raise ValueError(f"No matched finite post-pulse frames for {run_label}, {force} N")
        absolute = windows[:, selected][:, common].mean(axis=1)
        paired_zero = windows[:, nominal][:, common].mean(axis=1)
        report[str(force)] = {
            "common_finite_frames": int(common.sum()),
            "possible_frames": int(common.size),
            "common_frame_fraction": float(common.mean()),
            "valid_finite_frames_by_method": dict(zip(METHODS, map(int, validity[:, selected].sum(axis=(1, 2))))),
            "tracking_err": {m: map_metrics(row) for m, row in zip(METHODS, absolute)},
            "paired_zero_err": {m: map_metrics(row) for m, row in zip(METHODS, paired_zero)},
            "increment_over_paired_zero": {
                m: map_metrics(row) for m, row in zip(METHODS, absolute - paired_zero)
            },
        }
    return report


def summarize(destination: Path) -> None:
    motions = {}
    provenance = {}
    for i, (run_label, motion, horizon) in enumerate(MOTIONS):
        result = summarize_motion(destination, run_label, i, horizon)
        if result is not None:
            motions[motion] = result
            records = {}
            for method in METHODS:
                raw = json.loads((destination / run_label / method / "summary.json").read_text())
                meta = raw["metadata"]
                records[method] = {
                    "model": str(Path(meta["model_file"]).relative_to(ROOT)),
                    "model_sha256": meta["model_sha256"],
                    "config_hashes": meta["config_hashes"],
                    "push_schedule_sha256": raw["protocol"]["push_schedule"]["sha256"],
                    "simulator_seed": meta["seed"],
                }
            provenance[motion] = {"horizon_steps": horizon, "evaluations": records}
    if not motions:
        print("Waiting for complete four-method comparisons.", flush=True)
        return

    def aggregate(levels: tuple[int, ...]) -> dict:
        per_motion = [{key: np.array([
            [[motion[str(level)][key][m][metric] for metric in MEASUREMENTS] for m in METHODS]
            for level in levels
        ]).mean(axis=0) for key in ("tracking_err", "paired_zero_err")} for motion in motions.values()]
        absolute = np.stack([row["tracking_err"] for row in per_motion]).mean(axis=0)
        zero = np.stack([row["paired_zero_err"] for row in per_motion]).mean(axis=0)
        best_non_mira = absolute[1:].min(axis=0)
        return {
            "tracking_err": {m: map_metrics(row) for m, row in zip(METHODS, absolute)},
            "paired_zero_err": {m: map_metrics(row) for m, row in zip(METHODS, zero)},
            "increment_over_paired_zero": {m: map_metrics(row) for m, row in zip(METHODS, absolute - zero)},
            "mira_pct_lower_than_best_baseline": map_metrics(100 * (1 - absolute[0] / best_non_mira)),
        }

    protocol = {"schedule_seed": SEED, "replicas_per_force": REPLICAS, "force_levels_n": FORCES_N,
                "phase_bounds": PHASE_BOUNDS, "direction": "uniform horizontal world azimuth",
                "body": "pelvis", "pulse_duration_s": .1, "post_pulse_duration_s": .5,
                "window": "first 15 matched finite post-pulse frames, excluding early-failure frames",
                "comparisons": "all four methods and their same-assignment nominal controls",
                "macro": "equal weight per motion and then per force level",
                "complete": len(motions) == len(MOTIONS)}
    record = {"protocol": protocol, "provenance": provenance, "motions": motions,
              "macro_by_force": {str(force): aggregate((force,)) for force in FORCES_N},
              "macro_nonzero_forces": aggregate(FORCES_N[1:])}
    output = destination / "root_push_results.json"
    tmp = output.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    tmp.replace(output)
    print(f"Wrote {len(motions)} matched motion sets to {output}", flush=True)


def publish(destination: Path) -> None:
    """Save the complete result and the absolute/increment comparison for TeX."""
    src = destination / "root_push_results.json"
    data = json.loads(src.read_text())
    if not data["protocol"]["complete"]:
        raise ValueError("All four motion sets must be available before publishing")
    (PAPER / "results/mira_randomized_root_pushes.json").write_bytes(src.read_bytes())
    broad = data["macro_nonzero_forces"]
    lines = [
        r"% Generated by PAPER/tools/evaluation/run_randomized_root_pushes.py.",
        r"\begin{apptable}",
        r"\centering\small",
        r"\caption{Tracking error in the first $0.5$ s after random horizontal pelvis pushes.",
        r"Each motion and nonzero force level contributes equally. Differences are computed on the same",
        r"frames in the paired zero-force rollout. Bold marks the lowest absolute error.}",
        r"\label{tab:randomized_root_pushes}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrr@{}}",
        r"\toprule",
        r"Method & Root pos. & Root rot. & Body pos. & Body rot. & Joint vel. & Root vel. & Root ang. vel. \\",
        r"& [m] & [rad] & [m] & [rad] & [rad/s] & [m/s] & [rad/s] \\",
        r"\midrule",
    ]
    for key, title in (("tracking_err", "Absolute ERR under $100$--$250$ N"),
                       ("increment_over_paired_zero", "Change from paired $0$ N ERR")):
        lines.append(r"\multicolumn{8}{l}{\textit{" + title + r"}} \\")
        for method in ("AMP", "DeepMimic", "ADD", "MIRA"):
            formatted = []
            for metric in MEASUREMENTS:
                value = broad[key][method][metric]
                cell = f"{value:.4f}" if key == "tracking_err" else f"{value:+.4f}"
                best = min(broad[key][m][metric] for m in METHODS)
                if key == "tracking_err" and value == best:
                    cell = r"\textbf{" + cell + "}"
                formatted.append(cell)
            lines.append(" & ".join((method, *formatted)) + r" \\")
        if key == "tracking_err":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular*}", r"\end{apptable}", ""]
    (PAPER / "generated/mira_randomized_root_pushes.tex").write_text("\n".join(lines))

    levels = [
        r"% Generated by PAPER/tools/evaluation/run_randomized_root_pushes.py.",
        r"\begin{apptable}",
        r"\centering\footnotesize",
        r"\caption{Post-pulse tracking errors by force level, averaged equally over four motions.",
        r"Coverage is the lowest fraction of common valid frames over the four motions.",
        r"At $0$ N the window follows the same assigned phase, with no force applied.}",
        r"\label{tab:randomized_root_push_levels}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}rlrrrrrrrr@{}}",
        r"\toprule",
        r"Force & Method & Root pos. & Root rot. & Body pos. & Body rot. & Joint vel. & Root vel. & Root ang. vel. & Coverage \\",
        r"{[N]} & & [m] & [rad] & [m] & [rad] & [rad/s] & [m/s] & [rad/s] & [\%] \\",
    ]
    for force in FORCES_N:
        levels.append(r"\midrule")
        key = str(force)
        coverage = min(motion[key]["common_frame_fraction"] for motion in data["motions"].values())
        values = data["macro_by_force"][key]["tracking_err"]
        for i, method in enumerate(("AMP", "DeepMimic", "ADD", "MIRA")):
            cells = [key if i == 0 else "", method]
            for metric in MEASUREMENTS:
                value = values[method][metric]
                cell = f"{value:.4f}"
                if value == min(values[m][metric] for m in METHODS):
                    cell = r"\textbf{" + cell + "}"
                cells.append(cell)
            cells.append(f"{coverage * 100:.2f}" if i == 0 else "")
            levels.append(" & ".join(cells) + r" \\")
    levels += [r"\bottomrule", r"\end{tabular*}", r"\end{apptable}", ""]
    (PAPER / "generated/mira_randomized_root_push_levels.tex").write_text("\n".join(levels))

    per_motion = [
        r"% Generated by PAPER/tools/evaluation/run_randomized_root_pushes.py.",
        r"\begin{apptable}",
        r"\caption{MIRA error reduction in percent versus the lowest baseline error",
        r"for each metric and motion. The four nonzero magnitudes have equal weight.}",
        r"\label{tab:randomized_root_push_motions}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrr@{}}",
        r"\toprule",
        r"Motion & Root pos. & Root rot. & Body pos. & Body rot. & Joint vel. & Root vel. & Root ang. vel. \\",
        r"\midrule",
    ]
    for (_, motion, _), label in zip(MOTIONS, ("Sofa Sit", "Box Carry", "Jump Down", "Turning Run")):
        records = data["motions"][motion]
        means = np.array([[[records[str(force)]["tracking_err"][m][metric]
                            for metric in MEASUREMENTS] for m in METHODS]
                          for force in FORCES_N[1:]]).mean(axis=0)
        gains = 100 * (1 - means[0] / means[1:].min(axis=0))
        per_motion.append(" & ".join((label, *(f"{g:+.1f}" for g in gains))) + r" \\")
    per_motion += [r"\bottomrule", r"\end{tabular*}", r"\end{apptable}", ""]
    (PAPER / "generated/mira_randomized_root_push_motions.tex").write_text("\n".join(per_motion))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "PAPER/build/randomized_root_pushes")
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    destination = args.out.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    if args.summarize_only:
        summarize(destination)
        if args.publish:
            publish(destination)
        return
    for i, (run_label, motion, horizon) in enumerate(MOTIONS):
        plan = destination / f"{run_label}_schedule.npz"
        expected = make_plan(horizon, i)
        if not plan.exists():
            np.savez_compressed(plan, **expected)
        else:
            with np.load(plan, allow_pickle=False) as old:
                if any(not np.array_equal(old[key], value) for key, value in expected.items()):
                    raise ValueError(f"Unexpected schedule at {plan}")
        for method in METHODS:
            invoke(motion, run_label, method, horizon, plan, destination / run_label / method, args.python)
        summarize(destination)
    if args.publish:
        publish(destination)


if __name__ == "__main__":
    main()
