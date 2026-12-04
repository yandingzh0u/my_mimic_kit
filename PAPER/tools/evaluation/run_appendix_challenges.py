"""Run and summarize frozen-policy phase and lateral-force evaluations."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
PAPER = ROOT / "PAPER"
OUTPUT = ROOT / "output"
METHODS = ("MIRA", "ADD", "DeepMimic", "AMP")
HORIZONS = {"drop_turn3329": 86, "platform20": 88, "Backflip": 60}
N_PHASE = 256
PUSH_LEVELS_N = (0, 150, 300, 600)
PUSH_N_PER_SIGN = 32
PUSH_STEPS = 3
HOLD_STEPS = 6
RECOVERY_LIMITS = {"root_pos_err": .20, "root_rot_err": .20}


def run_directory(motion, method):
    if motion == "Backflip":
        assert method == "MIRA"
        return OUTPUT / "mira_cmnn64_group_rms_backflip_2000_8192_seed0_20261113"
    prefix = "mira_cmnn64_group_rms" if method == "MIRA" else method.lower()
    tag = "20261125" if method in ("MIRA", "ADD") else "20261203"
    return OUTPUT / f"{prefix}_{motion}_2000_8192_seed0_{tag}"


def turn_pulse(source):
    """Choose the largest reference heading change over adjacent 0.167 s windows."""
    with np.load(source) as record:
        reference = record["ref_root_pos"][:, 0, :2].astype(np.float64)
        dt = float(record["time_seconds"][0])
    half_width = round((1 / 6) / dt)
    center = np.arange(half_width, len(reference) - half_width)
    prior = reference[center] - reference[center - half_width]
    after = reference[center + half_width] - reference[center]
    prior_length = np.linalg.norm(prior, axis=-1)
    after_length = np.linalg.norm(after, axis=-1)
    cosine = np.sum(prior * after, axis=-1) / np.maximum(prior_length * after_length, 1e-10)
    change = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
    eligible = (prior_length >= .08) & (after_length >= .08)
    j = np.argmax(np.where(eligible, change, -np.inf))
    assert eligible[j]
    tangent = prior[j] + after[j]
    lateral = np.array([-tangent[1], tangent[0]]) / np.linalg.norm(tangent)
    return {
        "step": int(center[j] + 1), "lateral": lateral.tolist(),
        "time_s": float((center[j] + 1) * dt), "reference_turn_deg": float(change[j]),
        "tangent_window_steps_each_side": int(half_width), "minimum_motion_per_window_m": .08,
        "reference_file": str(source.relative_to(ROOT)),
    }


def invoke(directory, motion, method, steps, extra, python):
    run = run_directory(motion, method)
    files = {"model-file": run / "model.pt"}
    files.update({f"{v}-config": run / f"{v}_config.yaml" for v in ("env", "engine", "agent")})
    for path in files.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    if (directory / "summary.json").is_file():
        return
    cmd = [str(python), "-u", str(PAPER / "tools/evaluation/evaluate_checkpoint.py"),
           "--motion", motion, "--method", method, "--steps", str(steps), "--seed", "0",
           "--out-dir", str(directory), *extra]
    for label, path in files.items():
        cmd.extend([f"--{label}", str(path)])
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "console.log").open("w") as stream:
        subprocess.run(cmd, cwd=ROOT, check=True, stdout=stream, stderr=subprocess.STDOUT,
                       env=dict(os.environ, ACCEPT_EULA="Y", OMNI_KIT_DISABLE_TELEMETRY="1",
                                OMP_NUM_THREADS="4", MKL_NUM_THREADS="4"))


def summarize_phase(directory):
    protocol = json.loads((directory / "summary.json").read_text())["protocol"]
    assert protocol["start_mode"] == "grid" and protocol["remaining_reference_only"]
    with np.load(directory / "episodes.npz") as archive:
        phase = archive["start_phase"]
        count = archive["step_count"]
        expected = archive["expected_step_count"]
        reason = archive["done_reason"]
        body_error = archive["body_pos_err"]
    assert np.allclose(np.sort(phase), np.arange(N_PHASE) / N_PHASE, atol=1e-6)
    assert np.all((count >= 1) & (count <= expected))
    complete = (count == expected) & (reason != 1)
    bins = []
    for low, high in zip(np.arange(5) / 5, np.arange(1, 6) / 5):
        mask = (phase >= low) & (phase < high)
        valid = mask & complete
        bins.append({
            "phase_min": float(low), "phase_max": float(high), "n": int(mask.sum()),
            "completed": int(complete[mask].sum()),
            "median_completion_fraction": float(np.median(count[mask] / expected[mask])),
            "mean_expected_steps": float(np.mean(expected[mask])),
            "mean_body_position_err_m_on_completed_suffixes": (
                float(np.mean(body_error[valid])) if valid.any() else None
            ),
        })
    return {"bins": bins, "n": len(count), "completed": int(complete.sum())}


def summarize_push(directory):
    protocol = json.loads((directory / "summary.json").read_text())["protocol"]
    dt = protocol["timestep_seconds"]
    pulse = protocol["push"]
    begin = pulse["completed_steps_at_start"] + pulse["control_steps"]
    with np.load(directory / "episodes.npz") as archive:
        force = archive["push_force_n"]
        count = archive["step_count"]
        reason = archive["done_reason"]
    with np.load(directory / "timeseries.npz") as archive:
        alive = archive["alive"]
        names = archive["tracking_error_names"].tolist()
        errors = archive["tracking_error"]
        # Root response over exactly the three forced intervals, with the
        # no-force cohort accounting for nominal reference displacement.
        root = archive["sim_root_pos"]
        lateral_delta = (root[begin - 1, :, :2] - root[begin - 1 - pulse["control_steps"], :, :2]) @ (
            np.asarray(pulse["lateral_world_xy"])
        )
    assert alive[: pulse["completed_steps_at_start"] + 1].all()
    assert np.all(np.unique(force, return_counts=True)[1] == PUSH_N_PER_SIGN)
    acceptable = alive.copy()
    acceptable &= (np.arange(1, alive.shape[0] + 1)[:, None] != count[None, :]) | (reason[None, :] != 1)
    for key, threshold in RECOVERY_LIMITS.items():
        acceptable &= errors[..., names.index(key)] <= threshold
    reached = np.full(len(force), np.nan)
    for step in range(begin, len(alive) - HOLD_STEPS + 1):
        good = acceptable[step: step + HOLD_STEPS].all(axis=0) & ~np.isfinite(reached)
        reached[good] = (step - begin + 1) * dt
    finish = (reason != 1) & (count == protocol["requested_steps"])

    def stats(mask):
        times = reached[mask]
        finite = np.isfinite(times)
        return {
            "n": int(mask.sum()), "finished": int(finish[mask].sum()),
            "recovered": int(finite.sum()),
            "recovery_time_s_median": float(np.median(times[finite])) if finite.any() else None,
            "recovery_time_s_p10": float(np.quantile(times[finite], .10)) if finite.any() else None,
            "recovery_time_s_p90": float(np.quantile(times[finite], .90)) if finite.any() else None,
        }

    nominal_delta = float(np.median(lateral_delta[force == 0]))
    return {"by_level": {level: stats(np.abs(force) == level) for level in PUSH_LEVELS_N},
            "by_signed_force": {
                float(level): {
                    **stats(force == level),
                    "median_lateral_shift_during_pulse_relative_to_zero_m":
                        float(np.median(lateral_delta[force == level])) - nominal_delta,
                }
                for level in np.unique(force)
            }}


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=PAPER / "build/appendix_challenges")
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--mode", choices=("phase", "push", "all"), default="all")
    args = parser.parse_args()
    destination = args.out.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    if args.mode in ("phase", "all"):
        phase_path = destination / "phase.json"
        phase = {}
        for motion, horizon in HORIZONS.items():
            phase[motion] = {}
            for method in METHODS if motion != "Backflip" else ("MIRA",):
                directory = destination / "phase" / motion / method
                invoke(directory, motion, method, horizon,
                       ("--start-mode", "grid", "--remaining-reference", "--num-envs", str(N_PHASE)),
                       args.python)
                phase[motion][method] = summarize_phase(directory)
                write_json(phase_path, phase)
                print(f"Phase: {motion} {method}: {phase[motion][method]['completed']}/{N_PHASE}", flush=True)
    if args.mode in ("push", "all"):
        reference = PAPER / "build/terrain_baselines_20261203/evaluation/platform20/amp/timeseries.npz"
        pulse = turn_pulse(reference)
        push_path = destination / "push.json"
        push = {"protocol": {"pulse": pulse, "hold_steps": HOLD_STEPS, "pulse_steps": PUSH_STEPS,
                             "levels_n": PUSH_LEVELS_N, "recovery_limits": RECOVERY_LIMITS},
                "methods": {}}
        for method in METHODS:
            directory = destination / "push" / method
            invoke(directory, "platform20", method, HORIZONS["platform20"],
                   ("--push-step", str(pulse["step"]), "--push-steps", str(PUSH_STEPS),
                    "--push-lateral", *map(str, pulse["lateral"]),
                    "--push-levels", *map(str, PUSH_LEVELS_N),
                    "--num-envs", str(PUSH_N_PER_SIGN * (1 + 2 * (len(PUSH_LEVELS_N) - 1)))),
                   args.python)
            push["methods"][method] = summarize_push(directory)
            write_json(push_path, push)
            print(f"Lateral pulse: platform20 {method}", flush=True)


if __name__ == "__main__":
    main()
