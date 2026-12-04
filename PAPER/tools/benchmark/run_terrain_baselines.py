"""Fill the four terrain baseline gaps using the recorded MIRA/ADD protocol."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import yaml

if __package__:
    from . import run_appendix_queue as runner
else:
    import run_appendix_queue as runner

ROOT, OUTPUT = runner.ROOT, runner.OUTPUT
MOTIONS = {"drop_turn3329": 86, "platform20": 88}
METHODS = ("deepmimic", "amp")
HISTORICAL = "2000_8192_seed0_20261125"
N_EVAL = 256


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def restore_inputs(archive, platform_reference):
    source = json.loads((archive / "input_manifest.json").read_text())
    assert (source["rounds"], source["envs"], source["steps_per_update"], source["seed"]) == (
        runner.ROUNDS, runner.ENVS, runner.STEPS, 0)
    assert source["horizons"] == MOTIONS
    archive_root = archive.parents[2]
    for name, expected in source["sha256"].items():
        dst = ROOT / name
        if not dst.is_file():
            src = platform_reference if name.endswith("/humanoid_platform20.pkl") else archive_root / name
            if digest(src) != expected:
                raise ValueError(f"Archived asset does not match original manifest: {src}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
        if digest(dst) != expected:
            raise ValueError(f"Local asset does not match original manifest: {dst}")
    return source


def prepare(args, queue):
    source = restore_inputs(args.archive, args.platform_reference)
    archive_root = args.archive.parents[2]
    plan = []
    for motion, horizon in MOTIONS.items():
        add = OUTPUT / f"add_{motion}_{HISTORICAL}"
        mira = OUTPUT / f"mira_cmnn64_group_rms_{motion}_{HISTORICAL}"
        env, engine = [runner.read_yaml(add / f"{key}_config.yaml") for key in ("env", "engine")]
        assert env == runner.read_yaml(mira / "env_config.yaml")
        assert engine == runner.read_yaml(mira / "engine_config.yaml")
        assert engine == runner.read_yaml(args.archive / "configs" / add.name / "engine.yaml")
        assert env == runner.read_yaml(args.archive / "configs" / add.name / "env.yaml")
        assert (env["env_name"], engine["control_mode"], engine["control_freq"], engine["sim_freq"]) == (
            "add", "pos", 30, 120)
        assert abs(env["episode_length"] * engine["control_freq"] - horizon) < 1e-8
        assert all((archive_root / item).is_file() or (ROOT / item).is_file()
                   for item in (env["motion_file"], env["engine"]["ground_mesh"]))
        match = runner.read_yaml(add / "agent_config.yaml")
        for method in METHODS:
            name = f"{method}_{motion}_2000_8192_seed0_{args.tag}"
            if (OUTPUT / name).exists():
                raise FileExistsError(OUTPUT / name)
            job = queue / "configs" / name
            job.mkdir(parents=True, exist_ok=False)
            train_env = dict(env)
            agent = runner.read_yaml(ROOT / "data/agents" / runner.AGENTS[method])
            for key in ("discount", "td_lambda", "test_episodes", "iters_per_output"):
                agent[key] = match[key]
            assert agent["steps_per_iter"] == runner.STEPS
            if method == "amp":
                train_env.update(disc_observation="amp", num_disc_obs_steps=10)
                agent["disc_eval_batch_size"] = 16384
                agent["critic_optimizer"]["grad_clip"] = 1.0
            else:
                train_env["enable_tracking_reward"] = True
            for key, value in (("env", train_env), ("agent", agent), ("engine", engine)):
                (job / f"{key}.yaml").write_text(yaml.safe_dump(value, sort_keys=False))
            plan.append((motion, method, name))
    runner.write_json(queue / "input_manifest.json", {
        "prior_asset_manifest": source,
        "trainer_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "formal_updates": runner.ROUNDS, "num_envs": runner.ENVS, "steps_per_update": runner.STEPS,
        "evaluation": {"phase0": True, "seed": 0, "num_envs": N_EVAL, "steps": MOTIONS},
        "frozen_config_sha256": {name: {p.name: digest(p) for p in sorted((queue / "configs" / name).glob("*.yaml"))}
                                 for _, _, name in plan},
    })
    return plan


def evaluate(queue, motion, method, name, model_name="model.pt"):
    destination = queue / "evaluation" / motion / method
    destination.mkdir(parents=True, exist_ok=False)
    run = OUTPUT / name
    cmd = [sys.executable, "-u", "PAPER/tools/evaluation/evaluate_checkpoint.py",
           "--model-file", str(run / model_name), "--env-config", str(run / "env_config.yaml"),
           "--engine-config", str(run / "engine_config.yaml"), "--agent-config", str(run / "agent_config.yaml"),
           "--motion", motion, "--method", method, "--start-mode", "phase0",
           "--seed", "0", "--steps", str(MOTIONS[motion]), "--num-envs", str(N_EVAL),
           "--out-dir", str(destination)]
    with (destination / "console.log").open("x") as log:
        subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True,
                       env=dict(os.environ, ACCEPT_EULA="Y", OMNI_KIT_DISABLE_TELEMETRY="1",
                                OMP_NUM_THREADS="4", MKL_NUM_THREADS="4"))
    return destination


def aggregate(queue, archive, motion):
    horizon = MOTIONS[motion]
    paths = {m: queue / "evaluation" / motion / m for m in METHODS}
    paths.update({m: archive / "evaluation" / motion / m for m in ("mira", "add")})
    masks, lengths_by_method = {}, {}
    for method, path in paths.items():
        with np.load(path / "episodes.npz") as source:
            length = source["step_count"]
            assert length.shape == (N_EVAL,) and (source["expected_step_count"] == horizon).all()
            masks[method] = (length == horizon) & np.isin(source["done_reason"], [2, 3])
            lengths_by_method[method] = length
    paired = np.logical_and.reduce(list(masks.values()))
    prefix = min(int(length.min()) for length in lengths_by_method.values())
    result = {}
    for method, path in paths.items():
        with np.load(path / "timeseries.npz") as source:
            alive, values = source["alive"], source["tracking_error"]
            names = source["tracking_error_names"][:7].tolist()

            def means(steps, mask):
                if steps == 0 or not mask.any():
                    return None
                assert alive[:steps, mask].all() and alive.shape[0] >= steps
                return dict(zip(names, values[:steps, mask, :7].mean((0, 1), dtype=np.float64).tolist()))

            result[method] = {
                "full_window_episodes": int(masks[method].sum()),
                "median_steps": float(np.median(lengths_by_method[method])),
                "full_window_errors_on_own_completed_episodes": means(horizon, masks[method]),
                "full_window_errors_on_common_completed_episodes": means(horizon, paired),
                "common_prefix_errors": means(prefix, np.ones(N_EVAL, dtype=bool)),
                "evaluation_source": str(path),
            }
    runner.write_json(queue / "evaluation" / motion / "comparison.json", {
        "horizon": horizon, "episodes_per_method": N_EVAL,
        "common_completed_episodes": int(paired.sum()), "common_prefix_steps": prefix,
        "completion_definition": "Full reference window with expected terminal status; not a landing/turn-specific success rate.",
        "methods": result,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--platform-reference", type=Path, required=True)
    parser.add_argument("--queue-dir", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    queue = args.queue_dir.resolve()
    queue.mkdir(parents=True, exist_ok=True)
    state_path = queue / "status.json"
    with (OUTPUT / ".terrain_baselines.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if state_path.exists():
            raise FileExistsError(state_path)
        state = dict(pid=os.getpid(), phase="prepare", current=None, order=[],
                     smoke_passed=[], completed=[], evaluated=[])
        runner.write_json(state_path, state)
        try:
            plan = prepare(args, queue)
            state["order"] = [name for _, _, name in plan]
            for phase, rounds in (("smoke", runner.SMOKE_ROUNDS), ("formal", runner.ROUNDS)):
                for motion, method, name in plan:
                    smoke = phase == "smoke"
                    dest = ((queue / "smoke") if smoke else OUTPUT) / name
                    state.update(phase=phase, current=name, directory=str(dest))
                    runner.write_json(state_path, state)
                    print(f"{time.strftime('%F %T')} {phase} {name}", flush=True)
                    rows, peak, elapsed = runner.run(queue / "configs" / name, dest, rounds, smoke,
                                                     reserve_for_physx=method == "amp")
                    if smoke:
                        report = runner.smoke_report(method, rows, peak, elapsed, check_tracking=True)
                        runner.write_json(dest / "pressure.json", report)
                        state["smoke_passed"].append(name)
                    else:
                        state["completed"].append(name)
                    print(f"{time.strftime('%F %T')} passed {phase} {name} ({elapsed:.1f} s)", flush=True)
                    runner.write_json(state_path, state)
                    if not smoke:
                        state.update(phase="evaluation", current=name,
                                     directory=str(queue / "evaluation" / motion / method))
                        runner.write_json(state_path, state)
                        evaluate(queue, motion, method, name)
                        state["evaluated"].append(name)
                        runner.write_json(state_path, state)
                        if method == METHODS[-1]:
                            aggregate(queue, args.archive, motion)
            state.update(phase="complete", current=None, directory=None)
        except BaseException as exc:
            state.update(failed_phase=state["phase"], phase="failed", error=str(exc))
            raise
        finally:
            runner.write_json(state_path, state)


if __name__ == "__main__":
    main()
