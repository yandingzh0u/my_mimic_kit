"""Measure radial energy curvature on saved MIRA discriminator replay, on CPU."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "mimickit")]

from PAPER.tools.paths import recorded_path, resolve_relocated_path
from anim.mjcf_char_model import MJCFCharModel
from envs.add_env import build_disc_error_groups
from learning.mira_model import ADDPairErrorMetrics, MixedELU
from learning.physical_error_normalizer import PhysicalErrorNormalizer

RUNS = {
    "soccer": "mira_cmnn64_group_rms_soccer_cmu_10_02_2000_8192_seed0_20261122",
    "backflip": "mira_cmnn64_group_rms_backflip_2000_8192_seed0_20261113",
}
CHARACTER = ROOT / "data/assets/humanoid/humanoid.xml"
SAMPLE_COUNT, SAMPLING_SEED = 4096, 2026
SCALES = (0.8, 1.0, 1.2)
ZERO_NORM, TOLERANCE = 1e-12, 1e-8


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checkpoint_substate(state, prefix):
    return {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}


def replay_errors(payload):
    state = payload["model_state_dict"]
    replay = payload["replay_buffer_states"]["_disc_buffer"]
    rows = replay["stored_rows"]
    if replay["batch_size"] != 1 or rows < SAMPLE_COUNT:
        raise ValueError("Expected at least 4,096 paired replay rows.")
    index = torch.randperm(rows, generator=torch.Generator().manual_seed(SAMPLING_SEED))[:SAMPLE_COUNT]
    character = MJCFCharModel("cpu")
    character.load(str(CHARACTER))
    env = SimpleNamespace(
        _global_obs=True, _kin_char_model=character,
        get_disc_obs_space=lambda: SimpleNamespace(shape=(172,)),
        get_disc_error_groups=lambda: build_disc_error_groups(1, 15, 15, 28, 172),
        get_num_disc_obs_steps=lambda: 1,
    )
    metrics = ADDPairErrorMetrics(env)
    metrics.load_state_dict(checkpoint_substate(state, "_model._pair_metrics."))
    norm = PhysicalErrorNormalizer("cpu")
    norm.load_state_dict(checkpoint_substate(state, "_disc_obs_norm."))
    buffers = replay["buffers"]
    raw = metrics(buffers["disc_obs"][index, 0], buffers["disc_obs_demo"][index, 0])
    index_hash = hashlib.sha256(index.numpy().astype("<i8", copy=False).tobytes()).hexdigest()
    return norm.normalize(raw).double(), rows, index_hash


def frozen_affine_layers(state):
    for layer in (0, 2, 4):
        params = checkpoint_substate(state, f"_model._disc_energy.{layer}.")
        positive = params["parametrizations.weight.original"].double().abs()
        q = params["parametrizations.weight.1.log_q"].double().exp()
        # Evaluate the same schema-4 normalization directly in float64.
        # Remove the common scale from q and define exact zero columns as zero.
        q /= q.max()
        t = positive.T @ (positive @ q) / q
        inv_sqrt = torch.where(t > 0, t, 1.0).rsqrt()
        yield positive * inv_sqrt, params["bias"].double() if "bias" in params else None


def curvature(z, norms, layers, activation):
    values = (z.new_tensor(SCALES)[:, None, None] * z[None]).flatten(0, 1)
    for layer, (weight, bias) in enumerate(layers):
        values = F.linear(values, weight, bias)
        if layer < len(layers) - 1:
            values = activation(values)
    low, midpoint, high = values.reshape(len(SCALES), -1)
    second = ((low - midpoint) + (high - midpoint)) / norms
    negative_count = int((second < -TOLERANCE).sum())
    return {
        "median_normalized_second_difference": float(torch.quantile(second, 0.5)),
        "negative_count": negative_count,
        "negative_fraction": negative_count / len(second),
    }


@torch.inference_mode()
def measure(name):
    path = resolve_relocated_path(Path("output") / name / "checkpoint.pt")
    # These are trusted local research checkpoints; torch needs the saved RNG
    # objects as well as tensors to deserialize this checkpoint format.
    payload = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    state = payload["model_state_dict"]
    if int(state["_model._monotone_schema_version"]) != 4:
        raise ValueError(f"Expected a schema-4 MixedELU checkpoint: {path}")
    z, stored_rows, index_hash = replay_errors(payload)
    norms = z.norm(dim=-1)
    usable = norms > ZERO_NORM
    layers = tuple(frozen_affine_layers(state))
    checks = {
        name: curvature(z[usable], norms[usable], layers, activation)
        for name, activation in (
            ("mixedelu", MixedELU()), ("all_relu_control", F.relu), ("all_elu_control", F.elu)
        )
    }
    if any(checks[name]["negative_count"] for name in ("all_relu_control", "all_elu_control")):
        raise RuntimeError("A convex control had a negative second difference beyond tolerance.")
    return {
        "checkpoint": recorded_path(path),
        "checkpoint_format_version": int(payload["checkpoint_version"]),
        "checkpoint_sha256": sha256(path),
        "completed_updates": int(payload["trainer_state"]["next_iter"]),
        "training_samples": int(payload["trainer_state"]["sample_count"]),
        "stored_replay_rows": stored_rows,
        "replay_sample_indices_sha256_int64_le": index_hash,
        "usable_samples": int(usable.sum()),
        "results": checks,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write JSON here instead of to stdout.")
    args = parser.parse_args()
    torch.set_num_threads(2)
    report = {
        "protocol": {
            "discriminator_schema": 4,
            "training_seed": 0,
            "samples_per_motion": SAMPLE_COUNT,
            "sampling_seed": SAMPLING_SEED,
            "sampling": "First indices of a seeded CPU torch.randperm, without replacement.",
            "direction": "Radial in normalized physical error space, u=z.",
            "radial_scales": SCALES,
            "statistic": "(E(0.8*z) - 2*E(z) + E(1.2*z)) / ||z||_2",
            "negative_count_rule": "Normalized second difference < -negative_tolerance.",
            "negative_tolerance": TOLERANCE,
            "zero_norm_cutoff": ZERO_NORM,
            "precision": "Float32 physical error extraction and checkpoint normalization; float64 energy forward and statistics.",
            "controls": "Replace both hidden activations without changing weights, biases, or inputs. No retraining.",
            "scope": "Midpoints are saved replay; scaled errors need not correspond to valid states. No policy or tracking comparison.",
            "character": recorded_path(CHARACTER),
            "character_sha256": sha256(CHARACTER),
            "torch_version": str(torch.__version__),
        },
        "motions": {motion: measure(name) for motion, name in RUNS.items()},
    }
    encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.out is None:
        print(encoded, end="")
    else:
        args.out.write_text(encoded)


if __name__ == "__main__":
    main()
