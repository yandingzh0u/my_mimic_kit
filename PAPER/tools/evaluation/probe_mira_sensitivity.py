"""Compare two trained Backflip discriminators on the same saved error inputs, on CPU."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from PAPER.tools.evaluation.probe_mira_curvature import (
    RUNS, SAMPLE_COUNT, SAMPLING_SEED, TOLERANCE, checkpoint_substate,
    frozen_affine_layers, replay_errors, sha256,
)
from PAPER.tools.paths import recorded_path, resolve_relocated_path
from learning.mira_model import METRIC_NAMES, MixedELU

BACKFLIP = Path("output") / RUNS["backflip"]
NO_DIAGONAL = Path("output/mira_ablation_backflip_matched_init_2000_8192_seed0_20261114/formal/no_b")
RADII = (0.0, 0.6, 0.8, 1.0, 1.2, 1.4)
REWARD_FLOOR = 0.01  # Analysis threshold only; the reward has no lower clip.
CAP = -math.log(1e-4)
PAIR_SEED, PAIR_STEP, ORDER_TOLERANCE = 2027, 0.1, 1e-10
COUNTERFACTUAL_ANCHOR = 0.0


def load(directory):
    path = resolve_relocated_path(directory / "checkpoint.pt")
    # Historical training checkpoints include non-tensor RNG state. Only load
    # the trusted local experiment files identified in RUNS and NO_DIAGONAL.
    payload = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    return path, payload


def frozen_no_diagonal_layers(state):
    for layer in (0, 2, 4):
        params = checkpoint_substate(state, f"_model._disc_energy.{layer}.")
        weight = params["parametrizations.weight.original"].double().abs()
        yield weight, params["bias"].double() if "bias" in params else None


def forward(layers, z):
    activation = MixedELU()
    for i, (weight, bias) in enumerate(layers):
        z = F.linear(z, weight, bias)
        if i < len(layers) - 1:
            z = activation(z)
    return z[:, 0]


def reward(score):
    return F.softplus(score).clamp_max(CAP)


def quantiles(values, *, full=False):
    levels = (
        (("min", 0.0), ("p05", 0.05), ("p25", 0.25), ("median", 0.5),
         ("p75", 0.75), ("p95", 0.95), ("max", 1.0))
        if full else (("p25", 0.25), ("median", 0.5), ("p75", 0.75))
    )
    values = values.detach().flatten()
    stats = torch.quantile(values, values.new_tensor([q for _, q in levels])).tolist()
    return dict(zip([key for key, _ in levels], stats))


def reward_summary(values, *, full=False):
    return {
        **quantiles(values, full=full),
        "count_below_threshold": int((values < REWARD_FLOOR).sum()),
        "fraction_below_threshold": float((values < REWARD_FLOOR).double().mean()),
        "count_at_upper_cap": int((values >= CAP).sum()),
    }


def radial_curve(scores, rewards):
    return [
        {"alpha": alpha, "score": quantiles(score), "reward": reward_summary(value)}
        for alpha, score, value in zip(RADII, scores, rewards)
    ]


def contrast(scores, rewards):
    low, high = (RADII.index(t) for t in (0.8, 1.2))
    return {
        "score_drop": quantiles(scores[low] - scores[high], full=True),
        "absolute_reward_drop": quantiles(rewards[low] - rewards[high], full=True),
    }


def measure(path, payload, layers, z, higher):
    anchor = float(payload["model_state_dict"]["_model._anchor_logit"])
    with torch.no_grad():
        e0 = forward(layers, z.new_zeros((1, z.shape[-1]))).item()
        radial_z = (z.new_tensor(RADII)[:, None, None] * z[None]).flatten(0, 1)
        centered_energy = (forward(layers, radial_z) - e0).reshape(len(RADII), -1)
        scores = anchor - centered_energy
        rewards = reward(scores)
        raised = anchor - (forward(layers, higher) - e0)
        counterfactual = COUNTERFACTUAL_ANCHOR - centered_energy
        counterfactual_rewards = reward(counterfactual)
    midpoint = RADII.index(1.0)
    source = z.detach().clone().requires_grad_()
    score = anchor - (forward(layers, source) - e0)
    grad_score = torch.autograd.grad(score.sum(), source, retain_graph=True)[0]
    grad_reward = torch.autograd.grad(reward(score).sum(), source)[0]
    score_norm, reward_norm = (grad.norm(dim=1) for grad in (grad_score, grad_reward))
    return {
        "checkpoint": recorded_path(path),
        "checkpoint_sha256": sha256(path),
        "completed_updates": int(payload["trainer_state"]["next_iter"]),
        "training_samples": int(payload["trainer_state"]["sample_count"]),
        "trained_zero_error_logit": anchor,
        "zero_error_reward": min(F.softplus(z.new_tensor(anchor)).item(), CAP),
        "layer_spectral_norms": [float(torch.linalg.matrix_norm(w, ord=2)) for w, _ in layers],
        "at_alpha_1": {
            "score": quantiles(scores[midpoint], full=True),
            "reward": reward_summary(rewards[midpoint], full=True),
            "score_gradient_norm": quantiles(score_norm, full=True),
            "reward_gradient_norm": quantiles(reward_norm, full=True),
            "count_score_gradient_norm_above_1_plus_tolerance": int((score_norm > 1 + TOLERANCE).sum()),
            "count_reward_gradient_norm_above_1_plus_tolerance": int((reward_norm > 1 + TOLERANCE).sum()),
        },
        "monotonicity": {
            "max_score_partial_at_alpha_1": float(grad_score.max()),
            "count_positive_score_partials_above_tolerance": int((grad_score > ORDER_TOLERANCE).sum()),
            "radial_score_order_violations": int((scores.diff(dim=0) > ORDER_TOLERANCE).sum()),
            "radial_reward_order_violations": int((rewards.diff(dim=0) > ORDER_TOLERANCE).sum()),
            "ordered_pair_score_violations": int((raised > scores[midpoint] + ORDER_TOLERANCE).sum()),
            "ordered_pair_reward_violations": int((reward(raised) > rewards[midpoint] + ORDER_TOLERANCE).sum()),
            "ordered_pair_score_drop": quantiles(scores[midpoint] - raised, full=True),
            "ordered_pair_reward_drop": quantiles(rewards[midpoint] - reward(raised), full=True),
        },
        "radial_curve": radial_curve(scores, rewards),
        "radial_contrast_0_8_to_1_2": contrast(scores, rewards),
        "counterfactual_common_anchor": {
            "anchor_logit": COUNTERFACTUAL_ANCHOR,
            "radial_curve": radial_curve(counterfactual, counterfactual_rewards),
            "radial_contrast_0_8_to_1_2": contrast(counterfactual, counterfactual_rewards),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write JSON here instead of to stdout.")
    args = parser.parse_args()
    torch.set_num_threads(2)
    mira_path, mira = load(BACKFLIP)
    no_b_path, no_b = load(NO_DIAGONAL)
    mira_state, no_b_state = (x["model_state_dict"] for x in (mira, no_b))
    if (int(mira_state["_model._monotone_schema_version"]) != 4
            or no_b["agent_extra_state"]["ablation_disc"]["variant"] != "no_b"):
        raise ValueError("Expected schema-4 MIRA and the matched no_b ablation.")
    z, pool_size, index_hash = replay_errors(mira)
    u = torch.rand(z.shape, generator=torch.Generator().manual_seed(PAIR_SEED), dtype=torch.float64)
    higher = z + PAIR_STEP * F.normalize(u, dim=-1)
    report = {
        "protocol": {
            "scope": "One saved pair of Backflip policies, seed 0. Only alpha=1 is real saved replay; the scaled or shifted probes need not be valid simulator states.",
            "inference_precision": "Float32 physical error extraction and checkpoint normalization; float64 discriminator and autograd.",
            "shared_replay": recorded_path(mira_path),
            "stored_replay_rows": pool_size,
            "sample_count": SAMPLE_COUNT,
            "sampling": "First indices of a seeded CPU torch.randperm, without replacement.",
            "sampling_seed": SAMPLING_SEED,
            "replay_sample_indices_sha256_int64_le": index_hash,
            "shared_normalization": "Both discriminators see the normalized input from the MIRA checkpoint's historical scales with group-width scaling.",
            "shared_historical_group_means": dict(zip(METRIC_NAMES, mira_state["_disc_obs_norm._mean_abs"].tolist())),
            "normalizer_recorded_samples": int(mira_state["_disc_obs_norm._count"]),
            "radial_probe": "alpha*z for each saved normalized error vector z.",
            "radial_alphas": RADII,
            "reward": "Capped softplus, mathematically equivalent to the ADD reward mapping.",
            "upper_reward_cap": CAP,
            "reward_analysis_threshold": REWARD_FLOOR,
            "norm_bound_tolerance": TOLERANCE,
            "order_tolerance": ORDER_TOLERANCE,
            "ordered_pair_probe": "Compare z to z + step*u, with a nonnegative L2-unit direction u from seeded uniform draws.",
            "ordered_pair_step": PAIR_STEP,
            "ordered_pair_seed": PAIR_SEED,
            "common_anchor_counterfactual": "Replace both trained b values with 0 in inference, keeping each centered energy fixed; no retraining.",
            "torch_version": str(torch.__version__),
        },
        "models": {
            "mira": measure(mira_path, mira, tuple(frozen_affine_layers(mira_state)), z, higher),
            "no_diagonal": measure(no_b_path, no_b, tuple(frozen_no_diagonal_layers(no_b_state)), z, higher),
        },
    }
    encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.out is None:
        print(encoded, end="")
    else:
        args.out.write_text(encoded)


if __name__ == "__main__":
    main()
