#!/usr/bin/env python3
"""Probe componentwise wrong-way reward changes on shared Backflip replay."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from PAPER.tools.evaluation.probe_mira_sensitivity import (
    BACKFLIP, load, forward, reward, frozen_affine_layers, replay_errors, sha256, recorded_path,
)
from PAPER.tools.evaluation.probe_mira_curvature import checkpoint_substate

SIGNED = Path("output/mira_signed_weights_backflip_2000_8192_seed0_20261122")
RADII = (0.01, 0.05, 0.1)
TOL = 1e-10


def signed_layers(state):
    for layer in (0, 2, 4):
        params = checkpoint_substate(state, f"_model._disc_energy.{layer}.")
        raw = params["parametrizations.weight.original"].double()
        mag = raw.abs()
        logq = params["parametrizations.weight.0.log_q"].double()
        q = (logq - logq.max()).exp()
        t = mag.T @ (mag @ q) / q
        yield raw * torch.where(t > 0, t, 1.0).rsqrt(), params.get("bias", None)


def measure(path, payload, z, layers):
    state = payload["model_state_dict"]
    anchor = state["_model._anchor_logit"].double()
    layers = tuple((w, b.double() if b is not None else None) for w, b in layers)
    with torch.no_grad():
        e0 = forward(layers, z.new_zeros((1, z.shape[-1]))).item()
    x = z.detach().clone().requires_grad_()
    score = anchor - (forward(layers, x) - e0)
    derivative = torch.autograd.grad(score.sum(), x)[0]
    direction = F.normalize(derivative.clamp_min(0), dim=-1)
    axis = F.one_hot(derivative.argmax(dim=1), num_classes=z.shape[1]).to(z)
    with torch.no_grad():
        out = dict(
            checkpoint=recorded_path(path), checkpoint_sha256=sha256(path),
            model_updates=int(payload["trainer_state"]["next_iter"]),
            negative_parameters=[int((w < 0).sum()) for w, _ in layers],
            layer_weight_counts=[w.numel() for w, _ in layers],
            maximum_score_partial=float(derivative.max()),
            rows_with_positive_partial=int((derivative > TOL).any(-1).sum()),
            finite_steps={},
        )
        old_score = score.detach()
        for h in RADII:
            out["finite_steps"][str(h)] = {}
            for name, u in (("steepest_nonnegative", direction), ("steepest_single_coordinate", axis)):
                new_score = anchor - (forward(layers, z + h*u) - e0)
                reward_gain = reward(new_score) - reward(old_score)
                out["finite_steps"][str(h)][name] = dict(
                    rows_with_increased_score=int((new_score-old_score > TOL).sum()),
                    rows_with_increased_reward=int((reward_gain > TOL).sum()),
                    largest_reward_increase=max(0., float(reward_gain.max())),
                )
    return out


def main():
    torch.set_num_threads(2)
    p0, mira = load(BACKFLIP)
    p1, signed = load(SIGNED)
    z, _, ih = replay_errors(mira)
    reports = {
        "protocol": dict(sample_count=len(z), sample_index_sha256=ih, tolerance=TOL,
                         surface="Common normalized MIRA replay; finite directions chosen from each frozen score gradient.",
                         scope="A null probe does not certify global monotonicity."),
        "mira": measure(p0, mira, z, frozen_affine_layers(mira["model_state_dict"])),
        "signed": measure(p1, signed, z, signed_layers(signed["model_state_dict"])),
    }
    path = ROOT / "PAPER/results/backflip_shared_replay_order.json"
    path.write_text(json.dumps(reports, indent=2, allow_nan=False) + "\n")
    print(path)


if __name__ == "__main__":
    main()
