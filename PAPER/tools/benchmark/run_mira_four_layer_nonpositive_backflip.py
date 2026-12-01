#!/usr/bin/env python3
"""Pressure-test a four-layer non-positive q-free MIRA discriminator.

This runner never changes production MIRA sources. It freezes a complete source
snapshot and patches only that snapshot to use 64 -> 341 -> 288 -> 256 -> 1
with four non-positive q-free normalized affine layers and three ReLUs. ADD
loss, original ADD reward, physical-error normalization, actor/critic and PPO
configuration remain the baseline configuration.

Use --freeze-only to inspect the patched snapshot without starting a GPU worker.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import run_mira_diagonal as trainer

ROOT = trainer.ROOT
MODEL = Path("mimickit/learning/mira_monotone_model.py")
AGENT = MODEL.with_name("mira_monotone_agent.py")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def replace_once(path, old, new):
    path = Path(path)
    source = path.read_text()
    if source.count(old) != 1:
        raise RuntimeError(f"Expected one patch target in {path}: {old[:120]!r}")
    path.write_text(source.replace(old, new))


NONPOSITIVE_CLASS = '''


class NonpositiveNormalizedLinear(NonnegativeNormalizedLinear):
    """Negative q-free matrix; positive hidden bias is initialization only."""
    def __init__(self, in_features, out_features, positive_bias=False):
        super().__init__(in_features, out_features)
        if positive_bias:
            # A factor of two avoids an all-dead first ReLU for normalized
            # physical-error inputs while preserving a broad active/inactive
            # partition. This is initialization only.
            bound = 2.0 * in_features ** -0.5
            with torch.no_grad():
                self.bias.uniform_(0.0, bound)

    def effective_weight(self):
        return -super().effective_weight()
'''

OLD_BUILD = '''        self._disc_energy = nn.Sequential(
            NonnegativeNormalizedLinear(self._pair_metrics.feature_dim, HIDDEN_WIDTHS[0]), nn.ReLU(),
            NonnegativeNormalizedLinear(HIDDEN_WIDTHS[0], HIDDEN_WIDTHS[1]), nn.ReLU(),
            NonnegativeNormalizedLinear(HIDDEN_WIDTHS[1], 1))'''
NEW_BUILD = '''        self._disc_energy = nn.Sequential(
            NonpositiveNormalizedLinear(self._pair_metrics.feature_dim, HIDDEN_WIDTHS[0], positive_bias=True), nn.ReLU(),
            NonpositiveNormalizedLinear(HIDDEN_WIDTHS[0], HIDDEN_WIDTHS[1], positive_bias=True), nn.ReLU(),
            NonpositiveNormalizedLinear(HIDDEN_WIDTHS[1], HIDDEN_WIDTHS[2], positive_bias=True), nn.ReLU(),
            NonpositiveNormalizedLinear(HIDDEN_WIDTHS[2], 1))'''


def patch_snapshot(out):
    snapshot = out / "source_snapshot"
    model = snapshot / MODEL
    replace_once(model, "MONOTONE_SCHEMA_VERSION = 30", "MONOTONE_SCHEMA_VERSION = 32")
    replace_once(model, "HIDDEN_WIDTHS = (341, 512)", "HIDDEN_WIDTHS = (341, 288, 256)")
    source = model.read_text()
    marker = "\n\nclass ADDPairErrorMetrics"
    if source.count(marker) != 1:
        raise RuntimeError("Unable to locate physical-error metric class")
    model.write_text(source.replace(marker, NONPOSITIVE_CLASS + marker, 1))
    replace_once(model, OLD_BUILD, NEW_BUILD)

    agent = snapshot / AGENT
    replace_once(agent, '"first_layer": "q_free_nonnegative_normalized_dense",',
                 '"first_layer": "four_layer_nonpositive_q_free_dense",')
    replace_once(agent, '"weight_constraint": "forward_q_free_diagonal_normalization",',
                 '"weight_constraint": "four_nonpositive_q_free_diagonal_normalization",')

    runner = snapshot / trainer.RUNNER_REL
    replace_once(runner, "NonnegativeNormalizedLinear = model_module.NonnegativeNormalizedLinear",
                 "NonpositiveNormalizedLinear = model_module.NonpositiveNormalizedLinear")
    replace_once(runner,
                 "dimensions = (FEATURE_DIM, *model_module.HIDDEN_WIDTHS, 1)\n    layer_indices = (0, 2, 4)",
                 "dimensions = (FEATURE_DIM, *model_module.HIDDEN_WIDTHS, 1)\n    layer_indices = (0, 2, 4, 6)")
    replace_once(runner, "assert type(layer) is NonnegativeNormalizedLinear",
                 "assert type(layer) is NonpositiveNormalizedLinear")
    replace_once(runner, "assert all(type(model._disc_energy[index]) is torch.nn.ReLU for index in (1, 3))",
                 "assert all(type(model._disc_energy[index]) is torch.nn.ReLU for index in (1, 3, 5))")
    replace_once(runner,
                 "assert bool(torch.isfinite(weight).all()) and bool((weight >= 0).all())",
                 "assert bool(torch.isfinite(weight).all()) and bool((weight <= 0).all())")
    replace_once(runner,
                 'protocol = {"experiment": "MIRA64_q_free_nonnegative_normalized_weights",',
                 'protocol = {"experiment": "MIRA64_four_layer_nonpositive_q_free",\n                "architecture": "64-341-288-256-1",')

    old_return = '''            return {"finite_checks_passed": True, "exact_spectral_norms": norms,
                    "discriminator_input_dim": FEATURE_DIM,'''
    new_return = '''            activation_stats = {}
            with torch.no_grad():
                activation = normalized
                for index, module in enumerate(model._disc_energy):
                    activation = module(activation)
                    if isinstance(module, torch.nn.ReLU):
                        activation_stats[f"relu_{index}"] = {
                            "active_fraction": float((activation > 0).float().mean()),
                            "zero_fraction": float((activation == 0).float().mean()),
                            "mean": float(activation.mean()),
                            "max": float(activation.max()),
                        }
            return {"finite_checks_passed": True, "exact_spectral_norms": norms,
                    "activation_stats": activation_stats,
                    "discriminator_input_dim": FEATURE_DIM,'''
    replace_once(runner, old_return, new_return)

    manifest_path = out / "source_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["experiment"] = "MIRA64_four_layer_nonpositive_q_free_pressure"
    manifest["architecture"] = "64-341-288-256-1"
    manifest["files"] = {
        str(path.relative_to(snapshot)): sha(path)
        for path in sorted(snapshot.rglob("*")) if path.is_file()
    }
    save(manifest_path, manifest)
    save(out / "four_layer_protocol.json", {
        "architecture": "64-341-288-256-1",
        "hidden_widths": [341, 288, 256],
        "affine_layers": 4,
        "relu_layers": 3,
        "effective_weight_sign": "non_positive",
        "normalization": "q_free_AOL_per_layer",
        "hidden_bias_initialization": "uniform_0_to_2*in_features^-1/2",
        "output_bias_initialization": "baseline_uniform_symmetric",
        "add_loss_reward_ppo_changed": False,
        "production_sources_modified": False,
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=100)
    parser.add_argument("--motion", choices=("backflip", "climb", "crawl", "roll", "getup_facedown", "spinkick"),
                        default="backflip")
    parser.add_argument("--freeze-only", action="store_true")
    args = parser.parse_args()
    if not 3 <= args.updates <= 2000:
        parser.error("--updates must be between 3 and 2000")
    out = args.out_dir.resolve()
    if out.exists():
        raise RuntimeError(f"Refusing to reuse {out}")
    out.mkdir(parents=True)
    trainer.freeze(argparse.Namespace(out_dir=out, motion=args.motion, preflight=False,
                                     freeze_only=True, updates=args.updates))
    patch_snapshot(out)
    if args.freeze_only:
        print(json.dumps({"status": "frozen", "out_dir": str(out),
                          "updates": args.updates, "architecture": "64-341-288-256-1"}, indent=2))
        return
    snapshot = out / "source_snapshot"
    env = dict(os.environ, ACCEPT_EULA="Y", OMNI_KIT_DISABLE_TELEMETRY="1",
               PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
               MIMICKIT_CRITIC_EVAL_TIME_BATCH="2",
               PYTORCH_CUDA_ALLOC_CONF="garbage_collection_threshold:0.55")
    subprocess.run([
        sys.executable, "-u", str(snapshot / trainer.RUNNER_REL), "--frozen-worker",
        "--motion", args.motion, "--updates", str(args.updates), "--out-dir", str(out)
    ], cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
