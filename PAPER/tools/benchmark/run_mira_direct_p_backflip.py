#!/usr/bin/env python3
"""Short pressure test for direct nonnegative P versus q-free V^2."""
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
OPT_AGENT = Path("mimickit/learning/amp_agent.py")
AGENT_CONFIG = Path("data/agents/mira_monotone_humanoid_agent.yaml")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def replace_once(path, old, new):
    path = Path(path)
    source = path.read_text()
    if source.count(old) != 1:
        raise RuntimeError(f"Expected one patch target in {path}: {old[:100]!r}")
    path.write_text(source.replace(old, new))


def patch_snapshot(out):
    snapshot = out / "source_snapshot"
    model = snapshot / MODEL
    source = model.read_text().replace(
        "MONOTONE_SCHEMA_VERSION = 30", "MONOTONE_SCHEMA_VERSION = 31", 1)
    old_init = """        nn.init.uniform_(self.raw_weight, -bound, bound)
        nn.init.uniform_(self.bias, -bound, bound)
"""
    new_init = """        nn.init.uniform_(self.raw_weight, -bound, bound)
        # Match q-free's initial effective matrix: direct P starts at V^2.
        with torch.no_grad():
            self.raw_weight.square_()
        nn.init.uniform_(self.bias, -bound, bound)
"""
    if source.count(old_init) != 1:
        raise RuntimeError("direct-P initialization target not found")
    source = source.replace(old_init, new_init)
    old_effective = """        raw = self.raw_weight.to(torch.float64)
        scale = raw.detach().abs().amax().clamp_min(torch.finfo(torch.float64).tiny)
        positive = (raw / scale).square()
        column_budget = positive.T @ positive.sum(dim=1)
        live = column_budget > 0
        safe_budget = torch.where(live, column_budget, torch.ones_like(column_budget))
        normalized = positive * safe_budget.rsqrt().unsqueeze(0)
        return torch.where(live.unsqueeze(0), normalized, torch.zeros_like(normalized)).to(
            self.raw_weight.dtype)
"""
    new_effective = """        # Direct nonnegative P parameterization; projection is applied after
        # every discriminator optimizer step by MIRAMonotoneAgent.
        positive = self.raw_weight.to(torch.float64).clamp_min(0.0)
        column_budget = positive.T @ positive.sum(dim=1)
        live = column_budget > 0
        safe_budget = torch.where(live, column_budget, torch.ones_like(column_budget))
        normalized = positive * safe_budget.rsqrt().unsqueeze(0)
        return torch.where(live.unsqueeze(0), normalized, torch.zeros_like(normalized)).to(
            self.raw_weight.dtype)
"""
    if source.count(old_effective) != 1:
        raise RuntimeError("q-free effective-weight target not found")
    model.write_text(source.replace(old_effective, new_effective))

    agent = snapshot / OPT_AGENT
    old_step = """            self._disc_optimizer.step(loss)

            loss_info["disc_param_grad_norm"] = torch.tensor(
"""
    new_step = """            self._disc_optimizer.step(loss)
            # Direct P is constrained in parameter space after each update.
            with torch.no_grad():
                for layer in self._model._disc_energy:
                    if hasattr(layer, "raw_weight"):
                        layer.raw_weight.clamp_(min=0.0)
            self._disc_optimizer.sync()

            loss_info["disc_param_grad_norm"] = torch.tensor(
"""
    replace_once(agent, old_step, new_step)
    meta_agent = snapshot / AGENT
    replace_once(meta_agent, '"first_layer": "q_free_nonnegative_normalized_dense",',
                 '"first_layer": "direct_nonnegative_P_dense",')
    replace_once(meta_agent, '"weight_constraint": "forward_q_free_diagonal_normalization",',
                 '"weight_constraint": "direct_P_column_normalization_plus_projection",')

    config = snapshot / AGENT_CONFIG
    replace_once(config, 'disc_optimizer: {type: "SGD", learning_rate: 2.5e-4, weight_decay: 0.0001}',
                 'disc_optimizer: {type: "SGD", learning_rate: 2.5e-4, weight_decay: 0.0}')
    (out / "frozen_agent.yaml").write_text(config.read_text())

    manifest_path = out / "source_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["experiment"] = "MIRA64_direct_nonnegative_P_pressure_test"
    manifest["files"] = {
        str(path.relative_to(snapshot)): sha(path)
        for path in sorted(snapshot.rglob("*")) if path.is_file()
    }
    save(manifest_path, manifest)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=50)
    args = parser.parse_args()
    if not 3 <= args.updates <= 2000:
        parser.error("--updates must be between 3 and 2000")
    out = args.out_dir.resolve()
    if out.exists():
        raise RuntimeError(f"Refusing to reuse {out}")
    out.mkdir(parents=True)
    trainer.freeze(argparse.Namespace(out_dir=out, motion="backflip", preflight=False,
                                     freeze_only=True, updates=args.updates))
    patch_snapshot(out)
    snapshot = out / "source_snapshot"
    env = dict(os.environ, ACCEPT_EULA="Y", OMNI_KIT_DISABLE_TELEMETRY="1",
               PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
               MIMICKIT_CRITIC_EVAL_TIME_BATCH="2",
               PYTORCH_CUDA_ALLOC_CONF="garbage_collection_threshold:0.55")
    subprocess.run([
        sys.executable, "-u", str(snapshot / trainer.RUNNER_REL), "--frozen-worker",
        "--updates", str(args.updates), "--out-dir", str(out)
    ], cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
