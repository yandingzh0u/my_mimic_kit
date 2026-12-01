#!/usr/bin/env python3
"""Short pressure test for an Expressive Monotonic Network (EMN) MIRA model.

Only an isolated source snapshot is patched.  The signed ReLU backbone is
combined with E(z)=(g(z)+p^T z)/(2||p||_2), p=|W3||W2||W1|.  ADD loss/reward,
normalization, actor/critic, and PPO are inherited unchanged.
"""
from __future__ import annotations
import argparse, hashlib, json, os, subprocess, sys
from pathlib import Path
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
    path = Path(path); source = path.read_text()
    if source.count(old) != 1:
        raise RuntimeError(f"Expected one patch target in {path}: {old[:100]!r}")
    path.write_text(source.replace(old, new))

SIGNED_CLASS = r"""


class SignedLinear(nn.Module):
    'Ordinary signed affine layer used by the EMN backbone.'
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.raw_weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features))
        bound = in_features ** -0.5
        nn.init.uniform_(self.raw_weight, -bound, bound)
        nn.init.uniform_(self.bias, -bound, bound)

    def effective_weight(self):
        return self.raw_weight

    def forward(self, inputs):
        return F.linear(inputs, self.raw_weight, self.bias)
"""

def patch_snapshot(out):
    snapshot = out / "source_snapshot"
    model = snapshot / MODEL
    replace_once(model, "MONOTONE_SCHEMA_VERSION = 30", "MONOTONE_SCHEMA_VERSION = 33")
    source = model.read_text()
    marker = "\n\nclass ADDPairErrorMetrics"
    if source.count(marker) != 1:
        raise RuntimeError("Unable to locate ADDPairErrorMetrics")
    source = source.replace(marker, SIGNED_CLASS + marker, 1)
    old_build = """        self._disc_energy = nn.Sequential(
            NonnegativeNormalizedLinear(self._pair_metrics.feature_dim, HIDDEN_WIDTHS[0]), nn.ReLU(),
            NonnegativeNormalizedLinear(HIDDEN_WIDTHS[0], HIDDEN_WIDTHS[1]), nn.ReLU(),
            NonnegativeNormalizedLinear(HIDDEN_WIDTHS[1], 1))"""
    new_build = """        self._disc_energy = nn.Sequential(
            SignedLinear(self._pair_metrics.feature_dim, HIDDEN_WIDTHS[0]), nn.ReLU(),
            SignedLinear(HIDDEN_WIDTHS[0], HIDDEN_WIDTHS[1]), nn.ReLU(),
            SignedLinear(HIDDEN_WIDTHS[1], 1))"""
    if source.count(old_build) != 1:
        raise RuntimeError("Unable to locate baseline discriminator build")
    source = source.replace(old_build, new_build, 1)
    old_eval = """    def eval_disc(self, disc_obs):
        feature_dim = self._pair_metrics.feature_dim
        if disc_obs.ndim != 2 or disc_obs.shape[-1] != feature_dim:
            raise ValueError(f"MIRAMonotone expects {feature_dim} normalized physical errors")
        return -self._disc_energy(disc_obs)"""
    new_eval = """    def _path_envelope(self):
        layers = [layer for layer in self._disc_energy if isinstance(layer, SignedLinear)]
        path = layers[-1].effective_weight().abs()
        for layer in reversed(layers[:-1]):
            path = path @ layer.effective_weight().abs()
        return path.squeeze(0)

    def eval_disc(self, disc_obs):
        feature_dim = self._pair_metrics.feature_dim
        if disc_obs.ndim != 2 or disc_obs.shape[-1] != feature_dim:
            raise ValueError(f"MIRAMonotone expects {feature_dim} normalized physical errors")
        g = self._disc_energy(disc_obs)
        path = self._path_envelope()
        norm = path.norm()
        denominator = torch.where(norm > 0, norm, torch.ones_like(norm))
        energy = (g + F.linear(disc_obs, path.unsqueeze(0))) / (2.0 * denominator)
        return -energy"""
    if source.count(old_eval) != 1:
        raise RuntimeError("Unable to locate baseline eval_disc")
    source = source.replace(old_eval, new_eval, 1)
    source = source.replace("isinstance(layer, NonnegativeNormalizedLinear)", "isinstance(layer, SignedLinear)")
    model.write_text(source)

    agent = snapshot / AGENT
    replace_once(agent, '"first_layer": "q_free_nonnegative_normalized_dense",',
                 '"first_layer": "signed_relu_emn_global_envelope",')
    replace_once(agent, '"weight_constraint": "forward_q_free_diagonal_normalization",',
                 '"weight_constraint": "global_path_absolute_envelope",')

    runner = snapshot / trainer.RUNNER_REL
    replace_once(runner, "NonnegativeNormalizedLinear = model_module.NonnegativeNormalizedLinear",
                 "SignedLinear = model_module.SignedLinear")
    replace_once(runner, "assert type(layer) is NonnegativeNormalizedLinear",
                 "assert type(layer) is SignedLinear")
    replace_once(runner,
        "assert bool(torch.isfinite(weight).all()) and bool((weight >= 0).all())",
        "assert bool(torch.isfinite(weight).all())")
    # Signed layers are not individually constrained; the EMN envelope is.
    replace_once(runner,
        "        assert all(norm <= 1 + 4 * torch.finfo(weight.dtype).eps for norm, weight in zip(norms, weights)), norms\n        return norms, ranges",
        "        return norms, ranges")
    replace_once(runner,
        'protocol = {"experiment": "MIRA64_q_free_nonnegative_normalized_weights",',
        'protocol = {"experiment": "MIRA64_EMN_signed_global_envelope",\n                "architecture": "64-341-512-1",')
    replace_once(runner, "            z = normalized[:64].detach().requires_grad_(True)", """            z = normalized[:512].detach().requires_grad_(True)
            path = model._path_envelope().detach()
            path_norm = float(path.norm())
            assert bool(torch.isfinite(path).all()) and math.isfinite(path_norm) and path_norm > 0
            residual_gradient = path / (2 * path_norm)
            with torch.no_grad():
                signed_output = model._disc_energy(normalized).squeeze(-1) / (2 * path_norm)
                residual_output = normalized @ residual_gradient
                signed_std = float(signed_output.std(unbiased=False))
                residual_std = float(residual_output.std(unbiased=False))
                generator = torch.Generator(device=z.device).manual_seed(0)
                perturbation = torch.rand(z.shape, device=z.device, generator=generator) * .1
                ordered_energy_difference = model.eval_disc(z) - model.eval_disc(z + perturbation)
                assert bool((ordered_energy_difference >= -2e-5).all())""")
    replace_once(runner, "            assert float(gradient.min()) >= -2e-5", """            assert float(gradient.min()) >= -2e-5
            assert bool((gradient <= 2 * residual_gradient + 2e-5).all())
            signed_gradient = gradient - residual_gradient
            signed_gradient_mean = float(signed_gradient.norm(dim=-1).mean())
            centered_gradient = signed_gradient - signed_gradient.mean(dim=0)
            signed_gradient_variation = float(centered_gradient.norm(dim=-1).square().mean().sqrt())""")
    replace_once(runner, '"normalized_error_Lipschitz_upper_bound": math.prod(norms),',
                 '''"normalized_error_Lipschitz_upper_bound": 1.0,
                    "emn_path_envelope_L2": path_norm,
                    "emn_signed_output_std": signed_std,
                    "emn_linear_residual_output_std": residual_std,
                    "emn_signed_gradient_mean_L2": signed_gradient_mean,
                    "emn_signed_gradient_variation_rms_L2": signed_gradient_variation,
                    "emn_linear_residual_gradient_L2": float(residual_gradient.norm()),
                    "emn_ordered_energy_difference_min": float(ordered_energy_difference.min()),''')

    for path in (model, agent, runner):
        compile(path.read_text(), str(path), "exec")

    manifest_path = out / "source_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["experiment"] = "MIRA64_EMN_signed_global_envelope_pressure"
    manifest["architecture"] = "64-341-512-1"
    manifest["files"] = {str(path.relative_to(snapshot)): sha(path)
                         for path in sorted(snapshot.rglob("*")) if path.is_file()}
    save(manifest_path, manifest)
    save(out / "emn_protocol.json", {
        "architecture": "64-341-512-1", "hidden_widths": [341, 512],
        "affine_layers": 3, "relu_layers": 2, "backbone": "signed_relu",
        "path_envelope": "p=abs(W3)@abs(W2)@abs(W1)",
        "energy": "(g+p^T z)/(2*||p||_2)", "global_l2_bound": 1,
        "coordinate_monotonicity": True, "add_loss_reward_ppo_changed": False,
        "production_sources_modified": False,
    })

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=100)
    parser.add_argument("--motion", choices=("backflip", "climb", "crawl", "roll", "getup_facedown", "spinkick"), default="backflip")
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
        print(json.dumps({"status": "frozen", "out_dir": str(out), "updates": args.updates,
                          "architecture": "64-341-512-1"}, indent=2))
        return
    snapshot = out / "source_snapshot"
    env = dict(os.environ, ACCEPT_EULA="Y", OMNI_KIT_DISABLE_TELEMETRY="1",
               PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
               MIMICKIT_CRITIC_EVAL_TIME_BATCH="2",
               PYTORCH_CUDA_ALLOC_CONF="garbage_collection_threshold:0.55")
    subprocess.run([sys.executable, "-u", str(snapshot / trainer.RUNNER_REL), "--frozen-worker",
                    "--motion", args.motion, "--updates", str(args.updates), "--out-dir", str(out)],
                   cwd=ROOT, env=env, check=True)

if __name__ == "__main__":
    main()
