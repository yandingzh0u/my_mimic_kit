#!/usr/bin/env python3
"""Train the structured monotone SLL discriminator in a frozen Backflip run."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys

import run_mira_diagonal as trainer


def replace_once(path, original, replacement):
    source = path.read_text()
    if source.count(original) != 1:
        raise ValueError(f"Could not locate patch in {path}: {original[:100]}")
    path.write_text(source.replace(original, replacement))


def patch_logging(snapshot):
    # Freeze the same logging correction in both arms. Backward already ran
    # when the accumulator receives these scalars.
    path = snapshot / 'mimickit/learning/mira_monotone_agent.py'
    replace_once(path, '"disc_cls_loss": cls_loss.detach(),',
                 '"disc_cls_loss": cls_loss.detach().clone(),')


def patch_sll(snapshot):
    learning = snapshot / 'mimickit/learning'
    for name in ('mira_monotone_sll.py', 'mira_monotone_sll_cuda.py'):
        shutil.copyfile(Path(__file__).with_name(name), learning / name)
    model = learning / 'mira_monotone_model.py'
    replace_once(model, 'from learning.add_model import ADDModel',
                 'from learning.add_model import ADDModel\nfrom learning.mira_monotone_sll import MonotoneSLLBlock')
    replace_once(model, 'MONOTONE_SCHEMA_VERSION = 30', 'MONOTONE_SCHEMA_VERSION = 34')
    replace_once(model, 'HIDDEN_WIDTHS = (341, 512)', 'HIDDEN_WIDTHS = (64,)')
    replace_once(model, '''        self._disc_energy = nn.Sequential(
            NonnegativeNormalizedLinear(self._pair_metrics.feature_dim, HIDDEN_WIDTHS[0]), nn.ReLU(),
            NonnegativeNormalizedLinear(HIDDEN_WIDTHS[0], HIDDEN_WIDTHS[1]), nn.ReLU(),
            NonnegativeNormalizedLinear(HIDDEN_WIDTHS[1], 1))''', '''        dim = self._pair_metrics.feature_dim
        self._disc_energy = nn.Sequential(
            MonotoneSLLBlock(dim), NonnegativeNormalizedLinear(dim, 1))''')
    replace_once(model, '        return -self._disc_energy(disc_obs)', '''        block, readout = self._disc_energy
        return -block.energy(disc_obs, readout.effective_weight(), readout.bias)''')
    agent = learning / 'mira_monotone_agent.py'
    replace_once(agent, 'q_free_nonnegative_normalized_dense', 'sparse_monotone_sll_residual')
    replace_once(agent, 'forward_q_free_diagonal_normalization', 'absolute_gram_row_sums_and_nonnegative_readout')

    runner = snapshot / trainer.RUNNER_REL
    source = runner.read_text()
    start = source.index('    def layout(agent):')
    finish = source.index('    def fixed_probe(agent):', start)
    source = source[:start] + '''    def layout(agent):
        model = agent._model
        assert FEATURE_DIM == 64 and int(model._monotone_schema_version) == MONOTONE_SCHEMA_VERSION
        block, readout = model._disc_energy
        assert type(block) is model_module.MonotoneSLLBlock
        assert block.raw_amplitude.shape == block.raw_threshold.shape == (FEATURE_DIM, FEATURE_DIM)
        assert type(readout) is NonnegativeNormalizedLinear
        assert readout.raw_weight.shape == (1, FEATURE_DIM)
        optimizer_params = [p for group in agent._disc_optimizer._optimizer.param_groups for p in group['params']]
        assert len({id(p) for p in optimizer_params}) == len(optimizer_params)
        assert {id(p) for p in model.get_disc_params()} == {id(p) for p in optimizer_params}
        return block, readout

    @torch.no_grad()
    def effective_weights(layers):
        block, readout = layers
        amplitude, threshold, budget, gain = block.factors()
        assert all(bool(torch.isfinite(t).all()) for t in (amplitude, threshold, budget, gain))
        assert bool((budget > 0).all()) and bool((threshold >= 0).all())
        gain = gain.cpu().double()
        offdiag = gain + gain.T - 2 * torch.diag(gain.diagonal())
        full_gram = torch.diag(offdiag.sum(1) + gain.diagonal()) - offdiag
        return [full_gram, readout.effective_weight().detach().cpu().double()]

    @torch.no_grad()
    def verify_weights(weights):
        full_gram, readout = weights
        eig = torch.linalg.eigvalsh(full_gram)
        norm = float(readout.norm())
        assert float(eig.min()) >= -1e-6 and float(eig.max()) <= 1.000001
        assert bool((readout >= 0).all()) and norm <= 1.000001
        return [1.0, norm], [{"full_active_gram_max_eigenvalue": float(eig.max()),
                              "full_active_gram_min_eigenvalue": float(eig.min())}]

''' + source[finish:]
    start = source.index('        saved_raw_weights =')
    finish = source.index('        current_layers =', start)
    source = source[:start] + source[finish:]
    runner.write_text(source)
    replace_once(runner, '    dimensions = (FEATURE_DIM, *model_module.HIDDEN_WIDTHS, 1)\n    layer_indices = (0, 2, 4)\n', '')
    replace_once(runner, 'sum(weight.numel() for weight in weights)', 'FEATURE_DIM ** 2 + FEATURE_DIM')
    replace_once(runner, 'sum(weight.numel() for weight in effective_weights(current_layers))',
                 'FEATURE_DIM ** 2 + FEATURE_DIM')
    replace_once(runner, 'if name.endswith(".raw_weight"):',
                 'if name.endswith((".raw_weight", ".raw_amplitude", ".raw_threshold")):')
    replace_once(runner, '            z = normalized[:64].detach().requires_grad_(True)',
                 '            z = normalized[:512].detach().requires_grad_(True)')
    replace_once(runner, '            return {"finite_checks_passed": True, "exact_spectral_norms": norms,', '''            with torch.no_grad():
                block, readout = layers
                _, threshold, _, _ = block.factors()
                readout_weight = readout.effective_weight().flatten()
                centered = gradient - gradient.mean(0)
                gate_fraction = float((block._hinges(z, threshold) > 0).float().mean())
                linear = normalized @ readout_weight
                correction = linear + rollout_score + readout.bias.squeeze()
                correction_std = float(correction.std(unbiased=False))
                linear_std = float(linear.std(unbiased=False))
                zero = torch.zeros_like(z[:1])
                assert bool((block(zero) == 0).all())
                ordered = -model.eval_disc(z + .01 * torch.sigmoid(z)) + score.detach()
                assert float(ordered.min()) >= -2e-5
            return {"finite_checks_passed": True, "exact_spectral_norms": norms,
                    "sll_gate_fraction": gate_fraction,
                    "sll_gradient_variation_RMS": float(centered.norm(dim=-1).square().mean().sqrt()),
                    "sll_correction_std": correction_std, "sll_linear_std": linear_std,
                    "sll_ordered_energy_difference_min": float(ordered.min()),''')
    replace_once(runner, 'MIRA64_q_free_nonnegative_normalized_weights', 'MIRA64_sparse_monotone_SLL')
    compile(model.read_text(), str(model), 'exec')
    compile(runner.read_text(), str(runner), 'exec')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--updates', type=int, default=100)
    parser.add_argument('--baseline', action='store_true')
    parser.add_argument('--freeze-only', action='store_true')
    args = parser.parse_args()
    if not 3 <= args.updates <= 2000:
        parser.error('--updates must be between 3 and 2000')
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    trainer.freeze(argparse.Namespace(out_dir=out, updates=args.updates, motion='backflip',
                                     freeze_only=True, preflight=False))
    snapshot = out / 'source_snapshot'
    patch_logging(snapshot)
    if not args.baseline:
        patch_sll(snapshot)
    baseline = trainer.ROOT / 'output/mira_qfree_backflip_2000_8192_seed0_20261128/initial_state.json'
    if baseline.is_file():
        initial = json.loads(baseline.read_text())
        trainer.save(out / 'expected_initialization.json', {
            'source': str(baseline), **{key: initial[key] for key in (
                'actor_initial_sha256', 'critic_initial_sha256')}})
    manifest_path = out / 'source_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['arm'] = 'q_free' if args.baseline else 'sparse_monotone_sll'
    manifest['files'] = {str(path.relative_to(snapshot)): trainer.sha(path)
                         for path in sorted(snapshot.rglob('*')) if path.is_file()}
    trainer.save(manifest_path, manifest)
    if args.freeze_only:
        return
    env = dict(os.environ, ACCEPT_EULA='Y', OMNI_KIT_DISABLE_TELEMETRY='1',
               PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
               MIMICKIT_CRITIC_EVAL_TIME_BATCH='2',
               PYTORCH_CUDA_ALLOC_CONF='garbage_collection_threshold:0.55')
    os.execve(sys.executable, [sys.executable, '-u', str(snapshot / trainer.RUNNER_REL),
                               '--frozen-worker', '--updates', str(args.updates),
                               '--out-dir', str(out)], env)


if __name__ == '__main__':
    main()
