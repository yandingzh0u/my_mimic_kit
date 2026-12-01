# MIRA

MIRA replaces ADD's discriminator with a single monotone ReLU network.
It retains ADD's actor, critic, BCE labels and reward mapping.

Paired policy/reference observations are converted to 64 physical errors:
root position distance, root rotation angle, 14 non-root body position
distances, 14 non-root world-body rotation angles, 28 absolute joint velocity
errors, three root velocity errors and three root angular velocity errors.
Body positions are root-relative in world axes. Rotation angles use a stable
6D-to-quaternion conversion, including rotations near pi.

The original seven evaluator metrics supply running mean-absolute scales,
broadcast to their corresponding components without centering. Inputs are
not averaged before entering the network. The zero Root-relative body
position and duplicate Root body rotation are omitted from the input; the
original seven metrics are reconstructed for evaluation and scale statistics.
One `64 → 341 → 512 → 1` network learns their joint energy `E` using
nonnegative linear layers and ReLU in both hidden layers. The final linear
layer has a learnable scalar bias. The discriminator score is `s(e) = -E(e)`.
Reducing an error while holding the others fixed cannot reduce the score.

The classification loss is the sum of the positive BCE at zero error and
the mean negative BCE on the policy/replay batch; MIRA has no discriminator
logit regularizer. The reward uses ADD's numerically clipped
`-log(1 - sigmoid(s))` mapping, with no extra multiplier. GP is disabled.

Each layer squares its trainable matrix `V` entrywise to form a nonnegative
matrix `P`. The forward pass uses the Almost-Orthogonal Layer (AOL) column
scaling `W = P diag(PᵀP 1)⁻¹ᐟ²`, with zero columns kept at zero.
The implementation computes the column budgets without forming the Gram
matrix. This gives each learned layer a spectral norm of at most one, so
the energy's Lipschitz constant is at most one in normalized error coordinates.

The supported environment uses global, single-frame, 172-dimensional ADD
observations for the 15-body/28-DOF humanoid. Replay retains paired raw
observations so that physical rotation errors can be reconstructed correctly.
PPO minibatches use uniform transition sampling and reference reset times
use the motion library's normal sampling. There are no phase-bin balancing,
reference-centered action, structured-negative, CPL, multi-discriminator or
seven-encoder paths in the maintained MIRA code.

Train backflip for 2000 updates with 8192 environments and seed 0:

```bash
python mimickit/run.py \
  --arg_file PAPER/configs/args/mira_2k_8192_args.txt \
  --env_config PAPER/configs/envs/mira_backflip_env.yaml \
  --out_dir output/mira_backflip
```

The agent configuration is
[`mira_humanoid_agent.yaml`](../data/agents/mira_humanoid_agent.yaml).
Each physical component is divided by its running group scale and by the
square root of the group size.

MIRA uses checkpoint schema 30. Checkpoints from the same AOL model under
the former `MIRAMonotone` name can still be loaded. For strict training
resume, pass the original configuration files saved with that run; the
checkpoint checks their exact bytes. Earlier architectures, including the
direct-weight schema 29, still require their original source and configuration.
[Backflip results](../PAPER/results/backflip.json) summarize the current baseline
and the Löwner ablation. Raw logs and snapshots are described in the
[experiment archive notes](../PAPER/README.md#relocation-and-provenance).

To play a soccer checkpoint trained with the current implementation:

```bash
python mimickit/run.py \
  --arg_file args/mira_humanoid_soccer_cmu_10_02_args.txt \
  --mode test --num_envs 1 --visualize true \
  --model_file /path/to/new/model.pt
```
