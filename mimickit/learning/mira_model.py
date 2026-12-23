"""Unified MIRA model: LN+GELU Actor-Critic, 68-D Lie-GenCoord WM, Harmonic Tracking, and Realism Discriminator.

Actor defaults to ``[2048, 1024, 512, 256]`` LayerNorm+GELU trunk,
Critic to ``[512, 512, 256]`` LayerNorm+GELU with a single scalar value head,
World Model to ``[2048, 2048, 2048]`` Quadrature-Defect Lie-GenCoord dynamics,
Tracking objective to ``HarmonicTrackingScale`` (product-manifold ``T SE(3) x T Q`` SI-homogeneous cumulative harmonic norm, zero single-point disc),
and Adversarial Discriminator to ``DynamicsRealismDiscriminator`` (TRUE distribution-to-distribution
Hypersphere SN-MLP distinguishing real PhysX transitions from imagined WM rollouts).
"""

from __future__ import annotations

from typing import List

import gymnasium.spaces as spaces
import numpy as np
import torch
from torch import nn

import learning.distribution_gaussian_diag as distribution_gaussian_diag
from learning.mira.lie_kinematics import LieGenCoordRepresentation
from learning.mira.monotone import (
    CARRY_FEATURE_SLICES,
    CARRY_GROUPS,
    CARRY_VELOCITY_FEATURE_SLICES,
    CARRY_VELOCITY_GROUPS,
    EXPECTED_GROUPS,
    FEATURE_DIM,
    FEATURE_SLICES,
    METRIC_NAMES,
    MONOTONE_SCHEMA_VERSION,
    ADDPairErrorMetrics,
    DynamicsRealismDiscriminator,
    HarmonicTrackingScale,
    aggregate_error_metrics,
    physical_feature_slices,
)
from learning.mira.muon import build_ln_gelu_mlp
from learning.mira.world_model import DynamicsModel


DEFAULT_ACTOR_HIDDEN = (2048, 1024, 512, 256)
DEFAULT_CRITIC_HIDDEN = (512, 512, 256)
DEFAULT_DYNAMICS_HIDDEN = (2048, 2048, 2048)
DEFAULT_DISC_HIDDEN = 256
DEFAULT_DISC_EMBED = 64


class MIRAModel(nn.Module):
    """Unified MIRA model: Actor, Critic, Lie-GenCoord World Model, Harmonic Tracking, and Realism Discriminator."""

    def __init__(
        self,
        config: dict,
        env,
        representation: LieGenCoordRepresentation | None = None,
    ):
        super().__init__()
        obs_dim = int(np.prod(env.get_obs_space().shape))
        a_space = env.get_action_space()
        if not isinstance(a_space, spaces.Box):
            raise ValueError("MIRA requires continuous Box action spaces")
        action_dim = int(np.prod(a_space.shape))

        actor_hidden = tuple(int(x) for x in config.get("actor_hidden_dims", DEFAULT_ACTOR_HIDDEN))
        critic_hidden = tuple(int(x) for x in config.get("critic_hidden_dims", DEFAULT_CRITIC_HIDDEN))
        dyn_hidden = tuple(int(x) for x in config.get("dynamics_hidden_dims", DEFAULT_DYNAMICS_HIDDEN))
        disc_hidden = int(config.get("disc_hidden", DEFAULT_DISC_HIDDEN))
        disc_embed = int(config.get("disc_embed_dim", DEFAULT_DISC_EMBED))

        # Actor: [2048, 1024, 512, 256] + LayerNorm + GELU -> GaussianDiag head
        self._actor_layers = build_ln_gelu_mlp(obs_dim, actor_hidden)
        a_init_scale = float(config.get("actor_init_output_scale", 0.01))
        a_std_type = distribution_gaussian_diag.StdType[config.get("actor_std_type", "FIXED")]
        a_std = float(config.get("action_std", 0.05))
        self._action_dist = distribution_gaussian_diag.DistributionGaussianDiagBuilder(
            actor_hidden[-1],
            action_dim,
            std_type=a_std_type,
            init_std=a_std,
            init_output_scale=a_init_scale,
        )

        # Single Scalar Critic: [512, 512, 256] + LayerNorm + GELU -> scalar value
        self._critic_layers = build_ln_gelu_mlp(obs_dim, critic_hidden)
        self._critic_out = nn.Linear(critic_hidden[-1], 1)
        nn.init.zeros_(self._critic_out.bias)

        # Differentiable Quadrature-Defect Lie-GenCoord World Model
        if representation is None:
            representation = LieGenCoordRepresentation(env=env)
        self.dynamics = DynamicsModel(
            representation=representation,
            action_dim=action_dim,
            hidden_dims=dyn_hidden,
        )

        # Product-manifold SI-homogeneous cumulative harmonic tracking scale
        self._pair_metrics = ADDPairErrorMetrics(env)
        self._track_scale = HarmonicTrackingScale(
            in_dim=representation.canonical_residual_dim,
            err_dim=representation.physical_error_dim,
            num_nonroot_joints=representation.num_nonroot_joints,
            dof_size=representation.dof_size,
        )
        # True Distribution-to-Distribution Dynamics Realism Discriminator (P_PhysX vs P_WM)
        self._disc = DynamicsRealismDiscriminator(
            in_dim=representation.transition_feature_dim(action_dim),
            hidden=disc_hidden,
            embed_dim=disc_embed,
        )

    def eval_actor(self, norm_obs: torch.Tensor):
        return self._action_dist(self._actor_layers(norm_obs))

    def eval_critic(self, norm_obs: torch.Tensor) -> torch.Tensor:
        return self._critic_out(self._critic_layers(norm_obs))

    def eval_reward(self, raw_residual: torch.Tensor, dt: float) -> torch.Tensor:
        return self._track_scale.forward_reward(raw_residual, dt)

    def pair_to_error_metrics(self, policy: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        return self._pair_metrics(policy, reference)

    def get_actor_params(self) -> List[nn.Parameter]:
        return list(self._actor_layers.parameters()) + list(self._action_dist.parameters())

    def get_critic_params(self) -> List[nn.Parameter]:
        return list(self._critic_layers.parameters()) + list(self._critic_out.parameters())

    def get_wm_params(self) -> List[nn.Parameter]:
        return list(self.dynamics.parameters())

    def get_disc_params(self) -> List[nn.Parameter]:
        return list(self._disc.parameters())


__all__ = [
    "ADDPairErrorMetrics",
    "CARRY_FEATURE_SLICES",
    "CARRY_GROUPS",
    "CARRY_VELOCITY_FEATURE_SLICES",
    "CARRY_VELOCITY_GROUPS",
    "DEFAULT_ACTOR_HIDDEN",
    "DEFAULT_CRITIC_HIDDEN",
    "DEFAULT_DISC_EMBED",
    "DEFAULT_DISC_HIDDEN",
    "DEFAULT_DYNAMICS_HIDDEN",
    "DynamicsRealismDiscriminator",
    "EXPECTED_GROUPS",
    "FEATURE_DIM",
    "FEATURE_SLICES",
    "HarmonicTrackingScale",
    "METRIC_NAMES",
    "MIRAModel",
    "MONOTONE_SCHEMA_VERSION",
    "aggregate_error_metrics",
    "physical_feature_slices",
]
