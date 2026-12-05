"""Unified MIRA model: LN+GELU Actor-Critic, Lie-GenCoord World Model, and Monotone CMNN.

Actor defaults to SuperMimic's ``[2048, 1024, 512, 256]`` LayerNorm+GELU trunk,
Critic to ``[512, 512, 256]`` LayerNorm+GELU, World Model to ``[2048, 2048, 2048]``
Lie-GenCoord dynamics, and Discriminator to MIRA's anchored, componentwise
monotone, 1-Lipschitz CMNN over physical error channels.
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
    HIDDEN_WIDTHS,
    METRIC_NAMES,
    MONOTONE_SCHEMA_VERSION,
    ADDPairErrorMetrics,
    MixedELU,
    PhysicalErrorNormalizer,
    PositiveDiagonalRescaling,
    PositiveWeight,
    aggregate_error_metrics,
    aggregate_physical_groups,
    physical_feature_slices,
    positive_diagonal_linear,
)
from learning.mira.muon import build_ln_gelu_mlp
from learning.mira.world_model import DynamicsModel


DEFAULT_ACTOR_HIDDEN = (2048, 1024, 512, 256)
DEFAULT_CRITIC_HIDDEN = (512, 512, 256)
DEFAULT_DYNAMICS_HIDDEN = (2048, 2048, 2048)


class MIRAModel(nn.Module):
    """Welded MIRA model combining SuperMimic WM+Actor-Critic and MIRA CMNN."""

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

        # Critic: [512, 512, 256] + LayerNorm + GELU -> scalar value
        self._critic_layers = build_ln_gelu_mlp(obs_dim, critic_hidden)
        self._critic_out = nn.Linear(critic_hidden[-1], 1)
        nn.init.zeros_(self._critic_out.bias)

        # Differentiable Lie-GenCoord World Model
        if representation is None:
            representation = LieGenCoordRepresentation(env=env)
        self.dynamics = DynamicsModel(
            representation=representation,
            action_dim=action_dim,
            hidden_dims=dyn_hidden,
        )

        # MIRA Monotone 1-Lipschitz CMNN Discriminator
        self._pair_metrics = ADDPairErrorMetrics(env)
        w0, w1 = HIDDEN_WIDTHS
        self._disc_energy = nn.Sequential(
            positive_diagonal_linear(self._pair_metrics.feature_dim, w0),
            MixedELU(),
            positive_diagonal_linear(w0, w1),
            MixedELU(),
            positive_diagonal_linear(w1, 1, bias=False),
        )
        self._anchor_logit = nn.Parameter(torch.zeros(()))

    def eval_actor(self, norm_obs: torch.Tensor):
        return self._action_dist(self._actor_layers(norm_obs))

    def eval_critic(self, norm_obs: torch.Tensor) -> torch.Tensor:
        return self._critic_out(self._critic_layers(norm_obs))

    def eval_disc_raw(self, disc_obs: torch.Tensor) -> torch.Tensor:
        feature_dim = self._pair_metrics.feature_dim
        if disc_obs.ndim != 2 or disc_obs.shape[-1] != feature_dim:
            raise ValueError(f"MIRA expects {feature_dim} normalized physical errors")
        anchor = disc_obs.new_zeros((1, feature_dim))
        energy = self._disc_energy(torch.cat((disc_obs, anchor), dim=0))
        return self._anchor_logit - (energy[:-1] - energy[-1:])

    def eval_disc(self, disc_obs: torch.Tensor) -> torch.Tensor:
        return self.eval_disc_raw(disc_obs)

    def pair_to_error_metrics(self, policy: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        return self._pair_metrics(policy, reference)

    @staticmethod
    def aggregate_error_metrics(features: torch.Tensor) -> torch.Tensor:
        return aggregate_error_metrics(features)

    def get_actor_params(self) -> List[nn.Parameter]:
        return list(self._actor_layers.parameters()) + list(self._action_dist.parameters())

    def get_critic_params(self) -> List[nn.Parameter]:
        return list(self._critic_layers.parameters()) + list(self._critic_out.parameters())

    def get_wm_params(self) -> List[nn.Parameter]:
        return list(self.dynamics.parameters())

    def get_disc_params(self) -> List[nn.Parameter]:
        return list(self._disc_energy.parameters()) + [self._anchor_logit]

    def get_disc_logit_weights(self) -> torch.Tensor:
        return self._disc_energy[-1].weight.flatten()

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        for index in (0, 2, 4):
            prefix_weight = f"{prefix}_disc_energy.{index}.parametrizations.weight."
            for suffix in ("original", "1.log_q"):
                key = prefix_weight + suffix
                value = state_dict.get(key)
                if value is not None and (not value.is_floating_point() or not torch.isfinite(value).all()):
                    error_msgs.append("Invalid CMNN weight parameter: " + key)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )


__all__ = [
    "ADDPairErrorMetrics",
    "CARRY_FEATURE_SLICES",
    "CARRY_GROUPS",
    "CARRY_VELOCITY_FEATURE_SLICES",
    "CARRY_VELOCITY_GROUPS",
    "DEFAULT_ACTOR_HIDDEN",
    "DEFAULT_CRITIC_HIDDEN",
    "DEFAULT_DYNAMICS_HIDDEN",
    "EXPECTED_GROUPS",
    "FEATURE_DIM",
    "FEATURE_SLICES",
    "HIDDEN_WIDTHS",
    "METRIC_NAMES",
    "MIRAModel",
    "MONOTONE_SCHEMA_VERSION",
    "MixedELU",
    "PhysicalErrorNormalizer",
    "PositiveDiagonalRescaling",
    "PositiveWeight",
    "aggregate_error_metrics",
    "aggregate_physical_groups",
    "physical_feature_slices",
    "positive_diagonal_linear",
]
