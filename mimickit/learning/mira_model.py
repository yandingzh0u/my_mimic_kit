"""Unified MIRA model: LN+GELU Actor-Critic, 68-D World Model, SI Physical Metric, and Native Pos60 ADD Discriminator.

Actor defaults to ``[2048, 1024, 512, 256]`` LayerNorm+GELU trunk,
Critic to ``[512, 512, 256]`` LayerNorm+GELU with a single scalar value head,
World Model to ``[2048, 2048, 2048]`` 68-D dynamics,
Tracking scale to ``GeometricManifoldMetric`` (subsystem-balanced SI physical error normalization),
and Single-Point Adversarial Discriminator to ``PositiveOrthantADDDiscriminator`` (native 1024-512-1
unconstrained ADD MLP with Both-GP=2.0, logit_reg=0.01, and capped non-vanishing gap-exp reward).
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
    MONOTONE_SCHEMA_VERSION,
    GeometricManifoldMetric,
    PositiveOrthantADDDiscriminator,
)
from learning.mira.muon import build_ln_gelu_mlp
from learning.mira.world_model import DynamicsModel


DEFAULT_ACTOR_HIDDEN = (2048, 1024, 512, 256)
DEFAULT_CRITIC_HIDDEN = (512, 512, 256)
DEFAULT_DYNAMICS_HIDDEN = (2048, 2048, 2048)
DEFAULT_DISC_HIDDEN_DIMS = (1024, 512)
DEFAULT_DISC_ACTIVATION = "relu"
DEFAULT_DISC_GP_WEIGHT = 2.0
DEFAULT_DISC_LOGIT_REG = 0.01
DEFAULT_DISC_LOGIT_INIT = 0.05


class MIRAModel(nn.Module):
    """Unified MIRA model: Actor, Critic, World Model, SI Physical Scale, and Native Pos60 ADD Discriminator."""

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
        disc_hidden = tuple(int(x) for x in config.get("disc_hidden_dims", DEFAULT_DISC_HIDDEN_DIMS))
        disc_act = str(config.get("disc_activation", DEFAULT_DISC_ACTIVATION))
        disc_gp = float(config.get("disc_gp_weight", DEFAULT_DISC_GP_WEIGHT))
        disc_lreg = float(config.get("disc_logit_reg", DEFAULT_DISC_LOGIT_REG))
        disc_linit = float(config.get("disc_logit_init_scale", DEFAULT_DISC_LOGIT_INIT))

        # Actor: [2048, 1024, 512, 256] + LayerNorm + GELU -> GaussianDiag head
        self._actor_layers = build_ln_gelu_mlp(obs_dim, actor_hidden)
        self._action_dist = distribution_gaussian_diag.DistributionGaussianDiagBuilder(
            actor_hidden[-1],
            action_dim,
            std_type=distribution_gaussian_diag.StdType[config.get("actor_std_type", "FIXED")],
            init_std=float(config.get("action_std", 0.05)),
            init_output_scale=float(config.get("actor_init_output_scale", 0.01)),
        )

        # Single Scalar Critic: [512, 512, 256] + LayerNorm + GELU -> scalar value
        self._critic_layers = build_ln_gelu_mlp(obs_dim, critic_hidden)
        self._critic_out = nn.Linear(critic_hidden[-1], 1)
        nn.init.zeros_(self._critic_out.bias)

        # Differentiable World Model
        if representation is None:
            representation = LieGenCoordRepresentation(env=env)
        self.dynamics = DynamicsModel(
            representation=representation,
            action_dim=action_dim,
            hidden_dims=dyn_hidden,
        )

        # Subsystem-balanced SI physical error normalization
        self._track_scale = GeometricManifoldMetric(
            in_dim=representation.canonical_residual_dim,
            err_dim=representation.physical_error_dim,
            num_nonroot_joints=representation.num_nonroot_joints,
            dof_size=representation.dof_size,
        )
        # Native unconstrained Official ADD discriminator on positive-orthant physical errors
        self._disc = PositiveOrthantADDDiscriminator(
            err_dim=self._track_scale.err_dim,
            hidden_dims=disc_hidden,
            activation=disc_act,
            logit_init_scale=disc_linit,
            gp_weight=disc_gp,
            logit_reg=disc_lreg,
        )

    def eval_actor(self, norm_obs: torch.Tensor):
        return self._action_dist(self._actor_layers(norm_obs))

    def eval_critic(self, norm_obs: torch.Tensor) -> torch.Tensor:
        return self._critic_out(self._critic_layers(norm_obs))

    def eval_reward(
        self,
        raw_residual: torch.Tensor,
        dt: float,
    ) -> torch.Tensor:
        if not bool(self._disc.initialized.item()):
            return self._track_scale.forward_reward(raw_residual, dt)
        z_prior = self._track_scale.raw_to_normalized(raw_residual)
        return self._disc.forward_reward(z_prior, dt)

    def get_actor_params(self) -> List[nn.Parameter]:
        return list(self._actor_layers.parameters()) + list(self._action_dist.parameters())

    def get_critic_params(self) -> List[nn.Parameter]:
        return list(self._critic_layers.parameters()) + list(self._critic_out.parameters())

    def get_wm_params(self) -> List[nn.Parameter]:
        return list(self.dynamics.parameters())

    def get_disc_params(self) -> List[nn.Parameter]:
        return list(self._disc.parameters())


__all__ = [
    "DEFAULT_ACTOR_HIDDEN",
    "DEFAULT_CRITIC_HIDDEN",
    "DEFAULT_DISC_ACTIVATION",
    "DEFAULT_DISC_GP_WEIGHT",
    "DEFAULT_DISC_HIDDEN_DIMS",
    "DEFAULT_DISC_LOGIT_INIT",
    "DEFAULT_DISC_LOGIT_REG",
    "DEFAULT_DYNAMICS_HIDDEN",
    "GeometricManifoldMetric",
    "MIRAModel",
    "MONOTONE_SCHEMA_VERSION",
    "PositiveOrthantADDDiscriminator",
]
