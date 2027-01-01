"""Unified MIRA model: LN+GELU Actor-Critic, 68-D World Model, and Symmetric ADD Discriminator.

Actor defaults to ``[2048, 1024, 512, 256]`` LayerNorm+GELU trunk,
Critic to ``[512, 512, 256]`` LayerNorm+GELU with a single scalar value head,
World Model to ``[2048, 2048, 2048]`` 68-D differentiable Lie dynamics,
and Single-Point Adversarial Discriminator to ``SymmetricADDDiscriminator``
(native ADD ``DiffNormalizer`` + Equal-L2-Gradient ``d_g^{-1/4}`` metric + uniform positive-sign
biased Softplus Smooth-ICNN ``[256, 256]``, single-expectation zero-hyperparameter path-energy GP,
and stationary Cauchy-energy BPTT reward ``dt / (1 + (f(x) - f(0))_+^2)``).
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
    SymmetricADDDiscriminator,
)
from learning.mira.muon import build_ln_gelu_mlp
from learning.mira.world_model import DynamicsModel


DEFAULT_ACTOR_HIDDEN = (2048, 1024, 512, 256)
DEFAULT_CRITIC_HIDDEN = (512, 512, 256)
DEFAULT_DYNAMICS_HIDDEN = (2048, 2048, 2048)
DEFAULT_DISC_HIDDEN = (256, 256)


class MIRAModel(nn.Module):
    """Unified MIRA model: Actor, Critic, World Model, and Symmetric ADD Discriminator."""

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
        disc_hidden = tuple(int(x) for x in config.get("disc_hidden_dims", DEFAULT_DISC_HIDDEN))

        self._actor_layers = build_ln_gelu_mlp(obs_dim, actor_hidden)
        self._action_dist = distribution_gaussian_diag.DistributionGaussianDiagBuilder(
            actor_hidden[-1],
            action_dim,
            std_type=distribution_gaussian_diag.StdType[config.get("actor_std_type", "FIXED")],
            init_std=float(config.get("action_std", 0.05)),
            init_output_scale=float(config.get("actor_init_output_scale", 0.01)),
        )

        self._critic_layers = build_ln_gelu_mlp(obs_dim, critic_hidden)
        self._critic_out = nn.Linear(critic_hidden[-1], 1)
        nn.init.zeros_(self._critic_out.bias)

        if representation is None:
            representation = LieGenCoordRepresentation(env=env)
        self.dynamics = DynamicsModel(
            representation=representation,
            action_dim=action_dim,
            hidden_dims=dyn_hidden,
        )

        self._disc = SymmetricADDDiscriminator(
            in_dim=representation.canonical_residual_dim,
            hidden_dims=disc_hidden,
            num_nonroot=representation.num_nonroot_joints,
            dof_dim=representation.dof_size,
        )

    def eval_actor(self, norm_obs: torch.Tensor):
        return self._action_dist(self._actor_layers(norm_obs))

    def eval_critic(self, norm_obs: torch.Tensor) -> torch.Tensor:
        return self._critic_out(self._critic_layers(norm_obs))

    def eval_reward(self, raw_residual: torch.Tensor, dt: float) -> torch.Tensor:
        return self._disc.reward(raw_residual, dt)

    def get_actor_params(self) -> List[nn.Parameter]:
        return list(self._actor_layers.parameters()) + list(self._action_dist.parameters())

    def get_critic_params(self) -> List[nn.Parameter]:
        return list(self._critic_layers.parameters()) + list(self._critic_out.parameters())

    def get_wm_params(self) -> List[nn.Parameter]:
        return list(self.dynamics.parameters())

    def get_disc_params(self) -> List[nn.Parameter]:
        return self._disc.trainable_params()


__all__ = [
    "DEFAULT_ACTOR_HIDDEN",
    "DEFAULT_CRITIC_HIDDEN",
    "DEFAULT_DISC_HIDDEN",
    "DEFAULT_DYNAMICS_HIDDEN",
    "MIRAModel",
    "MONOTONE_SCHEMA_VERSION",
    "SymmetricADDDiscriminator",
]
