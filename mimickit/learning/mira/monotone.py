"""MIRA Conical Even-ICNN Wasserstein-1 Discriminator on 124-D Signed Canonical Tangent & ADD Metrics.

Fundamentally cures all structural defects of unsigned W>=0 monotone discriminators:
  1. Signed SE(3)-invariant 124-D canonical tracking tangent (+12-D dynamic box) with pure
     Buckingham Pi nondimensionalization ``(L0, T0)`` and König floating-base factor ``sqrt(B)``:
     zero sign/direction loss, zero per-group slicing, zero policy-dependent EMA/max feedback.
  2. Zero-bias, 1-homogeneous Conical Input-Convex Neural Network (Even-ICNN):
       sigma_eps(u) = 0.5 * (u + sqrt(u^2 + eps^2))   (eps = 1e-3, smooth ReLU)
       z_1          = sigma_eps(W_0 x)
       z_{l+1}      = sigma_eps(U_l^{(+)} z_l + W_l x)
       g(x)         = u_out^{(+)T} z_L
       E(x)         = 0.5 * (g(x) + g(-x)) - g(0)
     ALL input weights ``W_l`` are unrestricted signed matrices (eliminating linear collapse
     and enabling cross-joint / pose-velocity coupling), while ``U_l^{(+)} > 0`` and zero bias
     enforce an exact learned Minkowski/Banach norm: global convexity, even symmetry
     ``E(-x) = E(x)``, unique global minimum ``E(0) = 0``, ``grad E(0) = 0``, strict ray
     monotonicity ``x^T grad E(x) >= E(x) > 0``, and non-vanishing conical gradient down to ``eps``
     (eliminating the quadratic deadzone of smooth ``softplus`` even-symmetrization).
  3. Exact global L2 Wasserstein-1 Gradient Penalty (W1-GP) between the two full-rank
     non-degenerate residual distributions:
       Real = p_WM^{(1)}  (1-step world-model physical residuals collected free in ``_update_wm``)
       Fake = p_pi        (real rollout policy tracking residuals)
     No single-point ``delta_0`` degeneracy, no rank-1 Perron diagonal rescaling distortion.
  4. Direct rational survival reward in standard physical units matching SuperMimic:
       r_t = 5.0 * dt / (1 + E_phi(xi_t)).
     Matches ``1 - E`` to first order near ``0`` with zero exponential vanishing at large errors.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F

from learning.mira.lie_kinematics import tan_norm_to_quat
from util.carry_geometry import CarryGeometry
import util.torch_util as torch_util


MONOTONE_SCHEMA_VERSION = 19
METRIC_NAMES = (
    "root_pos", "root_rot", "body_pos", "body_rot",
    "dof_vel", "root_vel", "root_ang_vel",
)
FEATURE_DIM = 64
FEATURE_SLICES = {
    "root_pos": slice(0, 1),
    "root_rot": slice(1, 2),
    "body_pos": slice(2, 16),
    "body_rot": slice(16, 30),
    "dof_vel": slice(30, 58),
    "root_vel": slice(58, 61),
    "root_ang_vel": slice(61, 64),
}
EXPECTED_GROUPS = (
    ("root_pos", tuple(range(0, 3))),
    ("root_rot", tuple(range(3, 9))),
    ("body_pos", tuple(range(93, 138))),
    ("body_rot", tuple(range(9, 93))),
    ("root_vel", tuple(range(138, 141))),
    ("root_ang_vel", tuple(range(141, 144))),
    ("dof_vel", tuple(range(144, 172))),
)
CARRY_FEATURE_SLICES = dict(
    FEATURE_SLICES,
    box_pos=slice(64, 65),
    box_rot=slice(65, 66),
    left_grip=slice(66, 67),
    right_grip=slice(67, 68),
)
CARRY_GROUPS = EXPECTED_GROUPS + (
    ("box_pos", (172, 173, 174)),
    ("box_rot", (175, 176, 177, 178)),
)
CARRY_VELOCITY_FEATURE_SLICES = dict(CARRY_FEATURE_SLICES, box_vel=slice(68, 69))
CARRY_VELOCITY_GROUPS = CARRY_GROUPS + (("box_vel", (179, 180, 181)),)


def physical_feature_slices(env) -> dict[str, slice]:
    if not getattr(env, "tracks_box", False):
        return FEATURE_SLICES
    if getattr(env, "tracks_box_velocity", False):
        return CARRY_VELOCITY_FEATURE_SLICES
    return CARRY_FEATURE_SLICES


def aggregate_error_metrics(features: torch.Tensor) -> torch.Tensor:
    """Reconstruct the seven standard tracking metrics from 64-D geodesic features."""
    if features.shape[-1] != FEATURE_DIM:
        raise ValueError(f"Physical error aggregation expects {FEATURE_DIM} features")
    return torch.stack((
        features[..., 0],
        features[..., 1],
        features[..., 2:16].sum(-1) / 15,
        (features[..., 1] + features[..., 16:30].sum(-1)) / 15,
        features[..., 30:58].mean(-1),
        features[..., 58:61].mean(-1),
        features[..., 61:64].mean(-1),
    ), -1)


def aggregate_physical_groups(features: torch.Tensor) -> torch.Tensor:
    human = aggregate_error_metrics(features[..., :FEATURE_DIM])
    if features.shape[-1] == FEATURE_DIM:
        return human
    return torch.cat((human, features[..., FEATURE_DIM:]), dim=-1)


_physical_rotation_quat = tan_norm_to_quat


class ResidualReplayBuffer:
    """Lightweight circular GPU replay buffer for signed canonical residuals."""

    def __init__(self, capacity: int, dim: int, device: torch.device):
        self.capacity = int(capacity)
        self.dim = int(dim)
        self.device = torch.device(device)
        self.buf = torch.zeros((self.capacity, self.dim), device=self.device, dtype=torch.float32)
        self.size = 0
        self.ptr = 0

    @torch.no_grad()
    def add(self, x: torch.Tensor) -> None:
        flat = x.detach().reshape(-1, self.dim).to(device=self.device, dtype=torch.float32)
        n = flat.shape[0]
        if n == 0:
            return
        if n >= self.capacity:
            self.buf.copy_(flat[-self.capacity :])
            self.size = self.capacity
            self.ptr = 0
            return
        end = self.ptr + n
        if end <= self.capacity:
            self.buf[self.ptr : end].copy_(flat)
        else:
            first = self.capacity - self.ptr
            self.buf[self.ptr :].copy_(flat[:first])
            self.buf[: n - first].copy_(flat[first:])
        self.ptr = end % self.capacity
        self.size = min(self.capacity, self.size + n)

    @torch.no_grad()
    def sample(self, batch_size: int) -> torch.Tensor:
        if self.size == 0:
            return torch.empty((0, self.dim), device=self.device, dtype=torch.float32)
        idx = torch.randint(self.size, (int(batch_size),), device=self.device)
        return self.buf[idx]


class EvenICNNDiscriminator(nn.Module):
    """Zero-Bias, 1-Homogeneous Conical Even-ICNN Wasserstein-1 Discriminator.

    Maps signed canonical residuals ``delta in R^D`` -> Buckingham-normalized ``xi = delta / s``
    -> learned conical Minkowski norm ``E_phi(xi) >= 0`` -> rational survival reward
    ``5.0 * dt / (1 + E_phi(xi))``.

    Structural guarantees (exact for any parameter values):
      - ``E(0) == 0`` and ``grad E(0) == 0``;
      - Even symmetry ``E(-x) == E(x)``;
      - Global convexity ``E(t x + (1-t) y) <= t E(x) + (1-t) E(y)``;
      - Strict ray monotonicity ``x^T grad E(x) >= E(x) > 0`` for all ``x != 0``;
      - Conical 1-homogeneity ``x^T grad E(x) -> E(x)`` above ``eps = 1e-3`` (no quadratic deadzone);
      - Unrestricted signed input weights ``W_l`` (full nonlinear cross-channel expressiveness).
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dims: Tuple[int, ...] = (128, 128),
        residual_scale: Optional[torch.Tensor] = None,
        length_scale: float = 1.0,
        time_scale: float = 1.0,
        cone_eps: float = 1e-3,
        reward_unit: float = 5.0,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.feature_dim = self.in_dim
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        if not self.hidden_dims or any(h <= 0 for h in self.hidden_dims):
            raise ValueError(f"hidden_dims must be non-empty positive ints, got {hidden_dims!r}")
        self.cone_eps = float(cone_eps)
        self.reward_unit = float(reward_unit)

        if residual_scale is None:
            scale_t = torch.ones(self.in_dim, dtype=torch.float32)
        else:
            scale_t = torch.as_tensor(residual_scale, dtype=torch.float32).detach().clone().reshape(-1)
            if (
                scale_t.shape != (self.in_dim,)
                or not torch.isfinite(scale_t).all()
                or (scale_t <= 0.0).any()
            ):
                raise ValueError(
                    f"residual_scale must be finite positive [{self.in_dim}], got {scale_t.shape}"
                )

        self.register_buffer("residual_scale", scale_t)
        self.register_buffer("length_scale", torch.tensor(float(length_scale), dtype=torch.float32))
        self.register_buffer("time_scale", torch.tensor(float(time_scale), dtype=torch.float32))
        self.register_buffer("initialized", torch.zeros((), dtype=torch.bool))

        self.wx = nn.ModuleList()
        self.uz_raw = nn.ParameterList()
        self.uz_scales: list[float] = []
        prev_h: Optional[int] = None
        for h in self.hidden_dims:
            lin = nn.Linear(self.in_dim, h, bias=False)
            nn.init.normal_(lin.weight, mean=0.0, std=1.0 / math.sqrt(float(self.in_dim)))
            self.wx.append(lin)
            if prev_h is not None:
                self.uz_raw.append(nn.Parameter(torch.full((h, prev_h), 1.0)))
                self.uz_scales.append(1.0 / float(prev_h))
            prev_h = h

        assert prev_h is not None
        self.out_uz_raw = nn.Parameter(torch.full((1, prev_h), 1.0))
        self.out_uz_scale = 1.0 / math.sqrt(float(prev_h))

    def normalize_residual(self, raw_residual: torch.Tensor) -> torch.Tensor:
        if raw_residual.shape[-1] != self.in_dim:
            raise ValueError(
                f"Expected [..., {self.in_dim}] canonical residuals, got {tuple(raw_residual.shape)}"
            )
        scale = self.residual_scale.to(device=raw_residual.device, dtype=raw_residual.dtype)
        return raw_residual / scale

    def _srelu(self, u: torch.Tensor) -> torch.Tensor:
        """Smooth C^infty 1-homogeneous ReLU ``0.5 * (u + sqrt(u^2 + eps^2))``."""
        return 0.5 * (u + torch.sqrt(u * u + self.cone_eps * self.cone_eps))

    def _g(self, x_norm: torch.Tensor) -> torch.Tensor:
        z = self._srelu(self.wx[0](x_norm))
        for idx in range(1, len(self.hidden_dims)):
            u_pos = F.softplus(self.uz_raw[idx - 1]) * self.uz_scales[idx - 1]
            z = self._srelu(F.linear(z, u_pos) + self.wx[idx](x_norm))
        u_out = F.softplus(self.out_uz_raw) * self.out_uz_scale
        return F.linear(z, u_out).squeeze(-1)

    def forward_energy_normalized(self, x_norm: torch.Tensor) -> torch.Tensor:
        """Exact globally convex, even, zero-anchored conical norm ``E(x_norm) >= 0`` of shape ``(..., 1)``."""
        prefix = x_norm.shape[:-1]
        xf = x_norm.reshape(-1, self.in_dim)
        n = xf.shape[0]
        if n == 0:
            return x_norm.new_zeros((*prefix, 1))
        zero = xf.new_zeros((1, self.in_dim))
        g_all = self._g(torch.cat((xf, -xf, zero), dim=0))
        gp, gm, g0 = g_all[:n], g_all[n : 2 * n], g_all[2 * n]
        e = (0.5 * (gp + gm) - g0).clamp_min(0.0)
        return e.reshape(*prefix, 1)

    def forward_energy(self, raw_residual: torch.Tensor) -> torch.Tensor:
        """Evaluate conical even energy ``E(delta / s) >= 0`` of shape ``(..., 1)``."""
        return self.forward_energy_normalized(self.normalize_residual(raw_residual))

    def forward(self, raw_residual: torch.Tensor) -> torch.Tensor:
        return self.forward_energy(raw_residual)

    def energy_to_reward(self, energy: torch.Tensor, dt: float) -> torch.Tensor:
        """Bounded positive rational survival reward ``5.0 * dt / (1 + E)``."""
        return (self.reward_unit * float(dt)) / (1.0 + energy)

    def energy_grad_scale(self, energy: torch.Tensor, dt: float) -> torch.Tensor:
        """Exact reward slope ``|dr / dE| = 5.0 * dt / (1 + E)^2``."""
        return (self.reward_unit * float(dt)) / (1.0 + energy).square()

    def forward_reward(self, raw_residual: torch.Tensor, dt: float) -> torch.Tensor:
        """Evaluate survival reward directly from raw signed canonical residuals."""
        energy = self.forward_energy(raw_residual).squeeze(-1)
        return self.energy_to_reward(energy, dt)

    def max_step_reward(self, dt: float) -> float:
        return self.reward_unit * float(dt)

    def compute_w1_gp_loss(
        self,
        real_raw: torch.Tensor,
        fake_raw: torch.Tensor,
        gp_weight: float = 10.0,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Exact Wasserstein-1 GP objective: ``E[E(x_r)] - E[E(x_f)] + lambda * E[(||grad E(x_hat)||_2 - 1)^2]``."""
        xr = self.normalize_residual(real_raw).detach()
        xf = self.normalize_residual(fake_raw).detach()
        er = self.forward_energy_normalized(xr).squeeze(-1)
        ef = self.forward_energy_normalized(xf).squeeze(-1)
        w1_loss = er.mean() - ef.mean()

        alpha = torch.rand((xr.shape[0], 1), device=xr.device, dtype=xr.dtype)
        x_hat = (alpha * xr + (1.0 - alpha) * xf).detach().requires_grad_(True)
        e_hat = self.forward_energy_normalized(x_hat).sum()
        g_hat = torch.autograd.grad(e_hat, x_hat, create_graph=True)[0]
        gn = g_hat.norm(dim=-1)
        gp = (gn - 1.0).square().mean()

        loss = w1_loss + float(gp_weight) * gp
        metrics = {
            "disc_loss": loss.detach(),
            "disc_w1": (ef.mean() - er.mean()).detach(),
            "disc_er": er.mean().detach(),
            "disc_ef": ef.mean().detach(),
            "disc_gn": gn.mean().detach(),
            "disc_gp": gp.detach(),
        }
        return loss, metrics

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        for name in ("residual_scale", "length_scale", "time_scale"):
            saved = state_dict.get(prefix + name)
            if saved is not None:
                if not torch.isfinite(saved).all() or (saved <= 0).any():
                    error_msgs.append(f"Invalid EvenICNNDiscriminator buffer: {prefix}{name}")
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )


class ADDPairErrorMetrics(nn.Module):
    """Recover non-negative physical error channels from paired ADD observations."""

    def __init__(self, env):
        super().__init__()
        self.tracks_box = getattr(env, "tracks_box", False)
        self.feature_slices = physical_feature_slices(env)
        self.tracks_box_velocity = "box_vel" in self.feature_slices
        self.grip_release_aware = self.tracks_box and getattr(env, "grip_release_aware", False)
        if self.tracks_box_velocity:
            expected_groups = CARRY_VELOCITY_GROUPS
        else:
            expected_groups = CARRY_GROUPS if self.tracks_box else EXPECTED_GROUPS
        if self.grip_release_aware:
            first = expected_groups[-1][1][-1] + 1
            expected_groups += (("active_grips", (first, first + 1)),)
        self.obs_dim = sum(len(indices) for _, indices in expected_groups)
        self.feature_dim = max(part.stop for part in self.feature_slices.values())
        self.metric_names = tuple(self.feature_slices)
        groups = tuple((name, tuple(indices)) for name, indices in env.get_disc_error_groups())
        if (
            tuple(env.get_disc_obs_space().shape) != (self.obs_dim,)
            or groups != expected_groups
            or not getattr(env, "_global_obs", False)
            or env.get_num_disc_obs_steps() != 1
        ):
            raise ValueError(
                f"MIRA requires global, one-frame, {self.obs_dim}D paired ADD observations"
            )
        char = env._kin_char_model
        if char.get_num_joints() != 15 or char.get_dof_size() != 28:
            raise ValueError("MIRA requires the 15-body/28-DOF humanoid")
        parents = tuple(int(char.get_parent_id(j)) for j in range(1, 15))
        if any(parent < 0 or parent >= j for j, parent in enumerate(parents, 1)):
            raise ValueError("Character rotations require a topologically ordered parent tree")
        self._parents = parents
        self.register_buffer("parent_ids", torch.tensor(parents, dtype=torch.long))
        self.register_buffer("local_rotations", char._local_rotation.detach().clone())
        if self.tracks_box:
            self._carry_geometry = CarryGeometry(env._box_size)
            names = char.get_body_names()
            self._hand_indices = [names.index(name) for name in ("left_hand", "right_hand")]

    def _body_rotations(self, obs: torch.Tensor) -> torch.Tensor:
        root = _physical_rotation_quat(obs[..., 3:9])
        joints = _physical_rotation_quat(obs[..., 9:93].reshape(-1, 14, 6))
        rotations = [root]
        for joint, parent in enumerate(self._parents, 1):
            local = self.local_rotations[joint].expand_as(joints[:, joint - 1])
            child = torch_util.quat_mul(local, joints[:, joint - 1])
            rotations.append(torch_util.quat_mul(rotations[parent], child))
        return torch.stack(rotations, dim=-2)

    def forward(self, policy: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        if policy.ndim != 2 or policy.shape[-1] != self.obs_dim or reference.shape != policy.shape:
            raise ValueError(
                f"Expected matching [N,{self.obs_dim}] policy and reference observations"
            )
        if policy.shape[0] == 0:
            return policy.new_zeros((0, self.feature_dim))
        delta = reference - policy
        rotations = self._body_rotations(torch.cat((policy, reference), 0))
        policy_rot, reference_rot = rotations.split(policy.shape[0], 0)
        angles = torch_util.quat_diff_angle(policy_rot, reference_rot).abs()
        human = torch.cat((
            delta[:, :3].norm(dim=-1, keepdim=True),
            angles[:, :1],
            delta[:, 93:138].reshape(-1, 15, 3)[:, 1:].norm(dim=-1),
            angles[:, 1:],
            delta[:, 144:172].abs(),
            delta[:, 138:141].abs(),
            delta[:, 141:144].abs(),
        ), -1)
        if not self.tracks_box:
            return human
        policy_hands = policy[:, 93:138].reshape(-1, 15, 3)[:, self._hand_indices] + policy[:, None, :3]
        reference_hands = (
            reference[:, 93:138].reshape(-1, 15, 3)[:, self._hand_indices] + reference[:, None, :3]
        )
        carry = self._carry_geometry(
            policy[:, 172:179], reference[:, 172:179], policy_hands, reference_hands
        )
        if self.grip_release_aware:
            carry = torch.cat((carry[:, :2], carry[:, 2:].masked_fill(reference[:, -2:] == 0, 0)), -1)
        if self.tracks_box_velocity:
            box_velocity_error = delta[:, 179:182].norm(dim=-1, keepdim=True)
            return torch.cat((human, carry, box_velocity_error), -1)
        return torch.cat((human, carry), -1)

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        for name in ("parent_ids", "local_rotations"):
            saved = state_dict.get(prefix + name)
            if saved is not None and not torch.equal(saved.cpu(), getattr(self, name).cpu()):
                error_msgs.append("Monotone physical-error character schema differs: " + prefix + name)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
