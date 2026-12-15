"""MIRA Zero-Bias Symmetric Schur + Monotone Residual + FullSort Minimax Discriminator & ADD Metrics.

Exact, zero-patch realization of MIRA Eq. (2)-(4), Eq. (6) & Eq. (10) with zero bias, zero GP, zero SVD:
  1. Explicit SO(3)-invariant nonnegative physical errors ``e_t in R_+^{60}`` (+4-D box) normalized
     by cumulative all-time per-group historical mean (exact Eq. 6):
       mu_g^(t) = (N_{t-1}/N_t) mu_g^(t-1) + (dN/N_t) mean(e_cur^{(g)}),
       z_t^{(g)} = e_t^{(g)} / (mu_g^(t) * sqrt(G * d_g))
  2. 2-layer Zero-Bias Symmetric Schur + Monotone Residual + FullSort:
       W_l = diag(P_l 1)^{-1/2} P_l diag(P_l^T 1)^{-1/2},  P_l = V_l^2 >= 0  (==> ||W_l||_2 === 1)
       h_l = Sort(alpha_l h_{l-1} + (1 - alpha_l) W_l h_{l-1})               (ZERO biases b_l)
       f(z) = w_out^T h_L,  w_out = v_out^2 / ||v_out^2||_2                  (ZERO bias b_out)
     Guarantees ``f(0) === 0`` (<=> ``D(0) === 1/2``), positive 1-homogeneity ``f(lambda z) = lambda f(z)``,
     unconditional coordinate-wise monotonicity ``grad f >= 0``, global 1-Lipschitz ``||grad f||_2 <= 1``,
     full rank, and genuine piecewise-linear nonlinearity (FullSort).
  3. Exact Zero-Sum Minimax Game (PAPER Eq. 2-4 with Real = 0):
       min_phi max_pi  E_{z ~ p_pi}[ log2(1 + exp(-f_phi(z))) ]
       r_t = -dt * log2(1 - D_phi(z_t)) = dt * softplus(-f_phi(z_t)) / ln(2) in (0, dt].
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


MONOTONE_SCHEMA_VERSION = 21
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


def schur_nonneg(pos_weight: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Symmetric Schur 1-Lipschitz normalization for any nonnegative matrix ``P >= 0``.

        ``W = diag(P 1)^{-1/2} P diag(P^T 1)^{-1/2}``

    By Schur's test (1911), ``W >= 0`` and ``||W||_2 <= 1.0`` identically with only two
    row/column sums (zero SVD, zero matvecs, zero gradient penalty).
    """
    r_inv_sqrt = pos_weight.sum(dim=1).clamp_min(eps).rsqrt()
    c_inv_sqrt = pos_weight.sum(dim=0).clamp_min(eps).rsqrt()
    return pos_weight * r_inv_sqrt.unsqueeze(1) * c_inv_sqrt.unsqueeze(0)


def raw_canonical_to_physical_errors(
    raw_residual: torch.Tensor,
    num_nonroot_joints: int = 14,
    dof_size: int = 28,
    eps: float = 1e-4,
) -> torch.Tensor:
    """Convert SE(3)-invariant signed canonical tangent into nonnegative physical errors ``e_t >= 0``."""
    def _snorm(v: torch.Tensor) -> torch.Tensor:
        return torch.sqrt(v.square().sum(dim=-1) + eps * eps) - eps

    prefix = raw_residual.shape[:-1]
    p = 0
    rp = _snorm(raw_residual[..., p : p + 3]).unsqueeze(-1)
    p += 3
    bp = _snorm(raw_residual[..., p : p + num_nonroot_joints * 3].reshape(*prefix, num_nonroot_joints, 3))
    p += num_nonroot_joints * 3
    rr = _snorm(raw_residual[..., p : p + 3]).unsqueeze(-1)
    p += 3
    br = _snorm(raw_residual[..., p : p + num_nonroot_joints * 3].reshape(*prefix, num_nonroot_joints, 3))
    p += num_nonroot_joints * 3
    rv = _snorm(raw_residual[..., p : p + 3]).unsqueeze(-1)
    p += 3
    av = _snorm(raw_residual[..., p : p + 3]).unsqueeze(-1)
    p += 3
    dv = torch.sqrt(raw_residual[..., p : p + dof_size].square() + eps * eps) - eps
    p += dof_size

    parts = [rp, bp, rr, br, rv, av, dv]
    rem = raw_residual.shape[-1] - p
    if rem == 12:
        for k in range(4):
            parts.append(_snorm(raw_residual[..., p + k * 3 : p + (k + 1) * 3]).unsqueeze(-1))
    elif rem > 0:
        parts.append(torch.sqrt(raw_residual[..., p:].square() + eps * eps) - eps)
    return torch.cat(parts, dim=-1)


class MonotoneMinimaxDiscriminator(nn.Module):
    """Zero-Bias Symmetric Schur + Monotone Residual + FullSort Minimax Discriminator.

    Maps signed canonical residuals ``delta in R^{in_dim}`` -> nonnegative physical errors
    ``e in R_+^{err_dim}`` -> 1-frame reference lag normalized ``z = e / residual_scale``
    -> strictly monotone, 1-Lipschitz, positively 1-homogeneous score ``f(z) >= 0`` with ``f(0) === 0``
    -> exact zero-sum minimax reward in bits ``r_t = dt * softplus(-f(z_t)) / ln(2) in (0, dt]``.

    Exact structural guarantees (for any parameter values):
      - ``f(0) === 0``  <=>  ``D(0) === 1/2``  <=>  ``r(0) === dt``;
      - Positive 1-homogeneity ``f(lambda z) === lambda f(z)`` for all ``lambda >= 0``;
      - Unconditional coordinate-wise monotonicity ``grad_z f(z) >= 0`` everywhere;
      - Global 1-Lipschitz sensitivity bound ``||grad_z f(z)||_2 <= 1.0`` everywhere (zero GP / zero SVD);
      - Full rank (monotone residual prevents dead-joint collapse) & nonlinear (FullSort).
    """

    def __init__(
        self,
        in_dim: int = 124,
        err_dim: int = 60,
        n_layers: int = 2,
        n_groups: int = 7,
        residual_scale: Optional[torch.Tensor] = None,
        num_nonroot_joints: int = 14,
        dof_size: int = 28,
        norm_eps: float = 1e-4,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.err_dim = int(err_dim)
        self.feature_dim = self.err_dim
        self.n_layers = int(n_layers)
        self.n_groups = int(n_groups)
        if self.n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {n_layers!r}")
        self.num_nonroot_joints = int(num_nonroot_joints)
        self.dof_size = int(dof_size)
        self.norm_eps = float(norm_eps)

        if residual_scale is None:
            scale_t = torch.ones(self.err_dim, dtype=torch.float32)
        else:
            scale_t = torch.as_tensor(residual_scale, dtype=torch.float32).detach().clone().reshape(-1)
            if (
                scale_t.shape != (self.err_dim,)
                or not torch.isfinite(scale_t).all()
                or (scale_t <= 0.0).any()
            ):
                raise ValueError(
                    f"residual_scale must be finite positive [{self.err_dim}], got {scale_t.shape}"
                )

        self.register_buffer("residual_scale", scale_t)
        self.register_buffer("eq6_count", torch.zeros((), dtype=torch.long))
        self.register_buffer("eq6_group_mean", torch.ones(self.n_groups, dtype=torch.float32))
        self.register_buffer("initialized", torch.zeros((), dtype=torch.bool))

        self.raw_w = nn.ParameterList([
            nn.Parameter(torch.randn(self.err_dim, self.err_dim) / math.sqrt(float(self.err_dim)))
            for _ in range(self.n_layers)
        ])
        self.alpha_logits = nn.ParameterList([
            nn.Parameter(torch.tensor(0.0)) for _ in range(self.n_layers)
        ])
        self.out_w = nn.Parameter(torch.ones(1, self.err_dim) / math.sqrt(float(self.err_dim)))

    @torch.no_grad()
    def update_scale_from_residuals(
        self,
        raw_residual: torch.Tensor,
        groups: Tuple[Tuple[str, slice], ...],
    ) -> None:
        """Exact cumulative all-time per-group historical mean (MIRA Eq. 6, O(1/t) damped)."""
        if raw_residual.shape[0] == 0:
            return
        e_cur = raw_canonical_to_physical_errors(
            raw_residual.detach(),
            num_nonroot_joints=self.num_nonroot_joints,
            dof_size=self.dof_size,
            eps=self.norm_eps,
        )
        n_new = int(e_cur.shape[0])
        n_old = int(self.eq6_count.item())
        n_tot = n_old + n_new
        dev = self.residual_scale.device
        new_means = torch.tensor(
            [float(e_cur[:, sl].mean().item()) for _, sl in groups],
            device=dev,
            dtype=torch.float32,
        )
        if n_old == 0:
            self.eq6_group_mean.copy_(new_means)
        else:
            self.eq6_group_mean.mul_(float(n_old) / float(n_tot)).add_(
                new_means, alpha=float(n_new) / float(n_tot)
            )
        self.eq6_count.fill_(n_tot)

        n_groups = len(groups)
        sc = torch.ones(self.err_dim, device=dev, dtype=torch.float32)
        for idx, (_, sl) in enumerate(groups):
            dg = sl.stop - sl.start
            mu_g = float(self.eq6_group_mean[idx].clamp_min(1e-4).item())
            sc[sl] = mu_g * math.sqrt(float(n_groups * dg))
        self.residual_scale.copy_(sc)

    def raw_to_normalized(self, raw_residual: torch.Tensor) -> torch.Tensor:
        if raw_residual.shape[-1] != self.in_dim:
            raise ValueError(
                f"Expected [..., {self.in_dim}] canonical residuals, got {tuple(raw_residual.shape)}"
            )
        e = raw_canonical_to_physical_errors(
            raw_residual,
            num_nonroot_joints=self.num_nonroot_joints,
            dof_size=self.dof_size,
            eps=self.norm_eps,
        )
        scale = self.residual_scale.to(device=e.device, dtype=e.dtype)
        return e / scale

    def forward_f_normalized(self, z: torch.Tensor) -> torch.Tensor:
        """Evaluate zero-bias monotone 1-Lip score ``f(z) >= 0`` of shape ``(..., 1)``."""
        prefix = z.shape[:-1]
        h = z.reshape(-1, self.err_dim)
        if h.shape[0] == 0:
            return z.new_zeros((*prefix, 1))
        for raw, alog in zip(self.raw_w, self.alpha_logits):
            w = schur_nonneg(raw.square())
            a = torch.sigmoid(alog)
            h = a * h + (1.0 - a) * F.linear(h, w)
            h = torch.sort(h, dim=-1, descending=True).values
        w_out = F.normalize(self.out_w.square(), dim=-1, eps=1e-8)
        f = F.linear(h, w_out).squeeze(-1)
        return f.reshape(*prefix, 1)

    def forward_energy(self, raw_residual: torch.Tensor) -> torch.Tensor:
        """Evaluate discriminator score ``f(z)`` of shape ``(..., 1)``."""
        return self.forward_f_normalized(self.raw_to_normalized(raw_residual))

    def forward(self, raw_residual: torch.Tensor) -> torch.Tensor:
        return self.forward_energy(raw_residual)

    def energy_to_reward(self, f_val: torch.Tensor, dt: float) -> torch.Tensor:
        """Exact negative fake BCE loss in bits: ``-dt * log2(1 - D(z)) = dt * softplus(-f) / ln(2)``."""
        return float(dt) * F.softplus(-f_val) / math.log(2.0)

    def energy_grad_scale(self, f_val: torch.Tensor, dt: float) -> torch.Tensor:
        """Exact reward slope ``|dr / df| = dt * sigmoid(-f) / ln(2)``."""
        return float(dt) * torch.sigmoid(-f_val) / math.log(2.0)

    def forward_reward(self, raw_residual: torch.Tensor, dt: float) -> torch.Tensor:
        """Evaluate tracking reward directly from raw signed canonical residuals."""
        f_val = self.forward_energy(raw_residual).squeeze(-1)
        return self.energy_to_reward(f_val, dt)

    def max_step_reward(self, dt: float) -> float:
        """Exact analytical maximum reward at zero error: ``f(0) === 0 => r(0) === dt``."""
        return float(dt)

    def compute_minimax_loss(
        self,
        fake_raw: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Exact zero-sum minimax BCE loss in bits (MIRA Eq. 2-3 with ``Real = 0``, ``f(0) === 0``)."""
        zf = self.raw_to_normalized(fake_raw.detach())
        fy = self.forward_f_normalized(zf).squeeze(-1)
        loss = 0.5 * (1.0 + F.softplus(-fy).mean() / math.log(2.0))

        with torch.enable_grad():
            zf_det = zf.detach().requires_grad_(True)
            f_det = self.forward_f_normalized(zf_det).squeeze(-1)
            g_det = torch.autograd.grad(f_det.sum(), zf_det, create_graph=False)[0]
            gn = g_det.norm(dim=-1).mean().detach()

        metrics = {
            "disc_loss": loss.detach(),
            "disc_w1": fy.mean().detach(),
            "disc_ef": fy.mean().detach(),
            "disc_gn": gn,
            "disc_d0": torch.tensor(0.5, device=zf.device, dtype=zf.dtype),
        }
        return loss, metrics

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        saved = state_dict.get(prefix + "residual_scale")
        if saved is not None:
            if not torch.isfinite(saved).all() or (saved <= 0).any():
                error_msgs.append(f"Invalid MonotoneMinimaxDiscriminator buffer: {prefix}residual_scale")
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
