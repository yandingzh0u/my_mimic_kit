"""MIRA Signed Eq.9 Even-ICNN Discriminator on 124-D Signed Canonical Tangent & ADD Metrics.

Exact realization of MIRA Eq. (2)-(4) and Signed Eq. (9) with zero gradient penalty and zero SVD:
  1. Signed SE(3)-invariant 124-D canonical tracking tangent (+12-D dynamic box) with pure
     Buckingham Pi nondimensionalization ``(L0, T0)`` and König floating-base factor ``sqrt(B)``.
  2. Exact Signed Eq. (9) 1-Lipschitz weight rescaling (Gershgorin bound):
       M_tilde = M * diag(|M|^T |M| 1)^{-1/2}   ==>   ||M_tilde||_2 <= 1.0
     for ANY signed or nonnegative weight matrix ``M`` (two matvecs; zero SVD, zero GP).
  3. 2-layer Even-ICNN with exact convex L2 cone readout:
       z_1(xi) = srelu(W_0_tilde xi)
       z_l(xi) = srelu(beta_l U_l_tilde z_{l-1}(xi) + (1 - beta_l) W_l_tilde xi)
       e(xi)   = sqrt(0.5 * (||z_L(xi)||_2^2 + ||z_L(-xi)||_2^2) + eps^2) - eps
       f(xi)   = e(xi) + c
     Guarantees ``e(0) = 0``, ``grad e(0) = 0``, even symmetry ``e(-xi) = e(xi)``,
     global convexity, strict ray monotonicity, and global 1-Lipschitz ``||grad f(xi)||_2 < 1``.
  4. Standard zero-GP BCE minimax game (Eq. 2-4 in bits) against one-step WM residuals ``p_WM^{(1)}``:
       D(xi) = sigmoid(-f(xi))
       L_D   = 0.5 * (E_{x ~ p_WM^{(1)}}[-log2 D(x)] + E_{y ~ p_pi}[-log2(1 - D(y))])
       r_t   = -dt * log2(1 - D(xi_t)) = dt * softplus(-f(xi_t)) / ln(2).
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


MONOTONE_SCHEMA_VERSION = 20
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


def signed_eq9(weight: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Exact Signed Generalization of MIRA Eq. (9) via Gershgorin's circle theorem.

    For any signed or nonnegative matrix ``M``:
        ``M_tilde = M @ diag(|M|^T |M| 1)^{-1/2}``
    satisfies ``||M_tilde||_2 <= 1.0`` identically with two matrix-vector products
    (zero SVD, zero power iteration, zero gradient penalty).
    """
    abs_w = weight.abs()
    col_scale = (abs_w.T @ abs_w.sum(dim=1)).clamp_min(eps).rsqrt()
    return weight * col_scale.unsqueeze(0)


class EvenICNNDiscriminator(nn.Module):
    """Signed Eq.9 Even-ICNN Discriminator with Exact Convex L2 Cone Readout & Eq. 2-4 BCE Game.

    Maps signed canonical residuals ``delta in R^D`` -> Buckingham-normalized ``xi = delta / s``
    -> nonnegative convex even 1-Lip energy ``e(xi) >= 0`` with ``f(xi) = e(xi) + out_bias``
    -> exact negative fake BCE reward in bits ``r_t = dt * softplus(-f(xi_t)) / ln(2)``.

    Structural guarantees (exact for any parameter values):
      - ``e(0) == 0`` and ``grad e(0) == 0``;
      - Even symmetry ``e(-x) == e(x)`` and ``f(-x) == f(x)``;
      - Global convexity ``e(t x + (1-t) y) <= t e(x) + (1-t) e(y)``;
      - Strict ray monotonicity ``x^T grad e(x) >= e(x) > 0`` for all ``x != 0``;
      - Strict global 1-Lipschitz bound ``||grad f(x)||_2 < 1.0`` everywhere (zero GP / zero SVD).
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dims: Optional[Tuple[int, ...]] = None,
        residual_scale: Optional[torch.Tensor] = None,
        length_scale: float = 1.0,
        time_scale: float = 1.0,
        cone_eps: float = 1e-3,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.feature_dim = self.in_dim
        if hidden_dims is None:
            hidden_dims = (self.in_dim, self.in_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        if not self.hidden_dims or any(h <= 0 for h in self.hidden_dims):
            raise ValueError(f"hidden_dims must be non-empty positive ints, got {hidden_dims!r}")
        self.cone_eps = float(cone_eps)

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
        self.register_buffer("bias_initialized", torch.zeros((), dtype=torch.bool))

        # Near-identity initialization ensures Signed Eq.9 starts near full gradient norm (~0.68)
        # from step 0 with zero warmup attenuation.
        h0 = self.hidden_dims[0]
        w0 = 0.02 * torch.randn(h0, self.in_dim) / math.sqrt(float(self.in_dim))
        m0 = min(h0, self.in_dim)
        w0[:m0, :m0] = w0[:m0, :m0] + torch.eye(m0)
        self.w0 = nn.Parameter(w0)

        self.u_raw = nn.ParameterList()
        self.w_skip = nn.ParameterList()
        self.beta_logit = nn.ParameterList()
        prev_h = h0
        for h in self.hidden_dims[1:]:
            u = torch.full((h, prev_h), -6.0)
            m = min(h, prev_h)
            u[:m, :m].fill_diagonal_(2.0)
            self.u_raw.append(nn.Parameter(u))
            self.w_skip.append(
                nn.Parameter(0.02 * torch.randn(h, self.in_dim) / math.sqrt(float(self.in_dim)))
            )
            self.beta_logit.append(nn.Parameter(torch.tensor(2.0)))
            prev_h = h

        self.out_bias = nn.Parameter(torch.zeros(()))

    def normalize_residual(self, raw_residual: torch.Tensor) -> torch.Tensor:
        if raw_residual.shape[-1] != self.in_dim:
            raise ValueError(
                f"Expected [..., {self.in_dim}] canonical residuals, got {tuple(raw_residual.shape)}"
            )
        scale = self.residual_scale.to(device=raw_residual.device, dtype=raw_residual.dtype)
        return raw_residual / scale

    def _srelu(self, u: torch.Tensor) -> torch.Tensor:
        """Smooth C^infty 1-Lip convex ReLU ``0.5 * (u + sqrt(u^2 + eps^2) - eps)`` with ``srelu(0) = 0``."""
        return 0.5 * (u + torch.sqrt(u * u + self.cone_eps * self.cone_eps) - self.cone_eps)

    def _forward_features(self, x_norm: torch.Tensor) -> torch.Tensor:
        z = self._srelu(F.linear(x_norm, signed_eq9(self.w0)))
        for u_raw, ws, blog in zip(self.u_raw, self.w_skip, self.beta_logit):
            beta = torch.sigmoid(blog)
            u = signed_eq9(F.softplus(u_raw))
            w = signed_eq9(ws)
            z = self._srelu(beta * F.linear(z, u) + (1.0 - beta) * F.linear(x_norm, w))
        return z

    def forward_energy_normalized(self, x_norm: torch.Tensor) -> torch.Tensor:
        """Exact globally convex, even, 1-Lip conical energy ``e(x_norm) >= 0`` with ``e(0) = 0``."""
        prefix = x_norm.shape[:-1]
        xf = x_norm.reshape(-1, self.in_dim)
        if xf.shape[0] == 0:
            return x_norm.new_zeros((*prefix, 1))
        zp = self._forward_features(xf)
        zm = self._forward_features(-xf)
        e = torch.sqrt(
            0.5 * (zp.square() + zm.square()).sum(dim=-1) + self.cone_eps * self.cone_eps
        ) - self.cone_eps
        return e.clamp_min(0.0).reshape(*prefix, 1)

    def forward_f_normalized(self, x_norm: torch.Tensor) -> torch.Tensor:
        """Discriminator logit score ``f(x_norm) = e(x_norm) + out_bias`` of shape ``(..., 1)``."""
        return self.forward_energy_normalized(x_norm) + self.out_bias

    def forward_energy(self, raw_residual: torch.Tensor) -> torch.Tensor:
        """Evaluate discriminator score ``f(delta / s)`` of shape ``(..., 1)``."""
        return self.forward_f_normalized(self.normalize_residual(raw_residual))

    def forward(self, raw_residual: torch.Tensor) -> torch.Tensor:
        return self.forward_energy(raw_residual)

    def energy_to_reward(self, f_val: torch.Tensor, dt: float) -> torch.Tensor:
        """Exact negative fake BCE loss in bits: ``-dt * log2(1 - sigmoid(-f)) = dt * softplus(-f) / ln(2)``."""
        return float(dt) * F.softplus(-f_val) / math.log(2.0)

    def energy_grad_scale(self, f_val: torch.Tensor, dt: float) -> torch.Tensor:
        """Exact reward slope ``|dr / df| = dt * sigmoid(-f) / ln(2)``."""
        return float(dt) * torch.sigmoid(-f_val) / math.log(2.0)

    def forward_reward(self, raw_residual: torch.Tensor, dt: float) -> torch.Tensor:
        """Evaluate tracking reward directly from raw signed canonical residuals."""
        f_val = self.forward_energy(raw_residual).squeeze(-1)
        return self.energy_to_reward(f_val, dt)

    def max_step_reward(self, dt: float) -> float:
        """Exact maximum reward at zero error: ``dt * softplus(-out_bias) / ln(2)``."""
        with torch.no_grad():
            val = float(F.softplus(-self.out_bias.detach()).item() / math.log(2.0))
        return float(dt) * max(val, 1e-3)

    def compute_bce_loss(
        self,
        real_raw: torch.Tensor,
        fake_raw: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Pure zero-GP standard BCE loss in bits (MIRA Eq. 3) with ``Real = p_WM^{(1)}`` vs ``Fake = p_pi``."""
        xr = self.normalize_residual(real_raw).detach()
        xf = self.normalize_residual(fake_raw).detach()

        if not bool(self.bias_initialized.item()):
            with torch.no_grad():
                ex0 = self.forward_energy_normalized(xr).squeeze(-1)
                ey0 = self.forward_energy_normalized(xf).squeeze(-1)
                self.out_bias.fill_(float(-0.5 * (ex0.mean() + ey0.mean()).item()))
                self.bias_initialized.fill_(True)

        fx = self.forward_f_normalized(xr).squeeze(-1)
        fy = self.forward_f_normalized(xf).squeeze(-1)
        loss_real = F.softplus(fx).mean() / math.log(2.0)
        loss_fake = F.softplus(-fy).mean() / math.log(2.0)
        loss = 0.5 * (loss_real + loss_fake)

        with torch.enable_grad():
            xf_det = xf.detach().requires_grad_(True)
            f_det = self.forward_f_normalized(xf_det).squeeze(-1)
            g_det = torch.autograd.grad(f_det.sum(), xf_det, create_graph=False)[0]
            gn = g_det.norm(dim=-1).mean().detach()

        f0 = self.out_bias.detach()
        metrics = {
            "disc_loss": loss.detach(),
            "disc_w1": (fy.mean() - fx.mean()).detach(),
            "disc_er": (fx.mean() - f0).detach(),
            "disc_ef": (fy.mean() - f0).detach(),
            "disc_gn": gn,
            "disc_d0": torch.sigmoid(-f0).detach(),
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
