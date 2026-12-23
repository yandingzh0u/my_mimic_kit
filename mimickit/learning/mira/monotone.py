"""MIRA Decoupled Route B: Product-Manifold SI Harmonic Tracking + Paired-Prefix HSC Realism Discriminator.

Completely removes single-point ``Real = 0`` tracking discrimination, ``lambda_GP``, and manual 7-group splits:
  1. ``HarmonicTrackingScale`` (zero handcrafted weights, zero manual grouping, zero neural tracking disc):
     Decomposes rigid-body errors on the Lagrangian product manifold
     ``M = SE(3)_base x Q_body (x SE(3)_obj)`` into mechanical subsystems ``b in B``,
     applying SI physical-unit homogeneous O(1/t)-damped cumulative harmonic scaling
     (``m``, ``rad``, ``m/s``, ``rad/s``) inside each subsystem with unweighted product-manifold metric
     ``E_track^2 = (1/|B|) * sum_{b in B} (1/|b|) * sum_{i in b} (e_i / mu_{b, u(i)}^{(t)})^2``
     -> bounded reward ``r_track = dt * softplus(-E_track) / ln(2)``.
  2. ``DynamicsRealismDiscriminator`` (TRUE distribution-to-distribution: Paired-Prefix P_PhysX vs P_WM):
     Spectral-Normalized Hypersphere Classifier (Ruff et al.) ``E_w(xi) = ||h_w(xi)||_2^2 >= 0``
     with exact proper Binary Cross-Entropy for ``tau_w(xi) = P(PhysX | xi) = exp(-E_w(xi))``:
       L_D = E_{x^+ ~ P_PhysX}[E_w(x^+)] + E_{x^- ~ P_WM}[-log(1 - exp(-E_w(x^-)))]
     Trained on paired-prefix PhysX vs multi-step WM rollouts from identical ``(s_0, a_{0..K-1})``
     so action-noise/covariate shift cancels identically, self-calibrating to ``E* = ln 2`` as
     ``P_WM -> P_PhysX`` while rejecting compounding drift and OOD hallucinations in BPTT.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm

from learning.mira.lie_kinematics import tan_norm_to_quat
from util.carry_geometry import CarryGeometry
import util.torch_util as torch_util


MONOTONE_SCHEMA_VERSION = 34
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


_physical_rotation_quat = tan_norm_to_quat


def raw_canonical_to_physical_errors(
    raw_residual: torch.Tensor,
    num_nonroot_joints: int = 14,
    dof_size: int = 28,
    eps: float = 1e-4,
) -> torch.Tensor:
    """Convert SE(3)-invariant signed canonical tangent into nonnegative physical errors ``e >= 0``."""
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


def product_manifold_si_blocks(
    err_dim: int,
    num_nonroot_joints: int = 14,
    dof_size: int = 28,
) -> Tuple[Tuple[str, Tuple[Tuple[str, Tuple[int, ...]], ...]], ...]:
    """Lagrangian product-manifold decomposition ``T SE(3)_base x T Q_body (x T SE(3)_obj)`` by SI units.

    Each mechanical subsystem ``b`` contributes equally to the unweighted product Riemannian metric,
    and within each subsystem channels sharing an SI physical unit (``m``, ``rad``, ``m/s``, ``rad/s``)
    share one O(1/t)-damped cumulative harmonic scale.
    """
    j = int(num_nonroot_joints)
    d = int(dof_size)
    base_dim = 4 + 2 * j + d
    if err_dim < base_dim:
        raise ValueError(f"err_dim={err_dim} < base humanoid physical error dim {base_dim}")

    # Subsystem 1: Floating Base T SE(3) — 4 distinct SI units (RP[m], RR[rad], RV[m/s], AV[rad/s])
    rp_idx = (0,)
    rr_idx = (1 + j,)
    rv_idx = (2 + 2 * j,)
    av_idx = (3 + 2 * j,)
    base_block = (
        "base_se3",
        (("m", rp_idx), ("rad", rr_idx), ("m/s", rv_idx), ("rad/s", av_idx)),
    )

    # Subsystem 2: Articulated Body T Q — 3 distinct SI units (BP[m], BR[rad], DV[rad/s])
    bp_idx = tuple(range(1, 1 + j))
    br_idx = tuple(range(2 + j, 2 + 2 * j))
    dv_idx = tuple(range(4 + 2 * j, base_dim))
    body_block = (
        "body_q",
        (("m", bp_idx), ("rad", br_idx), ("rad/s", dv_idx)),
    )

    blocks = [base_block, body_block]
    rem = int(err_dim) - base_dim
    if rem == 4:
        # Subsystem 3: Dynamic Rigid Scene Object T SE(3)_obj (OP[m], OR[rad], OV[m/s], OW[rad/s])
        blocks.append((
            "obj_se3",
            (
                ("m", (base_dim,)),
                ("rad", (base_dim + 1,)),
                ("m/s", (base_dim + 2,)),
                ("rad/s", (base_dim + 3,)),
            ),
        ))
    elif rem > 0:
        blocks.append(("extra", (("extra", tuple(range(base_dim, int(err_dim)))),)))
    return tuple(blocks)


class HarmonicTrackingScale(nn.Module):
    """Product-manifold SI-homogeneous cumulative harmonic tracking objective (zero single-point disc, zero weights).

    Decomposes ``e in R_+^D`` on ``T SE(3)_base x T Q_body (x T SE(3)_obj)`` and normalizes each
    SI-unit channel set by its O(1/t)-damped cumulative harmonic mean ``mu_{b,u}^{(t)}`` with
    product-manifold scale ``s_i^{(t)} = mu_{b,u}^{(t)} * sqrt(|B| * |b|)`` ->
    ``E_track = sqrt(||e / s^{(t)}||_2^2 + eps^2) - eps`` -> bounded reward ``dt * softplus(-E) / ln(2)``.
    """

    def __init__(
        self,
        in_dim: int = 124,
        err_dim: int = 60,
        residual_scale: Optional[torch.Tensor] = None,
        num_nonroot_joints: int = 14,
        dof_size: int = 28,
        norm_eps: float = 1e-4,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.err_dim = int(err_dim)
        self.feature_dim = self.err_dim
        self.num_nonroot_joints = int(num_nonroot_joints)
        self.dof_size = int(dof_size)
        self.norm_eps = float(norm_eps)
        self.manifold_blocks = product_manifold_si_blocks(
            self.err_dim, self.num_nonroot_joints, self.dof_size
        )
        self.num_blocks = len(self.manifold_blocks)
        self._unit_specs: Tuple[Tuple[float, Tuple[int, ...]], ...] = tuple(
            (math.sqrt(float(self.num_blocks * sum(len(idxs) for _, idxs in units))), idxs)
            for _, units in self.manifold_blocks
            for _, idxs in units
        )
        self.num_si_units = len(self._unit_specs)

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
        self.register_buffer("harm_count", torch.zeros((), dtype=torch.long))
        self.register_buffer("harm_inv_mean", torch.ones(self.num_si_units, dtype=torch.float32))
        self.register_buffer("initialized", torch.tensor(residual_scale is not None, dtype=torch.bool))

    @torch.no_grad()
    def update_scale_from_residuals(self, raw_residual: torch.Tensor) -> None:
        """Exact product-manifold SI-unit O(1/t)-damped cumulative harmonic precision."""
        if raw_residual.shape[0] == 0:
            return
        if raw_residual.shape[-1] != self.in_dim:
            raise ValueError(
                f"Expected [..., {self.in_dim}] canonical residuals, got {tuple(raw_residual.shape)}"
            )
        e = raw_canonical_to_physical_errors(
            raw_residual.detach().float().reshape(-1, self.in_dim),
            num_nonroot_joints=self.num_nonroot_joints,
            dof_size=self.dof_size,
            eps=self.norm_eps,
        )
        n_new = int(e.shape[0])
        n_old = int(self.harm_count.item())
        n_tot = n_old + n_new
        new_inv = torch.empty(self.num_si_units, device=self.harm_inv_mean.device, dtype=torch.float32)
        for u_idx, (_, idxs) in enumerate(self._unit_specs):
            new_inv[u_idx] = 1.0 / e[:, idxs].mean().clamp_min(1e-4)
        if n_old == 0:
            self.harm_inv_mean.copy_(new_inv)
        else:
            self.harm_inv_mean.mul_(float(n_old) / float(n_tot)).add_(
                new_inv, alpha=float(n_new) / float(n_tot)
            )
        self.harm_count.fill_(n_tot)

        mu_u = 1.0 / self.harm_inv_mean.clamp_min(1e-6)
        sc = torch.ones(self.err_dim, device=self.residual_scale.device, dtype=torch.float32)
        for u_idx, (factor, idxs) in enumerate(self._unit_specs):
            sc[list(idxs)] = mu_u[u_idx] * factor
        self.residual_scale.copy_(sc)
        self.initialized.fill_(True)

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
        return e / self.residual_scale.to(device=e.device, dtype=e.dtype)

    def forward_energy(self, raw_residual: torch.Tensor) -> torch.Tensor:
        """Smooth dimensionless tracking norm ``E(z) = sqrt(||z||_2^2 + eps^2) - eps`` of shape ``(..., 1)``."""
        z = self.raw_to_normalized(raw_residual)
        eps = self.norm_eps
        val = torch.sqrt(z.square().sum(dim=-1, keepdim=True) + eps * eps) - eps
        return val

    def energy_to_reward(self, e_val: torch.Tensor, dt: float) -> torch.Tensor:
        """Bounded tracking reward ``dt * softplus(-E) / ln(2) in (0, dt]``."""
        return float(dt) * F.softplus(-e_val) / math.log(2.0)

    def energy_grad_scale(self, e_val: torch.Tensor, dt: float) -> torch.Tensor:
        return float(dt) * torch.sigmoid(-e_val) / math.log(2.0)

    def forward_reward(self, raw_residual: torch.Tensor, dt: float) -> torch.Tensor:
        return self.energy_to_reward(self.forward_energy(raw_residual).squeeze(-1), dt)

    def max_step_reward(self, dt: float) -> float:
        return float(dt)

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        saved = state_dict.get(prefix + "residual_scale")
        if saved is not None and (not torch.isfinite(saved).all() or (saved <= 0).any()):
            error_msgs.append(f"Invalid HarmonicTrackingScale buffer: {prefix}residual_scale")
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )


class DynamicsRealismDiscriminator(nn.Module):
    """True Distribution-to-Distribution Dynamics Realism Discriminator (P_PhysX vs P_WM).

    Spectral-Normalized Hypersphere Classifier (Ruff et al., HSC) mapping SE(3)-invariant
    transition features to nonnegative squared embedding energy ``E_w(xi) = ||h_w(xi)||_2^2 >= 0``
    and exact posterior realism probability ``tau_w(xi) = exp(-E_w(xi)) in (0, 1]`` trained with
    exact proper Binary Cross-Entropy (zero single-point delta_0, zero lambda_GP, zero margin m):
      L_HSC = E_{x^+ ~ P_PhysX}[E_w(x^+)] + E_{x^- ~ P_WM}[-log(1 - exp(-E_w(x^-)))]
    Self-calibrates to Bayes equilibrium ``E* = ln 2`` when ``P_WM = P_PhysX`` while rejecting both
    12-step WM compounding drift and unseen OOD action hallucinations.
    """

    def __init__(
        self,
        in_dim: int,
        hidden: int = 256,
        embed_dim: int = 64,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden = int(hidden)
        self.embed_dim = int(embed_dim)
        if self.hidden < 1 or self.embed_dim < 1:
            raise ValueError(f"hidden and embed_dim must be >= 1, got {hidden!r}, {embed_dim!r}")

        self.net = nn.Sequential(
            spectral_norm(nn.Linear(self.in_dim, self.hidden)),
            nn.SiLU(),
            spectral_norm(nn.Linear(self.hidden, self.hidden)),
            nn.SiLU(),
            spectral_norm(nn.Linear(self.hidden, self.embed_dim)),
        )
        self.register_buffer("feat_mean", torch.zeros(self.in_dim, dtype=torch.float32))
        self.register_buffer("feat_var", torch.ones(self.in_dim, dtype=torch.float32))
        self.register_buffer("feat_count", torch.zeros((), dtype=torch.float32))
        self.register_buffer("initialized", torch.zeros((), dtype=torch.bool))

    @torch.no_grad()
    def update_feature_norm(self, real_feat: torch.Tensor) -> None:
        """Update running real-PhysX feature mean/variance via Chan's parallel Welford algorithm."""
        x = real_feat.detach().float().reshape(-1, self.in_dim)
        n = float(x.shape[0])
        if n < 2.0:
            return
        b_mean = x.mean(dim=0)
        b_var = x.var(dim=0, unbiased=False)
        old_n = float(self.feat_count.item())
        if old_n < 1.0:
            self.feat_mean.copy_(b_mean)
            self.feat_var.copy_(b_var.clamp_min(1e-6))
            self.feat_count.fill_(n)
            return
        tot = old_n + n
        delta = b_mean - self.feat_mean
        new_mean = self.feat_mean + delta * (n / tot)
        m_a = self.feat_var * old_n
        m_b = b_var * n
        new_var = (m_a + m_b + delta.square() * (old_n * n / tot)) / tot
        self.feat_mean.copy_(new_mean)
        self.feat_var.copy_(new_var.clamp_min(1e-6))
        self.feat_count.fill_(tot)

    def normalize_feature(self, feat: torch.Tensor) -> torch.Tensor:
        mean = self.feat_mean.to(device=feat.device, dtype=torch.float32)
        std = torch.sqrt(self.feat_var.to(device=feat.device, dtype=torch.float32).clamp_min(1e-6))
        return ((feat.float() - mean) / std).clamp(-10.0, 10.0)

    def forward_energy(self, feat: torch.Tensor) -> torch.Tensor:
        """Nonnegative HSC hypersphere energy ``E_w(xi) = ||h_w(norm(xi))||_2^2 >= 0``."""
        x = self.normalize_feature(feat)
        h = self.net(x)
        return h.square().sum(dim=-1)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.forward_energy(feat)

    @torch.no_grad()
    def compute_trust_scores(self, imag_feat: torch.Tensor) -> torch.Tensor:
        """Detached posterior realism probability ``tau(xi) = exp(-E_w(xi)) in (0, 1]``."""
        if not bool(self.initialized.item()):
            return torch.ones(imag_feat.shape[:-1], device=imag_feat.device, dtype=torch.float32)
        e = self.forward_energy(imag_feat)
        return torch.exp(-e.clamp_max(20.0))

    def compute_hsc_loss(
        self,
        real_feat: torch.Tensor,
        imag_feat: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Exact proper HSC Binary Cross-Entropy separating P_PhysX (low E) from P_WM (high E)."""
        er = self.forward_energy(real_feat.detach())
        ef = self.forward_energy(imag_feat.detach())
        loss_real = er.mean()
        loss_imag = (-torch.log(-torch.expm1(-ef.clamp_min(1e-4)))).mean()
        loss = loss_real + loss_imag

        with torch.no_grad():
            tau_real = torch.exp(-er.clamp_max(20.0))
            tau_imag = torch.exp(-ef.clamp_max(20.0))
            sat = ((tau_imag < 0.01) | (tau_real > 0.99)).float().mean()
            metrics = {
                "disc_loss": loss.detach(),
                "disc_e_real": er.mean().detach(),
                "disc_e_imag": ef.mean().detach(),
                "disc_auc": (ef > er).float().mean().detach(),
                "disc_tau_imag": tau_imag.mean().detach(),
                "disc_sat_frac": sat.detach(),
            }
        return loss, metrics

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        saved = state_dict.get(prefix + "feat_var")
        if saved is not None and (not torch.isfinite(saved).all() or (saved < 0).any()):
            error_msgs.append(f"Invalid DynamicsRealismDiscriminator buffer: {prefix}feat_var")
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
