"""MIRA: Product-Manifold SI Metric + Non-Collapsing 7-Group Phase-Conditional KL Adversarial Discriminator.

Single-point (``Real = 0``) adversarial tracking discriminator that provably breaks the 1-Lipschitz
collapse theorem (where ``Real = 0`` + ``||grad f||_2 <= 1`` forces ``f*(z) === ||z||_2``) while
preventing per-joint starvation and BPTT exploitation:
  1. ``GeometricManifoldMetric`` normalizes each SI physical unit inside each mechanical subsystem
     ``b in {base_se3, body_q [, obj_se3]}`` by the bi-invariant Lie-group ``(R_+, *)`` Fréchet
     geometric centroid scale ``sigma_{b,u}^{(t)} = exp((1/t) sum_{k=1}^t log mu_{b,u}^{(k)})``.
  2. ``GroupPhaseAdversarialDiscriminator`` takes pure reference motion context ``c(s*) in R^{15}``
     (4-harmonic phase Fourier + ref up_z + ref root vel/avel) and outputs block-wise KL-regularized
     group weights ``p_{psi,b,g}(s*) = pi_{b,g} exp(h_{psi,b,g}(c(s*))) / Z_b(s*)`` over the physical
     SI error groups (7 groups for humanoid: RP, RR, RV, AV, BP, BR, DV; 11 with movable box):
       ``r_{psi,g}(s*) = p_{psi,b,g}(s*) / pi_{b,g}``   (exact block mass preservation)
       ``E_psi(z; s*) = sqrt( sum_g r_{psi,g}(s*) ||z_g||_2^2 + eps^2 ) - eps``
       ``r_t = dt * exp(-E_psi(z; s*)) in (0, dt]``
       ``min_psi E[softplus(-E_psi(z; s*))] + tau * E[(1/|B|) sum_b KL(p_{psi,b}(s*) || pi_b)]``
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F


MONOTONE_SCHEMA_VERSION = 36
REF_CONTEXT_DIM = 15


def build_ref_context(
    phase: torch.Tensor,
    ref_root_rot: torch.Tensor,
    ref_root_vel: torch.Tensor,
    ref_root_avel: torch.Tensor,
) -> torch.Tensor:
    """15-D pure reference context ``c(s*)``: 4-harmonic phase Fourier (8) + ref up_z (1) + ref vel/avel (6)."""
    p = phase.float().unsqueeze(-1)
    ks = torch.arange(1, 5, device=phase.device, dtype=torch.float32)
    ang = (2.0 * math.pi) * p * ks
    up_z = (1.0 - 2.0 * (ref_root_rot[..., 0].square() + ref_root_rot[..., 1].square())).unsqueeze(-1)
    return torch.cat(
        (torch.sin(ang), torch.cos(ang), up_z.float(), ref_root_vel.float() * 0.25, ref_root_avel.float() * 0.1),
        dim=-1,
    )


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
    """Lagrangian product-manifold decomposition ``T SE(3)_base x T Q_body (x T SE(3)_obj)`` by SI units."""
    j = int(num_nonroot_joints)
    d = int(dof_size)
    base_dim = 4 + 2 * j + d
    if err_dim < base_dim:
        raise ValueError(f"err_dim={err_dim} < base humanoid physical error dim {base_dim}")

    blocks = [
        # Subsystem 1: Floating Base T SE(3) — 4 SI units (RP[m], RR[rad], RV[m/s], AV[rad/s])
        (
            "base_se3",
            (("m", (0,)), ("rad", (1 + j,)), ("m/s", (2 + 2 * j,)), ("rad/s", (3 + 2 * j,))),
        ),
        # Subsystem 2: Articulated Body T Q — 3 SI units (BP[m], BR[rad], DV[rad/s])
        (
            "body_q",
            (
                ("m", tuple(range(1, 1 + j))),
                ("rad", tuple(range(2 + j, 2 + 2 * j))),
                ("rad/s", tuple(range(4 + 2 * j, base_dim))),
            ),
        ),
    ]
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


class GeometricManifoldMetric(nn.Module):
    """Parameter-free product-manifold SI normalization on ``M = SE(3)_base x Q_body (x SE(3)_obj)``.

    Estimates each SI-unit scale via the bi-invariant Fréchet geometric centroid on ``(R_+, *)``:
      ``sigma_{b,u}^{(t)} = exp((1/t) * sum_{k=1}^t log mu_{b,u}^{(k)})``
    with product Riemannian scale ``s_i^{(t)} = sigma_{b,u}^{(t)} * sqrt(|B| * |b|)``, smooth
    distance ``d_M = sqrt(||e / s^{(t)}||_2^2 + eps^2) - eps``, and exponential optimality
    reward ``r_t = dt * exp(-d_M) in (0, dt]``.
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
        self.register_buffer("scale_count", torch.zeros((), dtype=torch.long))
        self.register_buffer("log_mean", torch.zeros(self.num_si_units, dtype=torch.float32))
        self.register_buffer("initialized", torch.tensor(residual_scale is not None, dtype=torch.bool))

    @torch.no_grad()
    def update_scale_from_residuals(self, raw_residual: torch.Tensor) -> None:
        """Exact sample-weighted Lie-group ``(R_+, *)`` Fréchet geometric centroid per SI unit."""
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
        n_old = int(self.scale_count.item())
        n_tot = n_old + n_new
        new_log = torch.empty(self.num_si_units, device=self.log_mean.device, dtype=torch.float32)
        for u_idx, (_, idxs) in enumerate(self._unit_specs):
            new_log[u_idx] = torch.log(e[:, idxs].mean().clamp_min(1e-4))
        if n_old == 0:
            self.log_mean.copy_(new_log)
        else:
            self.log_mean.mul_(float(n_old) / float(n_tot)).add_(
                new_log, alpha=float(n_new) / float(n_tot)
            )
        self.scale_count.fill_(n_tot)

        sigma_u = torch.exp(self.log_mean).clamp_min(1e-4)
        sc = torch.ones(self.err_dim, device=self.residual_scale.device, dtype=torch.float32)
        for u_idx, (factor, idxs) in enumerate(self._unit_specs):
            sc[list(idxs)] = sigma_u[u_idx] * factor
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
        """Smooth dimensionless manifold distance ``d_M = sqrt(||z||_2^2 + eps^2) - eps`` of shape ``(..., 1)``."""
        z = self.raw_to_normalized(raw_residual)
        eps = self.norm_eps
        return torch.sqrt(z.square().sum(dim=-1, keepdim=True) + eps * eps) - eps

    def energy_to_reward(self, e_val: torch.Tensor, dt: float) -> torch.Tensor:
        """Exponential tracking optimality reward ``dt * exp(-d_M) in (0, dt]``."""
        return float(dt) * torch.exp(-e_val.clamp_min(0.0))

    def forward_reward(self, raw_residual: torch.Tensor, dt: float) -> torch.Tensor:
        return self.energy_to_reward(self.forward_energy(raw_residual).squeeze(-1), dt)

    def max_step_reward(self, dt: float) -> float:
        return float(dt)

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        saved = state_dict.get(prefix + "residual_scale")
        if saved is not None and (not torch.isfinite(saved).all() or (saved <= 0).any()):
            error_msgs.append(f"Invalid GeometricManifoldMetric buffer: {prefix}residual_scale")
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )


class ResidualContextReplayBuffer:
    """Circular GPU replay buffer storing paired ``(raw_residual, ref_context)`` samples."""

    def __init__(self, capacity: int, res_dim: int, ctx_dim: int, device: torch.device):
        self.capacity = int(capacity)
        self.res_dim = int(res_dim)
        self.ctx_dim = int(ctx_dim)
        self.device = torch.device(device)
        self.residuals = torch.zeros((self.capacity, self.res_dim), device=self.device, dtype=torch.float32)
        self.contexts = torch.zeros((self.capacity, self.ctx_dim), device=self.device, dtype=torch.float32)
        self.ptr = 0
        self.size = 0

    @torch.no_grad()
    def add(self, residuals: torch.Tensor, contexts: torch.Tensor) -> None:
        res = residuals.detach().float().reshape(-1, self.res_dim).to(self.device)
        ctx = contexts.detach().float().reshape(-1, self.ctx_dim).to(self.device)
        n = res.shape[0]
        if n == 0:
            return
        if n >= self.capacity:
            self.residuals.copy_(res[-self.capacity :])
            self.contexts.copy_(ctx[-self.capacity :])
            self.ptr = 0
            self.size = self.capacity
            return
        end = self.ptr + n
        if end <= self.capacity:
            self.residuals[self.ptr : end].copy_(res)
            self.contexts[self.ptr : end].copy_(ctx)
        else:
            first = self.capacity - self.ptr
            self.residuals[self.ptr :].copy_(res[:first])
            self.contexts[self.ptr :].copy_(ctx[:first])
            self.residuals[: n - first].copy_(res[first:])
            self.contexts[: n - first].copy_(ctx[first:])
        self.ptr = end % self.capacity
        self.size = min(self.capacity, self.size + n)

    @torch.no_grad()
    def sample(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        idx = torch.randint(self.size, (int(batch_size),), device=self.device)
        return self.residuals[idx], self.contexts[idx]


class GroupPhaseAdversarialDiscriminator(nn.Module):
    """Non-Collapsing Single-Point (``Real = 0``) 7-Group Phase-Conditional KL Adversarial Discriminator.

    Replaces the 1-Lipschitz Schur/FullSort single-point discriminator (which provably collapses to
    ``f*(z) === ||z||_2`` under ``Real = 0`` + ``||grad f||_2 <= 1``) with a block-wise simplex + KL
    phase-conditional adversarial Riemannian metric over the physical SI error groups:
      - Exact zero error ``E_psi(0; s*) === 0`` <=> ``r(0) === dt``;
      - Strict coordinate-wise monotonicity ``grad_e E_psi >= 0`` (unexploitable by 12-step BPTT);
      - L2-proportional gradients within each physical group (zero per-joint starvation);
      - Exact mechanical block mass parity (50/50 base/body, 1/3 each with dynamic box);
      - Provably non-collapsing phase-conditional Gibbs optimum controlled by 1 dimensionless ``tau``.
    """

    def __init__(
        self,
        track_scale: GeometricManifoldMetric,
        ctx_dim: int = REF_CONTEXT_DIM,
        hidden: int = 128,
        tau: float = 0.25,
    ):
        super().__init__()
        self.err_dim = int(track_scale.err_dim)
        self.ctx_dim = int(ctx_dim)
        self.hidden = int(hidden)
        self.tau = float(tau)
        self.norm_eps = float(track_scale.norm_eps)
        if self.hidden < 1:
            raise ValueError(f"hidden must be >= 1, got {hidden!r}")
        if self.tau <= 0.0:
            raise ValueError(f"tau must be > 0, got {tau!r}")

        self.group_names: List[str] = []
        self.group_indices: List[Tuple[int, ...]] = []
        self.block_group_ids: List[List[int]] = []
        block_pis: List[torch.Tensor] = []
        block_log_pis: List[torch.Tensor] = []

        g_id = 0
        for b_name, units in track_scale.manifold_blocks:
            b_total = float(sum(len(idxs) for _, idxs in units))
            g_ids: List[int] = []
            pis: List[float] = []
            for u_name, idxs in units:
                self.group_names.append(f"{b_name}:{u_name}")
                self.group_indices.append(tuple(idxs))
                g_ids.append(g_id)
                pis.append(float(len(idxs)) / b_total)
                g_id += 1
            self.block_group_ids.append(g_ids)
            pi_t = torch.tensor(pis, dtype=torch.float32)
            block_pis.append(pi_t)
            block_log_pis.append(torch.log(pi_t))

        self.num_groups = len(self.group_indices)
        self.num_blocks = len(self.block_group_ids)

        mem = torch.zeros((self.err_dim, self.num_groups), dtype=torch.float32)
        for gid, idxs in enumerate(self.group_indices):
            mem[list(idxs), gid] = 1.0
        self.register_buffer("group_membership", mem)
        for bi, (pi_t, lpi_t) in enumerate(zip(block_pis, block_log_pis)):
            self.register_buffer(f"prior_pi_{bi}", pi_t)
            self.register_buffer(f"prior_log_pi_{bi}", lpi_t)
        self.register_buffer("initialized", torch.zeros((), dtype=torch.bool))

        self.net = nn.Sequential(
            nn.Linear(self.ctx_dim, self.hidden),
            nn.SiLU(),
            nn.Linear(self.hidden, self.hidden),
            nn.SiLU(),
            nn.Linear(self.hidden, self.num_groups),
        )
        # Initialize identically at the unweighted product Riemannian prior (r_g === 1)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def get_group_ratio_and_kl(self, ctx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return per-group tilt ``r_{psi,g} = p_{b,g} / pi_{b,g}`` and block-mean KL ``D_KL(p_b || pi_b)``."""
        raw = self.net(ctx.float()).clamp(-4.0, 4.0)
        ratio = torch.empty_like(raw)
        kl_sum = raw.new_zeros(raw.shape[:-1])
        for bi, g_ids in enumerate(self.block_group_ids):
            pi_b = getattr(self, f"prior_pi_{bi}")
            log_pi_b = getattr(self, f"prior_log_pi_{bi}")
            log_p = F.log_softmax(raw[..., g_ids] + log_pi_b, dim=-1)
            p = torch.exp(log_p)
            ratio[..., g_ids] = p / pi_b
            kl_sum = kl_sum + (p * (log_p - log_pi_b)).sum(dim=-1)
        return ratio, kl_sum / float(self.num_blocks)

    def forward_energy(self, z_prior: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        """Evaluate monotone adversarial manifold energy ``E_psi(z; s*) >= 0`` with ``E_psi(0; s*) === 0``."""
        ratio, _ = self.get_group_ratio_and_kl(ctx)
        s2 = z_prior.square() @ self.group_membership.to(device=z_prior.device, dtype=z_prior.dtype)
        eps = self.norm_eps
        return torch.sqrt((ratio.to(dtype=z_prior.dtype) * s2).sum(dim=-1) + eps * eps) - eps

    def forward(self, z_prior: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        return self.forward_energy(z_prior, ctx)

    def energy_to_reward(self, e_val: torch.Tensor, dt: float) -> torch.Tensor:
        """Non-vanishing exponential tracking reward ``r_t = dt * exp(-E_psi) in (0, dt]``."""
        return float(dt) * torch.exp(-e_val.clamp_min(0.0))

    def forward_reward(self, z_prior: torch.Tensor, ctx: torch.Tensor, dt: float) -> torch.Tensor:
        return self.energy_to_reward(self.forward_energy(z_prior, ctx), dt)

    def max_step_reward(self, dt: float) -> float:
        return float(dt)

    def compute_loss(
        self,
        z_prior: torch.Tensor,
        ctx: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """KL-regularized single-point minimax loss ``E[softplus(-E_psi)] + tau * E[KL_block]``."""
        z = z_prior.detach().float()
        c = ctx.detach().float()
        ratio, kl_vec = self.get_group_ratio_and_kl(c)
        s2 = z.square() @ self.group_membership.to(device=z.device, dtype=z.dtype)
        eps = self.norm_eps
        e_val = torch.sqrt((ratio * s2).sum(dim=-1) + eps * eps) - eps
        adv_loss = F.softplus(-e_val).mean()
        kl = kl_vec.mean()
        loss = adv_loss + self.tau * kl

        with torch.no_grad():
            e_base = torch.sqrt(s2.sum(dim=-1) + eps * eps) - eps
            ch_ratio = ratio @ self.group_membership.to(device=z.device, dtype=z.dtype).t()
            g_adv = F.normalize(ch_ratio * z, dim=-1)
            g_base = F.normalize(z, dim=-1)
            cos_rad = (g_adv * g_base).sum(dim=-1).mean()
            b0 = self.block_group_ids[0]
            b1 = self.block_group_ids[1]
            metrics: Dict[str, torch.Tensor] = {
                "disc_loss": loss.detach(),
                "disc_e": e_val.mean().detach(),
                "disc_e0": e_base.mean().detach(),
                "disc_kl": kl.detach(),
                "disc_rmin": ratio.min().detach(),
                "disc_rmax": ratio.max().detach(),
                "disc_b0_max": ratio[..., b0].max().detach(),
                "disc_b1_max": ratio[..., b1].max().detach(),
                "disc_cos_rad": cos_rad.detach(),
            }
            if self.num_blocks >= 3:
                b2 = self.block_group_ids[2]
                metrics["disc_b2_max"] = ratio[..., b2].max().detach()
        return loss, metrics

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        saved_mem = state_dict.get(prefix + "group_membership")
        if saved_mem is not None and (
            saved_mem.shape != self.group_membership.shape
            or not torch.isfinite(saved_mem).all()
            or (saved_mem < 0).any()
        ):
            error_msgs.append(f"Invalid GroupPhaseAdversarialDiscriminator buffer: {prefix}group_membership")
        for bi in range(self.num_blocks):
            key = f"{prefix}prior_pi_{bi}"
            saved_pi = state_dict.get(key)
            if saved_pi is not None and (not torch.isfinite(saved_pi).all() or (saved_pi <= 0).any()):
                error_msgs.append(f"Invalid GroupPhaseAdversarialDiscriminator buffer: {key}")
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
