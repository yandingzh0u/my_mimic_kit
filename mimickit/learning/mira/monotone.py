"""MIRA: Subsystem-Balanced SI Physical Normalization + Native Single-Point ADD Discriminator.

Integrates the native official ADD neural discriminator (1024-512-1 MLP, single-point Real=0 BCE,
Both-GP=2.0, logit_reg=0.01, SGD+momentum+weight_decay) cleanly with differentiable world-model BPTT:
  1. ``GeometricManifoldMetric`` converts SE(3)-invariant signed canonical residuals into nonnegative
     physical error magnitudes ``e >= 0`` (60-D humanoid, 64-D with dynamic box) and normalizes each
     SI unit inside ``base_se3 x body_q (x obj_se3)`` for exact 50/50 (or 1/3) subsystem parity.
  2. ``PositiveOrthantADDDiscriminator`` feeds RMS-matched positive-orthant errors
     ``z_add = sqrt(d) * z_prior >= 0`` (radius ~ sqrt(d), matching official DiffNormalizer) into an
     unconstrained native ADD MLP trained with Both-GP + logit_reg, and maps logits to a capped,
     non-vanishing gap-exponential tracking reward:
       ``u(z) = (D(0) - D(z)) / max(D(0) - E[D(z_neg)], 1.0)``
       ``r_t = dt * exp(-softplus(8 * u(z)) / 8) in (0, dt]``
     eliminating softplus hard-frame gradient starvation while capping r <= dt to prevent BPTT hacking.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn
import torch.nn.functional as F


MONOTONE_SCHEMA_VERSION = 37


def raw_canonical_to_physical_errors(
    raw_residual: torch.Tensor,
    num_nonroot_joints: int = 14,
    dof_size: int = 28,
    eps: float = 1e-4,
) -> torch.Tensor:
    """Convert SE(3)-invariant signed canonical residual into nonnegative physical errors ``e >= 0``."""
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
    """Subsystem decomposition ``base_se3 x body_q (x obj_se3)`` grouped by SI physical units."""
    j = int(num_nonroot_joints)
    d = int(dof_size)
    base_dim = 4 + 2 * j + d
    if err_dim < base_dim:
        raise ValueError(f"err_dim={err_dim} < base humanoid physical error dim {base_dim}")

    blocks = [
        # Subsystem 1: Floating Base — 4 SI units (RP[m], RR[rad], RV[m/s], AV[rad/s])
        (
            "base_se3",
            (("m", (0,)), ("rad", (1 + j,)), ("m/s", (2 + 2 * j,)), ("rad/s", (3 + 2 * j,))),
        ),
        # Subsystem 2: Articulated Body — 3 SI units (BP[m], BR[rad], DV[rad/s])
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
        # Subsystem 3: Dynamic Rigid Scene Object (OP[m], OR[rad], OV[m/s], OW[rad/s])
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
    """Parameter-free subsystem-balanced SI physical error normalization.

    Estimates each SI-unit scale via the sample-weighted geometric mean:
      ``sigma_{b,u}^{(t)} = exp((1/t) * sum_{k=1}^t log mu_{b,u}^{(k)})``
    with subsystem parity scale ``s_i^{(t)} = sigma_{b,u}^{(t)} * sqrt(|B| * |b|)``,
    yielding unit-energy normalized physical errors ``z = e / s^{(t)} >= 0``.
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
        """Exact sample-weighted geometric mean per SI unit."""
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
        """Smooth dimensionless distance ``d = sqrt(||z||_2^2 + eps^2) - eps`` of shape ``(..., 1)``."""
        z = self.raw_to_normalized(raw_residual)
        eps = self.norm_eps
        return torch.sqrt(z.square().sum(dim=-1, keepdim=True) + eps * eps) - eps

    def energy_to_reward(self, e_val: torch.Tensor, dt: float) -> torch.Tensor:
        """Exponential tracking reward ``dt * exp(-d) in (0, dt]``."""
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


class ResidualReplayBuffer:
    """Circular GPU replay buffer storing canonical tracking residuals for ADD discriminator training."""

    def __init__(self, capacity: int, res_dim: int, device: torch.device):
        self.capacity = int(capacity)
        self.res_dim = int(res_dim)
        self.device = torch.device(device)
        self.residuals = torch.zeros((self.capacity, self.res_dim), device=self.device, dtype=torch.float32)
        self.ptr = 0
        self.size = 0

    @torch.no_grad()
    def add(self, residuals: torch.Tensor, max_samples: Optional[int] = None) -> None:
        res = residuals.detach().float().reshape(-1, self.res_dim).to(self.device)
        n = int(res.shape[0])
        if n == 0:
            return
        if max_samples is not None:
            if self.size < self.capacity:
                n_push = min(n, self.capacity - self.size)
            else:
                n_push = min(n, int(max_samples))
            if n_push < n:
                perm = torch.randperm(n, device=self.device)[:n_push]
                res = res[perm]
                n = n_push
        if n >= self.capacity:
            self.residuals.copy_(res[-self.capacity :])
            self.ptr = 0
            self.size = self.capacity
            return
        end = self.ptr + n
        if end <= self.capacity:
            self.residuals[self.ptr : end].copy_(res)
        else:
            first = self.capacity - self.ptr
            self.residuals[self.ptr :].copy_(res[:first])
            self.residuals[: n - first].copy_(res[first:])
        self.ptr = end % self.capacity
        self.size = min(self.capacity, self.size + n)

    @torch.no_grad()
    def sample(self, batch_size: int) -> torch.Tensor:
        idx = torch.randint(self.size, (int(batch_size),), device=self.device)
        return self.residuals[idx]


class PositiveOrthantADDDiscriminator(nn.Module):
    """Native single-point Official ADD neural discriminator adapted for differentiable BPTT.

    Core discriminator is standard unconstrained ADD (1024-512-1 MLP, Real=0 vs Fake BCE,
    Both-GP=2.0, logit_reg=0.01) trained with SGD+momentum+weight_decay, paired with:
      - RMS-matched positive-orthant input ``z_add = sqrt(err_dim) * z_prior >= 0`` (eliminates
        flat 172-D root starvation and 2^124 signed-orthant off-center peak shift while matching
        official DiffNormalizer radius ~ sqrt(err_dim) so Both-GP=2.0 works out of the box);
      - Capped non-vanishing gap-exponential reward ``r_t = dt * exp(-softplus(8*u)/8)``
        where ``u = (D(0) - D(z)) / max(D(0) - E[D(z_neg)], 1.0)`` (eliminates softplus's
        41-182x hard-frame gradient starvation and smoothly caps r <= dt to prevent BPTT hacking).
    """

    def __init__(
        self,
        err_dim: int = 60,
        hidden_dims: Sequence[int] = (1024, 512),
        activation: str = "relu",
        logit_init_scale: float = 0.05,
        gp_weight: float = 2.0,
        logit_reg: float = 0.01,
        input_clip: float = 30.0,
    ):
        super().__init__()
        self.err_dim = int(err_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.activation = str(activation).lower()
        self.logit_init_scale = float(logit_init_scale)
        self.gp_weight = float(gp_weight)
        self.logit_reg = float(logit_reg)
        self.input_clip = float(input_clip)
        self.rms_mult = math.sqrt(float(self.err_dim))

        if not self.hidden_dims or any(h < 1 for h in self.hidden_dims):
            raise ValueError(f"hidden_dims must be non-empty positive ints, got {hidden_dims!r}")
        if self.activation not in ("relu", "silu"):
            raise ValueError(f"Unsupported disc_activation: {activation!r}")
        if self.gp_weight < 0.0 or self.logit_reg < 0.0:
            raise ValueError(f"gp_weight and logit_reg must be >= 0, got {gp_weight}, {logit_reg}")

        act_cls = nn.ReLU if self.activation == "relu" else nn.SiLU
        layers: List[nn.Module] = []
        prev = self.err_dim
        for h in self.hidden_dims:
            lin = nn.Linear(prev, h)
            nn.init.zeros_(lin.bias)
            layers.append(lin)
            layers.append(act_cls())
            prev = h
        self.trunk = nn.Sequential(*layers)
        self.logit = nn.Linear(prev, 1)
        nn.init.uniform_(self.logit.weight, -self.logit_init_scale, self.logit_init_scale)
        nn.init.zeros_(self.logit.bias)

        self.register_buffer("d0_ema", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("spread_ema", torch.tensor(2.0, dtype=torch.float32))
        self.register_buffer("initialized", torch.zeros((), dtype=torch.bool))

    def scale_input(self, z_prior: torch.Tensor) -> torch.Tensor:
        """Map unit-energy physical errors ``z_prior >= 0`` to RMS radius ``sqrt(err_dim)``."""
        return (self.rms_mult * z_prior).clamp(0.0, self.input_clip)

    def forward_logit_scaled(self, z_add: torch.Tensor) -> torch.Tensor:
        return self.logit(self.trunk(z_add)).squeeze(-1)

    def forward_logit(self, z_prior: torch.Tensor) -> torch.Tensor:
        return self.forward_logit_scaled(self.scale_input(z_prior))

    def forward(self, z_prior: torch.Tensor) -> torch.Tensor:
        return self.forward_logit(z_prior)

    def logit_to_reward(self, logits: torch.Tensor, dt: float) -> torch.Tensor:
        """Capped non-vanishing gap-exponential reward ``dt * exp(-softplus(8*u)/8) in (0, dt]``."""
        d0 = self.d0_ema.detach().to(device=logits.device, dtype=logits.dtype)
        spread = self.spread_ema.detach().to(device=logits.device, dtype=logits.dtype).clamp_min(1.0)
        u = (d0 - logits) / spread
        u_pos = F.softplus(8.0 * u) * 0.125
        return float(dt) * torch.exp(-u_pos)

    def forward_reward(self, z_prior: torch.Tensor, dt: float) -> torch.Tensor:
        return self.logit_to_reward(self.forward_logit(z_prior), dt)

    def max_step_reward(self, dt: float) -> float:
        return float(dt)

    def compute_loss(
        self,
        z_prior: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Native official ADD objective: single-point BCE(Real=0 vs Fake) + Both-GP + logit_reg."""
        z_add = self.scale_input(z_prior.detach().float()).requires_grad_(True)
        pos = torch.zeros((1, self.err_dim), device=z_add.device, dtype=torch.float32, requires_grad=True)

        neg_logit = self.forward_logit_scaled(z_add)
        pos_logit = self.forward_logit_scaled(pos)

        pos_loss = F.binary_cross_entropy_with_logits(pos_logit, torch.ones_like(pos_logit))
        neg_loss = F.binary_cross_entropy_with_logits(neg_logit, torch.zeros_like(neg_logit))
        cls_loss = 0.5 * (pos_loss + neg_loss)

        neg_grad = torch.autograd.grad(
            neg_logit.sum(), z_add, create_graph=True, retain_graph=True, only_inputs=True
        )[0]
        pos_grad = torch.autograd.grad(
            pos_logit.sum(), pos, create_graph=True, retain_graph=True, only_inputs=True
        )[0]
        gp = 0.5 * (neg_grad.square().sum(dim=-1).mean() + pos_grad.square().sum(dim=-1).mean())
        lreg = self.logit.weight.square().sum()
        loss = cls_loss + self.gp_weight * gp + self.logit_reg * lreg

        with torch.no_grad():
            d0_val = pos_logit.mean()
            dn_val = neg_logit.mean()
            self.d0_ema.copy_(d0_val)
            self.spread_ema.copy_((d0_val - dn_val).clamp_min(1.0))

            z_d = z_add.detach()
            g_d = neg_grad.detach()
            cos_rad = (F.normalize(g_d, dim=-1) * (-F.normalize(z_d, dim=-1))).sum(dim=-1).mean()
            active = z_d.abs() > 1e-3
            nm = ((z_d * g_d > 0.0) & active).float().sum() / active.float().sum().clamp_min(1.0)
            metrics: Dict[str, torch.Tensor] = {
                "disc_loss": loss.detach(),
                "disc_cls_loss": cls_loss.detach(),
                "disc_gp": gp.detach(),
                "disc_d0": d0_val.detach(),
                "disc_dn": dn_val.detach(),
                "disc_gn": g_d.norm(dim=-1).mean().detach(),
                "disc_g0": pos_grad.detach().norm(),
                "disc_cos_rad": cos_rad.detach(),
                "disc_nm": nm.detach(),
            }
        return loss, metrics

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        saved_d0 = state_dict.get(prefix + "d0_ema")
        if saved_d0 is not None and not torch.isfinite(saved_d0).all():
            error_msgs.append(f"Invalid PositiveOrthantADDDiscriminator buffer: {prefix}d0_ema")
        saved_sp = state_dict.get(prefix + "spread_ema")
        if saved_sp is not None and (not torch.isfinite(saved_sp).all() or (saved_sp <= 0).any()):
            error_msgs.append(f"Invalid PositiveOrthantADDDiscriminator buffer: {prefix}spread_ema")
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
