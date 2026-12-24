"""MIRA: Unified Control-as-Inference Manifold Tracking + Paired-Prefix HSC Physics Realism.

Completely eliminates handcrafted reward weights, ``softplus/ln(2)``, ``lambda_GP``,
single-point ``Real = 0`` tracking discrimination, and action-penalty regularization:
  1. ``GeometricManifoldMetric`` (Control-as-Inference tracking optimality on ``M = SE(3)_base x Q_body``):
     Normalizes each SI physical unit inside each mechanical subsystem by the unique scaling- and
     inversion-invariant Fréchet geometric centroid on the multiplicative Lie group ``(R_+, *)``:
       ``sigma_{b,u}^{(t)} = exp((1/t) * sum_{k=1}^t log mu_{b,u}^{(k)})``
     inducing unweighted product Riemannian distance ``d_M(s, s*)`` and exponential optimality
     probability ``p(O_t^{track} = 1 | delta_t) = exp(-d_M(delta_t))`` (``r_t = dt * exp(-d_M)``).
  2. ``DynamicsRealismDiscriminator`` (Paired-Prefix Hypersphere Classifier: ``P_PhysX`` vs ``P_WM``):
     Spectral-Normalized Hypersphere Classifier ``E_psi(xi) = ||h_psi(xi)||_2^2 >= 0`` defining
     the identical exponential optimality law ``p_psi(O_t^{phys} = 1 | xi_t) = exp(-E_psi(xi_t))``
     under exact proper Binary Cross-Entropy on paired-prefix PhysX vs K-step WM rollouts from
     identical ``(s_0, a_{0..K-1})``, yielding the self-normalized joint Markov trajectory posterior
     ``w_psi(tau_b) = B * softmax_b(-mean_t E_psi(xi_{t,b}))`` for Bellman-consistent BPTT.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
from torch import nn
from torch.nn.utils.parametrizations import spectral_norm


MONOTONE_SCHEMA_VERSION = 35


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
    share one bi-invariant Lie-group ``(R_+, *)`` Fréchet geometric centroid scale.
    """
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
    """Parameter-free Control-as-Inference tracking optimality on ``M = SE(3)_base x Q_body (x SE(3)_obj)``.

    Estimates each SI-unit scale via the bi-invariant Fréchet geometric centroid on ``(R_+, *)``:
      ``sigma_{b,u}^{(t)} = exp((1/t) * sum_{k=1}^t log mu_{b,u}^{(k)})``
    with product Riemannian scale ``s_i^{(t)} = sigma_{b,u}^{(t)} * sqrt(|B| * |b|)``, smooth
    distance ``d_M = sqrt(||e / s^{(t)}||_2^2 + eps^2) - eps``, and exponential optimality
    probability ``r_t = dt * exp(-d_M) in (0, dt]`` (non-vanishing precision gradient at ``d_M = 0``).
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
        """Control-as-Inference tracking optimality reward ``dt * exp(-d_M) in (0, dt]``."""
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


class DynamicsRealismDiscriminator(nn.Module):
    """True Distribution-to-Distribution Dynamics Realism Discriminator (P_PhysX vs P_WM).

    Spectral-Normalized Hypersphere Classifier mapping SE(3)-invariant transition features
    to nonnegative squared embedding energy ``E_psi(xi) = ||h_psi(xi)||_2^2 >= 0`` and exact
    posterior realism probability ``p_psi(O^{phys}=1 | xi) = exp(-E_psi(xi)) in (0, 1]`` under
    exact proper Binary Cross-Entropy (zero single-point delta_0, zero lambda_GP, zero margin):
      ``L_HSC = E_{P_PhysX}[E_psi] + E_{P_WM}[-log(1 - exp(-E_psi))]``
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
        self.feat_mean.add_(delta * (n / tot))
        new_var = (self.feat_var * old_n + b_var * n + delta.square() * (old_n * n / tot)) / tot
        self.feat_var.copy_(new_var.clamp_min(1e-6))
        self.feat_count.fill_(tot)

    def normalize_feature(self, feat: torch.Tensor) -> torch.Tensor:
        mean = self.feat_mean.to(device=feat.device, dtype=torch.float32)
        std = torch.sqrt(self.feat_var.to(device=feat.device, dtype=torch.float32).clamp_min(1e-6))
        return ((feat.float() - mean) / std).clamp(-10.0, 10.0)

    def forward_energy(self, feat: torch.Tensor) -> torch.Tensor:
        """Nonnegative HSC hypersphere energy ``E_psi(xi) = ||h_psi(norm(xi))||_2^2 >= 0``."""
        return self.net(self.normalize_feature(feat)).square().sum(dim=-1)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.forward_energy(feat)

    @torch.no_grad()
    def compute_trajectory_weights(self, step_energies: torch.Tensor) -> torch.Tensor:
        """Self-normalized joint Markov trajectory realism posterior ``B * softmax_b(-mean_t E_t)``."""
        B = step_energies.shape[-1]
        if not bool(self.initialized.item()):
            return torch.ones(B, device=step_energies.device, dtype=torch.float32)
        mean_energy = step_energies.float().mean(dim=0).clamp_max(20.0)
        return float(B) * torch.softmax(-mean_energy, dim=0)

    def compute_hsc_loss(
        self,
        real_feat: torch.Tensor,
        imag_feat: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Exact proper HSC Binary Cross-Entropy separating P_PhysX (low E) from P_WM (high E)."""
        er = self.forward_energy(real_feat.detach())
        ef = self.forward_energy(imag_feat.detach())
        loss = er.mean() + (-torch.log(-torch.expm1(-ef.clamp_min(1e-4)))).mean()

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
