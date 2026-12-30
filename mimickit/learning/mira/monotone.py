"""Zero-Hyperparameter EqL2 Smooth-ICNN Symmetric ADD Discriminator for Differentiable BPTT.

  1. Smooth magnitudes ``e = sqrt(r^2 + eps^2) - eps`` normalized by native ADD ``DiffNormalizer``
     and whitened by the closed-form Equal-L2-Gradient metric across SI physical modality blocks:
       ``x_g = s_g * DiffNormalizer(e_g) >= 0``,  ``s_g propto d_g^{-1/4}``,  ``mean(s^2) = 1``.
  2. Uniform 2-layer biased Softplus Smooth-ICNN with unconstrained per-layer biases ``b_l in R``:
       ``h_l = softplus(|W_l| h_{l-1} + b_l)`` (l = 1..L),  ``D(x) = b_out - |w_out|^T h_L``.
     Guarantees ``D(-r) = D(r)``, ``D(r) <= D(0)`` (0% exploitation), ``r_k * dD/dr_k <= 0``
     (0% wrong-sign BPTT), and globally convex energy ``E(r) = (D(0) - D(r))_+`` with ``D(0) != b_out``.
  3. Scale-invariant zero-hyperparameter probability-line GP + stationary Cauchy-energy BPTT reward:
       ``L_D = BCE(D(0), 1) + BCE(D(x), 0) + E[||x||_2^2] * E_{alpha~U(0,1)}[||grad_x sigmoid(D(alpha x))||_2^2]``,
       ``r_t = dt / (1 + E(x)^2) in (0, dt]``.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn
import torch.nn.functional as F

from learning.diff_normalizer import DiffNormalizer


MONOTONE_SCHEMA_VERSION = 77


def _humanoid_block_slices(in_dim: int, num_nonroot: int, dof_dim: int) -> Optional[Tuple[Tuple[str, int, int], ...]]:
    bp_dim = 3 * num_nonroot
    base_k = 12 + 2 * bp_dim + dof_dim
    if num_nonroot < 1 or dof_dim < 1 or in_dim < base_k:
        return None
    return (
        ("rp", 0, 3),
        ("bp", 3, 3 + bp_dim),
        ("rr", 3 + bp_dim, 6 + bp_dim),
        ("br", 6 + bp_dim, 6 + 2 * bp_dim),
        ("rv", 6 + 2 * bp_dim, 9 + 2 * bp_dim),
        ("av", 9 + 2 * bp_dim, 12 + 2 * bp_dim),
        ("dv", 12 + 2 * bp_dim, base_k),
    )


def build_equal_grad_scales(
    in_dim: int,
    num_nonroot: int = 14,
    dof_dim: int = 28,
    block_dims: Optional[Sequence[int]] = None,
) -> torch.Tensor:
    """Closed-form Equal-L2-Gradient metric scales ``s_g propto d_g^{-1/4}`` (``mean(s^2) = 1``)."""
    in_dim = int(in_dim)
    if block_dims is not None:
        dims = [int(d) for d in block_dims]
        if sum(dims) != in_dim or any(d <= 0 for d in dims):
            raise ValueError(f"block_dims={dims!r} must be positive ints summing to in_dim={in_dim}")
    else:
        slices = _humanoid_block_slices(in_dim, int(num_nonroot), int(dof_dim))
        if slices is not None:
            dims = [e - s for _, s, e in slices]
            rem = in_dim - slices[-1][2]
            dims.extend([3, 3, 3, 3] if rem == 12 else ([rem] if rem > 0 else []))
        else:
            dims = [in_dim]

    scales = torch.empty(in_dim, dtype=torch.float32)
    offset = 0
    for dg in dims:
        scales[offset : offset + dg] = float(dg) ** (-0.25)
        offset += dg
    return scales / scales.square().mean().sqrt().clamp_min(1e-12)


class ResidualReplayBuffer:
    """Circular GPU replay buffer with per-iteration cap for ADD discriminator training."""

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
        if max_samples is not None and n > int(max_samples):
            res = res[torch.randperm(n, device=self.device)[: int(max_samples)]]
            n = int(max_samples)
        if n >= self.capacity:
            self.residuals.copy_(res[-self.capacity :])
            self.ptr, self.size = 0, self.capacity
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
        return self.residuals[torch.randint(self.size, (int(batch_size),), device=self.device)]


class SymmetricADDDiscriminator(nn.Module):
    """Single-point (Real = 0) EqL2 Smooth-ICNN (biased Softplus) ADD discriminator."""

    def __init__(
        self,
        in_dim: int = 124,
        hidden_dims: Sequence[int] = (256, 256),
        eps: float = 1e-4,
        num_nonroot: int = 14,
        dof_dim: int = 28,
        block_dims: Optional[Sequence[int]] = None,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        if not self.hidden_dims or any(h < 1 for h in self.hidden_dims):
            raise ValueError(f"disc_hidden_dims must be non-empty positive ints, got {hidden_dims!r}")
        self.eps = float(eps)
        self.num_nonroot = int(num_nonroot)
        self.dof_dim = int(dof_dim)
        self._metric_slices = _humanoid_block_slices(self.in_dim, self.num_nonroot, self.dof_dim)

        self.diff_norm = DiffNormalizer(
            shape=(self.in_dim,),
            device=torch.device("cpu"),
            min_diff=1e-4,
            clip=float("inf"),
            dtype=torch.float32,
        )

        self.layers = nn.ModuleList()
        prev = self.in_dim
        for h in self.hidden_dims:
            lin = nn.Linear(prev, h, bias=True)
            with torch.no_grad():
                lin.weight.uniform_(0.0, 2.0 / float(prev))
                lin.bias.zero_()
            self.layers.append(lin)
            prev = h

        self.out = nn.Linear(prev, 1, bias=True)
        with torch.no_grad():
            self.out.weight.fill_(1.0 / float(prev))
            self.out.bias.zero_()

        self.register_buffer(
            "_dim_scale",
            build_equal_grad_scales(self.in_dim, self.num_nonroot, self.dof_dim, block_dims),
        )
        self.register_buffer("_x0", torch.zeros((1, self.in_dim), dtype=torch.float32))
        self.register_buffer("initialized", torch.zeros((), dtype=torch.bool))

    def trainable_params(self) -> List[nn.Parameter]:
        return [p for lin in self.layers for p in lin.parameters()] + list(self.out.parameters())

    def smooth_magnitude(self, raw_diff: torch.Tensor) -> torch.Tensor:
        return torch.sqrt(raw_diff.square() + self.eps * self.eps) - self.eps

    @torch.no_grad()
    def update_normalizer(self, raw_diff: torch.Tensor) -> None:
        if raw_diff.shape[0] == 0:
            return
        mag = self.smooth_magnitude(raw_diff.detach().float())
        dev = self.diff_norm._mean_abs.device
        if self.diff_norm._new_sum_abs.device != dev:
            self.diff_norm._new_sum_abs = self.diff_norm._new_sum_abs.to(dev)
        self.diff_norm.record(mag.to(dev))
        self.diff_norm.update()

    def normalize(self, raw_diff: torch.Tensor) -> torch.Tensor:
        return self.diff_norm.normalize(self.smooth_magnitude(raw_diff)) * self._dim_scale

    def forward_logit_from_norm(self, x: torch.Tensor) -> torch.Tensor:
        h = x.clamp_min(0.0)
        for lin in self.layers:
            h = F.softplus(F.linear(h, lin.weight.abs(), lin.bias))
        return F.linear(h, -self.out.weight.abs(), self.out.bias).squeeze(-1)

    def forward_logit(self, raw_diff: torch.Tensor) -> torch.Tensor:
        return self.forward_logit_from_norm(self.normalize(raw_diff))

    def forward(self, raw_diff: torch.Tensor) -> torch.Tensor:
        return self.forward_logit(raw_diff)

    def eval_pos_logit(self) -> torch.Tensor:
        return self.forward_logit_from_norm(self._x0)

    def logit_to_reward(self, logits: torch.Tensor, dt: float) -> torch.Tensor:
        with torch.no_grad():
            d0 = self.eval_pos_logit()
        energy = (d0 - logits).clamp_min(0.0)
        return float(dt) / (1.0 + energy.square())

    def forward_reward(self, raw_diff: torch.Tensor, dt: float) -> torch.Tensor:
        return self.logit_to_reward(self.forward_logit(raw_diff), dt)

    def max_step_reward(self, dt: float) -> float:
        return float(dt)

    def compute_loss(self, raw_neg: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        x = self.normalize(raw_neg.detach().float())
        neg_logit = self.forward_logit_from_norm(x)
        pos_logit = self.eval_pos_logit()

        cls_loss = (
            F.binary_cross_entropy_with_logits(pos_logit, torch.ones_like(pos_logit))
            + F.binary_cross_entropy_with_logits(neg_logit, torch.zeros_like(neg_logit))
        )

        # Scale-invariant zero-HP probability-line GP: E[||x||_2^2] * E[||grad_x sigmoid(D(alpha x))||_2^2]
        alpha = torch.rand((x.shape[0], 1), device=x.device, dtype=x.dtype)
        xt = (alpha * x).detach().requires_grad_(True)
        prob_xt = torch.sigmoid(self.forward_logit_from_norm(xt))
        gp_grad = torch.autograd.grad(
            prob_xt.sum(), xt, create_graph=True, retain_graph=True, only_inputs=True
        )[0]
        gp = x.detach().square().sum(dim=-1).mean().clamp_min(1e-8) * gp_grad.square().sum(dim=-1).mean()
        loss = cls_loss + gp

        with torch.no_grad():
            g_d = gp_grad.detach()
            metrics: Dict[str, torch.Tensor] = {
                "disc_loss": loss.detach(),
                "disc_cls_loss": cls_loss.detach(),
                "disc_gp": gp.detach(),
                "disc_d0": pos_logit.mean().detach(),
                "disc_dn": neg_logit.mean().detach(),
                "disc_gn": g_d.norm(dim=-1).mean().detach(),
                "disc_nm": (g_d > 1e-7).float().mean().detach(),
            }
            if self._metric_slices is not None:
                w_abs = (g_d * self._dim_scale).abs().mean(dim=0)
                w_share = w_abs / w_abs.sum().clamp_min(1e-8)
                for name, start, end in self._metric_slices:
                    metrics[f"disc_w_{name}"] = w_share[start:end].sum()
        return loss, metrics

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        saved = state_dict.get(prefix + "diff_norm._mean_abs")
        if saved is not None and (not torch.isfinite(saved).all() or (saved <= 0).any()):
            error_msgs.append(
                f"Invalid SymmetricADDDiscriminator DiffNormalizer buffer: {prefix}diff_norm._mean_abs"
            )
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
