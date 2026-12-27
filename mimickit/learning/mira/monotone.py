"""Pure single-point (Real = 0) symmetric ADD discriminator for differentiable BPTT control.

Bridges Adversarial Differential Discriminators (ADD) with differentiable world-model BPTT:
  - Native coordinate-wise ADD ``DiffNormalizer``: ``x = DiffNormalizer(delta) / sqrt(d)``
  - 3 identical standard ``nn.Linear(..., bias=True)`` hidden layers + 1 linear logit head:
      ``h_0 = x``,
      ``h_l = ReLU(sqrt(|W_l| h_{l-1}^2 + eps^2) + b_l)`` (l = 1..L),
      ``D(x) = -|w_out|^T h_L + b_out``
  - Exact global theorems on all of ``R^d``:
      * Even symmetry ``D(-x) = D(x)`` and ``C^inf`` smoothness at ``x = 0``;
      * Global concavity (every superlevel set ``{x : D(x) >= c}`` is origin-symmetric convex);
      * Component-wise monotonicity ``x_k * dD/dx_k <= 0`` (0% wrong-sign BPTT gradients);
      * Unique global maximum at zero error ``D(x) <= D(0)`` (0% BPTT exploitation).
  - Hyperparameter-free probability-space interpolated 0-GP and anchored softplus reward:
      ``L_D = 0.5 * (BCE(D(0), 1) + BCE(D(x), 0)) + E_{a~U(0,1)}[||grad_xt sigma(D(xt))||_2^2]`` (xt = a*x),
      ``r_t = dt * softplus(D(x)) / softplus(D(0)) in (0, dt]``.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn
import torch.nn.functional as F

from learning.diff_normalizer import DiffNormalizer


MONOTONE_SCHEMA_VERSION = 51


class ResidualReplayBuffer:
    """Circular GPU replay buffer with consistent per-iteration cap for ADD discriminator training."""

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
            perm = torch.randperm(n, device=self.device)[: int(max_samples)]
            res = res[perm]
            n = int(max_samples)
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


class SymmetricADDDiscriminator(nn.Module):
    """Single-point (Real = 0) symmetric ellipsoidal-ReLU ADD discriminator with native DiffNormalizer."""

    def __init__(
        self,
        in_dim: int = 124,
        hidden_dims: Sequence[int] = (1024, 512, 256),
        eps: float = 1e-4,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        if not self.hidden_dims or any(h < 1 for h in self.hidden_dims):
            raise ValueError(f"disc_hidden_dims must be non-empty positive ints, got {hidden_dims!r}")
        self.eps2 = float(eps) * float(eps)
        self.inv_sqrt_d = 1.0 / math.sqrt(float(self.in_dim))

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

        self.register_buffer("_x0", torch.zeros((1, self.in_dim), dtype=torch.float32))
        self.register_buffer("initialized", torch.zeros((), dtype=torch.bool))

    def trainable_params(self) -> List[nn.Parameter]:
        params: List[nn.Parameter] = []
        for lin in self.layers:
            params.extend(lin.parameters())
        params.extend(self.out.parameters())
        return params

    @torch.no_grad()
    def update_normalizer(self, raw_diff: torch.Tensor) -> None:
        if raw_diff.shape[0] == 0:
            return
        dev = self.diff_norm._mean_abs.device
        if self.diff_norm._new_sum_abs.device != dev:
            self.diff_norm._new_sum_abs = self.diff_norm._new_sum_abs.to(dev)
        self.diff_norm.record(raw_diff.detach().float().to(dev))
        self.diff_norm.update()

    def normalize(self, raw_diff: torch.Tensor) -> torch.Tensor:
        return self.diff_norm.normalize(raw_diff) * self.inv_sqrt_d

    def forward_logit_from_norm(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for lin in self.layers:
            h = F.relu(torch.sqrt(F.linear(h.square(), lin.weight.abs()) + self.eps2) + lin.bias)
        return F.linear(h, -self.out.weight.abs(), self.out.bias).squeeze(-1)

    def forward_logit(self, raw_diff: torch.Tensor) -> torch.Tensor:
        return self.forward_logit_from_norm(self.normalize(raw_diff))

    def forward(self, raw_diff: torch.Tensor) -> torch.Tensor:
        return self.forward_logit(raw_diff)

    def eval_pos_logit(self) -> torch.Tensor:
        return self.forward_logit_from_norm(self._x0)

    def logit_to_reward(self, logits: torch.Tensor, dt: float) -> torch.Tensor:
        with torch.no_grad():
            sp0 = F.softplus(self.eval_pos_logit()).clamp_min(1e-4)
        return float(dt) * (F.softplus(logits) / sp0)

    def forward_reward(self, raw_diff: torch.Tensor, dt: float) -> torch.Tensor:
        return self.logit_to_reward(self.forward_logit(raw_diff), dt)

    def max_step_reward(self, dt: float) -> float:
        return float(dt)

    def compute_loss(
        self,
        raw_neg: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        x = self.normalize(raw_neg.detach().float())
        pos_logit = self.eval_pos_logit()
        neg_logit = self.forward_logit_from_norm(x)

        cls_loss = 0.5 * (
            F.binary_cross_entropy_with_logits(pos_logit, torch.ones_like(pos_logit))
            + F.binary_cross_entropy_with_logits(neg_logit, torch.zeros_like(neg_logit))
        )

        # Hyperparameter-free probability-space 0-GP on the real-to-fake segment xt = alpha * x
        alpha = torch.rand((x.shape[0], 1), device=x.device, dtype=x.dtype)
        xt = (alpha * x).detach().requires_grad_(True)
        prob_xt = torch.sigmoid(self.forward_logit_from_norm(xt))
        gp_grad = torch.autograd.grad(
            prob_xt.sum(), xt, create_graph=True, retain_graph=True, only_inputs=True
        )[0]
        gp = gp_grad.square().sum(dim=-1).mean()
        loss = cls_loss + gp

        with torch.no_grad():
            x_d, g_d = xt.detach(), gp_grad.detach()
            active = x_d.abs() > 1e-4
            wrg = (((x_d * g_d) > 1e-7) & active).float().sum() / active.float().sum().clamp_min(1.0)
            cos_rad = (F.normalize(g_d, dim=-1) * (-F.normalize(x_d, dim=-1))).sum(dim=-1).mean()
            metrics: Dict[str, torch.Tensor] = {
                "disc_loss": loss.detach(),
                "disc_cls_loss": cls_loss.detach(),
                "disc_gp": gp.detach(),
                "disc_d0": pos_logit.mean().detach(),
                "disc_dn": neg_logit.mean().detach(),
                "disc_gn": g_d.norm(dim=-1).mean().detach(),
                "disc_cos_rad": cos_rad.detach(),
                "disc_nm": wrg.detach(),
            }
        return loss, metrics

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        saved = state_dict.get(prefix + "diff_norm._mean_abs")
        if saved is not None and (not torch.isfinite(saved).all() or (saved <= 0).any()):
            error_msgs.append(f"Invalid SymmetricADDDiscriminator DiffNormalizer buffer: {prefix}diff_norm._mean_abs")
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
