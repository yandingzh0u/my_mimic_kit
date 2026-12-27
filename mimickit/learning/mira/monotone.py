"""Pure single-point (Real = 0) symmetric ADD discriminator for differentiable BPTT control.

Bridges Adversarial Differential Discriminators (ADD) with differentiable world-model BPTT
without isotropic Euclidean collapse or a GP tuning weight:
  - Native coordinate-wise ADD ``DiffNormalizer`` with exact chain-rule kinematic block balance:
      ``x_g = s_g * DiffNormalizer(delta_g)``, ``s_g propto d_g^{-1/4}`` (``||s||_2 = 1``),
    the unique analytical solution of equal block BPTT gradient energy ``||grad_{z_g} D||_2^2 propto d_g s_g^4``.
  - Non-collapsing power-law monotone 3-layer MLP (``p = 1.25``, ``eps = 1e-2``):
      ``h_0 = (x^2 + eps^2)^(p/2) - eps^p``,
      ``h_l = ReLU(|W_l| h_{l-1} + b_l)`` (l = 1..L),
      ``D(x) = -|w_out|^T h_L + b_out``.
  - Exact global theorems on all of ``R^d``:
      * Even symmetry ``D(-x) = D(x)`` and ``C^inf`` smoothness at ``x = 0``;
      * Global concavity (every superlevel set ``{x : D(x) >= c}`` is origin-symmetric convex);
      * Component-wise monotonicity ``x_k * dD/dx_k <= 0`` (0% wrong-sign BPTT gradients);
      * Unique global maximum at zero error ``D(x) <= D(0)`` (0% BPTT exploitation);
      * Power-law duality under L2-GP: cross-dim adaptivity exponent ``2 - p = 0.75`` (prevents
        isotropic Euclidean collapse) and single-frame outlier sensitivity exponent ``p - 1 = 0.25``.
  - Zero-hyperparameter probability-line GP + anchored official ADD softplus reward:
      ``L_D = 0.5 * (BCE(D(0), 1) + BCE(D(x), 0)) + E_{alpha~U(0,1)}[||grad_x sigmoid(D(alpha x))||_2^2]``,
      ``r_t = dt * softplus(D(x)) / softplus(D(0)) in (0, dt]``.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn
import torch.nn.functional as F

from learning.diff_normalizer import DiffNormalizer


MONOTONE_SCHEMA_VERSION = 52


def build_block_balance_scales(
    in_dim: int,
    num_nonroot: int = 14,
    dof_dim: int = 28,
    block_dims: Optional[Sequence[int]] = None,
) -> torch.Tensor:
    """Zero-hyperparameter chain-rule block scales ``s_g propto d_g^{-1/4}`` with ``||s||_2 = 1``.

    For canonical signed residuals ``[root_pos(3), body_pos(3*J), root_rot(3), body_rot(3*J),
    root_vel+avel(6), dof_vel(D), optional_obj(...)]``, equalizing block BPTT gradient energy
    ``||grad_{z_g} D||_2^2 propto d_g * s_g^4`` uniquely yields ``s_g propto d_g^{-1/4}``.
    Falls back cleanly to uniform ``1 / sqrt(in_dim)`` if ``in_dim`` does not cover the humanoid layout.
    """
    in_dim = int(in_dim)
    if block_dims is not None:
        dims = [int(d) for d in block_dims]
        if sum(dims) != in_dim or any(d < 1 for d in dims):
            raise ValueError(f"block_dims={dims!r} must be positive ints summing to in_dim={in_dim}")
    else:
        bp_dim = 3 * int(num_nonroot)
        human_dim = 3 + bp_dim + 3 + bp_dim + 6 + int(dof_dim)
        if in_dim >= human_dim and bp_dim > 0 and dof_dim > 0:
            dims = [3, bp_dim, 3, bp_dim, 6, int(dof_dim)]
            if in_dim > human_dim:
                dims.append(in_dim - human_dim)
        else:
            dims = [in_dim]

    scales = torch.empty(in_dim, dtype=torch.float32)
    offset = 0
    for dg in dims:
        scales[offset : offset + dg] = float(dg) ** (-0.25)
        offset += dg
    return scales / scales.norm().clamp_min(1e-12)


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
    """Single-point (Real = 0) non-collapsing Lp-monotone ADD discriminator with zero-HP ProbLineGP."""

    def __init__(
        self,
        in_dim: int = 124,
        hidden_dims: Sequence[int] = (1024, 512, 256),
        p: float = 1.25,
        eps: float = 1e-2,
        num_nonroot: int = 14,
        dof_dim: int = 28,
        block_dims: Optional[Sequence[int]] = None,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        if not self.hidden_dims or any(h < 1 for h in self.hidden_dims):
            raise ValueError(f"disc_hidden_dims must be non-empty positive ints, got {hidden_dims!r}")
        self.p = float(p)
        if not (1.0 <= self.p < 2.0):
            raise ValueError(f"Power exponent p must lie in [1.0, 2.0) to prevent Euclidean collapse, got {p!r}")
        self.eps = float(eps)
        self.eps2 = self.eps * self.eps
        self.eps_p = self.eps ** self.p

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
            build_block_balance_scales(
                in_dim=self.in_dim,
                num_nonroot=num_nonroot,
                dof_dim=dof_dim,
                block_dims=block_dims,
            ),
        )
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
        return self.diff_norm.normalize(raw_diff) * self._dim_scale

    def forward_logit_from_norm(self, x: torch.Tensor) -> torch.Tensor:
        h = (x.square() + self.eps2).pow(0.5 * self.p) - self.eps_p
        for lin in self.layers:
            h = F.relu(F.linear(h, lin.weight.abs(), lin.bias))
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
        neg_logit = self.forward_logit_from_norm(x)
        pos_logit = self.eval_pos_logit()

        cls_loss = 0.5 * (
            F.binary_cross_entropy_with_logits(pos_logit, torch.ones_like(pos_logit))
            + F.binary_cross_entropy_with_logits(neg_logit, torch.zeros_like(neg_logit))
        )

        # Zero-hyperparameter probability-line gradient penalty on alpha * x, alpha ~ U(0, 1)
        alpha = torch.rand((x.shape[0], 1), device=x.device, dtype=x.dtype)
        xt = (alpha * x).detach().requires_grad_(True)
        prob_xt = torch.sigmoid(self.forward_logit_from_norm(xt))
        gp_grad = torch.autograd.grad(
            prob_xt.sum(), xt, create_graph=True, retain_graph=True, only_inputs=True
        )[0]
        gp = gp_grad.square().sum(dim=-1).mean()
        loss = cls_loss + gp

        with torch.no_grad():
            xt_d, g_d = xt.detach(), gp_grad.detach()
            active = xt_d.abs() > 1e-4
            wrg = (((xt_d * g_d) > 1e-7) & active).float().sum() / active.float().sum().clamp_min(1.0)
            cos_rad = (F.normalize(g_d, dim=-1) * (-F.normalize(xt_d, dim=-1))).sum(dim=-1).mean()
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
