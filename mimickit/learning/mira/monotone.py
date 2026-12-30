"""Zero-Hyperparameter EqL2 Smooth-ICNN Symmetric ADD Discriminator for Differentiable BPTT.

Bridges Adversarial Differential Discriminators (ADD) with SuperMimic first-order world-model BPTT
with zero tracking hyperparameters and zero GP tuning weights:
  1. Converts every coordinate of the SE(3)-invariant canonical residual (``124-D`` humanoid,
     ``136-D`` with dynamic object, or arbitrary ``D``) into smooth nonnegative magnitudes
     ``e = sqrt(r^2 + eps^2) - eps >= 0``, normalized by native ADD ``DiffNormalizer`` and whitened
     by the closed-form Equal-L2-Gradient Metric across SI physical modality blocks:
       ``x_g = s_g * DiffNormalizer(e_g) >= 0``,  ``s_g propto d_g^{-1/4}``,  ``mean(s^2) = 1``.
     Under L2-GP and the chain rule, ``||grad_{z_g} D||_2 propto sqrt(d_g) * s_g^2 * mu_g = mu_g``,
     independent of link/DOF count ``d_g`` while preserving full per-link and per-axis resolution.
  2. 2-layer Smooth Input-Convex Neural Network (ICNN) with unconstrained per-layer biases
     ``b_l in R`` directly on nonnegative ``x >= 0``:
       ``h_0 = x``,
       ``h_l = softplus(|W_l| h_{l-1} + b_l)`` (l = 1..L),
       ``D(x) = b_out - |w_out|^T h_L``.
     Exact global theorems on all of ``R^D`` for any ``b_l in R``:
       * Exact even symmetry ``D(-r) = D(r)`` and ``C^inf`` smoothness at ``r = 0`` (``grad_r D(0) = 0``);
       * Strictly increasing ``softplus'(u) = sigmoid(u) in (0, 1)`` on all of ``R`` =>
         ``r_k * dD/dr_k <= 0`` (0% wrong-sign BPTT, zero dead neurons);
       * Monotone non-increasing on ``R_{>=0}^D`` => ``D(r) <= D(0)`` everywhere (0% BPTT exploitation);
       * Globally strictly convex energy ``D(0) - D(x)`` with learnable per-neuron thresholds ``b_l``
         and asymptotically linear tail ``softplus'(+inf) = 1`` => prevents isotropic L2-cone
         collapse, flat-plane collapse, and hard-frame apex starvation.
  3. Scale-invariant zero-hyperparameter probability-line GP + official anchored ADD softplus reward:
       ``L_D = BCE(D(0), 1) + BCE(D(x), 0) + E[||x||_2^2] * E_{alpha~U(0,1)}[||grad_x sigmoid(D(alpha x))||_2^2]``,
       ``r_t = dt * softplus(D(x)) / softplus(D(0)) in (0, dt]``.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import nn
import torch.nn.functional as F

from learning.diff_normalizer import DiffNormalizer


MONOTONE_SCHEMA_VERSION = 72


def build_equal_grad_scales(
    in_dim: int,
    num_nonroot: int = 14,
    dof_dim: int = 28,
    block_dims: Optional[Sequence[int]] = None,
) -> torch.Tensor:
    """Closed-form Equal-L2-Gradient Metric scales ``s_g propto d_g^{-1/4}`` (``mean(s^2) = 1``).

    Partition follows SI physical modalities:
      Humanoid (``124-D``): ``[rp(3), bp(3*J), rr(3), br(3*J), rv(3), av(3), dv(D)]``
      + Dynamic rigid object (``+12-D``): ``[op(3), or(3), ov(3), ow(3)]``.
    """
    in_dim = int(in_dim)
    if block_dims is not None:
        dims = [int(d) for d in block_dims]
        if sum(dims) != in_dim or any(d <= 0 for d in dims):
            raise ValueError(f"block_dims={dims!r} must be positive ints summing to in_dim={in_dim}")
    else:
        j = int(num_nonroot)
        d = int(dof_dim)
        bp_dim = 3 * j
        human_dim = 12 + 2 * bp_dim + d
        if j >= 1 and d >= 1 and in_dim >= human_dim:
            dims = [3, bp_dim, 3, bp_dim, 3, 3, d]
            rem = in_dim - human_dim
            if rem == 12:
                dims.extend([3, 3, 3, 3])
            elif rem > 0:
                dims.append(rem)
        else:
            dims = [in_dim]

    scales = torch.empty(in_dim, dtype=torch.float32)
    offset = 0
    for dg in dims:
        scales[offset : offset + dg] = float(dg) ** (-0.25)
        offset += dg
    return scales / scales.square().mean().sqrt().clamp_min(1e-12)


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
    """Single-point (Real = 0) EqL2 Smooth-ICNN (biased Softplus) monotone ADD discriminator."""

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
            build_equal_grad_scales(
                in_dim=self.in_dim,
                num_nonroot=self.num_nonroot,
                dof_dim=self.dof_dim,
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

        cls_loss = (
            F.binary_cross_entropy_with_logits(pos_logit, torch.ones_like(pos_logit))
            + F.binary_cross_entropy_with_logits(neg_logit, torch.zeros_like(neg_logit))
        )

        # Zero-hyperparameter dimensionless probability-line GP: E[||x||_2^2] * E[||grad_x sigmoid(D(alpha x))||_2^2]
        alpha = torch.rand((x.shape[0], 1), device=x.device, dtype=x.dtype)
        xt = (alpha * x).detach().requires_grad_(True)
        prob_xt = torch.sigmoid(self.forward_logit_from_norm(xt))
        gp_grad = torch.autograd.grad(
            prob_xt.sum(), xt, create_graph=True, retain_graph=True, only_inputs=True
        )[0]
        r_sq = x.detach().square().sum(dim=-1).mean().clamp_min(1e-8)
        gp = r_sq * gp_grad.square().sum(dim=-1).mean()
        loss = cls_loss + gp

        with torch.no_grad():
            g_d = gp_grad.detach()
            wrg = (g_d > 1e-7).float().mean()
            # Physical-space (z = DiffNormalizer(|r|)) gradient shares via chain rule g_z = s * g_x
            g_z = g_d * self._dim_scale
            w_abs = g_z.abs().mean(dim=0)
            w_share = w_abs / w_abs.sum().clamp_min(1e-8)
            metrics: Dict[str, torch.Tensor] = {
                "disc_loss": loss.detach(),
                "disc_cls_loss": cls_loss.detach(),
                "disc_gp": gp.detach(),
                "disc_d0": pos_logit.mean().detach(),
                "disc_dn": neg_logit.mean().detach(),
                "disc_gn": g_d.norm(dim=-1).mean().detach(),
                "disc_nm": wrg.detach(),
            }
            j, d = self.num_nonroot, self.dof_dim
            bp_dim = 3 * j
            base_k = 12 + 2 * bp_dim + d
            if j >= 1 and d >= 1 and self.in_dim >= base_k:
                slices = (
                    ("rp", 0, 3),
                    ("bp", 3, 3 + bp_dim),
                    ("rr", 3 + bp_dim, 6 + bp_dim),
                    ("br", 6 + bp_dim, 6 + 2 * bp_dim),
                    ("rv", 6 + 2 * bp_dim, 9 + 2 * bp_dim),
                    ("av", 9 + 2 * bp_dim, 12 + 2 * bp_dim),
                    ("dv", 12 + 2 * bp_dim, base_k),
                )
                for name, start, end in slices:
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
