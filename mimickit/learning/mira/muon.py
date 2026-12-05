"""SuperMimic LayerNorm+GELU MLP builder and Newton-Schulz Muon optimizer."""

from __future__ import annotations

import math
from typing import List, Tuple

import torch
import torch.nn as nn


def build_ln_gelu_mlp(
    input_dim: int,
    hidden_dims: Tuple[int, ...],
    output_dim: int | None = None,
) -> nn.Sequential:
    """Build ``(Linear -> LayerNorm -> GELU)*`` with an optional linear output head."""
    layers: List[nn.Module] = []
    curr = int(input_dim)
    for h in hidden_dims:
        h = int(h)
        layers.extend([nn.Linear(curr, h), nn.LayerNorm(h), nn.GELU()])
        curr = h
    if output_dim is not None:
        layers.append(nn.Linear(curr, int(output_dim)))
    return nn.Sequential(*layers)


def zeropower_newtonschulz5(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """5-step Newton-Schulz polar orthogonalization in bfloat16."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.bfloat16()
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        a_mat = x @ x.T
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    if transposed:
        x = x.T
    return x.to(g.dtype)


class MuonOptimizer(torch.optim.Optimizer):
    """Pure-PyTorch Muon optimizer with ``match_rms_adamw`` scaling."""

    def __init__(
        self,
        params,
        lr: float = 2e-4,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.0,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            weight_decay=weight_decay,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            mu = group["momentum"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            wd = group["weight_decay"]
            for p in group["params"]:
                g = p.grad
                if g is None or g.ndim != 2:
                    continue
                state = self.state[p]
                buf = state.get("momentum_buffer")
                if buf is None:
                    buf = torch.zeros_like(g)
                    state["momentum_buffer"] = buf
                buf.mul_(mu).add_(g)
                upd = g.add(buf, alpha=mu) if nesterov else buf
                orth = zeropower_newtonschulz5(upd, steps=ns_steps)
                rms_scale = 0.2 * math.sqrt(max(p.shape[0], p.shape[1]))
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(orth, alpha=-lr * rms_scale)
        return loss


class HybridMuonAdam:
    """SuperMimic optimizer wrapper: Muon on hidden 2D Linear weights, Adam on rest."""

    def __init__(
        self,
        modules: List[nn.Module],
        lr: float,
        betas: Tuple[float, float] = (0.9, 0.999),
        device: str = "cuda",
    ):
        use_fused = torch.device(device).type == "cuda"
        hidden: List[nn.Parameter] = []
        for module in modules:
            for seq in module.modules():
                if isinstance(seq, nn.Sequential):
                    linears = [m for m in seq if isinstance(m, nn.Linear)]
                    for lin in linears[1:-1]:
                        if lin.weight.requires_grad and lin.weight.ndim == 2:
                            hidden.append(lin.weight)
        hidden_ids = {id(p) for p in hidden}
        rest = [
            p for m in modules for p in m.parameters()
            if p.requires_grad and id(p) not in hidden_ids
        ]
        self.optimizers: List[torch.optim.Optimizer] = []
        if rest:
            self.optimizers.append(
                torch.optim.Adam(rest, lr=lr, betas=betas, fused=use_fused)
            )
        if hidden:
            self.optimizers.append(MuonOptimizer(hidden, lr=lr))

    def zero_grad(self, set_to_none: bool = True) -> None:
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        for opt in self.optimizers:
            opt.step()

    def set_lr(self, lr: float) -> None:
        for opt in self.optimizers:
            for g in opt.param_groups:
                g["lr"] = lr

    def state_dict(self) -> dict:
        return {"optimizers": [opt.state_dict() for opt in self.optimizers]}

    def load_state_dict(self, state: dict) -> None:
        for opt, sd in zip(self.optimizers, state["optimizers"]):
            opt.load_state_dict(sd)
