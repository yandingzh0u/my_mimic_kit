"""Measure discriminator forward, loss, and backward with equal CUDA inputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import sys

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import spectral_norm

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "mimickit"))
from learning.diagonal_normalization import PositiveDiagonalRescaling


class ControlledLinear(nn.Linear):
    def __init__(self, m, n, mode, *, bias):
        super().__init__(m, n, bias=bias)
        self.mode = mode
        if mode == "learned_diagonal":
            self.rescaling = PositiveDiagonalRescaling(m)
        if mode == "closed_form":
            self.register_buffer("ones", torch.ones(m))

    def forward(self, x):
        if self.mode == "closed_form":
            p = self.weight.square()
            t = p.T @ (p @ self.ones)
            w = p * t.clamp_min(torch.finfo(t.dtype).tiny).rsqrt()
        elif self.mode == "learned_diagonal":
            w = self.rescaling(self.weight.abs())
        else:
            w = self.weight
        return F.linear(x, w, self.bias)


class MixedELU(nn.Module):
    def forward(self, x):
        convex, concave, saturated = torch.tensor_split(x, 3, dim=-1)
        return torch.cat((
            F.elu(convex), -F.elu(-concave),
            torch.where(saturated < 0, F.elu(saturated + 1) - 1,
                        1 - F.elu(1 - saturated)),
        ), dim=-1)


def run(net, x, *, gp):
    net.zero_grad(set_to_none=True)
    if gp:
        x.grad = None
    s = net(x).flatten()
    loss = (F.softplus(-s[0]) + F.softplus(s[1:]).mean()) / 2
    if gp:
        grad, = torch.autograd.grad(s.sum(), x, create_graph=True)
        squared = grad.square().sum(dim=-1)
        loss = loss + (squared[0] + squared[1:].mean()) / 2
    loss.backward()


def time_all(sizes, repeats, updates):
    device = "cuda"
    table = {}
    for size in sizes:
        torch.manual_seed(20261204)
        batch = torch.rand(size + 1, 64, device=device)
        batch[0].zero_()
        variants = {}
        for method in ("closed_form", "learned_diagonal", "spectral_1pi", "gradient_penalty"):
            torch.manual_seed(20261204)
            layers = [ControlledLinear(a, b, method, bias=i != 2)
                      for i, (a, b) in enumerate(zip((64, 341, 512), (341, 512, 1)))]
            if method == "spectral_1pi":
                layers = [spectral_norm(layer, n_power_iterations=1) for layer in layers]
            net = nn.Sequential(layers[0], MixedELU(), layers[1], MixedELU(), layers[2]).to(device)
            gp = method == "gradient_penalty"
            variants[method] = net, batch.detach().requires_grad_(gp), gp
            for _ in range(10):
                run(*variants[method][:2], gp=gp)
        samples = {method: [] for method in variants}
        for r in range(repeats):
            # Rotate measurement order so any common drift is balanced.
            names = list(variants)
            for method in names[r % len(names):] + names[:r % len(names)]:
                net, x, gp = variants[method]
                torch.cuda.synchronize()
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(updates):
                    run(net, x, gp=gp)
                end.record()
                end.synchronize()
                samples[method].append(start.elapsed_time(end) / updates)
        table[str(size)] = {method: {
            "median_ms": statistics.median(values), "block_means_ms": values,
        } for method, values in samples.items()}
    return table


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sizes", type=int, nargs="+", default=[2048, 32768])
    p.add_argument("--repeats", type=int, default=8)
    p.add_argument("--updates", type=int, default=10)
    args = p.parse_args()
    if min(*args.sizes, args.repeats, args.updates) <= 0:
        p.error("All sizes and repeat counts must be positive")
    torch.backends.cuda.matmul.allow_tf32 = False
    report = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "dtype": "float32", "tf32": False,
        "hidden_widths": [341, 512], "seed": 20261204,
        "warmup_updates": 10, "repeats": args.repeats, "updates_per_block": args.updates,
        "timings": time_all(args.sizes, args.repeats, args.updates),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
